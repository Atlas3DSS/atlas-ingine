// Real-model Muse-Glimmer-1.5-30B hardware verification, DFlash-2 lossless parity & speedup benchmark,
// mmproj ViT-G/14 image encode smoke, and 4-arm Hybrid KV Cache PVF-T harness.
#include "backends/muse_glimmer/muse_glimmer_config.h"
#include "backends/muse_glimmer/muse_glimmer_gpu.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ingine::backends::muse_glimmer;

double compute_kl_div(const std::vector<float>& p_logits, const std::vector<float>& q_logits) {
  const std::size_t n = p_logits.size();
  float mp = p_logits[0], mq = q_logits[0];
  for (std::size_t i = 1; i < n; ++i) {
    mp = std::max(mp, p_logits[i]);
    mq = std::max(mq, q_logits[i]);
  }
  double zp = 0.0, zq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    zp += std::exp(double(p_logits[i] - mp));
    zq += std::exp(double(q_logits[i] - mq));
  }
  const double lzp = std::log(zp) + double(mp);
  const double lzq = std::log(zq) + double(mq);
  double kl = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double lp = double(p_logits[i]) - lzp;
    const double lq = double(q_logits[i]) - lzq;
    kl += std::exp(lp) * (lp - lq);
  }
  return kl;
}

int argmax_of(const std::vector<float>& v) {
  int best = 0;
  for (std::size_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[static_cast<std::size_t>(best)]) best = static_cast<int>(i);
  }
  return best;
}

std::vector<std::int32_t> parse_csv_ids(const std::string& s) {
  std::vector<std::int32_t> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::stoi(item));
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path model_path, dflash2_path, mmproj_path, tokenizer_path, json_out;
  std::string kv_policy_s = "global_q4_local_bf16";
  std::string prompt_text = "Explain the difference between sliding window RoPE and global NoPE attention in 3 bullet points:";
  std::string prompt_ids_csv;
  int max_ctx = 4096, prefill_chunk = 64, max_new = 32, device_id = 0, block_size = 16;
  bool verify_dflash_parity = false, compare_kv_policies = false, int8_act = false, image_smoke = false,
       lora_plato_smoke = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model") model_path = next();
    else if (a == "--dflash2") dflash2_path = next();
    else if (a == "--mmproj") mmproj_path = next();
    else if (a == "--tokenizer") tokenizer_path = next();
    else if (a == "--kv-policy") kv_policy_s = next();
    else if (a == "--prompt") prompt_text = next();
    else if (a == "--prompt-ids") prompt_ids_csv = next();
    else if (a == "--max-ctx") max_ctx = std::stoi(next());
    else if (a == "--prefill-chunk") prefill_chunk = std::stoi(next());
    else if (a == "--max-new") max_new = std::stoi(next());
    else if (a == "--block-size") block_size = std::stoi(next());
    else if (a == "--device") device_id = std::stoi(next());
    else if (a == "--json-out") json_out = next();
    else if (a == "--verify-dflash-parity") verify_dflash_parity = true;
    else if (a == "--compare-kv-policies") compare_kv_policies = true;
    else if (a == "--int8-act") int8_act = true;
    else if (a == "--image-smoke") image_smoke = true;
    else if (a == "--lora-plato-smoke") lora_plato_smoke = true;
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      return 2;
    }
  }
  if (model_path.empty()) {
    std::fprintf(stderr, "usage: eval_muse_glimmer --model <path> [--dflash2 <path>] [--mmproj <path>] ...\n");
    return 2;
  }

  std::optional<ingine::text::Tokenizer> tok;
  std::vector<std::int32_t> prompt_ids;
  if (!prompt_ids_csv.empty()) {
    prompt_ids = parse_csv_ids(prompt_ids_csv);
  } else if (!tokenizer_path.empty()) {
    tok = ingine::text::Tokenizer::load(tokenizer_path);
    const std::string formatted = "<|begin_of_text|><|start|>user<|message|>" + prompt_text + "<|eot|><|start|>assistant to=user<|message|>";
    prompt_ids = tok->encode(formatted, true);
  } else {
    prompt_ids = {200000, 200022, 14924, 200023, 791, 6864, 315, 9822, 374, 200008, 200022, 78191, 311, 28, 14924, 200023};
  }

  nlohmann::json report = {
      {"model_path", model_path.string()},
      {"prompt_tokens", prompt_ids.size()},
      {"max_ctx", max_ctx},
      {"max_new", max_new},
      {"int8_act", int8_act},
  };

  if (compare_kv_policies) {
    nlohmann::json arms = nlohmann::json::object();
    std::vector<float> dense_logits;
    for (HybridKvPolicy pol : {HybridKvPolicy::DenseBf16, HybridKvPolicy::GlobalQ4LocalBf16,
                               HybridKvPolicy::LocalQ4GlobalBf16, HybridKvPolicy::GlobalQ4LocalQ4}) {
      MuseGlimmerGpuLoadOptions lo;
      lo.model_path = model_path;
      lo.max_ctx = max_ctx;
      lo.prefill_chunk = prefill_chunk;
      lo.device_id = device_id;
      lo.kv_policy = pol;
      lo.use_dynamic_int8_act = int8_act;
      MuseGlimmerGpuEngine eng(lo);
      const auto t0 = std::chrono::steady_clock::now();
      const auto logits = eng.forward_logits_gpu(prompt_ids, true);
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (pol == HybridKvPolicy::DenseBf16) dense_logits = logits;
      float max_diff = 0.0f;
      for (std::size_t i = 0; i < logits.size(); ++i) max_diff = std::max(max_diff, std::fabs(logits[i] - dense_logits[i]));
      const double kl = compute_kl_div(dense_logits, logits);
      const int top1 = argmax_of(logits);
      const int ref_top1 = argmax_of(dense_logits);
      arms[to_string(pol)] = {
          {"kv_vram_mib", double(eng.load_stats().kv_vram_bytes) / (1024.0 * 1024.0)},
          {"prefill_seconds", sec},
          {"top1_id", top1},
          {"top1_matches_dense", top1 == ref_top1},
          {"max_abs_logit_diff_vs_dense", max_diff},
          {"kl_div_vs_dense", kl},
      };
      std::printf("[KV-PVFT %s] kv_mib=%.2f top1=%d (match=%d) max_diff=%.5f kl=%.6e\n", to_string(pol),
                  double(eng.load_stats().kv_vram_bytes) / (1024.0 * 1024.0), top1, int(top1 == ref_top1), max_diff,
                  kl);
    }
    report["kv_policy_pvft"] = arms;
  }

  // Primary run (plain + optional DFlash-2 parity + optional mmproj image smoke)
  MuseGlimmerGpuLoadOptions lo;
  lo.model_path = model_path;
  lo.mmproj_path = mmproj_path;
  lo.max_ctx = max_ctx;
  lo.prefill_chunk = prefill_chunk;
  lo.device_id = device_id;
  lo.kv_policy = parse_hybrid_kv_policy(kv_policy_s);
  lo.use_dynamic_int8_act = int8_act;
  lo.dflash2_block_size = block_size;
  if (!verify_dflash_parity && !dflash2_path.empty()) lo.dflash2_path = dflash2_path;

  ingine::model::Sampling greedy;
  greedy.temperature = 0.0f;
  const std::vector<std::int32_t> stops = {200001, 200008};

  std::vector<std::int32_t> plain_toks;
  {
    MuseGlimmerGpuEngine eng(lo);
    const auto st = eng.generate(prompt_ids, max_new, greedy, stops, [&](std::span<const std::int32_t> t) {
      plain_toks.insert(plain_toks.end(), t.begin(), t.end());
      return true;
    });
    const double tok_s = (st.decode_seconds > 0.0 && st.generated_tokens > 1)
                             ? double(st.generated_tokens - 1) / st.decode_seconds
                             : 0.0;
    report["primary"] = {
        {"device_arch", eng.device_arch()},
        {"load_ms", eng.load_stats().load_ms},
        {"backbone_vram_mib", double(eng.load_stats().backbone_vram_bytes) / (1024.0 * 1024.0)},
        {"drafter_vram_mib", double(eng.load_stats().drafter_vram_bytes) / (1024.0 * 1024.0)},
        {"kv_vram_mib", double(eng.load_stats().kv_vram_bytes) / (1024.0 * 1024.0)},
        {"prefill_seconds", st.prefill_seconds},
        {"decode_seconds", st.decode_seconds},
        {"generated_tokens", st.generated_tokens},
        {"decode_tok_s", tok_s},
        {"spec_rounds", st.spec_rounds},
        {"spec_accepted", st.spec_accepted},
        {"tokens", plain_toks},
        {"telemetry", eng.telemetry().to_json()},
    };
    if (tok) {
      report["primary"]["decoded_text"] = tok->decode_lossy(plain_toks);
      std::printf("[PRIMARY] arch=%s vram=%.1f MiB prefill=%.3fs decode=%.2f tok/s gen=%d text=%s\n",
                  eng.device_arch().c_str(),
                  double(eng.load_stats().backbone_vram_bytes + eng.load_stats().kv_vram_bytes) / (1024.0 * 1024.0),
                  st.prefill_seconds, tok_s, st.generated_tokens,
                  report["primary"]["decoded_text"].get<std::string>().c_str());
    } else {
      std::printf("[PRIMARY] arch=%s vram=%.1f MiB prefill=%.3fs decode=%.2f tok/s gen=%d\n", eng.device_arch().c_str(),
                  double(eng.load_stats().backbone_vram_bytes + eng.load_stats().kv_vram_bytes) / (1024.0 * 1024.0),
                  st.prefill_seconds, tok_s, st.generated_tokens);
    }

    if (lora_plato_smoke) {
      const auto base_logits = eng.forward_logits_gpu(prompt_ids, /*reset_kv=*/true);
      const auto& cfg = eng.config();
      const int H = cfg.hidden_size;
      const int q_dim = cfg.q_dim();

      // 1) Zero-B LoRA + 6 Plato's Key anchor residual taps ([1, 13, 25, 37, 49, 51]) -> exact 0.000000 parity
      MuseGlimmerAdapterHooks hooks;
      hooks.plato_tap_layers = {1, 13, 25, 37, 49, 51};
      hooks.layer_loras.resize(static_cast<std::size_t>(cfg.num_hidden_layers));
      hooks.layer_loras[0].q_proj = LoraMatrixDelta{
          4, H, q_dim, 1.0f, std::vector<float>(static_cast<std::size_t>(4) * H, 0.01f),
          std::vector<float>(static_cast<std::size_t>(q_dim) * 4, 0.0f)};
      nlohmann::json taps_json = nlohmann::json::array();
      bool all_taps_finite = true;
      hooks.on_residual_tap = [&](const MuseGlimmerResidualTap& tap) {
        double sq = 0.0;
        bool fin = true;
        for (float v : tap.hidden_states) {
          if (!std::isfinite(v)) fin = false;
          sq += double(v) * double(v);
        }
        if (!fin) all_taps_finite = false;
        taps_json.push_back(nlohmann::json{{"layer", tap.layer},
                                           {"num_tokens", tap.num_tokens},
                                           {"hidden_size", tap.hidden_size},
                                           {"l2_norm", std::sqrt(sq)},
                                           {"finite", fin}});
      };
      eng.set_adapter_hooks(hooks);
      const auto zero_lora_logits = eng.forward_logits_gpu(prompt_ids, /*reset_kv=*/true);
      float zero_diff = 0.0f;
      for (std::size_t i = 0; i < base_logits.size(); ++i) {
        zero_diff = std::max(zero_diff, std::fabs(base_logits[i] - zero_lora_logits[i]));
      }

      // 2) Active non-zero rank-4 LoRA -> measurable finite logit shift
      hooks.on_residual_tap = nullptr;
      hooks.plato_tap_layers.clear();
      std::fill(hooks.layer_loras[0].q_proj->b.begin(), hooks.layer_loras[0].q_proj->b.end(), 0.002f);
      eng.set_adapter_hooks(hooks);
      const auto active_lora_logits = eng.forward_logits_gpu(prompt_ids, /*reset_kv=*/true);
      float active_diff = 0.0f;
      bool active_finite = true;
      for (std::size_t i = 0; i < base_logits.size(); ++i) {
        if (!std::isfinite(active_lora_logits[i])) active_finite = false;
        active_diff = std::max(active_diff, std::fabs(base_logits[i] - active_lora_logits[i]));
      }

      // 3) Detach hooks -> exact restoration to baseline
      eng.set_adapter_hooks(std::nullopt);
      const auto restored_logits = eng.forward_logits_gpu(prompt_ids, /*reset_kv=*/true);
      float restored_diff = 0.0f;
      for (std::size_t i = 0; i < base_logits.size(); ++i) {
        restored_diff = std::max(restored_diff, std::fabs(base_logits[i] - restored_logits[i]));
      }

      report["lora_plato_smoke"] = {
          {"zero_lora_max_abs_diff", zero_diff},
          {"active_lora_max_abs_diff", active_diff},
          {"active_lora_finite", active_finite},
          {"detached_restore_max_abs_diff", restored_diff},
          {"plato_tap_count", taps_json.size()},
          {"plato_taps_all_finite", all_taps_finite},
          {"plato_taps", taps_json},
      };
      std::printf("[LORA+PLATO] zero_diff=%.6e active_diff=%.6e (fin=%d) restore_diff=%.6e taps=%zu (fin=%d)\n",
                  zero_diff, active_diff, int(active_finite), restored_diff, taps_json.size(), int(all_taps_finite));
      if (zero_diff != 0.0f || restored_diff != 0.0f || !active_finite || active_diff <= 1e-6f || !all_taps_finite ||
          taps_json.size() < 6u) {
        std::fprintf(stderr, "FAIL: LoRA/Plato smoke invariant violated!\n");
        return 1;
      }
    }

    if (image_smoke && !mmproj_path.empty()) {
      std::vector<std::uint8_t> rgb(56 * 56 * 3, 0);
      for (int y = 0; y < 56; ++y) {
        for (int x = 0; x < 56; ++x) {
          rgb[(y * 56 + x) * 3 + 0] = static_cast<std::uint8_t>(x * 4);
          rgb[(y * 56 + x) * 3 + 1] = static_cast<std::uint8_t>(y * 4);
          rgb[(y * 56 + x) * 3 + 2] = 128;
        }
      }
      const auto tv0 = std::chrono::steady_clock::now();
      const auto vo = eng.encode_image(rgb, 56, 56);
      const double vsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
      bool all_finite = true;
      double l2 = 0.0;
      for (float v : vo.embeddings) {
        if (!std::isfinite(v)) all_finite = false;
        l2 += double(v) * double(v);
      }
      report["mmproj_smoke"] = {
          {"image_w", 56},
          {"image_h", 56},
          {"visual_tokens", vo.num_visual_tokens},
          {"projection_dim", vo.projection_dim},
          {"encode_seconds", vsec},
          {"all_finite", all_finite},
          {"l2_norm", std::sqrt(l2)},
      };
      std::printf("[MMPROJ] 56x56 -> %d visual tokens x %d in %.3fs finite=%d l2=%.3f\n", vo.num_visual_tokens,
                  vo.projection_dim, vsec, int(all_finite), std::sqrt(l2));
    }
  }

  if (verify_dflash_parity && !dflash2_path.empty()) {
    lo.dflash2_path = dflash2_path;
    MuseGlimmerGpuEngine spec_eng(lo);
    std::vector<std::int32_t> spec_toks;
    const auto st = spec_eng.generate(prompt_ids, max_new, greedy, stops, [&](std::span<const std::int32_t> t) {
      spec_toks.insert(spec_toks.end(), t.begin(), t.end());
      return true;
    });
    const double tok_s = (st.decode_seconds > 0.0 && st.generated_tokens > 1)
                             ? double(st.generated_tokens - 1) / st.decode_seconds
                             : 0.0;
    const bool exact_parity = (spec_toks == plain_toks);
    const double plain_tok_s = report["primary"]["decode_tok_s"].get<double>();
    const double speedup = plain_tok_s > 0.0 ? (tok_s / plain_tok_s) : 0.0;
    report["dflash2_parity"] = {
        {"exact_t0_parity", exact_parity},
        {"decode_tok_s", tok_s},
        {"speedup_vs_plain", speedup},
        {"spec_rounds", st.spec_rounds},
        {"spec_accepted", st.spec_accepted},
        {"telemetry", spec_eng.telemetry().to_json()},
    };
    std::printf("[DFLASH2] exact_t0_parity=%d decode=%.2f tok/s (%.2fx vs plain) rounds=%d accepted=%d\n",
                int(exact_parity), tok_s, speedup, st.spec_rounds, st.spec_accepted);
    if (!exact_parity) {
      std::size_t first_diff = std::min(plain_toks.size(), spec_toks.size());
      for (std::size_t i = 0; i < first_diff; ++i) {
        if (plain_toks[i] != spec_toks[i]) {
          first_diff = i;
          break;
        }
      }
      std::fprintf(stderr, "FAIL: DFlash-2 T=0 parity mismatch at pos=%zu (plain=%d spec=%d, lens=%zu/%zu)!\n",
                   first_diff,
                   first_diff < plain_toks.size() ? plain_toks[first_diff] : -1,
                   first_diff < spec_toks.size() ? spec_toks[first_diff] : -1,
                   plain_toks.size(), spec_toks.size());
      return 1;
    }
  }

  if (!json_out.empty()) {
    std::ofstream out(json_out);
    out << report.dump(2) << "\n";
  }
  return 0;
}
