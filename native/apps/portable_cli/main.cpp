#include "portable/portable_model.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " [options]\n"
      << "  --model <dir>            Model directory (safetensors + config.json + tokenizer.json)\n"
      << "  --prompt <text>          Single user prompt\n"
      << "  --system <text>          Optional system prompt\n"
      << "  --messages-json <arg>    JSON messages array or @path/to/messages.json\n"
      << "  --assistant-prev <text>  Optional prior assistant reply (turns [user, assistant, user-next])\n"
      << "  --user-next <text>       Follow-up user message when --assistant-prev is used\n"
      << "  --max-tokens <n>         Max new tokens (default: 64)\n"
      << "  --thinking <mode>        none|low|medium|high (default: none)\n"
      << "  --temperature <f>        Sampling temperature <=0 greedy (default: 0.0)\n"
      << "  --top-k <n>              Top-k cutoff (default: 0)\n"
      << "  --top-p <f>              Top-p nucleus cutoff (default: 1.0)\n"
      << "  --seed <u64>             Sampling RNG seed (default: 42)\n"
      << "  --max-ctx <n>            Max context length (default: 4096)\n"
      << "  --prefill-chunk <n>      Prefill chunk size (default: 8)\n"
      << "  --expert-cache-mb <n>    Bounded EXL3 LRU cache MiB (default: 512)\n"
      << "  --threads <n>            Host CPU worker threads (default: 0=auto)\n"
      << "  --kv-last-full           Use #829 4-slot full KV (default)\n"
      << "  --no-kv-last-full        Use legacy 8-slot full KV\n"
      << "  --kv-format <fmt>        act|fp8|q4_0 (default: fp8)\n"
      << "  --save-ckpt <path>       Save INGCKPT1 checkpoint after generation\n"
      << "  --load-ckpt <path>       Load INGCKPT1 checkpoint before generation\n"
      << "  --inspect-ckpt <path>    Print INGCKPT1 checkpoint header metadata\n"
      << "  --json                   Emit JSON summary after generation\n";
}

ingine::portable::PortableKvFormat parse_kv_format(const std::string& s) {
  if (s == "act") return ingine::portable::PortableKvFormat::Act;
  if (s == "fp8") return ingine::portable::PortableKvFormat::Fp8;
  if (s == "q4_0") return ingine::portable::PortableKvFormat::Q4_0;
  throw std::invalid_argument("unknown --kv-format: " + s);
}

const char* kv_format_name(ingine::portable::PortableKvFormat f) {
  switch (f) {
    case ingine::portable::PortableKvFormat::Act: return "act";
    case ingine::portable::PortableKvFormat::Fp8: return "fp8";
    case ingine::portable::PortableKvFormat::Q4_0: return "q4_0";
  }
  return "unknown";
}

std::string hex_prefix(const std::array<std::uint8_t, 32>& sha) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (std::uint8_t b : sha) {
    out.push_back(kHex[(b >> 4) & 0xf]);
    out.push_back(kHex[b & 0xf]);
  }
  return out;
}

nlohmann::ordered_json inspect_to_json(const ingine::portable::PortableKvCheckpointInfo& info) {
  return {
      {"pos", info.pos},
      {"max_ctx_at_save", info.max_ctx_at_save},
      {"act_dtype", info.act_dtype},
      {"kv_format", kv_format_name(info.kv_format)},
      {"kv_last_full", info.kv_last_full},
      {"num_full_slots", info.num_full_slots},
      {"has_logits", info.has_logits},
      {"has_producer_identity", info.has_producer_identity},
      {"producer_dense_fp8", info.producer_dense_fp8},
      {"producer_prefill_chunk", info.producer_prefill_chunk},
      {"prompt_sha256", hex_prefix(info.prompt_sha256)},
      {"model_sha256", hex_prefix(info.model_sha256)},
      {"producer_sha256", hex_prefix(info.producer_sha256)},
  };
}

}  // namespace

int main(int argc, char** argv) {
  try {
    fs::path model_dir;
    std::string prompt = "Hello";
    bool has_prompt_arg = false;
    std::string system_prompt;
    std::string messages_json_arg;
    std::string assistant_prev;
    std::string user_next;
    int max_tokens = 64;
    std::string thinking = "none";
    ingine::portable::PortableSampling sampling;
    ingine::portable::PortableConfig cfg;
    fs::path save_ckpt;
    fs::path load_ckpt;
    fs::path inspect_ckpt;
    bool json_out = false;

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto need = [&](const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + flag);
        return argv[++i];
      };
      if (a == "-h" || a == "--help") {
        print_usage(argv[0]);
        return 0;
      } else if (a == "--model") {
        model_dir = need("--model");
      } else if (a == "--prompt") {
        prompt = need("--prompt");
        has_prompt_arg = true;
      } else if (a == "--system") {
        system_prompt = need("--system");
      } else if (a == "--messages-json") {
        messages_json_arg = need("--messages-json");
      } else if (a == "--assistant-prev") {
        assistant_prev = need("--assistant-prev");
      } else if (a == "--user-next") {
        user_next = need("--user-next");
      } else if (a == "--max-tokens") {
        max_tokens = std::stoi(need("--max-tokens"));
      } else if (a == "--thinking") {
        thinking = need("--thinking");
      } else if (a == "--temperature") {
        sampling.temperature = std::stof(need("--temperature"));
      } else if (a == "--top-k") {
        sampling.top_k = std::stoi(need("--top-k"));
      } else if (a == "--top-p") {
        sampling.top_p = std::stof(need("--top-p"));
      } else if (a == "--seed") {
        sampling.seed = std::stoull(need("--seed"));
      } else if (a == "--max-ctx") {
        cfg.max_ctx = std::stoi(need("--max-ctx"));
      } else if (a == "--prefill-chunk") {
        cfg.prefill_chunk = std::stoi(need("--prefill-chunk"));
      } else if (a == "--expert-cache-mb") {
        cfg.expert_cache_mb = static_cast<std::size_t>(std::stoull(need("--expert-cache-mb")));
      } else if (a == "--threads") {
        cfg.num_threads = std::stoi(need("--threads"));
      } else if (a == "--kv-last-full") {
        cfg.kv_last_full = true;
      } else if (a == "--no-kv-last-full") {
        cfg.kv_last_full = false;
      } else if (a == "--kv-format") {
        cfg.kv_format = parse_kv_format(need("--kv-format"));
      } else if (a == "--save-ckpt") {
        save_ckpt = need("--save-ckpt");
      } else if (a == "--load-ckpt") {
        load_ckpt = need("--load-ckpt");
      } else if (a == "--inspect-ckpt") {
        inspect_ckpt = need("--inspect-ckpt");
      } else if (a == "--json") {
        json_out = true;
      } else {
        throw std::invalid_argument("unknown argument: " + a);
      }
    }

    if (!inspect_ckpt.empty()) {
      const auto info = ingine::portable::inspect_portable_kv_checkpoint(inspect_ckpt);
      std::cout << inspect_to_json(info).dump(2) << '\n';
      if (model_dir.empty()) return 0;
    }

    if (model_dir.empty()) {
      print_usage(argv[0]);
      return 2;
    }

    nlohmann::ordered_json messages = nlohmann::ordered_json::array();
    if (!messages_json_arg.empty()) {
      if (!messages_json_arg.empty() && messages_json_arg[0] == '@') {
        std::ifstream in(messages_json_arg.substr(1), std::ios::binary);
        if (!in) throw std::runtime_error("cannot open messages file: " + messages_json_arg.substr(1));
        messages = nlohmann::ordered_json::parse(in);
      } else {
        messages = nlohmann::ordered_json::parse(messages_json_arg);
      }
    } else {
      if (!system_prompt.empty()) {
        messages.push_back({{"role", "system"}, {"content", system_prompt}});
      }
      messages.push_back({{"role", "user"}, {"content", has_prompt_arg ? prompt : std::string("Hello")}});
      if (!assistant_prev.empty() || !user_next.empty()) {
        messages.push_back({{"role", "assistant"}, {"content", assistant_prev}});
        if (!user_next.empty()) {
          messages.push_back({{"role", "user"}, {"content", user_next}});
        }
      }
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    auto engine = ingine::portable::PortableEngine::load(model_dir, cfg);
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    ingine::portable::PortableState state = engine->make_state(cfg.max_ctx);

    std::string cli_resume_status = "none";
    std::string cli_resume_reason;
    if (!load_ckpt.empty()) {
      if (!fs::is_regular_file(load_ckpt)) {
        throw std::runtime_error("kv_checkpoint: file does not exist: " + load_ckpt.string());
      }
      ingine::text::ChatOptions opts;
      const bool want_thinking = (thinking != "none" && thinking != "off");
      opts.enable_thinking = want_thinking;
      opts.reasoning_effort = want_thinking ? nlohmann::ordered_json(thinking) : nlohmann::ordered_json("none");
      const auto rendered = engine->chat_format().render(messages, nullptr, opts);
      const auto load_res = engine->try_load_kv_checkpoint(state, rendered.ids, load_ckpt);
      if (load_res.loaded) {
        cli_resume_status = "resumed";
        if (!json_out) {
          std::cerr << "[kv-resume] loaded pos=" << load_res.pos << " from " << load_ckpt << "\n";
        }
      } else {
        state.reset();
        cli_resume_status = "cold_restart";
        cli_resume_reason = load_res.reject_reason;
        std::cerr << "[kv-resume] ineligible checkpoint (" << load_res.reject_reason
                  << "); performing cold restart from pos=0\n";
      }
    }

    std::string reasoning_accum;
    std::string content_accum;
    bool printed_thinking_hdr = false;
    bool printed_content_hdr = false;

    const auto stats = engine->generate_chat(
        state,
        messages,
        thinking,
        max_tokens,
        sampling,
        [&](const ingine::text::Delta& d, double) {
          if (!d.reasoning_content.empty()) {
            reasoning_accum += d.reasoning_content;
            if (!json_out) {
              if (!printed_thinking_hdr) {
                std::cout << "<thinking>\n";
                printed_thinking_hdr = true;
              }
              std::cout << d.reasoning_content << std::flush;
            }
          }
          if (!d.content.empty()) {
            content_accum += d.content;
            if (!json_out) {
              if (printed_thinking_hdr && !printed_content_hdr) {
                std::cout << "\n</thinking>\n";
              }
              printed_content_hdr = true;
              std::cout << d.content << std::flush;
            }
          }
          return true;
        },
        nullptr,
        save_ckpt);

    if (!json_out) {
      if (printed_thinking_hdr && !printed_content_hdr) {
        std::cout << "\n</thinking>\n";
      }
      std::cout << "\n";
    }

    const std::string eff_resume_status =
        (cli_resume_status != "none") ? cli_resume_status : stats.kv_resume_status;
    const std::string eff_resume_reason =
        (cli_resume_status == "cold_restart") ? cli_resume_reason : stats.kv_resume_reason;

    nlohmann::ordered_json summary = {
        {"backend", stats.backend_name},
        {"device", stats.device_name},
        {"load_ms", load_ms},
        {"prompt_tokens", stats.prompt_tokens},
        {"reused_kv_tokens", stats.reused_kv_tokens},
        {"generated_tokens", stats.generated_tokens},
        {"prefill_ms", stats.prefill_ms},
        {"decode_ms", stats.decode_ms},
        {"decode_tok_s", stats.decode_tok_s},
        {"kv_cursor_pos", stats.kv_cursor_pos},
        {"kv_last_full", stats.kv_last_full},
        {"kv_format", kv_format_name(stats.kv_format)},
        {"kv_resume_status", eff_resume_status},
        {"kv_resume_reason", eff_resume_reason},
        {"expert_cache_hits", stats.expert_cache_hits},
        {"expert_cache_misses", stats.expert_cache_misses},
        {"expert_disk_read_bytes", stats.expert_disk_read_bytes},
        {"expert_cache_resident_bytes", stats.expert_cache_resident_bytes},
        {"stage_embed_ms", stats.stage_embed_ms},
        {"stage_dense_ms", stats.stage_dense_ms},
        {"stage_attn_ms", stats.stage_attn_ms},
        {"stage_moe_fetch_ms", stats.stage_moe_fetch_ms},
        {"stage_moe_upload_ms", stats.stage_moe_upload_ms},
        {"stage_moe_gpu_ms", stats.stage_moe_gpu_ms},
        {"stage_unembed_ms", stats.stage_unembed_ms},
        {"stage_misc_ms", stats.stage_misc_ms},
        {"decode_stage_embed_ms", stats.decode_stage_embed_ms},
        {"decode_stage_dense_ms", stats.decode_stage_dense_ms},
        {"decode_stage_attn_ms", stats.decode_stage_attn_ms},
        {"decode_stage_moe_fetch_ms", stats.decode_stage_moe_fetch_ms},
        {"decode_stage_moe_upload_ms", stats.decode_stage_moe_upload_ms},
        {"decode_stage_moe_gpu_ms", stats.decode_stage_moe_gpu_ms},
        {"decode_stage_unembed_ms", stats.decode_stage_unembed_ms},
        {"decode_stage_misc_ms", stats.decode_stage_misc_ms},
        {"decode_expert_cache_hits", stats.decode_expert_cache_hits},
        {"decode_expert_cache_misses", stats.decode_expert_cache_misses},
        {"decode_expert_disk_read_bytes", stats.decode_expert_disk_read_bytes},
        {"finish_reason", stats.finish_reason},
        {"checkpoint_saved", stats.checkpoint_saved},
        {"reasoning_content", reasoning_accum},
        {"content", content_accum},
    };
    if (json_out) {
      std::cout << summary.dump(2) << '\n';
    } else {
      std::cerr << "[stats] backend=" << stats.backend_name
                << " prompt_tok=" << stats.prompt_tokens
                << " reused_kv=" << stats.reused_kv_tokens
                << " gen_tok=" << stats.generated_tokens
                << " prefill_ms=" << stats.prefill_ms
                << " decode_ms=" << stats.decode_ms
                << " tok_s=" << stats.decode_tok_s
                << " kv_last_full=" << (stats.kv_last_full ? "true" : "false")
                << " finish=" << stats.finish_reason << '\n';
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ingine-portable-cli error: " << e.what() << '\n';
    return 1;
  }
}
