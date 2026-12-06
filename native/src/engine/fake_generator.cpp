#include "engine/fake_generator.h"

#include "text/chat.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <optional>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

namespace ingine::engine {
namespace {

constexpr std::string_view kMessageModel = text::MESSAGE_MODEL;
constexpr std::string_view kMessageUser = text::MESSAGE_USER;
constexpr std::string_view kContentText = text::CONTENT_TEXT;
constexpr std::string_view kContentThinking = text::CONTENT_THINKING;
constexpr std::string_view kContentInvokeToolJson = text::CONTENT_INVOKE_TOOL_JSON;
constexpr std::string_view kEndMessage = text::END_MESSAGE;
constexpr std::string_view kEndSampling = text::END_SAMPLING;

// Python's str \s (ASCII part, plus the \x1c-\x1f separators).
bool is_space(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f); }
// Python's str \w: ASCII letters, digits and '_'; every non-ASCII byte counts as part of a word character.
bool is_word(unsigned char c) { return std::isalnum(c) || c == '_' || c >= 0x80; }

// Number of Unicode code points (Python len) of UTF-8 text.
size_t code_points(std::string_view s) {
  return std::count_if(s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; });
}

// re.fullmatch(r"\s*call\s+(\w+)\s*(\{.*\})?\s*", s, re.S): {name, args-or-empty}.
std::optional<std::pair<std::string, std::string>> match_call(std::string_view s) {
  size_t i = 0;
  while (i < s.size() && is_space(s[i])) ++i;
  if (s.substr(i, 4) != "call") return std::nullopt;
  i += 4;
  const size_t ws = i;
  while (i < s.size() && is_space(s[i])) ++i;
  if (i == ws) return std::nullopt;
  const size_t name0 = i;
  while (i < s.size() && is_word(s[i])) ++i;
  if (i == name0) return std::nullopt;
  std::string name(s.substr(name0, i - name0));
  while (i < s.size() && is_space(s[i])) ++i;
  size_t end = s.size();
  while (end > i && is_space(s[end - 1])) --end;
  std::string_view rest = s.substr(i, end - i);
  if (rest.empty()) return std::pair{std::move(name), std::string()};
  if (rest.size() >= 2 && rest.front() == '{' && rest.back() == '}') return std::pair{std::move(name), std::string(rest)};
  return std::nullopt;
}

}  // namespace

FakeGenerator::FakeGenerator(const text::Tokenizer& tokenizer, std::string model_id, int max_model_len,
                             Responder responder, double token_delay, int loop_passes,
                             model::KvCacheMode kv_cache_mode, bool allow_last_full)
    : tokenizer_(tokenizer),
      model_id_(std::move(model_id)),
      max_model_len_(max_model_len),
      loop_passes_(loop_passes),
      responder_(std::move(responder)),
      token_delay_(token_delay),
      kv_cache_mode_(kv_cache_mode) {
  if (loop_passes_ < 1 || loop_passes_ > 8) {
    throw std::invalid_argument("loop_passes must be in 1..8");
  }
  const bool can_last_full = allow_last_full && (loop_passes_ == 3);
  if (kv_cache_mode_ == model::KvCacheMode::LastFull && !can_last_full) {
    if (loop_passes_ != 3) {
      throw std::invalid_argument("--loop-passes != 3 is not supported with --kv-cache-mode last_full");
    }
    throw std::invalid_argument("--kv-cache-mode last_full is not supported with this worker configuration");
  }
  if (can_last_full) {
    supported_kv_cache_modes_ = {model::KvCacheMode::PerPass, model::KvCacheMode::LastFull};
  } else {
    supported_kv_cache_modes_ = {model::KvCacheMode::PerPass};
  }
}

void FakeGenerator::set_kv_cache_mode(model::KvCacheMode mode) {
  if (mode == model::KvCacheMode::LastFull && loop_passes_ != 3) {
    throw std::invalid_argument("--loop-passes != 3 is not supported with --kv-cache-mode last_full");
  }
  kv_cache_mode_ = mode;
}

std::string FakeGenerator::echo(std::span<const int32_t> prompt_ids) const {
  const std::string text = tokenizer_.decode(prompt_ids);
  if (!tokenizer_.token_id(kMessageModel).has_value() && tokenizer_.token_id("<|im_start|>").has_value() &&
      tokenizer_.token_id("<|im_end|>").has_value() && tokenizer_.token_id("<think>").has_value() &&
      tokenizer_.token_id("</think>").has_value() && tokenizer_.token_id("<tool_call>").has_value() &&
      tokenizer_.token_id("</tool_call>").has_value()) {
    const std::string qwen_open = "<|im_start|>user\n";
    const std::string qwen_end = "<|im_end|>";
    std::string last;
    for (size_t pos = 0;;) {
      const size_t a = text.find(qwen_open, pos);
      if (a == std::string::npos) break;
      const size_t b = text.find(qwen_end, a + qwen_open.size());
      if (b == std::string::npos) break;
      last = text.substr(a + qwen_open.size(), b - a - qwen_open.size());
      pos = b + qwen_end.size();
    }
    const bool no_thinking = text.ends_with("</think>\n\n");
    const bool prefilled_think = text.ends_with("<think>\n");
    std::string out;
    if (auto call = match_call(last)) {
      auto& [name, args_text] = *call;
      const nlohmann::ordered_json args = nlohmann::ordered_json::parse(args_text.empty() ? "{}" : args_text);
      if (!no_thinking) {
        if (!prefilled_think) out += "<think>\n";
        out += "Calling " + name + ".</think>\n";
      }
      out += "<tool_call>\n<function=" + name + ">\n";
      if (args.is_object()) {
        for (const auto& [k, v] : args.items()) {
          const std::string vs = v.is_string()
                                     ? v.get<std::string>()
                                     : v.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
          out += "<parameter=" + k + ">\n" + vs + "\n</parameter>\n";
        }
      }
      out += "</function>\n</tool_call>" + qwen_end;
      return out;
    }
    if (!no_thinking) {
      if (!prefilled_think) out += "<think>\n";
      out += "The user wrote " + std::to_string(code_points(last)) + " characters.</think>\n\n";
    }
    out += "You said: " + last + qwen_end;
    return out;
  }
  // re.findall(r"<\|message_user\|><\|content_text\|>(.*?)<\|end_message\|>", text, re.S)[-1]
  std::string open = std::string(kMessageUser) + std::string(kContentText);
  std::string last;
  for (size_t pos = 0;;) {
    const size_t a = text.find(open, pos);
    if (a == std::string::npos) break;
    const size_t b = text.find(kEndMessage, a + open.size());
    if (b == std::string::npos) break;
    last = text.substr(a + open.size(), b - a - open.size());
    pos = b + kEndMessage.size();
  }
  std::string out;
  if (auto call = match_call(last)) {
    auto& [name, args_text] = *call;
    nlohmann::ordered_json body = {{"name", name},
                                   {"args", nlohmann::ordered_json::parse(args_text.empty() ? "{}" : args_text)}};
    out.append(kMessageModel).append(kContentThinking).append("Calling ").append(name).append(".");
    out.append(kEndMessage).append(kMessageModel).append(name).append(kContentInvokeToolJson);
    out.append(body.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace));
    out.append(kEndMessage).append(kEndSampling);
    return out;
  }
  std::string answer = "You said: " + last;
  answer.append(kEndMessage).append(kEndSampling);
  const std::string no_thinking = std::string(kMessageModel) + std::string(kContentText);
  if (text.ends_with(no_thinking)) return answer;  // thinking disabled by prefill
  out.append(kMessageModel).append(kContentThinking).append("The user wrote ");
  out.append(std::to_string(code_points(last))).append(" characters.").append(kEndMessage);
  out.append(kMessageModel).append(kContentText).append(answer);
  return out;
}

void FakeGenerator::set_prefill_stats_hook(PrefillStatsFn hook) {
  std::lock_guard lock(mutex_);
  prefill_stats_hook_ = std::move(hook);
}

model::GenerateStats FakeGenerator::warm_start(const model::Prompt& full_prompt, const model::Sampling& sampling) {
  if (full_prompt.ids.empty()) {
    throw std::invalid_argument("warm_start: prompt is empty");
  }
  if (full_prompt.bypass_prefix_cache) {
    throw std::invalid_argument("warm_start: prefix cache bypass requested");
  }
  if (!full_prompt.images.empty()) {
    throw std::invalid_argument("warm_start: images are not supported in startup warm-start prompts");
  }
  if (int(full_prompt.ids.size()) >= max_model_len_) {
    throw std::invalid_argument("warm_start: prompt of " + std::to_string(full_prompt.ids.size()) +
                                " tokens leaves no generation room within max_ctx " +
                                std::to_string(max_model_len_));
  }
  if (sampling.persona && sampling.persona->bypasses_prefix_reuse()) {
    throw std::invalid_argument("warm_start: default persona bypasses prefix cache reuse");
  }
  const std::string persona_fp =
      (sampling.persona && !sampling.persona->is_unhooked()) ? sampling.persona->fingerprint_sha256 : std::string{};
  {
    std::lock_guard lock(mutex_);
    warmed_ids_.assign(full_prompt.ids.begin(), full_prompt.ids.end());
    warmed_namespace_ = full_prompt.cache_namespace;
    warmed_persona_fp_ = persona_fp;
    Call c;
    c.prompt_ids = warmed_ids_;
    c.max_new_tokens = 0;
    c.sampling = sampling;
    c.root_prefix_tokens = full_prompt.root_prefix_tokens;
    c.cache_namespace = full_prompt.cache_namespace;
    c.bypass_prefix_cache = full_prompt.bypass_prefix_cache;
    c.pre_think_prefix_tokens = full_prompt.pre_think_prefix_tokens;
    c.done = true;
    warm_start_calls_.push_back(std::move(c));
  }
  model::GenerateStats stats;
  stats.prompt_tokens = int(full_prompt.ids.size());
  stats.reuse = model::Reuse::None;
  stats.reused_tokens = 0;
  stats.restored_bytes = 0ull;
  return stats;
}

model::GenerateStats FakeGenerator::generate(const model::Prompt& full_prompt, int max_new_tokens,
                                             const model::Sampling& sampling, std::span<const int32_t> stop_ids,
                                             const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                             const model::PrefillCallback& on_prefill) {
  if (sampling.logit_masker && !supports_logit_masker_) {
    throw std::invalid_argument("this generator does not support token-level logit_masker constrained decoding");
  }
  const std::span<const int32_t> prompt = full_prompt.ids;
  const model::ElasticKvAdmission kv_adm = check_kv_admission(int(prompt.size()), max_new_tokens);
  if (kv_adm.decision == model::ElasticKvDecision::Refuse) {
    throw std::invalid_argument(kv_adm.error);
  }
  int image_tokens = 0;
  for (const model::PromptImage& image : full_prompt.images) image_tokens += image.tokens();
  Output reply = responder_ ? responder_(prompt) : Output(echo(prompt));
  std::vector<int32_t> out = std::holds_alternative<std::string>(reply)
                                 ? tokenizer_.encode(std::get<std::string>(reply), /*special=*/true)
                                 : std::get<std::vector<int32_t>>(std::move(reply));
  size_t index;
  PrefillStatsFn hook;
  LogitsResponder logits_fn;
  model::NgramDraftConfig base_nd_cfg;
  std::shared_ptr<const model::NgramCorpusRing> corpus_ring;
  std::string corpus_tok_sha;
  bool has_ngram_cap = false;
  bool has_ple_active = false;
  std::vector<int32_t> warmed_ids;
  std::string warmed_ns;
  std::string warmed_persona_fp;
  {
    std::lock_guard lock(mutex_);
    index = calls_.size();
    calls_.push_back(Call{std::vector<int32_t>(prompt.begin(), prompt.end()), max_new_tokens, sampling,
                          int(full_prompt.images.size()), image_tokens, full_prompt.root_prefix_tokens,
                          full_prompt.cache_namespace, full_prompt.bypass_prefix_cache,
                          full_prompt.pre_think_prefix_tokens});
    hook = prefill_stats_hook_;
    logits_fn = logits_responder_;
    base_nd_cfg = ngram_draft_cfg_;
    corpus_ring = ngram_corpus_ring_;
    corpus_tok_sha = ngram_corpus_tokenizer_sha256_;
    has_ngram_cap = supports_ngram_draft_ || (corpus_ring != nullptr);
    has_ple_active = supports_ple_overlay_ && ple_overlay_status_.active;
    warmed_ids = warmed_ids_;
    warmed_ns = warmed_namespace_;
    warmed_persona_fp = warmed_persona_fp_;
  }
  model::GenerateStats stats;
  stats.prompt_tokens = int(prompt.size());
  stats.image_tokens = image_tokens;
  stats.kv_mode = kv_adm.kv_mode;
  stats.kv_warning = kv_adm.warning;
  if (kv_adm.use_elastic) stats.elastic_parked_ram_bytes = kv_adm.estimated_host_ram_bytes;
  if (hook) {
    hook(prompt, stats);
  } else if (!warmed_ids.empty() && !full_prompt.bypass_prefix_cache &&
             !(sampling.persona && sampling.persona->bypasses_prefix_reuse())) {
    const std::string req_persona_fp =
        (sampling.persona && !sampling.persona->is_unhooked()) ? sampling.persona->fingerprint_sha256 : std::string{};
    if (full_prompt.cache_namespace == warmed_ns && req_persona_fp == warmed_persona_fp &&
        prompt.size() >= warmed_ids.size() &&
        std::equal(warmed_ids.begin(), warmed_ids.end(), prompt.begin())) {
      stats.reuse = (index == 0 && prompt.size() > warmed_ids.size()) ? model::Reuse::Extend
                                                                      : model::Reuse::RootCheckpoint;
      stats.reused_tokens = int(warmed_ids.size());
      stats.restored_bytes = 0ull;
    }
  }
  if (on_prefill) on_prefill(stats);

  const bool masker_blocks_ngram = sampling.logit_masker && !sampling.logit_masker->allows_ngram_draft();
  if (has_ngram_cap && !sampling.disable_ngram_draft && !masker_blocks_ngram) {
    ngram_draft_calls_.fetch_add(1, std::memory_order_relaxed);
  }
  if (has_ple_active && !sampling.disable_ple_overlay) {
    ple_overlay_calls_.fetch_add(1, std::memory_order_relaxed);
  }
  model::StopChannelTracker stop_tracker(sampling.stop_channel);
  stop_tracker.prime(prompt);
  model::LoopDetectorConfig loop_cfg = sampling.loop_guard;
  loop_cfg.backend_supports_ban = true;
  loop_cfg.backend_supports_rollback = supports_kv_rollback_;
  model::ExactTokenLoopDetector loop_det(loop_cfg);
  model::TokenTextClassifier text_cls;
  std::optional<int32_t> pending_ban;
  auto pick_escape_token = [&](int32_t banned) -> int32_t {
    if (loop_ban_escape_token_.has_value() && *loop_ban_escape_token_ != banned) {
      return *loop_ban_escape_token_;
    }
    const int V = int(tokenizer_.vocab_size());
    for (const char* cand : {".", " ", "!", "?", "ok"}) {
      const auto enc = tokenizer_.encode(cand, false);
      if (enc.size() == 1 && enc[0] != banned &&
          std::find(stop_ids.begin(), stop_ids.end(), enc[0]) == stop_ids.end()) {
        return enc[0];
      }
    }
    for (int32_t id = 0; id < V; ++id) {
      if (id != banned && !tokenizer_.is_special(id) &&
          std::find(stop_ids.begin(), stop_ids.end(), id) == stop_ids.end()) {
        return id;
      }
    }
    return banned;
  };
  auto check_loop = [&](int32_t tok) -> bool {
    if (!loop_cfg.enabled()) return false;
    const model::LoopTokenContext ctx =
        text_cls.classify(tokenizer_.token_bytes(tok), stop_tracker.in_thinking());
    const model::LoopStepDecision dec = loop_det.push(tok, ctx);
    if (!dec.triggered) return false;
    ++stats.loop_events;
    stats.loop_witness = dec.witness;
    stats.loop_bans_applied = loop_det.bans_applied();
    stats.loop_rollbacks_applied = loop_det.rollbacks_applied();
    if (dec.should_rollback) {
      loop_det.rollback(dec.rollback_to_generated_len);
    }
    if (dec.ban_token.has_value()) {
      pending_ban = dec.ban_token;
    }
    if (dec.should_stop) {
      stats.stopped_by_loop = true;
      return true;
    }
    return false;
  };
  const size_t limit = size_t(std::max(max_new_tokens, 0));
  bool cancelled = false;
  int yielded = 0;

  auto emit_fake_logprob = [&](int step_idx, int32_t chosen, std::span<const std::uint32_t> mask_words) {
    if (!sampling.logprobs || !sampling.on_logprob) return;
    if (logits_fn) {
      const std::vector<float> logits = logits_fn(prompt, step_idx, chosen);
      sampling.on_logprob(model::compute_token_logprob(logits, chosen, sampling.top_logprobs,
                                                       sampling.banned_tokens, mask_words));
      return;
    }
    // Deterministic calibrated synthetic logprobs (valid log-softmax: lp <= 0, sum exp(lp) <= 1).
    const int V = std::max(1, static_cast<int>(tokenizer_.vocab_size()));
    const int want_k = std::clamp(sampling.top_logprobs, 0, model::kMaxTopLogprobs);
    const int pool_n = std::min(V, std::max(want_k + 4, 8));
    std::vector<int32_t> ids;
    ids.reserve(static_cast<size_t>(pool_n));
    ids.push_back(chosen);
    std::uint64_t h = 0x9e3779b97f4a7c15ull ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(chosen)) * 0xbf58476d1ce4e5b9ull) ^
                      (static_cast<std::uint64_t>(step_idx + 1) * 0x94d049bb133111ebull);
    for (int tries = 0; static_cast<int>(ids.size()) < pool_n && tries < pool_n * 8; ++tries) {
      h ^= h >> 30;
      h *= 0xbf58476d1ce4e5b9ull;
      h ^= h >> 27;
      h *= 0x94d049bb133111ebull;
      h ^= h >> 31;
      const int32_t cand = static_cast<int32_t>(h % static_cast<std::uint64_t>(V));
      if (cand == chosen) continue;
      if (model::detail::is_token_banned_or_masked(cand, sampling.banned_tokens, mask_words)) continue;
      if (std::find(ids.begin(), ids.end(), cand) != ids.end()) continue;
      ids.push_back(cand);
    }
    std::vector<double> scores(ids.size(), 0.0);
    scores[0] = 3.2;
    for (size_t j = 1; j < ids.size(); ++j) {
      scores[j] = 3.2 - 1.1 - 0.55 * static_cast<double>(j - 1);
    }
    double max_s = scores[0];
    double sum_exp = 0.0;
    for (double s : scores) sum_exp += std::exp(s - max_s);
    const double log_z = max_s + std::log(sum_exp);

    model::TokenLogprob lp;
    lp.token_id = chosen;
    lp.logprob = static_cast<float>(scores[0] - log_z);
    if (want_k > 0) {
      const int k_out = std::min(want_k, static_cast<int>(ids.size()));
      lp.top_logprobs.reserve(static_cast<size_t>(k_out));
      for (int j = 0; j < k_out; ++j) {
        lp.top_logprobs.push_back(
            model::TopLogprobEntry{ids[static_cast<size_t>(j)], static_cast<float>(scores[static_cast<size_t>(j)] - log_z)});
      }
    }
    sampling.on_logprob(std::move(lp));
  };

  model::NgramDraftConfig eff_nd_cfg = base_nd_cfg;
  if (sampling.ngram_draft_policy.has_value()) {
    eff_nd_cfg.policy = *sampling.ngram_draft_policy;
  } else if (corpus_ring != nullptr && !sampling.disable_ngram_draft &&
             eff_nd_cfg.policy == model::NgramDraftPolicy::ForceOff) {
    eff_nd_cfg.policy = model::NgramDraftPolicy::Auto;
  }
  const auto eff_corpus_ring = sampling.ngram_corpus_ring ? sampling.ngram_corpus_ring : corpus_ring;
  const std::string& eff_tok_sha =
      sampling.ngram_corpus_ring ? sampling.ngram_tokenizer_sha256 : corpus_tok_sha;
  const bool track_ngram = eff_nd_cfg.enabled() && !sampling.disable_ngram_draft && !masker_blocks_ngram;
  model::SuffixNgramDrafter ngram_drafter(track_ngram ? eff_nd_cfg : model::NgramDraftConfig{},
                                          eff_corpus_ring, eff_tok_sha, sampling.dual_polarity_state_hash);
  if (track_ngram && corpus_ring && eff_corpus_ring.get() != corpus_ring.get()) {
    ngram_drafter.set_pack_corpus(corpus_ring, corpus_tok_sha);
  }
  if (track_ngram) {
    ngram_drafter.prime(prompt);
  }

  std::uint64_t masked_tokens_count = 0;
  std::uint64_t steps_saved = 0;

  if (masker_blocks_ngram) {
    // Honor grammar/JSON-Schema token-level constrained decoding mask on FakeGenerator (exact existing path).
    model::TokenMasker& masker = *sampling.logit_masker;
    const int V = std::min(masker.vocab_size(), int(tokenizer_.vocab_size()));
    const size_t words = (size_t(V) + 31u) / 32u;
    std::vector<std::uint32_t> mask(words, 0u);
    auto bit_ok = [&](int32_t id) {
      return id >= 0 && id < V && ((mask[size_t(id) >> 5u] >> (uint32_t(id) & 31u)) & 1u) != 0u;
    };
    const int32_t end_msg = tokenizer_.token_id(kEndMessage).value_or(-1);
    const int32_t end_samp = tokenizer_.token_id(kEndSampling).value_or(-1);
    size_t src_i = 0;
    for (size_t step = 0; step < limit; ++step) {
      int32_t chosen = -1;
      bool masked_now = false;
      if (!masker.is_active()) {
        if (src_i >= out.size()) break;
        chosen = out[src_i++];
      } else {
        std::fill(mask.begin(), mask.end(), 0u);
        const bool masked = masker.fill_mask(mask.data(), words);
        masked_now = masked;
        if (!masked) {
          if (src_i >= out.size()) break;
          chosen = out[src_i++];
        } else if (src_i < out.size() && bit_ok(out[src_i])) {
          chosen = out[src_i++];
        } else {
          // Deterministically pick a valid minimal token allowed by the FSM bitmask.
          if (end_samp >= 0 && bit_ok(end_samp)) {
            chosen = end_samp;
          } else if (end_msg >= 0 && bit_ok(end_msg)) {
            chosen = end_msg;
          } else {
            // Prefer closing quotes before structural delimiters so open strings terminate immediately.
            static constexpr const char* kPrefs[] = {"\"", "}", "]", ":", ",", "{", "[", "0", "true", "false", "null", "a"};
            for (const char* p : kPrefs) {
              const auto enc = tokenizer_.encode(p, false);
              if (enc.size() == 1 && bit_ok(enc[0])) {
                chosen = enc[0];
                break;
              }
            }
            if (chosen < 0) {
              for (int32_t id = 0; id < V; ++id) {
                if (bit_ok(id)) {
                  const std::string b = tokenizer_.token_bytes(id);
                  if (!b.empty() && b.size() == 1 && static_cast<unsigned char>(b[0]) >= 0x20 &&
                      static_cast<unsigned char>(b[0]) < 0x7f) {
                    chosen = id;
                    break;
                  }
                }
              }
            }
            if (chosen < 0) {
              for (int32_t id = 0; id < V; ++id) {
                if (bit_ok(id)) {
                  chosen = id;
                  break;
                }
              }
            }
          }
        }
      }
      if (chosen < 0) break;
      if (pending_ban.has_value() && chosen == *pending_ban && sampling.forced.empty()) {
        const int32_t esc = pick_escape_token(*pending_ban);
        if (bit_ok(esc)) chosen = esc;
      }
      pending_ban.reset();
      emit_fake_logprob(static_cast<int>(step), chosen,
                        masked_now ? std::span<const std::uint32_t>(mask) : std::span<const std::uint32_t>{});
      masker.advance(chosen);
      if (token_delay_ > 0) std::this_thread::sleep_for(std::chrono::duration<double>(token_delay_));
      {
        std::lock_guard lock(mutex_);
        calls_[index].yielded = ++yielded;
      }
      const bool more = on_tokens(std::span<const int32_t>(&chosen, 1));
      if (stop_tracker.should_stop(chosen, stop_ids) || check_loop(chosen)) break;
      if (!more) {
        cancelled = int(step) + 1 < max_new_tokens;
        break;
      }
    }
  } else {
    model::TokenMasker* dp_masker = sampling.logit_masker.get();
    const int V = dp_masker ? std::min(dp_masker->vocab_size(), int(tokenizer_.vocab_size()))
                            : int(tokenizer_.vocab_size());
    const size_t words = (size_t(std::max(1, V)) + 31u) / 32u;
    std::vector<std::uint32_t> mask(words, 0u);
    auto bit_ok = [&](int32_t id) {
      return id >= 0 && id < V && ((mask[size_t(id) >> 5u] >> (uint32_t(id) & 31u)) & 1u) != 0u;
    };
    auto pick_unmasked_escape = [&](int32_t banned) -> int32_t {
      if (loop_ban_escape_token_.has_value() && *loop_ban_escape_token_ != banned && bit_ok(*loop_ban_escape_token_)) {
        return *loop_ban_escape_token_;
      }
      for (const char* cand : {".", " ", "_", "!", "?", "ok"}) {
        const auto enc = tokenizer_.encode(cand, false);
        if (enc.size() == 1 && enc[0] != banned && bit_ok(enc[0]) &&
            std::find(stop_ids.begin(), stop_ids.end(), enc[0]) == stop_ids.end()) {
          return enc[0];
        }
      }
      for (int32_t id = 0; id < V; ++id) {
        if (id != banned && bit_ok(id) && !tokenizer_.is_special(id) &&
            std::find(stop_ids.begin(), stop_ids.end(), id) == stop_ids.end()) {
          return id;
        }
      }
      return banned;
    };

    auto resolve_step_token = [&](int step_idx, int32_t raw_tok, bool& masked_now) -> int32_t {
      masked_now = false;
      int32_t chosen = raw_tok;
      if (dp_masker && dp_masker->is_active()) {
        std::fill(mask.begin(), mask.end(), 0u);
        masked_now = dp_masker->fill_mask(mask.data(), words);
        if (masked_now) {
          if (logits_fn) {
            // Exact -inf logit masking: select argmax strictly over unmasked, non-banned vocab tokens.
            const std::vector<float> logits = logits_fn(prompt, step_idx, raw_tok);
            const int lim_v = std::min(V, static_cast<int>(logits.size()));
            int32_t best_id = -1;
            float best_v = -std::numeric_limits<float>::infinity();
            for (int32_t v = 0; v < lim_v; ++v) {
              if (!bit_ok(v)) continue;
              if (model::detail::is_token_banned_or_masked(v, sampling.banned_tokens, nullptr, 0)) continue;
              const float lv = logits[static_cast<size_t>(v)];
              if (!std::isfinite(lv)) continue;
              if (best_id < 0 || lv > best_v) {
                best_v = lv;
                best_id = v;
              }
            }
            if (best_id >= 0) {
              if (!bit_ok(raw_tok) || best_id != raw_tok) ++masked_tokens_count;
              chosen = best_id;
            }
          } else if (!bit_ok(raw_tok)) {
            ++masked_tokens_count;
            chosen = pick_unmasked_escape(raw_tok);
          }
        }
      }
      if (pending_ban.has_value() && chosen == *pending_ban && sampling.forced.empty()) {
        const int32_t esc = masked_now ? pick_unmasked_escape(*pending_ban) : pick_escape_token(*pending_ban);
        if (!masked_now || bit_ok(esc)) chosen = esc;
      }
      pending_ban.reset();
      return chosen;
    };

    auto commit_one_token = [&](int step_idx, int32_t tok, bool masked_now) -> bool {
      emit_fake_logprob(step_idx, tok,
                        masked_now ? std::span<const std::uint32_t>(mask) : std::span<const std::uint32_t>{});
      if (dp_masker) dp_masker->advance(tok);
      if (track_ngram) ngram_drafter.append(tok);
      {
        std::lock_guard lock(mutex_);
        calls_[index].yielded = ++yielded;
      }
      const bool more = on_tokens(std::span<const int32_t>(&tok, 1));
      if (stop_tracker.should_stop(tok, stop_ids) || check_loop(tok)) return false;
      if (!more) {
        cancelled = yielded < max_new_tokens;
        return false;
      }
      return true;
    };

    std::array<int32_t, model::kNgramDraftMaxGamma> dbuf{};
    size_t src_i = 0;
    while (size_t(yielded) < limit && src_i < out.size()) {
      const size_t rem = std::min(limit - size_t(yielded), out.size() - src_i);
      const int k = (track_ngram && rem >= 2)
                        ? ngram_drafter.propose(std::min<int>(static_cast<int>(rem - 1), model::kNgramDraftMaxGamma),
                                                dbuf, 1)
                        : 0;
      if (k > 0) {
        // One single verification forward step covers all accepted drafts + bonus/correction token.
        if (token_delay_ > 0) std::this_thread::sleep_for(std::chrono::duration<double>(token_delay_));
        int acc = 0;
        bool keep_going = true;
        bool all_matched = true;
        for (int j = 0; j < k && size_t(yielded) < limit && src_i < out.size(); ++j) {
          bool masked_now = false;
          const int32_t tgt = resolve_step_token(yielded, out[src_i++], masked_now);
          const bool matched = (tgt == dbuf[static_cast<size_t>(j)]);
          if (matched) ++acc;
          keep_going = commit_one_token(yielded, tgt, masked_now);
          if (!matched) {
            all_matched = false;
            break;
          }
          if (!keep_going) {
            all_matched = false;
            break;
          }
        }
        if (all_matched && keep_going && size_t(yielded) < limit && src_i < out.size()) {
          // Bonus token emitted in the same speculative verification pass (zero extra forward step).
          bool masked_now = false;
          const int32_t bonus = resolve_step_token(yielded, out[src_i++], masked_now);
          keep_going = commit_one_token(yielded, bonus, masked_now);
        }
        ngram_drafter.record_verification(k, acc);
        stats.spec_rounds += 1;
        stats.spec_accepted += acc;
        steps_saved += static_cast<std::uint64_t>(acc);
        if (!keep_going) break;
      } else {
        if (token_delay_ > 0) std::this_thread::sleep_for(std::chrono::duration<double>(token_delay_));
        bool masked_now = false;
        const int32_t tok = resolve_step_token(yielded, out[src_i++], masked_now);
        if (!commit_one_token(yielded, tok, masked_now)) break;
      }
    }

    stats.ngram_draft = ngram_drafter.telemetry();
    stats.ngram_draft.single_pass_verify_steps_saved = steps_saved;
    stats.ngram_draft.tombstone_tokens_masked += masked_tokens_count;
    if (dp_masker) {
      if (const auto* dpm = dynamic_cast<const model::DualPolarityTokenMasker*>(dp_masker)) {
        if (!track_ngram) {
          stats.ngram_draft.dual_polarity_lookups = dpm->lookups();
          stats.ngram_draft.tombstone_hits = dpm->tombstone_hits();
        } else if (dpm->tombstone_hits() > stats.ngram_draft.tombstone_hits) {
          stats.ngram_draft.tombstone_hits = dpm->tombstone_hits();
        }
      }
    }
  }
  {
    std::lock_guard lock(mutex_);
    calls_[index].cancelled = cancelled;
    calls_[index].done = true;
  }
  stats.generated_tokens = yielded;
  return stats;
}

std::vector<FakeGenerator::Call> FakeGenerator::calls() const {
  std::lock_guard lock(mutex_);
  return calls_;
}

std::vector<FakeGenerator::Call> FakeGenerator::warm_start_calls() const {
  std::lock_guard lock(mutex_);
  return warm_start_calls_;
}

void FakeGenerator::set_platos_key(std::shared_ptr<const PlatosKey> key) {
  if (key) {
    key->validate_binding(model_id_, model_family_, embedding_dim_, num_tap_layers_, tap_embedding_dim());
  }
  std::lock_guard lock(mutex_);
  platos_key_ = std::move(key);
}

void FakeGenerator::load_platos_key(const std::filesystem::path& safetensors_path,
                                    const std::filesystem::path& metadata_json_path) {
  const int expected = (tap_embedding_dim() == embedding_dim_) ? embedding_dim_ : 0;
  auto key = PlatosKey::load(safetensors_path, metadata_json_path, expected);
  set_platos_key(std::move(key));
}

std::vector<FakeGenerator::EmbeddingCall> FakeGenerator::embedding_calls() const {
  std::lock_guard lock(mutex_);
  return embedding_calls_;
}

model::EmbeddingResult FakeGenerator::embed(const model::EmbeddingRequest& req) {
  if (!supports_embeddings_) {
    throw std::runtime_error("embeddings are disabled on this FakeGenerator");
  }
  if (req.inputs.empty()) {
    throw std::invalid_argument("embed: inputs must not be empty");
  }
  if (req.tap_layer.has_value() && (*req.tap_layer < 0 || *req.tap_layer >= num_tap_layers_)) {
    throw std::invalid_argument("embed: tap_layer " + std::to_string(*req.tap_layer) + " out of range [0, " +
                                std::to_string(num_tap_layers_ - 1) + "]");
  }
  std::shared_ptr<const PlatosKey> pk;
  {
    std::lock_guard lock(mutex_);
    pk = platos_key_;
  }
  if (req.use_platos_key && !pk) {
    throw std::invalid_argument("embed: platos_key requested but no --platos-key is loaded");
  }
  if (req.use_platos_key) {
    pk->validate_request_tap(req.tap_layer);
    pk->validate_request_identity(req.cartridge_id.value_or(""), req.cartridge_sha256.value_or(""));
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int B = static_cast<int>(req.inputs.size());
  const int H = req.tap_layer.has_value() ? tap_embedding_dim() : embedding_dim_;
  if (req.use_platos_key && pk->in_dim() != H) {
    throw std::invalid_argument("embed: platos_key d_in (" + std::to_string(pk->in_dim()) +
                                ") does not match embedding input dim (" + std::to_string(H) + ")");
  }
  const int effective_tap = req.tap_layer.value_or(-1);
  // Deterministic causal per-token synthetic hidden state H(seq, pos, layer, dim):
  // strictly causal (depends only on tokens 0..pos) and sensitive to tap_layer so tests verify pooling + early exit.
  const double layer_phase = effective_tap >= 0 ? static_cast<double>(effective_tap + 1) * 0.37 : 99.13;

  int total_tokens = 0;
  std::vector<float> pooled(static_cast<std::size_t>(B) * static_cast<std::size_t>(H), 0.0f);
  for (int b = 0; b < B; ++b) {
    const auto& seq = req.inputs[static_cast<std::size_t>(b)];
    if (seq.empty()) throw std::invalid_argument("embed: input sequence must not be empty");
    if (static_cast<int>(seq.size()) > max_model_len_) {
      throw std::invalid_argument("embed: input sequence length " + std::to_string(seq.size()) +
                                  " exceeds max_model_len " + std::to_string(max_model_len_));
    }
    total_tokens += static_cast<int>(seq.size());
    const int L = static_cast<int>(seq.size());
    auto token_hidden = [&](int pos, int d) -> double {
      std::uint64_t h = 0x9e3779b97f4a7c15ull ^ static_cast<std::uint64_t>(d + 1) * 0xbf58476d1ce4e5b9ull;
      for (int k = 0; k <= pos; ++k) {
        h ^= static_cast<std::uint64_t>(seq[static_cast<std::size_t>(k)] + 1315423911u) * 0x94d049bb133111ebull;
        h = (h << 13) | (h >> 51);
      }
      const double base = static_cast<double>(static_cast<std::int64_t>(h % 2001ull) - 1000ll) / 1000.0;
      return std::sin(base * 2.5 + layer_phase + static_cast<double>(d) * 0.11);
    };
    float* dst = pooled.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H);
    for (int d = 0; d < H; ++d) {
      if (req.pooling == model::EmbeddingPooling::Cls) {
        dst[d] = static_cast<float>(token_hidden(0, d));
      } else if (req.pooling == model::EmbeddingPooling::LastToken) {
        dst[d] = static_cast<float>(token_hidden(L - 1, d));
      } else {
        double sum = 0.0;
        for (int pos = 0; pos < L; ++pos) sum += token_hidden(pos, d);
        dst[d] = static_cast<float>(sum / static_cast<double>(L));
      }
    }
  }
  const auto t1 = std::chrono::steady_clock::now();

  int out_dim = H;
  std::vector<float> final_flat;
  double pk_seconds = 0.0;
  if (req.use_platos_key) {
    if (req.dimensions.has_value()) {
      throw std::invalid_argument("embed: 'dimensions' cannot be combined with 'platos_key'");
    }
    const auto tp0 = std::chrono::steady_clock::now();
    out_dim = pk->out_dim();
    final_flat.resize(static_cast<std::size_t>(B) * static_cast<std::size_t>(out_dim));
    pk->project_cpu(pooled.data(), B, final_flat.data(), req.normalize);
    pk_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
  } else {
    if (req.dimensions.has_value()) {
      const int d = *req.dimensions;
      if (d <= 0 || d > H) {
        throw std::invalid_argument("embed: dimensions " + std::to_string(d) + " out of range [1, " +
                                    std::to_string(H) + "]");
      }
      if (!matryoshka_dims_.empty() &&
          std::find(matryoshka_dims_.begin(), matryoshka_dims_.end(), d) == matryoshka_dims_.end()) {
        throw std::invalid_argument("embed: dimensions " + std::to_string(d) + " not in matryoshka_dims");
      }
      out_dim = d;
    }
    if (out_dim == H) {
      final_flat = std::move(pooled);
    } else {
      final_flat.resize(static_cast<std::size_t>(B) * static_cast<std::size_t>(out_dim));
      for (int b = 0; b < B; ++b) {
        std::memcpy(final_flat.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(out_dim),
                    pooled.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H),
                    static_cast<std::size_t>(out_dim) * sizeof(float));
      }
    }
    if (req.normalize) l2_normalize_rows_cpu(final_flat.data(), B, out_dim);
  }

  model::EmbeddingResult res;
  res.embeddings.resize(static_cast<std::size_t>(B));
  for (int b = 0; b < B; ++b) {
    const float* row = final_flat.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(out_dim);
    res.embeddings[static_cast<std::size_t>(b)].assign(row, row + out_dim);
  }
  res.stats.total_prompt_tokens = total_tokens;
  res.stats.prefill_seconds = std::chrono::duration<double>(t1 - t0).count();
  res.stats.platos_key_seconds = pk_seconds;
  res.stats.effective_tap_layer = effective_tap;
  res.stats.output_dim = out_dim;
  res.stats.kv_slots_allocated = 0;
  res.stats.lm_head_skipped = true;

  {
    std::lock_guard lock(mutex_);
    embedding_calls_.push_back(EmbeddingCall{req.inputs, req.pooling, req.normalize, req.tap_layer, req.use_platos_key,
                                             req.dimensions, req.prompt_name, res.stats.kv_slots_allocated,
                                             res.stats.lm_head_skipped});
  }
  return res;
}

QsaDecodeStats FakeGenerator::qsa_decode_stats() const {
  std::lock_guard lock(mutex_);
  return qsa_stats_;
}

void FakeGenerator::set_qsa_widen_responder(WidenResponder responder, std::string default_schedule) {
  std::lock_guard lock(mutex_);
  qsa_widen_responder_ = std::move(responder);
  supports_qsa_widen_ = static_cast<bool>(qsa_widen_responder_);
  qsa_widen_default_schedule_ =
      default_schedule.empty() ? QsaWidenSchedule{} : QsaWidenSchedule::parse(default_schedule);
  qsa_stats_ = QsaDecodeStats{};
  qsa_stats_.enabled = supports_qsa_widen_;
  if (!qsa_widen_default_schedule_.empty()) {
    qsa_stats_.top_k_tokens = qsa_widen_default_schedule_.initial_budget();
  }
}

QsaWidenAuditTrace FakeGenerator::generate_with_qsa_widen(
    const model::Prompt& full_prompt, int max_new_tokens, const model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, bool is_verifiable,
    const std::function<std::string(std::span<const std::int32_t>)>& detokenize_fn,
    const std::function<QsaVerifyOutcome(const std::string&)>& verifier_fn,
    const QsaWidenSchedule* schedule_override, std::vector<std::int32_t>* out_generated_tokens,
    model::GenerateStats* out_stats) {
  if (!supports_qsa_widen_ || !qsa_widen_responder_) {
    throw std::invalid_argument("qsa_widen is not supported by this generator backend");
  }
  if (full_prompt.ids.empty() || max_new_tokens <= 0) {
    throw std::invalid_argument("FakeGenerator::generate_with_qsa_widen requires non-empty prompt and max_new_tokens > 0");
  }
  if (!detokenize_fn) {
    throw std::invalid_argument("FakeGenerator::generate_with_qsa_widen requires detokenize_fn");
  }
  QsaWidenSchedule eff_sched;
  if (schedule_override != nullptr && !schedule_override->empty()) {
    eff_sched = *schedule_override;
  } else if (!qsa_widen_default_schedule_.empty()) {
    eff_sched = qsa_widen_default_schedule_;
  } else {
    eff_sched = QsaWidenSchedule::parse(kQsaDefaultWidenLadder);
  }

  std::vector<std::int32_t> last_tokens;
  const auto t0 = std::chrono::steady_clock::now();
  auto run_attempt = [&](int budget_tokens) -> QsaWidenAttemptResult {
    Output reply = qsa_widen_responder_(full_prompt.ids, budget_tokens);
    std::vector<std::int32_t> raw = std::holds_alternative<std::string>(reply)
                                        ? tokenizer_.encode(std::get<std::string>(reply), /*special=*/true)
                                        : std::get<std::vector<std::int32_t>>(std::move(reply));
    std::vector<std::int32_t> emitted;
    model::StopChannelTracker stop_tracker(sampling.stop_channel);
    stop_tracker.prime(full_prompt.ids);
    model::LoopDetectorConfig lcfg = sampling.loop_guard;
    lcfg.backend_supports_ban = false;
    lcfg.backend_supports_rollback = false;
    model::ExactTokenLoopDetector loop_det(lcfg);
    model::TokenTextClassifier text_cls;
    const int limit = sampling.forced.empty() ? max_new_tokens : std::min(max_new_tokens, int(sampling.forced.size()));
    emitted.reserve(std::size_t(limit));
    for (int i = 0; i < limit; ++i) {
      if (sampling.forced.empty() && std::size_t(i) >= raw.size()) break;
      const std::int32_t tok =
          sampling.forced.empty() ? raw[std::size_t(i)] : sampling.forced[std::size_t(i)];
      emitted.push_back(tok);
      bool loop_stopped = false;
      if (lcfg.enabled()) {
        const auto dec = loop_det.push(tok, text_cls.classify(tokenizer_.token_bytes(tok), stop_tracker.in_thinking()));
        if (dec.triggered && dec.should_stop) loop_stopped = true;
      }
      if (stop_tracker.should_stop(tok, stop_ids) || loop_stopped) break;
    }
    last_tokens = emitted;
    QsaWidenAttemptResult out;
    out.output_text = detokenize_fn(emitted);
    out.dense_kv_tokens = static_cast<std::uint64_t>(full_prompt.ids.size() + emitted.size());
    out.attended_kv_tokens =
        (budget_tokens == kQsaBudgetDense) ? out.dense_kv_tokens
                                           : std::min<std::uint64_t>(out.dense_kv_tokens, std::uint64_t(budget_tokens));
    return out;
  };

  QsaWidenAuditTrace trace = run_qsa_widen_on_fail(eff_sched, is_verifiable, run_attempt, verifier_fn);
  const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const int final_gen = static_cast<int>(last_tokens.size());
  if (out_generated_tokens != nullptr) *out_generated_tokens = std::move(last_tokens);
  if (out_stats != nullptr) {
    model::GenerateStats gs{};
    gs.prompt_tokens = static_cast<int>(full_prompt.ids.size());
    gs.generated_tokens = final_gen;
    gs.decode_seconds = elapsed;
    *out_stats = std::move(gs);
  }
  {
    std::lock_guard lock(mutex_);
    qsa_stats_.widen_queries += 1;
    qsa_stats_.widen_fires += static_cast<std::uint64_t>(trace.widen_fires);
    if (trace.committed) qsa_stats_.widen_commits += 1;
    for (const auto& e : trace.entries) {
      if (!e.verifier_passed) qsa_stats_.widen_tombstones += 1;
    }
    if (trace.used_dense_fallback) qsa_stats_.widen_dense_fallbacks += 1;
    qsa_stats_.top_k_tokens = trace.final_budget_tokens;
  }
  return trace;
}

model::PleOverlayStatus FakeGenerator::install_ple_overlay_json(std::string_view json_body) {
  std::lock_guard lock(mutex_);
  if (!supports_ple_overlay_) {
    throw std::invalid_argument("ple_overlay is not supported by this generator backend");
  }
  nlohmann::json parsed;
  try {
    parsed = nlohmann::json::parse(json_body);
  } catch (const nlohmann::json::exception& e) {
    throw std::invalid_argument(std::string("ple_overlay: invalid JSON: ") + e.what());
  }
  if (!parsed.is_object()) {
    throw std::invalid_argument("ple_overlay: JSON root must be an object");
  }
  std::uint64_t count = 0;
  if (auto it = parsed.find("edits"); it != parsed.end() && it->is_array()) {
    count = static_cast<std::uint64_t>(it->size());
  } else if (auto it2 = parsed.find("entries"); it2 != parsed.end() && it2->is_array()) {
    count = static_cast<std::uint64_t>(it2->size());
  } else {
    throw std::invalid_argument("ple_overlay: JSON must contain an 'edits' or 'entries' array");
  }
  if (count == 0) {
    throw std::invalid_argument("ple_overlay: overlay must contain at least 1 edit/entry");
  }
  ple_overlay_status_.supported = true;
  ple_overlay_status_.active = true;
  ple_overlay_status_.entry_count = count;
  ple_overlay_status_.overlay_bytes = static_cast<std::uint64_t>(json_body.size());
  ple_overlay_status_.serialized_bytes = static_cast<std::uint64_t>(json_body.size());
  return ple_overlay_status_;
}

model::PleOverlayStatus FakeGenerator::install_ple_overlay_binary(std::span<const std::uint8_t> bytes) {
  std::lock_guard lock(mutex_);
  if (!supports_ple_overlay_) {
    throw std::invalid_argument("ple_overlay is not supported by this generator backend");
  }
  static constexpr std::uint8_t kMagic[8] = {'P', 'L', 'O', 'V', 'L', '0', '1', '\0'};
  if (bytes.size() < 16u || std::memcmp(bytes.data(), kMagic, 8u) != 0) {
    throw std::invalid_argument("ple_overlay: invalid PLOVL01 binary header");
  }
  std::uint32_t entry_count = 0;
  std::memcpy(&entry_count, bytes.data() + 12u, sizeof(entry_count));
  if (entry_count == 0u) entry_count = 1u;
  ple_overlay_status_.supported = true;
  ple_overlay_status_.active = true;
  ple_overlay_status_.entry_count = entry_count;
  ple_overlay_status_.overlay_bytes = static_cast<std::uint64_t>(bytes.size());
  ple_overlay_status_.serialized_bytes = static_cast<std::uint64_t>(bytes.size());
  return ple_overlay_status_;
}

}  // namespace ingine::engine
