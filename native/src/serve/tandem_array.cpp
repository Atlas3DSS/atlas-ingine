#include "serve/tandem_array.h"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ingine::serve {
namespace {

std::string to_lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
  return out;
}

bool contains_any(std::string_view haystack, std::initializer_list<std::string_view> needles) {
  for (std::string_view n : needles) {
    if (haystack.find(n) != std::string_view::npos) return true;
  }
  return false;
}

std::string extract_user_text(const Json& body) {
  std::string acc;
  const auto it = body.find("messages");
  if (it == body.end() || !it->is_array()) return acc;
  for (const Json& msg : *it) {
    if (!msg.is_object()) continue;
    const auto rit = msg.find("role");
    if (rit == msg.end() || !rit->is_string()) continue;
    const std::string& role = rit->get_ref<const std::string&>();
    if (role != "user" && role != "system" && role != "developer") continue;
    const auto cit = msg.find("content");
    if (cit == msg.end()) continue;
    if (cit->is_string()) {
      if (!acc.empty()) acc.push_back('\n');
      acc += cit->get_ref<const std::string&>();
    } else if (cit->is_array()) {
      for (const Json& part : *cit) {
        if (part.is_object()) {
          if (const auto tit = part.find("text"); tit != part.end() && tit->is_string()) {
            if (!acc.empty()) acc.push_back('\n');
            acc += tit->get_ref<const std::string&>();
          }
        }
      }
    }
  }
  return acc;
}

bool request_enables_thinking(const Json& body) {
  if (const auto it = body.find("enable_thinking"); it != body.end() && !it->is_null()) {
    return truthy(*it);
  }
  if (const auto kw = body.find("chat_template_kwargs"); kw != body.end() && kw->is_object()) {
    if (const auto it = kw->find("enable_thinking"); it != kw->end() && !it->is_null()) {
      return truthy(*it);
    }
  }
  if (const auto eff = body.find("reasoning_effort"); eff != body.end() && eff->is_string()) {
    const std::string low = to_lower_ascii(eff->get_ref<const std::string&>());
    if (low == "none") return false;
  }
  return true;
}

std::string request_reasoning_effort(const Json& body) {
  if (const auto eff = body.find("reasoning_effort"); eff != body.end() && eff->is_string()) {
    return to_lower_ascii(eff->get_ref<const std::string&>());
  }
  return {};
}

bool looks_complex_or_reasoning(std::string_view prompt_text) {
  if (prompt_text.size() >= 360) return true;
  const std::string low = to_lower_ascii(prompt_text);
  return contains_any(low, {
                               "```",
                               "def ",
                               "class ",
                               "function ",
                               "struct ",
                               "#include",
                               "select ",
                               "algorithm",
                               "implement",
                               "refactor",
                               "debug",
                               "bug",
                               "kernel",
                               "cuda",
                               "sql",
                               "prove",
                               "proof",
                               "theorem",
                               "derive",
                               "integral",
                               "derivative",
                               "equation",
                               "probability",
                               "complexity",
                               "dynamic programming",
                               "step by step",
                               "step-by-step",
                               "analyze",
                               "compare",
                               "tradeoff",
                               "architecture",
                               "loktar",
                               "benchmark",
                               "verify",
                               "invariant",
                           });
}

int count_code_fences(std::string_view s) {
  int count = 0;
  std::size_t pos = 0;
  while ((pos = s.find("```", pos)) != std::string_view::npos) {
    ++count;
    pos += 3;
  }
  return count;
}

}  // namespace

const char* to_string(TandemPolicy policy) noexcept {
  switch (policy) {
    case TandemPolicy::PrefixHandoff: return "prefix-handoff";
    case TandemPolicy::FastOnly: return "fast-only";
    case TandemPolicy::DeepOnly: return "deep-only";
    case TandemPolicy::VerifyEscalate: return "verify-escalate";
    default: return "auto";
  }
}

TandemPolicy parse_tandem_policy(std::string_view s) {
  const std::string low = to_lower_ascii(s);
  if (low == "auto") return TandemPolicy::Auto;
  if (low == "prefix-handoff" || low == "prefix_handoff") return TandemPolicy::PrefixHandoff;
  if (low == "fast-only" || low == "fast_only") return TandemPolicy::FastOnly;
  if (low == "deep-only" || low == "deep_only") return TandemPolicy::DeepOnly;
  if (low == "verify-escalate" || low == "verify_escalate") return TandemPolicy::VerifyEscalate;
  throw std::invalid_argument("invalid tandem policy '" + std::string(s) +
                              "' (expected auto, prefix-handoff, fast-only, deep-only, or verify-escalate)");
}

Json tandem_telemetry_json(const TandemTelemetry& t) {
  Json j{{"route", t.route},
         {"policy", t.policy},
         {"fast_model", t.fast_model},
         {"deep_model", t.deep_model},
         {"fast_prompt_tokens", t.fast_prompt_tokens},
         {"fast_completion_tokens", t.fast_completion_tokens},
         {"deep_prompt_tokens", t.deep_prompt_tokens},
         {"deep_completion_tokens", t.deep_completion_tokens},
         {"clause_bytes", t.clause_bytes},
         {"fast_ttft_ms", t.fast_ttft_ms},
         {"handoff_seam_ms", t.handoff_seam_ms},
         {"deep_prefill_ms", t.deep_prefill_ms},
         {"deep_decode_ms", t.deep_decode_ms},
         {"verified_fast", t.verified_fast},
         {"escalated", t.escalated}};
  if (!t.escalation_reason.empty()) j["escalation_reason"] = t.escalation_reason;
  return j;
}

TandemPolicy resolve_tandem_policy(const Json& body, const std::optional<std::string>& header_override,
                                   TandemPolicy server_default) {
  if (header_override && !header_override->empty()) {
    try {
      return parse_tandem_policy(*header_override);
    } catch (const std::invalid_argument& e) {
      throw BadRequest(e.what(), "X-Ingine-Tandem-Policy");
    }
  }
  if (const auto it = body.find("tandem_policy"); it != body.end() && !it->is_null()) {
    if (!it->is_string()) throw BadRequest("'tandem_policy' must be a string", "tandem_policy");
    try {
      return parse_tandem_policy(it->get_ref<const std::string&>());
    } catch (const std::invalid_argument& e) {
      throw BadRequest(e.what(), "tandem_policy");
    }
  }
  return server_default;
}

TandemRoutePlan classify_tandem_route(const Json& body, const ChatRequest& fast_request, TandemPolicy policy,
                                      bool deep_supports_images, bool deep_supports_logit_masker) {
  TandemRoutePlan plan;
  plan.effective_policy = policy;
  plan.thinking_requested = request_enables_thinking(body);

  // Contract invariants: build_deep_continuation_request strips response_format and disables image decoding, so any
  // request carrying images or non-text response_format / logit_masker MUST stay on Fast unconditionally.
  (void)deep_supports_images;
  (void)deep_supports_logit_masker;
  if (!fast_request.images.empty()) {
    plan.action = TandemAction::FastDirect;
    plan.route_label = "fast_omni";
    return plan;
  }
  const bool has_structured_format =
      fast_request.sampling.logit_masker != nullptr ||
      (body.contains("response_format") && !body["response_format"].is_null() &&
       !(body["response_format"].is_object() && body["response_format"].value("type", std::string()) == "text"));
  if (has_structured_format) {
    plan.action = TandemAction::FastDirect;
    plan.route_label = "fast_structured";
    return plan;
  }

  if (policy == TandemPolicy::FastOnly) {
    plan.action = TandemAction::FastDirect;
    plan.route_label = "fast_only";
    return plan;
  }
  if (policy == TandemPolicy::DeepOnly) {
    plan.action = TandemAction::DeepDirect;
    plan.route_label = "deep_only";
    return plan;
  }
  if (policy == TandemPolicy::VerifyEscalate) {
    plan.action = TandemAction::VerifyEscalate;
    plan.route_label = "verify_escalate";
    return plan;
  }
  if (policy == TandemPolicy::PrefixHandoff) {
    plan.action = TandemAction::PrefixHandoff;
    plan.route_label = plan.thinking_requested ? "tandem_think_handoff" : "tandem_prefix_handoff";
    return plan;
  }

  // TandemPolicy::Auto: route high-effort / complex / reasoning / coding prompts to Tandem Prefix Handoff,
  // and short/simple direct turns straight to Fast for minimal compute & latency.
  const std::string effort = request_reasoning_effort(body);
  if (effort == "medium" || effort == "high" || effort == "xhigh" || effort == "max") {
    plan.action = TandemAction::PrefixHandoff;
    plan.route_label = plan.thinking_requested ? "tandem_think_handoff" : "tandem_prefix_handoff";
    return plan;
  }
  const std::string prompt_text = extract_user_text(body);
  if (effort == "none" || effort == "minimal" || effort == "low") {
    if (!looks_complex_or_reasoning(prompt_text)) {
      plan.action = TandemAction::FastDirect;
      plan.route_label = "fast_direct";
      return plan;
    }
  }
  if (looks_complex_or_reasoning(prompt_text)) {
    plan.action = TandemAction::PrefixHandoff;
    plan.route_label = plan.thinking_requested ? "tandem_think_handoff" : "tandem_prefix_handoff";
    return plan;
  }
  if (fast_request.max_new_tokens > 0 && fast_request.max_new_tokens <= 128) {
    plan.action = TandemAction::FastDirect;
    plan.route_label = "fast_direct";
    return plan;
  }
  plan.action = TandemAction::PrefixHandoff;
  plan.route_label = plan.thinking_requested ? "tandem_think_handoff" : "tandem_prefix_handoff";
  return plan;
}

bool is_clean_clause_boundary(std::string_view text) noexcept {
  if (text.empty()) return false;
  // Never split inside an incomplete multi-byte UTF-8 sequence.
  const unsigned char last = static_cast<unsigned char>(text.back());
  if ((last & 0x80u) != 0u) {
    // Allow boundary only if the final codepoint is complete (check length of trailing sequence).
    std::size_t i = text.size();
    while (i > 0 && (static_cast<unsigned char>(text[i - 1]) & 0xc0u) == 0x80u) --i;
    if (i == 0) return false;
    const unsigned char lead = static_cast<unsigned char>(text[i - 1]);
    std::size_t expected = 1;
    if ((lead & 0xe0u) == 0xc0u) expected = 2;
    else if ((lead & 0xf0u) == 0xe0u) expected = 3;
    else if ((lead & 0xf8u) == 0xf0u) expected = 4;
    if (text.size() - (i - 1) < expected) return false;
  }

  // Strip trailing horizontal spaces to inspect terminating punctuation / newline.
  std::size_t end = text.size();
  while (end > 0 && (text[end - 1] == ' ' || text[end - 1] == '\t')) --end;
  if (end == 0) return false;
  const char ch = text[end - 1];
  if (ch == '\n') return true;
  if (ch == '.' || ch == '!' || ch == '?' || ch == ';' || ch == ':') {
    // Avoid splitting on decimal points like "3." unless followed by whitespace or newline, or at end after letters.
    if (ch == '.' && end >= 2 && std::isdigit(static_cast<unsigned char>(text[end - 2])) && end == text.size()) {
      return false;
    }
    return true;
  }
  return false;
}

std::string sanitize_utf8_prefix(std::string_view text) {
  std::size_t n = text.size();
  while (n > 0) {
    const unsigned char last = static_cast<unsigned char>(text[n - 1]);
    if ((last & 0x80u) == 0u) break;
    std::size_t start = n - 1;
    while (start > 0 && (static_cast<unsigned char>(text[start]) & 0xc0u) == 0x80u) --start;
    const unsigned char lead = static_cast<unsigned char>(text[start]);
    std::size_t expected = 1;
    if ((lead & 0xe0u) == 0xc0u) expected = 2;
    else if ((lead & 0xf0u) == 0xe0u) expected = 3;
    else if ((lead & 0xf8u) == 0xf0u) expected = 4;
    else {
      // Invalid continuation/lead byte -> trim it.
      n = start;
      continue;
    }
    if (n - start == expected) break;
    n = start;
  }
  return std::string(text.substr(0, n));
}

ChatRequest build_deep_continuation_request(const Json& body, const text::ChatFormat& deep_fmt, int deep_max_model_len,
                                            const model::Sampling& deep_defaults, std::string_view assistant_prefix_text,
                                            bool in_thinking, int remaining_max_new_tokens) {
  Json deep_body = body;
  deep_body["enable_thinking"] = in_thinking;
  // Normalize Inkling-specific reasoning_effort values ("minimal", "high", "max", floats) for Qwen3.5/Qwen4Exp/DeepSeekV4/Glm5.
  if (deep_fmt.kind() == text::ChatFormatKind::Qwen3_5 ||
      deep_fmt.kind() == text::ChatFormatKind::DeepSeekV4 ||
      deep_fmt.kind() == text::ChatFormatKind::Glm5) {
    if (const auto it = deep_body.find("reasoning_effort"); it != deep_body.end()) {
      if (!in_thinking) {
        deep_body.erase("reasoning_effort");
      } else if (it->is_string()) {
        const std::string low = to_lower_ascii(it->get_ref<const std::string&>());
        if (deep_fmt.kind() == text::ChatFormatKind::Qwen3_5 ||
            deep_fmt.kind() == text::ChatFormatKind::Glm5) {
          if (low == "high" || low == "max") deep_body["reasoning_effort"] = "xhigh";
          else if (low == "minimal" || low == "none") deep_body["reasoning_effort"] = "low";
          else if (low != "low" && low != "medium" && low != "xhigh") deep_body.erase("reasoning_effort");
        } else {
          if (low == "minimal" || low == "none") deep_body["reasoning_effort"] = "low";
          else if (low == "medium") deep_body["reasoning_effort"] = "high";
          else if (low == "xhigh") deep_body["reasoning_effort"] = "max";
          else if (low != "low" && low != "high" && low != "max") deep_body.erase("reasoning_effort");
        }
      } else {
        deep_body.erase("reasoning_effort");
      }
    }
    // Strip chat_template_kwargs.enable_thinking to avoid duplicate conflict with top-level enable_thinking.
    if (auto kw = deep_body.find("chat_template_kwargs"); kw != deep_body.end() && kw->is_object()) {
      kw->erase("enable_thinking");
    }
  }
  // Fail closed if a caller ever reaches Deep reconstruction with a structured response_format or image parts.
  if (const auto rf = deep_body.find("response_format");
      rf != deep_body.end() && !rf->is_null() &&
      !(rf->is_object() && rf->value("type", std::string()) == "text")) {
    throw BadRequest("tandem deep continuation does not support structured response_format", "response_format");
  }
  if (const auto msgs = deep_body.find("messages"); msgs != deep_body.end() && msgs->is_array()) {
    for (const auto& msg : *msgs) {
      const auto content = msg.find("content");
      if (content != msg.end() && content->is_array()) {
        for (const auto& part : *content) {
          if (part.is_object() && part.value("type", std::string()) == "image_url") {
            throw BadRequest("tandem deep continuation does not support image inputs", "messages");
          }
        }
      }
    }
  }
  // Remove fields that only apply to Fast / Tandem routing so parse_request succeeds cleanly on Deep.
  deep_body.erase("tandem_policy");
  deep_body.erase("response_format");

  ImageOptions no_images;
  no_images.enabled = false;
  ChatRequest deep_req =
      parse_request(deep_body, deep_fmt, deep_max_model_len, deep_defaults, no_images, {}, /*allow_logit_masker=*/false);

  const std::string clean_prefix = sanitize_utf8_prefix(assistant_prefix_text);
  if (!clean_prefix.empty()) {
    // For Inkling2 in thinking mode, open the model thinking header before appending the thinking prefix.
    if (deep_fmt.kind() == text::ChatFormatKind::Inkling2 && in_thinking) {
      const auto m_id = deep_fmt.tokenizer().token_id(text::MESSAGE_MODEL);
      const auto t_id = deep_fmt.tokenizer().token_id(text::CONTENT_THINKING);
      if (m_id && t_id) {
        deep_req.prompt_ids.push_back(*m_id);
        deep_req.prompt_ids.push_back(*t_id);
        deep_req.prefill_ids = {*m_id, *t_id};
      }
    }
    // Encode assistant_prefix_text with special=false so Fast's text can NEVER inject control tokens into Deep!
    const std::vector<std::int32_t> prefix_ids = deep_fmt.tokenizer().encode(clean_prefix, /*special=*/false);
    deep_req.prompt_ids.insert(deep_req.prompt_ids.end(), prefix_ids.begin(), prefix_ids.end());
  }

  const int room = deep_max_model_len - static_cast<int>(deep_req.prompt_ids.size());
  if (room < 1) {
    throw BadRequest("deep continuation prompt has " + std::to_string(deep_req.prompt_ids.size()) +
                         " tokens; exceeds deep model context " + std::to_string(deep_max_model_len),
                     "messages");
  }
  if (remaining_max_new_tokens > 0) {
    deep_req.max_new_tokens = std::min({deep_req.max_new_tokens, remaining_max_new_tokens, room});
  } else {
    deep_req.max_new_tokens = std::min(deep_req.max_new_tokens, room);
  }
  deep_req.max_new_tokens = std::max(1, deep_req.max_new_tokens);
  return deep_req;
}

std::string verify_fast_completion_for_escalation(const Json& body, const text::Completion& completion) {
  if (completion.content.find_first_not_of(" \t\r\n") == std::string::npos) {
    return "empty_content";
  }
  if (completion.finish_reason && *completion.finish_reason == "length") {
    return "truncated_length";
  }
  if ((count_code_fences(completion.content) % 2) != 0) {
    return "unclosed_code_fence";
  }
  const std::string low = to_lower_ascii(completion.content);
  if (contains_any(low, {"i am not sure", "i'm not sure", "cannot verify", "not certain", "might be wrong",
                         "unable to solve"})) {
    return "uncertainty_hedge";
  }
  const std::string prompt_text = extract_user_text(body);
  const std::string low_prompt = to_lower_ascii(prompt_text);
  if (contains_any(low_prompt, {"```", "implement", "write a python", "write a c++", "function", "def "})) {
    // On explicit coding prompts, require non-trivial code structure or balanced delimiters.
    int parens = 0, braces = 0;
    for (char c : completion.content) {
      if (c == '(') ++parens;
      else if (c == ')') --parens;
      else if (c == '{') ++braces;
      else if (c == '}') --braces;
    }
    if (parens != 0 || braces != 0) return "unbalanced_code_delimiters";
  }
  return {};
}

std::vector<int> parse_device_csv(std::string_view csv, const char* flag_name) {
  std::vector<int> out;
  std::size_t pos = 0;
  while (pos < csv.size()) {
    std::size_t comma = csv.find(',', pos);
    if (comma == std::string_view::npos) comma = csv.size();
    const std::string_view tok = csv.substr(pos, comma - pos);
    if (tok.empty()) {
      throw std::invalid_argument(std::string(flag_name) + ": empty device index in '" + std::string(csv) + "'");
    }
    int val = 0;
    for (char c : tok) {
      if (c < '0' || c > '9') {
        throw std::invalid_argument(std::string(flag_name) + ": invalid device index '" + std::string(tok) + "'");
      }
      val = val * 10 + (c - '0');
    }
    out.push_back(val);
    pos = (comma < csv.size()) ? (comma + 1) : csv.size();
  }
  if (out.empty()) {
    throw std::invalid_argument(std::string(flag_name) + ": expected comma-separated CUDA device ids (e.g. 0,1)");
  }
  return out;
}

}  // namespace ingine::serve
