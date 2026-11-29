#include "serve/auto_scale_router.h"

#include "engine/log.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ingine::serve {
namespace {

std::string to_lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
  return out;
}

std::string trim_ascii(std::string_view s) {
  std::size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  std::size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

bool contains_any(std::string_view haystack, std::initializer_list<std::string_view> needles) {
  for (std::string_view n : needles) {
    if (haystack.find(n) != std::string_view::npos) return true;
  }
  return false;
}

void extract_message_text(const Json& content, std::string& out) {
  if (content.is_string()) {
    out.append(content.get_ref<const std::string&>());
    return;
  }
  if (content.is_array()) {
    for (const Json& part : content) {
      if (part.is_object()) {
        if (auto it = part.find("text"); it != part.end() && it->is_string()) {
          if (!out.empty()) out.push_back(' ');
          out.append(it->get_ref<const std::string&>());
        }
      }
    }
  }
}

std::string extract_reasoning_effort(const Json& body) {
  if (auto it = body.find("reasoning_effort"); it != body.end() && it->is_string()) {
    return to_lower_ascii(trim_ascii(it->get_ref<const std::string&>()));
  }
  if (auto it = body.find("reasoning"); it != body.end() && it->is_object()) {
    if (auto ef = it->find("effort"); ef != it->end() && ef->is_string()) {
      return to_lower_ascii(trim_ascii(ef->get_ref<const std::string&>()));
    }
  }
  return {};
}

int extract_max_tokens(const Json& body) {
  auto read_int = [&](const char* key) -> int {
    if (auto it = body.find(key); it != body.end() && it->is_number_integer()) {
      const auto v = it->get<std::int64_t>();
      if (v > 0) return static_cast<int>(std::min<std::int64_t>(v, 1000000));
    }
    return 0;
  };
  const int mct = read_int("max_completion_tokens");
  if (mct > 0) return mct;
  return read_int("max_tokens");
}

bool is_tier_eligible(AutoScaleTier tier, const AutoScaleOptions& opts) noexcept {
  if (tier == opts.local_tier) return true;
  if (static_cast<int>(tier) < static_cast<int>(opts.local_tier)) return false;
  if (tier == AutoScaleTier::Dc && !opts.allow_paid_dc) return false;
  const AutoScaleEndpoint* ep = opts.endpoint_for(tier);
  return ep != nullptr && ep->configured();
}

Json prepare_forwarded_body(const Json& incoming_body, const AutoScaleEndpoint& endpoint, bool stream) {
  Json out = incoming_body;
  out.erase("auto_scale_tier");
  out.erase("ledger_escalate");
  if (!endpoint.model_override.empty()) {
    out["model"] = endpoint.model_override;
  }
  out["stream"] = stream;
  return out;
}

void set_tier_headers(httplib::Response& res,
                      AutoScaleTier actual_tier,
                      std::string_view route_reason,
                      std::optional<AutoScaleTier> requested_tier) {
  res.set_header("x-ingine-tier", to_string(actual_tier));
  res.set_header("x-ingine-route-reason", std::string(route_reason));
  if (requested_tier.has_value() && *requested_tier != actual_tier) {
    res.set_header("x-ingine-requested-tier", to_string(*requested_tier));
  }
}

std::unique_ptr<httplib::Client> make_upstream_client(const ParsedUpstreamUrl& u, const AutoScaleEndpoint& ep) {
  std::string scheme_host_port = u.scheme + "://" + u.host;
  if (u.port > 0) scheme_host_port += ":" + std::to_string(u.port);
  auto cli = std::make_unique<httplib::Client>(scheme_host_port);
  const int c_ms = std::max(100, ep.connect_timeout_ms);
  const int r_ms = std::max(500, ep.read_timeout_ms);
  cli->set_connection_timeout(c_ms / 1000, (c_ms % 1000) * 1000);
  cli->set_read_timeout(r_ms / 1000, (r_ms % 1000) * 1000);
  cli->set_write_timeout(c_ms / 1000, (c_ms % 1000) * 1000);
  cli->set_keep_alive(false);
  return cli;
}

std::string completions_path_for(const ParsedUpstreamUrl& u) {
  if (u.base_path.empty()) return "/v1/chat/completions";
  if (u.base_path.size() >= 3 && u.base_path.compare(u.base_path.size() - 3, 3, "/v1") == 0) {
    return u.base_path + "/chat/completions";
  }
  return u.base_path + "/v1/chat/completions";
}

// Incremental WHATWG Server-Sent Events parser shared across initial probe and post-commit streaming.
// Dispatches events strictly on blank lines (LF or CRLF), retaining pending fields across TCP chunks.
struct SseEventParser {
  static constexpr std::size_t kMaxProbeBytes = 16u * 1024u;
  static constexpr std::size_t kMaxPostCommitCarryBytes = 64u * 1024u;

  bool first_event_dispatched = false;
  bool saw_done_event = false;
  bool invalid = false;
  bool has_data_field = false;
  bool pending_exceeds_done = false;
  std::string line_carry;
  std::string pending_data;

  void feed(std::string_view incoming) {
    if (invalid || incoming.empty()) return;
    line_carry.append(incoming.data(), incoming.size());
    std::size_t pos = 0;
    for (;;) {
      const std::size_t nl = line_carry.find('\n', pos);
      if (nl == std::string::npos) break;
      std::string_view line(line_carry.data() + pos, nl - pos);
      if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
      pos = nl + 1;

      if (line.empty()) {
        // Blank line: dispatch the accumulated SSE event.
        if (has_data_field) {
          const bool too_big = pending_exceeds_done;
          const std::string payload = too_big ? std::string{} : trim_ascii(pending_data);
          pending_data.clear();
          has_data_field = false;
          pending_exceeds_done = false;
          if (!too_big && payload == "[DONE]") {
            first_event_dispatched = true;
            saw_done_event = true;
          } else if (!first_event_dispatched) {
            if (too_big || payload.empty()) {
              invalid = true;
              return;
            }
            try {
              const Json parsed = Json::parse(payload);
              if (parsed.is_object()) {
                first_event_dispatched = true;
              } else {
                invalid = true;
                return;
              }
            } catch (const Json::exception&) {
              invalid = true;
              return;
            }
          }
        }
        continue;
      }

      if (line.front() == ':') continue;  // SSE comment / keep-alive

      const std::size_t colon = line.find(':');
      const std::string_view field = (colon == std::string_view::npos) ? line : line.substr(0, colon);
      std::string_view value = (colon == std::string_view::npos) ? std::string_view{} : line.substr(colon + 1);
      if (!value.empty() && value.front() == ' ') value.remove_prefix(1);

      if (field == "data") {
        if (!first_event_dispatched) {
          if (has_data_field) pending_data.push_back('\n');
          pending_data.append(value.data(), value.size());
          has_data_field = true;
          if (pending_data.size() > kMaxProbeBytes) {
            invalid = true;
            return;
          }
        } else {
          if (!pending_exceeds_done) {
            if (has_data_field) pending_data.push_back('\n');
            if (pending_data.size() + value.size() > 32u) {
              pending_exceeds_done = true;
              pending_data.clear();
            } else {
              pending_data.append(value.data(), value.size());
            }
          }
          has_data_field = true;
        }
      } else if (field == "event" || field == "id" || field == "retry") {
        // Valid SSE metadata fields; ignored for payload dispatch.
      } else if (!first_event_dispatched) {
        invalid = true;
        return;
      }
    }
    if (pos > 0) line_carry.erase(0, pos);
    if (!first_event_dispatched && line_carry.size() > kMaxProbeBytes) {
      invalid = true;
    } else if (line_carry.size() > kMaxPostCommitCarryBytes) {
      // Single non-terminated line > 64 KiB cannot be "data: [DONE]"; drop prefix while keeping newline detection.
      pending_exceeds_done = true;
      line_carry.clear();
    }
  }
};

struct SseRelayState {
  static constexpr std::size_t kMaxQueuedChunks = 64;
  static constexpr std::size_t kMaxQueuedBytes = 1024u * 1024u;  // 1 MiB backpressure ceiling
  static constexpr std::size_t kMaxProbeBytes = SseEventParser::kMaxProbeBytes;

  std::mutex mu;
  std::condition_variable cv;
  bool headers_ready = false;
  bool first_valid_sse_ready = false;
  bool invalid_content_type = false;
  bool invalid_sse = false;
  bool transport_error = false;
  int status = 0;
  bool done = false;
  bool client_aborted = false;
  SseEventParser parser;
  std::string probe_buf;
  std::size_t queued_bytes = 0;
  std::deque<std::string> chunks;
  std::thread worker;

  ~SseRelayState() {
    {
      std::lock_guard<std::mutex> lk(mu);
      client_aborted = true;
    }
    cv.notify_all();
    if (worker.joinable()) worker.join();
  }
};

}  // namespace

const char* to_string(AutoScaleTier tier) noexcept {
  switch (tier) {
    case AutoScaleTier::Phone: return "phone";
    case AutoScaleTier::Desktop: return "desktop";
    case AutoScaleTier::HomeServer: return "home_server";
    case AutoScaleTier::Dc: return "dc";
  }
  return "phone";
}

AutoScaleTier parse_auto_scale_tier(std::string_view s) {
  const std::string low = to_lower_ascii(trim_ascii(s));
  if (low == "phone" || low == "local" || low == "tier0") return AutoScaleTier::Phone;
  if (low == "desktop" || low == "computer" || low == "pc" || low == "tier1") return AutoScaleTier::Desktop;
  if (low == "home_server" || low == "home-server" || low == "home" || low == "tier2") return AutoScaleTier::HomeServer;
  if (low == "dc" || low == "datacenter" || low == "cloud" || low == "tier3") return AutoScaleTier::Dc;
  throw std::invalid_argument("invalid auto-scale tier '" + std::string(s) +
                              "' (expected 'phone', 'desktop', 'home_server', or 'dc')");
}

ParsedUpstreamUrl parse_upstream_url(std::string_view raw_url) {
  const std::string url = trim_ascii(raw_url);
  if (url.empty()) throw std::invalid_argument("auto-scale upstream URL must not be empty");
  for (unsigned char c : url) {
    if (c <= 0x20 || c == 0x7f) {
      throw std::invalid_argument("auto-scale upstream URL contains whitespace or control characters");
    }
  }
  const std::size_t sep = url.find("://");
  if (sep == std::string::npos) {
    throw std::invalid_argument("auto-scale upstream URL must include http:// or https:// scheme: '" + url + "'");
  }
  ParsedUpstreamUrl out;
  out.scheme = to_lower_ascii(std::string_view(url).substr(0, sep));
  if (out.scheme != "http" && out.scheme != "https") {
    throw std::invalid_argument("auto-scale upstream URL scheme must be http or https: '" + out.scheme + "'");
  }
#ifndef CPPHTTPLIB_OPENSSL_SUPPORT
  if (out.scheme == "https") {
    throw std::invalid_argument("auto-scale https:// upstream URL requires OpenSSL support (not linked in this build)");
  }
#endif
  std::string_view rest = std::string_view(url).substr(sep + 3);
  const std::size_t slash = rest.find('/');
  const std::string_view authority = (slash == std::string_view::npos) ? rest : rest.substr(0, slash);
  if (authority.empty()) throw std::invalid_argument("auto-scale upstream URL missing host: '" + url + "'");
  if (authority.find('@') != std::string_view::npos) {
    throw std::invalid_argument("auto-scale upstream URL must not embed credentials (use API key option)");
  }
  if (authority.front() == '[') {
    const std::size_t close = authority.find(']');
    if (close == std::string_view::npos) {
      throw std::invalid_argument("auto-scale upstream URL has unterminated IPv6 host");
    }
    out.host = std::string(authority.substr(0, close + 1));
    if (close + 1 < authority.size()) {
      if (authority[close + 1] != ':') {
        throw std::invalid_argument("auto-scale upstream URL has invalid port delimiter after IPv6 host");
      }
      const std::string port_str(authority.substr(close + 2));
      int p = 0;
      for (char ch : port_str) {
        if (ch < '0' || ch > '9') throw std::invalid_argument("auto-scale upstream URL has invalid port");
        p = p * 10 + (ch - '0');
        if (p > 65535) throw std::invalid_argument("auto-scale upstream URL port out of range");
      }
      if (p < 1) throw std::invalid_argument("auto-scale upstream URL port out of range");
      out.port = p;
    }
  } else {
    const std::size_t colon = authority.rfind(':');
    if (colon != std::string_view::npos) {
      out.host = std::string(authority.substr(0, colon));
      const std::string port_str(authority.substr(colon + 1));
      if (port_str.empty()) throw std::invalid_argument("auto-scale upstream URL has empty port");
      int p = 0;
      for (char ch : port_str) {
        if (ch < '0' || ch > '9') throw std::invalid_argument("auto-scale upstream URL has invalid port");
        p = p * 10 + (ch - '0');
        if (p > 65535) throw std::invalid_argument("auto-scale upstream URL port out of range");
      }
      if (p < 1) throw std::invalid_argument("auto-scale upstream URL port out of range");
      out.port = p;
    } else {
      out.host = std::string(authority);
    }
  }
  if (out.host.empty()) throw std::invalid_argument("auto-scale upstream URL missing host");
  if (out.port == 0) out.port = (out.scheme == "https") ? 443 : 80;
  if (slash != std::string_view::npos) {
    std::string bp(rest.substr(slash));
    while (!bp.empty() && bp.back() == '/') bp.pop_back();
    out.base_path = std::move(bp);
  }
  return out;
}

void validate_auto_scale_options(const AutoScaleOptions& opts) {
  if (!opts.enabled) return;
  auto check_ep = [](const char* name, const AutoScaleEndpoint& ep) {
    if (!ep.configured()) return;
    (void)parse_upstream_url(ep.base_url);
    if (ep.connect_timeout_ms < 50 || ep.read_timeout_ms < 100) {
      throw std::invalid_argument(std::string("auto-scale endpoint '") + name + "' timeouts must be positive");
    }
  };
  check_ep("desktop", opts.desktop);
  check_ep("home_server", opts.home_server);
  check_ep("dc", opts.dc);
  if (opts.thresholds.desktop_prompt_tokens < 1 ||
      opts.thresholds.home_prompt_tokens < opts.thresholds.desktop_prompt_tokens ||
      opts.thresholds.dc_prompt_tokens < opts.thresholds.home_prompt_tokens) {
    throw std::invalid_argument("auto-scale prompt token thresholds must be positive and non-decreasing");
  }
  if (opts.thresholds.desktop_max_tokens < 1 ||
      opts.thresholds.home_max_tokens < opts.thresholds.desktop_max_tokens ||
      opts.thresholds.dc_max_tokens < opts.thresholds.home_max_tokens) {
    throw std::invalid_argument("auto-scale max_tokens thresholds must be positive and non-decreasing");
  }
}

AutoScalePlan classify_auto_scale_route(const Json& body,
                                        const std::optional<std::string>& header_target_tier,
                                        bool header_ledger_escalate,
                                        const AutoScaleOptions& opts,
                                        int local_max_model_len,
                                        int actual_prompt_tokens) {
  AutoScalePlan plan;
  plan.requested_tier = opts.local_tier;
  plan.target_tier = opts.local_tier;
  if (!opts.enabled) {
    plan.reason = "auto_scale_disabled";
    return plan;
  }

  // Extract conversation size and latest user turn text.
  std::size_t total_chars = 0;
  std::string last_user;
  if (auto it = body.find("messages"); it != body.end() && it->is_array()) {
    for (const Json& msg : *it) {
      if (!msg.is_object()) continue;
      std::string text;
      if (auto cit = msg.find("content"); cit != msg.end()) extract_message_text(*cit, text);
      total_chars += text.size();
      if (auto rit = msg.find("role"); rit != msg.end() && rit->is_string() &&
          rit->get_ref<const std::string&>() == "user") {
        last_user = std::move(text);
      }
    }
  }
  plan.est_prompt_tokens =
      (actual_prompt_tokens >= 0) ? actual_prompt_tokens : static_cast<int>((total_chars + 3u) / 4u);
  plan.last_user_chars = static_cast<int>(last_user.size());
  plan.max_tokens = extract_max_tokens(body);

  // Check optional explicit override (header takes precedence over JSON field).
  std::string raw_override;
  if (header_target_tier.has_value() && !trim_ascii(*header_target_tier).empty()) {
    raw_override = trim_ascii(*header_target_tier);
  } else if (auto it = body.find("auto_scale_tier"); it != body.end() && !it->is_null()) {
    if (!it->is_string()) throw BadRequest("auto_scale_tier must be a string", "auto_scale_tier");
    raw_override = trim_ascii(it->get_ref<const std::string&>());
  }

  auto finalize_cap = [&](AutoScaleTier desired, std::string reason) -> AutoScalePlan {
    plan.requested_tier = desired;
    if (desired == AutoScaleTier::Dc && !opts.allow_paid_dc) {
      plan.target_tier = AutoScaleTier::HomeServer;
      plan.reason = reason + ";dc_paid_disabled_capped_home_server";
    } else if (static_cast<int>(desired) < static_cast<int>(opts.local_tier)) {
      plan.target_tier = opts.local_tier;
      plan.reason = reason;
    } else {
      plan.target_tier = desired;
      plan.reason = std::move(reason);
    }
    return plan;
  };

  if (!raw_override.empty() && to_lower_ascii(raw_override) != "auto") {
    AutoScaleTier explicit_tier = opts.local_tier;
    try {
      explicit_tier = parse_auto_scale_tier(raw_override);
    } catch (const std::invalid_argument& e) {
      throw BadRequest(e.what(), "auto_scale_tier");
    }
    return finalize_cap(explicit_tier, std::string("explicit_tier_") + to_string(explicit_tier));
  }

  const std::string effort = extract_reasoning_effort(body);
  const bool has_tools = body.contains("tools") && body["tools"].is_array() && !body["tools"].empty();
  bool ledger_escalate = header_ledger_escalate;
  if (auto it = body.find("ledger_escalate"); it != body.end() && it->is_boolean() && it->get<bool>()) {
    ledger_escalate = true;
  }

  const std::string low_user = to_lower_ascii(last_user);
  const bool has_code_or_math_cues =
      contains_any(low_user, {"```", "refactor", "algorithm", "implement", "debug", "stack trace", "compiler",
                              "shader", "vulkan", "cuda", "kernel", "benchmark", "theorem", "derive", "proof",
                              "architecture", "sql", "regex", "c++", "python", "rust"});
  const bool has_dc_heavy_cues =
      contains_any(low_user, {"deep research", "exhaustive", "comprehensive audit", "formal proof", "multi-repo",
                              "full codebase", "datacenter", "b300", "long-horizon", "100k"});

  // Tier 3 (DC paid burst): massive context, huge output budget, max reasoning, or explicit DC heavy workload.
  if (plan.est_prompt_tokens >= opts.thresholds.dc_prompt_tokens) {
    return finalize_cap(AutoScaleTier::Dc, "dc_context_threshold");
  }
  if (plan.max_tokens >= opts.thresholds.dc_max_tokens) {
    return finalize_cap(AutoScaleTier::Dc, "dc_output_budget");
  }
  if (effort == "xhigh" || effort == "max") {
    return finalize_cap(AutoScaleTier::Dc, "dc_reasoning_max");
  }
  if (effort == "high" && (has_dc_heavy_cues || plan.est_prompt_tokens >= opts.thresholds.home_prompt_tokens)) {
    return finalize_cap(AutoScaleTier::Dc, "dc_heavy_reasoning");
  }
  if (has_dc_heavy_cues && plan.last_user_chars >= 120) {
    return finalize_cap(AutoScaleTier::Dc, "dc_heavy_workload");
  }

  // Tier 2 (Home Server FREE hop 2): long context, high reasoning, ledger escalation, or exceeds local max_model_len.
  if (plan.est_prompt_tokens >= opts.thresholds.home_prompt_tokens) {
    return finalize_cap(AutoScaleTier::HomeServer, "home_server_context_threshold");
  }
  if (local_max_model_len > 0 && plan.est_prompt_tokens >= local_max_model_len) {
    return finalize_cap(AutoScaleTier::HomeServer, "home_server_exceeds_local_ctx");
  }
  if (plan.max_tokens >= opts.thresholds.home_max_tokens) {
    return finalize_cap(AutoScaleTier::HomeServer, "home_server_output_budget");
  }
  if (effort == "high") {
    return finalize_cap(AutoScaleTier::HomeServer, "home_server_reasoning_high");
  }
  if (ledger_escalate) {
    return finalize_cap(AutoScaleTier::HomeServer, "home_server_ledger_escalate");
  }
  if (has_tools && plan.last_user_chars >= 400) {
    return finalize_cap(AutoScaleTier::HomeServer, "home_server_complex_tools");
  }

  // Tier 1 (Desktop FREE hop 1): medium context/output/reasoning, tool use, or non-trivial code/math turn.
  if (plan.est_prompt_tokens >= opts.thresholds.desktop_prompt_tokens) {
    return finalize_cap(AutoScaleTier::Desktop, "desktop_context_threshold");
  }
  if (plan.max_tokens >= opts.thresholds.desktop_max_tokens) {
    return finalize_cap(AutoScaleTier::Desktop, "desktop_output_budget");
  }
  if (effort == "medium") {
    return finalize_cap(AutoScaleTier::Desktop, "desktop_reasoning_medium");
  }
  if (has_tools) {
    return finalize_cap(AutoScaleTier::Desktop, "desktop_tool_use");
  }
  if (has_code_or_math_cues && plan.last_user_chars >= 100) {
    return finalize_cap(AutoScaleTier::Desktop, "desktop_coding_or_math");
  }

  // Tier 0 (Phone local): simple/short turns automatically step back down to phone!
  return finalize_cap(opts.local_tier, "phone_simple_turn");
}

std::vector<AutoScaleTier> build_auto_scale_fallback_chain(AutoScaleTier start_tier,
                                                           const AutoScaleOptions& opts) {
  std::vector<AutoScaleTier> chain;
  const int lo = static_cast<int>(opts.local_tier);
  int hi = static_cast<int>(start_tier);
  if (hi < lo) hi = lo;
  for (int t = hi; t >= lo; --t) {
    const auto tier = static_cast<AutoScaleTier>(t);
    if (is_tier_eligible(tier, opts)) {
      chain.push_back(tier);
    }
  }
  if (chain.empty() || chain.back() != opts.local_tier) {
    chain.push_back(opts.local_tier);
  }
  return chain;
}

AutoScaleForwardResult forward_chat_completion_to_tier(AutoScaleTier tier,
                                                       const AutoScaleEndpoint& endpoint,
                                                       const Json& incoming_body,
                                                       bool stream,
                                                       std::string_view route_reason,
                                                       std::optional<AutoScaleTier> requested_tier,
                                                       httplib::Response& res) {
  AutoScaleForwardResult out;
  if (!endpoint.configured()) {
    out.failure_reason = std::string(to_string(tier)) + "_unconfigured";
    return out;
  }

  ParsedUpstreamUrl url;
  try {
    url = parse_upstream_url(endpoint.base_url);
  } catch (const std::exception&) {
    out.failure_reason = std::string(to_string(tier)) + "_invalid_url";
    return out;
  }

  const Json body_json = prepare_forwarded_body(incoming_body, endpoint, stream);
  const std::string payload = dump(body_json);
  const std::string path = completions_path_for(url);

  httplib::Headers hdrs;
  hdrs.emplace("Accept", stream ? "text/event-stream" : "application/json");
  hdrs.emplace("X-Ingine-Auto-Scale-Hop", "1");
  if (!endpoint.api_key.empty()) {
    hdrs.emplace("Authorization", "Bearer " + endpoint.api_key);
  }

  if (!stream) {
    auto cli = make_upstream_client(url, endpoint);
    auto r = cli->Post(path, hdrs, payload, "application/json");
    if (!r) {
      out.failure_reason = std::string(to_string(tier)) + "_unreachable";
      return out;
    }
    out.http_status = r->status;
    if (r->status != 200 || r->body.empty()) {
      out.failure_reason = std::string(to_string(tier)) + "_http_" + std::to_string(r->status);
      return out;
    }
    // Validate JSON response so corrupted/non-JSON upstreams trigger clean fallback.
    try {
      const Json check = Json::parse(r->body);
      if (!check.is_object()) {
        out.failure_reason = std::string(to_string(tier)) + "_invalid_json";
        return out;
      }
    } catch (const Json::exception&) {
      out.failure_reason = std::string(to_string(tier)) + "_invalid_json";
      return out;
    }
    res.status = 200;
    set_tier_headers(res, tier, route_reason, requested_tier);
    res.set_content(r->body, "application/json");
    out.ok = true;
    return out;
  }

  // Streaming SSE pass-through: wait for HTTP 200 + valid SSE event content before committing downstream,
  // apply bounded-queue backpressure with cancellation, and distinguish midstream transport failure from clean end.
  auto relay = std::make_shared<SseRelayState>();
  relay->worker = std::thread([relay, url, endpoint, hdrs, path, payload]() {
    auto cli = make_upstream_client(url, endpoint);
    httplib::Request req;
    req.method = "POST";
    req.path = path;
    req.headers = hdrs;
    req.body = payload;
    req.set_header("Content-Type", "application/json");
    req.response_handler = [relay](const httplib::Response& upstream_res) {
      bool accept = (upstream_res.status == 200);
      bool bad_ct = false;
      if (accept && upstream_res.has_header("Content-Type")) {
        const std::string ct = to_lower_ascii(upstream_res.get_header_value("Content-Type"));
        if (!ct.empty() && ct.find("text/event-stream") == std::string::npos) {
          bad_ct = true;
          accept = false;
        }
      }
      {
        std::lock_guard<std::mutex> lk(relay->mu);
        relay->status = upstream_res.status;
        relay->invalid_content_type = bad_ct;
        relay->headers_ready = true;
      }
      relay->cv.notify_all();
      return accept;
    };
    req.content_receiver = [relay](const char* data, std::size_t len, std::uint64_t /*offset*/,
                                   std::uint64_t /*total*/) {
      std::unique_lock<std::mutex> lk(relay->mu);
      if (relay->client_aborted) return false;
      if (len == 0) return true;

      if (!relay->first_valid_sse_ready) {
        relay->probe_buf.append(data, len);
        relay->parser.feed(std::string_view(data, len));
        if (relay->parser.invalid ||
            (!relay->parser.first_event_dispatched && relay->probe_buf.size() >= SseRelayState::kMaxProbeBytes)) {
          relay->invalid_sse = true;
          relay->cv.notify_all();
          return false;
        }
        if (relay->parser.first_event_dispatched) {
          relay->first_valid_sse_ready = true;
          relay->queued_bytes += relay->probe_buf.size();
          relay->chunks.push_back(std::move(relay->probe_buf));
          relay->probe_buf.clear();
          relay->cv.notify_all();
        }
        return true;
      }

      // Bounded queue backpressure: pause reading upstream socket until downstream drains or aborts.
      relay->cv.wait(lk, [&]() {
        return relay->client_aborted ||
               (relay->chunks.size() < SseRelayState::kMaxQueuedChunks &&
                relay->queued_bytes < SseRelayState::kMaxQueuedBytes);
      });
      if (relay->client_aborted) return false;
      relay->parser.feed(std::string_view(data, len));
      relay->queued_bytes += len;
      relay->chunks.emplace_back(data, len);
      relay->cv.notify_all();
      return true;
    };
    auto r = cli->send(req);
    {
      std::lock_guard<std::mutex> lk(relay->mu);
      if (!r && !relay->client_aborted) {
        relay->transport_error = true;
      }
      relay->done = true;
    }
    relay->cv.notify_all();
  });

  {
    std::unique_lock<std::mutex> lk(relay->mu);
    relay->cv.wait(lk, [&]() { return relay->first_valid_sse_ready || relay->done; });
    if (!relay->first_valid_sse_ready) {
      out.http_status = relay->status;
      if (!relay->headers_ready) {
        out.failure_reason = std::string(to_string(tier)) + "_unreachable";
      } else if (relay->status != 200) {
        out.failure_reason = std::string(to_string(tier)) + "_http_" + std::to_string(relay->status);
      } else if (relay->invalid_content_type) {
        out.failure_reason = std::string(to_string(tier)) + "_non_sse_content_type";
      } else if (relay->invalid_sse) {
        out.failure_reason = std::string(to_string(tier)) + "_invalid_sse";
      } else {
        out.failure_reason = std::string(to_string(tier)) + "_empty_sse";
      }
      relay->client_aborted = true;
      lk.unlock();
      relay->cv.notify_all();
      if (relay->worker.joinable()) relay->worker.join();
      return out;
    }
  }

  res.status = 200;
  res.set_header("Cache-Control", "no-cache");
  res.set_header("X-Accel-Buffering", "no");
  set_tier_headers(res, tier, route_reason, requested_tier);
  res.set_chunked_content_provider(
      "text/event-stream",
      [relay, tier](std::size_t /*offset*/, httplib::DataSink& sink) {
        for (;;) {
          std::string chunk;
          bool finished = false;
          bool had_error = false;
          bool saw_done = false;
          {
            std::unique_lock<std::mutex> lk(relay->mu);
            relay->cv.wait(lk, [&]() { return !relay->chunks.empty() || relay->done; });
            if (!relay->chunks.empty()) {
              chunk = std::move(relay->chunks.front());
              relay->chunks.pop_front();
              relay->queued_bytes -= std::min(relay->queued_bytes, chunk.size());
              relay->cv.notify_all();
            } else {
              finished = relay->done;
              had_error = relay->transport_error;
              saw_done = relay->parser.saw_done_event;
            }
          }
          if (!chunk.empty()) {
            if (!sink.write(chunk.data(), chunk.size())) {
              {
                std::lock_guard<std::mutex> lk(relay->mu);
                relay->client_aborted = true;
              }
              relay->cv.notify_all();
              return false;
            }
          } else if (finished) {
            if (had_error || !saw_done) {
              engine::server_log().warn(
                  "auto-scale: midstream SSE failure on tier={} (transport_error={}, saw_done={}); aborting chunked stream",
                  to_string(tier), had_error, saw_done);
              // Return false without sink.done() so HTTP/1.1 clients observe an incomplete chunked transfer
              // rather than mistaking a truncated upstream for clean completion.
              return false;
            }
            sink.done();
            return true;
          }
        }
      },
      [relay](bool /*success*/) {
        {
          std::lock_guard<std::mutex> lk(relay->mu);
          relay->client_aborted = true;
        }
        relay->cv.notify_all();
        if (relay->worker.joinable()) relay->worker.join();
      });

  out.ok = true;
  out.http_status = 200;
  return out;
}

}  // namespace ingine::serve
