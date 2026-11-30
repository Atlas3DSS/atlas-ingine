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
  out.erase("bridge_mode");
  out.erase("verified_ledger_context");
  out.erase("thermal_heatmap_context");
  out.erase("lace_steering");
  if (!endpoint.model_override.empty()) {
    out["model"] = endpoint.model_override;
  }
  out["stream"] = stream;
  return out;
}

void set_tier_headers(httplib::Response& res,
                      std::string_view actual_tier_label,
                      std::string_view route_reason,
                      std::optional<AutoScaleTier> requested_tier) {
  res.set_header("x-ingine-tier", std::string(actual_tier_label));
  res.set_header("x-ingine-route-reason", std::string(route_reason));
  if (requested_tier.has_value() && actual_tier_label != to_string(*requested_tier)) {
    res.set_header("x-ingine-requested-tier", to_string(*requested_tier));
  }
}

void set_tier_headers(httplib::Response& res,
                      AutoScaleTier actual_tier,
                      std::string_view route_reason,
                      std::optional<AutoScaleTier> requested_tier) {
  set_tier_headers(res, to_string(actual_tier), route_reason, requested_tier);
}

std::string truncate_utf8_safe(std::string_view s, std::size_t max_bytes) {
  if (s.size() <= max_bytes) return std::string(s);
  std::size_t cut = max_bytes;
  // Step back over UTF-8 continuation bytes (10xxxxxx).
  while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) --cut;
  return std::string(s.substr(0, cut));
}

const char* human_tier_brain_label(AutoScaleTier tier) noexcept {
  switch (tier) {
    case AutoScaleTier::Phone: return "on-device brain";
    case AutoScaleTier::Desktop: return "desktop GPU big brain";
    case AutoScaleTier::HomeServer: return "home server heavy brain";
    case AutoScaleTier::Dc: return "datacenter super-brain";
  }
  return "bigger brain";
}

std::string extract_latest_user_prompt(const Json& body) {
  std::string last_user;
  if (auto it = body.find("messages"); it != body.end() && it->is_array()) {
    for (const Json& msg : *it) {
      if (!msg.is_object()) continue;
      auto rit = msg.find("role");
      if (rit == msg.end() || !rit->is_string() || rit->get_ref<const std::string&>() != "user") continue;
      std::string text;
      if (auto cit = msg.find("content"); cit != msg.end()) extract_message_text(*cit, text);
      if (!text.empty()) last_user = std::move(text);
    }
  }
  return trim_ascii(last_user);
}

std::string make_bridge_sse_chunk(std::string_view delta_content, std::string_view wave_label) {
  Json chunk = {
      {"id", "ingine-bridge-08b"},
      {"object", "chat.completion.chunk"},
      {"choices",
       Json::array({{{"index", 0},
                     {"delta", {{"content", std::string(delta_content)}}},
                     {"finish_reason", nullptr}}})},
      {"ingine_wave", std::string(wave_label)},
  };
  return "data: " + dump(chunk) + "\n\n";
}

std::string strip_think_blocks_and_trim(std::string_view raw) {
  std::string s(raw);
  for (;;) {
    const std::size_t open = s.find("<think>");
    if (open == std::string::npos) break;
    const std::size_t close = s.find("</think>", open + 7);
    if (close == std::string::npos) {
      s.erase(open);
      break;
    }
    s.erase(open, (close + 8) - open);
  }
  return trim_ascii(s);
}

// Extracts incremental delta.content pieces from a 0.8B OpenAI SSE stream on strict blank-line boundaries.
struct BridgeSseExtractor {
  std::string line_carry;
  std::string pending_data;
  bool has_data = false;
  bool saw_done = false;
  bool in_think_block = false;
  std::string think_carry;

  template <typename EmitFn>
  void feed(std::string_view incoming, EmitFn&& on_delta) {
    if (incoming.empty() || saw_done) return;
    line_carry.append(incoming.data(), incoming.size());
    std::size_t pos = 0;
    for (;;) {
      const std::size_t nl = line_carry.find('\n', pos);
      if (nl == std::string::npos) break;
      std::string_view line(line_carry.data() + pos, nl - pos);
      if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
      pos = nl + 1;
      if (line.empty()) {
        if (has_data) {
          const std::string payload = trim_ascii(pending_data);
          pending_data.clear();
          has_data = false;
          if (payload == "[DONE]") {
            saw_done = true;
            break;
          }
          try {
            const Json ev = Json::parse(payload);
            if (ev.is_object() && ev.contains("choices") && ev["choices"].is_array() && !ev["choices"].empty()) {
              const Json& c0 = ev["choices"][0];
              if (c0.is_object() && c0.contains("delta") && c0["delta"].is_object()) {
                const Json& d = c0["delta"];
                if (auto cit = d.find("content"); cit != d.end() && cit->is_string()) {
                  std::string piece = cit->get<std::string>();
                  // Filter out accidental <think>...</think> spans if any appear.
                  if (!piece.empty()) {
                    think_carry.append(piece);
                    std::string visible;
                    while (!think_carry.empty()) {
                      if (in_think_block) {
                        const std::size_t end_tag = think_carry.find("</think>");
                        if (end_tag == std::string::npos) {
                          if (think_carry.size() > 8) think_carry.erase(0, think_carry.size() - 8);
                          break;
                        }
                        think_carry.erase(0, end_tag + 8);
                        in_think_block = false;
                      } else {
                        const std::size_t start_tag = think_carry.find("<think>");
                        if (start_tag == std::string::npos) {
                          // Keep up to 6 trailing bytes only if they could start "<think>".
                          std::size_t keep = 0;
                          const std::size_t lt = think_carry.rfind('<');
                          if (lt != std::string::npos && think_carry.size() - lt < 7) {
                            const std::string_view tail(think_carry.data() + lt, think_carry.size() - lt);
                            if (std::string_view("<think>").substr(0, tail.size()) == tail) {
                              keep = tail.size();
                            }
                          }
                          visible.append(think_carry.data(), think_carry.size() - keep);
                          think_carry.erase(0, think_carry.size() - keep);
                          break;
                        }
                        visible.append(think_carry.data(), start_tag);
                        think_carry.erase(0, start_tag + 7);
                        in_think_block = true;
                      }
                    }
                    if (!visible.empty()) on_delta(visible);
                  }
                }
              }
            }
          } catch (const Json::exception&) {
          }
        }
        continue;
      }
      if (line.front() == ':') continue;
      const std::size_t colon = line.find(':');
      const std::string_view field = (colon == std::string_view::npos) ? line : line.substr(0, colon);
      std::string_view value = (colon == std::string_view::npos) ? std::string_view{} : line.substr(colon + 1);
      if (!value.empty() && value.front() == ' ') value.remove_prefix(1);
      if (field == "data") {
        if (has_data) pending_data.push_back('\n');
        pending_data.append(value.data(), value.size());
        has_data = true;
      }
    }
    if (pos > 0) line_carry.erase(0, pos);
  }
};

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

const char* to_string(AutoScaleBridgeMode mode) noexcept {
  switch (mode) {
    case AutoScaleBridgeMode::Off: return "off";
    case AutoScaleBridgeMode::Seamless: return "seamless";
    case AutoScaleBridgeMode::Lace4thWall: return "lace-4th-wall";
  }
  return "off";
}

AutoScaleBridgeMode parse_auto_scale_bridge_mode(std::string_view s) {
  const std::string low = to_lower_ascii(trim_ascii(s));
  if (low.empty() || low == "off" || low == "none" || low == "false" || low == "0") {
    return AutoScaleBridgeMode::Off;
  }
  if (low == "seamless" || low == "opening" || low == "clause1") {
    return AutoScaleBridgeMode::Seamless;
  }
  if (low == "lace-4th-wall" || low == "lace_4th_wall" || low == "lace" || low == "4th-wall" ||
      low == "fourth-wall" || low == "whimsical") {
    return AutoScaleBridgeMode::Lace4thWall;
  }
  throw std::invalid_argument("invalid auto-scale bridge mode '" + std::string(s) +
                              "' (expected 'off', 'seamless', or 'lace-4th-wall')");
}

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
  check_ep("fast_talker", opts.fast_talker);
  check_ep("desktop", opts.desktop);
  check_ep("home_server", opts.home_server);
  check_ep("dc", opts.dc);
  if (opts.bridge_max_tokens < 8 || opts.bridge_max_tokens > 96) {
    throw std::invalid_argument("auto-scale bridge_max_tokens must be in [8, 96]");
  }
  if (opts.bridge_timeout_ms < 200 || opts.bridge_timeout_ms > 15000) {
    throw std::invalid_argument("auto-scale bridge_timeout_ms must be in [200, 15000]");
  }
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

Json build_fast_talker_bridge_request(AutoScaleTier target_tier,
                                      const Json& incoming_body,
                                      const AutoScaleBridgeContext& ctx,
                                      const AutoScaleOptions& opts,
                                      bool stream) {
  const std::string user_prompt = truncate_utf8_safe(extract_latest_user_prompt(incoming_body), 320);
  const char* brain_label = human_tier_brain_label(target_tier);

  std::string sys;
  if (ctx.mode == AutoScaleBridgeMode::Seamless) {
    sys = "You are Atlas Inkling's instant 0.8B opening-clause fast talker running locally on the user's device. "
          "Write STRICTLY ONE crisp, grounded opening sentence (10 to 20 words) that directly frames the user's "
          "question using any verified facts below, ending with a period. A deeper ";
    sys += brain_label;
    sys += " will immediately continue right after your sentence, so do not answer the whole question and never use "
           "stalling filler.";
  } else {
    sys = "You are Lace, the sharp, warm, whimsical 0.8B fast-talker co-pilot running right on the user's phone. "
          "You are escalating this turn to the ";
    sys += brain_label;
    sys += " right now. Break the 4th wall with ONE short, fresh, playful sentence (9 to 20 words) acknowledging "
           "you're poking the bigger brain for them while staying grounded in the user's exact topic and any "
           "verified facts below. Never repeat canned slogans, never guess the final answer, and output plain text only.";
  }
  if (!ctx.lace_steering.empty()) {
    sys += "\nLace persona steering: ";
    sys += truncate_utf8_safe(trim_ascii(ctx.lace_steering), 220);
  }
  if (!ctx.verified_ledger.empty()) {
    sys += "\nVerified Ledger facts (stay strictly consistent with these):\n";
    sys += truncate_utf8_safe(trim_ascii(ctx.verified_ledger), 420);
  }
  if (!ctx.thermal_heatmap.empty()) {
    sys += "\nActive thermal heatmap focus:\n";
    sys += truncate_utf8_safe(trim_ascii(ctx.thermal_heatmap), 240);
  }

  std::string user_msg = "User's request: ";
  user_msg += user_prompt.empty() ? "(general request)" : user_prompt;
  if (ctx.mode == AutoScaleBridgeMode::Seamless) {
    user_msg += "\nWrite your single grounded opening sentence now:";
  } else {
    user_msg += "\nWrite your single whimsical 4th-wall handoff sentence now:";
  }

  Json out = {
      {"messages",
       Json::array({
           {{"role", "system"}, {"content", std::move(sys)}},
           {{"role", "user"}, {"content", std::move(user_msg)}},
       })},
      {"max_tokens", std::clamp(opts.bridge_max_tokens, 8, 96)},
      {"temperature", (ctx.mode == AutoScaleBridgeMode::Lace4thWall) ? 0.75 : 0.2},
      {"top_p", 0.9},
      {"stream", stream},
      {"chat_template_kwargs", {{"enable_thinking", false}}},
  };
  if (!opts.fast_talker.model_override.empty()) {
    out["model"] = opts.fast_talker.model_override;
  } else if (auto it = incoming_body.find("model"); it != incoming_body.end() && it->is_string()) {
    out["model"] = *it;
  } else {
    out["model"] = "fast-talker-0.8b";
  }
  return out;
}

AutoScaleBridgeContext resolve_auto_scale_bridge_context(const Json& body,
                                                         const std::optional<std::string>& header_bridge_mode,
                                                         const std::optional<std::string>& header_ledger_ctx,
                                                         const std::optional<std::string>& header_heatmap_ctx,
                                                         const std::optional<std::string>& header_lace_steering,
                                                         const AutoScaleOptions& opts) {
  AutoScaleBridgeContext ctx;
  if (!opts.enabled || !opts.fast_talker.configured()) {
    return ctx;
  }
  ctx.mode = opts.bridge_mode;
  std::string raw_mode;
  if (header_bridge_mode.has_value() && !trim_ascii(*header_bridge_mode).empty()) {
    raw_mode = trim_ascii(*header_bridge_mode);
  } else if (auto it = body.find("bridge_mode"); it != body.end() && !it->is_null()) {
    if (!it->is_string()) throw BadRequest("bridge_mode must be a string", "bridge_mode");
    raw_mode = trim_ascii(it->get_ref<const std::string&>());
  }
  if (!raw_mode.empty()) {
    try {
      ctx.mode = parse_auto_scale_bridge_mode(raw_mode);
    } catch (const std::invalid_argument& e) {
      throw BadRequest(e.what(), "bridge_mode");
    }
  }
  auto read_str_field = [&](const std::optional<std::string>& hdr, const char* key) -> std::string {
    if (hdr.has_value() && !trim_ascii(*hdr).empty()) return trim_ascii(*hdr);
    if (auto it = body.find(key); it != body.end() && it->is_string()) {
      return trim_ascii(it->get_ref<const std::string&>());
    }
    return {};
  };
  ctx.verified_ledger = read_str_field(header_ledger_ctx, "verified_ledger_context");
  ctx.thermal_heatmap = read_str_field(header_heatmap_ctx, "thermal_heatmap_context");
  ctx.lace_steering = read_str_field(header_lace_steering, "lace_steering");
  return ctx;
}

namespace {

AutoScaleForwardResult forward_direct_impl(std::string_view tier_label,
                                           const AutoScaleEndpoint& endpoint,
                                           const Json& incoming_body,
                                           bool stream,
                                           std::string_view route_reason,
                                           std::optional<AutoScaleTier> requested_tier,
                                           httplib::Response& res) {
  AutoScaleForwardResult out;
  if (!endpoint.configured()) {
    out.failure_reason = std::string(tier_label) + "_unconfigured";
    return out;
  }

  ParsedUpstreamUrl url;
  try {
    url = parse_upstream_url(endpoint.base_url);
  } catch (const std::exception&) {
    out.failure_reason = std::string(tier_label) + "_invalid_url";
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
      out.failure_reason = std::string(tier_label) + "_unreachable";
      return out;
    }
    out.http_status = r->status;
    if (r->status != 200 || r->body.empty()) {
      out.failure_reason = std::string(tier_label) + "_http_" + std::to_string(r->status);
      return out;
    }
    // Validate JSON response so corrupted/non-JSON upstreams trigger clean fallback.
    try {
      const Json check = Json::parse(r->body);
      if (!check.is_object()) {
        out.failure_reason = std::string(tier_label) + "_invalid_json";
        return out;
      }
    } catch (const Json::exception&) {
      out.failure_reason = std::string(tier_label) + "_invalid_json";
      return out;
    }
    res.status = 200;
    set_tier_headers(res, tier_label, route_reason, requested_tier);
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
        out.failure_reason = std::string(tier_label) + "_unreachable";
      } else if (relay->status != 200) {
        out.failure_reason = std::string(tier_label) + "_http_" + std::to_string(relay->status);
      } else if (relay->invalid_content_type) {
        out.failure_reason = std::string(tier_label) + "_non_sse_content_type";
      } else if (relay->invalid_sse) {
        out.failure_reason = std::string(tier_label) + "_invalid_sse";
      } else {
        out.failure_reason = std::string(tier_label) + "_empty_sse";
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
  set_tier_headers(res, tier_label, route_reason, requested_tier);
  const std::string tier_copy(tier_label);
  res.set_chunked_content_provider(
      "text/event-stream",
      [relay, tier_copy](std::size_t /*offset*/, httplib::DataSink& sink) {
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
                  tier_copy, had_error, saw_done);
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

// Single-mutex parallel wave coordinator: streams 0.8B Fast Talker bridge tokens immediately while
// the escalated upstream big brain prefills in parallel, preserving strict SSE validation and fallback.
struct ParallelWaveState {
  static constexpr std::size_t kMaxQueuedChunks = 64;
  static constexpr std::size_t kMaxQueuedBytes = 1024u * 1024u;
  static constexpr std::size_t kMaxBridgeChunks = 128;

  std::mutex mu;
  std::condition_variable cv;

  // Upstream big-brain stream state
  bool upstream_headers_ready = false;
  bool upstream_headers_ok = false;
  bool upstream_first_sse_ready = false;
  bool upstream_invalid_ct = false;
  bool upstream_invalid_sse = false;
  bool upstream_transport_error = false;
  int upstream_status = 0;
  bool upstream_done = false;
  SseEventParser upstream_parser;
  std::string upstream_probe_buf;
  std::size_t upstream_queued_bytes = 0;
  std::deque<std::string> upstream_chunks;

  // Local 0.8B Fast Talker bridge stream state
  bool bridge_first_content_ready = false;
  bool bridge_done = false;
  bool bridge_aborted = false;
  std::deque<std::string> bridge_chunks;
  int bridge_chunks_emitted = 0;

  bool client_aborted = false;
  std::thread upstream_worker;
  std::thread bridge_worker;

  void stop_and_join() {
    {
      std::lock_guard<std::mutex> lk(mu);
      client_aborted = true;
      bridge_aborted = true;
    }
    cv.notify_all();
    if (bridge_worker.joinable()) bridge_worker.join();
    if (upstream_worker.joinable()) upstream_worker.join();
  }

  ~ParallelWaveState() { stop_and_join(); }
};

}  // namespace

AutoScaleForwardResult forward_chat_completion_to_fast_talker(const AutoScaleEndpoint& fast_talker,
                                                              const Json& incoming_body,
                                                              bool stream,
                                                              std::string_view route_reason,
                                                              std::optional<AutoScaleTier> requested_tier,
                                                              httplib::Response& res) {
  return forward_direct_impl("phone_fast_talker", fast_talker, incoming_body, stream, route_reason, requested_tier,
                             res);
}

AutoScaleForwardResult forward_chat_completion_to_tier(AutoScaleTier tier,
                                                       const AutoScaleEndpoint& endpoint,
                                                       const Json& incoming_body,
                                                       bool stream,
                                                       std::string_view route_reason,
                                                       std::optional<AutoScaleTier> requested_tier,
                                                       httplib::Response& res) {
  return forward_chat_completion_to_tier(tier, endpoint, incoming_body, stream, route_reason, requested_tier,
                                         /*bridge_ctx=*/nullptr, /*opts=*/nullptr, res);
}

AutoScaleForwardResult forward_chat_completion_to_tier(AutoScaleTier tier,
                                                       const AutoScaleEndpoint& endpoint,
                                                       const Json& incoming_body,
                                                       bool stream,
                                                       std::string_view route_reason,
                                                       std::optional<AutoScaleTier> requested_tier,
                                                       const AutoScaleBridgeContext* bridge_ctx,
                                                       const AutoScaleOptions* opts,
                                                       httplib::Response& res) {
  const bool use_bridge = bridge_ctx != nullptr && bridge_ctx->mode != AutoScaleBridgeMode::Off && opts != nullptr &&
                          opts->fast_talker.configured();
  if (!use_bridge) {
    return forward_direct_impl(to_string(tier), endpoint, incoming_body, stream, route_reason, requested_tier, res);
  }

  AutoScaleForwardResult out;
  if (!endpoint.configured()) {
    out.failure_reason = std::string(to_string(tier)) + "_unconfigured";
    return out;
  }
  ParsedUpstreamUrl up_url;
  try {
    up_url = parse_upstream_url(endpoint.base_url);
  } catch (const std::exception&) {
    out.failure_reason = std::string(to_string(tier)) + "_invalid_url";
    return out;
  }
  ParsedUpstreamUrl ft_url;
  try {
    ft_url = parse_upstream_url(opts->fast_talker.base_url);
  } catch (const std::exception&) {
    // Bad fast-talker URL should never block the escalated tier.
    return forward_direct_impl(to_string(tier), endpoint, incoming_body, stream, route_reason, requested_tier, res);
  }

  const Json up_body = prepare_forwarded_body(incoming_body, endpoint, stream);
  const std::string up_payload = dump(up_body);
  const std::string up_path = completions_path_for(up_url);
  httplib::Headers up_hdrs;
  up_hdrs.emplace("Accept", stream ? "text/event-stream" : "application/json");
  up_hdrs.emplace("X-Ingine-Auto-Scale-Hop", "1");
  if (!endpoint.api_key.empty()) {
    up_hdrs.emplace("Authorization", "Bearer " + endpoint.api_key);
  }

  const Json ft_body = build_fast_talker_bridge_request(tier, incoming_body, *bridge_ctx, *opts, stream);
  const std::string ft_payload = dump(ft_body);
  const std::string ft_path = completions_path_for(ft_url);
  AutoScaleEndpoint ft_ep = opts->fast_talker;
  ft_ep.read_timeout_ms = std::min(ft_ep.read_timeout_ms, std::max(500, opts->bridge_timeout_ms));
  httplib::Headers ft_hdrs;
  ft_hdrs.emplace("Accept", stream ? "text/event-stream" : "application/json");
  ft_hdrs.emplace("X-Ingine-Auto-Scale-Hop", "1");
  if (!ft_ep.api_key.empty()) {
    ft_hdrs.emplace("Authorization", "Bearer " + ft_ep.api_key);
  }

  if (!stream) {
    // Run 0.8B Fast Talker bridge and escalated upstream in parallel.
    struct BridgeJsonResult {
      std::mutex mu;
      std::condition_variable cv;
      bool done = false;
      std::string text;
      int completion_tokens = 0;
      double elapsed_ms = 0.0;
    };
    auto bres = std::make_shared<BridgeJsonResult>();
    const auto t0 = std::chrono::steady_clock::now();
    std::thread ft_thread([bres, ft_url, ft_ep, ft_hdrs, ft_path, ft_payload, t0]() {
      auto cli = make_upstream_client(ft_url, ft_ep);
      auto r = cli->Post(ft_path, ft_hdrs, ft_payload, "application/json");
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::string text;
      int toks = 0;
      if (r && r->status == 200 && !r->body.empty()) {
        try {
          const Json j = Json::parse(r->body);
          if (j.is_object() && j.contains("choices") && j["choices"].is_array() && !j["choices"].empty()) {
            const Json& c0 = j["choices"][0];
            if (c0.is_object() && c0.contains("message") && c0["message"].is_object()) {
              if (auto cit = c0["message"].find("content"); cit != c0["message"].end() && cit->is_string()) {
                text = strip_think_blocks_and_trim(cit->get_ref<const std::string&>());
              }
            }
          }
          if (j.is_object() && j.contains("usage") && j["usage"].is_object()) {
            if (auto ct = j["usage"].find("completion_tokens"); ct != j["usage"].end() && ct->is_number_integer()) {
              toks = ct->get<int>();
            }
          }
        } catch (const Json::exception&) {
        }
      }
      {
        std::lock_guard<std::mutex> lk(bres->mu);
        bres->text = std::move(text);
        bres->completion_tokens = toks;
        bres->elapsed_ms = ms;
        bres->done = true;
      }
      bres->cv.notify_all();
    });

    auto up_cli = make_upstream_client(up_url, endpoint);
    auto r = up_cli->Post(up_path, up_hdrs, up_payload, "application/json");
    if (!r) {
      ft_thread.join();
      out.failure_reason = std::string(to_string(tier)) + "_unreachable";
      return out;
    }
    out.http_status = r->status;
    if (r->status != 200 || r->body.empty()) {
      ft_thread.join();
      out.failure_reason = std::string(to_string(tier)) + "_http_" + std::to_string(r->status);
      return out;
    }
    Json up_json;
    try {
      up_json = Json::parse(r->body);
      if (!up_json.is_object()) {
        ft_thread.join();
        out.failure_reason = std::string(to_string(tier)) + "_invalid_json";
        return out;
      }
    } catch (const Json::exception&) {
      ft_thread.join();
      out.failure_reason = std::string(to_string(tier)) + "_invalid_json";
      return out;
    }

    // Join the parallel 0.8B bridge (bounded already by ft_ep.read_timeout_ms).
    ft_thread.join();
    std::string bridge_text;
    int bridge_tokens = 0;
    double bridge_ms = 0.0;
    {
      std::lock_guard<std::mutex> lk(bres->mu);
      bridge_text = bres->text;
      bridge_tokens = bres->completion_tokens;
      bridge_ms = bres->elapsed_ms;
    }

    res.status = 200;
    set_tier_headers(res, tier, route_reason, requested_tier);
    res.set_header("x-ingine-bridge-mode", to_string(bridge_ctx->mode));
    res.set_header("x-ingine-bridge-tier", "phone_fast_talker");
    if (!bridge_text.empty()) {
      res.set_header("x-ingine-bridge-status", "prepended");
      if (up_json.contains("choices") && up_json["choices"].is_array() && !up_json["choices"].empty() &&
          up_json["choices"][0].is_object() && up_json["choices"][0].contains("message") &&
          up_json["choices"][0]["message"].is_object()) {
        auto& msg = up_json["choices"][0]["message"];
        const std::string orig =
            (msg.contains("content") && msg["content"].is_string()) ? msg["content"].get<std::string>() : "";
        msg["content"] = orig.empty() ? bridge_text : (bridge_text + "\n\n" + orig);
      }
      up_json["ingine_bridge"] = {
          {"mode", to_string(bridge_ctx->mode)},
          {"tier", "phone_fast_talker"},
          {"text", bridge_text},
          {"tokens", bridge_tokens},
          {"elapsed_ms", bridge_ms},
          {"ledger_grounded", !bridge_ctx->verified_ledger.empty()},
          {"heatmap_grounded", !bridge_ctx->thermal_heatmap.empty()},
      };
      res.set_content(dump(up_json), "application/json");
    } else {
      res.set_header("x-ingine-bridge-status", "empty");
      res.set_content(r->body, "application/json");
    }
    out.ok = true;
    return out;
  }

  // Streaming SSE parallel wave: start escalated upstream AND local 0.8B Fast Talker bridge simultaneously.
  auto state = std::make_shared<ParallelWaveState>();
  const auto bridge_deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(std::clamp(opts->bridge_timeout_ms, 200, 15000));

  state->upstream_worker = std::thread([state, up_url, endpoint, up_hdrs, up_path, up_payload]() {
    auto cli = make_upstream_client(up_url, endpoint);
    httplib::Request req;
    req.method = "POST";
    req.path = up_path;
    req.headers = up_hdrs;
    req.body = up_payload;
    req.set_header("Content-Type", "application/json");
    req.response_handler = [state](const httplib::Response& upstream_res) {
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
        std::lock_guard<std::mutex> lk(state->mu);
        state->upstream_status = upstream_res.status;
        state->upstream_invalid_ct = bad_ct;
        state->upstream_headers_ready = true;
        state->upstream_headers_ok = accept;
      }
      state->cv.notify_all();
      return accept;
    };
    req.content_receiver = [state](const char* data, std::size_t len, std::uint64_t /*offset*/,
                                   std::uint64_t /*total*/) {
      std::unique_lock<std::mutex> lk(state->mu);
      if (state->client_aborted) return false;
      if (len == 0) return true;
      if (!state->upstream_first_sse_ready) {
        state->upstream_probe_buf.append(data, len);
        state->upstream_parser.feed(std::string_view(data, len));
        if (state->upstream_parser.invalid ||
            (!state->upstream_parser.first_event_dispatched &&
             state->upstream_probe_buf.size() >= SseRelayState::kMaxProbeBytes)) {
          state->upstream_invalid_sse = true;
          state->cv.notify_all();
          return false;
        }
        if (state->upstream_parser.first_event_dispatched) {
          state->upstream_first_sse_ready = true;
          state->upstream_queued_bytes += state->upstream_probe_buf.size();
          state->upstream_chunks.push_back(std::move(state->upstream_probe_buf));
          state->upstream_probe_buf.clear();
          state->cv.notify_all();
        }
        return true;
      }
      state->cv.wait(lk, [&]() {
        return state->client_aborted ||
               (state->upstream_chunks.size() < ParallelWaveState::kMaxQueuedChunks &&
                state->upstream_queued_bytes < ParallelWaveState::kMaxQueuedBytes);
      });
      if (state->client_aborted) return false;
      state->upstream_parser.feed(std::string_view(data, len));
      state->upstream_queued_bytes += len;
      state->upstream_chunks.emplace_back(data, len);
      state->cv.notify_all();
      return true;
    };
    auto r = cli->send(req);
    {
      std::lock_guard<std::mutex> lk(state->mu);
      if (!r && !state->client_aborted) {
        state->upstream_transport_error = true;
      }
      state->upstream_done = true;
    }
    state->cv.notify_all();
  });

  state->bridge_worker = std::thread([state, ft_url, ft_ep, ft_hdrs, ft_path, ft_payload, bridge_deadline]() {
    auto cli = make_upstream_client(ft_url, ft_ep);
    httplib::Request req;
    req.method = "POST";
    req.path = ft_path;
    req.headers = ft_hdrs;
    req.body = ft_payload;
    req.set_header("Content-Type", "application/json");
    BridgeSseExtractor extractor;
    req.response_handler = [state](const httplib::Response& ft_res) {
      if (ft_res.status != 200) return false;
      if (ft_res.has_header("Content-Type")) {
        const std::string ct = to_lower_ascii(ft_res.get_header_value("Content-Type"));
        if (!ct.empty() && ct.find("text/event-stream") == std::string::npos) return false;
      }
      std::lock_guard<std::mutex> lk(state->mu);
      return !state->bridge_aborted && !state->client_aborted;
    };
    req.content_receiver = [state, &extractor, bridge_deadline](const char* data, std::size_t len,
                                                                std::uint64_t /*offset*/, std::uint64_t /*total*/) {
      if (std::chrono::steady_clock::now() >= bridge_deadline) return false;
      {
        std::lock_guard<std::mutex> lk(state->mu);
        if (state->bridge_aborted || state->client_aborted) return false;
      }
      if (len == 0) return true;
      bool keep_going = true;
      extractor.feed(std::string_view(data, len), [&](const std::string& delta) {
        std::lock_guard<std::mutex> lk(state->mu);
        if (state->bridge_aborted || state->client_aborted ||
            state->bridge_chunks_emitted >= static_cast<int>(ParallelWaveState::kMaxBridgeChunks)) {
          keep_going = false;
          return;
        }
        bool has_non_ws = false;
        for (unsigned char c : delta) {
          if (!std::isspace(c)) {
            has_non_ws = true;
            break;
          }
        }
        if (!state->bridge_first_content_ready && !has_non_ws) return;
        state->bridge_chunks.push_back(make_bridge_sse_chunk(delta, "bridge_0.8b"));
        ++state->bridge_chunks_emitted;
        if (!state->bridge_first_content_ready && has_non_ws) {
          state->bridge_first_content_ready = true;
        }
        state->cv.notify_all();
      });
      return keep_going && !extractor.saw_done;
    };
    (void)cli->send(req);
    {
      std::lock_guard<std::mutex> lk(state->mu);
      state->bridge_done = true;
    }
    state->cv.notify_all();
  });

  bool stream_bridge_wave = false;
  {
    std::unique_lock<std::mutex> lk(state->mu);
    state->cv.wait(lk, [&]() {
      return state->upstream_first_sse_ready || state->upstream_done ||
             (state->upstream_headers_ok && state->bridge_first_content_ready);
    });
    if (state->upstream_done && !state->upstream_first_sse_ready) {
      // Escalated upstream failed before emitting any valid SSE event -> leave `res` uncommitted for fallback!
      out.http_status = state->upstream_status;
      if (!state->upstream_headers_ready) {
        out.failure_reason = std::string(to_string(tier)) + "_unreachable";
      } else if (state->upstream_status != 200) {
        out.failure_reason = std::string(to_string(tier)) + "_http_" + std::to_string(state->upstream_status);
      } else if (state->upstream_invalid_ct) {
        out.failure_reason = std::string(to_string(tier)) + "_non_sse_content_type";
      } else if (state->upstream_invalid_sse) {
        out.failure_reason = std::string(to_string(tier)) + "_invalid_sse";
      } else {
        out.failure_reason = std::string(to_string(tier)) + "_empty_sse";
      }
      lk.unlock();
      state->stop_and_join();
      return out;
    }
    if (state->upstream_first_sse_ready) {
      // Upstream already delivered its first valid SSE event before bridge emitted anything -> skip bridge!
      state->bridge_aborted = true;
      stream_bridge_wave = false;
    } else {
      // Upstream accepted HTTP 200 text/event-stream and is prefilling; 0.8B bridge is ready to stream right now!
      stream_bridge_wave = true;
    }
  }
  state->cv.notify_all();

  res.status = 200;
  res.set_header("Cache-Control", "no-cache");
  res.set_header("X-Accel-Buffering", "no");
  set_tier_headers(res, tier, route_reason, requested_tier);
  res.set_header("x-ingine-bridge-mode", to_string(bridge_ctx->mode));
  res.set_header("x-ingine-bridge-tier", "phone_fast_talker");
  res.set_header("x-ingine-bridge-status", stream_bridge_wave ? "streamed" : "skipped_upstream_faster");

  res.set_chunked_content_provider(
      "text/event-stream",
      [state, tier, stream_bridge_wave, bridge_deadline](std::size_t /*offset*/, httplib::DataSink& sink) {
        // Phase 1: Drain live 0.8B Lace-steered bridge wave (bounded by bridge_deadline).
        if (stream_bridge_wave) {
          bool wrote_bridge = false;
          for (;;) {
            std::string bchunk;
            bool bdone = false;
            {
              std::unique_lock<std::mutex> lk(state->mu);
              if (state->bridge_chunks.empty() && !state->bridge_done) {
                if (!state->cv.wait_until(lk, bridge_deadline,
                                          [&]() { return !state->bridge_chunks.empty() || state->bridge_done; })) {
                  state->bridge_aborted = true;
                  bdone = true;
                }
              }
              if (!state->bridge_chunks.empty()) {
                bchunk = std::move(state->bridge_chunks.front());
                state->bridge_chunks.pop_front();
              } else if (state->bridge_done) {
                bdone = true;
              }
            }
            if (!bchunk.empty()) {
              if (!sink.write(bchunk.data(), bchunk.size())) {
                {
                  std::lock_guard<std::mutex> lk(state->mu);
                  state->client_aborted = true;
                  state->bridge_aborted = true;
                }
                state->cv.notify_all();
                return false;
              }
              wrote_bridge = true;
            } else if (bdone) {
              break;
            }
          }
          // Phase 2: Clean paragraph boundary separating 0.8B Lace bridge from Big Brain wave.
          if (wrote_bridge) {
            const std::string sep = make_bridge_sse_chunk("\n\n", "bridge_handoff");
            if (!sink.write(sep.data(), sep.size())) {
              {
                std::lock_guard<std::mutex> lk(state->mu);
                state->client_aborted = true;
                state->bridge_aborted = true;
              }
              state->cv.notify_all();
              return false;
            }
          }
        }

        // Phase 3: Stream buffered + live validated upstream Big Brain SSE events to [DONE].
        for (;;) {
          std::string chunk;
          bool finished = false;
          bool had_error = false;
          bool saw_done = false;
          {
            std::unique_lock<std::mutex> lk(state->mu);
            state->cv.wait(lk, [&]() { return !state->upstream_chunks.empty() || state->upstream_done; });
            if (!state->upstream_chunks.empty()) {
              chunk = std::move(state->upstream_chunks.front());
              state->upstream_chunks.pop_front();
              state->upstream_queued_bytes -= std::min(state->upstream_queued_bytes, chunk.size());
              state->cv.notify_all();
            } else {
              finished = state->upstream_done;
              had_error = state->upstream_transport_error || !state->upstream_first_sse_ready;
              saw_done = state->upstream_parser.saw_done_event;
            }
          }
          if (!chunk.empty()) {
            if (!sink.write(chunk.data(), chunk.size())) {
              {
                std::lock_guard<std::mutex> lk(state->mu);
                state->client_aborted = true;
                state->bridge_aborted = true;
              }
              state->cv.notify_all();
              return false;
            }
          } else if (finished) {
            if (had_error || !saw_done) {
              engine::server_log().warn(
                  "auto-scale: midstream SSE failure on tier={} after bridge (transport_error={}, saw_done={}); aborting chunked stream",
                  to_string(tier), had_error, saw_done);
              return false;
            }
            sink.done();
            return true;
          }
        }
      },
      [state](bool /*success*/) { state->stop_and_join(); });

  out.ok = true;
  out.http_status = 200;
  return out;
}

}  // namespace ingine::serve
