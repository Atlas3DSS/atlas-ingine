// Opt-in 4-Tier Invisible Auto-Scale Router (#1049 / #1051):
//   Tier 0: phone       (local device, e.g. Galaxy S24 Ultra Adreno 750 Vulkan)
//   Tier 1: desktop     (FREE hop 1, e.g. RTX 4090 desktop)
//   Tier 2: home_server (FREE hop 2, e.g. multi-V100 / PRO 6000 home server)
//   Tier 3: dc          (paid burst only when explicitly opted-in, e.g. Datacenter NVIDIA B300)
//
// Invariants:
//   1. STRICTLY DEFAULT-OFF (AutoScaleOptions::enabled == false => zero outbound HTTP calls ever).
//   2. Paid DC burst requires explicit AutoScaleOptions::allow_paid_dc == true in addition to enabled == true.
//   3. Stateless per-turn classification: heavy turns escalate, simple follow-up turns scale back down to phone.
//   4. Every response carries explicit `x-ingine-tier` and `x-ingine-route-reason` headers.
//   5. Deterministic downward fallback chain (dc -> home_server -> desktop -> phone) on any upstream error.
#pragma once

#include "serve/openai.h"

#include <httplib.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::serve {

enum class AutoScaleTier : std::uint8_t {
  Phone = 0,
  Desktop = 1,
  HomeServer = 2,
  Dc = 3,
};

const char* to_string(AutoScaleTier tier) noexcept;
AutoScaleTier parse_auto_scale_tier(std::string_view s);

enum class AutoScaleBridgeMode : std::uint8_t {
  Off = 0,
  Seamless = 1,
  Lace4thWall = 2,
};

const char* to_string(AutoScaleBridgeMode mode) noexcept;
AutoScaleBridgeMode parse_auto_scale_bridge_mode(std::string_view s);

// The three text fields come from the caller (request headers or body). The server does not verify them.
struct AutoScaleBridgeContext {
  AutoScaleBridgeMode mode = AutoScaleBridgeMode::Off;
  std::string verified_ledger;
  std::string thermal_heatmap;
  std::string lace_steering;
};

struct ParsedUpstreamUrl {
  std::string scheme;  // "http" or "https"
  std::string host;
  int port = 0;
  std::string base_path;  // "" or "/prefix" without trailing slash
};

// Validates and parses an upstream OpenAI base URL (e.g. "http://127.0.0.1:8010" or "http://host:8000/v1").
// Rejects non-http(s) schemes, embedded credentials ('@'), whitespace/control chars, and https if TLS is unavailable.
ParsedUpstreamUrl parse_upstream_url(std::string_view raw_url);

struct AutoScaleEndpoint {
  std::string base_url;        // empty => unconfigured
  std::string api_key;         // optional Bearer token; strictly isolated to this tier, never logged
  std::string model_override;  // optional model id rewrite for forwarded requests
  int connect_timeout_ms = 2500;
  int read_timeout_ms = 60000;

  [[nodiscard]] bool configured() const noexcept { return !base_url.empty(); }
};

struct AutoScaleThresholds {
  int desktop_prompt_tokens = 2048;
  int home_prompt_tokens = 8192;
  int dc_prompt_tokens = 32768;
  int desktop_max_tokens = 512;
  int home_max_tokens = 2048;
  int dc_max_tokens = 8192;
};

struct AutoScaleOptions {
  // STRICTLY DEFAULT-OFF: local-only privacy preserved until explicitly enabled by the user.
  bool enabled = false;
  // Paid datacenter burst tier is additionally gated behind explicit opt-in (first two hops are free).
  bool allow_paid_dc = false;
  AutoScaleTier local_tier = AutoScaleTier::Phone;
  // Optional local 0.8B Fast Talker endpoint (e.g. on-device ARM64 KleidiAI llama-server) used for
  // opt-in parallel escalation bridging and optional fast Tier-0 simple turns.
  AutoScaleEndpoint fast_talker;
  bool phone_uses_fast_talker = false;
  AutoScaleBridgeMode bridge_mode = AutoScaleBridgeMode::Off;
  int bridge_max_tokens = 28;
  int bridge_timeout_ms = 3500;
  AutoScaleEndpoint desktop;
  AutoScaleEndpoint home_server;
  AutoScaleEndpoint dc;
  AutoScaleThresholds thresholds;

  [[nodiscard]] const AutoScaleEndpoint* endpoint_for(AutoScaleTier tier) const noexcept {
    switch (tier) {
      case AutoScaleTier::Desktop: return &desktop;
      case AutoScaleTier::HomeServer: return &home_server;
      case AutoScaleTier::Dc: return &dc;
      case AutoScaleTier::Phone: return nullptr;
    }
    return nullptr;
  }
};

struct AutoScalePlan {
  AutoScaleTier requested_tier = AutoScaleTier::Phone;  // desired tier before paid-DC/availability cap
  AutoScaleTier target_tier = AutoScaleTier::Phone;     // highest eligible tier to attempt first
  std::string reason = "auto_scale_disabled";
  int est_prompt_tokens = 0;
  int last_user_chars = 0;
  int max_tokens = 0;
};

// Validates AutoScaleOptions eagerly when enabled (throws std::invalid_argument on bad URLs/timeouts/thresholds).
void validate_auto_scale_options(const AutoScaleOptions& opts);

// Evaluates per-turn routing policy on an incoming OpenAI /v1/chat/completions JSON body.
// When opts.enabled == false, always returns local_tier with reason "auto_scale_disabled" (ignores overrides).
// When actual_prompt_tokens >= 0, uses the exact tokenized prompt length for context-fit and threshold checks.
// Throws BadRequest(400) if opts.enabled == true and an explicit tier override is malformed.
AutoScalePlan classify_auto_scale_route(const Json& body,
                                        const std::optional<std::string>& header_target_tier,
                                        bool header_ledger_escalate,
                                        const AutoScaleOptions& opts,
                                        int local_max_model_len = 0,
                                        int actual_prompt_tokens = -1);

// Builds the deterministic downward fallback chain starting at `start_tier` down to `opts.local_tier`,
// including only configured (and paid-authorized for Dc) remote tiers and always ending at `opts.local_tier`.
std::vector<AutoScaleTier> build_auto_scale_fallback_chain(AutoScaleTier start_tier,
                                                           const AutoScaleOptions& opts);

struct AutoScaleForwardResult {
  bool ok = false;
  int http_status = 0;
  std::string failure_reason;
};

// Builds a live, non-baked 0.8B Fast Talker bridge request (Lace 4th-wall or seamless opening clause),
// built from the user's latest prompt plus optional caller-supplied context (not verified by the server).
Json build_fast_talker_bridge_request(AutoScaleTier target_tier,
                                      const Json& incoming_body,
                                      const AutoScaleBridgeContext& ctx,
                                      const AutoScaleOptions& opts,
                                      bool stream);

// Resolves effective bridge context from server defaults, request headers, and JSON body fields.
// Always returns Off when opts.enabled == false or fast_talker is unconfigured, and for any request that is not a
// streamed plain-text turn (non-streamed, response_format other than text, tools, tool_choice, stop, n > 1,
// logprobs): the bridge sentence is delivered as answer content and must not alter those responses.
AutoScaleBridgeContext resolve_auto_scale_bridge_context(const Json& body,
                                                         const std::optional<std::string>& header_bridge_mode,
                                                         const std::optional<std::string>& header_ledger_ctx,
                                                         const std::optional<std::string>& header_heatmap_ctx,
                                                         const std::optional<std::string>& header_lace_steering,
                                                         const AutoScaleOptions& opts);

// True when every message is plain text. Turns with image, audio or other non-text parts stay on the local engine.
bool auto_scale_fast_talker_eligible(const Json& body);

// Forwards a Tier-0 simple turn to the local 0.8B Fast Talker endpoint (when configured and opted-in).
AutoScaleForwardResult forward_chat_completion_to_fast_talker(const AutoScaleEndpoint& fast_talker,
                                                              const Json& incoming_body,
                                                              bool stream,
                                                              std::string_view route_reason,
                                                              std::optional<AutoScaleTier> requested_tier,
                                                              httplib::Response& res,
                                                              const httplib::Headers* extra_headers = nullptr);

// Forwards an OpenAI /v1/chat/completions request (streaming SSE or non-streaming JSON) to a configured remote tier.
// On success (ok == true), populates `res` (including `x-ingine-tier`, `x-ingine-route-reason`, and optional
// `x-ingine-requested-tier`). On failure (ok == false), leaves `res` uncommitted so the caller can fall back cleanly.
AutoScaleForwardResult forward_chat_completion_to_tier(AutoScaleTier tier,
                                                       const AutoScaleEndpoint& endpoint,
                                                       const Json& incoming_body,
                                                       bool stream,
                                                       std::string_view route_reason,
                                                       std::optional<AutoScaleTier> requested_tier,
                                                       httplib::Response& res,
                                                       const httplib::Headers* extra_headers = nullptr);

// Same as above, plus an optional parallel 0.8B Fast Talker bridge sentence (Lace 4th-wall or seamless) streamed
// while the escalated remote tier prefills. Streamed requests only; others are forwarded unchanged.
AutoScaleForwardResult forward_chat_completion_to_tier(AutoScaleTier tier,
                                                       const AutoScaleEndpoint& endpoint,
                                                       const Json& incoming_body,
                                                       bool stream,
                                                       std::string_view route_reason,
                                                       std::optional<AutoScaleTier> requested_tier,
                                                       const AutoScaleBridgeContext* bridge_ctx,
                                                       const AutoScaleOptions* opts,
                                                       httplib::Response& res,
                                                       const httplib::Headers* extra_headers = nullptr);

}  // namespace ingine::serve
