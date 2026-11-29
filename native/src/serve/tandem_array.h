// Dual-Model Tandem Array Mode (--mode tandem-array, #1012):
// Coordinates a fast Omni talker (e.g. Inkling-2-Mini EXL3-9G on GPU 0) with a deep thinker
// (e.g. Qwen3.8-Flash-Next 177B asymmetric PP=2 across GPU 0 + GPU 1) behind one OpenAI endpoint.
//
// Cross-tokenizer invariant:
//   Fast and Deep may have completely distinct vocabularies and chat templates (e.g. Inkling-2 201K
//   vs Qwen3 BPE ChatML). Prefix-locked handoff therefore transfers UTF-8 clause-boundary assistant
//   text (never raw token IDs), re-rendered into Deep's chat format with special-token injection disabled.
#pragma once

#include "ingine/generator.h"
#include "serve/openai.h"
#include "text/chat.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::serve {

enum class TandemPolicy : std::uint8_t {
  Auto = 0,           // Fast for Omni/JSON-FSM/simple direct; prefix-locked handoff for complex/reasoning/coding
  PrefixHandoff = 1,  // Always Clause-1 on Fast -> prefix-locked continuation on Deep (text requests)
  FastOnly = 2,       // Route all chat completions to Fast (Arm A control)
  DeepOnly = 3,       // Route text chat completions directly to Deep (Arm B control)
  VerifyEscalate = 4, // Run Fast first; commit on deterministic pass, escalate to Deep on fail/uncertainty
};

const char* to_string(TandemPolicy policy) noexcept;
TandemPolicy parse_tandem_policy(std::string_view s);

struct TandemOptions {
  bool enabled = false;
  model::Generator* deep_generator = nullptr;
  const text::ChatFormat* deep_fmt = nullptr;
  TandemPolicy policy = TandemPolicy::Auto;
  int clause_min_tokens = 8;
  int clause_max_tokens = 24;
  int deep_max_model_len = 0;  // 0 => deep_generator->max_model_len()
  model::Sampling deep_sampling;
  std::string deep_model_id;
  std::vector<int> deep_device_ids;
  int deep_split_layer = 0;
};

enum class TandemAction : std::uint8_t {
  FastDirect = 0,
  DeepDirect = 1,
  PrefixHandoff = 2,
  VerifyEscalate = 3,
};

struct TandemRoutePlan {
  TandemAction action = TandemAction::FastDirect;
  TandemPolicy effective_policy = TandemPolicy::Auto;
  std::string route_label;  // e.g. "fast_omni", "fast_direct", "deep_only", "tandem_prefix_handoff", ...
  bool thinking_requested = true;
};

struct TandemTelemetry {
  std::string route;
  std::string policy;
  std::string fast_model;
  std::string deep_model;
  int fast_prompt_tokens = 0;
  int fast_completion_tokens = 0;
  int deep_prompt_tokens = 0;
  int deep_completion_tokens = 0;
  std::size_t clause_bytes = 0;
  double fast_ttft_ms = 0.0;
  double handoff_seam_ms = 0.0;
  double deep_prefill_ms = 0.0;
  double deep_decode_ms = 0.0;
  bool verified_fast = false;
  bool escalated = false;
  std::string escalation_reason;
};

Json tandem_telemetry_json(const TandemTelemetry& t);

// Resolves optional per-request policy override from HTTP header `X-Ingine-Tandem-Policy` or JSON `tandem_policy`.
// Throws BadRequest(400) if an explicit override is malformed.
TandemPolicy resolve_tandem_policy(const Json& body, const std::optional<std::string>& header_override,
                                   TandemPolicy server_default);

// Classifies an incoming OpenAI chat completion request into a concrete Tandem execution plan.
TandemRoutePlan classify_tandem_route(const Json& body, const ChatRequest& fast_request, TandemPolicy policy,
                                      bool deep_supports_images, bool deep_supports_logit_masker);

// Returns true when `text` ends on a clean UTF-8 clause/sentence boundary suitable for cross-model handoff.
bool is_clean_clause_boundary(std::string_view text) noexcept;

// Trims any incomplete trailing UTF-8 sequence (defensive guard before cross-tokenizer encoding).
std::string sanitize_utf8_prefix(std::string_view text);

// Renders `body` into `deep_fmt` and appends `assistant_prefix_text` cleanly (encoded with special=false so fast
// output cannot inject control tokens) for seamless continuation from byte len(assistant_prefix_text).
// When `in_thinking` is true, renders with enable_thinking=true and appends prefix inside the thinking channel.
// When `in_thinking` is false, renders with enable_thinking=false and appends prefix directly in assistant content.
ChatRequest build_deep_continuation_request(const Json& body, const text::ChatFormat& deep_fmt, int deep_max_model_len,
                                            const model::Sampling& deep_defaults, std::string_view assistant_prefix_text,
                                            bool in_thinking, int remaining_max_new_tokens);

// Deterministic host verification check for VerifyEscalate policy. Returns empty string on PASS, else failure reason.
std::string verify_fast_completion_for_escalation(const Json& body, const text::Completion& completion);

// Parses a comma-separated non-empty list of non-negative CUDA device indices (e.g. "0,1").
std::vector<int> parse_device_csv(std::string_view csv, const char* flag_name);

}  // namespace ingine::serve
