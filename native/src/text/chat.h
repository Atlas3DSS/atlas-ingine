// Inkling-2 chat format (port of engine/ingine/chat.py): prompt rendering through the checkpoint's
// chat_template.jinja and an incremental parser of the model's output into OpenAI-style deltas.
// Channel-scoped reasoning stop tokens adapted from satellitedown/cinference @ 01603a61 (Apache-2.0)
// and fail-closed forbid_thinking adapted from satellitedown/inkling-2-mini-abliterated-ingine @ 88ef6959 (Apache-2.0).
// See NOTICE.
//
// Output grammar (tokenizer_config.json response_template)::
//
//     <|message_model|>[HEADER]<|content_thinking|>TEXT<|end_message|>          -> reasoning_content
//     <|message_model|>[HEADER]<|content_text|>TEXT<|end_message|>              -> content
//       (also <|content_tool_error|> and <|content_invoke_tool_text|> bodies -> content)
//     <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>
//                                                                               -> tool call
//     ...<|content_model_end_sampling|>                                         -> end of turn
#pragma once

#include "ingine/loop_detector.h"
#include "ingine/stop_channel.h"
#include "text/json_fsm.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::glm5 {
class Glm5StreamParser;
}  // namespace ingine::glm5

namespace ingine::text {

inline constexpr std::string_view MESSAGE_MODEL = "<|message_model|>";
inline constexpr std::string_view MESSAGE_USER = "<|message_user|>";
inline constexpr std::string_view MESSAGE_SYSTEM = "<|message_system|>";
inline constexpr std::string_view MESSAGE_TOOL = "<|message_tool|>";
inline constexpr std::string_view CONTENT_TEXT = "<|content_text|>";
inline constexpr std::string_view CONTENT_THINKING = "<|content_thinking|>";
inline constexpr std::string_view CONTENT_INVOKE_TOOL_JSON = "<|content_invoke_tool_json|>";
inline constexpr std::string_view CONTENT_INVOKE_TOOL_TEXT = "<|content_invoke_tool_text|>";
inline constexpr std::string_view CONTENT_TOOL_ERROR = "<|content_tool_error|>";
inline constexpr std::string_view END_MESSAGE = "<|end_message|>";
inline constexpr std::string_view END_SAMPLING = "<|content_model_end_sampling|>";
inline constexpr std::string_view ENDOFTEXT = "<|endoftext|>";
inline constexpr std::string_view EFFORT_LEVELS[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};

enum class ChatFormatKind : std::uint8_t {
  Inkling2 = 0,
  Qwen3_5 = 1,
  EmbeddingGemma2 = 2,
  DeepSeekV4 = 3,
  Glm5 = 4,
  MuseGlimmer = 5,
};

// Invalid chat request (HTTP 400); `param` names the offending request field. what() is the Python message.
struct ChatError : std::runtime_error {
  std::string param;
  explicit ChatError(const std::string& message, std::string param_name = "messages")
      : std::runtime_error(message), param(std::move(param_name)) {}
};

// The request values exactly as server.py passes them to ChatFormat.render (raw JSON, validated inside).
struct ChatOptions {
  nlohmann::ordered_json reasoning_effort;                                    // null: template default (0.9)
  nlohmann::ordered_json enable_thinking = true;                              // Python truthiness
  nlohmann::ordered_json template_kwargs = nlohmann::ordered_json::object();  // extra template variables
};

struct RenderStats {
  bool cache_hit = false;       // true when RenderCache reused >= 1 cached token (or exact text match)
  bool exact_hit = false;       // true when rendered text matched a cached entry byte-for-byte
  int reused_text_tokens = 0;   // CPU tokenization prefix tokens reused from RenderCache (NOT GPU KV reuse)
  int encoded_text_tokens = 0;  // suffix tokens freshly BPE-encoded on CPU
  double render_ms = 0.0;       // total ChatFormat::render wall time in ms
};

struct RenderCacheStats {
  std::size_t entries = 0;
  std::size_t capacity = 0;
  std::size_t bytes = 0;  // approximate heap bytes held by cached text, token ids, and boundaries
};

struct RenderedPrompt {
  std::vector<int32_t> ids;          // full prompt, prefill included
  std::string text;
  std::vector<int32_t> prefill_ids;  // tail of ids the model would otherwise have generated
  RenderStats stats;                 // CPU render/tokenization metrics (strictly distinct from GPU KV cache reuse)
  int root_prefix_tokens = 0;        // verified leading system+tools+effort token boundary in `ids`
  int pre_think_prefix_tokens = 0;   // verified pre-<think> dual-snapshot boundary in `ids` (0 = none)
};

struct ToolCallDelta {
  int index = 0;
  std::optional<std::string> id, name;  // set on the first delta of each call
  std::string arguments;
#if __cplusplus >= 202002L
  bool operator==(const ToolCallDelta&) const = default;
#else
  bool operator==(const ToolCallDelta& o) const noexcept {
    return index == o.index && id == o.id && name == o.name && arguments == o.arguments;
  }
  bool operator!=(const ToolCallDelta& o) const noexcept { return !(*this == o); }
#endif
};

// One output event; exactly one of the fields is non-empty.
struct Delta {
  std::string reasoning_content, content;
  std::optional<ToolCallDelta> tool_call;
#if __cplusplus >= 202002L
  bool operator==(const Delta&) const = default;
#else
  bool operator==(const Delta& o) const noexcept {
    return reasoning_content == o.reasoning_content && content == o.content && tool_call == o.tool_call;
  }
  bool operator!=(const Delta& o) const noexcept { return !(*this == o); }
#endif
};

struct ToolCall {
  std::string id, name, arguments;  // arguments: JSON object text
#if __cplusplus >= 202002L
  bool operator==(const ToolCall&) const = default;
#else
  bool operator==(const ToolCall& o) const noexcept {
    return id == o.id && name == o.name && arguments == o.arguments;
  }
  bool operator!=(const ToolCall& o) const noexcept { return !(*this == o); }
#endif
};

struct Completion {
  std::string reasoning_content, content;
  std::vector<ToolCall> tool_calls;
  std::optional<std::string> finish_reason;  // "stop" | "length" | "tool_calls" | "loop_detected" | "tool_loop_detected"
  std::optional<std::string> stop_sequence;  // matched user stop string when stopped by stop_sequences, else nullopt
  std::optional<std::string> error;          // non-nullopt on protocol violation (e.g. forbidden thinking channel)
  std::optional<model::LoopWitness> loop_witness;  // exact witness when loop guard triggered
};

// Coalesce adjacent events of the same kind (same tool call for argument deltas): chat.merge_deltas.
std::vector<Delta> merge_deltas(const std::vector<Delta>& deltas);

// chat.normalize_effort: null, a level name or a float in [0, 0.99]; throws ChatError(param "reasoning_effort").
nlohmann::ordered_json normalize_effort(const nlohmann::ordered_json& effort);
// chat.normalize_messages: OpenAI chat messages -> the shapes the checkpoint template expects.
nlohmann::ordered_json normalize_messages(const nlohmann::ordered_json& messages);

namespace detail {
struct FormatData;
}

// Incremental parser of generated token ids into Delta events (chat.StreamParser). One per request.
class StreamParser {
 public:
  std::vector<Delta> feed(int32_t token);
  std::vector<Delta> finish();  // end of generation: flush pending text/tool calls and fix finish_reason
  // True once no further tokens can change the output (stop token, stop string, protocol error, or finish()).
  bool finished() const noexcept {
    return saw_stop_token_ || stopped_by_string_ || error_.has_value() || finish_reason_.has_value();
  }
  Completion result() const;
  int num_tokens() const noexcept { return num_tokens_; }  // generated tokens (prefill excluded)
  const std::optional<std::string>& finish_reason() const noexcept { return finish_reason_; }
  const std::optional<std::string>& stop_sequence() const noexcept { return matched_stop_sequence_; }
  const std::optional<std::string>& error() const noexcept { return error_; }
  void set_loop_detector(model::LoopDetectorConfig cfg);
  void prime_tool_history(std::string_view tool_name, std::string_view args_json, std::string_view result_text);
  void set_external_loop_witness(model::LoopWitness witness);
  const std::optional<model::LoopWitness>& loop_witness() const noexcept { return loop_witness_; }
  int tool_loop_hits() const noexcept;
  // Optional reasoning token budget guard (MG-H10/H11: prevents infinite to=self burnout returning empty content).
  // <= 0 disables budget clamping. When exceeded inside Kind::Thinking, transitions cleanly or records guard trigger.
  void set_reasoning_budget(int max_reasoning_tokens) noexcept { reasoning_budget_tokens_ = max_reasoning_tokens; }
  int reasoning_tokens_burned() const noexcept { return reasoning_tokens_burned_; }
  bool empty_content_guard_triggered() const noexcept { return empty_content_guard_triggered_; }

 private:
  friend class ChatFormat;
  enum class State { Outside, Header, Body };
  enum class Kind { None, Thinking, Text, ToolJson, ToolXml };
  struct Detokenizer {
    std::vector<int32_t> ids;
    std::size_t prefix = 0, read = 0;
  };
  struct ToolState {
    int index = 0;
    std::string id, header, body;
    std::optional<std::string> name;
    std::optional<std::size_t> args_start;
    std::string emitted;
  };

  StreamParser(std::shared_ptr<const detail::FormatData> fmt, std::vector<std::string> stop,
               std::function<std::string()> id_factory, bool forbid_thinking = false);
  std::string decode(std::span<const int32_t> ids) const;
  std::string detok_push(int32_t token);
  std::string detok_flush();
  void begin_body(Kind kind);
  void end_body(std::vector<Delta>& out);
  void route(const std::string& text, std::vector<Delta>& out);
  void emit_content(std::string_view text, std::vector<Delta>& out);
  void text(const std::string& text, std::vector<Delta>& out);
  void announce(ToolState& t, std::vector<Delta>& out);
  void tool_args(const ToolState& t, const std::string& args, std::vector<Delta>& out);
  void tool_text(const std::string& text, std::vector<Delta>& out);
  void close_tool(std::vector<Delta>& out);
  void close_qwen_tool(std::vector<Delta>& out, bool complete);
  void close_muse_tool(std::vector<Delta>& out, bool complete);
  void route_deepseek_text(std::string text, std::vector<Delta>& out);
  void close_deepseek_tool(std::vector<Delta>& out, bool complete);
  bool check_tool_loop(const ToolCall& tc, std::size_t idx);

  std::shared_ptr<const detail::FormatData> fmt_;
  std::vector<std::string> stop_;
  std::size_t hold_len_ = 0;
  std::function<std::string()> new_id_;
  State state_ = State::Outside;
  std::vector<int32_t> header_ids_;
  std::string header_;
  Kind kind_ = Kind::None;
  Detokenizer detok_;
  std::string hold_;  // content withheld while it may begin a stop string
  std::optional<ToolState> tool_;
  std::string xml_tool_buf_;
  std::string ds_dsml_hold_;
  bool qwen_strip_leading_newlines_ = false;
  std::string reasoning_, content_;
  std::vector<ToolCall> tool_calls_;
  int num_tokens_ = 0;
  int reasoning_budget_tokens_ = 0;
  int reasoning_tokens_burned_ = 0;
  bool empty_content_guard_triggered_ = false;
  bool forbid_thinking_ = false;
  bool saw_stop_token_ = false;  // an end-of-turn / foreign-role token was generated
  bool stopped_by_string_ = false;
  std::optional<std::string> matched_stop_sequence_;
  std::optional<std::string> finish_reason_;
  std::optional<std::string> error_;
  model::ExactToolLoopDetector tool_loop_det_;
  std::optional<model::LoopWitness> loop_witness_;
  std::shared_ptr<ingine::glm5::Glm5StreamParser> glm5_parser_;
};

// Tokenizer-bound renderer and parser factory. Immutable after load except for the render cache (below); all
// methods are thread-safe.
class ChatFormat {
 public:
  // Loads tokenizer.json (or explicit override / parent fallback for GGUF-only dirs) + chat_template.jinja.
  static ChatFormat load(const std::filesystem::path& model_dir,
                         const std::filesystem::path& tokenizer_override = {});

  // ChatFormat.render(messages, tools=tools, reasoning_effort=..., enable_thinking=..., **template_kwargs).
  // `tools` null = absent. Throws ChatError. The ids are tokenised incrementally against the most recent renders
  // (a few conversations): only the text after the last added token of the shared rendered prefix is encoded.
  RenderedPrompt render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                        const ChatOptions& options) const;
  // Renders only the leading system-prompt token prefix that matches Turn-1 chat requests carrying the same
  // leading system message (stops before Inkling's effort block and before Qwen3.5's user turn). Throws ChatError
  // if `system_prompt` is empty/whitespace-only or cannot produce a valid system block.
  RenderedPrompt render_system_prefix(std::string_view system_prompt, const ChatOptions& options = {}) const;
  // Forget the cached renders (shared by copies of this ChatFormat): the next render tokenises from scratch.
  void clear_render_cache() const;
  // Snapshot of the CPU RenderCache occupancy and approximate heap bytes (for profiling).
  RenderCacheStats render_cache_stats() const;
  // Parser primed with the prompt's prefill ids. id_factory makes tool-call ids (default "call_" + 24 hex).
  // When forbid_thinking is true, entering the thinking channel on generated tokens sets error() and finishes.
  StreamParser parser(std::span<const int32_t> prefill_ids, std::vector<std::string> stop = {},
                      std::function<std::string()> id_factory = {}, bool forbid_thinking = false) const;
  // Non-streaming parse of a whole (possibly truncated) generation (ChatFormat.parse).
  Completion parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids = {},
                   std::vector<std::string> stop = {}, std::function<std::string()> id_factory = {},
                   bool forbid_thinking = false) const;
  // End-of-turn ids the generator stops at (end sampling, endoftext, user/system/tool message), ascending.
  std::vector<int32_t> stop_ids() const;
  // Channel-scoped stop configuration for generator/scheduler decode loops (suppresses non-EOS turn stops in <think>).
  model::StopChannelConfig stop_channel_config() const noexcept;
  // <|message_model|><|content_text|>: appended to the prompt when thinking is disabled.
  std::vector<int32_t> no_thinking_prefill() const;
  // <|content_invoke_tool_json|>: banned when a request declares no tools.
  int32_t content_invoke_tool_json_id() const;
  // <|content_thinking|>: banned when a request disables thinking (enable_thinking=false).
  int32_t content_thinking_id() const;
  // tokenizer.decode(ids, skip_special_tokens=False): lossy UTF-8.
  std::string decode(std::span<const int32_t> ids) const;
  const Tokenizer& tokenizer() const;
  // Lazily built immutable vocabulary byte index for token-level constrained decoding (thread-safe).
  std::shared_ptr<const VocabByteIndex> vocab_index() const;
  // Build a per-request JSON / JSON-Schema token masker primed with prefill_ids (nullptr for None).
  std::shared_ptr<model::TokenMasker> make_json_masker(const JsonFormatSpec& spec,
                                                       std::span<const int32_t> prefill_ids) const;
  ChatFormatKind kind() const noexcept;

 private:
  explicit ChatFormat(std::shared_ptr<const detail::FormatData> data) : data_(std::move(data)) {}
  std::shared_ptr<const detail::FormatData> data_;
};

}  // namespace ingine::text
