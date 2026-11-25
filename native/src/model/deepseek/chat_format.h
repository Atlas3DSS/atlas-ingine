#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace ingine::model::deepseek {

enum class ThinkingMode { Chat, Thinking };

struct DsmlToolCall {
  std::string id;
  std::string ns;
  std::string name;
  std::string arguments_json;
};

struct DeepSeekContentBlock {
  std::string type;  // "text", "tool_result", "image", "image_url"
  std::string text;
  std::string tool_use_id;
  nlohmann::ordered_json content_json;
  std::string image_url;
};

struct DeepSeekMessage {
  std::string role;
  std::string content;
  bool has_content_blocks = false;
  std::vector<DeepSeekContentBlock> content_blocks;
  std::string reasoning_content;
  bool has_tools = false;
  nlohmann::ordered_json tools = nlohmann::ordered_json::array();
  bool has_response_format = false;
  nlohmann::ordered_json response_format;
  std::vector<DsmlToolCall> tool_calls;
  std::string tool_call_id;
  std::string task;
  bool wo_eos = false;
};

struct EncodeOptions {
  ThinkingMode thinking_mode = ThinkingMode::Chat;
  bool drop_thinking = true;
  bool add_default_bos_token = true;
  int32_t reasoning_effort = 75;  // [1, 100], mapped from low=50 / high=75 / max=100
  bool allow_vision_placeholders = false;  // Fail-closed for text-only Phase 0/2
};

struct ParsedAssistantMessage {
  std::string role = "assistant";
  std::string content;
  std::string reasoning_content;
  std::vector<DsmlToolCall> tool_calls;
};

struct DeepSeekStreamDelta {
  std::string reasoning_delta;
  std::string content_delta;
  std::vector<DsmlToolCall> tool_calls;
  bool finished = false;
};

// Exact Python json.dumps(value, ensure_ascii=False) formatter: ", " and ": " separators.
std::string to_json_py(const nlohmann::ordered_json& value);

bool parse_reasoning_effort(const nlohmann::ordered_json& val, int32_t* out, std::string* err);

bool encode_messages(const std::vector<DeepSeekMessage>& messages,
                     const EncodeOptions& opts,
                     std::string* out_prompt,
                     std::string* err = nullptr,
                     const std::vector<DeepSeekMessage>* context = nullptr);

bool encode_openai_case_json(const nlohmann::ordered_json& case_json,
                             const EncodeOptions& defaults,
                             std::string* out_prompt,
                             std::string* err = nullptr);

bool parse_completion_text(const std::string& text,
                           ThinkingMode mode,
                           ParsedAssistantMessage* out,
                           std::string* err = nullptr);

// Incremental chunked completion parser handling cross-chunk DSML / </think> / EOS boundaries.
class DeepSeekStreamParser {
 public:
  void reset(ThinkingMode mode);
  bool feed_delta(const std::string& chunk, DeepSeekStreamDelta* out_delta, std::string* err = nullptr);
  bool finish(DeepSeekStreamDelta* out_delta, std::string* err = nullptr);

 private:
  ThinkingMode mode_ = ThinkingMode::Chat;
  enum class Stage { Reasoning, Content, ToolCalls, Done };
  Stage stage_ = Stage::Content;
  std::string buffer_;

  static size_t longest_suffix_prefix_match(const std::string& buf, const std::string& needle);
  bool process_buffer(bool final_flush, DeepSeekStreamDelta* out_delta, std::string* err);
};

}  // namespace ingine::model::deepseek
