// GLM-5.3-Flash chat rendering (Glm5ChatFormat) and incremental <think> / <tool_call> parser (Glm5StreamParser).
#pragma once

#include "text/chat.h"
#include "text/jinja.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace ingine::glm5 {

struct Glm5FormatData {
  text::Tokenizer tokenizer;
  text::JinjaTemplate chat_template;
  std::optional<std::int32_t> think_open_id;
  std::optional<std::int32_t> think_close_id;
  std::optional<std::int32_t> user_id;
  std::optional<std::int32_t> endoftext_id;
  std::unordered_set<std::int32_t> stop_ids;
  bool template_has_unique = false;
  bool supports_ordered_tool_responses = false;

  explicit Glm5FormatData(text::Tokenizer tok, text::JinjaTemplate tmpl)
      : tokenizer(std::move(tok)), chat_template(std::move(tmpl)) {}
};

// Incremental parser for GLM-5.3-Flash generated tokens (<think>...</think>, <tool_call>...</tool_call>, stops).
class Glm5StreamParser {
 public:
  Glm5StreamParser(std::shared_ptr<const Glm5FormatData> fmt, std::vector<std::string> stop = {},
                   std::function<std::string()> id_factory = {}, bool initially_thinking = false,
                   bool forbid_thinking = false);

  std::vector<text::Delta> feed(std::int32_t token);
  std::vector<text::Delta> finish();

  bool finished() const noexcept {
    return saw_stop_token_ || stopped_by_string_ || error_.has_value() || finish_reason_.has_value();
  }
  text::Completion result() const;
  int num_tokens() const noexcept { return num_tokens_; }
  const std::optional<std::string>& finish_reason() const noexcept { return finish_reason_; }
  const std::optional<std::string>& stop_sequence() const noexcept { return matched_stop_sequence_; }
  const std::optional<std::string>& error() const noexcept { return error_; }
  bool stopped_by_string() const noexcept { return stopped_by_string_; }
  void set_loop_detector(model::LoopDetectorConfig cfg) {
    tool_loop_det_ = model::ExactToolLoopDetector(cfg);
  }
  void prime_tool_history(std::string_view tool_name, std::string_view args_json, std::string_view result_text) {
    tool_loop_det_.prime_history(tool_name, args_json, result_text);
  }
  void set_external_loop_witness(model::LoopWitness witness) {
    const std::string fr = witness.finish_reason;
    loop_witness_ = std::move(witness);
    if (!fr.empty() && !finish_reason_) finish_reason_ = fr;
  }
  const std::optional<model::LoopWitness>& loop_witness() const noexcept { return loop_witness_; }
  int tool_loop_hits() const noexcept { return tool_loop_det_.hits(); }

 private:
  enum class Mode { Outside, Thinking, InToolName, InArgKey, ExpectArgValue, InArgValue, AfterArgValue };
  struct ToolAccum {
    int index = 0;
    std::string id;
    std::string name;
    bool announced = false;
    std::vector<std::pair<std::string, std::string>> args;
  };

  std::string detok_push(std::int32_t token);
  std::string detok_flush();
  void process_pending(bool eof, std::vector<text::Delta>& out);
  void emit_text(bool is_thinking, std::string_view text, std::vector<text::Delta>& out);
  std::size_t stop_holdback_bytes() const noexcept;
  bool check_tool_loop(const text::ToolCall& tc, int idx);
  static std::string build_args_json(const std::vector<std::pair<std::string, std::string>>& args);

  std::shared_ptr<const Glm5FormatData> fmt_;
  std::vector<std::string> stop_;
  std::size_t hold_chars_ = 0;
  std::function<std::string()> new_id_;

  Mode mode_ = Mode::Outside;
  std::vector<std::int32_t> detok_ids_;
  std::size_t detok_read_ = 0;
  std::string pending_;

  int next_tool_index_ = 0;
  ToolAccum cur_tool_;
  std::string cur_key_;
  std::string cur_val_;

  std::string reasoning_;
  std::string content_;
  std::vector<text::ToolCall> tool_calls_;
  int num_tokens_ = 0;
  bool forbid_thinking_ = false;
  bool saw_stop_token_ = false;
  bool stopped_by_string_ = false;
  std::optional<std::string> matched_stop_sequence_;
  std::optional<std::string> finish_reason_;
  std::optional<std::string> error_;
  model::ExactToolLoopDetector tool_loop_det_;
  std::optional<model::LoopWitness> loop_witness_;
};

class Glm5ChatFormat {
 public:
  static Glm5ChatFormat load(const std::filesystem::path& model_dir);
  static Glm5ChatFormat load_with_tokenizer(const std::filesystem::path& model_dir,
                                            const std::filesystem::path& tokenizer_override = {});
  static Glm5ChatFormat load_with_loaded_tokenizer(const std::filesystem::path& model_dir, text::Tokenizer tok);
  static std::string_view default_template_source() noexcept;
  static Glm5ChatFormat from_strings(std::string_view tokenizer_json, std::string_view template_source);
  static Glm5ChatFormat from_tokenizer(text::Tokenizer tok, std::string_view template_source);

  text::RenderedPrompt render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                              const text::ChatOptions& options) const;

  Glm5StreamParser parser(std::span<const std::int32_t> prefill_ids = {}, std::vector<std::string> stop = {},
                          std::function<std::string()> id_factory = {}, bool forbid_thinking = false) const;

  text::Completion parse(std::span<const std::int32_t> ids, std::span<const std::int32_t> prefill_ids = {},
                         std::vector<std::string> stop = {}, std::function<std::string()> id_factory = {},
                         bool forbid_thinking = false) const;

  std::vector<std::int32_t> stop_ids() const;
  const text::Tokenizer& tokenizer() const noexcept { return data_->tokenizer; }
  bool template_uses_unique_filter() const noexcept { return data_->template_has_unique; }
  bool supports_ordered_tool_responses() const noexcept { return data_->supports_ordered_tool_responses; }

 private:
  explicit Glm5ChatFormat(std::shared_ptr<const Glm5FormatData> data) : data_(std::move(data)) {}
  std::shared_ptr<const Glm5FormatData> data_;
};

}  // namespace ingine::glm5
