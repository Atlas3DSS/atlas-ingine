#include "glm5/glm5_chat.h"

#include "text/pyjson.h"
#include "text/unicode.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace ingine::glm5 {
namespace {

using Json = nlohmann::ordered_json;

constexpr std::array<std::string_view, 1> kThinkingTags = {"</think>"};
constexpr std::array<std::string_view, 3> kOutsideTags = {"<think>", "</think>", "<tool_call>"};

std::string read_file_bytes(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open file: " + path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string random_call_id() {
  thread_local std::mt19937_64 rng{std::random_device{}() ^ (static_cast<std::uint64_t>(std::random_device{}()) << 32)};
  static constexpr char kHex[] = "0123456789abcdef";
  std::string id = "call_";
  for (int i = 0; i < 24; ++i) id.push_back(kHex[rng() & 15]);
  return id;
}

std::string trim_ascii(std::string_view sv) {
  std::size_t a = 0;
  std::size_t b = sv.size();
  while (a < b && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
  while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
  return std::string(sv.substr(a, b - a));
}

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

// Returns true iff `tail` is a non-empty strict prefix of any tag in `tags`.
bool is_partial_tag_prefix(std::string_view tail, std::span<const std::string_view> tags) noexcept {
  if (tail.empty() || tail[0] != '<') return false;
  for (std::string_view tag : tags) {
    if (tail.size() < tag.size() && tag.compare(0, tail.size(), tail) == 0) return true;
  }
  return false;
}

// Finds earliest index in `s` that starts an active tag for the current mode (complete or trailing partial prefix).
std::size_t find_tag_or_partial(std::string_view s, std::span<const std::string_view> tags) noexcept {
  std::size_t pos = 0;
  while ((pos = s.find('<', pos)) != std::string_view::npos) {
    const std::string_view tail = s.substr(pos);
    for (std::string_view tag : tags) {
      if (starts_with(tail, tag)) return pos;
    }
    if (is_partial_tag_prefix(tail, tags)) return pos;
    ++pos;
  }
  return std::string_view::npos;
}

std::string map_effort_for_glm(const Json& effort, bool enable_thinking) {
  if (!enable_thinking) return "low";
  if (effort.is_null()) return "max";
  if (effort.is_string()) {
    const std::string& s = effort.get_ref<const std::string&>();
    if (s == "none" || s == "minimal" || s == "low") return "low";
    if (s == "medium" || s == "high") return "high";
    return "max";
  }
  if (effort.is_number()) {
    const double v = effort.get<double>();
    if (v <= 0.34) return "low";
    if (v <= 0.70) return "high";
    return "max";
  }
  return "max";
}

bool is_valid_json_token(std::string_view raw, Json& parsed_out) {
  const std::string trimmed = trim_ascii(raw);
  if (trimmed.empty()) return false;
  try {
    parsed_out = text::py::json_loads(trimmed);
    return true;
  } catch (const text::py::JsonDecodeError&) {
    return false;
  }
}

}  // namespace

Glm5StreamParser::Glm5StreamParser(std::shared_ptr<const Glm5FormatData> fmt, std::vector<std::string> stop,
                                   std::function<std::string()> id_factory, bool initially_thinking,
                                   bool forbid_thinking)
    : fmt_(std::move(fmt)),
      new_id_(id_factory ? std::move(id_factory) : std::function<std::string()>(random_call_id)),
      mode_(initially_thinking ? Mode::Thinking : Mode::Outside),
      forbid_thinking_(forbid_thinking) {
  std::size_t longest = 0;
  for (auto& s : stop) {
    if (s.empty()) continue;
    longest = std::max(longest, text::unicode::utf8_length(s));
    stop_.push_back(std::move(s));
  }
  hold_chars_ = longest > 0 ? longest - 1 : 0;
}

std::string Glm5StreamParser::detok_push(std::int32_t token) {
  detok_ids_.push_back(token);
  const std::string decoded = fmt_->tokenizer.decode_lossy(detok_ids_);
  const std::string raw = fmt_->tokenizer.decode(detok_ids_);
  // Emit only up to valid UTF-8 prefix unless complete; if decoded == raw (no U+FFFD replacement on incomplete
  // byte tail), flush everything. Otherwise keep incomplete trailing bytes in detok_ids_.
  if (decoded == raw || detok_ids_.size() >= 8) {
    const std::string chunk = decoded.substr(detok_read_);
    detok_ids_.clear();
    detok_read_ = 0;
    return chunk;
  }
  // Check if all bytes except trailing 1..3 bytes are valid UTF-8.
  const std::size_t pos = decoded.find("\xEF\xBF\xBD", detok_read_);
  if (pos != std::string::npos && pos > detok_read_) {
    const std::string chunk = decoded.substr(detok_read_, pos - detok_read_);
    detok_read_ = pos;
    return chunk;
  }
  return {};
}

std::string Glm5StreamParser::detok_flush() {
  if (detok_ids_.empty()) return {};
  const std::string decoded = fmt_->tokenizer.decode_lossy(detok_ids_);
  const std::string chunk = detok_read_ < decoded.size() ? decoded.substr(detok_read_) : std::string{};
  detok_ids_.clear();
  detok_read_ = 0;
  return chunk;
}

std::size_t Glm5StreamParser::stop_holdback_bytes() const noexcept {
  if (hold_chars_ == 0 || pending_.empty()) return 0;
  std::size_t i = pending_.size();
  std::size_t chars = 0;
  while (i > 0 && chars < hold_chars_) {
    --i;
    while (i > 0 && (static_cast<unsigned char>(pending_[i]) & 0xC0u) == 0x80u) --i;
    ++chars;
  }
  return pending_.size() - i;
}

void Glm5StreamParser::emit_text(bool is_thinking, std::string_view text, std::vector<text::Delta>& out) {
  if (text.empty()) return;
  text::Delta d;
  if (is_thinking) {
    d.reasoning_content = std::string(text);
    reasoning_ += text;
  } else {
    d.content = std::string(text);
    content_ += text;
  }
  out.push_back(std::move(d));
}

std::string Glm5StreamParser::build_args_json(const std::vector<std::pair<std::string, std::string>>& args) {
  Json obj = Json::object();
  for (const auto& [k, v] : args) {
    Json parsed;
    if (is_valid_json_token(v, parsed)) {
      obj[k] = std::move(parsed);
    } else {
      obj[k] = v;
    }
  }
  return text::py::json_dumps(obj);
}

void Glm5StreamParser::process_pending(bool eof, std::vector<text::Delta>& out) {
  while (!pending_.empty()) {
    if (mode_ == Mode::Thinking || mode_ == Mode::Outside) {
      const bool thinking = (mode_ == Mode::Thinking);

      // Check for complete active tags right at pending_[0].
      if (thinking) {
        if (starts_with(pending_, "</think>")) {
          pending_.erase(0, 8);
          mode_ = Mode::Outside;
          continue;
        }
      } else {
        if (starts_with(pending_, "<think>")) {
          if (forbid_thinking_) {
            pending_.clear();
            error_ = "model entered forbidden thinking channel while enable_thinking is false";
            return;
          }
          pending_.erase(0, 7);
          mode_ = Mode::Thinking;
          continue;
        }
        if (starts_with(pending_, "</think>")) {
          pending_.erase(0, 8);
          mode_ = Mode::Outside;
          continue;
        }
        if (starts_with(pending_, "<tool_call>")) {
          pending_.erase(0, 11);
          cur_tool_ = ToolAccum{};
          cur_tool_.index = next_tool_index_++;
          cur_tool_.id = new_id_();
          mode_ = Mode::InToolName;
          continue;
        }
      }

      const std::span<const std::string_view> active_tags =
          thinking ? std::span<const std::string_view>(kThinkingTags)
                   : std::span<const std::string_view>(kOutsideTags);
      const std::size_t tag_pos = find_tag_or_partial(pending_, active_tags);
      const std::string_view scan_slice =
          tag_pos == std::string_view::npos ? std::string_view(pending_) : std::string_view(pending_).substr(0, tag_pos);

      // Check caller stop strings inside the text slice before any tag.
      std::size_t best_stop = std::string_view::npos;
      const std::string* best_stop_str = nullptr;
      for (const std::string& s : stop_) {
        const std::size_t p = scan_slice.find(s);
        if (p != std::string_view::npos && p < best_stop) {
          best_stop = p;
          best_stop_str = &s;
        }
      }
      if (best_stop != std::string_view::npos) {
        emit_text(thinking, scan_slice.substr(0, best_stop), out);
        pending_.clear();
        stopped_by_string_ = true;
        if (best_stop_str) matched_stop_sequence_ = *best_stop_str;
        finish_reason_ = tool_calls_.empty() ? "stop" : "tool_calls";
        return;
      }

      if (tag_pos != std::string_view::npos) {
        if (tag_pos > 0) {
          emit_text(thinking, pending_.substr(0, tag_pos), out);
          pending_.erase(0, tag_pos);
          continue;
        }
        // Starts with a trailing partial tag prefix like "<tool"
        if (!eof) return;
        emit_text(thinking, pending_, out);
        pending_.clear();
        return;
      }

      if (eof) {
        emit_text(thinking, pending_, out);
        pending_.clear();
        return;
      }
      const std::size_t hold = stop_holdback_bytes();
      if (pending_.size() <= hold) return;
      const std::size_t emit_n = pending_.size() - hold;
      emit_text(thinking, std::string_view(pending_).substr(0, emit_n), out);
      pending_.erase(0, emit_n);
      continue;
    }

    if (mode_ == Mode::InToolName) {
      const std::size_t ak = pending_.find("<arg_key>");
      const std::size_t tc_end = pending_.find("</tool_call>");
      if (ak == std::string::npos && tc_end == std::string::npos) return;
      if (ak != std::string::npos && (tc_end == std::string::npos || ak < tc_end)) {
        cur_tool_.name = trim_ascii(std::string_view(pending_).substr(0, ak));
        pending_.erase(0, ak + 9);
        cur_tool_.announced = true;
        out.push_back(text::Delta{
            "", "", text::ToolCallDelta{cur_tool_.index, cur_tool_.id, cur_tool_.name, ""}});
        cur_key_.clear();
        mode_ = Mode::InArgKey;
        continue;
      }
      // Zero-arg tool call ending with </tool_call>
      cur_tool_.name = trim_ascii(std::string_view(pending_).substr(0, tc_end));
      pending_.erase(0, tc_end + 12);
      out.push_back(text::Delta{
          "", "", text::ToolCallDelta{cur_tool_.index, cur_tool_.id, cur_tool_.name, ""}});
      out.push_back(text::Delta{
          "", "", text::ToolCallDelta{cur_tool_.index, std::nullopt, std::nullopt, "{}"}});
      tool_calls_.push_back(text::ToolCall{cur_tool_.id, cur_tool_.name, "{}"});
      const int done_idx = cur_tool_.index;
      cur_tool_ = ToolAccum{};
      mode_ = Mode::Outside;
      if (check_tool_loop(tool_calls_.back(), done_idx)) return;
      continue;
    }

    if (mode_ == Mode::InArgKey) {
      const std::size_t close_k = pending_.find("</arg_key>");
      if (close_k == std::string::npos) return;
      cur_key_ = pending_.substr(0, close_k);
      pending_.erase(0, close_k + 10);
      mode_ = Mode::ExpectArgValue;
      continue;
    }

    if (mode_ == Mode::ExpectArgValue) {
      const std::size_t open_v = pending_.find("<arg_value>");
      if (open_v == std::string::npos) return;
      pending_.erase(0, open_v + 11);
      cur_val_.clear();
      mode_ = Mode::InArgValue;
      continue;
    }

    if (mode_ == Mode::InArgValue) {
      const std::size_t close_v = pending_.find("</arg_value>");
      if (close_v == std::string::npos) return;
      cur_val_ = pending_.substr(0, close_v);
      pending_.erase(0, close_v + 12);
      cur_tool_.args.emplace_back(std::move(cur_key_), std::move(cur_val_));
      cur_key_.clear();
      cur_val_.clear();
      mode_ = Mode::AfterArgValue;
      continue;
    }

    if (mode_ == Mode::AfterArgValue) {
      const std::size_t ak = pending_.find("<arg_key>");
      const std::size_t tc_end = pending_.find("</tool_call>");
      if (ak == std::string::npos && tc_end == std::string::npos) return;
      if (ak != std::string::npos && (tc_end == std::string::npos || ak < tc_end)) {
        pending_.erase(0, ak + 9);
        cur_key_.clear();
        mode_ = Mode::InArgKey;
        continue;
      }
      pending_.erase(0, tc_end + 12);
      const std::string json_args = build_args_json(cur_tool_.args);
      out.push_back(text::Delta{
          "", "", text::ToolCallDelta{cur_tool_.index, std::nullopt, std::nullopt, json_args}});
      tool_calls_.push_back(text::ToolCall{cur_tool_.id, cur_tool_.name, json_args});
      const int done_idx = cur_tool_.index;
      cur_tool_ = ToolAccum{};
      mode_ = Mode::Outside;
      if (check_tool_loop(tool_calls_.back(), done_idx)) return;
      continue;
    }
  }
}

std::vector<text::Delta> Glm5StreamParser::feed(std::int32_t token) {
  std::vector<text::Delta> out;
  if (finished()) return out;
  ++num_tokens_;
  const bool is_hard_eos = fmt_->endoftext_id.has_value() && token == *fmt_->endoftext_id;
  if (fmt_->stop_ids.contains(token) && (mode_ != Mode::Thinking || is_hard_eos)) {
    pending_ += detok_flush();
    process_pending(/*eof=*/true, out);
    if (error_) return out;
    saw_stop_token_ = true;
    if (!finish_reason_) finish_reason_ = tool_calls_.empty() ? "stop" : "tool_calls";
    return out;
  }
  if (fmt_->tokenizer.is_added(token)) {
    pending_ += detok_flush();
    pending_ += fmt_->tokenizer.token_bytes(token);
  } else {
    pending_ += detok_push(token);
  }
  process_pending(/*eof=*/false, out);
  return out;
}

std::vector<text::Delta> Glm5StreamParser::finish() {
  std::vector<text::Delta> out;
  if (finish_reason_ || error_) return out;
  pending_ += detok_flush();
  process_pending(/*eof=*/true, out);
  if (error_) return out;
  if (!finish_reason_) {
    if (saw_stop_token_ || stopped_by_string_) {
      finish_reason_ = tool_calls_.empty() ? "stop" : "tool_calls";
    } else {
      finish_reason_ = "length";
    }
  }
  return out;
}

bool Glm5StreamParser::check_tool_loop(const text::ToolCall& tc, int idx) {
  const auto dec = tool_loop_det_.observe(tc.name, tc.arguments, static_cast<std::size_t>(std::max(0, idx)));
  if (!dec.triggered) return false;
  loop_witness_ = dec.witness;
  if (dec.should_stop) {
    finish_reason_ = "tool_loop_detected";
    pending_.clear();
    return true;
  }
  return false;
}

text::Completion Glm5StreamParser::result() const {
  return text::Completion{reasoning_, content_, tool_calls_, finish_reason_, matched_stop_sequence_, error_,
                          loop_witness_};
}

std::string_view Glm5ChatFormat::default_template_source() noexcept {
  return R"GLM5TMPL([gMASK]<sop>
{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}
{%- if effective_reasoning_effort is not none -%}<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}{%- endif -%}
{%- set clear_thinking = clear_thinking if clear_thinking is defined else false -%}
{%- if tools -%}
{%- macro tool_to_json(tool) -%}
    {%- set ns_tool = namespace(first=true) -%}
    {{ '{' -}}
    {%- for k, v in tool.items() -%}
        {%- if k != 'defer_loading' and k != 'strict' -%}
            {%- if not ns_tool.first -%}{{- ', ' -}}{%- endif -%}
            {%- set ns_tool.first = false -%}
            "{{ k }}": {{ v | tojson(ensure_ascii=False) }}
        {%- endif -%}
    {%- endfor -%}
    {{- '}' -}}
{%- endmacro -%}
{%- macro tool_references_to_response(refs) -%}
    {{- '<tool_response><tools>\n' -}}
    {%- for tr in refs -%}
        {%- for tool in tools -%}
            {%- if 'function' in tool -%}
                {%- set tool = tool['function'] -%}
            {%- endif -%}
            {%- if tool.name == tr.name -%}
                {{- tool_to_json(tool) + '\n' -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endfor -%}
    {{- '</tools></tool_response>' -}}
{%- endmacro -%}
<|system|>
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{% for tool in tools %}
{%- if 'function' in tool -%}
    {%- set tool = tool['function'] -%}
{%- endif -%}
{% if tool.defer_loading is not defined or not tool.defer_loading %}
{{ tool_to_json(tool) }}
{% endif %}
{% endfor %}
</tools>

For each function call, output the function name and arguments within the following XML format:
<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>{%- endif -%}
{%- macro emit_image() -%}<|begin_of_image|><|image|><|end_of_image|>{%- endmacro -%}
{%- macro emit_video() -%}<|begin_of_video|><|video|><|end_of_video|>{%- endmacro -%}
{%- macro emit_audio() -%}<|begin_of_audio|><|end_of_audio|>{%- endmacro -%}
{%- macro visible_text(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is mapping and item.type == 'text' -%}
                {{- item.text -}}
            {%- elif item is string -%}
                {{- item -}}
            {%- elif item is mapping and item.type in ['image', 'image_url'] -%}
                {{- emit_image() -}}
            {%- elif item is mapping and item.type in ['video', 'video_url'] -%}
                {{- emit_video() -}}
            {%- elif item is mapping and item.type in ['audio', 'audio_url', 'input_audio'] -%}
                {{- emit_audio() -}}
            {%- endif -%}
        {%- endfor -%}
    {%- else -%}
        {{- content }}
    {%- endif -%}
{%- endmacro -%}
{%- macro tool_response(text) -%}
{{- '<tool_response>' + text + '</tool_response>' -}}
{%- endmacro -%}
{%- macro render_tool_response(m) -%}
{%- if m.content is string -%}
    {{- tool_response(m.content) -}}
{%- elif m.content and m.content is not mapping and m.content[0].type == "tool_reference" -%}
    {{- tool_references_to_response(m.content) -}}
{%- elif is_list_of_outputs(m) -%}
    {%- for tr in m.content -%}
        {%- if tr.output is iterable and tr.output is not string and tr.output is not mapping and tr.output and tr.output[0].type == "tool_reference" -%}
            {{- tool_references_to_response(tr.output) -}}
        {%- else -%}
            {{- tool_response(visible_text(tr.output)) -}}
        {%- endif -%}
    {%- endfor -%}
{%- else -%}
    {{- tool_response(visible_text(m.content)) -}}
{%- endif -%}
{%- endmacro -%}
{%- macro id_of(obj) -%}
    {%- if obj.tool_call_id -%}
        {{- obj.tool_call_id -}}
    {%- elif obj.id -%}
        {{- obj.id -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro is_list_of_outputs(m) -%}
    {%- if m.content and m.content[0].output is defined -%}1{%- endif -%}
{%- endmacro -%}
{%- macro has_dup_tool_result_id(lo, hi, target) -%}
    {%- set ns_cnt = namespace(n=0) -%}
    {%- for k in range(lo, hi + 1) -%}
        {%- set m = messages[k] -%}
        {%- if is_list_of_outputs(m) -%}
            {%- for entry in m.content -%}
                {%- if id_of(entry) == target -%}
                    {%- set ns_cnt.n = ns_cnt.n + 1 -%}
                {%- endif -%}
            {%- endfor -%}
        {%- elif id_of(m) == target -%}
            {%- set ns_cnt.n = ns_cnt.n + 1 -%}
        {%- endif -%}
        {%- if ns_cnt.n > 1 -%}{%- break -%}{%- endif -%}
    {%- endfor -%}
    {%- if ns_cnt.n > 1 -%}1{%- endif -%}
{%- endmacro -%}
{%- macro tc_id_exists(tcs, target) -%}
    {%- set ns_f = namespace(found=false) -%}
    {%- for tc in tcs -%}
        {%- if id_of(tc) == target -%}
            {%- set ns_f.found = true -%}
            {%- break -%}
        {%- endif -%}
    {%- endfor -%}
    {%- if ns_f.found -%}1{%- endif -%}
{%- endmacro -%}
{%- set ns = namespace(last_user_index=-1) -%}
{%- for m in messages %}
    {%- if m.role == 'user' %}
        {%- set ns.last_user_index = loop.index0 -%}
    {%- endif %}
{%- endfor %}
{%- for m in messages -%}
{%- if m.role == 'user' -%}<|user|>{{ visible_text(m.content) }}
{%- elif m.role == 'assistant' -%}
<|assistant|>
{%- set content = visible_text(m.content) %}
{%- if m.reasoning_content is string %}
    {%- set reasoning_content = m.reasoning_content %}
{%- elif '</think>' in content %}
    {%- set reasoning_content = content.split('</think>')[0].split('<think>')[-1] %}
    {%- set content = content.split('</think>')[-1] %}
{%- endif %}
{%- if (not clear_thinking or loop.index0 > ns.last_user_index) and reasoning_content is defined -%}
{{ '<think>' + reasoning_content +  '</think>'}}
{%- else -%}
{{ '<think></think>' }}
{%- endif -%}
{%- if content.strip() -%}
{{ content.strip() }}
{%- endif -%}
{% if m.tool_calls %}
{% for tc in m.tool_calls %}
{%- if tc.function %}
    {%- set tc = tc.function %}
{%- endif %}
{{- '<tool_call>' + tc.name -}}
{% set _args = tc.arguments %}{% for k, v in _args.items() %}<arg_key>{{ k }}</arg_key><arg_value>{{ v | tojson(ensure_ascii=False) if v is not string else v }}</arg_value>{% endfor %}</tool_call>{% endfor %}
{% endif %}
{%- elif m.role == 'tool' -%}
{%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
    {{- '<|observation|>' -}}
    {%- set block_start = loop.index0 -%}
    {%- set ns_blk = namespace(end=block_start) -%}
    {%- for j in range(block_start, messages|length) -%}
        {%- if messages[j].role == 'tool' -%}
            {%- set ns_blk.end = j -%}
        {%- else -%}
            {%- break -%}
        {%- endif -%}
    {%- endfor -%}
    {%- set ns_a = namespace(tool_calls=none) -%}
    {%- if block_start > 0 and messages[block_start - 1].role == 'assistant' and messages[block_start - 1].tool_calls -%}
        {%- set ns_a.tool_calls = messages[block_start - 1].tool_calls -%}
    {%- endif -%}
    {%- set ns_chk = namespace(can_sort=true) -%}
    {%- if not ns_a.tool_calls -%}
        {%- set ns_chk.can_sort = false -%}
    {%- else -%}
        {%- for k in range(block_start, ns_blk.end + 1) -%}
            {%- set m = messages[k] -%}
            {%- if is_list_of_outputs(m) -%}
                {%- for entry in m.content -%}
                    {%- set eid = id_of(entry) -%}
                    {%- if not eid -%}
                        {%- set ns_chk.can_sort = false -%}
                    {%- elif has_dup_tool_result_id(block_start, ns_blk.end, eid) -%}
                        {%- set ns_chk.can_sort = false -%}
                    {%- elif not tc_id_exists(ns_a.tool_calls, eid) -%}
                        {%- set ns_chk.can_sort = false -%}
                    {%- endif -%}
                {%- endfor -%}
            {%- else -%}
                {%- set tk_id = id_of(m) -%}
                {%- if not tk_id -%}
                    {%- set ns_chk.can_sort = false -%}
                {%- elif has_dup_tool_result_id(block_start, ns_blk.end, tk_id) -%}
                    {%- set ns_chk.can_sort = false -%}
                {%- elif not tc_id_exists(ns_a.tool_calls, tk_id) -%}
                    {%- set ns_chk.can_sort = false -%}
                {%- endif -%}
            {%- endif -%}
        {%- endfor -%}
        {%- for i in range(ns_a.tool_calls | length) -%}
            {%- set tc_id = id_of(ns_a.tool_calls[i]) -%}
            {%- if not tc_id -%}
                {%- set ns_chk.can_sort = false -%}
            {%- endif -%}
            {%- for j in range(i + 1, ns_a.tool_calls | length) -%}
                {%- if id_of(ns_a.tool_calls[j]) == tc_id -%}
                    {%- set ns_chk.can_sort = false -%}
                {%- endif -%}
            {%- endfor -%}
    {%- endfor -%}
    {%- endif -%}
    {%- if ns_chk.can_sort -%}
        {%- for tc in ns_a.tool_calls -%}
            {%- set tc_id = id_of(tc) -%}
            {%- for k in range(block_start, ns_blk.end + 1) -%}
                {%- set m = messages[k] -%}
                {%- if is_list_of_outputs(m) -%}
                    {%- for entry in m.content -%}
                        {%- set eid = id_of(entry) -%}
                        {%- if eid == tc_id -%}
                            {%- if entry.output is iterable and entry.output is not string and entry.output is not mapping and entry.output and entry.output[0].type == "tool_reference" -%}
                                {{- tool_references_to_response(entry.output) -}}
                            {%- else -%}
                                {{- tool_response(visible_text(entry.output)) -}}
                            {%- endif -%}
                        {%- endif -%}
    {%- endfor -%}
{%- else -%}
                    {%- set tk_id = id_of(m) -%}
                    {%- if tk_id == tc_id -%}
                        {{- render_tool_response(m) -}}
                    {%- endif -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endfor -%}
    {%- else -%}
        {%- for k in range(block_start, ns_blk.end + 1) -%}
            {{- render_tool_response(messages[k]) -}}
        {%- endfor -%}
    {%- endif -%}
{% endif -%}
{%- elif m.role == 'system' -%}
<|system|>{{ visible_text(m.content) }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    <|assistant|>{{- '<think>' -}}
{%- endif -%})GLM5TMPL";
}

Glm5ChatFormat Glm5ChatFormat::load(const std::filesystem::path& model_dir) {
  return load_with_tokenizer(model_dir, {});
}

Glm5ChatFormat Glm5ChatFormat::load_with_loaded_tokenizer(const std::filesystem::path& model_dir, text::Tokenizer tok) {
  const std::filesystem::path tmpl_direct = model_dir / "chat_template.jinja";
  const std::filesystem::path tmpl_parent = model_dir.parent_path() / "chat_template.jinja";
  std::string tmpl_src;
  if (std::filesystem::is_regular_file(tmpl_direct)) {
    tmpl_src = read_file_bytes(tmpl_direct);
  } else if (std::filesystem::is_regular_file(tmpl_parent)) {
    tmpl_src = read_file_bytes(tmpl_parent);
  } else {
    tmpl_src = std::string(default_template_source());
  }
  return from_tokenizer(std::move(tok), tmpl_src);
}

Glm5ChatFormat Glm5ChatFormat::load_with_tokenizer(const std::filesystem::path& model_dir,
                                                   const std::filesystem::path& tokenizer_override) {
  std::filesystem::path tok_path = tokenizer_override;
  if (tok_path.empty()) {
    const std::filesystem::path direct = model_dir / "tokenizer.json";
    if (!std::filesystem::exists(direct) && std::filesystem::exists(model_dir.parent_path() / "tokenizer.json")) {
      tok_path = model_dir.parent_path() / "tokenizer.json";
    } else {
      tok_path = direct;
    }
  }
  return load_with_loaded_tokenizer(model_dir, text::Tokenizer::load_file(tok_path));
}

Glm5ChatFormat Glm5ChatFormat::from_strings(std::string_view tokenizer_json, std::string_view template_source) {
  return from_tokenizer(text::Tokenizer::from_json(tokenizer_json), template_source);
}

Glm5ChatFormat Glm5ChatFormat::from_tokenizer(text::Tokenizer tok, std::string_view template_source) {
  text::JinjaTemplate tmpl{std::string(template_source)};
  auto data = std::make_shared<Glm5FormatData>(std::move(tok), std::move(tmpl));
  data->think_open_id = data->tokenizer.token_id("<think>");
  data->think_close_id = data->tokenizer.token_id("</think>");
  data->user_id = data->tokenizer.token_id("<|user|>");
  data->endoftext_id = data->tokenizer.token_id("<|endoftext|>");
  for (std::string_view stop_tok : {"<|endoftext|>", "<|user|>", "<|observation|>"}) {
    if (const auto id = data->tokenizer.token_id(stop_tok)) {
      data->stop_ids.insert(*id);
    }
  }
  data->template_has_unique = (template_source.find("| unique") != std::string_view::npos);
  data->supports_ordered_tool_responses =
      !data->template_has_unique &&
      template_source.find("<|observation|>") != std::string_view::npos &&
      template_source.find("<tool_response>") != std::string_view::npos &&
      template_source.find("can_sort") != std::string_view::npos;
  return Glm5ChatFormat(std::move(data));
}

std::vector<std::int32_t> Glm5ChatFormat::stop_ids() const {
  std::vector<std::int32_t> ids(data_->stop_ids.begin(), data_->stop_ids.end());
  std::sort(ids.begin(), ids.end());
  return ids;
}

text::RenderedPrompt Glm5ChatFormat::render(const Json& messages, const Json& tools,
                                            const text::ChatOptions& options) const {
  Json msgs = text::normalize_messages(messages);
  if (data_->template_has_unique) {
    for (const auto& m : msgs) {
      if (m.contains("role") && m["role"] == "tool") {
        throw text::ChatError(
            "chat template uses Jinja '| unique' filter unsupported by llama-jinja for role='tool'; "
            "use a llama-jinja-compatible GLM-5.3-Flash template");
      }
    }
  }
  if (!tools.is_null() && !tools.is_array()) {
    throw text::ChatError("'tools' must be a list", "tools");
  }
  const Json effort = text::normalize_effort(options.reasoning_effort);
  const bool enable_thinking = text::py::truthy(options.enable_thinking);

  Json context = Json::object();
  if (!options.template_kwargs.is_null() && !options.template_kwargs.is_object()) {
    throw text::ChatError("chat template error: template kwargs must be an object");
  }
  bool add_generation_prompt = true;
  if (options.template_kwargs.is_object()) {
    for (const auto& [k, v] : options.template_kwargs.items()) {
      if (k == "add_generation_prompt") {
        add_generation_prompt = text::py::truthy(v);
        continue;
      }
      context[k] = v;
    }
  }
  context["messages"] = std::move(msgs);
  context["tools"] = (tools.is_array() && !tools.empty()) ? tools : Json(nullptr);
  context["add_generation_prompt"] = add_generation_prompt;
  context["reasoning_effort"] = map_effort_for_glm(effort, enable_thinking);
  if (!context.contains("clear_thinking")) context["clear_thinking"] = false;

  text::RenderedPrompt prompt;
  try {
    prompt.text = data_->chat_template.render(context);
  } catch (const text::TemplateError& e) {
    throw text::ChatError(std::string("chat template error: ") + e.what());
  }

  if (add_generation_prompt) {
    if (!enable_thinking && starts_with(std::string_view(prompt.text).substr(
                                            prompt.text.size() >= 7 ? prompt.text.size() - 7 : 0),
                                        "<think>")) {
      prompt.text += "</think>";
      if (data_->think_open_id) prompt.prefill_ids.push_back(*data_->think_open_id);
      if (data_->think_close_id) prompt.prefill_ids.push_back(*data_->think_close_id);
    } else if (enable_thinking && data_->think_open_id) {
      prompt.prefill_ids.push_back(*data_->think_open_id);
    }
  }
  prompt.ids = data_->tokenizer.encode(prompt.text, true);
  if (data_->user_id) {
    const auto it = std::find(prompt.ids.begin(), prompt.ids.end(), *data_->user_id);
    if (it != prompt.ids.end() && it != prompt.ids.begin()) {
      prompt.root_prefix_tokens = static_cast<int>(it - prompt.ids.begin());
    }
  }
  return prompt;
}

Glm5StreamParser Glm5ChatFormat::parser(std::span<const std::int32_t> prefill_ids, std::vector<std::string> stop,
                                        std::function<std::string()> id_factory, bool forbid_thinking) const {
  bool initially_thinking = false;
  if (!prefill_ids.empty() && data_->think_open_id && prefill_ids.back() == *data_->think_open_id) {
    initially_thinking = true;
  }
  return Glm5StreamParser(data_, std::move(stop), std::move(id_factory), initially_thinking, forbid_thinking);
}

text::Completion Glm5ChatFormat::parse(std::span<const std::int32_t> ids, std::span<const std::int32_t> prefill_ids,
                                       std::vector<std::string> stop, std::function<std::string()> id_factory,
                                       bool forbid_thinking) const {
  Glm5StreamParser p = parser(prefill_ids, std::move(stop), std::move(id_factory), forbid_thinking);
  for (const std::int32_t t : ids) {
    if (p.finished()) break;
    p.feed(t);
  }
  p.finish();
  return p.result();
}

}  // namespace ingine::glm5
