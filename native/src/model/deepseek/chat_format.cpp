#include "model/deepseek/chat_format.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <unordered_map>

namespace ingine::model::deepseek {
namespace {

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

constexpr const char* kBosToken = "<｜begin▁of▁sentence｜>";
constexpr const char* kEosToken = "<｜end▁of▁sentence｜>";
constexpr const char* kThinkStart = "<think>";
constexpr const char* kThinkEnd = "</think>";
constexpr const char* kDsmlToken = "｜DSML｜";
constexpr const char* kSystemSp = "<｜System｜>";
constexpr const char* kUserSp = "<｜User｜>";
constexpr const char* kAssistantSp = "<｜Assistant｜>";
constexpr const char* kLatestReminderSp = "<｜latest_reminder｜>";
constexpr const char* kImagePlaceholder = "<｜deepseek_image｜>";

// V4.1 DSML tag names have a leading space (encoding/encoding.py:428-437).
constexpr const char* kToolCallsBlockName = " calls";
constexpr const char* kToolCallTagName = " invoke";
constexpr const char* kToolParamTagName = " parameter";

void append_json_string(const std::string& s, std::string* out) {
  out->push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': out->append("\\\""); break;
      case '\\': out->append("\\\\"); break;
      case '\b': out->append("\\b"); break;
      case '\f': out->append("\\f"); break;
      case '\n': out->append("\\n"); break;
      case '\r': out->append("\\r"); break;
      case '\t': out->append("\\t"); break;
      default:
        if (c < 0x20U) {
          char hex[8];
          std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
          out->append(hex);
        } else {
          out->push_back(static_cast<char>(c));
        }
    }
  }
  out->push_back('"');
}

void dump_py_impl(const nlohmann::ordered_json& v, std::string* out) {
  if (v.is_null()) {
    out->append("null");
  } else if (v.is_boolean()) {
    out->append(v.get<bool>() ? "true" : "false");
  } else if (v.is_number_integer() || v.is_number_unsigned() || v.is_number_float()) {
    out->append(v.dump());
  } else if (v.is_string()) {
    append_json_string(v.get_ref<const std::string&>(), out);
  } else if (v.is_array()) {
    out->push_back('[');
    for (size_t i = 0; i < v.size(); ++i) {
      if (i > 0) out->append(", ");
      dump_py_impl(v[i], out);
    }
    out->push_back(']');
  } else if (v.is_object()) {
    out->push_back('{');
    bool first = true;
    for (const auto& [k, val] : v.items()) {
      if (!first) out->append(", ");
      first = false;
      append_json_string(k, out);
      out->append(": ");
      dump_py_impl(val, out);
    }
    out->push_back('}');
  }
}

bool split_tool_name(const std::string& name,
                     const std::string& explicit_ns,
                     std::string* out_ns,
                     std::string* out_bare,
                     std::string* err) {
  size_t pos = name.find("::");
  std::string ns = explicit_ns;
  std::string bare = name;
  if (pos != std::string::npos) {
    std::string prefix = name.substr(0, pos);
    bare = name.substr(pos + 2);
    if (!explicit_ns.empty() && explicit_ns != prefix) {
      return fail(err, "Conflicting tool namespaces: " + explicit_ns + " vs " + prefix);
    }
    ns = prefix;
  }
  if (bare.find("::") != std::string::npos) {
    return fail(err, "Tool name must not contain '::': " + bare);
  }
  if (!ns.empty() && ns.find("::") != std::string::npos) {
    return fail(err, "Tool namespace must not contain '::': " + ns);
  }
  *out_ns = ns;
  *out_bare = bare;
  return true;
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
  size_t p = 0;
  while ((p = s.find(from, p)) != std::string::npos) {
    s.replace(p, from.size(), to);
    p += to.size();
  }
  return s;
}

bool render_tools(const nlohmann::ordered_json& tools_in, std::string* out, std::string* err) {
  std::vector<std::string> schemas;
  schemas.reserve(tools_in.size());
  for (const auto& tool : tools_in) {
    if (!tool.is_object() || !tool.contains("function") || !tool["function"].is_object()) {
      return fail(err, "Invalid OpenAI tool entry");
    }
    nlohmann::ordered_json func = tool["function"];
    std::string ns_str;
    std::string ns_desc;
    const nlohmann::ordered_json* ns_obj = nullptr;
    if (tool.contains("namespace") && !tool["namespace"].is_null()) ns_obj = &tool["namespace"];
    else if (func.contains("namespace") && !func["namespace"].is_null()) ns_obj = &func["namespace"];
    if (ns_obj) {
      if (ns_obj->is_string()) ns_str = ns_obj->get<std::string>();
      else if (ns_obj->is_object()) {
        if (ns_obj->contains("name")) ns_str = (*ns_obj)["name"].get<std::string>();
        if (ns_obj->contains("description") && (*ns_obj)["description"].is_string()) {
          ns_desc = (*ns_obj)["description"].get<std::string>();
        }
      }
    }
    std::string resolved_ns, bare;
    if (!split_tool_name(func.value("name", std::string{}), ns_str, &resolved_ns, &bare, err)) {
      return false;
    }
    func["name"] = resolved_ns.empty() ? bare : (resolved_ns + "::" + bare);
    if (func.contains("namespace")) func.erase("namespace");
    if (!ns_desc.empty()) {
      std::string orig_desc = func.contains("description") && func["description"].is_string()
                                  ? func["description"].get<std::string>()
                                  : std::string{};
      func["description"] = ns_desc + "\n" + orig_desc;
    }
    schemas.push_back(to_json_py(func));
  }

  std::string joined;
  for (size_t i = 0; i < schemas.size(); ++i) {
    if (i > 0) joined.push_back('\n');
    joined += schemas[i];
  }

  std::string tpl =
      "## Tools\n\n"
      "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{dsml_token}{tc_block_name}>\" block like the following:\n\n"
      "<{dsml_token}{tc_block_name}>\n"
      "<{dsml_token}{tool_call_tag_name} name=\"$TOOL_NAME\">\n"
      "<{dsml_token}{tool_parameter_tag_name} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>\n"
      "...\n"
      "</{dsml_token}{tool_call_tag_name}>\n"
      "<{dsml_token}{tool_call_tag_name} name=\"$TOOL_NAME2\">\n"
      "...\n"
      "</{dsml_token}{tool_call_tag_name}>\n"
      "</{dsml_token}{tc_block_name}>\n\n"
      "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
      "If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.\n\n"
      "Otherwise, output directly after {thinking_end_token} with tool calls or final response.\n\n"
      "### Available Tool Schemas\n\n"
      "{tool_schemas}\n\n"
      "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

  tpl = replace_all(tpl, "{tool_schemas}", joined);
  tpl = replace_all(tpl, "{dsml_token}", kDsmlToken);
  tpl = replace_all(tpl, "{tc_block_name}", kToolCallsBlockName);
  tpl = replace_all(tpl, "{tool_call_tag_name}", kToolCallTagName);
  tpl = replace_all(tpl, "{tool_parameter_tag_name}", kToolParamTagName);
  tpl = replace_all(tpl, "{thinking_start_token}", kThinkStart);
  tpl = replace_all(tpl, "{thinking_end_token}", kThinkEnd);
  *out = std::move(tpl);
  return true;
}

std::string encode_arguments_dsml(const std::string& args_raw) {
  nlohmann::ordered_json parsed;
  bool is_obj = false;
  std::string cur = args_raw;
  for (int attempt = 0; attempt < 2; ++attempt) {
    try {
      auto j = nlohmann::ordered_json::parse(cur);
      if (j.is_object()) {
        parsed = std::move(j);
        is_obj = true;
        break;
      } else if (j.is_string()) {
        cur = j.get<std::string>();
      } else {
        break;
      }
    } catch (...) {
      break;
    }
  }
  if (!is_obj) {
    parsed = nlohmann::ordered_json::object();
    parsed["arguments"] = args_raw;
  }

  std::string out;
  bool first = true;
  for (const auto& [k, v] : parsed.items()) {
    if (!first) out.push_back('\n');
    first = false;
    bool is_str = v.is_string();
    std::string val_str = is_str ? v.get<std::string>() : to_json_py(v);
    out += "<";
    out += kDsmlToken;
    out += kToolParamTagName;
    out += " name=\"";
    out += k;
    out += "\" string=\"";
    out += (is_str ? "true" : "false");
    out += "\">";
    out += val_str;
    out += "</";
    out += kDsmlToken;
    out += kToolParamTagName;
    out += ">";
  }
  return out;
}

bool validate_no_image_tokens(const DeepSeekMessage& msg, std::string* err) {
  if (msg.content.find(kImagePlaceholder) != std::string::npos) {
    return fail(err, "Message content contains forbidden image special token");
  }
  if (msg.reasoning_content.find(kImagePlaceholder) != std::string::npos) {
    return fail(err, "reasoning_content contains forbidden image special token");
  }
  for (const auto& b : msg.content_blocks) {
    if (b.type == "text" && b.text.find(kImagePlaceholder) != std::string::npos) {
      return fail(err, "Text content block contains forbidden image special token");
    }
  }
  return true;
}

std::vector<DeepSeekMessage> merge_tool_msgs(const std::vector<DeepSeekMessage>& in) {
  std::vector<DeepSeekMessage> merged;
  for (DeepSeekMessage msg : in) {
    if (msg.role == "tool") {
      DeepSeekContentBlock tb;
      tb.type = "tool_result";
      tb.tool_use_id = msg.tool_call_id;
      if (msg.has_content_blocks && msg.content.empty()) {
        nlohmann::ordered_json arr = nlohmann::ordered_json::array();
        for (const auto& b : msg.content_blocks) {
          arr.push_back({{"type", b.type}, {"text", b.text}});
        }
        tb.content_json = arr;
      } else {
        tb.content_json = msg.content;
      }
      if (!merged.empty() && merged.back().role == "user" && merged.back().has_content_blocks) {
        merged.back().content_blocks.push_back(std::move(tb));
      } else {
        DeepSeekMessage u;
        u.role = "user";
        u.has_content_blocks = true;
        u.content_blocks.push_back(std::move(tb));
        merged.push_back(std::move(u));
      }
    } else if (msg.role == "user") {
      std::vector<DeepSeekContentBlock> blocks;
      if (msg.has_content_blocks) {
        blocks = msg.content_blocks;
      } else {
        DeepSeekContentBlock b;
        b.type = "text";
        b.text = msg.content;
        blocks.push_back(std::move(b));
      }
      if (!merged.empty() && merged.back().role == "user" &&
          merged.back().has_content_blocks && merged.back().task.empty()) {
        merged.back().content_blocks.insert(
            merged.back().content_blocks.end(), blocks.begin(), blocks.end());
      } else {
        msg.has_content_blocks = true;
        msg.content_blocks = std::move(blocks);
        merged.push_back(std::move(msg));
      }
    } else {
      merged.push_back(std::move(msg));
    }
  }
  return merged;
}

void sort_tool_results(std::vector<DeepSeekMessage>* msgs) {
  std::unordered_map<std::string, size_t> call_order;
  for (auto& m : *msgs) {
    if (m.role == "assistant" && !m.tool_calls.empty()) {
      call_order.clear();
      for (size_t i = 0; i < m.tool_calls.size(); ++i) {
        if (!m.tool_calls[i].id.empty()) call_order[m.tool_calls[i].id] = i;
      }
    } else if (m.role == "user" && m.has_content_blocks && !call_order.empty()) {
      std::vector<DeepSeekContentBlock> tool_blocks;
      for (const auto& b : m.content_blocks) {
        if (b.type == "tool_result") tool_blocks.push_back(b);
      }
      if (tool_blocks.size() > 1) {
        std::stable_sort(tool_blocks.begin(), tool_blocks.end(),
                         [&](const DeepSeekContentBlock& a, const DeepSeekContentBlock& b) {
                           auto ia = call_order.find(a.tool_use_id);
                           auto ib = call_order.find(b.tool_use_id);
                           size_t oa = (ia == call_order.end()) ? 0 : ia->second;
                           size_t ob = (ib == call_order.end()) ? 0 : ib->second;
                           return oa < ob;
                         });
        size_t ti = 0;
        for (auto& b : m.content_blocks) {
          if (b.type == "tool_result") b = tool_blocks[ti++];
        }
      }
    }
  }
}

bool process_images(std::vector<DeepSeekMessage>* msgs, bool allow_vision, std::string* err) {
  for (auto& m : *msgs) {
    if (!m.has_content_blocks) continue;
    for (auto& b : m.content_blocks) {
      if (b.type == "image" || b.type == "image_url") {
        if (!allow_vision) {
          return fail(err, "Vision/image blocks rejected: text-only capability mode");
        }
        if (b.image_url.empty()) {
          return fail(err, "Image block missing valid url/source");
        }
        b.type = "text";
        b.text = kImagePlaceholder;
      }
    }
  }
  return true;
}

int find_last_user_idx(const std::vector<DeepSeekMessage>& msgs) {
  for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
    const auto& m = msgs[static_cast<size_t>(i)];
    if (m.role == "user" || (m.role == "system" && i > 0)) {
      if (m.has_content_blocks) {
        bool has_user_content = false;
        for (const auto& b : m.content_blocks) {
          if (b.type == "text" || b.type == "image" || b.type == "image_url") {
            has_user_content = true;
            break;
          }
        }
        if (!has_user_content) continue;
      }
      return i;
    }
  }
  return -1;
}

std::vector<DeepSeekMessage> drop_thinking_msgs(const std::vector<DeepSeekMessage>& msgs) {
  int last_user = find_last_user_idx(msgs);
  std::vector<DeepSeekMessage> out;
  for (size_t i = 0; i < msgs.size(); ++i) {
    DeepSeekMessage m = msgs[i];
    const std::string& r = m.role;
    if (r == "user" || r == "system" || r == "tool" || r == "latest_reminder" ||
        r == "direct_search_results" || static_cast<int>(i) >= last_user) {
      out.push_back(std::move(m));
    } else if (r == "assistant") {
      m.reasoning_content.clear();
      out.push_back(std::move(m));
    }
  }
  return out;
}

bool render_single_message(size_t index,
                           const std::vector<DeepSeekMessage>& msgs,
                           const EncodeOptions& opts,
                           bool effective_drop_thinking,
                           std::string* out,
                           std::string* err) {
  const auto& msg = msgs[index];
  int last_user_idx = find_last_user_idx(msgs);

  std::string effort_prefix;
  if (index == 0 && opts.thinking_mode == ThinkingMode::Thinking) {
    effort_prefix = "Reasoning Effort: " + std::to_string(opts.reasoning_effort) +
                    " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
  }

  std::string prompt;
  if (index == 0 && (!effort_prefix.empty() || msg.role == "system")) prompt += kSystemSp;
  prompt += effort_prefix;

  if (msg.role == "system") {
    if (index > 0) prompt += kSystemSp;
    prompt += msg.content;
    if (msg.has_tools && !msg.tools.empty()) {
      std::string tools_s;
      if (!render_tools(msg.tools, &tools_s, err)) return false;
      prompt += "\n\n" + tools_s;
    }
    if (msg.has_response_format && !msg.response_format.is_null()) {
      prompt += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" +
                to_json_py(msg.response_format);
    }
  } else if (msg.role == "user") {
    prompt += kUserSp;
    if (msg.has_content_blocks) {
      for (size_t bi = 0; bi < msg.content_blocks.size(); ++bi) {
        if (bi > 0) prompt += "\n\n";
        const auto& b = msg.content_blocks[bi];
        if (b.type == "text") {
          prompt += b.text;
        } else if (b.type == "tool_result") {
          std::string tc;
          if (b.content_json.is_string()) {
            tc = b.content_json.get<std::string>();
          } else if (b.content_json.is_array()) {
            for (size_t ti = 0; ti < b.content_json.size(); ++ti) {
              if (ti > 0) tc += "\n\n";
              const auto& sub = b.content_json[ti];
              if (sub.value("type", "") == "text") tc += sub.value("text", "");
              else tc += "[Unsupported " + sub.value("type", "") + "]";
            }
          }
          prompt += "<tool_result>" + tc + "</tool_result>";
        } else {
          prompt += "[Unsupported " + b.type + "]";
        }
      }
    } else {
      prompt += msg.content;
    }
  } else if (msg.role == "latest_reminder") {
    prompt += std::string(kLatestReminderSp) + msg.content;
  } else if (msg.role == "assistant") {
    std::string thinking_part;
    bool prev_has_task = (index > 0 && !msgs[index - 1].task.empty());
    if (opts.thinking_mode == ThinkingMode::Thinking && !prev_has_task) {
      if (!effective_drop_thinking || static_cast<int>(index) > last_user_idx) {
        thinking_part = msg.reasoning_content + kThinkEnd;
      }
    }
    std::string tc_content;
    if (!msg.tool_calls.empty()) {
      std::string inner;
      for (size_t i = 0; i < msg.tool_calls.size(); ++i) {
        if (i > 0) inner.push_back('\n');
        const auto& tc = msg.tool_calls[i];
        std::string resolved_ns, bare;
        if (!split_tool_name(tc.name, tc.ns, &resolved_ns, &bare, err)) return false;
        std::string full_name = resolved_ns.empty() ? bare : (resolved_ns + "::" + bare);
        inner += "<";
        inner += kDsmlToken;
        inner += kToolCallTagName;
        inner += " name=\"";
        inner += full_name;
        inner += "\">\n";
        inner += encode_arguments_dsml(tc.arguments_json);
        inner += "\n</";
        inner += kDsmlToken;
        inner += kToolCallTagName;
        inner += ">";
      }
      tc_content += "\n\n<";
      tc_content += kDsmlToken;
      tc_content += kToolCallsBlockName;
      tc_content += ">\n";
      tc_content += inner;
      tc_content += "\n</";
      tc_content += kDsmlToken;
      tc_content += kToolCallsBlockName;
      tc_content += ">";
    }
    prompt += thinking_part + msg.content + tc_content;
    if (!msg.wo_eos) prompt += kEosToken;
  } else {
    return fail(err, "Unsupported DeepSeek message role: " + msg.role);
  }

  if (index + 1 < msgs.size() && msgs[index + 1].role != "assistant" &&
      msgs[index + 1].role != "latest_reminder") {
    *out += prompt;
    return true;
  }

  if (!msg.task.empty()) {
    static const std::unordered_map<std::string, std::string> kTaskSp = {
        {"action", "<｜action｜>"}, {"query", "<｜query｜>"}, {"authority", "<｜authority｜>"},
        {"domain", "<｜domain｜>"}, {"title", "<｜title｜>"}, {"read_url", "<｜read_url｜>"},
    };
    auto it = kTaskSp.find(msg.task);
    if (it == kTaskSp.end()) return fail(err, "Invalid task: " + msg.task);
    if (msg.task != "action") {
      prompt += it->second;
    } else {
      prompt += kAssistantSp;
      prompt += (opts.thinking_mode == ThinkingMode::Thinking ? kThinkStart : kThinkEnd);
      prompt += it->second;
    }
  } else if (msg.role == "user" || (msg.role == "system" && index > 0)) {
    prompt += kAssistantSp;
    if (!effective_drop_thinking && opts.thinking_mode == ThinkingMode::Thinking) {
      prompt += kThinkStart;
    } else if (effective_drop_thinking && opts.thinking_mode == ThinkingMode::Thinking &&
               static_cast<int>(index) >= last_user_idx) {
      prompt += kThinkStart;
    } else {
      prompt += kThinkEnd;
    }
  }

  *out += prompt;
  return true;
}

bool read_until_stop(size_t index,
                     const std::string& text,
                     const std::vector<std::string>& stops,
                     size_t* new_index,
                     std::string* content,
                     std::string* matched_stop) {
  size_t min_pos = text.size();
  matched_stop->clear();
  for (const auto& s : stops) {
    size_t p = text.find(s, index);
    if (p != std::string::npos && p < min_pos) {
      min_pos = p;
      *matched_stop = s;
    }
  }
  *content = text.substr(index, min_pos - index);
  if (!matched_stop->empty()) {
    *new_index = min_pos + matched_stop->size();
    return true;
  }
  *new_index = text.size();
  return false;
}

bool parse_tool_calls_block(size_t index,
                            const std::string& text,
                            size_t* new_index,
                            std::string* last_stop,
                            std::vector<DsmlToolCall>* out_calls,
                            std::string* err) {
  const std::string tc_end = std::string("</") + kDsmlToken + kToolCallsBlockName + ">";
  const std::string call_start = std::string("<") + kDsmlToken + kToolCallTagName;
  const std::string call_end = std::string("</") + kDsmlToken + kToolCallTagName;
  const std::string param_start = std::string("<") + kDsmlToken + kToolParamTagName;
  const std::string param_end = std::string("/") + kDsmlToken + kToolParamTagName;

  while (index < text.size()) {
    std::string sep;
    read_until_stop(index, text, {call_start, tc_end}, &index, &sep, last_stop);
    if (sep != ">\n") return fail(err, "DSML tool call expected '>\\n', got: " + sep);
    if (*last_stop == tc_end) break;
    if (last_stop->empty()) return fail(err, "Missing DSML invoke/calls stop token");

    std::string tool_name_hdr;
    read_until_stop(index, text, {param_start, call_end}, &index, &tool_name_hdr, last_stop);
    const std::string prefix = " name=\"";
    const std::string suffix = "\">\n";
    size_t pos_pref = tool_name_hdr.find(prefix);
    size_t pos_suf = tool_name_hdr.rfind(suffix);
    if (pos_pref == std::string::npos || pos_suf == std::string::npos ||
        pos_pref + prefix.size() > pos_suf || pos_suf + suffix.size() != tool_name_hdr.size()) {
      return fail(err, "Malformed DSML invoke name header: " + tool_name_hdr);
    }
    // Verify only whitespace precedes ' name="'
    for (size_t k = 0; k < pos_pref; ++k) {
      if (!std::isspace(static_cast<unsigned char>(tool_name_hdr[k]))) {
        return fail(err, "Unexpected prefix before DSML invoke name");
      }
    }
    std::string full_tool_name =
        tool_name_hdr.substr(pos_pref + prefix.size(), pos_suf - (pos_pref + prefix.size()));

    std::vector<std::tuple<std::string, std::string, bool>> args;
    std::unordered_map<std::string, bool> seen_params;
    while (*last_stop == param_start) {
      std::string p_content;
      read_until_stop(index, text, {param_end}, &index, &p_content, last_stop);
      // Expected:  name="<k>" string="(true|false)">VAL<
      if (p_content.rfind(" name=\"", 0) != 0 || p_content.empty() || p_content.back() != '<') {
        return fail(err, "Malformed DSML parameter content: " + p_content);
      }
      size_t q1 = p_content.find("\" string=\"", 7);
      if (q1 == std::string::npos) return fail(err, "DSML parameter missing string attr");
      std::string param_name = p_content.substr(7, q1 - 7);
      size_t after_str = q1 + 10;
      bool is_str = false;
      size_t val_start = 0;
      if (p_content.compare(after_str, 6, "true\">") == 0) {
        is_str = true;
        val_start = after_str + 6;
      } else if (p_content.compare(after_str, 7, "false\">") == 0) {
        is_str = false;
        val_start = after_str + 7;
      } else {
        return fail(err, "Invalid DSML string boolean flag");
      }
      if (!seen_params.emplace(param_name, true).second) {
        return fail(err, "Duplicate DSML parameter: " + param_name);
      }
      std::string param_val = p_content.substr(val_start, p_content.size() - 1 - val_start);
      args.emplace_back(std::move(param_name), std::move(param_val), is_str);

      std::string after_p;
      read_until_stop(index, text, {param_start, call_end}, &index, &after_p, last_stop);
      if (after_p != ">\n") return fail(err, "Expected '>\\n' after parameter closing tag");
    }

    std::string args_json = "{";
    for (size_t ai = 0; ai < args.size(); ++ai) {
      if (ai > 0) args_json += ", ";
      const auto& [k, v, is_str] = args[ai];
      append_json_string(k, &args_json);
      args_json += ": ";
      if (is_str) append_json_string(v, &args_json);
      else args_json += v;
    }
    args_json += "}";

    DsmlToolCall call;
    if (!split_tool_name(full_tool_name, "", &call.ns, &call.name, err)) return false;
    call.arguments_json = std::move(args_json);
    out_calls->push_back(std::move(call));
  }

  *new_index = index;
  return true;
}

}  // namespace

std::string to_json_py(const nlohmann::ordered_json& value) {
  std::string out;
  dump_py_impl(value, &out);
  return out;
}

bool parse_reasoning_effort(const nlohmann::ordered_json& val, int32_t* out, std::string* err) {
  if (val.is_null()) { *out = 75; return true; }
  if (val.is_number_integer()) {
    int64_t v = val.get<int64_t>();
    if (v < 1 || v > 100) return fail(err, "reasoning_effort int must be in [1, 100]");
    *out = static_cast<int32_t>(v);
    return true;
  }
  if (val.is_string()) {
    std::string s = val.get<std::string>();
    if (s == "low") { *out = 50; return true; }
    if (s == "high") { *out = 75; return true; }
    if (s == "max") { *out = 100; return true; }
    return fail(err, "Invalid reasoning_effort string: " + s);
  }
  return fail(err, "Invalid reasoning_effort type");
}

bool encode_messages(const std::vector<DeepSeekMessage>& messages,
                     const EncodeOptions& opts,
                     std::string* out_prompt,
                     std::string* err,
                     const std::vector<DeepSeekMessage>* context) {
  if (!out_prompt) return fail(err, "encode_messages: null output");
  if (opts.reasoning_effort < 1 || opts.reasoning_effort > 100) {
    return fail(err, "Invalid reasoning_effort budget");
  }

  const std::vector<DeepSeekMessage> empty_ctx;
  const auto& ctx_in = context ? *context : empty_ctx;
  for (const auto& m : ctx_in) {
    if (!validate_no_image_tokens(m, err)) return false;
  }
  for (const auto& m : messages) {
    if (!validate_no_image_tokens(m, err)) return false;
  }

  std::vector<DeepSeekMessage> ctx_merged = merge_tool_msgs(ctx_in);
  std::vector<DeepSeekMessage> msg_merged = merge_tool_msgs(messages);
  size_t ctx_count = ctx_merged.size();

  std::vector<DeepSeekMessage> combined;
  combined.reserve(ctx_count + msg_merged.size());
  combined.insert(combined.end(), ctx_merged.begin(), ctx_merged.end());
  combined.insert(combined.end(), msg_merged.begin(), msg_merged.end());
  sort_tool_results(&combined);

  ctx_merged.assign(combined.begin(), combined.begin() + static_cast<ptrdiff_t>(ctx_count));
  msg_merged.assign(combined.begin() + static_cast<ptrdiff_t>(ctx_count), combined.end());

  if (!process_images(&ctx_merged, opts.allow_vision_placeholders, err)) return false;
  if (!process_images(&msg_merged, opts.allow_vision_placeholders, err)) return false;

  std::vector<DeepSeekMessage> full;
  full.reserve(ctx_merged.size() + msg_merged.size());
  full.insert(full.end(), ctx_merged.begin(), ctx_merged.end());
  full.insert(full.end(), msg_merged.begin(), msg_merged.end());

  std::string prompt = (opts.add_default_bos_token && ctx_merged.empty()) ? kBosToken : "";

  bool effective_drop = opts.drop_thinking;
  for (const auto& m : full) {
    if (m.has_tools && !m.tools.empty()) {
      effective_drop = false;
      break;
    }
  }

  size_t num_to_render = msg_merged.size();
  size_t context_len = ctx_merged.size();
  if (opts.thinking_mode == ThinkingMode::Thinking && effective_drop) {
    full = drop_thinking_msgs(full);
    size_t dropped_ctx = drop_thinking_msgs(ctx_merged).size();
    num_to_render = full.size() - dropped_ctx;
    context_len = full.size() - num_to_render;
  }

  for (size_t i = 0; i < num_to_render; ++i) {
    if (!render_single_message(i + context_len, full, opts, effective_drop, &prompt, err)) {
      return false;
    }
  }

  *out_prompt = std::move(prompt);
  return true;
}

bool encode_openai_case_json(const nlohmann::ordered_json& case_json,
                             const EncodeOptions& defaults,
                             std::string* out_prompt,
                             std::string* err) {
  EncodeOptions opts = defaults;
  nlohmann::ordered_json msgs_json;
  nlohmann::ordered_json tools_top;

  if (case_json.is_array()) {
    msgs_json = case_json;
  } else if (case_json.is_object()) {
    if (!case_json.contains("messages") || !case_json["messages"].is_array()) {
      return fail(err, "Case JSON missing messages array");
    }
    msgs_json = case_json["messages"];
    if (case_json.contains("tools")) tools_top = case_json["tools"];
    if (case_json.contains("thinking_mode") && case_json["thinking_mode"].is_string()) {
      std::string tm = case_json["thinking_mode"].get<std::string>();
      if (tm == "thinking") opts.thinking_mode = ThinkingMode::Thinking;
      else if (tm == "chat") opts.thinking_mode = ThinkingMode::Chat;
      else return fail(err, "Unknown thinking_mode: " + tm);
    }
    if (case_json.contains("reasoning_effort")) {
      if (!parse_reasoning_effort(case_json["reasoning_effort"], &opts.reasoning_effort, err)) {
        return false;
      }
    }
  } else {
    return fail(err, "Invalid OpenAI case JSON root");
  }

  auto parse_msg = [](const nlohmann::ordered_json& mj) -> DeepSeekMessage {
    DeepSeekMessage m;
    m.role = mj.value("role", std::string{});
    if (mj.contains("content") && mj["content"].is_string()) m.content = mj["content"].get<std::string>();
    const nlohmann::ordered_json* blk_arr = nullptr;
    if (mj.contains("content_blocks") && mj["content_blocks"].is_array()) blk_arr = &mj["content_blocks"];
    else if (mj.contains("content") && mj["content"].is_array()) blk_arr = &mj["content"];
    if (blk_arr) {
      m.has_content_blocks = true;
      for (const auto& bj : *blk_arr) {
        DeepSeekContentBlock b;
        b.type = bj.value("type", std::string{});
        if (bj.contains("text") && bj["text"].is_string()) b.text = bj["text"].get<std::string>();
        if (bj.contains("tool_use_id")) b.tool_use_id = bj.value("tool_use_id", std::string{});
        if (bj.contains("content")) b.content_json = bj["content"];
        if (b.type == "image_url" && bj.contains("image_url")) {
          if (bj["image_url"].is_string()) b.image_url = bj["image_url"].get<std::string>();
          else if (bj["image_url"].is_object()) b.image_url = bj["image_url"].value("url", std::string{});
        } else if (b.type == "image") {
          if (bj.contains("url") && bj["url"].is_string()) b.image_url = bj["url"].get<std::string>();
          else if (bj.contains("data") && bj["data"].is_string()) b.image_url = bj["data"].get<std::string>();
          else if (bj.contains("source") && bj["source"].is_string()) b.image_url = bj["source"].get<std::string>();
          else if (bj.contains("source") && bj["source"].is_object()) b.image_url = "[source]";
        }
        m.content_blocks.push_back(std::move(b));
      }
    }
    if (mj.contains("reasoning_content") && mj["reasoning_content"].is_string()) {
      m.reasoning_content = mj["reasoning_content"].get<std::string>();
    }
    if (mj.contains("tools") && mj["tools"].is_array()) {
      m.has_tools = true;
      m.tools = mj["tools"];
    }
    if (mj.contains("response_format") && !mj["response_format"].is_null()) {
      m.has_response_format = true;
      m.response_format = mj["response_format"];
    }
    if (mj.contains("tool_call_id") && mj["tool_call_id"].is_string()) {
      m.tool_call_id = mj["tool_call_id"].get<std::string>();
    }
    if (mj.contains("task") && mj["task"].is_string()) m.task = mj["task"].get<std::string>();
    m.wo_eos = mj.value("wo_eos", false);
    if (mj.contains("tool_calls") && mj["tool_calls"].is_array()) {
      for (const auto& tcj : mj["tool_calls"]) {
        DsmlToolCall tc;
        tc.id = tcj.value("id", std::string{});
        const auto& fn = tcj["function"];
        tc.name = fn.value("name", std::string{});
        if (tcj.contains("namespace") && tcj["namespace"].is_string()) tc.ns = tcj["namespace"].get<std::string>();
        else if (fn.contains("namespace") && fn["namespace"].is_string()) tc.ns = fn["namespace"].get<std::string>();
        if (fn.contains("arguments")) {
          tc.arguments_json = fn["arguments"].is_string()
                                  ? fn["arguments"].get<std::string>()
                                  : to_json_py(fn["arguments"]);
        }
        m.tool_calls.push_back(std::move(tc));
      }
    }
    return m;
  };

  std::vector<DeepSeekMessage> msgs;
  msgs.reserve(msgs_json.size());
  for (const auto& mj : msgs_json) msgs.push_back(parse_msg(mj));
  if (tools_top.is_array() && !tools_top.empty()) {
    if (msgs.empty()) return fail(err, "Case with tools must contain at least one message");
    msgs[0].has_tools = true;
    msgs[0].tools = std::move(tools_top);
  }
  return encode_messages(msgs, opts, out_prompt, err);
}

bool parse_completion_text(const std::string& text,
                           ThinkingMode mode,
                           ParsedAssistantMessage* out,
                           std::string* err) {
  if (!out) return fail(err, "parse_completion_text: null output");
  ParsedAssistantMessage res;
  const std::string tc_start = std::string("\n\n<") + kDsmlToken + kToolCallsBlockName;

  size_t idx = 0;
  std::string stop;
  if (mode == ThinkingMode::Thinking) {
    read_until_stop(idx, text, {kThinkEnd, tc_start}, &idx, &res.reasoning_content, &stop);
    if (stop != kThinkEnd) return fail(err, "Invalid thinking completion: missing </think>");
  }

  read_until_stop(idx, text, {kEosToken, tc_start}, &idx, &res.content, &stop);
  bool has_tc = (stop == tc_start);
  if (!has_tc && stop != kEosToken) {
    return fail(err, "Invalid completion: missing EOS token");
  }

  if (has_tc) {
    if (!parse_tool_calls_block(idx, text, &idx, &stop, &res.tool_calls, err)) return false;
    std::string trailing;
    read_until_stop(idx, text, {kEosToken}, &idx, &trailing, &stop);
    if (!trailing.empty()) return fail(err, "Unexpected trailing content after DSML tool calls");
  }

  if (idx != text.size() || (!stop.empty() && stop != kEosToken)) {
    return fail(err, "Unexpected content after completion EOS");
  }

  for (const char* sp : {kBosToken, kEosToken, kThinkStart, kThinkEnd, kDsmlToken}) {
    if (res.content.find(sp) != std::string::npos ||
        res.reasoning_content.find(sp) != std::string::npos) {
      return fail(err, std::string("Unexpected special token in parsed text: ") + sp);
    }
  }

  *out = std::move(res);
  return true;
}

void DeepSeekStreamParser::reset(ThinkingMode mode) {
  mode_ = mode;
  stage_ = (mode == ThinkingMode::Thinking) ? Stage::Reasoning : Stage::Content;
  buffer_.clear();
}

size_t DeepSeekStreamParser::longest_suffix_prefix_match(const std::string& buf,
                                                         const std::string& needle) {
  const size_t max_k = std::min(buf.size(), needle.size() - 1);
  for (size_t k = max_k; k > 0; --k) {
    if (buf.compare(buf.size() - k, k, needle, 0, k) == 0) return k;
  }
  return 0;
}

bool DeepSeekStreamParser::process_buffer(bool final_flush,
                                          DeepSeekStreamDelta* out_delta,
                                          std::string* err) {
  const std::string tc_start = std::string("\n\n<") + kDsmlToken + kToolCallsBlockName;
  const std::string tc_end = std::string("</") + kDsmlToken + kToolCallsBlockName + ">";

  while (stage_ != Stage::Done) {
    if (stage_ == Stage::Reasoning) {
      size_t p = buffer_.find(kThinkEnd);
      if (p != std::string::npos) {
        out_delta->reasoning_delta.append(buffer_, 0, p);
        buffer_.erase(0, p + std::string(kThinkEnd).size());
        stage_ = Stage::Content;
        continue;
      }
      if (final_flush) return fail(err, "Stream ended in Thinking mode without </think>");
      size_t hold = longest_suffix_prefix_match(buffer_, kThinkEnd);
      if (buffer_.size() > hold) {
        out_delta->reasoning_delta.append(buffer_, 0, buffer_.size() - hold);
        buffer_.erase(0, buffer_.size() - hold);
      }
      break;
    }

    if (stage_ == Stage::Content) {
      size_t p_eos = buffer_.find(kEosToken);
      size_t p_tc = buffer_.find(tc_start);
      if (p_eos != std::string::npos && (p_tc == std::string::npos || p_eos < p_tc)) {
        out_delta->content_delta.append(buffer_, 0, p_eos);
        buffer_.erase(0, p_eos + std::string(kEosToken).size());
        stage_ = Stage::Done;
        out_delta->finished = true;
        break;
      }
      if (p_tc != std::string::npos) {
        out_delta->content_delta.append(buffer_, 0, p_tc);
        buffer_.erase(0, p_tc + tc_start.size());
        stage_ = Stage::ToolCalls;
        continue;
      }
      if (final_flush) {
        out_delta->content_delta.append(buffer_);
        buffer_.clear();
        stage_ = Stage::Done;
        out_delta->finished = true;
        break;
      }
      size_t hold = std::max(longest_suffix_prefix_match(buffer_, kEosToken),
                             longest_suffix_prefix_match(buffer_, tc_start));
      if (buffer_.size() > hold) {
        out_delta->content_delta.append(buffer_, 0, buffer_.size() - hold);
        buffer_.erase(0, buffer_.size() - hold);
      }
      break;
    }

    if (stage_ == Stage::ToolCalls) {
      size_t p_end = buffer_.find(tc_end);
      if (p_end != std::string::npos) {
        size_t next_idx = 0;
        std::string stop;
        std::vector<DsmlToolCall> parsed;
        if (!parse_tool_calls_block(0, buffer_.substr(0, p_end + tc_end.size()),
                                    &next_idx, &stop, &parsed, err)) {
          return false;
        }
        out_delta->tool_calls.insert(out_delta->tool_calls.end(), parsed.begin(), parsed.end());
        buffer_.erase(0, p_end + tc_end.size());
        // Consume optional trailing EOS if already buffered.
        if (buffer_.find(kEosToken) == 0) {
          buffer_.erase(0, std::string(kEosToken).size());
          stage_ = Stage::Done;
          out_delta->finished = true;
        } else {
          stage_ = Stage::Content;
        }
        continue;
      }
      if (final_flush) return fail(err, "Incomplete DSML tool_calls block at stream end");
      break;
    }
  }
  return true;
}

bool DeepSeekStreamParser::feed_delta(const std::string& chunk,
                                      DeepSeekStreamDelta* out_delta,
                                      std::string* err) {
  if (!out_delta) return fail(err, "DeepSeekStreamParser::feed_delta: null output");
  *out_delta = DeepSeekStreamDelta{};
  buffer_.append(chunk);
  return process_buffer(false, out_delta, err);
}

bool DeepSeekStreamParser::finish(DeepSeekStreamDelta* out_delta, std::string* err) {
  if (!out_delta) return fail(err, "DeepSeekStreamParser::finish: null output");
  *out_delta = DeepSeekStreamDelta{};
  return process_buffer(true, out_delta, err);
}

}  // namespace ingine::model::deepseek
