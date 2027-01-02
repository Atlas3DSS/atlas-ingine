// Channel-scoped reasoning stop tokens adapted from satellitedown/cinference @ 01603a61 (Apache-2.0)
// and fail-closed forbid_thinking adapted from satellitedown/inkling-2-mini-abliterated-ingine @ 88ef6959 (Apache-2.0).
// See NOTICE.
#include "text/chat.h"

#include "ingine/prefix_cache.h"
#include "model/deepseek/chat_format.h"
#include "glm5/glm5_chat.h"
#include "text/jinja.h"
#include "text/pyjson.h"
#include "text/unicode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace ingine::text {

using Json = nlohmann::ordered_json;
namespace uni = unicode;

namespace detail {
// Recent rendered prompts (text, ids, added-token boundaries) for incremental tokenisation: consecutive requests
// of a conversation share a long prefix of rendered text, and only the text after the last added token in that
// prefix needs encoding. Shared by request threads.
struct RenderCache {
  struct Entry {
    std::string text;
    std::vector<int32_t> ids;
    std::vector<TokenBoundary> boundaries;
  };
  static constexpr std::size_t kEntries = 4;  // concurrent conversations kept
  std::mutex mu;
  std::deque<std::shared_ptr<const Entry>> entries;  // most recent first
};

struct VocabIndexCache {
  std::once_flag once;
  std::shared_ptr<const VocabByteIndex> index;
};

struct FormatData {
  ChatFormatKind kind = ChatFormatKind::Inkling2;
  Tokenizer tokenizer;
  JinjaTemplate chat_template;
  int32_t message_model = -1, message_user = -1, message_system = -1, message_tool = -1;
  int32_t content_text = -1, content_thinking = -1, content_invoke_tool_json = -1, end_message = -1, end_sampling = -1,
          endoftext = -1;
  int32_t im_start = -1, im_end = -1, think = -1, end_think = -1, tool_call = -1, end_tool_call = -1;
  int32_t newline_id = -1, double_newline_id = -1;
  int32_t ds_bos = -1, ds_system = -1, ds_user = -1, ds_assistant = -1;
  int32_t glm5_assistant = -1;
  int32_t muse_bos = -1, muse_start = -1, muse_message = -1, muse_eom = -1, muse_eot = -1;
  std::unordered_set<int32_t> stop_ids;
  std::unordered_map<int32_t, int> content_kind;  // tag id -> StreamParser kind (1 thinking, 2 text, 3 tool json)
  std::unique_ptr<RenderCache> cache = std::make_unique<RenderCache>();
  std::unique_ptr<VocabIndexCache> vocab_cache = std::make_unique<VocabIndexCache>();
  std::shared_ptr<ingine::glm5::Glm5ChatFormat> glm5;
};
}  // namespace detail

namespace {

constexpr std::string_view kReplacementChar = "\xEF\xBF\xBD";

int32_t require_id(const Tokenizer& tok, std::string_view name) {
  const auto id = tok.token_id(name);
  if (!id) throw std::invalid_argument("tokenizer.json lacks " + std::string(name));
  return *id;
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

const Json* get(const Json& object, const char* key) {
  if (!object.is_object()) return nullptr;
  const auto it = object.find(key);
  return it == object.end() ? nullptr : &*it;
}

bool is_none(const Json* v) { return v == nullptr || v->is_null(); }

constexpr std::size_t kMaxToolArgumentsJsonDepth = 64u;

// O(n) iterative pre-validation on tool_calls[].function.arguments JSON strings:
// bounds nesting depth <= 64 (zero stack overflow / recursion DoS).
void validate_tool_args_json_depth_iterative(std::string_view sv, const std::string& fname) {
  std::size_t depth = 0u;
  bool in_str = false;
  bool esc = false;
  for (std::size_t i = 0u; i < sv.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(sv[i]);
    if (in_str) {
      if (esc) {
        esc = false;
      } else if (c == '\\') {
        esc = true;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') {
      in_str = true;
      continue;
    }
    if (c == '{' || c == '[') {
      ++depth;
      if (depth > kMaxToolArgumentsJsonDepth) {
        throw ChatError("tool call arguments for " + py::str_repr(fname) +
                        " exceed maximum JSON nesting depth (" + std::to_string(kMaxToolArgumentsJsonDepth) + ")");
      }
      continue;
    }
    if (c == '}' || c == ']') {
      if (depth > 0u) --depth;
      continue;
    }
  }
}

Json normalize_tool_call(const Json& tc) {
  const Json* function = get(tc, "function");
  if (!tc.is_object() || function == nullptr || !function->is_object()) {
    throw ChatError("tool_calls entries must be objects with a 'function' object");
  }
  Json fn = *function;
  const Json* name = get(fn, "name");
  if (name == nullptr || !name->is_string()) throw ChatError("tool call function name must be a string");
  const std::string& fname = name->get_ref<const std::string&>();
  const Json* arguments = get(fn, "arguments");
  Json args;
  if (is_none(arguments) || (arguments->is_string() && arguments->get_ref<const std::string&>().empty())) {
    args = Json::object();
  } else if (arguments->is_string()) {
    const std::string& raw_args = arguments->get_ref<const std::string&>();
    validate_tool_args_json_depth_iterative(raw_args, fname);
    try {
      args = py::json_loads(raw_args);
    } catch (const py::JsonDecodeError& e) {
      throw ChatError("tool call arguments for " + py::str_repr(fname) + " are not valid JSON: " + e.what());
    } catch (const std::exception& e) {
      throw ChatError("tool call arguments for " + py::str_repr(fname) + " failed strict JSON parsing: " + e.what());
    }
  } else {
    args = *arguments;
  }
  if (!args.is_object()) throw ChatError("tool call arguments for " + py::str_repr(fname) + " must be a JSON object");
  fn["arguments"] = std::move(args);
  Json out = tc;
  out["function"] = std::move(fn);
  return out;
}

// Re-matching chat._TOOL_PREFIX: \s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"args"\s*:\s* (re.S, Python \s).
struct PrefixMatch {
  std::string name_literal;
  std::size_t end = 0;
};

std::optional<PrefixMatch> match_tool_prefix(std::string_view s) {
  std::size_t pos = 0;
  const auto skip_ws = [&] {
    while (pos < s.size()) {
      const auto cp = uni::utf8_codepoint_at(s, pos, "tool call");
      if (!uni::is_py_space(cp.value)) break;
      pos += cp.length;
    }
  };
  const auto literal = [&](std::string_view lit) {
    if (s.compare(pos, lit.size(), lit) != 0 || pos + lit.size() > s.size()) return false;
    pos += lit.size();
    return true;
  };
  skip_ws();
  if (!literal("{")) return std::nullopt;
  skip_ws();
  if (!literal("\"name\"")) return std::nullopt;
  skip_ws();
  if (!literal(":")) return std::nullopt;
  skip_ws();
  const std::size_t start = pos;
  if (!literal("\"")) return std::nullopt;
  while (true) {
    if (pos >= s.size()) return std::nullopt;
    if (s[pos] == '"') break;
    if (s[pos] == '\\') {
      if (pos + 1 >= s.size()) return std::nullopt;
      pos += 1 + uni::utf8_codepoint_at(s, pos + 1, "tool call").length;
    } else {
      pos += uni::utf8_codepoint_at(s, pos, "tool call").length;
    }
  }
  ++pos;
  PrefixMatch m;
  m.name_literal = std::string(s.substr(start, pos - start));
  skip_ws();
  if (!literal(",")) return std::nullopt;
  skip_ws();
  if (!literal("\"args\"")) return std::nullopt;
  skip_ws();
  if (!literal(":")) return std::nullopt;
  skip_ws();
  m.end = pos;
  return m;
}

// chat._args_candidate: drop trailing blanks and the outer `}`.
std::string args_candidate(std::string_view tail) {
  tail = uni::py_rstrip(tail);
  if (!tail.empty() && tail.back() == '}') tail.remove_suffix(1);
  return std::string(tail);
}

std::string random_call_id() {
  thread_local std::mt19937_64 rng{std::random_device{}() ^ (static_cast<std::uint64_t>(std::random_device{}()) << 32)};
  static constexpr char kHex[] = "0123456789abcdef";
  std::string id = "call_";
  for (int i = 0; i < 24; ++i) id.push_back(kHex[rng() & 15]);
  return id;
}

// Length of the common prefix of a and b (memcmp in blocks, then bytewise in the differing block).
std::size_t common_prefix(std::string_view a, std::string_view b) {
  const std::size_t n = std::min(a.size(), b.size());
  constexpr std::size_t kBlock = 4096;
  std::size_t i = 0;
  while (i + kBlock <= n && std::memcmp(a.data() + i, b.data() + i, kBlock) == 0) i += kBlock;
  while (i < n && a[i] == b[i]) ++i;
  return i;
}

// tokenizer.encode(text, true), reusing the ids of a cached render that shares a prefix with text: the ids up to
// the last added token whose end b satisfies b + max_added - 1 <= p (p = common prefix length) are exact, because
// every added-token match starting before b reads only bytes before p, and BPE never crosses an added token.
std::vector<int32_t> encode_prompt(const detail::FormatData& fmt, const std::string& text, RenderStats& stats) {
  detail::RenderCache& cache = *fmt.cache;
  std::deque<std::shared_ptr<const detail::RenderCache::Entry>> entries;
  {
    std::lock_guard lock(cache.mu);
    entries = cache.entries;
  }
  std::shared_ptr<const detail::RenderCache::Entry> base;
  std::size_t common = 0;
  for (const auto& e : entries) {
    const std::size_t p = common_prefix(e->text, text);
    if (p > common || !base) base = e, common = p;
  }

  auto entry = std::make_shared<detail::RenderCache::Entry>();
  entry->text = text;
  if (base && common == text.size() && base->text.size() == text.size()) {
    entry->ids = base->ids;
    entry->boundaries = base->boundaries;
    stats.exact_hit = true;
    stats.cache_hit = true;
    stats.reused_text_tokens = int(entry->ids.size());
    stats.encoded_text_tokens = 0;
  } else {
    std::size_t byte = 0, tokens = 0, kept = 0;
    if (base) {
      const std::size_t reach = fmt.tokenizer.max_added_token_bytes();
      for (const TokenBoundary& b : base->boundaries) {
        if (b.byte + reach > common + 1) break;
        byte = b.byte, tokens = b.tokens, ++kept;
      }
    }
    entry->ids.reserve(tokens + (text.size() - byte) / 3 + 1);
    if (base) {
      entry->ids.assign(base->ids.begin(), base->ids.begin() + static_cast<std::ptrdiff_t>(tokens));
      entry->boundaries.assign(base->boundaries.begin(), base->boundaries.begin() + static_cast<std::ptrdiff_t>(kept));
    }
    fmt.tokenizer.encode_special(std::string_view(text).substr(byte), entry->ids, &entry->boundaries, byte);
    stats.exact_hit = false;
    stats.cache_hit = tokens > 0;
    stats.reused_text_tokens = int(tokens);
    stats.encoded_text_tokens = int(entry->ids.size() - tokens);
  }
  std::vector<int32_t> ids = entry->ids;
  {
    std::lock_guard lock(cache.mu);
    // A render extending most of the one it reused supersedes it (the conversation moved on); other
    // conversations keep their entries.
    if (base && common >= base->text.size() - base->text.size() / 10) {
      cache.entries.erase(std::remove(cache.entries.begin(), cache.entries.end(), base), cache.entries.end());
    }
    cache.entries.push_front(std::move(entry));
    while (cache.entries.size() > detail::RenderCache::kEntries) cache.entries.pop_back();
  }
  return ids;
}

}  // namespace

// ---- request normalisation ------------------------------------------------------------------------------------

Json normalize_effort(const Json& effort) {
  if (effort.is_null()) return effort;
  if (effort.is_boolean()) throw ChatError("invalid reasoning_effort: " + py::repr(effort), "reasoning_effort");
  Json value = effort;
  if (effort.is_string()) {
    const std::string key = uni::py_lower(uni::py_strip(effort.get_ref<const std::string&>()));
    for (const std::string_view level : EFFORT_LEVELS) {
      if (key == level) return Json(key);
    }
    const auto parsed = py::parse_float(key);
    if (!parsed) {
      throw ChatError("invalid reasoning_effort " + py::repr(effort) +
                          ": expected one of none, minimal, low, medium, high, xhigh, max or a number in [0, 0.99]",
                      "reasoning_effort");
    }
    value = Json(*parsed);
  }
  if (!value.is_number() || !(value.get<double>() >= 0.0 && value.get<double>() <= 0.99)) {
    throw ChatError("reasoning_effort must be in [0.0, 0.99], got " + py::repr(value), "reasoning_effort");
  }
  return Json(value.get<double>());
}

Json normalize_messages(const Json& messages) {
  if (!messages.is_array() || messages.empty()) throw ChatError("'messages' must be a non-empty list");
  Json out = Json::array();
  for (const Json& message : messages) {
    const Json* role = get(message, "role");
    if (!message.is_object() || role == nullptr || !role->is_string()) {
      throw ChatError("each message must be an object with a string 'role'");
    }
    Json m = message;
    if (m["role"] == "developer") m["role"] = "system";
    const std::string r = m["role"].get<std::string>();
    if (r != "system" && r != "user" && r != "assistant" && r != "tool") {
      throw ChatError("unsupported message role " + py::str_repr(r));
    }
    const Json* content = get(m, "content");
    if (is_none(content)) {
      m.erase("content");
    } else if (content->is_array()) {
      for (const Json& part : *content) {
        if (part.is_object()) {
          const Json* type = get(part, "type");
          // image parts reach the template, which renders the image placeholder (user and tool messages)
          if (!is_none(type) && !(*type == "text" || *type == "input_text" || *type == "image_url" ||
                                  *type == "input_image" || *type == "image")) {
            throw ChatError("unsupported content part type " + py::repr(*type) + " (text and images only)");
          }
        }
        if (!part.is_string() && !part.is_object()) throw ChatError("content parts must be strings or objects");
      }
    } else if (!content->is_string()) {
      throw ChatError("message content must be a string, a list of parts, or null");
    }
    if (r == "assistant") {
      const Json* rc = get(m, "reasoning_content");
      const Json* reasoning = get(m, "reasoning");
      if (!(rc != nullptr && py::truthy(*rc)) && reasoning != nullptr && reasoning->is_string()) {
        Json copy = *reasoning;
        m["reasoning_content"] = std::move(copy);
      }
      m.erase("reasoning");
      const Json* calls = get(m, "tool_calls");
      if (calls != nullptr && py::truthy(*calls)) {
        if (!calls->is_array()) throw ChatError("'tool_calls' must be a list");
        Json normalized = Json::array();
        for (const Json& tc : *calls) normalized.push_back(normalize_tool_call(tc));
        m["tool_calls"] = std::move(normalized);
      } else {
        m.erase("tool_calls");
      }
    }
    out.push_back(std::move(m));
  }
  return out;
}

std::vector<Delta> merge_deltas(const std::vector<Delta>& deltas) {
  std::vector<Delta> out;
  for (const Delta& d : deltas) {
    if (!out.empty()) {
      Delta& last = out.back();
      if (!d.reasoning_content.empty() && !last.reasoning_content.empty()) {
        last.reasoning_content += d.reasoning_content;
        continue;
      }
      if (!d.content.empty() && !last.content.empty()) {
        last.content += d.content;
        continue;
      }
      if (d.tool_call && last.tool_call && !d.tool_call->id && d.tool_call->index == last.tool_call->index) {
        last.tool_call->arguments += d.tool_call->arguments;
        continue;
      }
    }
    out.push_back(d);
  }
  return out;
}

// ---- ChatFormat -----------------------------------------------------------------------------------------------

ChatFormat ChatFormat::load(const std::filesystem::path& model_dir, const std::filesystem::path& tokenizer_override) {
  std::filesystem::path tok_path = tokenizer_override;
  if (tok_path.empty()) {
    const auto direct = model_dir / "tokenizer.json";
    const auto compat = model_dir / "tokenizer-compat" / "tokenizer.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(direct, ec)) {
      tok_path = direct;
    } else if (std::filesystem::is_regular_file(compat, ec)) {
      tok_path = compat;
    } else if (std::filesystem::is_regular_file(model_dir, ec) && model_dir.extension() == ".gguf" &&
               std::filesystem::is_regular_file(model_dir.parent_path() / "tokenizer.json", ec)) {
      tok_path = model_dir.parent_path() / "tokenizer.json";
    } else if (std::filesystem::is_regular_file(model_dir.parent_path() / "tokenizer.json", ec)) {
      tok_path = model_dir.parent_path() / "tokenizer.json";
    } else {
      tok_path = direct;
    }
  }
  Tokenizer loaded_tok = Tokenizer::load_file(tok_path);
  std::filesystem::path tmpl_path = model_dir / "chat_template.jinja";
  {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(tmpl_path, ec)) {
      const auto compat_tmpl = model_dir / "tokenizer-compat" / "chat_template.jinja";
      if (std::filesystem::is_regular_file(compat_tmpl, ec)) tmpl_path = compat_tmpl;
    }
  }
  const bool is_gemma_bpe = (loaded_tok.split_mode() == Tokenizer::SplitMode::GemmaBpe);
  const bool is_deepseek = loaded_tok.token_id("<｜begin▁of▁sentence｜>").has_value() &&
                           loaded_tok.token_id("<｜end▁of▁sentence｜>").has_value() &&
                           loaded_tok.token_id("<｜User｜>").has_value() &&
                           loaded_tok.token_id("<｜Assistant｜>").has_value() &&
                           loaded_tok.token_id("<think>").has_value() &&
                           loaded_tok.token_id("</think>").has_value();
  const bool is_glm5 = (loaded_tok.split_mode() == Tokenizer::SplitMode::ChatGlm4) &&
                       loaded_tok.token_id("<|user|>").has_value() &&
                       loaded_tok.token_id("<|observation|>").has_value() &&
                       loaded_tok.token_id("<think>").has_value() &&
                       loaded_tok.token_id("</think>").has_value();
  const bool is_muse_glimmer = loaded_tok.token_id("<|start|>").has_value() &&
                               loaded_tok.token_id("<|message|>").has_value() &&
                               loaded_tok.token_id("<|eom|>").has_value() &&
                               loaded_tok.token_id("<|eot|>").has_value() &&
                               loaded_tok.token_id("<|end_of_text|>").has_value();
  // Muse-Glimmer uses native Harmony/ATEM rendering (chat_template.jinja uses Jinja2 `is not sameas false` which minja rejects).
  const std::string tmpl_src =
      (is_muse_glimmer || ((is_gemma_bpe || is_deepseek || is_glm5) && !std::filesystem::is_regular_file(tmpl_path)))
          ? std::string{}
          : read_file(tmpl_path);
  auto data = std::make_shared<detail::FormatData>(
      detail::FormatData{ChatFormatKind::Inkling2, std::move(loaded_tok), JinjaTemplate(tmpl_src)});
  const Tokenizer& tok = data->tokenizer;
  if (is_deepseek) {
    data->kind = ChatFormatKind::DeepSeekV4;
    data->ds_bos = require_id(tok, "<｜begin▁of▁sentence｜>");
    data->endoftext = require_id(tok, "<｜end▁of▁sentence｜>");
    data->ds_system = tok.token_id("<｜System｜>").value_or(-1);
    data->ds_user = require_id(tok, "<｜User｜>");
    data->ds_assistant = require_id(tok, "<｜Assistant｜>");
    data->think = require_id(tok, "<think>");
    data->end_think = require_id(tok, "</think>");
    data->content_thinking = data->think;
    data->stop_ids = {data->endoftext};
  } else if (is_glm5) {
    data->kind = ChatFormatKind::Glm5;
    auto glm5_fmt = std::make_shared<ingine::glm5::Glm5ChatFormat>(
        ingine::glm5::Glm5ChatFormat::load_with_loaded_tokenizer(model_dir, tok));
    data->think = require_id(tok, "<think>");
    data->end_think = require_id(tok, "</think>");
    data->content_thinking = data->think;
    data->glm5_assistant = tok.token_id("<|assistant|>").value_or(-1);
    if (const auto eos = tok.token_id(ENDOFTEXT)) data->endoftext = *eos;
    for (int32_t sid : glm5_fmt->stop_ids()) data->stop_ids.insert(sid);
    data->glm5 = std::move(glm5_fmt);
  } else if (tok.token_id(MESSAGE_MODEL).has_value()) {
    data->kind = ChatFormatKind::Inkling2;
    data->message_model = require_id(tok, MESSAGE_MODEL);
    data->message_user = require_id(tok, MESSAGE_USER);
    data->message_system = require_id(tok, MESSAGE_SYSTEM);
    data->message_tool = require_id(tok, MESSAGE_TOOL);
    data->content_text = require_id(tok, CONTENT_TEXT);
    data->content_thinking = require_id(tok, CONTENT_THINKING);
    data->content_invoke_tool_json = require_id(tok, CONTENT_INVOKE_TOOL_JSON);
    data->end_message = require_id(tok, END_MESSAGE);
    data->end_sampling = require_id(tok, END_SAMPLING);
    data->endoftext = require_id(tok, ENDOFTEXT);
    data->stop_ids = {data->end_sampling, data->endoftext, data->message_user, data->message_system,
                      data->message_tool};
    data->content_kind = {{data->content_thinking, 1},
                          {data->content_text, 2},
                          {require_id(tok, CONTENT_TOOL_ERROR), 2},
                          {require_id(tok, CONTENT_INVOKE_TOOL_TEXT), 2},
                          {data->content_invoke_tool_json, 3}};
  } else if (tok.token_id("<|im_start|>").has_value() && tok.token_id("<|im_end|>").has_value() &&
             tok.token_id(ENDOFTEXT).has_value() && tok.token_id("<think>").has_value() &&
             tok.token_id("</think>").has_value() && tok.token_id("<tool_call>").has_value() &&
             tok.token_id("</tool_call>").has_value()) {
    data->kind = ChatFormatKind::Qwen3_5;
    data->im_start = require_id(tok, "<|im_start|>");
    data->im_end = require_id(tok, "<|im_end|>");
    data->endoftext = require_id(tok, ENDOFTEXT);
    data->think = require_id(tok, "<think>");
    data->end_think = require_id(tok, "</think>");
    data->tool_call = require_id(tok, "<tool_call>");
    data->end_tool_call = require_id(tok, "</tool_call>");
    if (const auto nl = tok.encode("\n", /*special=*/false); nl.size() == 1) data->newline_id = nl[0];
    if (const auto dnl = tok.encode("\n\n", /*special=*/false); dnl.size() == 1) data->double_newline_id = dnl[0];
    data->stop_ids = {data->endoftext, data->im_end};
  } else if (tok.token_id("<|start|>").has_value() && tok.token_id("<|message|>").has_value() &&
             tok.token_id("<|eom|>").has_value() && tok.token_id("<|eot|>").has_value() &&
             tok.token_id("<|end_of_text|>").has_value()) {
    data->kind = ChatFormatKind::MuseGlimmer;
    data->muse_bos = tok.token_id("<|begin_of_text|>").value_or(-1);
    data->muse_start = require_id(tok, "<|start|>");
    data->muse_message = require_id(tok, "<|message|>");
    data->muse_eom = require_id(tok, "<|eom|>");
    data->muse_eot = require_id(tok, "<|eot|>");
    data->endoftext = require_id(tok, "<|end_of_text|>");
    data->stop_ids = {data->endoftext, data->muse_eot};
  } else if (is_gemma_bpe && tok.token_id("<bos>").has_value() && tok.token_id("<eos>").has_value()) {
    data->kind = ChatFormatKind::EmbeddingGemma2;
    data->endoftext = require_id(tok, "<eos>");
    data->stop_ids = {data->endoftext};
  } else {
    throw std::invalid_argument("unsupported chat format in " + model_dir.string());
  }
  return ChatFormat(std::move(data));
}

const Tokenizer& ChatFormat::tokenizer() const { return data_->tokenizer; }

std::shared_ptr<const VocabByteIndex> ChatFormat::vocab_index() const {
  std::call_once(data_->vocab_cache->once, [this] {
    data_->vocab_cache->index = VocabByteIndex::build(data_->tokenizer, stop_ids());
  });
  return data_->vocab_cache->index;
}

std::shared_ptr<model::TokenMasker> ChatFormat::make_json_masker(const JsonFormatSpec& spec,
                                                                  std::span<const int32_t> prefill_ids) const {
  if (spec.mode == JsonFormatMode::None) return nullptr;
  return make_json_fsm(vocab_index(), spec, prefill_ids);
}

ChatFormatKind ChatFormat::kind() const noexcept { return data_->kind; }

void ChatFormat::clear_render_cache() const {
  std::lock_guard lock(data_->cache->mu);
  data_->cache->entries.clear();
}

RenderCacheStats ChatFormat::render_cache_stats() const {
  std::lock_guard lock(data_->cache->mu);
  RenderCacheStats out;
  out.entries = data_->cache->entries.size();
  out.capacity = detail::RenderCache::kEntries;
  for (const auto& e : data_->cache->entries) {
    out.bytes += e->text.capacity();
    out.bytes += e->ids.capacity() * sizeof(int32_t);
    out.bytes += e->boundaries.capacity() * sizeof(TokenBoundary);
  }
  return out;
}

std::vector<int32_t> ChatFormat::stop_ids() const {
  std::vector<int32_t> ids(data_->stop_ids.begin(), data_->stop_ids.end());
  std::sort(ids.begin(), ids.end());
  return ids;
}

model::StopChannelConfig ChatFormat::stop_channel_config() const noexcept {
  if (data_->kind == ChatFormatKind::Qwen3_5) {
    return model::StopChannelConfig{data_->think, data_->end_think, data_->endoftext, data_->im_start};
  }
  if (data_->kind == ChatFormatKind::DeepSeekV4) {
    return model::StopChannelConfig{data_->think, data_->end_think, data_->endoftext, data_->ds_assistant};
  }
  if (data_->kind == ChatFormatKind::Glm5) {
    return model::StopChannelConfig{data_->think, data_->end_think, data_->endoftext, data_->glm5_assistant};
  }
  return model::StopChannelConfig{};
}

std::vector<int32_t> ChatFormat::no_thinking_prefill() const {
  if (data_->kind == ChatFormatKind::Glm5) return {data_->think, data_->end_think};
  if (data_->kind == ChatFormatKind::MuseGlimmer) {
    std::vector<int32_t> ids = data_->tokenizer.encode(" to=user", /*special=*/false);
    ids.push_back(data_->muse_message);
    return ids;
  }
  if (data_->kind != ChatFormatKind::Inkling2) return {};
  return {data_->message_model, data_->content_text};
}

int32_t ChatFormat::content_invoke_tool_json_id() const { return data_->content_invoke_tool_json; }

int32_t ChatFormat::content_thinking_id() const { return data_->content_thinking; }

std::string ChatFormat::decode(std::span<const int32_t> ids) const { return data_->tokenizer.decode_lossy(ids); }

RenderedPrompt ChatFormat::render(const Json& messages, const Json& tools, const ChatOptions& options) const {
  if (data_->kind == ChatFormatKind::EmbeddingGemma2) {
    throw ChatError("embedding_gemma2 is an embeddings-only encoder; use POST /v1/embeddings", "model");
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (data_->kind == ChatFormatKind::Glm5) {
    RenderedPrompt prompt = data_->glm5->render(messages, tools, options);
    prompt.pre_think_prefix_tokens =
        int(ingine::model::find_pre_think_boundary(prompt.ids, data_->think, data_->end_think));
    prompt.stats.render_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return prompt;
  }
  Json msgs = normalize_messages(messages);
  if (!tools.is_null() && !tools.is_array()) throw ChatError("'tools' must be a list", "tools");
  const bool thinking_enabled = py::truthy(options.enable_thinking);
  Json effort;
  if (data_->kind == ChatFormatKind::Inkling2) {
    effort = normalize_effort(options.reasoning_effort);
  } else if (data_->kind == ChatFormatKind::DeepSeekV4) {
    if (!options.reasoning_effort.is_null()) {
      effort = options.reasoning_effort;
    }
  } else if (data_->kind == ChatFormatKind::MuseGlimmer) {
    if (options.reasoning_effort.is_null()) {
      effort = Json("xhigh");
    } else if (options.reasoning_effort.is_string()) {
      const std::string key = uni::py_lower(uni::py_strip(options.reasoning_effort.get_ref<const std::string&>()));
      if (key == "low" || key == "medium" || key == "high" || key == "xhigh") {
        effort = Json(key);
      } else if (key == "none" || key == "minimal") {
        effort = Json("low");
      } else if (key == "max") {
        effort = Json("xhigh");
      } else {
        throw ChatError("invalid reasoning_effort " + py::repr(options.reasoning_effort) +
                            " for muse_glimmer: expected one of low, medium, high, xhigh",
                        "reasoning_effort");
      }
    } else {
      throw ChatError("invalid reasoning_effort: expected one of low, medium, high, xhigh", "reasoning_effort");
    }
  } else if (thinking_enabled && !options.reasoning_effort.is_null()) {
    if (!options.reasoning_effort.is_string()) {
      throw ChatError("invalid reasoning_effort: expected one of xhigh, medium, low", "reasoning_effort");
    }
    const std::string key = uni::py_lower(uni::py_strip(options.reasoning_effort.get_ref<const std::string&>()));
    if (key != "xhigh" && key != "high" && key != "medium" && key != "low") {
      throw ChatError("invalid reasoning_effort " + py::repr(options.reasoning_effort) +
                          ": expected one of xhigh, high, medium, low",
                      "reasoning_effort");
    }
    effort = Json(key == "high" ? std::string("xhigh") : key);
  }

  // tokenizer.apply_chat_template(msgs, tools=tools or None, tokenize=False, reasoning_effort=effort, **kwargs)
  Json context = Json::object();
  if (!options.template_kwargs.is_null() && !options.template_kwargs.is_object()) {
    throw ChatError("chat template error: template kwargs must be an object");
  }
  if (options.template_kwargs.is_object()) {
    for (const auto& [key, value] : options.template_kwargs.items()) {
      if (key == "messages" || key == "conversation" || key == "tools" || key == "tokenize" ||
          key == "reasoning_effort" || key == "enable_thinking") {
        throw ChatError("chat template error: got multiple values for keyword argument '" + key + "'");
      }
      if (key == "chat_template" || key == "continue_final_message" || key == "sanitize_control_tokens" ||
          key == "return_assistant_tokens_mask") {
        throw ChatError("chat template error: chat_template_kwargs key '" + key + "' is not supported");
      }
      // apply_chat_template parameters that cannot change a tokenize=False render of this template.
      if (key == "documents" || key == "add_generation_prompt" || key == "padding" || key == "truncation" ||
          key == "max_length" || key == "return_tensors" || key == "return_dict" || key == "tokenizer_kwargs") {
        continue;
      }
      context[key] = value;
    }
  }
  Json tool_schemas = nullptr;
  if (tools.is_array() && !tools.empty()) {
    for (const Json& tool : tools) {
      if (!tool.is_object()) {
        throw ChatError(
            "chat template error: Tools should either be a JSON schema, or a callable function with type hints and "
            "a docstring suitable for auto-conversion to a schema.");
      }
    }
    tool_schemas = tools;
  }
  // transformers: drop None-valued message keys, then alias reasoning fields (reasoning_content, thinking,
  // reasoning: the first non-None one becomes reasoning_content and thinking).
  for (Json& m : msgs) {
    Json cleaned = Json::object();
    for (auto it = m.begin(); it != m.end(); ++it) {
      if (!it->is_null()) cleaned[it.key()] = std::move(*it);
    }
    for (const char* key : {"reasoning_content", "thinking", "reasoning"}) {
      if (const Json* r = get(cleaned, key)) {
        Json reasoning = *r;
        if (!cleaned.contains("thinking")) {
          Json aliased = Json::object();
          aliased["thinking"] = reasoning;
          for (auto it = cleaned.begin(); it != cleaned.end(); ++it) aliased[it.key()] = std::move(*it);
          cleaned = std::move(aliased);
        }
        cleaned["reasoning_content"] = std::move(reasoning);
        break;
      }
    }
    m = std::move(cleaned);
  }
  context["messages"] = std::move(msgs);
  context["tools"] = std::move(tool_schemas);
  context["documents"] = nullptr;
  if (data_->kind == ChatFormatKind::Qwen3_5) {
    context["add_generation_prompt"] = true;
    context["enable_thinking"] = thinking_enabled;
    if (!effort.is_null()) context["reasoning_effort"] = effort;
  } else if (data_->kind == ChatFormatKind::MuseGlimmer) {
    context["add_generation_prompt"] = true;
    context["bos_token"] = "<|begin_of_text|>";
    context["reasoning_effort"] = effort;
  } else {
    context["add_generation_prompt"] = false;
    context["reasoning_effort"] = effort;
  }

  RenderedPrompt prompt;
  if (data_->kind == ChatFormatKind::DeepSeekV4) {
    Json ds_case = Json::object();
    ds_case["messages"] = context["messages"];
    if (!context["tools"].is_null()) {
      ds_case["tools"] = context["tools"];
      auto& ds_msgs = ds_case["messages"];
      if (ds_msgs.is_array() && !ds_msgs.empty() && ds_msgs[0].is_object() &&
          ds_msgs[0].value("role", std::string{}) != "system") {
        Json with_sys = Json::array();
        with_sys.push_back(Json{{"role", "system"}, {"content", ""}});
        for (auto& m : ds_msgs) with_sys.push_back(std::move(m));
        ds_msgs = std::move(with_sys);
      }
    }
    ds_case["thinking_mode"] = thinking_enabled ? "thinking" : "chat";
    if (thinking_enabled && !effort.is_null()) {
      if (effort.is_string()) {
        const std::string low = uni::py_lower(uni::py_strip(effort.get_ref<const std::string&>()));
        if (low == "none" || low == "minimal" || low == "low") ds_case["reasoning_effort"] = "low";
        else if (low == "medium" || low == "high") ds_case["reasoning_effort"] = "high";
        else if (low == "xhigh" || low == "max") ds_case["reasoning_effort"] = "max";
        else throw ChatError("invalid reasoning_effort " + py::repr(effort) + " for deepseek_v4", "reasoning_effort");
      } else {
        ds_case["reasoning_effort"] = effort;
      }
    }
    ingine::model::deepseek::EncodeOptions ds_opts;
    std::string ds_err;
    if (!ingine::model::deepseek::encode_openai_case_json(ds_case, ds_opts, &prompt.text, &ds_err)) {
      throw ChatError("deepseek chat render error: " + ds_err);
    }
    if (thinking_enabled) prompt.prefill_ids = {data_->think};
  } else if (data_->kind == ChatFormatKind::MuseGlimmer) {
    // Native Muse-Glimmer Harmony + ATEM renderer (matches official chat_template.jinja without minja).
    auto esc_muse = [](std::string_view in) {
      std::string out;
      out.reserve(in.size());
      for (std::size_t i = 0; i < in.size();) {
        if (in.substr(i).starts_with("<|")) {
          out += "< |";
          i += 2;
        } else {
          out.push_back(in[i++]);
        }
      }
      return out;
    };
    auto render_content = [&](const Json& content) {
      if (content.is_string()) return esc_muse(content.get_ref<const std::string&>());
      if (!content.is_array()) return std::string{};
      std::string out;
      for (const auto& part : content) {
        if (!part.is_object()) continue;
        const std::string ptype = part.value("type", std::string{});
        if (ptype == "image" || ptype == "input_image" || ptype == "image_url") {
          out += "<|patch|>";
        } else if (ptype == "video" || ptype == "input_video" || ptype == "video_url") {
          out += "<|video|>";
        } else if (part.contains("text") && part["text"].is_string()) {
          out += esc_muse(part["text"].get_ref<const std::string&>());
        }
      }
      return out;
    };
    std::string out;
    if (data_->muse_bos >= 0) out += "<|begin_of_text|>";
    const Json& norm_msgs = context["messages"];
    for (std::size_t mi = 0; mi < norm_msgs.size(); ++mi) {
      const auto& msg = norm_msgs[mi];
      const std::string role = msg.value("role", std::string{"user"});
      if (role == "system" || role == "developer") {
        out += "<|start|>" + role + "<|message|>" + render_content(msg.value("content", Json{})) + "<|eot|>";
      } else if (role == "user") {
        out += "<|start|>user<|message|>" + render_content(msg.value("content", Json{})) + "<|eot|>";
      } else if (role == "tool") {
        const std::string tname = msg.value("name", msg.value("tool_call_id", std::string{"tool"}));
        out += "<|start|>tool " + esc_muse(tname) + "<|message|><tool_output name=\"" + esc_muse(tname) + "\">\n" +
               render_content(msg.value("content", Json{})) + "\n</tool_output><|eot|>";
      } else if (role == "assistant") {
        if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string() &&
            !msg["reasoning_content"].get_ref<const std::string&>().empty()) {
          out += "<|start|>assistant to=self<|message|>" +
                 esc_muse(msg["reasoning_content"].get_ref<const std::string&>()) + "<|eom|>";
        }
        const std::string body = render_content(msg.value("content", Json{}));
        if (msg.contains("tool_calls") && msg["tool_calls"].is_array() && !msg["tool_calls"].empty()) {
          if (!body.empty()) out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
          for (std::size_t ti = 0; ti < msg["tool_calls"].size(); ++ti) {
            const auto& tc = msg["tool_calls"][ti];
            const auto& fn = tc.value("function", Json::object());
            const std::string fname = fn.value("name", std::string{});
            out += "<|start|>assistant to=" + esc_muse(fname) + "<|message|><atem:function_calls>\n<atem:invoke name=\"" +
                   esc_muse(fname) + "\">\n";
            if (fn.contains("arguments") && fn["arguments"].is_object()) {
              for (auto it = fn["arguments"].begin(); it != fn["arguments"].end(); ++it) {
                out += "<atem:parameter name=\"" + esc_muse(it.key()) + "\">";
                out += it.value().is_string() ? esc_muse(it.value().get_ref<const std::string&>()) : esc_muse(it.value().dump());
                out += "</atem:parameter>\n";
              }
            }
            out += "</atem:invoke>\n</atem:function_calls>";
            out += (ti + 1 == msg["tool_calls"].size()) ? "<|eot|>" : "<|eom|>";
          }
        } else {
          out += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
        }
      }
    }
    if (context.value("add_generation_prompt", true)) {
      if (!thinking_enabled) {
        out += "<|start|>assistant to=user<|message|>";
        prompt.prefill_ids = no_thinking_prefill();
      } else {
        out += "<|start|>assistant";
      }
    }
    prompt.text = std::move(out);
  } else {
    try {
      prompt.text = data_->chat_template.render(context);
    } catch (const TemplateError& e) {
      throw ChatError(std::string("chat template error: ") + e.what());
    }
    if (data_->kind == ChatFormatKind::Inkling2) {
      if (!thinking_enabled) {
        prompt.text += MESSAGE_MODEL;
        prompt.text += CONTENT_TEXT;
        prompt.prefill_ids = no_thinking_prefill();
      }
    } else if (data_->kind == ChatFormatKind::MuseGlimmer) {
      if (!thinking_enabled) {
        prompt.text += " to=user<|message|>";
        prompt.prefill_ids = no_thinking_prefill();
      }
    } else {
      if (thinking_enabled) prompt.prefill_ids = {data_->think};
    }
  }
  prompt.ids = encode_prompt(*data_, prompt.text, prompt.stats);
  // Verified stable root-prefix boundary directly on the actual rendered token IDs:
  // leading <|message_system|> ... <|end_message|> blocks (tool_declare + leading system messages +
  // "Thinking effort level: ..." block emitted before the first non-system turn).
  // Inkling-specific token tags must only be scanned on Inkling2 prompts (Qwen3_5 sets them to -1).
  std::size_t root_end = 0;
  if (data_->kind == ChatFormatKind::Inkling2) {
    std::size_t pos = 0;
    while (pos < prompt.ids.size() && prompt.ids[pos] == data_->message_system) {
      ++pos;
      while (pos < prompt.ids.size() && prompt.ids[pos] != data_->end_message) {
        if (prompt.ids[pos] == data_->message_user || prompt.ids[pos] == data_->message_model ||
            prompt.ids[pos] == data_->message_tool || prompt.ids[pos] == data_->message_system) {
          pos = prompt.ids.size();
          break;
        }
        ++pos;
      }
      if (pos < prompt.ids.size() && prompt.ids[pos] == data_->end_message) {
        ++pos;
        root_end = pos;
      } else {
        break;
      }
    }
  } else if (data_->kind == ChatFormatKind::Qwen3_5 && data_->im_start >= 0 && data_->im_end >= 0) {
    // Scan all consecutive leading <|im_start|>system\n...<|im_end|>\n blocks strictly before the first
    // non-system turn. Qwen4 emits an effort/tools system block followed by the caller system block;
    // Qwen3.5/3.8 emit a single leading system block. Stopping before the first non-system <|im_start|>
    // covers both while never absorbing user turns or mid-conversation system messages.
    std::size_t pos = 0;
    while (pos < prompt.ids.size() && prompt.ids[pos] == data_->im_start) {
      std::size_t end = pos + 1;
      while (end < prompt.ids.size() && prompt.ids[end] != data_->im_end && prompt.ids[end] != data_->im_start) {
        ++end;
      }
      if (end >= prompt.ids.size() || prompt.ids[end] != data_->im_end) break;
      const std::size_t hdr_n = std::min<std::size_t>(7, end - (pos + 1));
      const std::string hdr =
          data_->tokenizer.decode_lossy(std::span<const int32_t>(prompt.ids.data() + pos + 1, hdr_n));
      const bool is_sys = (hdr == "system") || (hdr.rfind("system\n", 0) == 0) || (hdr.rfind("system\r", 0) == 0);
      if (!is_sys) break;
      pos = end + 1;
      while (pos < prompt.ids.size() && prompt.ids[pos] != data_->im_start) ++pos;
      root_end = pos;
    }
  } else if (data_->kind == ChatFormatKind::DeepSeekV4 && data_->ds_system >= 0) {
    std::size_t pos = 0;
    if (pos < prompt.ids.size() && prompt.ids[pos] == data_->ds_bos) ++pos;
    if (pos < prompt.ids.size() && prompt.ids[pos] == data_->ds_system) {
      ++pos;
      while (pos < prompt.ids.size() && prompt.ids[pos] != data_->ds_user &&
             prompt.ids[pos] != data_->ds_assistant) {
        ++pos;
      }
      if (pos < prompt.ids.size() && prompt.ids[pos] == data_->ds_user) {
        root_end = pos;
      }
    }
  } else if (data_->kind == ChatFormatKind::MuseGlimmer && data_->muse_start >= 0 && data_->muse_eot >= 0) {
    std::size_t pos = 0;
    if (pos < prompt.ids.size() && prompt.ids[pos] == data_->muse_bos) ++pos;
    if (pos < prompt.ids.size() && prompt.ids[pos] == data_->muse_start) {
      std::size_t end = pos + 1;
      while (end < prompt.ids.size() && prompt.ids[end] != data_->muse_eot && prompt.ids[end] != data_->muse_start) {
        ++end;
      }
      if (end < prompt.ids.size() && prompt.ids[end] == data_->muse_eot) {
        root_end = end + 1;
      }
    }
  }
  prompt.root_prefix_tokens = int(root_end);
  if (data_->kind == ChatFormatKind::Inkling2) {
    prompt.pre_think_prefix_tokens = int(ingine::model::find_inkling2_pre_think_boundary(
        prompt.ids, data_->message_model, data_->content_thinking));
  } else {
    prompt.pre_think_prefix_tokens = int(ingine::model::find_pre_think_boundary(
        prompt.ids, data_->think, data_->end_think, data_->newline_id, data_->double_newline_id));
  }
  prompt.stats.render_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return prompt;
}

RenderedPrompt ChatFormat::render_system_prefix(std::string_view system_prompt, const ChatOptions& options) const {
  if (data_->kind == ChatFormatKind::EmbeddingGemma2) {
    throw ChatError("embedding_gemma2 is an embeddings-only encoder and does not support warm-start chat prompts",
                    "warm_start_prompt");
  }
  if (system_prompt.find_first_not_of(" \t\r\n") == std::string_view::npos) {
    throw ChatError("warm-start system prompt must contain non-whitespace text", "warm_start_prompt");
  }
  const Json msgs = Json::array(
      {{{"role", "system"}, {"content", std::string(system_prompt)}}, {{"role", "user"}, {"content", ""}}});
  RenderedPrompt full = render(msgs, nullptr, options);

  std::size_t prefix_end = 0;
  if (data_->kind == ChatFormatKind::Inkling2) {
    // Capture strictly the first <|message_system|> ... <|end_message|> block (before the effort block)
    // so Turn-1 requests match regardless of reasoning_effort or enable_thinking.
    if (!full.ids.empty() && full.ids[0] == data_->message_system) {
      std::size_t pos = 1;
      while (pos < full.ids.size() && full.ids[pos] != data_->end_message) ++pos;
      if (pos < full.ids.size() && full.ids[pos] == data_->end_message) {
        prefix_end = pos + 1;
      }
    }
  } else if (data_->kind == ChatFormatKind::Qwen3_5) {
    // Capture all leading <|im_start|>system\n...<|im_end|>\n blocks strictly before the user turn's <|im_start|>.
    if (full.root_prefix_tokens > 0 && static_cast<std::size_t>(full.root_prefix_tokens) < full.ids.size()) {
      prefix_end = static_cast<std::size_t>(full.root_prefix_tokens);
    }
  } else if (data_->kind == ChatFormatKind::DeepSeekV4 && data_->ds_system >= 0) {
    std::size_t pos = 0;
    if (pos < full.ids.size() && full.ids[pos] == data_->ds_bos) ++pos;
    if (pos < full.ids.size() && full.ids[pos] == data_->ds_system) {
      ++pos;
      while (pos < full.ids.size() && full.ids[pos] != data_->ds_user &&
             full.ids[pos] != data_->ds_assistant) {
        ++pos;
      }
      if (pos < full.ids.size() && full.ids[pos] == data_->ds_user) {
        prefix_end = pos;
      }
    }
  } else if (data_->kind == ChatFormatKind::Glm5 || data_->kind == ChatFormatKind::MuseGlimmer) {
    // Capture the leading system block strictly before the first user turn.
    if (full.root_prefix_tokens > 0 && static_cast<std::size_t>(full.root_prefix_tokens) < full.ids.size()) {
      prefix_end = static_cast<std::size_t>(full.root_prefix_tokens);
    }
  }
  if (prefix_end == 0 || prefix_end >= full.ids.size()) {
    throw ChatError("chat template did not emit a reusable leading system prefix", "warm_start_prompt");
  }

  RenderedPrompt out;
  out.ids.assign(full.ids.begin(), full.ids.begin() + static_cast<std::ptrdiff_t>(prefix_end));
  out.text = data_->tokenizer.decode_lossy(out.ids);
  out.stats = full.stats;
  out.root_prefix_tokens = int(out.ids.size());
  return out;
}

StreamParser ChatFormat::parser(std::span<const int32_t> prefill_ids, std::vector<std::string> stop,
                                std::function<std::string()> id_factory, bool forbid_thinking) const {
  StreamParser p(data_, stop, id_factory, /*forbid_thinking=*/false);
  if (data_->kind == ChatFormatKind::Glm5) {
    p.glm5_parser_ = std::make_shared<ingine::glm5::Glm5StreamParser>(
        data_->glm5->parser(prefill_ids, std::move(stop), std::move(id_factory), forbid_thinking));
    p.num_tokens_ = p.glm5_parser_->num_tokens();
    p.finish_reason_ = p.glm5_parser_->finish_reason();
    p.error_ = p.glm5_parser_->error();
    p.saw_stop_token_ = p.glm5_parser_->finished() && !p.error_.has_value();
    return p;
  }
  for (const int32_t t : prefill_ids) p.feed(t);
  p.num_tokens_ = 0;  // count generated tokens only
  p.forbid_thinking_ = forbid_thinking;
  return p;
}

Completion ChatFormat::parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids,
                             std::vector<std::string> stop, std::function<std::string()> id_factory,
                             bool forbid_thinking) const {
  StreamParser p = parser(prefill_ids, std::move(stop), std::move(id_factory), forbid_thinking);
  for (const int32_t t : ids) {
    if (p.finished()) break;
    p.feed(t);
  }
  p.finish();
  return p.result();
}

// ---- StreamParser ---------------------------------------------------------------------------------------------

StreamParser::StreamParser(std::shared_ptr<const detail::FormatData> fmt, std::vector<std::string> stop,
                           std::function<std::string()> id_factory, bool forbid_thinking)
    : fmt_(std::move(fmt)),
      new_id_(id_factory ? std::move(id_factory) : std::function<std::string()>(random_call_id)),
      forbid_thinking_(forbid_thinking) {
  std::size_t longest = 1;
  bool any = false;
  for (auto& s : stop) {
    if (s.empty()) continue;
    const std::size_t n = uni::utf8_length(s);
    longest = any ? std::max(longest, n) : n;
    any = true;
    stop_.push_back(std::move(s));
  }
  hold_len_ = longest - 1;
  if (fmt_->kind == ChatFormatKind::Qwen3_5 || fmt_->kind == ChatFormatKind::DeepSeekV4) {
    state_ = State::Body;
    kind_ = Kind::Text;
  } else if (fmt_->kind == ChatFormatKind::MuseGlimmer) {
    // Prompt ends with `<|start|>assistant`; first generated tokens are header (` to=self` / ` to=user` / ` to=<tool>`).
    state_ = State::Header;
    kind_ = Kind::None;
  }
}

void StreamParser::set_loop_detector(model::LoopDetectorConfig cfg) {
  if (glm5_parser_) {
    glm5_parser_->set_loop_detector(cfg);
    return;
  }
  tool_loop_det_ = model::ExactToolLoopDetector(cfg);
}

void StreamParser::prime_tool_history(std::string_view tool_name, std::string_view args_json,
                                      std::string_view result_text) {
  if (glm5_parser_) {
    glm5_parser_->prime_tool_history(tool_name, args_json, result_text);
    return;
  }
  tool_loop_det_.prime_history(tool_name, args_json, result_text);
}

void StreamParser::set_external_loop_witness(model::LoopWitness witness) {
  if (glm5_parser_) {
    glm5_parser_->set_external_loop_witness(witness);
    loop_witness_ = glm5_parser_->loop_witness();
    if (glm5_parser_->finish_reason() && !finish_reason_) finish_reason_ = glm5_parser_->finish_reason();
    return;
  }
  const std::string fr = witness.finish_reason;
  loop_witness_ = std::move(witness);
  if (!fr.empty() && !finish_reason_) finish_reason_ = fr;
}

int StreamParser::tool_loop_hits() const noexcept {
  if (glm5_parser_) return glm5_parser_->tool_loop_hits();
  return tool_loop_det_.hits();
}

bool StreamParser::check_tool_loop(const ToolCall& tc, std::size_t idx) {
  const auto dec = tool_loop_det_.observe(tc.name, tc.arguments, idx);
  if (!dec.triggered) return false;
  loop_witness_ = dec.witness;
  if (dec.should_stop) {
    finish_reason_ = "tool_loop_detected";
    hold_.clear();
    ds_dsml_hold_.clear();
    state_ = State::Outside;
    kind_ = Kind::None;
    return true;
  }
  return false;
}

Completion StreamParser::result() const {
  if (glm5_parser_) return glm5_parser_->result();
  return Completion{reasoning_, content_, tool_calls_, finish_reason_, matched_stop_sequence_, error_, loop_witness_};
}

std::string StreamParser::decode(std::span<const int32_t> ids) const { return fmt_->tokenizer.decode_lossy(ids); }

std::vector<Delta> StreamParser::feed(int32_t tok) {
  if (glm5_parser_) {
    std::vector<Delta> out = glm5_parser_->feed(tok);
    num_tokens_ = glm5_parser_->num_tokens();
    finish_reason_ = glm5_parser_->finish_reason();
    error_ = glm5_parser_->error();
    stopped_by_string_ = glm5_parser_->stopped_by_string();
    matched_stop_sequence_ = glm5_parser_->stop_sequence();
    loop_witness_ = glm5_parser_->loop_witness();
    saw_stop_token_ = glm5_parser_->finished() && !stopped_by_string_ && !error_.has_value() &&
                      !(finish_reason_ && *finish_reason_ == "tool_loop_detected");
    return out;
  }
  std::vector<Delta> out;
  if (finished()) return out;
  ++num_tokens_;
  const detail::FormatData& fmt = *fmt_;
  // Model-default non-EOS turn stop tokens (such as <|im_end|>) are content-channel markers:
  // inside an open <think>...</think> reasoning trace they must not end the turn early.
  // Hard EOS (<|endoftext|>) remains unconditional everywhere to guard against unclosed <think>.
  const bool in_think_channel =
      (fmt.kind == ChatFormatKind::Qwen3_5 || fmt.kind == ChatFormatKind::DeepSeekV4) &&
      state_ == State::Body && kind_ == Kind::Thinking;
  const bool is_hard_eos = (fmt.endoftext >= 0 && tok == fmt.endoftext);
  if (fmt.stop_ids.contains(tok) && (!in_think_channel || is_hard_eos)) {
    end_body(out);
    saw_stop_token_ = true;
    return out;
  }
  if (fmt.kind == ChatFormatKind::Qwen3_5 || fmt.kind == ChatFormatKind::DeepSeekV4) {
    if (tok == fmt.think) {
      if (forbid_thinking_) {
        end_body(out);
        header_ids_.clear();
        header_.clear();
        error_ = "model entered forbidden thinking channel while enable_thinking is false";
        return out;
      }
      if (state_ != State::Body || kind_ != Kind::Thinking) {
        end_body(out);
        state_ = State::Body;
        kind_ = Kind::Thinking;
        qwen_strip_leading_newlines_ = false;
      }
      return out;
    }
    if (tok == fmt.end_think) {
      end_body(out);
      state_ = State::Body;
      kind_ = Kind::Text;
      qwen_strip_leading_newlines_ = true;
      return out;
    }
    if (tok == fmt.tool_call) {
      end_body(out);
      state_ = State::Body;
      kind_ = Kind::ToolXml;
      xml_tool_buf_.clear();
      qwen_strip_leading_newlines_ = false;
      return out;
    }
    if (tok == fmt.end_tool_call) {
      if (state_ == State::Body && kind_ == Kind::ToolXml) {
        const std::string tail = detok_flush();
        if (!tail.empty()) xml_tool_buf_ += tail;
        close_qwen_tool(out, true);
      }
      state_ = State::Body;
      kind_ = Kind::Text;
      qwen_strip_leading_newlines_ = true;
      return out;
    }
    if (fmt.tokenizer.is_special(tok)) return out;
    if (state_ == State::Body) {
      const std::string text = detok_push(tok);
      if (!text.empty()) route(text, out);
    }
    return out;
  }
  if (fmt.kind == ChatFormatKind::MuseGlimmer) {
    if (tok == fmt.muse_start) {
      end_body(out);
      state_ = State::Header;
      header_ids_.clear();
      header_.clear();
      return out;
    }
    if (tok == fmt.muse_eom) {
      end_body(out);
      state_ = State::Outside;
      header_ids_.clear();
      header_.clear();
      return out;
    }
    if (tok == fmt.muse_message) {
      if (state_ == State::Body) end_body(out);
      header_ = decode(header_ids_);
      header_ids_.clear();
      const std::string hdr(uni::py_strip(header_));
      Kind next_kind = Kind::Text;
      if (const std::size_t to_pos = hdr.rfind("to="); to_pos != std::string::npos) {
        const std::string recip(uni::py_strip(std::string_view(hdr).substr(to_pos + 3)));
        if (recip == "self") {
          next_kind = Kind::Thinking;
        } else if (recip == "user" || recip == "commentary" || recip.empty()) {
          next_kind = Kind::Text;
        } else {
          next_kind = Kind::ToolXml;
        }
      }
      if (next_kind == Kind::Thinking && forbid_thinking_) {
        error_ = "model entered forbidden thinking channel while enable_thinking is false";
        return out;
      }
      if (next_kind == Kind::ToolXml) xml_tool_buf_.clear();
      begin_body(next_kind);
      return out;
    }
    if (fmt.tokenizer.is_special(tok)) return out;
    if (state_ == State::Header) {
      header_ids_.push_back(tok);
    } else if (state_ == State::Body) {
      if (kind_ == Kind::Thinking) {
        ++reasoning_tokens_burned_;
        if (reasoning_budget_tokens_ > 0 && reasoning_tokens_burned_ > reasoning_budget_tokens_) {
          empty_content_guard_triggered_ = content_.empty() && tool_calls_.empty();
          end_body(out);
          finish_reason_ = "length";
          return out;
        }
      }
      const std::string text = detok_push(tok);
      if (!text.empty()) route(text, out);
    }
    return out;
  }
  if (const auto kind = fmt.content_kind.find(tok); kind != fmt.content_kind.end()) {
    const auto next_kind = static_cast<Kind>(kind->second);
    if (next_kind == Kind::Thinking && forbid_thinking_) {
      end_body(out);
      header_ids_.clear();
      header_.clear();
      error_ = "model entered forbidden thinking channel while enable_thinking is false";
      return out;
    }
    if (state_ == State::Body) {
      end_body(out);  // missing <|end_message|>: keep the header, start a new body
    } else if (state_ == State::Header) {
      header_ = decode(header_ids_);
    } else {
      header_.clear();
    }
    header_ids_.clear();
    begin_body(next_kind);
    return out;
  }
  if (fmt.tokenizer.is_special(tok)) {
    if (tok == fmt.message_model) {
      end_body(out);
      state_ = State::Header;
      header_ids_.clear();
    } else if (tok == fmt.end_message) {
      end_body(out);
      state_ = State::Outside;
    }
    // Other special tokens (content_xml/content_image tags, unused ids) carry no text. A message opened with an
    // unknown content tag stays in Header state and is discarded at its end.
    return out;
  }
  if (state_ == State::Header) {
    header_ids_.push_back(tok);
  } else if (state_ == State::Body) {
    const std::string text = detok_push(tok);
    if (!text.empty()) route(text, out);
  }
  return out;  // text outside any message is ignored, as in the checkpoint's response_template
}

std::vector<Delta> StreamParser::finish() {
  if (glm5_parser_) {
    std::vector<Delta> out = glm5_parser_->finish();
    num_tokens_ = glm5_parser_->num_tokens();
    finish_reason_ = glm5_parser_->finish_reason();
    error_ = glm5_parser_->error();
    stopped_by_string_ = glm5_parser_->stopped_by_string();
    matched_stop_sequence_ = glm5_parser_->stop_sequence();
    loop_witness_ = glm5_parser_->loop_witness();
    saw_stop_token_ = glm5_parser_->finished() && !stopped_by_string_ && !error_.has_value() &&
                      !(finish_reason_ && *finish_reason_ == "tool_loop_detected");
    return out;
  }
  std::vector<Delta> out;
  if (finish_reason_ || error_) return out;
  if (!(saw_stop_token_ || stopped_by_string_)) end_body(out);
  if (stopped_by_string_) {
    finish_reason_ = "stop";
  } else if (saw_stop_token_) {
    finish_reason_ = tool_calls_.empty() ? "stop" : "tool_calls";
  } else {
    finish_reason_ = "length";
  }
  return out;
}

// Incremental decode of one message body; holds back incomplete UTF-8 sequences (chat._Detokenizer).
std::string StreamParser::detok_push(int32_t tok) {
  Detokenizer& d = detok_;
  d.ids.push_back(tok);
  const std::span<const int32_t> ids(d.ids);
  const std::string prefix_text = d.read > d.prefix ? decode(ids.subspan(d.prefix, d.read - d.prefix)) : "";
  const std::string new_text = decode(ids.subspan(d.prefix));
  const std::size_t prefix_len = uni::utf8_length(prefix_text);
  if (uni::utf8_length(new_text) > prefix_len && !new_text.ends_with(kReplacementChar)) {
    d.prefix = d.read;
    d.read = d.ids.size();
    return new_text.substr(uni::utf8_offset(new_text, prefix_len));
  }
  return {};
}

std::string StreamParser::detok_flush() {
  Detokenizer& d = detok_;
  std::string out;
  if (d.read < d.ids.size()) {
    const std::span<const int32_t> ids(d.ids);
    const std::string prefix_text = d.read > d.prefix ? decode(ids.subspan(d.prefix, d.read - d.prefix)) : "";
    const std::string all = decode(ids.subspan(d.prefix));
    out = all.substr(uni::utf8_offset(all, uni::utf8_length(prefix_text)));
  }
  d.ids.clear();
  d.prefix = d.read = 0;
  return out;
}

void StreamParser::begin_body(Kind kind) {
  state_ = State::Body;
  kind_ = kind;
  if (kind == Kind::ToolJson) {
    tool_ = ToolState{};
    tool_->index = static_cast<int>(tool_calls_.size());
    tool_->id = new_id_();
    tool_->header = std::string(uni::py_strip(header_));
  }
}

void StreamParser::end_body(std::vector<Delta>& out) {
  if (state_ != State::Body) {
    if (state_ == State::Header) state_ = State::Outside;
    return;
  }
  const std::string tail = detok_flush();
  if (!tail.empty()) route(tail, out);
  if (stopped_by_string_) return;
  if (fmt_->kind == ChatFormatKind::DeepSeekV4) {
    if (kind_ == Kind::Text && !ds_dsml_hold_.empty()) {
      std::string rem = std::move(ds_dsml_hold_);
      ds_dsml_hold_.clear();
      this->text(rem, out);
      if (stopped_by_string_) return;
    }
    if (kind_ == Kind::Text && !hold_.empty()) {
      emit_content(hold_, out);
      hold_.clear();
    } else if (kind_ == Kind::ToolXml) {
      close_deepseek_tool(out, false);
    }
  } else if (kind_ == Kind::Text && !hold_.empty()) {
    emit_content(hold_, out);
    hold_.clear();
  } else if (kind_ == Kind::ToolJson && tool_) {
    close_tool(out);
  } else if (kind_ == Kind::ToolXml) {
    if (fmt_->kind == ChatFormatKind::MuseGlimmer) {
      close_muse_tool(out, true);
    } else {
      close_qwen_tool(out, false);
    }
  }
  state_ = State::Outside;
  kind_ = Kind::None;
}

void StreamParser::route(const std::string& text, std::vector<Delta>& out) {
  if (kind_ == Kind::Thinking) {
    reasoning_ += text;
    out.push_back(Delta{.reasoning_content = text});
  } else if (kind_ == Kind::Text) {
    if (fmt_->kind == ChatFormatKind::DeepSeekV4) {
      std::string s = text;
      if (qwen_strip_leading_newlines_) {
        std::size_t i = 0;
        while (i < s.size() && s[i] == '\n') ++i;
        if (i == s.size()) return;
        qwen_strip_leading_newlines_ = false;
        s = s.substr(i);
      }
      route_deepseek_text(std::move(s), out);
      return;
    }
    if (fmt_->kind == ChatFormatKind::Qwen3_5 && qwen_strip_leading_newlines_) {
      std::size_t i = 0;
      while (i < text.size() && text[i] == '\n') ++i;
      if (i == text.size()) return;
      qwen_strip_leading_newlines_ = false;
      this->text(text.substr(i), out);
      return;
    }
    this->text(text, out);
  } else if (kind_ == Kind::ToolJson) {
    tool_text(text, out);
  } else if (kind_ == Kind::ToolXml) {
    if (fmt_->kind == ChatFormatKind::DeepSeekV4) {
      route_deepseek_text(text, out);
    } else {
      xml_tool_buf_ += text;
    }
  }
}

namespace {
std::size_t longest_suffix_prefix_bytes(std::string_view buf, std::string_view needle) {
  if (needle.size() <= 1 || buf.empty()) return 0;
  const std::size_t max_k = std::min(buf.size(), needle.size() - 1);
  for (std::size_t k = max_k; k > 0; --k) {
    if (buf.substr(buf.size() - k, k) == needle.substr(0, k)) return k;
  }
  return 0;
}
}  // namespace

void StreamParser::route_deepseek_text(std::string incoming, std::vector<Delta>& out) {
  static constexpr std::string_view kDsmlOpen = "<｜DSML｜ calls>";
  static constexpr std::string_view kDsmlOpenNl = "\n\n<｜DSML｜ calls>";
  static constexpr std::string_view kDsmlClose = "</｜DSML｜ calls>";

  if (kind_ == Kind::Text) {
    ds_dsml_hold_ += incoming;
  } else if (kind_ == Kind::ToolXml) {
    xml_tool_buf_ += incoming;
  }

  while (!stopped_by_string_) {
    if (kind_ == Kind::Text) {
      const std::size_t p_nl = ds_dsml_hold_.find(kDsmlOpenNl);
      const std::size_t p_open = ds_dsml_hold_.find(kDsmlOpen);
      if (p_nl != std::string::npos && (p_open == std::string::npos || p_nl <= p_open)) {
        if (p_nl > 0) this->text(ds_dsml_hold_.substr(0, p_nl), out);
        if (stopped_by_string_) {
          ds_dsml_hold_.clear();
          return;
        }
        if (!hold_.empty()) {
          emit_content(hold_, out);
          hold_.clear();
        }
        xml_tool_buf_ = ds_dsml_hold_.substr(p_nl + 2);
        ds_dsml_hold_.clear();
        kind_ = Kind::ToolXml;
        continue;
      }
      if (p_open != std::string::npos) {
        if (p_open > 0) this->text(ds_dsml_hold_.substr(0, p_open), out);
        if (stopped_by_string_) {
          ds_dsml_hold_.clear();
          return;
        }
        if (!hold_.empty()) {
          emit_content(hold_, out);
          hold_.clear();
        }
        xml_tool_buf_ = ds_dsml_hold_.substr(p_open);
        ds_dsml_hold_.clear();
        kind_ = Kind::ToolXml;
        continue;
      }
      const std::size_t keep = std::max(longest_suffix_prefix_bytes(ds_dsml_hold_, kDsmlOpenNl),
                                        longest_suffix_prefix_bytes(ds_dsml_hold_, kDsmlOpen));
      if (ds_dsml_hold_.size() > keep) {
        const std::size_t emit_n = ds_dsml_hold_.size() - keep;
        std::string safe = ds_dsml_hold_.substr(0, emit_n);
        ds_dsml_hold_.erase(0, emit_n);
        this->text(safe, out);
        if (stopped_by_string_) ds_dsml_hold_.clear();
      }
      break;
    } else if (kind_ == Kind::ToolXml) {
      const std::size_t p_end = xml_tool_buf_.find(kDsmlClose);
      if (p_end != std::string::npos) {
        const std::size_t block_end = p_end + kDsmlClose.size();
        std::string rest = xml_tool_buf_.substr(block_end);
        xml_tool_buf_.resize(block_end);
        close_deepseek_tool(out, /*complete=*/true);
        kind_ = Kind::Text;
        qwen_strip_leading_newlines_ = true;
        if (!rest.empty()) {
          std::size_t i = 0;
          while (i < rest.size() && rest[i] == '\n') ++i;
          if (i < rest.size()) {
            qwen_strip_leading_newlines_ = false;
            ds_dsml_hold_ += rest.substr(i);
            continue;
          }
        }
      }
      break;
    } else {
      break;
    }
  }
}

void StreamParser::close_deepseek_tool(std::vector<Delta>& out, bool complete) {
  if (xml_tool_buf_.empty()) return;
  if (complete) {
    ingine::model::deepseek::ParsedAssistantMessage parsed;
    std::string err;
    if (ingine::model::deepseek::parse_completion_text(
            "\n\n" + xml_tool_buf_, ingine::model::deepseek::ThinkingMode::Chat, &parsed, &err) &&
        !parsed.tool_calls.empty()) {
      for (const auto& tc : parsed.tool_calls) {
        const std::string full_name = tc.ns.empty() ? tc.name : (tc.ns + "::" + tc.name);
        const std::string id = tc.id.empty() ? new_id_() : tc.id;
        const int index = static_cast<int>(tool_calls_.size());
        tool_calls_.push_back(ToolCall{id, full_name, tc.arguments_json});
        out.push_back(Delta{.tool_call = ToolCallDelta{index, id, full_name, tc.arguments_json}});
        if (check_tool_loop(tool_calls_.back(), static_cast<std::size_t>(index))) {
          xml_tool_buf_.clear();
          return;
        }
      }
      xml_tool_buf_.clear();
      return;
    }
  }
  emit_content(xml_tool_buf_, out);
  xml_tool_buf_.clear();
}

void StreamParser::emit_content(std::string_view text, std::vector<Delta>& out) {
  if (text.empty()) return;
  content_ += text;
  out.push_back(Delta{.content = std::string(text)});
}

void StreamParser::text(const std::string& text, std::vector<Delta>& out) {
  if (stop_.empty()) {
    emit_content(text, out);
    return;
  }
  const std::string buf = hold_ + text;
  std::size_t first = std::string::npos;
  const std::string* matched = nullptr;
  for (const std::string& s : stop_) {
    const std::size_t pos = buf.find(s);
    if (pos < first) {
      first = pos;
      matched = &s;
    }
  }
  if (first != std::string::npos) {
    emit_content(std::string_view(buf).substr(0, first), out);
    hold_.clear();
    stopped_by_string_ = true;
    matched_stop_sequence_ = *matched;
    return;
  }
  const std::size_t len = uni::utf8_length(buf);
  const std::size_t keep = std::min(hold_len_, len);
  const std::size_t cut = uni::utf8_offset(buf, len - keep);
  emit_content(std::string_view(buf).substr(0, cut), out);
  hold_ = buf.substr(cut);
}

void StreamParser::announce(ToolState& t, std::vector<Delta>& out) {
  tool_calls_.push_back(ToolCall{t.id, t.name.value_or(""), ""});
  out.push_back(Delta{.tool_call = ToolCallDelta{t.index, t.id, t.name, ""}});
}

void StreamParser::tool_args(const ToolState& t, const std::string& args, std::vector<Delta>& out) {
  if (args.empty()) return;
  tool_calls_[static_cast<std::size_t>(t.index)].arguments += args;
  out.push_back(Delta{.tool_call = ToolCallDelta{t.index, std::nullopt, std::nullopt, args}});
}

void StreamParser::tool_text(const std::string& text, std::vector<Delta>& out) {
  ToolState& t = *tool_;
  t.body += text;
  if (!t.args_start) {
    const auto m = match_tool_prefix(t.body);
    if (!m) return;
    std::string name;
    try {
      const Json loaded = py::json_loads(m->name_literal);
      name = loaded.is_string() ? loaded.get<std::string>() : std::string();
    } catch (const py::JsonDecodeError&) {
      name.clear();
    }
    if (name.empty()) name = t.header;
    t.name = name;
    if (name.empty()) return;
    t.args_start = m->end;
    announce(t, out);
  }
  const std::string cand = args_candidate(std::string_view(t.body).substr(*t.args_start));
  if (cand.size() > t.emitted.size() && cand.starts_with(t.emitted)) {
    tool_args(t, cand.substr(t.emitted.size()), out);
    t.emitted = cand;
  }
}

void StreamParser::close_tool(std::vector<Delta>& out) {
  ToolState t = std::move(*tool_);
  tool_.reset();
  if (t.args_start) {
    const std::string cand = args_candidate(std::string_view(t.body).substr(*t.args_start));
    if (cand.size() > t.emitted.size() && cand.starts_with(t.emitted)) {
      tool_args(t, cand.substr(t.emitted.size()), out);
    }
    if (static_cast<std::size_t>(t.index) < tool_calls_.size()) {
      (void)check_tool_loop(tool_calls_[static_cast<std::size_t>(t.index)], static_cast<std::size_t>(t.index));
    }
    return;
  }
  // The body never matched the canonical prefix: parse it whole.
  std::string name = t.header;
  std::string arguments(uni::py_strip(t.body));
  std::optional<Json> obj;
  try {
    obj = py::json_loads(t.body);
  } catch (const py::JsonDecodeError&) {
    obj.reset();
  }
  if (obj && obj->is_object()) {
    const Json* n = get(*obj, "name");
    if (n != nullptr && n->is_string() && !n->get_ref<const std::string&>().empty()) name = n->get<std::string>();
    const Json* args = get(*obj, "args");
    arguments = py::json_dumps(args != nullptr ? *args : Json::object());
  }
  if (name.empty()) return;
  t.name = name;
  announce(t, out);
  tool_args(t, arguments, out);
  if (static_cast<std::size_t>(t.index) < tool_calls_.size()) {
    (void)check_tool_loop(tool_calls_[static_cast<std::size_t>(t.index)], static_cast<std::size_t>(t.index));
  }
}

void StreamParser::close_qwen_tool(std::vector<Delta>& out, bool complete) {
  const std::string raw = std::move(xml_tool_buf_);
  xml_tool_buf_.clear();
  const std::string_view sv(raw);
  constexpr std::string_view kFnPrefix = "<function=";
  constexpr std::string_view kFnEnd = "</function>";
  constexpr std::string_view kParamPrefix = "<parameter=";
  constexpr std::string_view kParamEnd = "</parameter>";

  const std::size_t fn_pos = sv.find(kFnPrefix);
  if (fn_pos == std::string_view::npos) return;
  const std::size_t name_start = fn_pos + kFnPrefix.size();
  const std::size_t name_end = sv.find('>', name_start);
  if (name_end == std::string_view::npos) return;
  const std::string name(uni::py_strip(sv.substr(name_start, name_end - name_start)));
  if (name.empty()) return;

  const std::size_t body_start = name_end + 1;
  const std::size_t fn_end = sv.find(kFnEnd, body_start);
  if (fn_end == std::string_view::npos && !complete) return;
  const std::string_view body =
      fn_end == std::string_view::npos ? sv.substr(body_start) : sv.substr(body_start, fn_end - body_start);

  Json args_obj = Json::object();
  std::size_t cursor = 0;
  while (cursor < body.size()) {
    const std::size_t p_pos = body.find(kParamPrefix, cursor);
    if (p_pos == std::string_view::npos) break;
    const std::size_t pname_start = p_pos + kParamPrefix.size();
    const std::size_t pname_end = body.find('>', pname_start);
    if (pname_end == std::string_view::npos) break;
    const std::string pname(uni::py_strip(body.substr(pname_start, pname_end - pname_start)));
    std::size_t val_start = pname_end + 1;
    if (val_start < body.size() && body[val_start] == '\r') ++val_start;
    if (val_start < body.size() && body[val_start] == '\n') ++val_start;

    std::size_t val_end = body.find(kParamEnd, val_start);
    if (val_end == std::string_view::npos) {
      const std::size_t next_p = body.find(kParamPrefix, val_start);
      val_end = (next_p == std::string_view::npos) ? body.size() : next_p;
      cursor = val_end;
    } else {
      cursor = val_end + kParamEnd.size();
    }
    std::string_view val = body.substr(val_start, val_end - val_start);
    if (!val.empty() && val.back() == '\n') val.remove_suffix(1);
    if (!val.empty() && val.back() == '\r') val.remove_suffix(1);

    if (!pname.empty()) {
      const std::string_view stripped = uni::py_strip(val);
      bool parsed_json = false;
      if (!stripped.empty() &&
          (stripped.front() == '{' || stripped.front() == '[' || stripped == "true" || stripped == "false" ||
           stripped == "null" || (stripped.front() == '-' || (stripped.front() >= '0' && stripped.front() <= '9')))) {
        try {
          args_obj[pname] = py::json_loads(stripped);
          parsed_json = true;
        } catch (const py::JsonDecodeError&) {
        }
      }
      if (!parsed_json) args_obj[pname] = std::string(val);
    }
  }

  const int idx = static_cast<int>(tool_calls_.size());
  const std::string id = new_id_();
  const std::string arguments = py::json_dumps(args_obj);
  tool_calls_.push_back(ToolCall{id, name, arguments});
  out.push_back(Delta{.tool_call = ToolCallDelta{idx, id, name, arguments}});
  (void)check_tool_loop(tool_calls_.back(), static_cast<std::size_t>(idx));
}

void StreamParser::close_muse_tool(std::vector<Delta>& out, bool complete) {
  const std::string raw = std::move(xml_tool_buf_);
  xml_tool_buf_.clear();
  auto unescape_attr = [](std::string_view s) {
    std::string res;
    res.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
      if (s.substr(i).starts_with("&amp;")) { res.push_back('&'); i += 5; }
      else if (s.substr(i).starts_with("&quot;")) { res.push_back('"'); i += 6; }
      else if (s.substr(i).starts_with("&#39;")) { res.push_back('\''); i += 5; }
      else if (s.substr(i).starts_with("&lt;")) { res.push_back('<'); i += 4; }
      else if (s.substr(i).starts_with("&gt;")) { res.push_back('>'); i += 4; }
      else { res.push_back(s[i++]); }
    }
    return res;
  };
  const std::string_view sv(raw);
  constexpr std::string_view kInvOpen = "<atem:invoke name=\"";
  constexpr std::string_view kInvEnd = "</atem:invoke>";
  constexpr std::string_view kParamOpen = "<atem:parameter name=\"";
  constexpr std::string_view kParamEnd = "</atem:parameter>";

  std::size_t inv_cursor = 0;
  while (inv_cursor < sv.size()) {
    const std::size_t inv_pos = sv.find(kInvOpen, inv_cursor);
    if (inv_pos == std::string_view::npos) break;
    const std::size_t name_start = inv_pos + kInvOpen.size();
    const std::size_t name_end = sv.find("\">", name_start);
    if (name_end == std::string_view::npos) break;
    const std::string name = unescape_attr(sv.substr(name_start, name_end - name_start));
    const std::size_t body_start = name_end + 2;
    const std::size_t inv_end = sv.find(kInvEnd, body_start);
    if (inv_end == std::string_view::npos && !complete) break;
    const std::string_view body =
        inv_end == std::string_view::npos ? sv.substr(body_start) : sv.substr(body_start, inv_end - body_start);
    inv_cursor = (inv_end == std::string_view::npos) ? sv.size() : inv_end + kInvEnd.size();
    if (name.empty()) continue;

    Json args_obj = Json::object();
    std::size_t cursor = 0;
    while (cursor < body.size()) {
      const std::size_t p_pos = body.find(kParamOpen, cursor);
      if (p_pos == std::string_view::npos) break;
      const std::size_t pn_start = p_pos + kParamOpen.size();
      const std::size_t pn_end = body.find("\">", pn_start);
      if (pn_end == std::string_view::npos) break;
      const std::string pname = unescape_attr(body.substr(pn_start, pn_end - pn_start));
      const std::size_t val_start = pn_end + 2;
      const std::size_t val_end = body.find(kParamEnd, val_start);
      if (val_end == std::string_view::npos) break;
      cursor = val_end + kParamEnd.size();
      const std::string_view val = body.substr(val_start, val_end - val_start);
      if (!pname.empty()) {
        const std::string_view stripped = uni::py_strip(val);
        bool parsed_json = false;
        if (!stripped.empty() &&
            (stripped.front() == '{' || stripped.front() == '[' || stripped == "true" || stripped == "false" ||
             stripped == "null" || (stripped.front() == '-' || (stripped.front() >= '0' && stripped.front() <= '9')))) {
          try {
            args_obj[pname] = py::json_loads(stripped);
            parsed_json = true;
          } catch (const py::JsonDecodeError&) {
          }
        }
        if (!parsed_json) args_obj[pname] = std::string(val);
      }
    }

    const int idx = static_cast<int>(tool_calls_.size());
    const std::string id = new_id_();
    const std::string arguments = py::json_dumps(args_obj);
    tool_calls_.push_back(ToolCall{id, name, arguments});
    out.push_back(Delta{.tool_call = ToolCallDelta{idx, id, name, arguments}});
    if (check_tool_loop(tool_calls_.back(), static_cast<std::size_t>(idx))) break;
  }
}

}  // namespace ingine::text
