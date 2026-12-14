#include "common/home_path.h"
#include "glm5/glm5_chat.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ingine::glm5;
using namespace ingine::text;
using Json = nlohmann::ordered_json;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

std::string diff_summary(std::string_view got, std::string_view exp) {
  const std::size_t n = std::min(got.size(), exp.size());
  std::size_t i = 0;
  while (i < n && got[i] == exp[i]) ++i;
  const std::size_t start = i > 20 ? i - 20 : 0;
  return "len=" + std::to_string(got.size()) + "/" + std::to_string(exp.size()) + " first_diff=" + std::to_string(i) +
         " got=[" + std::string(got.substr(start, 60)) + "] exp=[" + std::string(exp.substr(start, 60)) + "]";
}

std::string utf8_from_cp(std::int32_t cp) {
  std::string out;
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else {
    out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

std::string byte_to_symbol(int b) {
  static const auto map = [] {
    std::array<int, 256> m{};
    int next = 256;
    for (int i = 0; i < 256; ++i) {
      const bool vis = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
      m[static_cast<std::size_t>(i)] = vis ? i : next++;
    }
    return m;
  }();
  return utf8_from_cp(map[static_cast<std::size_t>(b)]);
}

std::string make_glm_tokenizer_json() {
  constexpr std::string_view kChatGlm4Regex =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}"
      "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  nlohmann::json vocab = nlohmann::json::object();
  int next_id = 0;
  for (int b = 0; b < 256; ++b) vocab[byte_to_symbol(b)] = next_id++;

  nlohmann::json added = nlohmann::json::array();
  const std::vector<std::pair<std::string, bool>> specials = {
      {"<|endoftext|>", true}, {"[gMASK]", true},          {"<sop>", true},          {"<|system|>", true},
      {"<|user|>", true},      {"<|assistant|>", true},    {"<|observation|>", true},
      {"<think>", false},      {"</think>", false},        {"<tool_call>", false},   {"</tool_call>", false},
      {"<tool_response>", false}, {"</tool_response>", false},
      {"<arg_key>", false},    {"</arg_key>", false},      {"<arg_value>", false},   {"</arg_value>", false},
  };
  for (const auto& [c, sp] : specials) {
    added.push_back({{"id", next_id++},
                     {"content", c},
                     {"special", sp},
                     {"single_word", false},
                     {"lstrip", false},
                     {"rstrip", false},
                     {"normalized", false}});
  }
  nlohmann::json root = {
      {"version", "1.0"},
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         nlohmann::json::array(
             {{{"type", "Split"}, {"pattern", {{"Regex", kChatGlm4Regex}}}, {"behavior", "Isolated"}, {"invert", false}},
              {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
      {"added_tokens", added},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token", nullptr},
        {"continuing_subword_prefix", nullptr},
        {"end_of_word_suffix", nullptr},
        {"fuse_unk", false},
        {"byte_fallback", false},
        {"ignore_merges", true},
        {"vocab", vocab},
        {"merges", nlohmann::json::array()}}},
  };
  return root.dump();
}

std::string read_text(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open required file: " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

int main() {
  const std::string tok_json = make_glm_tokenizer_json();
  std::filesystem::path maya_tools_tmpl =
      ingine::test::home_path("dev_genius/engines/atlas-v6-refs/project-maya/tools/glm_chat_template.jinja");
  const char* env = std::getenv("GLM5_CHAT_TEMPLATE_PATH");
  const bool env_set = (env != nullptr && *env != '\0');
  if (env_set) maya_tools_tmpl = env;
  std::string tmpl_src;
  if (std::filesystem::is_regular_file(maya_tools_tmpl)) {
    tmpl_src = read_text(maya_tools_tmpl);
  } else if (env_set) {
    check(false, "GLM-5 llama-jinja compatible template exists");
    return 1;
  } else {
    tmpl_src = std::string(Glm5ChatFormat::default_template_source());
  }
  check(!tmpl_src.empty(), "GLM-5 llama-jinja compatible template exists");

  const Glm5ChatFormat fmt = Glm5ChatFormat::from_strings(tok_json, tmpl_src);
  check(fmt.supports_ordered_tool_responses(),
        "Maya GLM template advertises supports_ordered_tool_responses() == true");
  const Tokenizer& tok = fmt.tokenizer();

  // 1. Verify stop IDs
  const auto stops = fmt.stop_ids();
  check(stops.size() == 3, "3 stop token ids (<|endoftext|>, <|user|>, <|observation|>)");

  // 2. Render with thinking ON vs OFF + tool definitions + multi-turn tool call & response
  {
    const Json tools = Json::array({
        {{"type", "function"},
         {"function",
          {{"name", "get_weather"},
           {"description", "Get forecast"},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"city", {{"type", "string"}}}, {"days", {{"type", "integer"}}}}},
             {"required", Json::array({"city"})}}}}}},
    });
    const Json messages = Json::array({
        {{"role", "user"}, {"content", "Check Tokyo weather for 3 days."}},
        {{"role", "assistant"},
         {"content", ""},
         {"tool_calls",
          Json::array({{{"id", "call_1"},
                        {"type", "function"},
                        {"function", {{"name", "get_weather"}, {"arguments", "{\"city\":\"Tokyo\",\"days\":3}"}}}}})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "{\"temp_c\":18}"}},
    });

    ChatOptions opts_think;
    opts_think.reasoning_effort = "high";
    opts_think.enable_thinking = true;
    const RenderedPrompt p_think = fmt.render(messages, tools, opts_think);
    check(p_think.text.find("[gMASK]<sop>") == 0, "starts with [gMASK]<sop>");
    check(p_think.text.find("Reasoning Effort: High") != std::string::npos, "reasoning effort high rendered");
    check(p_think.text.find("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value>"
                            "<arg_key>days</arg_key><arg_value>3</arg_value></tool_call>") != std::string::npos,
          "assistant tool_call replay formatted in GLM XML");
    check(p_think.text.find("<|observation|><tool_response>{\"temp_c\":18}</tool_response>") != std::string::npos,
          "tool response formatted inside <|observation|>");
    check(p_think.text.ends_with("<|assistant|><think>"), "enable_thinking=true ends with <|assistant|><think>");
    check(p_think.prefill_ids.size() == 1 && p_think.prefill_ids[0] == *tok.token_id("<think>"),
          "prefill_ids marks open <think>");

    ChatOptions opts_nothink;
    opts_nothink.enable_thinking = false;
    const RenderedPrompt p_nothink = fmt.render(Json::array({{{"role", "user"}, {"content", "hi"}}}), Json(), opts_nothink);
    check(p_nothink.text.ends_with("<|assistant|><think></think>"), "enable_thinking=false closes think block");
    check(p_nothink.prefill_ids.size() == 2 && p_nothink.prefill_ids[1] == *tok.token_id("</think>"),
          "prefill_ids ends with </think>");
  }

  // 3. StreamParser: thinking + content + stop token
  {
    const auto prefill = std::vector<std::int32_t>{*tok.token_id("<think>")};
    const std::string gen = "step 1<|x|> </think>Final 42<|endoftext|>ignored";
    const auto gen_ids = tok.encode(gen, true);
    int id_seq = 0;
    Glm5StreamParser sp = fmt.parser(prefill, {}, [&] { return "c_" + std::to_string(id_seq++); });
    std::vector<Delta> all;
    for (std::int32_t id : gen_ids) {
      auto ds = sp.feed(id);
      all.insert(all.end(), ds.begin(), ds.end());
    }
    auto tail = sp.finish();
    all.insert(all.end(), tail.begin(), tail.end());
    const Completion comp = sp.result();
    check(comp.reasoning_content == "step 1<|x|> ", "streaming reasoning preserves non-tag '<|x|>'");
    check(comp.content == "Final 42", "streaming content exact without trailing ignored tokens");
    check(comp.tool_calls.empty(), "no spurious tool calls");
    check(comp.finish_reason && *comp.finish_reason == "stop", "finish_reason == stop");
    const auto merged = merge_deltas(all);
    check(merged.size() == 2 && merged[0].reasoning_content == "step 1<|x|> " && merged[1].content == "Final 42",
          "merged streaming deltas match completion");
  }

  // 4. StreamParser: parallel tool calls, string vs JSON arg preservation, no-arg tool call
  {
    const std::string gen =
        "<think>need 2 calls</think>"
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>New York</arg_value>"
        "<arg_key>days</arg_key><arg_value>3</arg_value>"
        "<arg_key>zip</arg_key><arg_value>01001</arg_value></tool_call>"
        "<tool_call>ping</tool_call><|user|>";
    const auto gen_ids = tok.encode(gen, true);
    int id_seq = 0;
    const Completion comp = fmt.parse(gen_ids, {}, {}, [&] { return "call_" + std::to_string(id_seq++); });
    check(comp.reasoning_content == "need 2 calls", "tool turn reasoning parsed");
    check(comp.tool_calls.size() == 2, "parsed 2 parallel tool calls");
    if (comp.tool_calls.size() == 2) {
      check(comp.tool_calls[0].id == "call_0" && comp.tool_calls[0].name == "get_weather", "call 0 id+name");
      const auto a0 = nlohmann::ordered_json::parse(comp.tool_calls[0].arguments);
      check(a0["city"] == "New York" && a0["days"] == 3 && a0["zip"] == "01001",
            "string arg 'New York', integer 3, leading-zero string '01001' preserved");
      check(comp.tool_calls[1].id == "call_1" && comp.tool_calls[1].name == "ping" && comp.tool_calls[1].arguments == "{}",
            "zero-arg tool call formatted as '{}'");
    }
    check(comp.finish_reason && *comp.finish_reason == "tool_calls", "finish_reason == tool_calls");
  }

  // 5. StreamParser: stop string holdback & truncation finish_reason == "length"
  {
    const auto gen_ids = tok.encode("hello STOP_HERE trailing", true);
    const Completion comp = fmt.parse(gen_ids, {}, {"STOP_HERE"});
    check(comp.content == "hello ", "stop string halts emission without leaking prefix");
    check(comp.finish_reason && *comp.finish_reason == "stop", "stop string gives finish_reason == stop");

    const auto trunc_ids = tok.encode("<think>partial thought", true);
    const Completion trunc = fmt.parse(trunc_ids, {});
    check(trunc.reasoning_content == "partial thought", "truncated thought flushed on finish()");
    check(trunc.finish_reason && *trunc.finish_reason == "length", "truncated turn gives finish_reason == length");
  }

  // 6. Verify canonical zai-org template honesty: cannot claim ordered role='tool' support in llama-jinja
  std::filesystem::path zai_tmpl =
      ingine::test::home_path("dev_genius/engines/atlas-v6-refs/project-maya/serve/glm5_chat_template.jinja");
  const char* zai_env = std::getenv("GLM5_ZAI_CHAT_TEMPLATE_PATH");
  const bool zai_env_set = (zai_env != nullptr && *zai_env != '\0');
  if (zai_env_set) zai_tmpl = zai_env;
  std::string zai_src;
  if (std::filesystem::is_regular_file(zai_tmpl)) {
    zai_src = read_text(zai_tmpl);
  } else if (zai_env_set) {
    check(false, "canonical zai template exists for parity checks");
  } else {
    // Minimal synthetic | unique template preserving the exact llama-jinja fail-closed invariant when external ref is absent.
    zai_src = "{%- for m in messages -%}{%- if m.role == 'user' -%}<|user|>{{ m.content }}{%- endif -%}{%- endfor -%}"
              "{%- if false -%}{{ [1, 1] | unique }}{%- endif -%}<|assistant|>";
  }
  if (!zai_src.empty()) {
    const Glm5ChatFormat zai_fmt = Glm5ChatFormat::from_strings(tok_json, zai_src);
    check(zai_fmt.template_uses_unique_filter(), "canonical zai template flags | unique dependency");
    check(!zai_fmt.supports_ordered_tool_responses(),
          "canonical zai template does NOT claim supports_ordered_tool_responses under llama-jinja");
    const RenderedPrompt p_user =
        zai_fmt.render(Json::array({{{"role", "user"}, {"content", "hello"}}}), Json(), ChatOptions{});
    check(p_user.text.find("<|user|>hello") != std::string::npos, "canonical zai template renders user turns");

    bool rejected_tool_turn = false;
    try {
      const Json two_turn_tool = Json::array({
          {{"role", "user"}, {"content", "check"}},
          {{"role", "assistant"},
           {"content", ""},
           {"tool_calls",
            Json::array({{{"id", "c1"}, {"type", "function"}, {"function", {{"name", "ping"}, {"arguments", "{}"}}}}})}},
          {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "ok"}},
      });
      (void)zai_fmt.render(two_turn_tool, Json(), ChatOptions{});
    } catch (const ChatError&) {
      rejected_tool_turn = true;
    }
    check(rejected_tool_turn, "canonical zai template fails closed with ChatError on role='tool' under llama-jinja");
  }

  // 7. Canonical multi-tool ordered-response byte-for-byte parity against reference fixture (rendered from zai/nvidia)
  {
    const std::filesystem::path fixture_path =
        std::filesystem::path(GLM5_TEST_FIXTURES_DIR) / "glm5_multi_tool_ordered_ref.json";
    check(std::filesystem::is_regular_file(fixture_path), "multi-tool ordered-response fixture exists");
    const Json fix = Json::parse(read_text(fixture_path));
    check(fix.contains("cases") && fix["cases"].size() == 4, "fixture contains all 4 canonical cases");
    Json ordered_case;
    for (const auto& c : fix["cases"]) {
      const std::string name = c.at("name").get<std::string>();
      if (name == "ordered_3tool_reordered") ordered_case = c;
      ChatOptions opts;
      opts.reasoning_effort = c.at("options").at("reasoning_effort").get<std::string>();
      opts.enable_thinking = c.at("options").at("enable_thinking").get<bool>();
      const RenderedPrompt got = fmt.render(c.at("messages"), c.at("tools"), opts);
      const std::string expected = c.at("expected_text").get<std::string>();
      check(got.text == expected,
            "exact byte-for-byte fixture parity: " + name +
                (got.text == expected ? std::string{} : (" (" + diff_summary(got.text, expected) + ")")));
    }

    // End-to-end 3-tool StreamParser decode -> out-of-order tool_response render matches canonical ordered_3tool_reordered bytes.
    if (!ordered_case.is_null()) {
      const std::string stream_src =
          "<think>Call all three tools in parallel.</think>\n"
          "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>"
          "<tool_call>get_time<arg_key>tz</arg_key><arg_value>Asia/Tokyo</arg_value></tool_call>"
          "<tool_call>convert_fx<arg_key>amount</arg_key><arg_value>100</arg_value><arg_key>pair</arg_key><arg_value>USD/JPY</arg_value></tool_call>"
          "<|user|>";
      const auto gen_ids = tok.encode(stream_src, true);
      int call_idx = 0;
      const Completion comp = fmt.parse(gen_ids, {}, {}, [&] {
        static constexpr const char* kIds[] = {"call_a", "call_b", "call_c"};
        return std::string(kIds[call_idx++ % 3]);
      });
      check(comp.tool_calls.size() == 3 && comp.finish_reason && *comp.finish_reason == "tool_calls",
            "StreamParser decodes 3 parallel multi-tool calls");
      if (comp.tool_calls.size() == 3) {
        Json tc_arr = Json::array();
        for (const auto& tc : comp.tool_calls) {
          tc_arr.push_back({{"id", tc.id},
                            {"type", "function"},
                            {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
        }
        const Json rt_msgs = Json::array({
            {{"role", "user"}, {"content", "Check Tokyo weather, time, and FX."}},
            {{"role", "assistant"}, {"content", ""}, {"reasoning_content", comp.reasoning_content}, {"tool_calls", tc_arr}},
            {{"role", "tool"}, {"tool_call_id", "call_c"}, {"content", "{\"jpy\":15000}"}},
            {{"role", "tool"}, {"tool_call_id", "call_a"}, {"content", "{\"temp_c\":18}"}},
            {{"role", "tool"}, {"tool_call_id", "call_b"}, {"content", "{\"time\":\"14:30\"}"}},
        });
        ChatOptions opts;
        opts.reasoning_effort = "high";
        opts.enable_thinking = true;
        const RenderedPrompt rt = fmt.render(rt_msgs, ordered_case.at("tools"), opts);
        check(rt.text == ordered_case.at("expected_text").get<std::string>(),
              "StreamParser -> out-of-order tool_response render roundtrip byte-identical to fixture");
      }
    }
  }

  // 8. Built-in GLM-5 template fallback when GGUF/model dir has tokenizer.json but no chat_template.jinja
  {
    const std::filesystem::path no_tmpl_dir = std::filesystem::temp_directory_path() / "glm5_chat_notmpl_test";
    std::filesystem::remove_all(no_tmpl_dir);
    std::filesystem::create_directories(no_tmpl_dir);
    {
      std::ofstream ofs(no_tmpl_dir / "tokenizer.json");
      ofs << tok_json;
    }
    const Glm5ChatFormat fallback_fmt = Glm5ChatFormat::load_with_tokenizer(no_tmpl_dir);
    const RenderedPrompt fp =
        fallback_fmt.render(Json::array({{{"role", "user"}, {"content", "Fallback check"}}}), Json(), ChatOptions{});
    check(!Glm5ChatFormat::default_template_source().empty() &&
              fallback_fmt.supports_ordered_tool_responses() &&
              fp.text.find("[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Fallback check<|assistant|>") != std::string::npos,
          "load_with_tokenizer falls back to default_template_source when chat_template.jinja is absent");
    std::filesystem::remove_all(no_tmpl_dir);
  }

  // 9. Stray XML tags in thinking/outside text do not stall parser; stop_sequence & root_prefix_tokens populated
  {
    const auto prefill = std::vector<std::int32_t>{*tok.token_id("<think>")};
    const std::string gen =
        "Considering <tool_call>fake<arg_key>k</arg_key> inside think</think>"
        "Use <arg_key> and </tool_call> in prose."
        "<tool_call>Read<arg_key>file_path</arg_key><arg_value>message.txt</arg_value></tool_call><|user|>";
    const auto gen_ids = tok.encode(gen, true);
    int id_seq = 0;
    Glm5StreamParser sp = fmt.parser(prefill, {}, [&] { return "stray_" + std::to_string(id_seq++); });
    for (std::int32_t id : gen_ids) sp.feed(id);
    sp.finish();
    const Completion comp = sp.result();
    check(comp.reasoning_content == "Considering <tool_call>fake<arg_key>k</arg_key> inside think",
          "thinking preserves literal <tool_call>/<arg_key> mentions without prematurely switching modes");
    check(comp.content == "Use <arg_key> and </tool_call> in prose.",
          "outside prose preserves stray <arg_key>/</tool_call> without stalling parser");
    check(comp.tool_calls.size() == 1 && comp.tool_calls[0].name == "Read" &&
              comp.tool_calls[0].arguments.find("message.txt") != std::string::npos,
          "real <tool_call> after stray XML tags parses cleanly");
    check(comp.finish_reason && *comp.finish_reason == "tool_calls", "real tool call sets finish_reason == tool_calls");

    const auto stop_ids = tok.encode("alpha STOP_SEQ beta", true);
    const Completion stop_comp = fmt.parse(stop_ids, {}, {"STOP_SEQ"});
    check(stop_comp.stop_sequence && *stop_comp.stop_sequence == "STOP_SEQ",
          "Glm5StreamParser records matched stop_sequence");

    const Json root_msgs = Json::array({
        {{"role", "system"}, {"content", "You are a helpful coding assistant."}},
        {{"role", "user"}, {"content", "Read message.txt"}},
    });
    const RenderedPrompt rp = fmt.render(root_msgs, Json(), ChatOptions{});
    const auto user_id = *tok.token_id("<|user|>");
    check(rp.root_prefix_tokens > 0 && static_cast<std::size_t>(rp.root_prefix_tokens) < rp.ids.size() &&
              rp.ids[static_cast<std::size_t>(rp.root_prefix_tokens)] == user_id,
          "Glm5ChatFormat::render sets root_prefix_tokens at the first <|user|> boundary");
  }

  // 9. Channel-scoped stop tokens inside <think> and fail-closed forbid_thinking.
  {
    const auto prefill = std::vector<std::int32_t>{*tok.token_id("<think>")};
    const std::string quoted_stop = "quoting <|user|> inside thought</think>Final answer<|user|>";
    const auto quoted_ids = tok.encode(quoted_stop, true);
    const Completion quoted = fmt.parse(quoted_ids, prefill);
    check(!quoted.error.has_value(), "quoted <|user|> inside <think> has no error");
    check(quoted.reasoning_content == "quoting <|user|> inside thought",
          "quoted <|user|> inside <think> stays in reasoning_content");
    check(quoted.content == "Final answer", "content emitted cleanly after </think>");
    check(quoted.finish_reason && *quoted.finish_reason == "stop", "outer <|user|> stops generation");

    const std::string hard_eos = "stuck inside<|endoftext|>ignored";
    const Completion eos_comp = fmt.parse(tok.encode(hard_eos, true), prefill);
    check(!eos_comp.error.has_value(), "hard <|endoftext|> inside <think> is clean stop, not error");
    check(eos_comp.reasoning_content == "stuck inside", "reasoning before hard <|endoftext|> preserved");
    check(eos_comp.finish_reason && *eos_comp.finish_reason == "stop",
          "hard <|endoftext|> terminates even inside <think>");

    const auto forbid_ids = tok.encode("<think>forbidden thought</think>after", true);
    Glm5StreamParser sp = fmt.parser({}, {}, {}, /*forbid_thinking=*/true);
    std::vector<Delta> leaked;
    for (std::int32_t id : forbid_ids) {
      auto ds = sp.feed(id);
      leaked.insert(leaked.end(), ds.begin(), ds.end());
      if (sp.error()) break;
    }
    auto tail = sp.finish();
    leaked.insert(leaked.end(), tail.begin(), tail.end());
    check(sp.error().has_value(), "forbid_thinking fails closed when <think> is emitted");
    check(sp.finished(), "forbid_thinking marks parser finished");
    check(!sp.finish_reason().has_value(), "forbid_thinking leaves finish_reason empty");
    check(leaked.empty(), "forbid_thinking emits zero deltas");
    const Completion fcomp = sp.result();
    check(fcomp.error.has_value(), "Completion carries forbid_thinking error");
    check(fcomp.reasoning_content.empty() && fcomp.content.empty(),
          "forbid_thinking emits zero reasoning or content");
  }

  std::printf("glm5_chat: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
