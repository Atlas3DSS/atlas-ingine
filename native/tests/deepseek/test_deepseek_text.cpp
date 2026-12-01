#include "deepseek/deepseek_test.h"
#include "model/deepseek/chat_format.h"
#include "model/deepseek/gguf_reader.h"
#include "model/deepseek/tokenizer.h"

#include <filesystem>

namespace fs = std::filesystem;
using namespace ingine::model::deepseek;
using namespace ingine::model::deepseek::test;

int main() {
  Checker ck;

  const std::string golden_path = source_deepseek_test_dir() + "/golden_deepseek_text.json";
  const auto golden = load_ordered_json(golden_path);

  const char* env_tok = std::getenv("DEEPSEEK_TOKENIZER_JSON");
  const std::string tok_path = (env_tok && env_tok[0] != '\0')
                                   ? std::string(env_tok)
                                   : "/mnt/storage/models/DeepSeek-V4.1-Flash-1017/tokenizer.json";
  if (!fs::exists(tok_path)) {
    std::printf("skip: missing %s\n", tok_path.c_str());
    return 77;
  }

  DeepSeekTokenizer tok;
  std::string err;
  ck.expect(tok.load_file(tok_path, &err), "load tokenizer.json: " + err);
  ck.expect(tok.vocab_size() == 129280, "vocab_size == 129280");

  // 1. Verify all 30 pinned prompts (chat + thinking rendering + exact token IDs).
  for (const auto& p : golden["prompts"]) {
    const std::string id = p["id"].get<std::string>();
    const std::string text = p["prompt"].get<std::string>();
    DeepSeekMessage u;
    u.role = "user";
    u.content = text;

    EncodeOptions opts_chat;
    opts_chat.thinking_mode = ThinkingMode::Chat;
    std::string rendered_chat;
    ck.expect(encode_messages({u}, opts_chat, &rendered_chat, &err),
              "encode chat prompt " + id + ": " + err);
    ck.expect(rendered_chat == p["chat_rendered"].get<std::string>(),
              "chat_rendered match for " + id);

    std::vector<int32_t> chat_ids;
    ck.expect(tok.encode(rendered_chat, &chat_ids, &err), "tok chat " + id + ": " + err);
    ck.expect(chat_ids == p["chat_ids"].get<std::vector<int32_t>>(),
              "chat_ids match for " + id);

    EncodeOptions opts_think;
    opts_think.thinking_mode = ThinkingMode::Thinking;
    std::string rendered_think;
    ck.expect(encode_messages({u}, opts_think, &rendered_think, &err),
              "encode thinking prompt " + id + ": " + err);
    ck.expect(rendered_think == p["thinking_rendered"].get<std::string>(),
              "thinking_rendered match for " + id);

    std::vector<int32_t> think_ids;
    ck.expect(tok.encode(rendered_think, &think_ids, &err), "tok think " + id + ": " + err);
    ck.expect(think_ids == p["thinking_ids"].get<std::vector<int32_t>>(),
              "thinking_ids match for " + id);
  }

  // 2. Verify all tokenizer edge cases (UTF-8, digits, CJK/kana, punct, whitespace, added_tokens).
  for (size_t i = 0; i < golden["edge_cases"].size(); ++i) {
    const auto& ec = golden["edge_cases"][i];
    std::string input = ec["text"].get<std::string>();
    std::vector<int32_t> got_ids;
    ck.expect(tok.encode(input, &got_ids, &err), "edge encode #" + std::to_string(i));
    auto exp_ids = ec["ids"].get<std::vector<int32_t>>();
    if (!ck.expect(got_ids == exp_ids, "edge_ids #" + std::to_string(i))) {
      std::fprintf(stderr, "  input=%s got=%zu exp=%zu\n", input.c_str(), got_ids.size(), exp_ids.size());
    }
    ck.expect(tok.decode(got_ids, true) == ec["decoded_skip_special"].get<std::string>(),
              "edge decode(skip=true) #" + std::to_string(i));
    ck.expect(tok.decode(got_ids, false) == ec["decoded_keep_special"].get<std::string>(),
              "edge decode(skip=false) #" + std::to_string(i));
  }

  // 3. Verify all 5 official encoding/tests/test_input_{1..5}.json -> test_output_{1..5}.txt & token IDs.
  for (int idx = 1; idx <= 5; ++idx) {
    const std::string in_path = "/mnt/storage/models/DeepSeek-V4.1-Flash-1017/encoding/tests/test_input_" +
                                std::to_string(idx) + ".json";
    const std::string out_path = "/mnt/storage/models/DeepSeek-V4.1-Flash-1017/encoding/tests/test_output_" +
                                 std::to_string(idx) + ".txt";
    if (!fs::exists(in_path) || !fs::exists(out_path)) continue;
    const auto case_json = load_ordered_json(in_path);
    const std::string expected_txt = read_file_bytes(out_path);

    EncodeOptions opts;
    opts.thinking_mode = ThinkingMode::Chat;
    opts.allow_vision_placeholders = false;
    std::string rendered;
    err.clear();
    if (idx == 5) {
      // test_input_5 contains an image block: verify text-only mode rejects fail-closed first,
      // then enable placeholder mode for full encoding/tests parity.
      ck.expect(!encode_openai_case_json(case_json, opts, &rendered, &err),
                "test_input_5 image rejected in text-only mode");
      opts.allow_vision_placeholders = true;
      err.clear();
    }
    bool enc_ok = encode_openai_case_json(case_json, opts, &rendered, &err);
    ck.expect(enc_ok, "encode test_input_" + std::to_string(idx) + ": " + err);
    if (enc_ok) {
      ck.expect(rendered == expected_txt,
                "byte-identical render vs test_output_" + std::to_string(idx) + ".txt");
    } else {
      ck.expect(false, "skipped render check for test_input_" + std::to_string(idx));
    }

    std::vector<int32_t> got_ids;
    ck.expect(tok.encode(expected_txt, &got_ids, &err), "tok test_output_" + std::to_string(idx));
    ck.expect(got_ids == golden["encoding_test_outputs"][idx - 1]["ids"].get<std::vector<int32_t>>(),
              "token IDs vs golden test_output_" + std::to_string(idx));
  }

  // 4. Verify fail-closed capability checks (vision/image placeholders rejected before output).
  {
    DeepSeekMessage bad_tok;
    bad_tok.role = "user";
    bad_tok.content = "look at <｜deepseek_image｜>";
    std::string out_s = "sentinel";
    EncodeOptions opts;
    ck.expect(!encode_messages({bad_tok}, opts, &out_s, &err),
              "rejects user-supplied <｜deepseek_image｜>");
    ck.expect(out_s == "sentinel", "fail-closed output untouched on image token error");

    DeepSeekMessage bad_blk;
    bad_blk.role = "user";
    bad_blk.has_content_blocks = true;
    bad_blk.content_blocks.push_back({"image_url", "", "", {}, "file:///tmp/a.png"});
    ck.expect(!encode_messages({bad_blk}, opts, &out_s, &err),
              "rejects image_url block when allow_vision_placeholders == false");
  }

  // 5. Verify to_json_py spacing & key order preservation.
  {
    nlohmann::ordered_json j = nlohmann::ordered_json::object();
    j["z"] = 1;
    j["a"] = "中文";
    j["arr"] = nlohmann::ordered_json::array({true, 2});
    ck.expect(to_json_py(j) == "{\"z\": 1, \"a\": \"中文\", \"arr\": [true, 2]}",
              "to_json_py preserves key order, UTF-8, and Python separators");
  }

  // 6. Verify V4.1 DSML completion parser & chunked streaming parser (incl. cross-chunk splits).
  {
    const std::string thinking_dsml =
        "Let me look up both cities.\n"
        "</think>Sure, calling weather.\n\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"ops::get_weather\">\n"
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Boston</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls><｜end▁of▁sentence｜>";

    ParsedAssistantMessage parsed;
    ck.expect(parse_completion_text(thinking_dsml, ThinkingMode::Thinking, &parsed, &err),
              "parse_completion_text DSML thinking: " + err);
    ck.expect(parsed.reasoning_content == "Let me look up both cities.\n",
              "parsed reasoning_content");
    ck.expect(parsed.content == "Sure, calling weather.", "parsed content");
    ck.expect(parsed.tool_calls.size() == 1, "parsed 1 DSML tool call");
    if (parsed.tool_calls.size() == 1) {
      ck.expect(parsed.tool_calls[0].ns == "ops" && parsed.tool_calls[0].name == "get_weather",
                "DSML namespace::name split");
      ck.expect(parsed.tool_calls[0].arguments_json == "{\"city\": \"Boston\", \"days\": 3}",
                "DSML decoded arguments JSON");
    }

    // Stream in tiny 3-byte chunks splitting every tag boundary.
    DeepSeekStreamParser sp;
    sp.reset(ThinkingMode::Thinking);
    std::string acc_r, acc_c;
    std::vector<DsmlToolCall> acc_tc;
    bool finished = false;
    for (size_t pos = 0; pos < thinking_dsml.size(); pos += 3) {
      DeepSeekStreamDelta d;
      ck.expect(sp.feed_delta(thinking_dsml.substr(pos, 3), &d, &err), "stream feed: " + err);
      acc_r += d.reasoning_delta;
      acc_c += d.content_delta;
      acc_tc.insert(acc_tc.end(), d.tool_calls.begin(), d.tool_calls.end());
      if (d.finished) finished = true;
    }
    DeepSeekStreamDelta tail;
    ck.expect(sp.finish(&tail, &err), "stream finish: " + err);
    finished = finished || tail.finished;
    ck.expect(finished, "stream marked finished");
    ck.expect(acc_r == parsed.reasoning_content, "stream reasoning matches batch");
    ck.expect(acc_c == parsed.content, "stream content matches batch");
    ck.expect(acc_tc.size() == 1 && acc_tc[0].arguments_json == parsed.tool_calls[0].arguments_json,
              "stream DSML tool call matches batch");
  }

  return ck.finish("deepseek_text_test");
}
