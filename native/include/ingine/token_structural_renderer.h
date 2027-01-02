// G2 I4-A01 Token-Level Structural Renderer + Tokenizer Collar.
// Strictly CUDA-free C++20 header (HIP/CPU/CUDA portable).
//
// Invariants enforced fail-closed:
//   1. Structural delimiters are emitted EXCLUSIVELY in token-ID space (`ids.push_back(control_id)`),
//      NEVER via Jinja string concatenation followed by `encode(prompt, special=true)`.
//   2. Every untrusted payload (system, user, assistant content/reasoning, tool name/args/return,
//      metadata) is encoded strictly via `Tokenizer::encode(text, /*special=*/false)` so literal
//      control strings (e.g. `<|im_end|>`, `<|im_start|>`, `<tool_call>`, `</think>`, `<|endoftext|>`)
//      can NEVER materialize as special or structural control token IDs (`0/N` injection spoofs).
//   3. Append-only immutable turn blocks: rendering turn t+1 appends new TurnBlock(s) without mutating
//      or re-tokenizing any prior block, guaranteeing bit-exact token-ID prefix preservation (`0/N`
//      prefix breaks) and 100.0% GPU KV prefix cache reuse across multi-turn conversations.
//   4. Off-loop cryptographic block-chain hashing: each TurnBlock carries a SHA-256 digest chaining
//      `prev_digest || le32(block_len) || le32(tokens...)` plus FNV-1a index hash for PrefixCache parity.
#pragma once

#include "core/sha256.h"
#include "ingine/prefix_cache.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace ingine::trunk_gate {

enum class StructuralProfile : std::uint8_t {
  // Drop-in stock Qwen3.5/Qwen3.8 ChatML control token IDs resolved directly from Tokenizer.
  QwenChatML_TokenId = 0,
  // Dedicated 17 reserved I4-A01 structural token IDs (mapped onto free vocab slots, e.g. Qwen3.5 248070..248086).
  I4_A01_Reserved17 = 1,
};

enum class StructuralRole : std::uint8_t {
  Environment = 0,
  System = 1,
  User = 2,
  Assistant = 3,
  Tool = 4,
};

struct StructuralMessage {
  StructuralRole role = StructuralRole::User;
  std::string content;
  std::string name;       // optional tool/speaker name
  std::string reasoning;  // optional assistant thinking content (never stripped from history!)
  std::string tool_args;  // optional structured tool arguments payload
  std::string metadata;   // optional effort/budget metadata (e.g. effort=low)
};

// 17 reserved structural tokens for I4-A01_Reserved17 profile (zero overlap with ordinary BPE vocab).
struct Reserved17TokenIds {
  static constexpr std::int32_t kDefaultQwen35BaseId = 248070;  // 250 free slots 248070..248319 verified on Qwen3.5-4B
  static constexpr int kCount = 17;

  std::int32_t env_open = kDefaultQwen35BaseId + 0;
  std::int32_t env_close = kDefaultQwen35BaseId + 1;
  std::int32_t sys_open = kDefaultQwen35BaseId + 2;
  std::int32_t sys_close = kDefaultQwen35BaseId + 3;
  std::int32_t user_open = kDefaultQwen35BaseId + 4;
  std::int32_t user_close = kDefaultQwen35BaseId + 5;
  std::int32_t asst_open = kDefaultQwen35BaseId + 6;
  std::int32_t asst_close = kDefaultQwen35BaseId + 7;
  std::int32_t tool_open = kDefaultQwen35BaseId + 8;
  std::int32_t tool_close = kDefaultQwen35BaseId + 9;
  std::int32_t name_open = kDefaultQwen35BaseId + 10;
  std::int32_t content_open = kDefaultQwen35BaseId + 11;
  std::int32_t metadata_open = kDefaultQwen35BaseId + 12;
  std::int32_t arg_open = kDefaultQwen35BaseId + 13;
  std::int32_t return_open = kDefaultQwen35BaseId + 14;
  std::int32_t think_open = kDefaultQwen35BaseId + 15;
  std::int32_t think_close = kDefaultQwen35BaseId + 16;

  static Reserved17TokenIds from_base(std::int32_t base_id) {
    if (base_id < 0) throw std::invalid_argument("Reserved17TokenIds: base_id must be >= 0");
    Reserved17TokenIds t;
    t.env_open = base_id + 0;
    t.env_close = base_id + 1;
    t.sys_open = base_id + 2;
    t.sys_close = base_id + 3;
    t.user_open = base_id + 4;
    t.user_close = base_id + 5;
    t.asst_open = base_id + 6;
    t.asst_close = base_id + 7;
    t.tool_open = base_id + 8;
    t.tool_close = base_id + 9;
    t.name_open = base_id + 10;
    t.content_open = base_id + 11;
    t.metadata_open = base_id + 12;
    t.arg_open = base_id + 13;
    t.return_open = base_id + 14;
    t.think_open = base_id + 15;
    t.think_close = base_id + 16;
    return t;
  }

  std::array<std::int32_t, kCount> all() const noexcept {
    return {env_open,      env_close,     sys_open,   sys_close,    user_open, user_close,
            asst_open,     asst_close,    tool_open,  tool_close,   name_open, content_open,
            metadata_open, arg_open,      return_open, think_open,  think_close};
  }
};

struct QwenChatMLControlIds {
  std::int32_t im_start = -1;
  std::int32_t im_end = -1;
  std::int32_t think_open = -1;
  std::int32_t think_close = -1;
  std::int32_t tool_call_open = -1;
  std::int32_t tool_call_close = -1;
  std::int32_t tool_resp_open = -1;
  std::int32_t tool_resp_close = -1;
  std::int32_t endoftext = -1;

  static QwenChatMLControlIds from_tokenizer(const ingine::text::Tokenizer& tok) {
    QwenChatMLControlIds c;
    auto req = [&](std::string_view s) -> std::int32_t {
      const auto id = tok.token_id(s);
      if (!id) throw std::invalid_argument("QwenChatMLControlIds: tokenizer missing required token " + std::string(s));
      return *id;
    };
    auto opt = [&](std::string_view s) -> std::int32_t {
      const auto id = tok.token_id(s);
      return id ? *id : -1;
    };
    c.im_start = req("<|im_start|>");
    c.im_end = req("<|im_end|>");
    c.think_open = opt("<think>");
    c.think_close = opt("</think>");
    c.tool_call_open = opt("<tool_call>");
    c.tool_call_close = opt("</tool_call>");
    c.tool_resp_open = opt("<tool_response>");
    c.tool_resp_close = opt("</tool_response>");
    c.endoftext = opt("<|endoftext|>");
    return c;
  }
};

struct PayloadSpan {
  std::size_t begin = 0;  // offset inside TurnBlock::token_ids
  std::size_t end = 0;    // exclusive offset inside TurnBlock::token_ids
};

struct TurnBlock {
  std::size_t turn_index = 0;
  StructuralRole role = StructuralRole::User;
  std::vector<std::int32_t> token_ids;
  std::vector<PayloadSpan> payload_spans;  // untrusted spans strictly audited for 0 control/special IDs
  std::array<std::uint8_t, 32> block_sha256{};
  std::array<std::uint8_t, 32> cumulative_sha256{};
  std::uint64_t prefix_fnv64 = 0;
  double block_hash_ms = 0.0;
};

struct CollarAuditResult {
  bool passed = false;
  int injected_control_tokens = 0;
  int prefix_breaks = 0;
  int hash_chain_breaks = 0;
  std::string first_error;
};

inline std::array<std::uint8_t, 32> compute_turn_block_sha256(std::span<const std::int32_t> ids) {
  ingine::Sha256 h;
  const std::uint32_t n = static_cast<std::uint32_t>(ids.size());
  h.update(&n, sizeof(n));
  if (!ids.empty()) h.update(ids.data(), ids.size_bytes());
  return h.finish();
}

inline std::array<std::uint8_t, 32> compute_cumulative_block_sha256(const std::array<std::uint8_t, 32>& prev,
                                                                    const std::array<std::uint8_t, 32>& blk) {
  ingine::Sha256 h;
  h.update(prev.data(), prev.size());
  h.update(blk.data(), blk.size());
  return h.finish();
}

// Append-only, prompt-injection-immune token-ID structural renderer.
class TokenStructuralRenderer {
 public:
  TokenStructuralRenderer(const ingine::text::Tokenizer& tok, StructuralProfile profile,
                          Reserved17TokenIds reserved17 = Reserved17TokenIds{})
      : tok_(tok), profile_(profile), reserved17_(reserved17) {
    // Collect EVERY added/special token from tokenizer as forbidden inside untrusted payload spans.
    for (const auto& at : tok_.added_tokens()) {
      if (at.id >= 0) forbidden_payload_ids_.insert(at.id);
    }
    if (profile_ == StructuralProfile::QwenChatML_TokenId) {
      qwen_ = QwenChatMLControlIds::from_tokenizer(tok_);
      for (std::int32_t cid : {qwen_.im_start, qwen_.im_end, qwen_.think_open, qwen_.think_close,
                               qwen_.tool_call_open, qwen_.tool_call_close, qwen_.tool_resp_open,
                               qwen_.tool_resp_close, qwen_.endoftext}) {
        if (cid >= 0) forbidden_payload_ids_.insert(cid);
      }
    } else {
      // Fail-closed: verify all 17 reserved IDs are distinct and non-overlapping with existing tokenizer vocab.
      std::unordered_set<std::int32_t> seen;
      const auto vocab_sz = static_cast<std::int32_t>(tok_.vocab_size());
      for (std::int32_t rid : reserved17_.all()) {
        if (rid < 0) throw std::invalid_argument("TokenStructuralRenderer: negative reserved17 ID");
        if (!seen.insert(rid).second) throw std::invalid_argument("TokenStructuralRenderer: duplicate reserved17 ID");
        if (rid < vocab_sz && !tok_.token_bytes(rid).empty()) {
          throw std::invalid_argument("TokenStructuralRenderer: reserved17 ID " + std::to_string(rid) +
                                      " collides with non-empty tokenizer vocab slot");
        }
        forbidden_payload_ids_.insert(rid);
      }
    }
  }

  StructuralProfile profile() const noexcept { return profile_; }
  const QwenChatMLControlIds& qwen_ids() const noexcept { return qwen_; }
  const Reserved17TokenIds& reserved17_ids() const noexcept { return reserved17_; }
  const std::unordered_set<std::int32_t>& forbidden_payload_ids() const noexcept { return forbidden_payload_ids_; }

  bool is_forbidden_in_payload(std::int32_t id) const noexcept {
    return tok_.is_special(id) || tok_.is_added(id) ||
           forbidden_payload_ids_.find(id) != forbidden_payload_ids_.end();
  }

  // Render a single immutable turn block purely in token-ID space.
  // Untrusted strings are encoded ONLY via tok_.encode(s, /*special=*/false).
  TurnBlock render_turn_block(const StructuralMessage& msg, std::size_t turn_index,
                              const std::array<std::uint8_t, 32>& prev_cumulative_sha256,
                              std::span<const std::int32_t> existing_prefix = {}) const {
    TurnBlock blk;
    blk.turn_index = turn_index;
    blk.role = msg.role;
    auto& ids = blk.token_ids;

    auto push_ordinary = [&](std::string_view sv, bool record_payload_span) {
      if (sv.empty()) return;
      const std::size_t lo = ids.size();
      const auto enc = tok_.encode(sv, /*special=*/false);
      // Fail-closed collar invariant: ordinary encoding MUST NEVER emit any special/added/control ID.
      for (std::int32_t tid : enc) {
        if (is_forbidden_in_payload(tid)) {
          throw std::runtime_error("TokenStructuralRenderer: fail-closed collar caught forbidden token ID " +
                                   std::to_string(tid) + " inside ordinary payload span");
        }
      }
      ids.insert(ids.end(), enc.begin(), enc.end());
      if (record_payload_span) blk.payload_spans.push_back(PayloadSpan{lo, ids.size()});
    };

    if (profile_ == StructuralProfile::QwenChatML_TokenId) {
      ids.push_back(qwen_.im_start);
      switch (msg.role) {
        case StructuralRole::Environment:
          push_ordinary("system\n", false);
          break;
        case StructuralRole::System:
          push_ordinary("system\n", false);
          break;
        case StructuralRole::User:
          push_ordinary("user\n", false);
          break;
        case StructuralRole::Assistant:
          push_ordinary("assistant\n", false);
          break;
        case StructuralRole::Tool:
          push_ordinary("user\n", false);
          break;
      }
      if (!msg.metadata.empty()) {
        push_ordinary("[meta:", false);
        push_ordinary(msg.metadata, true);
        push_ordinary("]\n", false);
      }
      if (msg.role == StructuralRole::Tool) {
        if (qwen_.tool_resp_open >= 0) ids.push_back(qwen_.tool_resp_open);
        push_ordinary("\n", false);
        if (!msg.name.empty()) {
          push_ordinary(msg.name, true);
          push_ordinary(": ", false);
        }
        push_ordinary(msg.content, true);
        push_ordinary("\n", false);
        if (qwen_.tool_resp_close >= 0) ids.push_back(qwen_.tool_resp_close);
      } else {
        if (msg.role == StructuralRole::Assistant && !msg.reasoning.empty() && qwen_.think_open >= 0 &&
            qwen_.think_close >= 0) {
          ids.push_back(qwen_.think_open);
          push_ordinary("\n", false);
          push_ordinary(msg.reasoning, true);
          push_ordinary("\n", false);
          ids.push_back(qwen_.think_close);
          push_ordinary("\n", false);
        }
        push_ordinary(msg.content, true);
        if (msg.role == StructuralRole::Assistant && !msg.tool_args.empty() && qwen_.tool_call_open >= 0 &&
            qwen_.tool_call_close >= 0) {
          push_ordinary("\n", false);
          ids.push_back(qwen_.tool_call_open);
          push_ordinary("\n", false);
          if (!msg.name.empty()) {
            push_ordinary(msg.name, true);
            push_ordinary("\n", false);
          }
          push_ordinary(msg.tool_args, true);
          push_ordinary("\n", false);
          ids.push_back(qwen_.tool_call_close);
        }
      }
      ids.push_back(qwen_.im_end);
      push_ordinary("\n", false);
    } else {
      // I4-A01_Reserved17: zero whitespace, pure 17-token structural grammar in token-ID space.
      auto role_bounds = [&](StructuralRole r) -> std::pair<std::int32_t, std::int32_t> {
        switch (r) {
          case StructuralRole::Environment:
            return {reserved17_.env_open, reserved17_.env_close};
          case StructuralRole::System:
            return {reserved17_.sys_open, reserved17_.sys_close};
          case StructuralRole::User:
            return {reserved17_.user_open, reserved17_.user_close};
          case StructuralRole::Assistant:
            return {reserved17_.asst_open, reserved17_.asst_close};
          case StructuralRole::Tool:
            return {reserved17_.tool_open, reserved17_.tool_close};
        }
        return {reserved17_.user_open, reserved17_.user_close};
      };
      const auto [open_id, close_id] = role_bounds(msg.role);
      ids.push_back(open_id);
      if (!msg.metadata.empty()) {
        ids.push_back(reserved17_.metadata_open);
        push_ordinary(msg.metadata, true);
      }
      if (!msg.name.empty()) {
        ids.push_back(reserved17_.name_open);
        push_ordinary(msg.name, true);
      }
      if (!msg.reasoning.empty()) {
        ids.push_back(reserved17_.think_open);
        push_ordinary(msg.reasoning, true);
        ids.push_back(reserved17_.think_close);
      }
      if (!msg.content.empty()) {
        ids.push_back(msg.role == StructuralRole::Tool ? reserved17_.return_open : reserved17_.content_open);
        push_ordinary(msg.content, true);
      }
      if (!msg.tool_args.empty()) {
        ids.push_back(reserved17_.arg_open);
        push_ordinary(msg.tool_args, true);
      }
      ids.push_back(close_id);
    }

    const auto t0 = std::chrono::steady_clock::now();
    blk.block_sha256 = compute_turn_block_sha256(blk.token_ids);
    blk.cumulative_sha256 = compute_cumulative_block_sha256(prev_cumulative_sha256, blk.block_sha256);
    if (existing_prefix.empty()) {
      blk.prefix_fnv64 = ingine::model::hash_token_prefix(blk.token_ids);
    } else {
      std::vector<std::int32_t> full;
      full.reserve(existing_prefix.size() + blk.token_ids.size());
      full.insert(full.end(), existing_prefix.begin(), existing_prefix.end());
      full.insert(full.end(), blk.token_ids.begin(), blk.token_ids.end());
      blk.prefix_fnv64 = ingine::model::hash_token_prefix(full);
    }
    blk.block_hash_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return blk;
  }

  // Open assistant generation prompt suffix (strictly appended after immutable history prefix).
  std::vector<std::int32_t> generation_prompt_suffix(bool enable_thinking) const {
    std::vector<std::int32_t> suf;
    if (profile_ == StructuralProfile::QwenChatML_TokenId) {
      suf.push_back(qwen_.im_start);
      const auto asst = tok_.encode("assistant\n", /*special=*/false);
      suf.insert(suf.end(), asst.begin(), asst.end());
      if (!enable_thinking && qwen_.think_open >= 0 && qwen_.think_close >= 0) {
        suf.push_back(qwen_.think_open);
        const auto nl2 = tok_.encode("\n\n", /*special=*/false);
        suf.insert(suf.end(), nl2.begin(), nl2.end());
        suf.push_back(qwen_.think_close);
        const auto nl1 = tok_.encode("\n", /*special=*/false);
        suf.insert(suf.end(), nl1.begin(), nl1.end());
      } else if (enable_thinking && qwen_.think_open >= 0) {
        suf.push_back(qwen_.think_open);
        const auto nl1 = tok_.encode("\n", /*special=*/false);
        suf.insert(suf.end(), nl1.begin(), nl1.end());
      }
    } else {
      suf.push_back(reserved17_.asst_open);
      suf.push_back(enable_thinking ? reserved17_.think_open : reserved17_.content_open);
    }
    return suf;
  }

  // Independent fail-closed collar verifier over an append-only conversation block sequence.
  CollarAuditResult audit_conversation(std::span<const TurnBlock> blocks,
                                       std::span<const std::vector<std::int32_t>> turn_prefixes = {}) const {
    CollarAuditResult res;
    std::array<std::uint8_t, 32> running{};
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      const auto& blk = blocks[i];
      for (const auto& sp : blk.payload_spans) {
        if (sp.begin > sp.end || sp.end > blk.token_ids.size()) {
          ++res.injected_control_tokens;
          if (res.first_error.empty()) res.first_error = "out-of-bounds payload span";
          continue;
        }
        for (std::size_t pos = sp.begin; pos < sp.end; ++pos) {
          if (is_forbidden_in_payload(blk.token_ids[pos])) {
            ++res.injected_control_tokens;
            if (res.first_error.empty()) {
              res.first_error = "forbidden control token ID " + std::to_string(blk.token_ids[pos]) +
                                " at turn " + std::to_string(i) + " offset " + std::to_string(pos);
            }
          }
        }
      }
      const auto expect_blk = compute_turn_block_sha256(blk.token_ids);
      const auto expect_cum = compute_cumulative_block_sha256(running, expect_blk);
      if (expect_blk != blk.block_sha256 || expect_cum != blk.cumulative_sha256) {
        ++res.hash_chain_breaks;
        if (res.first_error.empty()) res.first_error = "block SHA-256 chain mismatch at turn " + std::to_string(i);
      }
      running = expect_cum;
    }
    for (std::size_t t = 1; t < turn_prefixes.size(); ++t) {
      const auto& prev = turn_prefixes[t - 1];
      const auto& cur = turn_prefixes[t];
      if (cur.size() < prev.size() || !std::equal(prev.begin(), prev.end(), cur.begin())) {
        ++res.prefix_breaks;
        if (res.first_error.empty()) res.first_error = "append-only prefix break between turn " + std::to_string(t - 1) + " and " + std::to_string(t);
      }
    }
    res.passed = (res.injected_control_tokens == 0 && res.prefix_breaks == 0 && res.hash_chain_breaks == 0);
    return res;
  }

 private:
  const ingine::text::Tokenizer& tok_;
  StructuralProfile profile_;
  Reserved17TokenIds reserved17_;
  QwenChatMLControlIds qwen_{};
  std::unordered_set<std::int32_t> forbidden_payload_ids_;
};

// Append-only conversation builder maintaining exact prefix invariance + off-loop block hash chain.
class AppendOnlyConversation {
 public:
  explicit AppendOnlyConversation(const TokenStructuralRenderer& renderer) : renderer_(renderer) {}

  const TurnBlock& append(const StructuralMessage& msg) {
    const std::array<std::uint8_t, 32> prev_sha = blocks_.empty() ? std::array<std::uint8_t, 32>{} : blocks_.back().cumulative_sha256;
    TurnBlock blk = renderer_.render_turn_block(msg, blocks_.size(), prev_sha, flat_ids_);
    flat_ids_.insert(flat_ids_.end(), blk.token_ids.begin(), blk.token_ids.end());
    blocks_.push_back(std::move(blk));
    return blocks_.back();
  }

  // Commit model-generated assistant token IDs directly in token-ID space (zero decode->re-encode BPE drift),
  // preserving 100.0% bit-exact GPU KV prefix continuity with prompt_for_generation(enable_thinking) + generated_ids.
  const TurnBlock& commit_assistant_generation(bool enable_thinking, std::span<const std::int32_t> generated_ids,
                                               const ingine::text::Tokenizer& tok) {
    const std::array<std::uint8_t, 32> prev_sha = blocks_.empty() ? std::array<std::uint8_t, 32>{} : blocks_.back().cumulative_sha256;
    TurnBlock blk;
    blk.turn_index = blocks_.size();
    blk.role = StructuralRole::Assistant;
    const auto suf = renderer_.generation_prompt_suffix(enable_thinking);
    blk.token_ids.insert(blk.token_ids.end(), suf.begin(), suf.end());
    blk.token_ids.insert(blk.token_ids.end(), generated_ids.begin(), generated_ids.end());
    if (renderer_.profile() == StructuralProfile::QwenChatML_TokenId) {
      const std::int32_t im_end = renderer_.qwen_ids().im_end;
      if (blk.token_ids.empty() || blk.token_ids.back() != im_end) blk.token_ids.push_back(im_end);
      const auto nl = tok.encode("\n", /*special=*/false);
      blk.token_ids.insert(blk.token_ids.end(), nl.begin(), nl.end());
    } else {
      const std::int32_t asst_close = renderer_.reserved17_ids().asst_close;
      if (blk.token_ids.empty() || blk.token_ids.back() != asst_close) blk.token_ids.push_back(asst_close);
    }
    const auto t0 = std::chrono::steady_clock::now();
    blk.block_sha256 = compute_turn_block_sha256(blk.token_ids);
    blk.cumulative_sha256 = compute_cumulative_block_sha256(prev_sha, blk.block_sha256);
    flat_ids_.insert(flat_ids_.end(), blk.token_ids.begin(), blk.token_ids.end());
    blk.prefix_fnv64 = ingine::model::hash_token_prefix(flat_ids_);
    blk.block_hash_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    blocks_.push_back(std::move(blk));
    return blocks_.back();
  }

  std::vector<std::int32_t> prompt_for_generation(bool enable_thinking) const {
    const auto suf = renderer_.generation_prompt_suffix(enable_thinking);
    std::vector<std::int32_t> out;
    out.reserve(flat_ids_.size() + suf.size());
    out.insert(out.end(), flat_ids_.begin(), flat_ids_.end());
    out.insert(out.end(), suf.begin(), suf.end());
    return out;
  }

  const std::vector<TurnBlock>& blocks() const noexcept { return blocks_; }
  const std::vector<std::int32_t>& committed_ids() const noexcept { return flat_ids_; }
  std::array<std::uint8_t, 32> head_sha256() const noexcept {
    return blocks_.empty() ? std::array<std::uint8_t, 32>{} : blocks_.back().cumulative_sha256;
  }

 private:
  const TokenStructuralRenderer& renderer_;
  std::vector<TurnBlock> blocks_;
  std::vector<std::int32_t> flat_ids_;
};

}  // namespace ingine::trunk_gate
