// SPDX-License-Identifier: Apache-2.0
#include "serve/lfg_bestfit.h"

#include "core/sha256.h"
#include "serve/auto_scale_router.h"
#include "serve/openai.h"
#include "serve/verified_ledger_bridge.h"

#include <httplib.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ingine::serve {
namespace {

std::string to_lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
  return out;
}

std::string trim_ascii(std::string_view s) {
  std::size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  std::size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

std::string normalize_key_token(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    char lc = static_cast<char>(std::tolower(c));
    out.push_back(lc == '-' ? '_' : lc);
  }
  return out;
}

std::string truncate_utf8_safe(std::string_view s, std::size_t max_bytes) {
  if (s.size() <= max_bytes) return std::string(s);
  std::size_t cut = max_bytes;
  while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) --cut;
  return std::string(s.substr(0, cut));
}

// Preserves both head and tail when truncating long candidates so final answers at the end are not lost.
std::string truncate_head_tail_utf8_safe(std::string_view s, std::size_t max_bytes) {
  if (s.size() <= max_bytes) return std::string(s);
  constexpr std::string_view kSep = "\n...[truncated]...\n";
  if (max_bytes <= kSep.size() + 16u) return truncate_utf8_safe(s, max_bytes);
  const std::size_t half = (max_bytes - kSep.size()) / 2u;
  std::size_t head_end = half;
  while (head_end > 0 && (static_cast<unsigned char>(s[head_end]) & 0xC0u) == 0x80u) --head_end;
  std::size_t tail_start = s.size() - half;
  while (tail_start < s.size() && (static_cast<unsigned char>(s[tail_start]) & 0xC0u) == 0x80u) ++tail_start;
  std::string out;
  out.reserve(head_end + kSep.size() + (s.size() - tail_start));
  out.append(s.substr(0, head_end));
  out.append(kSep);
  out.append(s.substr(tail_start));
  return out;
}

bool is_valid_ipv4_127(std::string_view host) noexcept {
  int octets = 0;
  std::size_t pos = 0;
  while (pos <= host.size()) {
    const std::size_t dot = host.find('.', pos);
    const std::string_view part =
        (dot == std::string_view::npos) ? host.substr(pos) : host.substr(pos, dot - pos);
    if (part.empty() || part.size() > 3u) return false;
    int val = 0;
    for (char c : part) {
      if (c < '0' || c > '9') return false;
      val = val * 10 + (c - '0');
    }
    if (val > 255) return false;
    if (octets == 0 && val != 127) return false;
    ++octets;
    if (dot == std::string_view::npos) break;
    pos = dot + 1;
  }
  return octets == 4;
}

std::string completions_path_for(const ParsedUpstreamUrl& u) {
  if (u.base_path.empty()) return "/v1/chat/completions";
  if (u.base_path.size() >= 3u && u.base_path.compare(u.base_path.size() - 3u, 3u, "/v1") == 0) {
    return u.base_path + "/chat/completions";
  }
  return u.base_path + "/v1/chat/completions";
}

std::unique_ptr<httplib::Client> make_lfg_http_client(const ParsedUpstreamUrl& u, const LfgEndpoint& ep,
                                                        std::size_t max_payload_bytes) {
  std::string scheme_host_port = u.scheme + "://" + u.host;
  if (u.port > 0) scheme_host_port += ":" + std::to_string(u.port);
  auto cli = std::make_unique<httplib::Client>(scheme_host_port);
  const int c_ms = std::max(100, ep.connect_timeout_ms);
  const int r_ms = std::max(250, ep.read_timeout_ms);
  cli->set_connection_timeout(c_ms / 1000, (c_ms % 1000) * 1000);
  cli->set_read_timeout(r_ms / 1000, (r_ms % 1000) * 1000);
  cli->set_write_timeout(c_ms / 1000, (c_ms % 1000) * 1000);
  cli->set_max_timeout(static_cast<time_t>(c_ms) + static_cast<time_t>(r_ms));
  cli->set_follow_location(false);
  cli->set_payload_max_length(max_payload_bytes);
  cli->set_keep_alive(false);
  return cli;
}

// Streaming POST with hard pre-buffer response byte cap (prevents 100 MiB OOM buffering even on non-200 replies).
struct BoundedHttpResponse {
  bool transport_ok = false;
  bool payload_too_large = false;
  int status = 0;
  std::string body;
};

BoundedHttpResponse post_json_bounded(httplib::Client& cli, const std::string& path, const httplib::Headers& hdrs,
                                      const std::string& payload, std::size_t max_response_bytes) {
  BoundedHttpResponse out;
  httplib::Request req;
  req.method = "POST";
  req.path = path;
  req.headers = hdrs;
  req.headers.emplace("Content-Type", "application/json");
  req.body = payload;
  req.start_time_ = std::chrono::steady_clock::now();
  req.response_handler = [&](const httplib::Response& resp) -> bool {
    out.status = resp.status;
    if (resp.has_header("Content-Length")) {
      try {
        const auto cl = std::stoull(resp.get_header_value("Content-Length"));
        if (cl > max_response_bytes) {
          out.payload_too_large = true;
          return false;
        }
      } catch (const std::exception&) {
      }
    }
    return true;
  };
  req.content_receiver = [&](const char* data, std::size_t len, std::uint64_t /*offset*/,
                             std::uint64_t /*total*/) -> bool {
    if (out.body.size() + len > max_response_bytes) {
      out.payload_too_large = true;
      return false;
    }
    out.body.append(data, len);
    return true;
  };
  httplib::Response res;
  httplib::Error err = httplib::Error::Success;
  const bool ok = cli.send(req, res, err);
  if (out.payload_too_large) return out;
  if (!ok) return out;
  out.transport_ok = true;
  out.status = res.status;
  return out;
}

// Strict iterative nesting-depth guard preventing stack overflow on pathological JSON payloads.
void check_json_depth_iterative(std::string_view text, int max_depth) {
  int depth = 0;
  bool in_str = false;
  bool esc = false;
  for (char c : text) {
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
    } else if (c == '{' || c == '[') {
      if (++depth > max_depth) {
        throw std::invalid_argument("JSON nesting depth exceeds maximum allowed (" + std::to_string(max_depth) + ")");
      }
    } else if (c == '}' || c == ']') {
      if (depth > 0) --depth;
    }
  }
}

void check_json_finite_iterative(const Json& root) {
  std::vector<const Json*> stack;
  stack.push_back(&root);
  while (!stack.empty()) {
    const Json* cur = stack.back();
    stack.pop_back();
    if (cur->is_number_float()) {
      if (!std::isfinite(cur->get<double>())) {
        throw std::invalid_argument("JSON contains non-finite floating-point value");
      }
    } else if (cur->is_array()) {
      for (const Json& elem : *cur) stack.push_back(&elem);
    } else if (cur->is_object()) {
      for (const auto& [_, val] : cur->items()) stack.push_back(&val);
    }
  }
}

bool is_ident_char(char c) noexcept {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-' || c == ':';
}

bool is_word_boundary(std::string_view s, std::size_t idx) noexcept {
  if (idx >= s.size()) return true;
  const unsigned char c = static_cast<unsigned char>(s[idx]);
  return !(std::isalnum(c) || c == '_');
}

// Classifies a single critic token into +1 (pass), -1 (fail), or 0 (unrecognized).
int classify_critic_token(std::string_view raw) noexcept {
  std::string s = to_lower_ascii(trim_ascii(raw));
  while (!s.empty() && std::ispunct(static_cast<unsigned char>(s.back()))) s.pop_back();
  while (!s.empty() && std::ispunct(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
  if (s.empty()) return 0;
  if (s == "pass" || s == "yes" || s == "ok" || s == "valid" || s == "correct" || s == "true" || s == "1" ||
      s == "p") {
    return +1;
  }
  if (s == "fail" || s == "no" || s == "err" || s == "error" || s == "wrong" || s == "false" || s == "0" ||
      s == "f" || s == "invalid") {
    return -1;
  }
  return 0;
}

std::uint64_t derive_retry_seed(std::optional<std::uint64_t> base_seed, std::span<const std::int32_t> prompt_ids,
                                int attempt_index, std::string_view poke_tag) {
  std::string buf;
  buf.reserve(64u + prompt_ids.size() * sizeof(std::int32_t));
  buf.append("atlas-lfg-v1-bestfit-seed:");
  buf.append(std::to_string(base_seed.value_or(0x9e3779b97f4a7c15ull)));
  buf.push_back(':');
  buf.append(std::to_string(attempt_index));
  buf.push_back(':');
  buf.append(poke_tag);
  buf.push_back(':');
  if (!prompt_ids.empty()) {
    const std::size_t off = buf.size();
    buf.resize(off + prompt_ids.size() * sizeof(std::int32_t));
    std::memcpy(buf.data() + off, prompt_ids.data(), prompt_ids.size() * sizeof(std::int32_t));
  }
  const auto digest = ingine::sha256_bytes(buf.data(), buf.size());
  std::uint64_t seed = 0;
  for (int i = 0; i < 8; ++i) {
    seed = (seed << 8u) | static_cast<std::uint64_t>(digest[static_cast<std::size_t>(i)]);
  }
  return seed;
}

Json prepare_sanitized_escalate_body(const Json& incoming_body, const LfgEndpoint& escalate_ep) {
  Json out = incoming_body;
  // Preserve "persona" across escalation (INT-001 R3 MIN #7); strip only server-internal routing/debug keys.
  for (const char* internal_key :
       {"lfg_bestfit", "qsa_widen", "recall_mode", "recall_namespace", "policy", "atlas_policy",
        "ingine_return_first_logits_b64", "auto_scale_tier", "ledger_escalate", "bridge_mode",
        "verified_ledger_context", "thermal_heatmap_context", "lace_steering", "dual_polarity_state", "state_id",
        "ngram_draft", "stream_options"}) {
    out.erase(internal_key);
  }
  if (!escalate_ep.model_override.empty()) {
    out["model"] = escalate_ep.model_override;
  }
  out["stream"] = false;
  return out;
}

}  // namespace

const char* to_string(LfgVerifierMode mode) noexcept {
  switch (mode) {
    case LfgVerifierMode::NonEmpty: return "non_empty";
    case LfgVerifierMode::JsonObject: return "json_object";
    case LfgVerifierMode::Contains: return "contains";
    case LfgVerifierMode::ExactMatch: return "exact_match";
    case LfgVerifierMode::CodeBalanced: return "code_balanced";
    case LfgVerifierMode::CallEndCallBalanced: return "call_end_call";
    case LfgVerifierMode::LedgerConsistent: return "ledger_consistent";
  }
  return "non_empty";
}

LfgVerifierMode parse_lfg_verifier_mode(std::string_view raw) {
  const std::string s = normalize_key_token(raw);
  if (s == "non_empty") return LfgVerifierMode::NonEmpty;
  if (s == "json_object") return LfgVerifierMode::JsonObject;
  if (s == "contains") return LfgVerifierMode::Contains;
  if (s == "exact_match") return LfgVerifierMode::ExactMatch;
  if (s == "code_balanced") return LfgVerifierMode::CodeBalanced;
  if (s == "call_end_call" || s == "call_end_call_balanced") return LfgVerifierMode::CallEndCallBalanced;
  if (s == "ledger_consistent") return LfgVerifierMode::LedgerConsistent;
  throw std::invalid_argument(
      "unknown lfg_bestfit.verifier.mode '" + std::string(raw) +
      "' (expected 'non_empty', 'json_object', 'contains', 'exact_match', 'code_balanced', 'call_end_call', or "
      "'ledger_consistent')");
}

const char* to_string(LfgSparsePokeMode mode) noexcept {
  switch (mode) {
    case LfgSparsePokeMode::Off: return "off";
    case LfgSparsePokeMode::T1: return "t1";
    case LfgSparsePokeMode::T4: return "t4";
    case LfgSparsePokeMode::T1T4: return "t1_t4";
  }
  return "t1_t4";
}

LfgSparsePokeMode parse_lfg_sparse_poke_mode(std::string_view raw) {
  const std::string s = normalize_key_token(raw);
  if (s == "off" || s == "none") return LfgSparsePokeMode::Off;
  if (s == "t1") return LfgSparsePokeMode::T1;
  if (s == "t4") return LfgSparsePokeMode::T4;
  if (s == "t1_t4" || s == "t1t4" || s == "t1/t4") return LfgSparsePokeMode::T1T4;
  throw std::invalid_argument("invalid lfg_bestfit sparse_poke mode '" + std::string(raw) +
                              "' (expected 't1_t4', 't1', 't4', or 'off')");
}

std::optional<LfgBrinedNogoodMatch> match_lfg_brined_nogood_key(std::string_view key) noexcept {
  const std::string k = normalize_key_token(key);
  if (k == "residual_sft_adapter" || k == "sft_adapter" || k == "small_n_sft" || k == "p_def95") {
    return LfgBrinedNogoodMatch{
        "NOGOOD-LFG-01",
        "small-N residual SFT adapters are excluded by Brine Pool NOGOOD-LFG-01; keep verifier decoupled from weights"};
  }
  if (k == "mode_b_rl" || k == "flat_band_rl" || k == "generator_rl" || k == "fb_lfg_v5") {
    return LfgBrinedNogoodMatch{
        "NOGOOD-LFG-02",
        "small-N Mode-B flat-band generator RL/SFT is excluded by Brine Pool NOGOOD-LFG-02; use Mode-A filtering only"};
  }
  if (k == "jenga_excision" || k == "dead_span_excision" || k == "mid_stream_kv_excision" || k == "kv_excision") {
    return LfgBrinedNogoodMatch{
        "NOGOOD-LFG-03",
        "mid-stream Jenga dead-span KV excision is excluded by Brine Pool NOGOOD-LFG-03"};
  }
  if (k == "sub_prompt_kv_eviction" || k == "unpinned_kv_telescoping" || k == "kv_telescoping_unpinned" ||
      k == "destructive_kv_telescoping") {
    return LfgBrinedNogoodMatch{
        "NOGOOD-LFG-04",
        "unpinned sub-prompt destructive KV telescoping/eviction is excluded by Brine Pool NOGOOD-LFG-04"};
  }
  if (k == "gradient_sketch_icl" || k == "top_layer_grad_sketch" || k == "grad_sketch_icl") {
    return LfgBrinedNogoodMatch{
        "NOGOOD-LFG-05",
        "top-layer gradient sketches for MATH ICL are excluded by Brine Pool NOGOOD-LFG-05"};
  }
  if (k == "boed_wrapper" || k == "boed" || k == "ebh_boed") {
    return LfgBrinedNogoodMatch{
        "NOGOOD-LFG-06",
        "BOED experimental-design wrappers over Holm/Russo-Zou are excluded by Brine Pool NOGOOD-LFG-06"};
  }
  if (k == "unkeyed_failure_memory" || k == "redundant_2x_rule_promotion" || k == "unkeyed_memory") {
    return LfgBrinedNogoodMatch{
        "NOGOOD-LFG-07",
        "unkeyed failure memory and redundant 2x rule promotion are excluded by Brine Pool NOGOOD-LFG-07"};
  }
  // LFG-v2 permanent fail-closed popped nogoods (NG-POP-01..10 + W10-24D/25/26B + A3.1 DuoAttention).
  if (k == "ng_pop_01" || k == "escape_0xfe_pre_bpe" || k == "pre_bpe_0xfe_escape") {
    return LfgBrinedNogoodMatch{
        "NG-POP-01", "0xFE escape pre-BPE injection is permanently banned by NG-POP-01"};
  }
  if (k == "ng_pop_02" || k == "high_lr_b1_online" || k == "hot_lr_duty_cycle") {
    return LfgBrinedNogoodMatch{
        "NG-POP-02", "high-LR (>=1.8e-4) B=1 online adaptation / hot-LR duty cycling is banned by NG-POP-02"};
  }
  if (k == "ng_pop_03" || k == "l2048_b1_compact_trunk") {
    return LfgBrinedNogoodMatch{
        "NG-POP-03", "L=2048 B=1 online sequence doubling on compact trunks is banned by NG-POP-03"};
  }
  if (k == "ng_pop_04" || k == "dense_trunk_32m_mdl") {
    return LfgBrinedNogoodMatch{
        "NG-POP-04", ">=32.5M dense trunk under 1x/2x MDL rent is banned by NG-POP-04"};
  }
  if (k == "ng_pop_05" || k == "dinov3_cls_future_anchor" || k == "phase_averaged_so2") {
    return LfgBrinedNogoodMatch{
        "NG-POP-05", "DINOv3 [CLS] future-locked anchors and phase-averaged SO(2) are banned by NG-POP-05"};
  }
  if (k == "ng_pop_06" || k == "naive_chamber_local_bounce" || k == "x0_neg_x0_bounce") {
    return LfgBrinedNogoodMatch{
        "NG-POP-06", "naive x[0]=-x[0] chamber-local Nomad bounce is banned by NG-POP-06"};
  }
  if (k == "ng_pop_07" || k == "surprise_gated_online_sgd" || k == "bit_sgd_dicke_lr_spike") {
    return LfgBrinedNogoodMatch{
        "NG-POP-07", "surprise-gated online SGD chunk selection and bit-SGD Dicke LR spikes are banned by NG-POP-07"};
  }
  if (k == "ng_pop_08" || k == "small_radius_12d_sphere" || k == "sphere_r020_nomad") {
    return LfgBrinedNogoodMatch{
        "NG-POP-08", "fixed small-radius (r<=0.20) Euclidean spheres in d>=12 are banned by NG-POP-08; use 12D slab cuts"};
  }
  if (k == "ng_pop_09" || k == "no_rope_pred_tower" || k == "constant_pause_sps") {
    return LfgBrinedNogoodMatch{
        "NG-POP-09", "no-RoPE constant-pause Prediction Tower in Sequential SPS is banned by NG-POP-09"};
  }
  if (k == "ng_pop_10" || k == "unpeeled_multi_leaf" || k == "multi_leaf_carry_gt1") {
    return LfgBrinedNogoodMatch{
        "NG-POP-10", "unpeeled simultaneous multi-leaf (k>1) 6-gon carry is banned by NG-POP-10; enforce k<=1 peel"};
  }
  if (k == "pokermask" || k == "poker_mask" || k == "dead_card_bitmap_header") {
    return LfgBrinedNogoodMatch{
        "NOGOOD-W10-POKERMASK", "PokerMask dead-card bitmap header is permanently banned (W10-24D)"};
  }
  if (k == "vol_lr" || k == "vollr" || k == "myopic_3bit_lr_picker") {
    return LfgBrinedNogoodMatch{
        "NOGOOD-W10-VOL-LR", "Vol-LR myopic 3-bit per-block LR picker is permanently banned (W10-25)"};
  }
  if (k == "op_roll_aux000" || k == "op_roll_pass1_aux0" || k == "op_roll_zero_aux") {
    return LfgBrinedNogoodMatch{
        "NOGOOD-W10-OP-ROLL-AUX000", "OP_ROLL under Aux000 (pass1_aux==0) is permanently banned (W10-26B)"};
  }
  if (k == "duo_attention" || k == "duo_attention_head_pruning" || k == "zero_shot_duo_attention") {
    return LfgBrinedNogoodMatch{
        "NOGOOD-A3-DUOATTENTION", "zero-shot DuoAttention head pruning on 3:1 hybrid architectures is banned (A3.1)"};
  }
  return std::nullopt;
}

bool is_loopback_upstream_host(std::string_view host) noexcept {
  const std::string h = to_lower_ascii(trim_ascii(host));
  if (h == "localhost" || h == "::1" || h == "[::1]") return true;
  return is_valid_ipv4_127(h);
}

void validate_lfg_bestfit_options(const LfgBestFitOptions& opts) {
  if (!opts.require_separate_rmsnorm_slot) {
    throw std::invalid_argument(
        "lfg_bestfit: require_separate_rmsnorm_slot must be true (shared RMSNorm mutation is forbidden)");
  }
  if (opts.max_retries < 0 || opts.max_retries > kLfgMaxRetriesCeiling) {
    throw std::invalid_argument("lfg_bestfit: max_retries must be in [0, " + std::to_string(kLfgMaxRetriesCeiling) +
                                "]");
  }
  if (!std::isfinite(opts.critic_threshold) || opts.critic_threshold < 0.0 || opts.critic_threshold > 1.0) {
    throw std::invalid_argument("lfg_bestfit: critic_threshold must be a finite number in [0.0, 1.0]");
  }
  auto check_endpoint = [&](const char* label, const LfgEndpoint& ep) {
    if (!ep.configured()) return;
    if (ep.connect_timeout_ms < 100 || ep.connect_timeout_ms > 60000) {
      throw std::invalid_argument(std::string("lfg_bestfit: ") + label +
                                  " connect_timeout_ms must be in [100, 60000]");
    }
    if (ep.read_timeout_ms < 250 || ep.read_timeout_ms > 600000) {
      throw std::invalid_argument(std::string("lfg_bestfit: ") + label + " read_timeout_ms must be in [250, 600000]");
    }
    const ParsedUpstreamUrl parsed = parse_upstream_url(ep.base_url);
    if (!opts.allow_remote_urls && !is_loopback_upstream_host(parsed.host)) {
      throw std::invalid_argument(std::string("lfg_bestfit: ") + label + " URL host '" + parsed.host +
                                  "' is non-loopback; pass --lfg-bestfit-allow-remote to allow non-loopback endpoints");
    }
  };
  check_endpoint("critic", opts.critic);
  check_endpoint("escalate", opts.escalate);
}

bool parse_lfg_toggle_header(std::string_view raw) {
  const std::string s = to_lower_ascii(trim_ascii(raw));
  if (s == "on" || s == "true" || s == "1") return true;
  if (s == "off" || s == "false" || s == "0") return false;
  throw std::invalid_argument("invalid X-Ingine-Lfg-Bestfit header '" + std::string(raw) +
                              "' (expected 'on' or 'off')");
}

Json parse_lfg_strict_json(std::string_view text, int max_depth, bool reject_duplicate_keys) {
  check_json_depth_iterative(text, max_depth);
  if (reject_duplicate_keys) {
    std::string dup_key;
    if (has_duplicate_json_key(text, &dup_key)) {
      throw std::invalid_argument("duplicate JSON key rejected fail-closed: '" + dup_key + "'");
    }
  }
  Json parsed = Json::parse(text.begin(), text.end());
  check_json_finite_iterative(parsed);
  return parsed;
}

bool check_call_end_call_balance(std::string_view text, bool* saw_markers_out, std::string* reason_out,
                                 bool include_bare_call_words) {
  if (saw_markers_out) *saw_markers_out = false;
  const bool allow_bare_call = include_bare_call_words || (text.find("END_CALL") != std::string_view::npos);
  std::vector<std::string> stack;
  bool saw_any = false;
  constexpr std::size_t kMaxCallDepth = 64u;

  std::size_t i = 0;
  while (i < text.size()) {
    // Match [CALL:name] / [END_CALL] / [END_CALL:name]
    if (text[i] == '[') {
      if (text.substr(i).starts_with("[CALL:")) {
        const std::size_t close = text.find(']', i + 6u);
        if (close == std::string_view::npos) {
          if (saw_markers_out) *saw_markers_out = true;
          if (reason_out) *reason_out = "unterminated_call_bracket";
          return false;
        }
        const std::string name = trim_ascii(text.substr(i + 6u, close - (i + 6u)));
        if (name.empty()) {
          if (saw_markers_out) *saw_markers_out = true;
          if (reason_out) *reason_out = "empty_call_name";
          return false;
        }
        saw_any = true;
        if (stack.size() >= kMaxCallDepth) {
          if (saw_markers_out) *saw_markers_out = true;
          if (reason_out) *reason_out = "call_depth_exceeded";
          return false;
        }
        stack.push_back(name);
        i = close + 1u;
        continue;
      }
      if (text.substr(i).starts_with("[END_CALL]") || text.substr(i).starts_with("[END_CALL:")) {
        const std::size_t close = text.find(']', i + 9u);
        if (close == std::string_view::npos) {
          if (saw_markers_out) *saw_markers_out = true;
          if (reason_out) *reason_out = "unterminated_end_call_bracket";
          return false;
        }
        saw_any = true;
        std::string name;
        if (text[i + 9u] == ':') name = trim_ascii(text.substr(i + 10u, close - (i + 10u)));
        if (stack.empty()) {
          if (saw_markers_out) *saw_markers_out = true;
          if (reason_out) *reason_out = "stray_end_call";
          return false;
        }
        if (!name.empty() && stack.back() != name) {
          if (saw_markers_out) *saw_markers_out = true;
          if (reason_out) *reason_out = "mismatched_end_call_lifo";
          return false;
        }
        stack.pop_back();
        i = close + 1u;
        continue;
      }
    }

    // Match standalone END_CALL [name] / END_CALL(name) before CALL so END_CALL isn't matched as CALL.
    if (text.substr(i).starts_with("END_CALL") && (i == 0 || is_word_boundary(text, i - 1u)) &&
        is_word_boundary(text, i + 8u)) {
      saw_any = true;
      std::size_t j = i + 8u;
      std::string name;
      if (j < text.size() && text[j] == '(') {
        const std::size_t close = text.find(')', j + 1u);
        if (close == std::string_view::npos) {
          if (saw_markers_out) *saw_markers_out = true;
          if (reason_out) *reason_out = "unterminated_end_call_paren";
          return false;
        }
        name = trim_ascii(text.substr(j + 1u, close - (j + 1u)));
        j = close + 1u;
      } else {
        std::size_t ws = j;
        while (ws < text.size() && (text[ws] == ' ' || text[ws] == '\t')) ++ws;
        if (ws > j && ws < text.size() && is_ident_char(text[ws])) {
          std::size_t end_id = ws;
          while (end_id < text.size() && is_ident_char(text[end_id])) ++end_id;
          const std::string_view tok = text.substr(ws, end_id - ws);
          if (tok != "CALL" && tok != "END_CALL") {
            name = std::string(tok);
            j = end_id;
          }
        }
      }
      if (stack.empty()) {
        if (saw_markers_out) *saw_markers_out = true;
        if (reason_out) *reason_out = "stray_end_call";
        return false;
      }
      if (!name.empty() && stack.back() != name) {
        if (saw_markers_out) *saw_markers_out = true;
        if (reason_out) *reason_out = "mismatched_end_call_lifo";
        return false;
      }
      stack.pop_back();
      i = j;
      continue;
    }

    // Match standalone CALL <name> or CALL(<name>)
    if (text.substr(i).starts_with("CALL") && (i == 0 || is_word_boundary(text, i - 1u)) &&
        is_word_boundary(text, i + 4u)) {
      std::size_t j = i + 4u;
      std::string name;
      bool matched_call = false;
      if (j < text.size() && text[j] == '(') {
        const std::size_t close = text.find(')', j + 1u);
        if (close == std::string_view::npos) {
          if (saw_markers_out) *saw_markers_out = true;
          if (reason_out) *reason_out = "unterminated_call_paren";
          return false;
        }
        name = trim_ascii(text.substr(j + 1u, close - (j + 1u)));
        j = close + 1u;
        matched_call = true;
      } else if (allow_bare_call) {
        std::size_t ws = j;
        while (ws < text.size() && (text[ws] == ' ' || text[ws] == '\t')) ++ws;
        if (ws > j && ws < text.size() && is_ident_char(text[ws])) {
          std::size_t end_id = ws;
          while (end_id < text.size() && is_ident_char(text[end_id])) ++end_id;
          name = std::string(text.substr(ws, end_id - ws));
          j = end_id;
          matched_call = true;
        }
      }
      if (matched_call) {
        saw_any = true;
        if (name.empty()) {
          if (saw_markers_out) *saw_markers_out = true;
          if (reason_out) *reason_out = "empty_call_name";
          return false;
        }
        if (stack.size() >= kMaxCallDepth) {
          if (saw_markers_out) *saw_markers_out = true;
          if (reason_out) *reason_out = "call_depth_exceeded";
          return false;
        }
        stack.push_back(std::move(name));
        i = j;
        continue;
      }
    }
    ++i;
  }

  if (saw_markers_out) *saw_markers_out = saw_any;
  if (!stack.empty()) {
    if (reason_out) *reason_out = "unclosed_call_frame";
    return false;
  }
  if (reason_out) *reason_out = saw_any ? "call_end_call_balanced" : "no_call_markers";
  return true;
}

namespace {

enum class CodeLangStyle : std::uint8_t {
  Auto = 0,
  PythonLike = 1,  // # comments, no // or /* */, Python string prefixes f/r/b/u
  CLike = 2,       // // and /* */ comments, no # line comments
  Rust = 3,        // C-like comments + lifetime 'a guards
};

CodeLangStyle detect_fence_lang(std::string_view tag) noexcept {
  const std::string t = to_lower_ascii(trim_ascii(tag));
  if (t == "python" || t == "py" || t == "python3" || t == "sh" || t == "bash" || t == "zsh" || t == "ruby" ||
      t == "rb" || t == "yaml" || t == "yml" || t == "toml" || t == "perl" || t == "r") {
    return CodeLangStyle::PythonLike;
  }
  if (t == "rust" || t == "rs") return CodeLangStyle::Rust;
  if (t == "c" || t == "cpp" || t == "c++" || t == "cc" || t == "cxx" || t == "h" || t == "hpp" || t == "cuda" ||
      t == "cu" || t == "js" || t == "javascript" || t == "ts" || t == "typescript" || t == "tsx" || t == "jsx" ||
      t == "java" || t == "go" || t == "golang" || t == "cs" || t == "csharp" || t == "swift" || t == "kotlin" ||
      t == "zig") {
    return CodeLangStyle::CLike;
  }
  return CodeLangStyle::Auto;
}

CodeLangStyle infer_unfenced_style(std::string_view span) noexcept {
  if (span.find("fn ") != std::string_view::npos && span.find("->") != std::string_view::npos) {
    return CodeLangStyle::Rust;
  }
  if (span.find("def ") != std::string_view::npos || span.find("elif ") != std::string_view::npos ||
      span.find("import ") != std::string_view::npos || span.find("lambda ") != std::string_view::npos) {
    return CodeLangStyle::PythonLike;
  }
  return CodeLangStyle::CLike;
}

bool is_python_quote_prefix(std::string_view span, std::size_t quote_idx) noexcept {
  if (quote_idx == 0) return false;
  auto is_pfx = [](char ch) noexcept {
    const char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return lc == 'f' || lc == 'r' || lc == 'b' || lc == 'u';
  };
  auto is_ident = [](char ch) noexcept {
    return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_';
  };
  if (is_pfx(span[quote_idx - 1u])) {
    if (quote_idx == 1u || !is_ident(span[quote_idx - 2u])) return true;
    if (quote_idx >= 2u && is_pfx(span[quote_idx - 2u]) &&
        (quote_idx == 2u || !is_ident(span[quote_idx - 3u]))) {
      return true;
    }
  }
  return false;
}

bool is_rust_lifetime_apostrophe(std::string_view span, std::size_t idx) noexcept {
  if (idx + 1u >= span.size()) return false;
  const char next = span[idx + 1u];
  if (!(std::isalpha(static_cast<unsigned char>(next)) || next == '_')) return false;
  // In Rust, a character literal starting with an identifier char must close immediately ('a');
  // multi-char escapes start with '\'. Any other '<ident> is a lifetime or loop label ('a, 'static, 'outer:).
  if (idx + 2u < span.size() && span[idx + 2u] == '\'') return false;
  return true;
}

bool check_code_span_balanced(std::string_view span, CodeLangStyle style, std::string* reason_out) {
  if (style == CodeLangStyle::Auto) style = infer_unfenced_style(span);
  const bool hash_comments = (style == CodeLangStyle::PythonLike);
  const bool slash_comments = (style == CodeLangStyle::CLike || style == CodeLangStyle::Rust);
  const bool py_prefixes = (style == CodeLangStyle::PythonLike);
  const bool rust_lifetimes = (style == CodeLangStyle::Rust);

  std::vector<char> stack;
  bool in_single = false;
  bool in_double = false;
  bool in_triple_single = false;
  bool in_triple_double = false;
  bool in_line_comment = false;
  bool in_block_comment = false;
  bool esc = false;

  for (std::size_t i = 0; i < span.size(); ++i) {
    const char c = span[i];
    if (in_line_comment) {
      if (c == '\n') in_line_comment = false;
      continue;
    }
    if (in_block_comment) {
      if (c == '*' && i + 1u < span.size() && span[i + 1u] == '/') {
        in_block_comment = false;
        ++i;
      }
      continue;
    }
    if (in_triple_single) {
      if (c == '\'' && i + 2u < span.size() && span[i + 1u] == '\'' && span[i + 2u] == '\'') {
        in_triple_single = false;
        i += 2u;
      }
      continue;
    }
    if (in_triple_double) {
      if (c == '"' && i + 2u < span.size() && span[i + 1u] == '"' && span[i + 2u] == '"') {
        in_triple_double = false;
        i += 2u;
      }
      continue;
    }
    if (in_single) {
      if (esc) {
        esc = false;
      } else if (c == '\\') {
        esc = true;
      } else if (c == '\'' || c == '\n') {
        in_single = false;
      }
      continue;
    }
    if (in_double) {
      if (esc) {
        esc = false;
      } else if (c == '\\') {
        esc = true;
      } else if (c == '"' || c == '\n') {
        in_double = false;
      }
      continue;
    }
    if (slash_comments && c == '/' && i + 1u < span.size() && span[i + 1u] == '/') {
      in_line_comment = true;
      ++i;
      continue;
    }
    if (slash_comments && c == '/' && i + 1u < span.size() && span[i + 1u] == '*') {
      in_block_comment = true;
      ++i;
      continue;
    }
    if (hash_comments && c == '#' && !(i > 0 && span[i - 1u] == '{')) {
      in_line_comment = true;
      continue;
    }
    if (py_prefixes && c == '\'' && i + 2u < span.size() && span[i + 1u] == '\'' && span[i + 2u] == '\'') {
      in_triple_single = true;
      i += 2u;
      continue;
    }
    if (py_prefixes && c == '"' && i + 2u < span.size() && span[i + 1u] == '"' && span[i + 2u] == '"') {
      in_triple_double = true;
      i += 2u;
      continue;
    }
    if (c == '\'') {
      if (rust_lifetimes && is_rust_lifetime_apostrophe(span, i)) {
        continue;
      }
      const bool prev_is_alnum = (i > 0 && std::isalnum(static_cast<unsigned char>(span[i - 1u])));
      if (!prev_is_alnum || (py_prefixes && is_python_quote_prefix(span, i))) {
        in_single = true;
        esc = false;
      }
      continue;
    }
    if (c == '"') {
      in_double = true;
      esc = false;
      continue;
    }
    if (c == '(' || c == '[' || c == '{') {
      stack.push_back(c);
    } else if (c == ')' || c == ']' || c == '}') {
      if (stack.empty()) {
        if (reason_out) *reason_out = "fail_unmatched_closing_delimiter";
        return false;
      }
      const char open = stack.back();
      const bool match = (open == '(' && c == ')') || (open == '[' && c == ']') || (open == '{' && c == '}');
      if (!match) {
        if (reason_out) *reason_out = "fail_mismatched_delimiter";
        return false;
      }
      stack.pop_back();
    }
  }
  if (in_triple_single || in_triple_double || in_block_comment) {
    if (reason_out) *reason_out = "fail_unclosed_block_literal";
    return false;
  }
  if (!stack.empty()) {
    if (reason_out) *reason_out = "fail_unclosed_delimiter";
    return false;
  }
  return true;
}

bool is_boundary_token_char(char c) noexcept {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-';
}

bool contains_grounded_token_value(std::string_view haystack, std::string_view needle) noexcept {
  if (needle.empty()) return false;
  std::size_t pos = 0;
  while (pos < haystack.size()) {
    const std::size_t hit = haystack.find(needle, pos);
    if (hit == std::string_view::npos) return false;
    const bool left_decimal = (hit >= 2u && haystack[hit - 1u] == '.' &&
                               std::isdigit(static_cast<unsigned char>(haystack[hit - 2u])));
    const bool left_ok = ((hit == 0) || !is_boundary_token_char(haystack[hit - 1u])) && !left_decimal;
    const std::size_t end = hit + needle.size();
    const bool right_decimal = (end + 1u < haystack.size() && haystack[end] == '.' &&
                                std::isdigit(static_cast<unsigned char>(haystack[end + 1u])));
    const bool right_ok = ((end == haystack.size()) || !is_boundary_token_char(haystack[end])) && !right_decimal;
    if (left_ok && right_ok) {
      const std::size_t ctx_start = (hit > 24u) ? (hit - 24u) : 0u;
      std::string prefix = to_lower_ascii(trim_ascii(haystack.substr(ctx_start, hit - ctx_start)));
      while (!prefix.empty() && (prefix.back() == '*' || prefix.back() == '_' || prefix.back() == '`' ||
                                 prefix.back() == '"' || prefix.back() == '\'' || prefix.back() == ':' ||
                                 prefix.back() == ' ' || prefix.back() == '\t')) {
        prefix.pop_back();
      }
      const bool negated = prefix.ends_with(" not") || prefix == "not" || prefix.ends_with("isn't") ||
                           prefix.ends_with("isnt") || prefix.ends_with("!=") || prefix.ends_with("never");
      if (!negated) return true;
    }
    pos = hit + 1u;
  }
  return false;
}

}  // namespace

bool check_code_balanced(std::string_view text, std::string* reason_out) {
  if (text.find_first_not_of(" \t\r\n") == std::string_view::npos) {
    if (reason_out) *reason_out = "fail_empty";
    return false;
  }
  if (text.find("```") != std::string_view::npos) {
    std::size_t pos = 0;
    int blocks = 0;
    while (pos < text.size()) {
      const std::size_t open = text.find("```", pos);
      if (open == std::string_view::npos) break;
      const std::size_t nl = text.find('\n', open + 3u);
      const std::string_view lang_tag =
          (nl == std::string_view::npos) ? std::string_view{} : text.substr(open + 3u, nl - (open + 3u));
      const std::size_t body_start = (nl == std::string_view::npos) ? (open + 3u) : (nl + 1u);
      const std::size_t close = text.find("```", body_start);
      if (close == std::string_view::npos) {
        if (reason_out) *reason_out = "fail_unclosed_code_fence";
        return false;
      }
      const std::string_view block = text.substr(body_start, close - body_start);
      if (!check_code_span_balanced(block, detect_fence_lang(lang_tag), reason_out)) return false;
      ++blocks;
      pos = close + 3u;
    }
    if (blocks == 0) {
      if (reason_out) *reason_out = "fail_unclosed_code_fence";
      return false;
    }
    if (reason_out) *reason_out = "pass_code_balanced";
    return true;
  }
  if (!check_code_span_balanced(text, CodeLangStyle::Auto, reason_out)) return false;
  if (reason_out) *reason_out = "pass_code_balanced";
  return true;
}

LfgSnarkOutcome evaluate_lfg_snark_kill(std::string_view content, bool has_tool_calls,
                                        const std::optional<std::string>& finish_reason, bool stopped_by_loop,
                                        int tool_loop_hits, bool check_call_markers) {
  if (stopped_by_loop || tool_loop_hits > 0) {
    return {false, "snark_loop_stopped"};
  }
  if (finish_reason.has_value() &&
      (*finish_reason == "error" || *finish_reason == "loop_detected" || *finish_reason == "tool_loop_detected" ||
       *finish_reason == "content_filter")) {
    return {false, "snark_error_or_loop_finish"};
  }
  const bool non_ws = content.find_first_not_of(" \t\r\n") != std::string_view::npos;
  if (!non_ws && !has_tool_calls) {
    return {false, "snark_empty_collapse"};
  }
  if (check_call_markers && non_ws) {
    bool saw_markers = false;
    std::string call_reason;
    if (!check_call_end_call_balance(content, &saw_markers, &call_reason, /*include_bare_call_words=*/false)) {
      return {false, "snark_unbalanced_call_end_call:" + call_reason};
    }
  }
  return {true, "snark_clean"};
}

LfgVerifyOutcome evaluate_lfg_verifier(LfgVerifierMode mode, std::string_view expected, std::string_view content,
                                       bool has_tool_calls,
                                       const std::vector<std::pair<std::string, std::string>>& recalled_ledger_vars) {
  switch (mode) {
    case LfgVerifierMode::NonEmpty: {
      const bool ok = has_tool_calls || (content.find_first_not_of(" \t\r\n") != std::string_view::npos);
      return {ok, ok ? "pass_non_empty" : "fail_empty"};
    }
    case LfgVerifierMode::JsonObject: {
      try {
        const Json parsed = parse_lfg_strict_json(content, kLfgMaxJsonDepth, /*reject_duplicate_keys=*/true);
        const bool ok = parsed.is_object();
        return {ok, ok ? "pass_json_object" : "fail_not_json_object"};
      } catch (const std::exception&) {
        return {false, "fail_invalid_json"};
      }
    }
    case LfgVerifierMode::Contains: {
      const bool ok = !expected.empty() && content.find(expected) != std::string_view::npos;
      return {ok, ok ? "pass_contains" : "fail_missing_expected"};
    }
    case LfgVerifierMode::ExactMatch: {
      const bool ok = (content == expected);
      return {ok, ok ? "pass_exact_match" : "fail_exact_mismatch"};
    }
    case LfgVerifierMode::CodeBalanced: {
      std::string reason;
      const bool ok = check_code_balanced(content, &reason);
      return {ok, std::move(reason)};
    }
    case LfgVerifierMode::CallEndCallBalanced: {
      if (content.find_first_not_of(" \t\r\n") == std::string_view::npos) {
        return {false, "fail_empty"};
      }
      bool saw_markers = false;
      std::string reason;
      const bool bal = check_call_end_call_balance(content, &saw_markers, &reason);
      if (!bal) return {false, "fail_" + reason};
      if (!saw_markers) return {false, "fail_missing_call_end_call_markers"};
      return {true, "pass_call_end_call_balanced"};
    }
    case LfgVerifierMode::LedgerConsistent: {
      if (!has_tool_calls && content.find_first_not_of(" \t\r\n") == std::string_view::npos) {
        return {false, "fail_empty"};
      }
      if (recalled_ledger_vars.empty()) {
        return {false, "fail_ledger_no_grounding_vars"};
      }
      for (const auto& [k, val] : recalled_ledger_vars) {
        if (val.empty() || !contains_grounded_token_value(content, val)) {
          return {false, "fail_ledger_var_missing:" + k};
        }
      }
      if (!expected.empty() && !contains_grounded_token_value(content, expected)) {
        return {false, "fail_ledger_expected_missing"};
      }
      return {true, "pass_ledger_all_vars_grounded"};
    }
  }
  return {false, "fail_unknown_verifier"};
}

LfgRetrySamplingPlan prepare_lfg_retry_sampling(const model::Sampling& base_sampling,
                                                std::span<const std::int32_t> prompt_ids, int attempt_index,
                                                LfgSparsePokeMode poke_mode, bool snark_kill) {
  LfgRetrySamplingPlan plan;
  plan.sampling = base_sampling;
  if (attempt_index <= 0 || poke_mode == LfgSparsePokeMode::Off) {
    plan.poke_label = (attempt_index <= 0) ? "primary" : "none";
    if (attempt_index > 0 && plan.sampling.temperature > 0.0f) {
      plan.sampling.seed = derive_retry_seed(base_sampling.seed, prompt_ids, attempt_index, "none");
    }
    return plan;
  }

  const bool use_t4 =
      (poke_mode == LfgSparsePokeMode::T4) || (poke_mode == LfgSparsePokeMode::T1T4 && (attempt_index % 2 == 0));
  if (!use_t4) {
    plan.poke_label = "t1_full_kv_poke";
    plan.sampling.temperature = std::max(base_sampling.temperature, 0.20f);
    plan.sampling.top_p = std::min(base_sampling.top_p, 0.95f);
    plan.sampling.seed = derive_retry_seed(base_sampling.seed, prompt_ids, attempt_index, "t1");
  } else {
    plan.poke_label = "t4_full_kv_poke";
    plan.sampling.temperature = std::max(base_sampling.temperature, 0.35f);
    plan.sampling.top_p = std::min(base_sampling.top_p, 0.90f);
    plan.sampling.seed = derive_retry_seed(base_sampling.seed, prompt_ids, attempt_index, "t4");
    if (snark_kill && plan.sampling.loop_guard.mode != model::PolicyMode::ForceOff) {
      plan.sampling.loop_guard.strict_5gram = true;
    }
  }
  return plan;
}

bool MonotonicCandidateSelector::consider(const LfgCandidateQuality& cand, bool escalated_after_critic_flag) {
  if (!cand.snark_clean) ++snark_kills_;

  LfgAttemptTraceEntry entry;
  entry.attempt_index = cand.attempt_index;
  entry.source = cand.source;
  entry.poke_label = cand.poke_label;
  entry.verifier_passed = cand.verifier_passed;
  entry.snark_clean = cand.snark_clean;
  entry.truncated = cand.truncated;
  entry.critic_p_fail = cand.critic_p_fail;
  entry.completion_tokens = cand.completion_tokens;
  entry.output_sha256 = cand.output_sha256;
  entry.verifier_reason = cand.verifier_reason;
  entry.snark_reason = cand.snark_reason;

  if (!best_.has_value()) {
    best_ = cand;
    entry.committed = true;
    entry.decision_reason = "initial_incumbent";
    trace_.push_back(std::move(entry));
    return true;
  }

  auto rank_of = [](const LfgCandidateQuality& q) noexcept {
    return std::tuple<bool, bool, bool, bool>(q.verifier_passed && q.snark_clean, q.verifier_passed, q.snark_clean,
                                              !q.truncated);
  };

  const LfgCandidateQuality& inc = *best_;
  const auto inc_rank = rank_of(inc);
  const auto cand_rank = rank_of(cand);

  if (cand_rank < inc_rank) {
    ++r_to_w_prevented_;
    entry.committed = false;
    entry.r_to_w_prevented = true;
    if (inc.verifier_passed && !cand.verifier_passed) {
      entry.decision_reason = "rejected_r_to_w_verifier_regression";
    } else if (inc.snark_clean && !cand.snark_clean) {
      entry.decision_reason = "rejected_r_to_w_snark_regression";
    } else {
      entry.decision_reason = "rejected_r_to_w_truncation_regression";
    }
    trace_.push_back(std::move(entry));
    return false;
  }

  if (cand_rank > inc_rank) {
    // When escalation was triggered solely by a critic flag on an already passing+clean incumbent
    // (e.g. truncated), still require a strictly better critic re-score before replacing the incumbent.
    if (escalated_after_critic_flag && inc.verifier_passed && inc.snark_clean && cand.verifier_passed &&
        cand.snark_clean) {
      if (!cand.critic_p_fail.has_value() || !inc.critic_p_fail.has_value() ||
          !(*cand.critic_p_fail < *inc.critic_p_fail - 1e-6)) {
        ++r_to_w_prevented_;
        entry.committed = false;
        entry.r_to_w_prevented = true;
        entry.decision_reason = "rejected_critic_escalation_without_better_p_fail";
        trace_.push_back(std::move(entry));
        return false;
      }
    }
    if (!inc.verifier_passed && cand.verifier_passed) {
      ++w_to_r_commits_;
      entry.decision_reason = "committed_w_to_r_verifier_pass";
    } else if (!inc.snark_clean && cand.snark_clean) {
      entry.decision_reason = "committed_snark_recovery";
    } else {
      entry.decision_reason = "committed_non_truncated";
    }
    best_ = cand;
    entry.committed = true;
    trace_.push_back(std::move(entry));
    return true;
  }

  // Exact hard-invariant tie: commit ONLY on strictly lower calibrated critic p_fail (never blind un-rescored swap).
  if (cand.critic_p_fail.has_value() && inc.critic_p_fail.has_value()) {
    if (*cand.critic_p_fail < *inc.critic_p_fail - 1e-6) {
      best_ = cand;
      entry.committed = true;
      entry.decision_reason = "committed_lower_critic_p_fail";
      trace_.push_back(std::move(entry));
      return true;
    }
    if (escalated_after_critic_flag) {
      ++r_to_w_prevented_;
      entry.r_to_w_prevented = true;
      entry.decision_reason = "rejected_escalation_no_critic_improvement";
    } else {
      entry.decision_reason = "kept_incumbent_critic_tie_or_worse";
    }
    entry.committed = false;
    trace_.push_back(std::move(entry));
    return false;
  }

  if (escalated_after_critic_flag) {
    ++r_to_w_prevented_;
    entry.r_to_w_prevented = true;
    entry.decision_reason = "rejected_escalation_unrescored_tie";
  } else {
    entry.decision_reason = "kept_incumbent_tie";
  }
  entry.committed = false;
  trace_.push_back(std::move(entry));
  return false;
}

void MonotonicCandidateSelector::attach_incumbent_critic_score(double p_fail) {
  if (!best_.has_value()) return;
  best_->critic_p_fail = p_fail;
  for (auto it = trace_.rbegin(); it != trace_.rend(); ++it) {
    if (it->attempt_index == best_->attempt_index && it->committed) {
      it->critic_p_fail = p_fail;
      break;
    }
  }
}

void MonotonicCandidateSelector::record_rejected_candidate(const LfgCandidateQuality& cand,
                                                           std::string_view decision_reason) {
  if (!cand.snark_clean) ++snark_kills_;
  LfgAttemptTraceEntry entry;
  entry.attempt_index = cand.attempt_index;
  entry.source = cand.source;
  entry.poke_label = cand.poke_label;
  entry.verifier_passed = cand.verifier_passed;
  entry.snark_clean = cand.snark_clean;
  entry.truncated = cand.truncated;
  entry.committed = false;
  entry.critic_p_fail = cand.critic_p_fail;
  entry.completion_tokens = cand.completion_tokens;
  entry.output_sha256 = cand.output_sha256;
  entry.verifier_reason = cand.verifier_reason;
  entry.snark_reason = cand.snark_reason;
  entry.decision_reason = std::string(decision_reason);
  if (best_.has_value()) {
    ++r_to_w_prevented_;
    entry.r_to_w_prevented = true;
  }
  trace_.push_back(std::move(entry));
}

std::string format_lfg_candidate_for_critic(std::string_view content, const Json& tool_calls) {
  std::string out(content);
  if (tool_calls.is_array() && !tool_calls.empty()) {
    if (!out.empty()) out.append("\n");
    out.append("[TOOL_CALLS]\n");
    out.append(dump(tool_calls));
  }
  return out;
}

bool validate_lfg_tool_calls(const Json& tool_calls) {
  if (!tool_calls.is_array() || tool_calls.empty()) return false;
  for (const Json& tc : tool_calls) {
    if (!tc.is_object()) return false;
    const auto fit = tc.find("function");
    if (fit == tc.end() || !fit->is_object()) return false;
    const auto nit = fit->find("name");
    if (nit == fit->end() || !nit->is_string() || nit->get_ref<const std::string&>().empty()) return false;
    const auto ait = fit->find("arguments");
    if (ait == fit->end() || !ait->is_string()) return false;
    const std::string& args_str = ait->get_ref<const std::string&>();
    if (!args_str.empty()) {
      try {
        (void)parse_lfg_strict_json(args_str, kLfgMaxJsonDepth, /*reject_duplicate_keys=*/false);
      } catch (const std::exception&) {
        return false;
      }
    }
  }
  return true;
}

LfgCriticResult parse_lfg_critic_response(const Json& resp_json) {
  LfgCriticResult out;
  if (!resp_json.is_object()) {
    out.error = "critic_response_not_object";
    return out;
  }
  const auto cit = resp_json.find("choices");
  if (cit == resp_json.end() || !cit->is_array() || cit->empty() || !(*cit)[0].is_object()) {
    out.error = "critic_response_missing_choices";
    return out;
  }
  const Json& c0 = (*cit)[0];

  // Primary path: calibrated probability from 1-token top_logprobs (require >= 0.05 recognized prob mass).
  if (const auto lpit = c0.find("logprobs"); lpit != c0.end() && lpit->is_object()) {
    if (const auto cnt_it = lpit->find("content"); cnt_it != lpit->end() && cnt_it->is_array() && !cnt_it->empty() &&
                                                    (*cnt_it)[0].is_object()) {
      const Json& tok0 = (*cnt_it)[0];
      if (const auto t_it = tok0.find("token"); t_it != tok0.end() && t_it->is_string()) {
        out.raw_token = t_it->get<std::string>();
      }
      double sum_pass = 0.0;
      double sum_fail = 0.0;
      if (const auto top_it = tok0.find("top_logprobs"); top_it != tok0.end() && top_it->is_array()) {
        for (const Json& item : *top_it) {
          if (!item.is_object()) continue;
          const auto tk = item.find("token");
          const auto lp = item.find("logprob");
          if (tk == item.end() || !tk->is_string() || lp == item.end() || !lp->is_number()) continue;
          const double v = lp->get<double>();
          if (!std::isfinite(v) || v > 1e-6) continue;
          const int cls = classify_critic_token(tk->get_ref<const std::string&>());
          const double prob = std::exp(std::min(0.0, v));
          if (cls > 0) sum_pass += prob;
          else if (cls < 0) sum_fail += prob;
        }
      }
      if (sum_pass + sum_fail >= 0.05) {
        out.ok = true;
        out.p_fail = std::clamp(sum_fail / (sum_pass + sum_fail), 0.0, 1.0);
        out.score_source = "logprobs";
        return out;
      }
    }
  }

  // Fallback path: classify 1-token message.content text when upstream omits usable top_logprobs.
  if (const auto mit = c0.find("message"); mit != c0.end() && mit->is_object()) {
    if (const auto content_it = mit->find("content"); content_it != mit->end() && content_it->is_string()) {
      const std::string content = trim_ascii(content_it->get_ref<const std::string&>());
      if (out.raw_token.empty()) out.raw_token = content;
      const int cls = classify_critic_token(content);
      if (cls > 0) {
        out.ok = true;
        out.p_fail = 0.0;
        out.score_source = "token_text";
        return out;
      }
      if (cls < 0) {
        out.ok = true;
        out.p_fail = 1.0;
        out.score_source = "token_text";
        return out;
      }
    }
  }

  out.error = "critic_unparseable_output";
  return out;
}

LfgCriticResult call_lfg_critic_1tok(const LfgEndpoint& critic_ep, std::string_view user_prompt,
                                     std::string_view candidate_content, std::string_view verifier_reason,
                                     const std::vector<std::pair<std::string, std::string>>& recalled_vars,
                                     std::string_view hop_token) {
  LfgCriticResult out;
  if (!critic_ep.configured()) {
    out.error = "critic_unconfigured";
    return out;
  }
  try {
    const ParsedUpstreamUrl parsed = parse_upstream_url(critic_ep.base_url);
    auto cli = make_lfg_http_client(parsed, critic_ep, kLfgMaxCriticResponseBytes);
    std::string user_msg;
    user_msg.reserve(512u + std::min(user_prompt.size(), kLfgMaxCriticPromptExcerptBytes) +
                     std::min(candidate_content.size(), kLfgMaxCriticPromptExcerptBytes));
    user_msg.append("[USER_REQUEST]\n");
    user_msg.append(truncate_head_tail_utf8_safe(user_prompt, kLfgMaxCriticPromptExcerptBytes));
    user_msg.append("\n\n[CANDIDATE_ANSWER]\n");
    user_msg.append(truncate_head_tail_utf8_safe(candidate_content, kLfgMaxCriticPromptExcerptBytes));
    user_msg.append("\n\n[DETERMINISTIC_VERIFIER]\n");
    user_msg.append(verifier_reason);
    if (!recalled_vars.empty()) {
      user_msg.append("\n\n[VERIFIED_LEDGER_VARS]\n");
      for (const auto& [k, v] : recalled_vars) {
        user_msg.append(k).append("=").append(v).append("\n");
      }
    }
    user_msg.append("\nReply with a single token: PASS or FAIL.");

    Json body{
        {"model", critic_ep.model_override.empty() ? std::string("Atlas/LFG-Critic-4B") : critic_ep.model_override},
        {"messages",
         Json::array({{{"role", "system"},
                       {"content",
                        "You are a 1-token silent-failure verifier. Reply with exactly PASS if the candidate answer "
                        "correctly solves the user request without silent reasoning, arithmetic, or factual errors; "
                        "otherwise reply FAIL."}},
                      {{"role", "user"}, {"content", std::move(user_msg)}}})},
        {"max_tokens", 1},
        {"temperature", 0.0},
        {"logprobs", true},
        {"top_logprobs", 5},
        {"stream", false},
    };
    httplib::Headers hdrs = {{"X-Ingine-Lfg-Bestfit-Hop", std::string(hop_token)}};
    if (!critic_ep.api_key.empty()) {
      hdrs.emplace("Authorization", "Bearer " + critic_ep.api_key);
    }
    const BoundedHttpResponse res =
        post_json_bounded(*cli, completions_path_for(parsed), hdrs, dump(body), kLfgMaxCriticResponseBytes);
    if (res.payload_too_large) {
      out.error = "critic_response_too_large";
      return out;
    }
    if (!res.transport_ok) {
      out.error = "critic_transport_error";
      return out;
    }
    if (res.status != 200) {
      out.error = "critic_http_" + std::to_string(res.status);
      return out;
    }
    const Json resp_json = parse_lfg_strict_json(res.body, kLfgMaxJsonDepth, /*reject_duplicate_keys=*/false);
    return parse_lfg_critic_response(resp_json);
  } catch (const std::exception&) {
    out.error = "critic_exception";
    return out;
  }
}

LfgEscalateResult call_lfg_escalate_completion(const LfgEndpoint& escalate_ep, const Json& incoming_body,
                                               std::string_view hop_token) {
  LfgEscalateResult out;
  if (!escalate_ep.configured()) {
    out.error = "escalate_unconfigured";
    return out;
  }
  try {
    const ParsedUpstreamUrl parsed = parse_upstream_url(escalate_ep.base_url);
    auto cli = make_lfg_http_client(parsed, escalate_ep, kLfgMaxEscalateResponseBytes);
    const Json fwd_body = prepare_sanitized_escalate_body(incoming_body, escalate_ep);
    httplib::Headers hdrs = {{"X-Ingine-Lfg-Bestfit-Hop", std::string(hop_token)}};
    if (!escalate_ep.api_key.empty()) {
      hdrs.emplace("Authorization", "Bearer " + escalate_ep.api_key);
    }
    const BoundedHttpResponse res =
        post_json_bounded(*cli, completions_path_for(parsed), hdrs, dump(fwd_body), kLfgMaxEscalateResponseBytes);
    if (res.payload_too_large) {
      out.error = "escalate_response_too_large";
      return out;
    }
    if (!res.transport_ok) {
      out.error = "escalate_transport_error";
      return out;
    }
    out.http_status = res.status;
    if (res.status != 200) {
      out.error = "escalate_http_" + std::to_string(res.status);
      return out;
    }
    const Json resp_json = parse_lfg_strict_json(res.body, kLfgMaxJsonDepth, /*reject_duplicate_keys=*/false);
    if (!resp_json.is_object()) {
      out.error = "escalate_response_not_object";
      return out;
    }
    const auto cit = resp_json.find("choices");
    if (cit == resp_json.end() || !cit->is_array() || cit->empty() || !(*cit)[0].is_object()) {
      out.error = "escalate_missing_choices";
      return out;
    }
    const Json& c0 = (*cit)[0];
    if (const auto fr = c0.find("finish_reason"); fr != c0.end() && fr->is_string()) {
      out.finish_reason = fr->get<std::string>();
    }
    if (!out.finish_reason.has_value() ||
        (*out.finish_reason != "stop" && *out.finish_reason != "tool_calls")) {
      out.error = "escalate_disallowed_finish_reason:" + out.finish_reason.value_or("null");
      return out;
    }
    const auto mit = c0.find("message");
    if (mit == c0.end() || !mit->is_object()) {
      out.error = "escalate_missing_message";
      return out;
    }
    const Json& msg = *mit;
    if (const auto ref_it = msg.find("refusal");
        ref_it != msg.end() && ref_it->is_string() && !ref_it->get_ref<const std::string&>().empty()) {
      out.error = "escalate_refusal";
      return out;
    }
    if (const auto cont = msg.find("content"); cont != msg.end() && cont->is_string()) {
      out.content = cont->get<std::string>();
    }
    if (const auto rc = msg.find("reasoning_content"); rc != msg.end() && rc->is_string()) {
      out.reasoning_content = rc->get<std::string>();
    }
    if (const auto tc = msg.find("tool_calls"); tc != msg.end() && !tc->is_null()) {
      if (!tc->is_array() || (!tc->empty() && !validate_lfg_tool_calls(*tc))) {
        out.error = "escalate_invalid_tool_calls";
        return out;
      }
      out.tool_calls = *tc;
    }
    if (*out.finish_reason == "tool_calls" && (!out.tool_calls.is_array() || out.tool_calls.empty())) {
      out.error = "escalate_empty_tool_calls";
      return out;
    }
    if (const auto mod = resp_json.find("model"); mod != resp_json.end() && mod->is_string()) {
      out.model = mod->get<std::string>();
    }
    if (const auto us = resp_json.find("usage"); us != resp_json.end() && us->is_object()) {
      out.usage = *us;
    }
    out.ok = true;
    return out;
  } catch (const std::exception&) {
    out.error = "escalate_exception";
    return out;
  }
}

Json lfg_bestfit_status_json(const LfgBestFitOptions& opts, const LfgBestFitAggregateStats& stats,
                             bool verified_ledger_loaded, bool verified_ledger_chain_verified,
                             bool overlay_slot_isolated) {
  Json excluded = Json::array();
  for (std::string_view id : kLfgExcludedNogoodIds) excluded.push_back(std::string(id));
  Json excluded_v2 = Json::array();
  for (std::string_view id : kLfgV2PoppedNogoodIds) excluded_v2.push_back(std::string(id));
  return Json{
      {"version", std::string(kLfgBestFitVersion)},
      {"lock_schema", std::string(kLfgBestFitLockSchema)},
      {"lock_sha256", std::string(kLfgBestFitLockSha256)},
      {"brine_pool_schema", std::string(kLfgBrinePoolSchema)},
      {"brine_pool_sha256", std::string(kLfgBrinePoolSha256)},
      {"certifies_zero_unknowns", false},
      {"default_enabled", opts.enabled},
      {"toggle_off_bypass_mode", "direct_unmodified_path"},
      {"max_retries", opts.max_retries},
      {"snark_kill", opts.snark_kill},
      {"sparse_poke", to_string(opts.sparse_poke)},
      {"critic_configured", opts.critic.configured()},
      {"critic_threshold", opts.critic_threshold},
      {"escalate_configured", opts.escalate.configured()},
      {"allow_remote_urls", opts.allow_remote_urls},
      {"separate_rmsnorm_slot_isolation", opts.require_separate_rmsnorm_slot && overlay_slot_isolated},
      {"base_ple_edits_zero", overlay_slot_isolated},
      {"verified_ledger_loaded", verified_ledger_loaded},
      {"verified_ledger_chain_verified", verified_ledger_chain_verified},
      {"excluded_nogood_ids", std::move(excluded)},
      {"excluded_v2_nogood_ids", std::move(excluded_v2)},
      {"stats",
       {{"requests_total", stats.requests_total},
        {"toggle_off_bypasses_total", stats.toggle_off_bypasses_total},
        {"attempts_total", stats.attempts_total},
        {"retries_total", stats.retries_total},
        {"verifier_passes_total", stats.verifier_passes_total},
        {"verifier_failures_total", stats.verifier_failures_total},
        {"snark_kills_total", stats.snark_kills_total},
        {"w_to_r_commits_total", stats.w_to_r_commits_total},
        {"r_to_w_prevented_total", stats.r_to_w_prevented_total},
        {"r_to_w_regressions_total", stats.r_to_w_regressions_total},
        {"critic_calls_total", stats.critic_calls_total},
        {"critic_flags_total", stats.critic_flags_total},
        {"critic_errors_total", stats.critic_errors_total},
        {"escalations_attempted_total", stats.escalations_attempted_total},
        {"escalations_committed_total", stats.escalations_committed_total},
        {"escalations_rejected_monotonic_total", stats.escalations_rejected_monotonic_total},
        {"nogood_rejections_total", stats.nogood_rejections_total}}},
  };
}

Json lfg_bestfit_trace_json(const MonotonicCandidateSelector& selector, LfgVerifierMode verifier_mode,
                            LfgSparsePokeMode poke_mode, bool snark_kill_enabled, bool critic_called,
                            bool critic_flagged, const std::optional<LfgCriticResult>& critic_res,
                            double critic_threshold, bool escalation_attempted, bool escalation_committed,
                            const std::string& escalation_note, bool verified_ledger_loaded,
                            bool verified_ledger_chain_verified, int verified_ledger_hits,
                            bool overlay_slot_isolated, bool separate_rmsnorm_slot_isolation) {
  Json attempts = Json::array();
  for (const LfgAttemptTraceEntry& e : selector.trace()) {
    Json row{{"attempt_index", e.attempt_index},
             {"source", e.source},
             {"poke_label", e.poke_label},
             {"verifier_passed", e.verifier_passed},
             {"snark_clean", e.snark_clean},
             {"truncated", e.truncated},
             {"committed", e.committed},
             {"r_to_w_prevented", e.r_to_w_prevented},
             {"completion_tokens", e.completion_tokens},
             {"output_sha256", e.output_sha256},
             {"verifier_reason", e.verifier_reason},
             {"snark_reason", e.snark_reason},
             {"decision_reason", e.decision_reason}};
    if (e.critic_p_fail.has_value()) row["critic_p_fail"] = *e.critic_p_fail;
    attempts.push_back(std::move(row));
  }
  Json excluded = Json::array();
  for (std::string_view id : kLfgExcludedNogoodIds) excluded.push_back(std::string(id));
  Json excluded_v2 = Json::array();
  for (std::string_view id : kLfgV2PoppedNogoodIds) excluded_v2.push_back(std::string(id));

  Json critic_json{{"called", critic_called},
                   {"flagged", critic_flagged},
                   {"threshold", critic_threshold}};
  if (critic_res.has_value()) {
    critic_json["ok"] = critic_res->ok;
    if (critic_res->ok) {
      critic_json["p_fail"] = critic_res->p_fail;
      critic_json["score_source"] = critic_res->score_source;
    } else {
      critic_json["error"] = critic_res->error;
    }
  }

  const LfgCandidateQuality& best = selector.best();
  return Json{
      {"version", std::string(kLfgBestFitVersion)},
      {"lock_sha256", std::string(kLfgBestFitLockSha256)},
      {"brine_pool_sha256", std::string(kLfgBrinePoolSha256)},
      {"verifier_mode", to_string(verifier_mode)},
      {"sparse_poke", to_string(poke_mode)},
      {"snark_kill", snark_kill_enabled},
      {"selected_attempt", best.attempt_index},
      {"selected_source", best.source},
      {"verifier_passed", best.verifier_passed},
      {"snark_clean", best.snark_clean},
      {"r_to_w_regressions", selector.r_to_w_regressions()},
      {"r_to_w_prevented", selector.r_to_w_prevented()},
      {"w_to_r_commits", selector.w_to_r_commits()},
      {"snark_kills", selector.snark_kills()},
      {"separate_rmsnorm_slot_isolation", separate_rmsnorm_slot_isolation},
      {"base_ple_edits_zero", overlay_slot_isolated},
      {"verified_ledger",
       {{"loaded", verified_ledger_loaded},
        {"chain_verified", verified_ledger_chain_verified},
        {"recall_hits", verified_ledger_hits}}},
      {"critic", std::move(critic_json)},
      {"escalation",
       {{"attempted", escalation_attempted},
        {"committed", escalation_committed},
        {"note", escalation_note}}},
      {"excluded_nogood_ids", std::move(excluded)},
      {"excluded_v2_nogood_ids", std::move(excluded_v2)},
      {"attempts", std::move(attempts)},
  };
}

}  // namespace ingine::serve
