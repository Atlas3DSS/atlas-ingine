#include "serve/chat_server.h"

#include "ingine/atlas_learner.h"
#include "ingine/belief_isa.h"
#include "ingine/jepa_seam.h"
#include "ingine/platonic_catalog.h"
#include "ingine/residual_lattice_gate.h"
#include "ingine/robot_glass_gate.h"
#include "ingine/speculative_cascade.h"
#include "ingine/stack_opt_runtime.h"
#include "ingine/tenet_vm.h"
#include "ingine/visual_diphthongs.h"

#include "core/sha256.h"
#include "engine/log.h"
#include "serve/anthropic.h"
#include "serve/http_transport.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ingine::serve {
namespace {

using engine::Clock;

constexpr auto kPollInterval = std::chrono::milliseconds(50);  // between client-disconnect checks
constexpr std::size_t kMaxPleOverlayHttpBodyBytes = 64ull << 20;
constexpr std::size_t kMaxLedgerSyncHttpBodyBytes = 16ull << 20;
constexpr std::size_t kMaxDualPolarityHttpBodyBytes = 4ull << 20;
constexpr std::size_t kMaxPackHttpBodyBytes = 32ull << 20;

std::string format_u64_hex(std::uint64_t v) {
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
  return std::string(buf, 16);
}

std::string compute_tokenizer_pin_sha256(const text::Tokenizer& tok) {
  const int vocab_n = static_cast<int>(tok.vocab_size());
  std::string payload;
  payload.reserve(static_cast<std::size_t>(std::max(vocab_n, 1)) * 8u + 32u);
  payload.append("ingine-tok-pin-v1:");
  payload.append(std::to_string(vocab_n));
  payload.push_back(':');
  for (int id = 0; id < vocab_n; ++id) {
    const std::string piece = tok.token_bytes(id);
    payload.append(std::to_string(piece.size()));
    payload.push_back(':');
    payload.append(piece);
    payload.push_back(';');
  }
  return ingine::sha256_hex(ingine::sha256_bytes(payload.data(), payload.size()));
}

std::int32_t parse_strict_vocab_token(const Json& val, int vocab_size, const char* field_name) {
  if (val.is_boolean() || !val.is_number_integer()) {
    throw BadRequest(std::string("'") + field_name + "' must be a non-negative integer token ID", field_name);
  }
  const std::int64_t v = val.get<std::int64_t>();
  if (v < 0) {
    throw BadRequest(std::string("'") + field_name + "' rejected negative sentinel token ID (< 0)", field_name);
  }
  if (vocab_size > 0 && v >= static_cast<std::int64_t>(vocab_size)) {
    throw BadRequest(std::string("'") + field_name + "' token ID out of vocab range [0, " +
                         std::to_string(vocab_size - 1) + "]",
                     field_name);
  }
  return static_cast<std::int32_t>(v);
}

std::uint64_t parse_strict_cas_epoch(const Json& val, const char* field_name) {
  if (val.is_boolean() || (!val.is_number_integer() && !val.is_number_unsigned())) {
    throw BadRequest(std::string("'") + field_name + "' must be a non-negative integer", field_name);
  }
  if (val.is_number_unsigned()) return val.get<std::uint64_t>();
  const std::int64_t v = val.get<std::int64_t>();
  if (v < 0) {
    throw BadRequest(std::string("'") + field_name + "' must be >= 0", field_name);
  }
  return static_cast<std::uint64_t>(v);
}

std::string normalized_media_type(const httplib::Request& req) {
  if (!req.has_header("Content-Type")) return {};
  std::string raw = req.get_header_value("Content-Type");
  if (const std::size_t semi = raw.find(';'); semi != std::string::npos) {
    raw.resize(semi);
  }
  std::size_t b = 0;
  while (b < raw.size() && (raw[b] == ' ' || raw[b] == '\t')) ++b;
  std::size_t e = raw.size();
  while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t')) --e;
  std::string out;
  out.reserve(e - b);
  for (std::size_t i = b; i < e; ++i) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
  }
  return out;
}

// self.path.split("?", 1)[0].rstrip("/")
std::string route_path(const httplib::Request& req) {
  std::string path = req.target.substr(0, req.target.find('?'));
  while (!path.empty() && path.back() == '/') path.pop_back();
  return path;
}

void send_json(httplib::Response& res, int status, const Json& body) {
  res.status = status;
  res.set_content(dump(body), "application/json");
}

void send_error(httplib::Response& res, int status, std::string_view message,
                const std::optional<std::string>& param = std::nullopt) {
  send_json(res, status, error_body(status, escape_non_utf8_ascii(message), param));
}

void send_anthropic_error(httplib::Response& res, int status, std::string_view message) {
  send_json(res, status, anthropic_error_body(status, escape_non_utf8_ascii(message)));
}

std::string sse(std::string_view payload) {
  std::string out;
  out.reserve(payload.size() + 8);
  out.append("data: ").append(payload).append("\n\n");
  return out;
}

double seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

// One request's state on its request thread.
struct Exchange {
  Exchange(std::shared_ptr<engine::Job> job_, text::StreamParser parser_, ChatRequest req_)
      : job(std::move(job_)), parser(std::move(parser_)), req(std::move(req_)), created(std::time(nullptr)) {}

  std::shared_ptr<engine::Job> job;
  text::StreamParser parser;
  ChatRequest req;
  int64_t created;
  std::optional<std::string> failure;
  std::optional<Clock::time_point> t_first;
  std::optional<model::GenerateStats> prefill_stats;
  std::vector<model::TokenLogprob> collected_logprobs;
  std::vector<model::TokenLogprob> pending_stream_logprobs;
};

Json token_bytes_json(const std::string& raw) {
  Json arr = Json::array();
  for (unsigned char c : raw) arr.push_back(static_cast<int>(c));
  return arr;
}

Json logprobs_json(std::span<const model::TokenLogprob> lps, const text::Tokenizer& tok) {
  Json content = Json::array();
  for (const model::TokenLogprob& lp : lps) {
    const std::int32_t id = lp.token_id;
    const std::string raw = tok.token_bytes(id);
    const std::string piece = tok.decode_lossy(std::span<const int32_t>(&id, 1));
    Json top = Json::array();
    for (const model::TopLogprobEntry& e : lp.top_logprobs) {
      const std::int32_t tid = e.token_id;
      const std::string eraw = tok.token_bytes(tid);
      const std::string epiece = tok.decode_lossy(std::span<const int32_t>(&tid, 1));
      top.push_back(Json{{"token", epiece},
                         {"logprob", static_cast<double>(e.logprob)},
                         {"bytes", token_bytes_json(eraw)}});
    }
    content.push_back(Json{{"token", piece},
                           {"logprob", static_cast<double>(lp.logprob)},
                           {"bytes", token_bytes_json(raw)},
                           {"top_logprobs", std::move(top)}});
  }
  return Json{{"content", std::move(content)}, {"refusal", nullptr}};
}

// Drains the job's output into the parser until it reports a finish reason; `gone()` is polled every
// kPollInterval and ends the exchange with ClientDisconnected. `emit` receives every batch's deltas.
void pump(Exchange& x, const std::function<bool()>& gone, const std::function<void(std::vector<text::Delta>&)>& emit) {
  Clock::time_point last_check = Clock::now();
  for (;;) {
    engine::JobBatch batch = x.job->take(kPollInterval);
    const Clock::time_point now = Clock::now();
    if (now - last_check >= kPollInterval) {
      last_check = now;
      if (gone()) throw ClientDisconnected();
    }
    if (batch.empty()) continue;
    std::vector<text::Delta> deltas;
    for (std::size_t idx = 0; idx < batch.tokens.size(); ++idx) {
      const int32_t tok = batch.tokens[idx];
      if (x.parser.finished()) continue;
      if (!x.t_first) x.t_first = Clock::now();
      std::vector<text::Delta> d = x.parser.feed(tok);
      deltas.insert(deltas.end(), std::make_move_iterator(d.begin()), std::make_move_iterator(d.end()));
      if (x.req.sampling.logprobs && idx < batch.logprobs.size()) {
        if (x.req.stream) {
          x.pending_stream_logprobs.push_back(batch.logprobs[idx]);
        } else {
          x.collected_logprobs.push_back(std::move(batch.logprobs[idx]));
        }
      }
      if (x.parser.finished()) x.job->cancel();  // stop string / stop token: nothing more to generate
    }
    if (batch.failure) x.failure = std::move(batch.failure);
    if (x.parser.error() && !x.failure) x.failure = x.parser.error();
    if (batch.end) {
      if (const auto lw = x.job->loop_witness(); lw.has_value() && !x.parser.loop_witness().has_value()) {
        x.parser.set_external_loop_witness(*lw);
      }
    }
    if (x.parser.finished() || batch.end) {
      std::vector<text::Delta> d = x.parser.finish();
      deltas.insert(deltas.end(), std::make_move_iterator(d.begin()), std::make_move_iterator(d.end()));
    }
    if (!deltas.empty()) emit(deltas);
    if (x.parser.finish_reason() || x.parser.error()) break;
  }
}

Json usage(const Exchange& x) {
  const int prompt = int(x.job->prompt_ids.size());
  const int completion = x.parser.num_tokens();
  Json details = Json::object();
  if (x.prefill_stats) {
    details["cached_tokens"] = std::clamp(x.prefill_stats->reused_tokens, 0, prompt);
  } else {
    details["cached_tokens"] = nullptr;
  }
  return Json{{"prompt_tokens", prompt},
              {"completion_tokens", completion},
              {"total_tokens", prompt + completion},
              {"prompt_tokens_details", std::move(details)}};
}

void log_done(const Exchange& x, model::KvCacheMode kv_cache_mode) {
  const Clock::time_point now = Clock::now();
  const engine::Job& job = *x.job;
  const double queued = seconds(job.t_start().value_or(now) - job.t_submit);
  const int prompt = int(job.prompt_ids.size());
  const int n = x.parser.num_tokens();
  const auto& pst = x.prefill_stats;
  const int cached = pst ? std::clamp(pst->reused_tokens, 0, prompt) : 0;
  const int recomputed = std::max(0, prompt - cached);
  const char* reuse = pst ? model::to_string(pst->reuse) : "none";
  const std::string restored_bytes =
      (pst && pst->restored_bytes) ? std::to_string(*pst->restored_bytes) : std::string("n/a");
  const std::string rate =
      x.t_first && n > 1 ? fmt::format("{:.1f} tok/s", (n - 1) / std::max(seconds(now - *x.t_first), 1e-9)) : "-";
  const std::string ttft = x.t_first ? fmt::format("{:.3f}s", seconds(*x.t_first - job.t_submit)) : "-";
  const auto& finish = x.parser.finish_reason();
  std::string elastic_suffix;
  if (pst && pst->kv_mode == "elastic-arm3") {
    elastic_suffix = fmt::format(
        " kv_mode=elastic-arm3 compactions={} rehydrated_pages={} tier2_ram_q4_bytes={} tier2_ram_total_bytes={} "
        "tier3_spilled_pages={} tier3_spilled_bytes={} tier3_rehydrated_pages={}",
        pst->elastic_compactions, pst->elastic_rehydrated_pages, pst->elastic_ram_q4_bytes,
        pst->elastic_parked_ram_bytes, pst->elastic_spilled_pages, pst->elastic_spilled_disk_bytes,
        pst->elastic_spill_rehydrated_pages);
  }
  engine::server_log().info(
      "{}: kv_cache_mode={} prompt={} cached={} recomputed={} reuse={} restored_bytes={} render_reused={} "
      "render_ms={:.2f} completion={} finish={} queued={:.3f}s ttft={} decode={}{}{}",
      job.id, model::to_string(kv_cache_mode), prompt, cached, recomputed, reuse, restored_bytes,
      x.req.render_stats.reused_text_tokens, x.req.render_stats.render_ms, n, finish ? *finish : std::string("None"),
      queued, ttft, rate, elastic_suffix, x.failure ? " error=" + *x.failure : std::string());
}

Json elastic_kv_tier_counters_json(const model::ElasticKvTierCounters& c) {
  return Json{{"prompt_tokens", c.prompt_tokens},
              {"tier1_active_tokens", c.tier1_active_tokens},
              {"tier1_active_kv_bytes", c.tier1_active_kv_bytes},
              {"tier2_ram_q4_pages", c.tier2_ram_q4_pages},
              {"tier2_ram_q4_bytes", c.tier2_ram_q4_bytes},
              {"tier2_ram_index_bytes", c.tier2_ram_index_bytes},
              {"tier2_ram_total_bytes", c.tier2_ram_total_bytes},
              {"tier3_nvme_spilled_pages", c.tier3_nvme_spilled_pages},
              {"tier3_nvme_spilled_bytes", c.tier3_nvme_spilled_bytes},
              {"tier3_nvme_rehydrated_pages", c.tier3_nvme_rehydrated_pages},
              {"tier3_nvme_crc_errors", c.tier3_nvme_crc_errors},
              {"tier3_nvme_io_errors", c.tier3_nvme_io_errors},
              {"compactions", c.compactions},
              {"rehydrated_pages", c.rehydrated_pages}};
}

Json elastic_kv_telemetry_json(const model::ElasticKvTelemetry& t) {
  Json tier2{{"q4_cap_bytes", t.tier2_ram_q4_cap_bytes ? Json(*t.tier2_ram_q4_cap_bytes) : Json(nullptr)},
             {"live_q4_pages", t.live.tier2_ram_q4_pages},
             {"live_q4_bytes", t.live.tier2_ram_q4_bytes},
             {"live_index_bytes", t.live.tier2_ram_index_bytes},
             {"live_total_bytes", t.live.tier2_ram_total_bytes}};
  Json tier3{{"enabled", t.tier3_nvme_enabled},
             {"spill_file_path", t.tier3_nvme_enabled ? Json(t.tier3_nvme_spill_path) : Json(nullptr)},
             {"unlink_on_close", t.tier3_nvme_unlink_on_close},
             {"live_spilled_pages", t.live.tier3_nvme_spilled_pages},
             {"live_spilled_bytes", t.live.tier3_nvme_spilled_bytes},
             {"live_rehydrated_pages", t.live.tier3_nvme_rehydrated_pages},
             {"live_crc_errors", t.live.tier3_nvme_crc_errors},
             {"live_io_errors", t.live.tier3_nvme_io_errors}};
  Json tier1{{"max_ctx_tokens", t.tier1_max_ctx_tokens},
             {"vram_max_tokens", t.tier1_vram_max_tokens},
             {"vram_target_tokens", t.tier1_vram_target_tokens},
             {"kv_format", t.tier1_kv_format},
             {"allocated_kv_bytes", t.tier1_allocated_kv_bytes},
             {"live_active_tokens", t.live.tier1_active_tokens},
             {"live_active_kv_bytes", t.live.tier1_active_kv_bytes}};
  return Json{{"enabled", t.enabled},
              {"mode", t.mode},
              {"request_active", t.request_active},
              {"retrieval_v3_preset", t.retrieval_v3_preset},
              {"tier1_gpu", std::move(tier1)},
              {"tier2_ram", std::move(tier2)},
              {"tier3_nvme", std::move(tier3)},
              {"last_request", t.has_last_request ? elastic_kv_tier_counters_json(t.last_request) : Json(nullptr)},
              {"cumulative",
               Json{{"requests", t.cumulative_requests},
                    {"compactions", t.cumulative_compactions},
                    {"spilled_pages", t.cumulative_spilled_pages},
                    {"spilled_bytes", t.cumulative_spilled_bytes},
                    {"spill_rehydrated_pages", t.cumulative_spill_rehydrated_pages},
                    {"crc_errors", t.cumulative_crc_errors},
                    {"io_errors", t.cumulative_io_errors}}}};
}

void log_disconnected(const Exchange& x) {
  engine::server_log().info("{}: client disconnected after {} tokens; cancelled", x.job->id, x.parser.num_tokens());
}

Json persona_meta_json(const persona::PersonaProfile& p) {
  return Json{{"profile", p.name},
              {"persona_fingerprint", p.fingerprint_sha256},
              {"status", persona::to_string(p.effective_status)},
              {"spec_sha256", p.spec_sha256}};
}

Json qsa_widen_trace_json(const QsaWidenAuditTrace& tr) {
  Json entries = Json::array();
  for (const auto& e : tr.entries) {
    entries.push_back(Json{{"attempt_index", e.attempt_index},
                           {"budget_tokens", e.budget_tokens},
                           {"verifier_passed", e.verifier_passed},
                           {"output_sha256", e.output_sha256},
                           {"reason", e.reason},
                           {"parent_root", e.parent_root},
                           {"entry_root", e.entry_root}});
  }
  return Json{{"verifiable_query", tr.verifiable_query},
              {"committed", tr.committed},
              {"used_dense_fallback", tr.used_dense_fallback},
              {"attempts", tr.attempts},
              {"widen_fires", tr.widen_fires},
              {"final_budget_tokens", tr.final_budget_tokens},
              {"genesis_root", tr.genesis_root},
              {"head_root", tr.head_root},
              {"entries", std::move(entries)}};
}

Json qsa_decode_stats_json(const QsaDecodeStats& qs) {
  return Json{{"enabled", qs.enabled},
              {"schema_variant", qs.schema_variant},
              {"num_sidecar_layers", qs.num_sidecar_layers},
              {"top_k_tokens", qs.top_k_tokens},
              {"block_size", qs.block_size},
              {"sink_tokens", qs.sink_tokens},
              {"local_tokens", qs.local_tokens},
              {"decode_steps", qs.decode_steps},
              {"sparse_decode_steps", qs.sparse_decode_steps},
              {"dense_fallback_steps", qs.dense_fallback_steps},
              {"attended_kv_tokens", qs.attended_kv_tokens},
              {"dense_kv_tokens", qs.dense_kv_tokens},
              {"kv_read_fraction", qs.decode_kv_read_fraction()},
              {"widen_queries", qs.widen_queries},
              {"widen_fires", qs.widen_fires},
              {"widen_commits", qs.widen_commits},
              {"widen_tombstones", qs.widen_tombstones},
              {"widen_dense_fallbacks", qs.widen_dense_fallbacks}};
}

Json ple_overlay_status_json(const model::PleOverlayStatus& st) {
  return Json{{"supported", st.supported},
              {"active", st.active},
              {"entry_count", st.entry_count},
              {"overlay_bytes", st.overlay_bytes},
              {"serialized_bytes", st.serialized_bytes},
              {"overlay_hits", st.overlay_hits},
              {"base_ple_edits", st.base_ple_edits},
              {"ple_cache_hits", st.ple_cache_hits},
              {"ple_cache_misses", st.ple_cache_misses},
              {"ple_cache_evictions", st.ple_cache_evictions},
              {"ple_cache_bytes", st.ple_cache_bytes},
              {"ple_cache_slots", st.ple_cache_slots},
              {"ple_mmap_bytes", st.ple_mmap_bytes},
              {"ple_table_rows", st.ple_table_rows},
              {"ple_head_dim", st.ple_head_dim},
              {"ple_n_heads", st.ple_n_heads},
              {"prefix_cache_invalidations", st.prefix_cache_invalidations}};
}

Json ngram_capabilities_json(const ngram::NGramCapabilities& caps) {
  return Json{{"has_native_engram_table", caps.has_native_engram_table},
              {"supports_plovl01_overlay", caps.supports_plovl01_overlay},
              {"supports_external_ngram_draft", caps.supports_external_ngram_draft},
              {"supports_verified_ledger", caps.supports_verified_ledger},
              {"supports_token_logprobs", caps.supports_token_logprobs},
              {"native_max_ngram_size", caps.native_max_ngram_size},
              {"native_head_dim", caps.native_head_dim},
              {"native_table_layers", caps.native_table_layers},
              {"native_table_rows", caps.native_table_rows}};
}

Json ngram_telemetry_json(const ngram::NGramTelemetry& tel) {
  const double avg_lookup_ms =
      tel.native_lookups > 0 ? (tel.native_lookup_ms_total / static_cast<double>(tel.native_lookups)) : 0.0;
  return Json{{"active_kind", ngram::to_string(tel.active_kind)},
              {"effective_policy", ngram::to_string(tel.effective_policy)},
              {"human_override", tel.human_override},
              {"native_lookups", tel.native_lookups},
              {"native_cache_hits", tel.native_cache_hits},
              {"native_cache_misses", tel.native_cache_misses},
              {"native_cache_evictions", tel.native_cache_evictions},
              {"overlay_hits", tel.overlay_hits},
              {"overlay_entries", tel.overlay_entries},
              {"base_table_edits", tel.base_table_edits},
              {"native_lookup_ms_total", tel.native_lookup_ms_total},
              {"engram_ms", avg_lookup_ms},
              {"draft_queries", tel.draft_queries},
              {"draft_hits", tel.draft_hits},
              {"draft_proposed_tokens", tel.draft_proposed_tokens},
              {"draft_accepted_tokens", tel.draft_accepted_tokens},
              {"draft_auto_cooloff_steps", tel.draft_auto_cooloff_steps},
              {"ledger_exact_hits", tel.ledger_exact_hits},
              {"ledger_ngram_hits", tel.ledger_ngram_hits},
              {"ledger_misses", tel.ledger_misses},
              {"ledger_quarantine_blocks", tel.ledger_quarantine_blocks}};
}

Json loop_witness_json(const model::LoopWitness& w) {
  Json out{{"detected", w.detected},
           {"layer", model::to_string(w.layer)},
           {"action", model::to_string(w.action_taken)},
           {"period", w.period},
           {"start_offset", w.start_offset},
           {"repeats", w.repeats},
           {"hash", w.hash_sha256},
           {"reason", w.reason},
           {"tokens_saved_estimate", w.tokens_saved_estimate},
           {"ban_count", w.ban_count}};
  if (w.next_predicted_token >= 0) out["next_predicted_token"] = w.next_predicted_token;
  if (!w.tool_name.empty()) out["tool_name"] = w.tool_name;
  if (!w.finish_reason.empty()) out["finish_reason"] = w.finish_reason;
  if (w.simhash_hamming >= 0) out["simhash_hamming"] = w.simhash_hamming;
  return out;
}

Json policy_layer_json(const model::PolicyLayer& layer) {
  Json out = Json::object();
  for (model::PolicyFeature f : model::kAllPolicyFeatures) {
    const auto v = layer.slot(f);
    out[model::to_string(f)] = v.has_value() ? Json(model::to_string(*v)) : Json();
  }
  return out;
}

Json policy_resolution_json(const model::PolicyResolution& r) {
  return Json{{"feature", model::to_string(r.feature)},
              {"requested_policy", model::to_string(r.requested_policy)},
              {"requested_short", model::to_short_string(r.requested_policy)},
              {"effective_mode", r.effective_mode},
              {"effective_enabled", r.effective_enabled},
              {"human_override", r.human_override},
              {"supported", r.supported},
              {"source", model::to_string(r.source)},
              {"reason", r.reason}};
}

void set_policy_headers(httplib::Response& res, const ChatRequest& req, int loop_events) {
  const auto& lg = req.resolved_policies.get(model::PolicyFeature::LoopGuard);
  const auto& ng = req.resolved_policies.get(model::PolicyFeature::NgramDraft);
  const auto& vl = req.resolved_policies.get(model::PolicyFeature::VerifiedLedger);
  res.set_header("X-Ingine-Loop-Guard", lg.effective_mode);
  res.set_header("X-Ingine-Loop-Guard-Source", model::to_string(lg.source));
  res.set_header("X-Ingine-Loop-Action", model::to_string(req.sampling.loop_guard.action));
  res.set_header("X-Ingine-Loop-Events", std::to_string(std::max(0, loop_events)));
  res.set_header("X-Ingine-Ngram-Policy", ng.effective_mode);
  res.set_header("X-Ingine-Ngram-Active", ng.effective_enabled ? "true" : "false");
  res.set_header("X-Ingine-Verified-Ledger-Policy", vl.effective_mode);
  res.set_header("X-Ingine-Verified-Ledger-Active", vl.effective_enabled ? "true" : "false");
  res.set_header("X-Ingine-Policy-Override", req.resolved_policies.any_human_override() ? "true" : "false");
}

void configure_parser_loop_guard(text::StreamParser& parser, const ChatRequest& req) {
  parser.set_loop_detector(req.sampling.loop_guard);
  for (const HistoricalToolTurn& h : req.tool_history) {
    parser.prime_tool_history(h.name, h.arguments_json, h.result_text);
  }
}

void set_qsa_widen_headers(httplib::Response& res, const QsaWidenAuditTrace& tr) {
  res.set_header("X-Ingine-Qsa-Widen-Attempts", std::to_string(tr.attempts));
  res.set_header("X-Ingine-Qsa-Widen-Fires", std::to_string(tr.widen_fires));
  res.set_header("X-Ingine-Qsa-Widen-Committed", tr.committed ? "true" : "false");
  res.set_header("X-Ingine-Qsa-Widen-Final-Budget",
                 tr.final_budget_tokens == kQsaBudgetDense ? "dense" : std::to_string(tr.final_budget_tokens));
}

bool is_ipv4_loopback(std::string_view sv) noexcept {
  // Strictly parse dotted quad 127.b.c.d with 0..255 decimal octets and no leading zeros/junk.
  int parts[4] = {0, 0, 0, 0};
  int pi = 0;
  std::size_t i = 0u;
  while (pi < 4) {
    if (i >= sv.size()) return false;
    const std::size_t start = i;
    int val = 0;
    while (i < sv.size() && sv[i] != '.') {
      const unsigned char c = static_cast<unsigned char>(sv[i]);
      if (c < '0' || c > '9') return false;
      val = val * 10 + (c - '0');
      if (val > 255) return false;
      ++i;
    }
    const std::size_t len = i - start;
    if (len == 0u || len > 3u || (len > 1u && sv[start] == '0')) return false;
    parts[pi++] = val;
    if (pi < 4) {
      if (i >= sv.size() || sv[i] != '.') return false;
      ++i;
    }
  }
  return i == sv.size() && parts[0] == 127;
}

bool is_loopback_host_lower(std::string_view host) noexcept {
  if (host == "localhost" || host == "::1" || host == "0:0:0:0:0:0:0:1") return true;
  if (is_ipv4_loopback(host)) return true;
  if (host.size() > 7u && host.substr(0, 7u) == "::ffff:" && is_ipv4_loopback(host.substr(7u))) {
    return true;
  }
  return false;
}

bool is_loopback_peer(std::string_view addr) {
  std::string h(addr);
  if (h.size() >= 2u && h.front() == '[' && h.back() == ']') {
    h = h.substr(1u, h.size() - 2u);
  }
  for (char& c : h) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return is_loopback_host_lower(h);
}

bool is_valid_host_port(std::string_view port) noexcept {
  if (port.empty() || port.size() > 5u) return false;
  int val = 0;
  for (unsigned char c : port) {
    if (c < '0' || c > '9') return false;
    val = val * 10 + (c - '0');
  }
  return val >= 1 && val <= 65535;
}

bool split_authority_host_port(std::string_view raw, std::string& host_lower, std::string& port_out) {
  std::size_t b = 0;
  while (b < raw.size() && (raw[b] == ' ' || raw[b] == '\t')) ++b;
  std::size_t e = raw.size();
  while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t')) --e;
  const std::string_view trimmed = raw.substr(b, e - b);
  if (trimmed.empty()) return false;
  port_out.clear();
  std::string host;
  if (trimmed.front() == '[') {
    const std::size_t close = trimmed.find(']');
    if (close == std::string_view::npos) return false;
    host = std::string(trimmed.substr(1, close - 1));
    const std::string_view tail = trimmed.substr(close + 1u);
    if (!tail.empty()) {
      if (tail.front() != ':' || !is_valid_host_port(tail.substr(1u))) return false;
      port_out = std::string(tail.substr(1u));
    }
  } else {
    const std::size_t colon = trimmed.find(':');
    if (colon != std::string_view::npos) {
      if (trimmed.find(':', colon + 1u) != std::string_view::npos) return false;
      if (!is_valid_host_port(trimmed.substr(colon + 1u))) return false;
      host = std::string(trimmed.substr(0, colon));
      port_out = std::string(trimmed.substr(colon + 1u));
    } else {
      host = std::string(trimmed);
    }
  }
  if (host.empty()) return false;
  for (char& c : host) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  host_lower = std::move(host);
  return true;
}

bool is_allowed_pack_host_header(const httplib::Request& req, const std::string& bound_host) {
  if (req.get_header_value_count("Host") != 1u) return false;
  std::string host;
  std::string port;
  if (!split_authority_host_port(req.get_header_value("Host"), host, port)) return false;
  if (is_loopback_host_lower(host)) return true;
  if (!bound_host.empty() && bound_host != "0.0.0.0" && bound_host != "::") {
    std::string bh = bound_host;
    for (char& c : bh) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (host == bh) return true;
  }
  return false;
}

// Allows same-origin browser requests (Origin scheme://host[:port] matching Host header) on standard
// OpenAI/Anthropic chat endpoints while continuing to reject cross-origin / null / mismatched-port Origins.
bool is_same_origin_chat_request(const httplib::Request& req) {
  if (req.get_header_value_count("Origin") != 1u || req.get_header_value_count("Host") != 1u) return false;
  std::string raw_origin = req.get_header_value("Origin");
  std::size_t b = 0;
  while (b < raw_origin.size() && (raw_origin[b] == ' ' || raw_origin[b] == '\t')) ++b;
  std::size_t e = raw_origin.size();
  while (e > b && (raw_origin[e - 1] == ' ' || raw_origin[e - 1] == '\t')) --e;
  const std::string_view origin = std::string_view(raw_origin).substr(b, e - b);
  std::string_view auth;
  std::string default_port;
  if (origin.size() > 7u && origin.substr(0, 7u) == "http://") {
    auth = origin.substr(7u);
    default_port = "80";
  } else if (origin.size() > 8u && origin.substr(0, 8u) == "https://") {
    auth = origin.substr(8u);
    default_port = "443";
  } else {
    return false;
  }
  if (auth.find('/') != std::string_view::npos || auth.find('?') != std::string_view::npos ||
      auth.find('#') != std::string_view::npos) {
    return false;
  }
  std::string o_host, o_port, h_host, h_port;
  if (!split_authority_host_port(auth, o_host, o_port)) return false;
  if (!split_authority_host_port(req.get_header_value("Host"), h_host, h_port)) return false;
  if (o_host != h_host) return false;
  const std::string eff_o_port = o_port.empty() ? default_port : o_port;
  const std::string eff_h_port = h_port.empty() ? default_port : h_port;
  return eff_o_port == eff_h_port;
}

// Restores standard OpenAI/Anthropic client compatibility on chat routes:
// accepts application/json, application/*+json, missing Content-Type, and curl -d
// (application/x-www-form-urlencoded without an Origin header), while rejecting text/plain (415).
bool is_compatible_chat_media_type(const httplib::Request& req) {
  const std::string mt = normalized_media_type(req);
  if (mt == "application/json") return true;
  if (mt.size() > 17u && mt.rfind("application/", 0) == 0 && mt.ends_with("+json")) return true;
  if (mt.empty() && !req.has_header("Origin")) return true;
  if (mt == "application/x-www-form-urlencoded" && !req.has_header("Origin")) return true;
  return false;
}

void set_recall_headers(httplib::Response& res, const ledger::RecallRequestOutcome& ro) {
  res.set_header("X-Ingine-Recall-Mode", ledger::to_string(ro.effective_mode));
  res.set_header("X-Ingine-Recall-Source", ro.mode_source);
  res.set_header("X-Ingine-Recall-Hits", std::to_string(ro.hits));
  res.set_header("X-Ingine-Recall-Quarantined", std::to_string(ro.quarantined));
  res.set_header("X-Ingine-Recall-Root-Preserved", ro.root_prefix_preserved ? "true" : "false");
}

engine::QsaWidenJobConfig make_qsa_widen_job_config(const QsaWidenRequestConfig& cfg, const text::ChatFormat& fmt,
                                                    std::vector<int32_t> prefill_ids, std::vector<std::string> stop,
                                                    bool forbid_thinking = false) {
  engine::QsaWidenJobConfig jcfg;
  jcfg.is_verifiable = cfg.verifiable;
  jcfg.schedule_override = cfg.schedule_override;
  jcfg.detokenize_fn = [&fmt, p_ids = std::move(prefill_ids), stops = std::move(stop), forbid_thinking](
                           std::span<const std::int32_t> tokens) -> std::string {
    text::StreamParser sp = fmt.parser(p_ids, stops, {}, forbid_thinking);
    for (std::int32_t tok : tokens) {
      if (sp.finished()) break;
      (void)sp.feed(tok);
    }
    (void)sp.finish();
    return sp.error().has_value() ? std::string{} : sp.result().content;
  };
  const QsaWidenVerifierMode mode = cfg.verifier_mode;
  const std::string expected = cfg.expected;
  jcfg.verifier_fn = [mode, expected](const std::string& cand) -> QsaVerifyOutcome {
    switch (mode) {
      case QsaWidenVerifierMode::NonEmpty: {
        const bool ok = cand.find_first_not_of(" \t\r\n") != std::string::npos;
        return {ok, ok ? "pass_non_empty" : "fail_empty"};
      }
      case QsaWidenVerifierMode::JsonObject: {
        try {
          const Json parsed = parse_strict_http_json(cand);
          const bool ok = parsed.is_object();
          return {ok, ok ? "pass_json_object" : "fail_not_json_object"};
        } catch (const std::exception&) {
          return {false, "fail_invalid_json"};
        }
      }
      case QsaWidenVerifierMode::Contains: {
        const bool ok = cand.find(expected) != std::string::npos;
        return {ok, ok ? "pass_contains" : "fail_missing_expected"};
      }
      case QsaWidenVerifierMode::ExactMatch: {
        const bool ok = (cand == expected);
        return {ok, ok ? "pass_exact_match" : "fail_exact_mismatch"};
      }
      default:
        return {false, "fail_no_verifier"};
    }
  };
  return jcfg;
}

Json chunk(const Exchange& x, const std::string& model_id, Json delta, const std::optional<std::string>& finish,
           Json logprobs = nullptr) {
  Json c{{"id", x.job->id},
         {"object", "chat.completion.chunk"},
         {"created", x.created},
         {"model", model_id},
         {"system_fingerprint", nullptr},
         {"choices", Json::array({Json{{"index", 0},
                                       {"delta", std::move(delta)},
                                       {"logprobs", std::move(logprobs)},
                                       {"finish_reason", finish ? Json(*finish) : Json()}}})}};
  if (x.req.include_usage) c["usage"] = nullptr;
  if (finish && x.req.sampling.persona) c["persona_metadata"] = persona_meta_json(*x.req.sampling.persona);
  if (finish && x.parser.loop_witness().has_value()) {
    c["atlas_loop_event"] = loop_witness_json(*x.parser.loop_witness());
  }
  return c;
}

struct StreamState {
  explicit StreamState(std::shared_ptr<Exchange> x_) : x(std::move(x_)) {}
  std::shared_ptr<Exchange> x;
  std::atomic<bool> cancelled{false};
  std::atomic<bool> started{false};
};

}  // namespace

ChatServer::ChatServer(model::Generator& generator, const text::ChatFormat& fmt, ServerOptions options)
    : generator_(generator),
      fmt_(fmt),
      model_id_(options.model_id.empty() ? generator.model_id() : options.model_id),
      model_family_(generator.model_family()),
      max_model_len_(options.max_model_len ? options.max_model_len : generator.max_model_len()),
      dense_max_model_len_(options.max_model_len ? std::min(options.max_model_len, generator.dense_max_model_len())
                                                 : generator.dense_max_model_len()),
      elastic_kv_enabled_(generator.elastic_kv_enabled() && max_model_len_ > dense_max_model_len_),
      server_kv_mode_(elastic_kv_enabled_ ? "elastic-arm3" : "dense"),
      kv_cache_mode_(generator.kv_cache_mode()),
      supported_kv_cache_modes_(generator.supported_kv_cache_modes()),
      loop_passes_(generator.loop_passes()),
      loopcd_mode_(generator.loopcd_mode()),
      ngram_draft_policy_(generator.ngram_draft_policy()),
      backend_name_(generator.backend_name()),
      device_arch_(generator.device_arch()),
      content_sha256_(generator.content_sha256()),
      supports_logit_masker_(generator.supports_logit_masker()),
      supports_audio_(generator.supports_audio()),
      is_encoder_only_(generator.is_encoder_only()),
      supports_embeddings_(generator.supports_embeddings()),
      supports_qsa_widen_(generator.supports_qsa_widen()),
      supports_ple_overlay_(generator.supports_ple_overlay()),
      supports_kv_rollback_(generator.supports_kv_rollback()),
      supports_ngram_draft_(generator.supports_ngram_draft()),
      cli_policy_defaults_(options.cli_policy_defaults),
      cli_ngram_draft_explicit_(options.cli_ngram_draft_explicit),
      cli_loop_guard_defaults_(options.cli_loop_guard_defaults),
      pack_options_(options.pack_options),
      embedding_dim_(generator.embedding_dim()),
      tap_embedding_dim_(generator.tap_embedding_dim()),
      num_tap_layers_(generator.num_tap_layers()),
      matryoshka_dims_(generator.matryoshka_dims()),
      embedding_prompt_prefixes_(generator.embedding_prompt_prefixes()),
      has_platos_key_(generator.has_platos_key()),
      platos_key_out_dim_(generator.platos_key_out_dim()),
      platos_key_tap_spec_(generator.platos_key_tap_spec()),
      platos_key_(generator.platos_key()),
      sampling_defaults_(options.sampling),
      image_options_([&] {
        ImageOptions images = options.images;
        images.enabled = images.enabled && generator.supports_images();
        return images;
      }()),
      personas_(std::move(options.personas)),
      cache_namespace_header_(std::move(options.cache_namespace_header)),
      created_(std::time(nullptr)),
      scheduler_(generator, fmt.stop_ids(), options.max_queue, fmt.stop_channel_config()),
      tandem_(std::move(options.tandem)),
      auto_scale_(std::move(options.auto_scale)),
      lfg_bestfit_(std::move(options.lfg_bestfit)),
      verified_ledger_(options.verified_ledger_bridge
                           ? std::move(options.verified_ledger_bridge)
                           : std::make_shared<VerifiedLedgerBridge>(std::move(options.verified_ledger))) {
  dual_polarity_tokenizer_sha256_ = compute_tokenizer_pin_sha256(fmt_.tokenizer());
  dual_polarity_ring_ =
      std::make_shared<model::NgramCorpusRing>(dual_polarity_tokenizer_sha256_, std::span<const std::int32_t>{},
                                               /*min_n=*/3, /*max_n=*/5, /*table_slots=*/65536);
  if (verified_ledger_) {
    verified_ledger_->attach_dual_polarity_ring(dual_polarity_ring_);
  }
  validate_auto_scale_options(auto_scale_);
  validate_lfg_bestfit_options(lfg_bestfit_);
  if (lfg_bestfit_.enabled && tandem_.enabled) {
    throw std::invalid_argument("ChatServer: --lfg-bestfit cannot be combined with --mode tandem-array");
  }
  {
    std::random_device rd;
    auto rand_u64 = [&]() -> std::uint64_t {
      return (static_cast<std::uint64_t>(rd()) << 32u) ^ static_cast<std::uint64_t>(rd());
    };
    lfg_hop_token_ = format_u64_hex(rand_u64()) + format_u64_hex(rand_u64());
  }
  if (verified_ledger_ && verified_ledger_->is_loaded()) {
    user_ledger_backup_ = verified_ledger_->snapshot_entries();
  }
  if (!options.pack_path.empty()) {
    PreparedDropinPack prepared =
        prepare_dropin_pack_from_path(options.pack_path, fmt_.tokenizer(), pack_options_);
    const PackRuntimeStatus pst = install_prepared_pack(std::move(prepared));
    engine::server_log().info(
        "drop-in pack loaded at boot: source='{}' type={} green={} yellow={} red={} l1_tokens={} l2_entries={} l3={}",
        pst.source_path, pst.source_type, pst.voi.green, pst.voi.yellow, pst.voi.red, pst.l1_tokens, pst.l2_entries,
        pst.l3_status);
  }
  {
    // Fail-loud validation of CLI policy defaults against backend + ledger + pack capabilities at server construction.
    const model::PolicyCapabilities caps = effective_policy_capabilities(/*verifiable_request=*/false);
    const model::ResolvedRuntimePolicies init_pol = model::resolve_all_policies(caps, cli_policy_defaults_);
    if (init_pol.enabled(model::PolicyFeature::LoopGuard) &&
        cli_loop_guard_defaults_.action == model::LoopAction::RollbackAndFork &&
        !init_pol.enabled(model::PolicyFeature::KvFork)) {
      throw std::invalid_argument(
          "policy conflict: --loop-action rollback requires kv_fork/rollback capability, which is disabled or unsupported");
    }
  }
  if (tandem_.enabled) {
    if (!tandem_.deep_generator || !tandem_.deep_fmt) {
      throw std::invalid_argument("ChatServer: tandem-array mode requires non-null deep_generator and deep_fmt");
    }
    if (tandem_.clause_min_tokens < 1 || tandem_.clause_max_tokens < tandem_.clause_min_tokens) {
      throw std::invalid_argument("ChatServer: tandem clause_min_tokens must be >= 1 and <= clause_max_tokens");
    }
    deep_model_id_ = tandem_.deep_model_id.empty() ? tandem_.deep_generator->model_id() : tandem_.deep_model_id;
    deep_model_family_ = tandem_.deep_generator->model_family();
    deep_max_model_len_ =
        tandem_.deep_max_model_len > 0 ? tandem_.deep_max_model_len : tandem_.deep_generator->max_model_len();
    deep_supports_images_ = tandem_.deep_generator->supports_images();
    deep_supports_logit_masker_ = tandem_.deep_generator->supports_logit_masker();
    deep_scheduler_ = std::make_unique<engine::Scheduler>(
        *tandem_.deep_generator, tandem_.deep_fmt->stop_ids(), options.max_queue,
        tandem_.deep_fmt->stop_channel_config());
  }
  if (platos_key_) {
    platos_key_->validate_binding(model_id_, model_family_, embedding_dim_, num_tap_layers_, tap_embedding_dim_);
  }
  if (!options.warm_start_prompt.empty()) {
    if (!cache_namespace_header_.empty() && options.warm_start_namespace.empty()) {
      throw std::invalid_argument(
          "warm_start_prompt with cache_namespace_header requires a non-empty warm_start_namespace");
    }
    if (cache_namespace_header_.empty() && !options.warm_start_namespace.empty()) {
      throw std::invalid_argument("warm_start_namespace requires cache_namespace_header to be configured");
    }
    const text::RenderedPrompt rendered = fmt_.render_system_prefix(options.warm_start_prompt);
    if (int(rendered.ids.size()) >= dense_max_model_len_) {
      throw std::invalid_argument("warm-start system prompt has " + std::to_string(rendered.ids.size()) +
                                  " tokens; leaves no generation room within max_model_len " +
                                  std::to_string(dense_max_model_len_));
    }
    model::Sampling ws_sampling = sampling_defaults_;
    if (personas_) {
      ws_sampling.persona = personas_->resolve("");
    }
    const model::Prompt ws_prompt{rendered.ids, {}, rendered.root_prefix_tokens, options.warm_start_namespace,
                                  /*bypass_prefix_cache=*/false};
    const model::GenerateStats ws_stats = generator.warm_start(ws_prompt, ws_sampling);
    warm_start_ = true;
    warm_start_tokens_ = int(rendered.ids.size());
    engine::server_log().info("warm-start prefilled {} system-prompt tokens in {:.3f}s (namespace='{}')",
                              warm_start_tokens_, ws_stats.prefill_seconds, options.warm_start_namespace);
  } else if (!options.warm_start_namespace.empty()) {
    throw std::invalid_argument("warm_start_namespace requires warm_start_prompt");
  }
  // Size the HTTP pool for concurrent active slots + waiting requests + /health probes (never starve at B=64).
  const int http_threads = std::max(16, generator.max_batch_size() + options.max_queue + 16);
  server_.new_task_queue = [http_threads] { return new httplib::ThreadPool(std::size_t(http_threads), 1024); };
  server_.set_socket_options(configure_http_server_socket);
  register_routes();
}

ChatServer::~ChatServer() { stop(); }

void ChatServer::register_routes() {
  server_.set_logger([](const httplib::Request& req, const httplib::Response& res) {
    engine::server_log().debug("{} \"{} {} {}\" {} -", req.remote_addr, req.method, req.target, req.version,
                               res.status);
  });
  server_.Get(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) { handle_get(req, res); });
  server_.Post(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) { handle_post(req, res); });
  server_.Delete(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) { handle_delete(req, res); });
}

Json ChatServer::supported_kv_cache_modes_json() const {
  Json arr = Json::array();
  for (model::KvCacheMode m : supported_kv_cache_modes_) {
    const std::string s = model::to_string(m);
    if (std::find(arr.begin(), arr.end(), s) == arr.end()) arr.push_back(s);
  }
  const std::string active = model::to_string(kv_cache_mode_);
  if (std::find(arr.begin(), arr.end(), active) == arr.end()) arr.push_back(active);
  return arr;
}

Json ChatServer::model_card() const {
  Json modalities = Json::array({"text"});
  if (image_options_.enabled) modalities.push_back("image");
  if (supports_audio_) modalities.push_back("audio");
  Json card{{"id", model_id_},
            {"object", "model"},
            {"created", created_},
            {"owned_by", "ingine"},
            {"model_family", model_family_},
            {"max_model_len", max_model_len_},
            {"dense_max_model_len", dense_max_model_len_},
            {"elastic_kv_enabled", elastic_kv_enabled_},
            {"elastic_kv_mode", server_kv_mode_},
            {"elastic_repulsor_enabled", model::kElasticKvRepulsorDefaultEnabled},
            {"kv_cache_mode", model::to_string(kv_cache_mode_)},
            {"supported_kv_cache_modes", supported_kv_cache_modes_json()},
            {"kv_cache_mode_mutable", false},
            {"loop_passes", loop_passes_},
            {"loopcd", model::to_string(loopcd_mode_)},
            {"ngram_draft", model::to_string(ngram_draft_policy_)},
            {"supports_structured_output", supports_logit_masker_},
            {"supports_embeddings", supports_embeddings_},
            {"supports_qsa_widen", supports_qsa_widen_},
            {"supports_ple_overlay", supports_ple_overlay_},
            {"ngram_capabilities", ngram_capabilities_json(generator_.ngram_capabilities())},
            {"embedding_dim", embedding_dim_},
            {"num_tap_layers", num_tap_layers_},
            {"platos_key_loaded", has_platos_key_},
            {"platos_key_out_dim", platos_key_out_dim_},
            {"platonic_support", ingine::wave37::platonic_model_card_support_json(model_family_)},
            {"input_modalities", std::move(modalities)}};
  if (is_encoder_only_) card["encoder_only"] = true;
  if (!backend_name_.empty()) card["backend"] = backend_name_;
  if (!device_arch_.empty()) card["selected_device_arch"] = device_arch_;
  if (content_sha256_.has_value() && !content_sha256_->empty()) card["content_sha256"] = *content_sha256_;
  if (!matryoshka_dims_.empty()) card["matryoshka_dims"] = matryoshka_dims_;
  if (!embedding_prompt_prefixes_.empty()) {
    Json pnames = Json::array();
    for (const auto& [k, _] : embedding_prompt_prefixes_) pnames.push_back(k);
    card["supported_prompt_names"] = std::move(pnames);
  }
  if (!platos_key_tap_spec_.empty()) card["platos_key_tap_spec"] = platos_key_tap_spec_;
  if (platos_key_) {
    const auto& pm = platos_key_->metadata();
    card["platos_key_sha256"] = pm.file_sha256;
    card["platos_key_layout"] = pm.tensor_layout;
    if (!pm.donor_model.empty()) card["platos_key_donor_model"] = pm.donor_model;
    if (!pm.cartridge_id.empty()) card["platos_key_cartridge_id"] = pm.cartridge_id;
    if (pm.expected_tap_layer.has_value()) card["platos_key_tap_layer"] = *pm.expected_tap_layer;
  }
  if (tandem_.enabled) {
    card["mode"] = "tandem-array";
    card["tandem_policy"] = to_string(tandem_.policy);
    card["fast_model"] = model_id_;
    card["deep_model"] = deep_model_id_;
    card["deep_model_family"] = deep_model_family_;
    card["deep_max_model_len"] = deep_max_model_len_;
    card["deep_devices"] = tandem_.deep_device_ids;
    card["deep_split_layer"] = tandem_.deep_split_layer;
    card["clause_min_tokens"] = tandem_.clause_min_tokens;
    card["clause_max_tokens"] = tandem_.clause_max_tokens;
  }
  if (const std::string tj = generator_.telemetry_json(); !tj.empty()) {
    try {
      card["muse_glimmer"] = Json::parse(tj);
    } catch (...) {
    }
  }
  return card;
}

Json ChatServer::personas_list() const {
  if (!personas_) {
    return Json{{"object", "list"},
                {"default", "none"},
                {"probe_mode", false},
                {"spec_sha256", nullptr},
                {"data", Json::array()}};
  }
  Json data = Json::array();
  for (const auto& [name, prof] : personas_->profiles) {
    Json entry{{"id", name},
               {"object", "persona"},
               {"status", persona::to_string(prof->effective_status)},
               {"declared_category", persona::to_string(prof->declared_category)},
               {"persona_fingerprint", prof->fingerprint_sha256},
               {"interventions", prof->interventions.size()},
               {"description", prof->description}};
    if (!prof->downgrade_reason.empty()) entry["downgrade_reason"] = prof->downgrade_reason;
    data.push_back(std::move(entry));
  }
  return Json{{"object", "list"},
              {"default", personas_->default_profile},
              {"probe_mode", personas_->probe_mode},
              {"spec_sha256", personas_->spec_sha256},
              {"data", std::move(data)}};
}

void ChatServer::live_begin(const std::string& id, int prompt_tokens, int max_tokens) {
  std::lock_guard<std::mutex> lk(live_mu_);
  LiveRequest r;
  r.prompt_tokens = prompt_tokens;
  r.max_tokens = max_tokens;
  r.started = std::chrono::system_clock::now();
  r.started_steady = std::chrono::steady_clock::now();
  live_[id] = r;
}

void ChatServer::live_update(const std::string& id, int generated, bool first_token) {
  std::lock_guard<std::mutex> lk(live_mu_);
  auto it = live_.find(id);
  if (it == live_.end()) return;
  it->second.generated = generated;
  it->second.first_token = first_token;
}

void ChatServer::live_end(const std::string& id, int generated) {
  std::lock_guard<std::mutex> lk(live_mu_);
  auto it = live_.find(id);
  if (it == live_.end()) return;
  ++live_requests_;
  live_prompt_tokens_ += it->second.prompt_tokens;
  live_output_tokens_ += generated;
  live_.erase(it);
}

Json ChatServer::live_stats() {
  std::lock_guard<std::mutex> lk(live_mu_);
  const double now =
      std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
  Json reqs = Json::array();
  for (const auto& [id, r] : live_) {
    const double started = std::chrono::duration<double>(r.started.time_since_epoch()).count();
    const double elapsed = std::max(
        0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - r.started_steady).count());
    reqs.push_back(Json{{"id", id},
                        {"prompt_tokens", r.prompt_tokens},
                        {"generated", r.generated},
                        {"max_tokens", r.max_tokens},
                        {"first_token", r.first_token},
                        {"started", started},
                        {"elapsed_s", elapsed}});
  }
  Json out{{"now", now},
           {"requests", std::move(reqs)},
           {"totals", Json{{"requests", live_requests_},
                           {"prompt_tokens", live_prompt_tokens_},
                           {"output_tokens", live_output_tokens_}}}};
  const QsaDecodeStats qs = generator_.qsa_decode_stats();
  if (qs.enabled) out["qsa_stats"] = qsa_decode_stats_json(qs);
  if (supports_ple_overlay_) out["ple_overlay"] = ple_overlay_status_json(generator_.ple_overlay_status());
  const ngram::NGramCapabilities ng_caps = generator_.ngram_capabilities();
  const ngram::NGramTelemetry ng_tel = generator_.ngram_telemetry();
  if (supports_ple_overlay_ || ng_caps.has_native_engram_table ||
      ng_tel.active_kind != ngram::NGramBackendKind::Off || ng_tel.human_override) {
    out["ngram"] = ngram_telemetry_json(ng_tel);
  }
  bool ledger_loaded = false;
  bool ledger_chain_ok = false;
  if (verified_ledger_) {
    const ledger::VerifiedLedgerStatus lst = verified_ledger_->status();
    ledger_loaded = lst.loaded;
    ledger_chain_ok = lst.chain_verified;
    out["verified_ledger"] = verified_ledger_status_json(lst);
  }
  if (generator_.supports_cow_fork()) {
    const model::CowForkGeneratorStats cs = generator_.cow_fork_stats();
    out["cow_fork"] = Json{{"supported", cs.supported},
                           {"cow_forks_total", cs.cow_forks_total},
                           {"parent_pages_shared", cs.parent_pages_shared},
                           {"parent_kv_bytes_copied_on_fork", cs.parent_kv_bytes_copied_on_fork},
                           {"private_pages_allocated", cs.private_pages_allocated},
                           {"snapbacks_total", cs.snapbacks_total},
                           {"pages_reclaimed_total", cs.pages_reclaimed_total}};
  }
  const model::MtpCutoffStats mtp_st = generator_.mtp_cutoff_stats();
  if (mtp_st.active) {
    out["mtp_cutoff"] = Json{{"max_concurrency", mtp_st.max_concurrency},
                             {"spec_steps", mtp_st.spec_steps},
                             {"cutoff_bypass_steps", mtp_st.cutoff_bypass_steps}};
  }
  out["loop_guard"] = loop_guard_stats_json();
  out["policy"] = policy_snapshot_json();
  out["dual_polarity"] = dual_polarity_snapshot_json();
  out["pack"] = pack_runtime_status_json(pack_status_snapshot());
  out["lfg_bestfit"] = lfg_bestfit_status_snapshot_json(ledger_loaded, ledger_chain_ok);
  return out;
}

Json ChatServer::lfg_bestfit_status_snapshot_json(bool ledger_loaded, bool ledger_chain_ok) const {
  LfgBestFitAggregateStats stats_copy;
  {
    std::lock_guard<std::mutex> lk(policy_mu_);
    stats_copy = lfg_bestfit_stats_;
  }
  const bool overlay_isolated = !supports_ple_overlay_ || (generator_.ple_overlay_status().base_ple_edits == 0u);
  return lfg_bestfit_status_json(lfg_bestfit_, stats_copy, ledger_loaded, ledger_chain_ok, overlay_isolated);
}

model::PolicyCapabilities ChatServer::effective_policy_capabilities(bool verifiable_request) const {
  model::PolicyCapabilities caps = generator_.policy_capabilities(verifiable_request);
  if (generator_.ngram_corpus_ring() != nullptr) {
    caps.supports_ngram_draft = true;
    caps.ngram_metrics.tier1_zero_copy = true;
    caps.ngram_metrics.throwaway_cost_ms = 0.0;
  }
  if (verified_ledger_ && verified_ledger_->is_loaded()) {
    caps.supports_verified_ledger = true;
    caps.ledger_metrics.tier1_zero_copy = true;
    caps.ledger_metrics.throwaway_cost_ms = 0.0;
  }
  return caps;
}

PackRuntimeStatus ChatServer::pack_status_snapshot_locked() const {
  PackRuntimeStatus st = pack_state_;
  st.fs0075_enforced = true;
  st.l1_min_n = pack_options_.ngram_min_n;
  st.l1_max_n = pack_options_.ngram_max_n;
  st.l1_tokenizer_sha256 = fmt_.tokenizer().sha256();
  const auto ring = generator_.ngram_corpus_ring();
  st.l1_active = (ring != nullptr && st.l1_entries > 0u);
  if (!st.l1_active) {
    st.l1_tokens = 0;
    st.l1_entries = 0;
  }
  if (verified_ledger_ && st.l2_owned_by_pack) {
    const ledger::VerifiedLedgerStatus lst = verified_ledger_->status();
    st.l2_active = lst.loaded;
    st.l2_entries = lst.total_entries;
    st.l2_var_entries = lst.var_entries;
    st.l2_fact_prose_entries = lst.fact_prose_entries;
    st.l2_ngram_aliases = lst.ngram_aliases;
    st.l2_chain_verified = lst.chain_verified;
    st.l2_ledger_sha256 = lst.ledger_sha256;
    st.l2_journal_head_hash = lst.journal_head_hash;
    if (!lst.loaded) st.l2_owned_by_pack = false;
  } else {
    st.l2_active = false;
    st.l2_entries = 0;
    st.l2_var_entries = 0;
    st.l2_fact_prose_entries = 0;
    st.l2_ngram_aliases = 0;
    st.l2_chain_verified = false;
    st.l2_ledger_sha256.clear();
    st.l2_journal_head_hash.clear();
  }
  st.l3_supported_by_backend = supports_ple_overlay_;
  if (supports_ple_overlay_) {
    const model::PleOverlayStatus pst = generator_.ple_overlay_status();
    st.l3_active = pst.active;
    st.l3_entry_count = pst.entry_count;
    st.l3_overlay_bytes = pst.overlay_bytes;
    if (!pst.active && st.l3_owned_by_pack) {
      st.l3_owned_by_pack = false;
      st.l3_status = "not_present";
    }
  } else {
    st.l3_active = false;
    st.l3_entry_count = 0;
    st.l3_overlay_bytes = 0;
  }
  return st;
}

PackRuntimeStatus ChatServer::pack_status_snapshot() const {
  std::lock_guard<std::mutex> lk(policy_mu_);
  return pack_status_snapshot_locked();
}

PackRuntimeStatus ChatServer::install_prepared_pack(PreparedDropinPack&& prepared) {
  // Pre-validate L2 snapshot off-lock (ASSUME_DEFAULT_CRAP, duplicate keys, digest) before mutating live state.
  if (prepared.l2_has_entries) {
    VerifiedLedgerBridge validator;
    (void)validator.load_snapshot_json(prepared.l2_snapshot_json, /*replace_all=*/true);
  }
  std::lock_guard<std::mutex> op_lk(pack_op_mu_);
  std::lock_guard<std::mutex> pol_lk(policy_mu_);

  const auto prev_ring = generator_.ngram_corpus_ring();
  const std::string tok_sha = fmt_.tokenizer().sha256();
  const bool prev_l2_owned = pack_state_.l2_owned_by_pack;
  const bool prev_l3_owned = pack_state_.l3_owned_by_pack;

  // Step 1: Install L3 first if present and supported (so any L3 schema failure leaves L1/L2 untouched).
  std::string new_l3_status = "not_present";
  bool new_l3_owned = false;
  if (prepared.l3_present) {
    if (supports_ple_overlay_) {
      if (prepared.l3_is_binary) {
        (void)generator_.install_ple_overlay_binary(prepared.l3_binary);
      } else {
        (void)generator_.install_ple_overlay_json(prepared.l3_json);
      }
      new_l3_status = "active";
      new_l3_owned = true;
    } else {
      new_l3_status = "unsupported_backend_skipped";
      new_l3_owned = false;
    }
  } else if (prev_l3_owned && supports_ple_overlay_) {
    (void)generator_.clear_ple_overlay();
  }

  // Step 2: Install L2 Verified Ledger snapshot while strictly preserving any independent user ledger entries
  // (from --verified-ledger or POST /v1/ledger/sync).
  bool new_l2_owned = false;
  if (verified_ledger_) {
    if (!prev_l2_owned && verified_ledger_->is_loaded() && user_ledger_backup_.empty()) {
      user_ledger_backup_ = verified_ledger_->snapshot_entries();
    }
    if (prepared.l2_has_entries) {
      try {
        if (!user_ledger_backup_.empty()) {
          std::map<std::pair<std::string, std::string>, ledger::VerifiedLedgerEntry> merged_map;
          for (const auto& pe : prepared.l2_entries) {
            merged_map[{pe.ns, pe.entity_key}] = pe;
          }
          // Independent user-owned entries take precedence and are never silently overwritten.
          for (const auto& ue : user_ledger_backup_) {
            merged_map[{ue.ns, ue.entity_key}] = ue;
          }
          std::vector<ledger::VerifiedLedgerEntry> merged;
          merged.reserve(merged_map.size());
          for (const auto& [_, entry] : merged_map) merged.push_back(entry);
          const std::string merged_snap =
              build_verified_ledger_snapshot_json(merged, pack_options_.default_namespace, prepared.pack_sha256);
          (void)verified_ledger_->load_snapshot_json(merged_snap, /*replace_all=*/true);
        } else {
          (void)verified_ledger_->load_snapshot_json(prepared.l2_snapshot_json, /*replace_all=*/true);
        }
        new_l2_owned = true;
      } catch (...) {
        if (new_l3_owned && supports_ple_overlay_) {
          try {
            (void)generator_.clear_ple_overlay();
          } catch (...) {
          }
        }
        throw;
      }
    } else if (prev_l2_owned) {
      if (!user_ledger_backup_.empty()) {
        const std::string restored = build_verified_ledger_snapshot_json(
            user_ledger_backup_, pack_options_.default_namespace, "user_ledger_restore");
        (void)verified_ledger_->load_snapshot_json(restored, /*replace_all=*/true);
      } else {
        (void)verified_ledger_->clear();
      }
    }
  }

  // Step 3: Install L1 Open N-Gram token corpus ring & any compiled ONG2 portable bans atomically.
  if (prepared.l1_ring != nullptr && prepared.l1_entries > 0u) {
    generator_.set_ngram_corpus_ring(prepared.l1_ring, tok_sha);
    if (!cli_ngram_draft_explicit_ && cli_policy_defaults_.ngram_draft == model::PolicyMode::ForceOff) {
      cli_policy_defaults_.ngram_draft.reset();
    }
  } else {
    generator_.clear_ngram_corpus_ring();
  }
  std::uint64_t pack_tombstones_installed = 0;
  if (dual_polarity_ring_ && !prepared.ong2_bans.empty()) {
    for (const PackBanEntry& ban : prepared.ong2_bans) {
      if (ban.ban_token < 0 || ban.suffix_tokens.empty()) continue;
      const bool inserted = dual_polarity_ring_->add_tombstone(
          "", ban.suffix_tokens, ban.ban_token, /*cas_epoch=*/0, /*eternal=*/true,
          ban.reason.empty() ? std::string_view("ong2_pack_ban") : std::string_view(ban.reason), "pack_ong2");
      if (inserted) ++pack_tombstones_installed;
    }
  }
  (void)prev_ring;

  // Step 4: Keep ForceOn policies consistent if a capability became inactive on swap (zero HTTP 500s).
  if (!supports_qsa_widen_ && (!verified_ledger_ || !verified_ledger_->is_loaded())) {
    if (runtime_policy_overrides_.verified_ledger == model::PolicyMode::ForceOn) {
      runtime_policy_overrides_.verified_ledger.reset();
    }
    if (cli_policy_defaults_.verified_ledger == model::PolicyMode::ForceOn) {
      cli_policy_defaults_.verified_ledger.reset();
    }
  }
  if (!supports_ple_overlay_ || !generator_.ple_overlay_status().active) {
    if (runtime_policy_overrides_.ple_overlay == model::PolicyMode::ForceOn) {
      runtime_policy_overrides_.ple_overlay.reset();
    }
    if (cli_policy_defaults_.ple_overlay == model::PolicyMode::ForceOn) {
      cli_policy_defaults_.ple_overlay.reset();
    }
  }
  if (!generator_.supports_ngram_draft()) {
    if (runtime_policy_overrides_.ngram_draft == model::PolicyMode::ForceOn) {
      runtime_policy_overrides_.ngram_draft.reset();
    }
    if (cli_policy_defaults_.ngram_draft == model::PolicyMode::ForceOn) {
      cli_policy_defaults_.ngram_draft.reset();
    }
  }

  PackRuntimeStatus next{};
  next.loaded = true;
  next.generation = pack_state_.generation + 1u;
  next.source_type = std::move(prepared.source_type);
  next.source_path = std::move(prepared.source_path);
  next.pack_id = std::move(prepared.pack_id);
  next.pack_sha256 = std::move(prepared.pack_sha256);
  next.raw_ong_file_sha256 = std::move(prepared.raw_ong_file_sha256);
  next.fs0075_enforced = true;
  next.indexed_files = prepared.indexed_files;
  next.indexed_bytes = prepared.indexed_bytes;
  next.indexed_snippets = prepared.indexed_snippets;
  next.index_elapsed_ms = prepared.index_elapsed_ms;
  next.voi = std::move(prepared.voi);
  next.l1_tokens = prepared.l1_tokens;
  next.l1_entries = prepared.l1_entries;
  next.l1_tombstones_installed = pack_tombstones_installed;
  next.l1_probe_lookup_ns = prepared.l1_probe_lookup_ns;
  next.l1_probe_hit = prepared.l1_probe_hit;
  next.l2_owned_by_pack = new_l2_owned;
  next.l2_quarantined = prepared.l2_quarantined_entries;
  next.l2_sqlite_wal_loaded = prepared.l2_sqlite_wal_loaded;
  next.l3_status = std::move(new_l3_status);
  next.l3_owned_by_pack = new_l3_owned;
  pack_state_ = std::move(next);
  return pack_status_snapshot_locked();
}

PackRuntimeStatus ChatServer::clear_pack_atomic() {
  std::lock_guard<std::mutex> op_lk(pack_op_mu_);
  std::lock_guard<std::mutex> pol_lk(policy_mu_);

  generator_.clear_ngram_corpus_ring();
  // Only remove pack-owned L2 entries; never wipe an independent user ledger loaded via /v1/ledger/sync.
  if (verified_ledger_ && pack_state_.l2_owned_by_pack) {
    if (!user_ledger_backup_.empty()) {
      const std::string restored = build_verified_ledger_snapshot_json(
          user_ledger_backup_, pack_options_.default_namespace, "user_ledger_restore");
      (void)verified_ledger_->load_snapshot_json(restored, /*replace_all=*/true);
    } else {
      (void)verified_ledger_->clear();
    }
  }
  if (pack_state_.l3_owned_by_pack && supports_ple_overlay_) {
    try {
      (void)generator_.clear_ple_overlay();
    } catch (const std::exception&) {
    }
  }

  // Prevent #1374 B1 DELETE -> HTTP 500 bricks: drop any ForceOn policy whose capability was cleared.
  if (!supports_qsa_widen_ && (!verified_ledger_ || !verified_ledger_->is_loaded())) {
    if (runtime_policy_overrides_.verified_ledger == model::PolicyMode::ForceOn) {
      runtime_policy_overrides_.verified_ledger.reset();
    }
    if (cli_policy_defaults_.verified_ledger == model::PolicyMode::ForceOn) {
      cli_policy_defaults_.verified_ledger.reset();
    }
  }
  if (!supports_ple_overlay_ || !generator_.ple_overlay_status().active) {
    if (runtime_policy_overrides_.ple_overlay == model::PolicyMode::ForceOn) {
      runtime_policy_overrides_.ple_overlay.reset();
    }
    if (cli_policy_defaults_.ple_overlay == model::PolicyMode::ForceOn) {
      cli_policy_defaults_.ple_overlay.reset();
    }
  }
  if (!generator_.supports_ngram_draft()) {
    if (runtime_policy_overrides_.ngram_draft == model::PolicyMode::ForceOn) {
      runtime_policy_overrides_.ngram_draft.reset();
    }
    if (cli_policy_defaults_.ngram_draft == model::PolicyMode::ForceOn) {
      cli_policy_defaults_.ngram_draft.reset();
    }
  }

  const std::uint64_t next_gen = pack_state_.generation + 1u;
  pack_state_ = PackRuntimeStatus{};
  pack_state_.loaded = false;
  pack_state_.generation = next_gen;
  pack_state_.source_type = "none";
  pack_state_.fs0075_enforced = true;
  pack_state_.l3_status = "not_present";
  return pack_status_snapshot_locked();
}

void ChatServer::handle_get_pack(const httplib::Request& req, httplib::Response& res) {
  if (!is_loopback_peer(req.remote_addr)) {
    send_error(res, 403, "non-loopback requests are forbidden for GET /v1/pack");
    return;
  }
  if (!is_allowed_pack_host_header(req, bound_host_)) {
    send_error(res, 403, "foreign Host header is forbidden for /v1/pack");
    return;
  }
  if (req.has_header("Origin")) {
    send_error(res, 403, "cross-origin requests are forbidden for /v1/pack");
    return;
  }
  send_json(res, 200, pack_runtime_status_json(pack_status_snapshot()));
}

void ChatServer::handle_post_pack(const httplib::Request& req, httplib::Response& res) {
  if (!is_loopback_peer(req.remote_addr)) {
    send_error(res, 403, "non-loopback requests are forbidden for POST /v1/pack");
    return;
  }
  if (!is_allowed_pack_host_header(req, bound_host_)) {
    send_error(res, 403, "foreign Host header is forbidden for /v1/pack");
    return;
  }
  if (req.has_header("Origin")) {
    send_error(res, 403, "cross-origin requests are forbidden for /v1/pack");
    return;
  }
  if (normalized_media_type(req) != "application/json") {
    send_error(res, 415, "POST /v1/pack requires Content-Type: application/json");
    return;
  }
  if (req.body.size() > kMaxPackHttpBodyBytes) {
    send_error(res, 413, "pack request body exceeds 32 MiB limit");
    return;
  }
  try {
    const Json body = parse_strict_http_json(req.body, kMaxStrictJsonDepth, /*reject_duplicate_keys=*/true);
    if (!body.is_object()) {
      send_error(res, 400, "request body must be a JSON object");
      return;
    }
    const bool has_path = body.contains("path") && !body["path"].is_null();
    const bool has_inline_pack = body.contains("pack") && !body["pack"].is_null();
    const bool has_inline_schema = body.contains("schema") || body.contains("schema_version");
    if (has_path && (has_inline_pack || has_inline_schema || body.contains("snippets"))) {
      send_error(res, 400, "POST /v1/pack cannot combine 'path' with inline pack fields");
      return;
    }
    PreparedDropinPack prepared;
    if (has_path) {
      if (!body["path"].is_string()) {
        send_error(res, 400, "'path' must be a string", "path");
        return;
      }
      DropinPackOptions http_opts = pack_options_;
      http_opts.enforce_safe_http_roots = true;
      prepared = prepare_dropin_pack_from_path(body["path"].get<std::string>(), fmt_.tokenizer(), http_opts);
    } else if (has_inline_pack) {
      if (!body["pack"].is_object()) {
        send_error(res, 400, "'pack' must be a JSON object", "pack");
        return;
      }
      prepared = prepare_dropin_pack_from_inline_json(body["pack"].dump(), fmt_.tokenizer(), pack_options_);
    } else if (has_inline_schema) {
      prepared = prepare_dropin_pack_from_inline_json(req.body, fmt_.tokenizer(), pack_options_);
    } else {
      send_error(res, 400, "POST /v1/pack requires either 'path' (<dir|file.ong>) or an inline open-ngram-pack-v2 object");
      return;
    }
    const PackRuntimeStatus st = install_prepared_pack(std::move(prepared));
    send_json(res, 200, pack_runtime_status_json(st));
  } catch (const Json::exception& e) {
    send_error(res, 400, std::string("invalid JSON body: ") + e.what());
  } catch (const std::invalid_argument& e) {
    const std::string msg = e.what();
    if (msg.rfind("FORBIDDEN_ROOT:", 0) == 0) {
      send_error(res, 403, msg);
    } else {
      send_error(res, 400, msg);
    }
  } catch (const std::exception& e) {
    send_error(res, 500, e.what());
  }
}

void ChatServer::handle_delete_pack(const httplib::Request& req, httplib::Response& res) {
  if (!is_loopback_peer(req.remote_addr)) {
    send_error(res, 403, "non-loopback requests are forbidden for DELETE /v1/pack");
    return;
  }
  if (!is_allowed_pack_host_header(req, bound_host_)) {
    send_error(res, 403, "foreign Host header is forbidden for /v1/pack");
    return;
  }
  if (req.has_header("Origin")) {
    send_error(res, 403, "cross-origin requests are forbidden for /v1/pack");
    return;
  }
  try {
    const PackRuntimeStatus st = clear_pack_atomic();
    send_json(res, 200, pack_runtime_status_json(st));
  } catch (const std::invalid_argument& e) {
    send_error(res, 400, e.what());
  } catch (const std::exception& e) {
    send_error(res, 500, e.what());
  }
}

Json ChatServer::loop_guard_stats_json() const {
  model::LoopGuardAggregateStats st;
  std::optional<model::LoopWitness> last_w;
  model::PolicyLayer cli_layer;
  model::PolicyLayer rt_layer;
  std::optional<model::LoopAction> rt_action;
  std::optional<int> rt_max_period;
  std::optional<bool> rt_strict_5gram;
  std::optional<bool> rt_simhash;
  model::PolicyCapabilities caps;
  {
    std::lock_guard<std::mutex> lk(policy_mu_);
    st = loop_guard_stats_;
    last_w = last_loop_witness_;
    cli_layer = cli_policy_defaults_;
    rt_layer = runtime_policy_overrides_;
    rt_action = runtime_loop_action_;
    rt_max_period = runtime_loop_max_period_;
    rt_strict_5gram = runtime_loop_strict_5gram_;
    rt_simhash = runtime_loop_simhash_;
    caps = effective_policy_capabilities(/*verifiable_request=*/false);
  }
  model::PolicyResolution lg_res;
  try {
    lg_res = model::resolve_feature_policy(model::PolicyFeature::LoopGuard, caps, cli_layer, rt_layer, {}, {});
  } catch (const std::invalid_argument&) {
    lg_res.effective_enabled = false;
    lg_res.effective_mode = "auto_idle";
  }
  const model::LoopAction eff_action = rt_action.value_or(cli_loop_guard_defaults_.action);
  const int eff_max_period = rt_max_period.value_or(cli_loop_guard_defaults_.max_period);
  const bool eff_strict = rt_strict_5gram.value_or(cli_loop_guard_defaults_.strict_5gram);
  const bool eff_simhash = rt_simhash.value_or(cli_loop_guard_defaults_.enable_latent_simhash);
  Json out{{"on", lg_res.effective_enabled},
           {"mode", model::to_string(lg_res.requested_policy)},
           {"mode_short", model::to_short_string(lg_res.requested_policy)},
           {"effective_mode", lg_res.effective_mode},
           {"source", model::to_string(lg_res.source)},
           {"human_override", lg_res.human_override},
           {"action", model::to_string(eff_action)},
           {"max_period", eff_max_period},
           {"strict_5gram", eff_strict},
           {"enable_latent_simhash", eff_simhash},
           {"requests_monitored", st.requests_monitored},
           {"tokens_checked", st.tokens_checked},
           {"detected", st.layer1_hits + st.layer2_hits},
           {"layer1_hits", st.layer1_hits},
           {"layer2_hits", st.layer2_hits},
           {"layer3_alerts", st.layer3_alerts},
           {"penalised", st.bans_applied},
           {"bans_applied", st.bans_applied},
           {"rollbacks_applied", st.rollbacks_applied},
           {"stopped", st.stops_triggered},
           {"escalations_triggered", st.escalations_triggered},
           {"tool_repeats", st.layer2_hits},
           {"tool_blocked", st.layer2_hits},
           {"tokens_saved_estimate", st.tokens_saved_estimate}};
  if (last_w.has_value()) out["last_witness"] = loop_witness_json(*last_w);
  return out;
}

Json ChatServer::policy_snapshot_json() const {
  model::PolicyLayer cli_layer;
  model::PolicyLayer rt_layer;
  std::optional<model::LoopAction> rt_action;
  std::optional<int> rt_max_period;
  std::optional<bool> rt_strict_5gram;
  std::optional<bool> rt_simhash;
  model::PolicyCapabilities caps;
  {
    std::lock_guard<std::mutex> lk(policy_mu_);
    cli_layer = cli_policy_defaults_;
    rt_layer = runtime_policy_overrides_;
    rt_action = runtime_loop_action_;
    rt_max_period = runtime_loop_max_period_;
    rt_strict_5gram = runtime_loop_strict_5gram_;
    rt_simhash = runtime_loop_simhash_;
    caps = effective_policy_capabilities(/*verifiable_request=*/false);
  }
  model::ResolvedRuntimePolicies resolved;
  // Guard status endpoints (/health, /stats, /v1/policy) against throwing HTTP 500 on dynamic capability drops.
  for (model::PolicyFeature f : model::kAllPolicyFeatures) {
    try {
      resolved.get(f) = model::resolve_feature_policy(f, caps, cli_layer, rt_layer, {}, {});
    } catch (const std::invalid_argument& e) {
      model::PolicyResolution fallback;
      fallback.feature = f;
      fallback.requested_policy = model::PolicyMode::Auto;
      fallback.source = model::PolicySource::BuiltInAuto;
      fallback.human_override = false;
      fallback.supported = caps.supports(f);
      fallback.effective_enabled = false;
      fallback.effective_mode = "auto_idle";
      fallback.reason = e.what();
      resolved.get(f) = std::move(fallback);
    }
  }
  Json eff = Json::object();
  for (model::PolicyFeature f : model::kAllPolicyFeatures) {
    eff[model::to_string(f)] = policy_resolution_json(resolved.get(f));
  }
  const model::LoopAction eff_action = rt_action.value_or(cli_loop_guard_defaults_.action);
  const int eff_max_period = rt_max_period.value_or(cli_loop_guard_defaults_.max_period);
  const bool eff_strict = rt_strict_5gram.value_or(cli_loop_guard_defaults_.strict_5gram);
  const bool eff_simhash = rt_simhash.value_or(cli_loop_guard_defaults_.enable_latent_simhash);
  return Json{
      {"model", model_id_},
      {"model_family", model_family_},
      {"capabilities",
       {{"ngram_draft", caps.supports_ngram_draft},
        {"verified_ledger", caps.supports_verified_ledger},
        {"ple_overlay", caps.supports_ple_overlay},
        {"ple_overlay_loaded", caps.ple_overlay_loaded},
        {"loop_guard", caps.supports_loop_guard},
        {"kv_fork", caps.supports_kv_fork}}},
      {"cli_defaults", policy_layer_json(cli_layer)},
      {"runtime_overrides", policy_layer_json(rt_layer)},
      {"effective", std::move(eff)},
      {"loop_guard_config",
       {{"mode", model::to_string(resolved.get(model::PolicyFeature::LoopGuard).requested_policy)},
        {"effective_mode", resolved.get(model::PolicyFeature::LoopGuard).effective_mode},
        {"action", model::to_string(eff_action)},
        {"max_period", eff_max_period},
        {"strict_5gram", eff_strict},
        {"enable_latent_simhash", eff_simhash},
        {"backend_supports_rollback", supports_kv_rollback_}}},
  };
}

void ChatServer::handle_get_policy(const httplib::Request& /*req*/, httplib::Response& res) {
  Json out = policy_snapshot_json();
  out["loop_guard_stats"] = loop_guard_stats_json();
  send_json(res, 200, out);
}

void ChatServer::handle_post_policy(const httplib::Request& req, httplib::Response& res) {
  if (!is_loopback_peer(req.remote_addr)) {
    send_error(res, 403, "non-loopback requests are forbidden for POST /v1/policy");
    return;
  }
  if (!is_allowed_pack_host_header(req, bound_host_)) {
    send_error(res, 403, "foreign Host header is forbidden for /v1/policy");
    return;
  }
  if (req.has_header("Origin")) {
    send_error(res, 403, "cross-origin requests are forbidden for /v1/policy");
    return;
  }
  if (normalized_media_type(req) != "application/json") {
    send_error(res, 415, "POST /v1/policy requires Content-Type: application/json");
    return;
  }
  Json body;
  try {
    body = parse_strict_http_json(req.body);
  } catch (const std::invalid_argument& e) {
    send_error(res, 400, e.what());
    return;
  } catch (const Json::exception& e) {
    send_error(res, 400, std::string("invalid JSON body: ") + e.what());
    return;
  }
  if (!body.is_object()) {
    send_error(res, 400, "request body must be a JSON object");
    return;
  }
  try {
    {
      std::lock_guard<std::mutex> lk(policy_mu_);
      model::PolicyLayer cand_layer = runtime_policy_overrides_;
      std::optional<model::LoopAction> cand_action = runtime_loop_action_;
      std::optional<int> cand_max_period = runtime_loop_max_period_;
      std::optional<bool> cand_strict = runtime_loop_strict_5gram_;
      std::optional<bool> cand_simhash = runtime_loop_simhash_;

      if (const auto rit = body.find("reset"); rit != body.end() && !rit->is_null()) {
        if (!rit->is_boolean()) throw BadRequest("'reset' must be a boolean", "reset");
        if (rit->get<bool>()) {
          cand_layer.clear();
          cand_action.reset();
          cand_max_period.reset();
          cand_strict.reset();
          cand_simhash.reset();
        }
      }

      auto apply_feature_map = [&](const Json& obj) {
        for (const auto& [k, v] : obj.items()) {
          if (k == "reset" || k == "features" || k == "overrides" || k == "loop_action" || k == "loop_max_period" ||
              k == "loop_strict_5gram" || k == "loop_enable_latent_simhash") {
            continue;
          }
          const model::PolicyFeature f = model::parse_policy_feature(k);
          if (v.is_null()) {
            cand_layer.slot(f).reset();
          } else if (v.is_boolean()) {
            cand_layer.slot(f) = v.get<bool>() ? model::PolicyMode::ForceOn : model::PolicyMode::ForceOff;
          } else if (v.is_string()) {
            cand_layer.slot(f) = model::parse_policy_mode(v.get_ref<const std::string&>());
          } else {
            throw BadRequest(
                "policy value for '" + k + "' must be 'auto', 'on'/'force_on', 'off'/'force_off', boolean, or null",
                k);
          }
        }
      };

      apply_feature_map(body);
      for (const char* nested_key : {"features", "overrides"}) {
        if (const auto it = body.find(nested_key); it != body.end() && !it->is_null()) {
          if (!it->is_object()) throw BadRequest(std::string("'") + nested_key + "' must be a JSON object", nested_key);
          apply_feature_map(*it);
        }
      }

      if (const auto it = body.find("loop_action"); it != body.end()) {
        if (it->is_null()) {
          cand_action.reset();
        } else if (it->is_string()) {
          cand_action = model::parse_loop_action(it->get_ref<const std::string&>());
        } else {
          throw BadRequest("'loop_action' must be a string or null", "loop_action");
        }
      }
      if (const auto it = body.find("loop_max_period"); it != body.end()) {
        if (it->is_null()) {
          cand_max_period.reset();
        } else if (!it->is_boolean() && it->is_number_integer()) {
          const int mp = it->get<int>();
          if (mp < 1 || mp > 2048) throw BadRequest("'loop_max_period' must be in [1, 2048]", "loop_max_period");
          cand_max_period = mp;
        } else {
          throw BadRequest("'loop_max_period' must be an integer in [1, 2048] or null", "loop_max_period");
        }
      }
      if (const auto it = body.find("loop_strict_5gram"); it != body.end()) {
        if (it->is_null()) cand_strict.reset();
        else if (it->is_boolean()) cand_strict = it->get<bool>();
        else throw BadRequest("'loop_strict_5gram' must be a boolean or null", "loop_strict_5gram");
      }
      if (const auto it = body.find("loop_enable_latent_simhash"); it != body.end()) {
        if (it->is_null()) cand_simhash.reset();
        else if (it->is_boolean()) cand_simhash = it->get<bool>();
        else throw BadRequest("'loop_enable_latent_simhash' must be a boolean or null", "loop_enable_latent_simhash");
      }

      // Fail-loud validation BEFORE committing runtime overrides (zero silent fallback), held under single lock.
      const model::PolicyCapabilities caps = effective_policy_capabilities(/*verifiable_request=*/false);
      const model::ResolvedRuntimePolicies resolved =
          model::resolve_all_policies(caps, cli_policy_defaults_, cand_layer, {}, {});
      const model::LoopAction eff_action = cand_action.value_or(cli_loop_guard_defaults_.action);
      if (resolved.enabled(model::PolicyFeature::LoopGuard) && eff_action == model::LoopAction::RollbackAndFork &&
          !resolved.enabled(model::PolicyFeature::KvFork)) {
        throw BadRequest(
            "policy force_on rejected for 'loop_action=rollback': backend lacks kv_fork/rollback capability or kv_fork is forced off",
            "loop_action", 400);
      }

      runtime_policy_overrides_ = cand_layer;
      runtime_loop_action_ = cand_action;
      runtime_loop_max_period_ = cand_max_period;
      runtime_loop_strict_5gram_ = cand_strict;
      runtime_loop_simhash_ = cand_simhash;
    }
    Json out = policy_snapshot_json();
    out["loop_guard_stats"] = loop_guard_stats_json();
    send_json(res, 200, out);
  } catch (const BadRequest& e) {
    send_error(res, e.status, e.what(), e.param);
  } catch (const Json::exception& e) {
    send_error(res, 400, std::string("invalid JSON body: ") + e.what());
  } catch (const std::invalid_argument& e) {
    send_error(res, 400, e.what());
  }
}

void ChatServer::resolve_request_policies(const httplib::Request& req, ChatRequest& request) {
  model::PolicyLayer hdr_layer;
  std::optional<model::LoopAction> hdr_action;
  std::optional<int> hdr_max_period;
  std::optional<bool> hdr_strict;

  auto parse_hdr_mode = [&](const char* hdr_name, model::PolicyFeature f) {
    if (!req.has_header(hdr_name)) return;
    const std::string val = req.get_header_value(hdr_name);
    if (val.empty()) return;
    try {
      hdr_layer.slot(f) = model::parse_policy_mode(val);
    } catch (const std::invalid_argument& e) {
      throw BadRequest(std::string(hdr_name) + ": " + e.what(), hdr_name);
    }
  };
  parse_hdr_mode("X-Ingine-Ngram-Policy", model::PolicyFeature::NgramDraft);
  parse_hdr_mode("X-Ingine-Ngram-Draft", model::PolicyFeature::NgramDraft);
  parse_hdr_mode("X-Ingine-Verified-Ledger", model::PolicyFeature::VerifiedLedger);
  parse_hdr_mode("X-Ingine-Recall", model::PolicyFeature::VerifiedLedger);
  parse_hdr_mode("X-Ingine-Ple-Overlay", model::PolicyFeature::PleOverlay);
  parse_hdr_mode("X-Ingine-Loop-Guard", model::PolicyFeature::LoopGuard);
  parse_hdr_mode("X-Ingine-Kv-Fork", model::PolicyFeature::KvFork);

  if (req.has_header("X-Ingine-Loop-Action")) {
    const std::string val = req.get_header_value("X-Ingine-Loop-Action");
    if (!val.empty()) {
      try {
        hdr_action = model::parse_loop_action(val);
      } catch (const std::invalid_argument& e) {
        throw BadRequest(std::string("X-Ingine-Loop-Action: ") + e.what(), "X-Ingine-Loop-Action");
      }
    }
  }
  if (req.has_header("X-Ingine-Loop-Max-Period")) {
    const std::string val = req.get_header_value("X-Ingine-Loop-Max-Period");
    if (!val.empty()) {
      try {
        std::size_t idx = 0;
        const int mp = std::stoi(val, &idx);
        if (idx != val.size() || mp < 1 || mp > 2048) {
          throw BadRequest("X-Ingine-Loop-Max-Period must be an integer in [1, 2048]", "X-Ingine-Loop-Max-Period");
        }
        hdr_max_period = mp;
      } catch (const BadRequest&) {
        throw;
      } catch (const std::exception&) {
        throw BadRequest("X-Ingine-Loop-Max-Period must be an integer in [1, 2048]", "X-Ingine-Loop-Max-Period");
      }
    }
  }
  if (req.has_header("X-Ingine-Loop-Strict-5Gram")) {
    const std::string val = req.get_header_value("X-Ingine-Loop-Strict-5Gram");
    if (val == "1" || val == "true" || val == "on") hdr_strict = true;
    else if (val == "0" || val == "false" || val == "off") hdr_strict = false;
    else if (!val.empty()) {
      throw BadRequest("X-Ingine-Loop-Strict-5Gram must be boolean (true/false/1/0)", "X-Ingine-Loop-Strict-5Gram");
    }
  }

  model::PolicyLayer cli_layer;
  model::PolicyLayer rt_layer;
  std::optional<model::LoopAction> rt_action;
  std::optional<int> rt_max_period;
  std::optional<bool> rt_strict;
  std::optional<bool> rt_simhash;
  const bool verifiable = request.qsa_widen.has_value() && request.qsa_widen->verifiable;
  model::PolicyCapabilities caps;
  {
    std::lock_guard<std::mutex> lk(policy_mu_);
    cli_layer = cli_policy_defaults_;
    rt_layer = runtime_policy_overrides_;
    rt_action = runtime_loop_action_;
    rt_max_period = runtime_loop_max_period_;
    rt_strict = runtime_loop_strict_5gram_;
    rt_simhash = runtime_loop_simhash_;
    caps = effective_policy_capabilities(verifiable);
  }

  model::ResolvedRuntimePolicies resolved;
  try {
    resolved = model::resolve_all_policies(caps, cli_layer, rt_layer, hdr_layer, request.policy_overrides);
  } catch (const std::invalid_argument& e) {
    throw BadRequest(e.what(), "policy", 400);
  }

  // Strict precedence for loop-guard sub-options: request body > header > /v1/policy > CLI default.
  const model::LoopAction eff_action = request.loop_action_override.value_or(
      hdr_action.value_or(rt_action.value_or(cli_loop_guard_defaults_.action)));
  const int eff_max_period = request.loop_max_period_override.value_or(
      hdr_max_period.value_or(rt_max_period.value_or(cli_loop_guard_defaults_.max_period)));
  const bool eff_strict = request.loop_strict_5gram_override.value_or(
      hdr_strict.value_or(rt_strict.value_or(cli_loop_guard_defaults_.strict_5gram)));
  const bool eff_simhash = request.loop_simhash_override.value_or(
      rt_simhash.value_or(cli_loop_guard_defaults_.enable_latent_simhash));

  const auto& lg_res = resolved.get(model::PolicyFeature::LoopGuard);
  const auto& kv_res = resolved.get(model::PolicyFeature::KvFork);
  if (lg_res.effective_enabled && eff_action == model::LoopAction::RollbackAndFork && !kv_res.effective_enabled) {
    throw BadRequest(
        "loop_action 'rollback' rejected: backend lacks kv_fork/rollback capability or kv_fork is forced off",
        "loop_action", 400);
  }

  model::LoopDetectorConfig lcfg = cli_loop_guard_defaults_;
  lcfg.mode = lg_res.effective_enabled ? lg_res.requested_policy : model::PolicyMode::ForceOff;
  lcfg.action = eff_action;
  lcfg.max_period = eff_max_period;
  lcfg.strict_5gram = eff_strict;
  lcfg.enable_latent_simhash = eff_simhash;
  lcfg.backend_supports_rollback = kv_res.effective_enabled && supports_kv_rollback_;

  request.sampling.loop_guard = lcfg;
  const auto& nd_res = resolved.get(model::PolicyFeature::NgramDraft);
  request.sampling.disable_ngram_draft = !nd_res.effective_enabled;
  if (!request.sampling.ngram_draft_policy.has_value() &&
      (rt_layer.ngram_draft.has_value() || hdr_layer.ngram_draft.has_value() ||
       request.policy_overrides.ngram_draft.has_value())) {
    if (nd_res.requested_policy == model::PolicyMode::ForceOff) {
      request.sampling.ngram_draft_policy = model::NgramDraftPolicy::ForceOff;
    } else if (nd_res.requested_policy == model::PolicyMode::ForceOn) {
      request.sampling.ngram_draft_policy = model::NgramDraftPolicy::ForceOn;
    } else {
      request.sampling.ngram_draft_policy = model::NgramDraftPolicy::Auto;
    }
  }
  request.sampling.disable_ple_overlay = !resolved.enabled(model::PolicyFeature::PleOverlay);
  request.sampling.disable_verified_ledger = !resolved.enabled(model::PolicyFeature::VerifiedLedger);
  request.resolved_policies = resolved;

  // ForceOff on verified_ledger guarantees bit-exact bypass (disables qsa_widen on this turn).
  if (resolved.get(model::PolicyFeature::VerifiedLedger).requested_policy == model::PolicyMode::ForceOff) {
    request.qsa_widen.reset();
  }
}

void ChatServer::record_loop_stats(const model::LoopDetectorConfig& cfg, int tokens_generated,
                                   const std::optional<model::LoopWitness>& witness, int job_events, int job_bans,
                                   int job_rollbacks, int tool_hits) {
  std::lock_guard<std::mutex> lk(policy_mu_);
  if (cfg.enabled()) {
    ++loop_guard_stats_.requests_monitored;
    loop_guard_stats_.tokens_checked += static_cast<std::uint64_t>(std::max(0, tokens_generated));
  }
  if (job_events > 0) loop_guard_stats_.layer1_hits += static_cast<std::uint64_t>(job_events);
  if (tool_hits > 0) loop_guard_stats_.layer2_hits += static_cast<std::uint64_t>(tool_hits);
  if (job_bans > 0) loop_guard_stats_.bans_applied += static_cast<std::uint64_t>(job_bans);
  if (job_rollbacks > 0) loop_guard_stats_.rollbacks_applied += static_cast<std::uint64_t>(job_rollbacks);
  if (witness.has_value()) {
    last_loop_witness_ = *witness;
    if (witness->layer == model::LoopLayer::LatentSimHash) ++loop_guard_stats_.layer3_alerts;
    if (witness->action_taken == model::LoopAction::StopClean) ++loop_guard_stats_.stops_triggered;
    if (witness->action_taken == model::LoopAction::EscalateSnark) ++loop_guard_stats_.escalations_triggered;
    if (witness->tokens_saved_estimate > 0) {
      loop_guard_stats_.tokens_saved_estimate += static_cast<std::uint64_t>(witness->tokens_saved_estimate);
    }
  }
}

std::shared_ptr<model::NgramCorpusRing> ChatServer::dual_polarity_ring() const {
  std::lock_guard<std::mutex> lk(policy_mu_);
  return dual_polarity_ring_;
}

Json ChatServer::dual_polarity_snapshot_json() const {
  std::shared_ptr<model::NgramCorpusRing> ring;
  DualPolarityAggregateStats agg;
  {
    std::lock_guard<std::mutex> lk(policy_mu_);
    ring = dual_polarity_ring_;
    agg = dual_polarity_agg_;
  }
  Json out = ring ? dual_polarity_ring_stats_json(ring->stats()) : Json::object();
  out["supported"] = supports_logit_masker_;
  out["requests_served"] = agg.requests_served;
  out["requests_with_tombstone_hits"] = agg.requests_with_tombstone_hits;
  out["tokens_masked_total"] = agg.tokens_masked_total;
  out["positive_accepted_tokens_total"] = agg.positive_accepted_tokens_total;
  out["verify_steps_saved_total"] = agg.verify_steps_saved_total;
  if (verified_ledger_) {
    out["journal_verified"] = verified_ledger_->verify_dual_polarity_journal();
    out["journal_seq"] = verified_ledger_->dual_polarity_journal_seq();
    out["journal_head_hash"] = verified_ledger_->dual_polarity_journal_head_hash();
  }
  return out;
}

void ChatServer::record_dual_polarity_request_stats(const model::NgramDraftTelemetry& tel) {
  if (tel.dual_polarity_lookups == 0 && tel.tombstone_hits == 0 && tel.tombstone_tokens_masked == 0 &&
      tel.accepted_tokens == 0 && tel.single_pass_verify_steps_saved == 0) {
    return;
  }
  std::lock_guard<std::mutex> lk(policy_mu_);
  ++dual_polarity_agg_.requests_served;
  if (tel.tombstone_hits > 0 || tel.tombstone_tokens_masked > 0) {
    ++dual_polarity_agg_.requests_with_tombstone_hits;
  }
  dual_polarity_agg_.tokens_masked_total += tel.tombstone_tokens_masked;
  dual_polarity_agg_.positive_accepted_tokens_total += tel.accepted_tokens;
  dual_polarity_agg_.verify_steps_saved_total += tel.single_pass_verify_steps_saved;
}

std::shared_ptr<model::TokenMasker> ChatServer::build_request_logit_masker(const ChatRequest& request) const {
  if (!supports_logit_masker_) return nullptr;
  std::shared_ptr<model::TokenMasker> masker;
  if (request.json_format_spec.mode != text::JsonFormatMode::None) {
    masker = fmt_.make_json_masker(request.json_format_spec, request.prefill_ids);
  }
  std::shared_ptr<model::NgramCorpusRing> ring;
  std::string tok_sha;
  {
    std::lock_guard<std::mutex> lk(policy_mu_);
    ring = dual_polarity_ring_;
    tok_sha = dual_polarity_tokenizer_sha256_;
  }
  if (ring && ring->active_tombstone_count() > 0u) {
    const int vocab_size = static_cast<int>(fmt_.tokenizer().vocab_size());
    auto dp_masker = std::make_shared<model::DualPolarityTokenMasker>(
        ring, tok_sha, request.sampling.dual_polarity_state_hash, vocab_size, request.prompt_ids, ring->min_n(),
        ring->max_n());
    if (masker) {
      masker = std::make_shared<model::CompositeTokenMasker>(std::move(masker), std::move(dp_masker));
    } else {
      masker = std::move(dp_masker);
    }
  }
  return masker;
}

bool ChatServer::validate_lfg_json_format(std::string_view content, const text::JsonFormatSpec& spec) const {
  if (spec.mode == text::JsonFormatMode::None) return true;
  Json parsed;
  try {
    parsed = parse_lfg_strict_json(content, kLfgMaxJsonDepth, /*reject_duplicate_keys=*/false);
  } catch (const std::exception&) {
    return false;
  }
  if (spec.mode == text::JsonFormatMode::JsonObject) {
    return parsed.is_object();
  }
  try {
    const auto vocab = fmt_.vocab_index();
    std::vector<std::int32_t> content_prefill;
    if (vocab && vocab->content_text_id() >= 0) {
      content_prefill.push_back(vocab->content_text_id());
    }
    auto masker = fmt_.make_json_masker(spec, content_prefill);
    if (!masker || !masker->is_active()) return false;
    const std::vector<std::int32_t> ids = fmt_.tokenizer().encode(content, /*special=*/false);
    if (ids.empty()) return false;
    std::vector<std::uint32_t> words(masker->mask_words(), 0u);
    auto is_bit_set = [&](std::int32_t tid) -> bool {
      if (tid < 0 || tid >= masker->vocab_size()) return false;
      const std::size_t w = static_cast<std::size_t>(tid) / 32u;
      const std::uint32_t b = 1u << (static_cast<std::size_t>(tid) % 32u);
      return w < words.size() && ((words[w] & b) != 0u);
    };
    for (std::int32_t tid : ids) {
      if (masker->fill_mask(words.data(), words.size()) && !is_bit_set(tid)) {
        return false;
      }
      masker->advance(tid);
    }
    if (!masker->fill_mask(words.data(), words.size())) return false;
    for (std::int32_t sid : fmt_.stop_ids()) {
      if (is_bit_set(sid)) return true;
    }
    if (vocab && vocab->end_message_id() >= 0 && is_bit_set(vocab->end_message_id())) return true;
    if (vocab && vocab->end_sampling_id() >= 0 && is_bit_set(vocab->end_sampling_id())) return true;
    return false;
  } catch (const std::exception&) {
    return false;
  }
}

void ChatServer::attach_dual_polarity_to_request(const httplib::Request& req, ChatRequest& request) {
  if (request.dual_polarity_state_id.empty() && req.has_header("X-Ingine-State-Id")) {
    const std::string hdr_state = req.get_header_value("X-Ingine-State-Id");
    if (hdr_state.size() > 4096u) {
      throw BadRequest("X-Ingine-State-Id exceeds 4096-byte limit", "X-Ingine-State-Id");
    }
    request.dual_polarity_state_id = hdr_state;
  }

  std::shared_ptr<model::NgramCorpusRing> ring;
  std::string tok_sha;
  {
    std::lock_guard<std::mutex> lk(policy_mu_);
    ring = dual_polarity_ring_;
    tok_sha = dual_polarity_tokenizer_sha256_;
  }
  if (!ring) return;

  const std::uint64_t state_hash = model::hash_state_key(request.dual_polarity_state_id);
  request.sampling.dual_polarity_state_hash = state_hash;
  request.sampling.ngram_tokenizer_sha256 = tok_sha;

  const bool has_pos = ring->positive_token_count() > 0u;
  const bool has_tomb = ring->active_tombstone_count() > 0u;
  if (!request.sampling.disable_ngram_draft && (has_pos || has_tomb)) {
    request.sampling.ngram_corpus_ring = ring;
  }
  // Wire active negative tombstones strictly via TokenMasker (-inf logits) with ZERO KV prefix mutation.
  if (has_tomb && supports_logit_masker_) {
    request.sampling.logit_masker = build_request_logit_masker(request);
  }
}

void ChatServer::handle_post_dual_polarity_positive(const httplib::Request& req, httplib::Response& res) {
  if (!is_loopback_peer(req.remote_addr)) {
    send_error(res, 403, "non-loopback requests are forbidden for POST /v1/ngram/positive");
    return;
  }
  if (!is_allowed_pack_host_header(req, bound_host_)) {
    send_error(res, 403, "foreign Host header is forbidden for /v1/ngram/positive");
    return;
  }
  if (req.has_header("Origin")) {
    send_error(res, 403, "cross-origin requests are forbidden for /v1/ngram/positive");
    return;
  }
  if (normalized_media_type(req) != "application/json") {
    send_error(res, 415, "POST /v1/ngram/positive requires Content-Type: application/json");
    return;
  }
  if (req.body.size() > kMaxDualPolarityHttpBodyBytes) {
    send_error(res, 413, "dual-polarity request body exceeds 4 MiB limit");
    return;
  }
  try {
    const Json body = parse_strict_http_json(req.body, kMaxStrictJsonDepth, /*reject_duplicate_keys=*/true);
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    const bool has_tokens = body.contains("tokens") && !body["tokens"].is_null();
    const bool has_text = body.contains("text") && !body["text"].is_null();
    if (has_tokens == has_text) {
      throw BadRequest("specify exactly one of 'tokens' or 'text'", "tokens");
    }
    const int vocab_size = static_cast<int>(fmt_.tokenizer().vocab_size());
    std::vector<std::int32_t> span_tokens;
    if (has_tokens) {
      if (!body["tokens"].is_array() || body["tokens"].empty()) {
        throw BadRequest("'tokens' must be a non-empty array of token IDs", "tokens");
      }
      span_tokens.reserve(body["tokens"].size());
      for (const Json& tv : body["tokens"]) {
        span_tokens.push_back(parse_strict_vocab_token(tv, vocab_size, "tokens"));
      }
    } else {
      if (!body["text"].is_string() || body["text"].get_ref<const std::string&>().empty()) {
        throw BadRequest("'text' must be a non-empty string", "text");
      }
      span_tokens = fmt_.tokenizer().encode(body["text"].get_ref<const std::string&>(), /*special=*/false);
    }
    std::string source_key = "http_positive_span";
    if (const auto it = body.find("source_key"); it != body.end() && !it->is_null()) {
      if (!it->is_string()) throw BadRequest("'source_key' must be a string", "source_key");
      source_key = it->get<std::string>();
    }
    std::size_t indexed = 0;
    std::string err;
    {
      std::lock_guard<std::mutex> lk(policy_mu_);
      if (!verified_ledger_->record_dual_polarity_positive_span(source_key, span_tokens, &indexed, &err)) {
        throw BadRequest(err, "tokens");
      }
    }
    Json out{{"status", "ok"},
             {"tokens_count", span_tokens.size()},
             {"ngrams_indexed", indexed},
             {"dual_polarity", dual_polarity_snapshot_json()}};
    send_json(res, 200, out);
  } catch (const BadRequest& e) {
    send_error(res, e.status, e.what(), e.param);
  } catch (const Json::exception& e) {
    send_error(res, 400, std::string("invalid JSON body: ") + e.what());
  } catch (const std::invalid_argument& e) {
    send_error(res, 400, e.what());
  } catch (const std::exception& e) {
    send_error(res, 500, e.what());
  }
}

void ChatServer::handle_post_dual_polarity_tombstone(const httplib::Request& req, httplib::Response& res) {
  if (!is_loopback_peer(req.remote_addr)) {
    send_error(res, 403, "non-loopback requests are forbidden for POST /v1/ngram/tombstone");
    return;
  }
  if (!is_allowed_pack_host_header(req, bound_host_)) {
    send_error(res, 403, "foreign Host header is forbidden for /v1/ngram/tombstone");
    return;
  }
  if (req.has_header("Origin")) {
    send_error(res, 403, "cross-origin requests are forbidden for /v1/ngram/tombstone");
    return;
  }
  if (normalized_media_type(req) != "application/json") {
    send_error(res, 415, "POST /v1/ngram/tombstone requires Content-Type: application/json");
    return;
  }
  if (req.body.size() > kMaxDualPolarityHttpBodyBytes) {
    send_error(res, 413, "dual-polarity request body exceeds 4 MiB limit");
    return;
  }
  try {
    const Json body = parse_strict_http_json(req.body, kMaxStrictJsonDepth, /*reject_duplicate_keys=*/true);
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");

    bool eternal = false;
    if (const auto it = body.find("eternal"); it != body.end() && !it->is_null()) {
      if (!it->is_boolean()) throw BadRequest("'eternal' must be a boolean", "eternal");
      eternal = it->get<bool>();
    }
    std::string state_id;
    if (const auto it = body.find("state_id"); it != body.end() && !it->is_null()) {
      if (!it->is_string()) throw BadRequest("'state_id' must be a string", "state_id");
      state_id = it->get<std::string>();
    }
    if (!eternal && state_id.empty()) {
      throw BadRequest("non-eternal tombstone requires non-empty 'state_id'", "state_id");
    }
    std::string scope_id = "default";
    if (const auto it = body.find("scope_id"); it != body.end() && !it->is_null()) {
      if (!it->is_string() || it->get_ref<const std::string&>().empty()) {
        throw BadRequest("'scope_id' must be a non-empty string", "scope_id");
      }
      scope_id = it->get<std::string>();
    }
    std::uint64_t cas_epoch = 0;
    if (const auto it = body.find("cas_epoch"); it != body.end() && !it->is_null()) {
      cas_epoch = parse_strict_cas_epoch(*it, "cas_epoch");
    }
    std::string reason = "loop_or_error_tombstone";
    if (const auto it = body.find("reason"); it != body.end() && !it->is_null()) {
      if (!it->is_string()) throw BadRequest("'reason' must be a string", "reason");
      reason = it->get<std::string>();
    }

    const int vocab_size = static_cast<int>(fmt_.tokenizer().vocab_size());
    const bool has_suf_toks = body.contains("suffix_tokens") && !body["suffix_tokens"].is_null();
    const bool has_suf_text = body.contains("suffix_text") && !body["suffix_text"].is_null();
    if (has_suf_toks == has_suf_text) {
      throw BadRequest("specify exactly one of 'suffix_tokens' or 'suffix_text'", "suffix_tokens");
    }
    std::vector<std::int32_t> suffix_tokens;
    if (has_suf_toks) {
      if (!body["suffix_tokens"].is_array() || body["suffix_tokens"].empty()) {
        throw BadRequest("'suffix_tokens' must be a non-empty array", "suffix_tokens");
      }
      suffix_tokens.reserve(body["suffix_tokens"].size());
      for (const Json& tv : body["suffix_tokens"]) {
        suffix_tokens.push_back(parse_strict_vocab_token(tv, vocab_size, "suffix_tokens"));
      }
    } else {
      if (!body["suffix_text"].is_string() || body["suffix_text"].get_ref<const std::string&>().empty()) {
        throw BadRequest("'suffix_text' must be a non-empty string", "suffix_text");
      }
      suffix_tokens = fmt_.tokenizer().encode(body["suffix_text"].get_ref<const std::string&>(), /*special=*/false);
    }

    const bool has_ban_tok = body.contains("ban_token") && !body["ban_token"].is_null();
    const bool has_ban_text = body.contains("ban_text") && !body["ban_text"].is_null();
    if (has_ban_tok == has_ban_text) {
      throw BadRequest("specify exactly one of 'ban_token' or 'ban_text'", "ban_token");
    }
    std::int32_t ban_token = -1;
    if (has_ban_tok) {
      ban_token = parse_strict_vocab_token(body["ban_token"], vocab_size, "ban_token");
    } else {
      if (!body["ban_text"].is_string() || body["ban_text"].get_ref<const std::string&>().empty()) {
        throw BadRequest("'ban_text' must be a non-empty string", "ban_text");
      }
      const auto enc = fmt_.tokenizer().encode(body["ban_text"].get_ref<const std::string&>(), /*special=*/false);
      if (enc.size() != 1u || enc[0] < 0) {
        throw BadRequest("'ban_text' must encode to exactly 1 non-negative token (use 'ban_token' for explicit ID)",
                         "ban_text");
      }
      ban_token = enc[0];
    }

    bool inserted = false;
    std::string err;
    {
      std::lock_guard<std::mutex> lk(policy_mu_);
      if (!verified_ledger_->record_dual_polarity_tombstone(scope_id, state_id, suffix_tokens, ban_token, cas_epoch,
                                                            eternal, reason, &inserted, &err)) {
        throw BadRequest(err, "tombstone");
      }
    }
    const std::uint64_t sh = eternal ? 0ULL : model::hash_state_key(state_id);
    const std::uint64_t sufh =
        model::detail::hash_ngram_slice(suffix_tokens.data(), static_cast<int>(suffix_tokens.size()));
    Json out{{"status", "ok"},
             {"inserted", inserted},
             {"state_id", eternal ? "" : state_id},
             {"state_hash", format_u64_hex(sh)},
             {"suffix_hash", format_u64_hex(sufh)},
             {"suffix_len", suffix_tokens.size()},
             {"ban_token", ban_token},
             {"cas_epoch", cas_epoch},
             {"eternal", eternal},
             {"dual_polarity", dual_polarity_snapshot_json()}};
    send_json(res, 200, out);
  } catch (const BadRequest& e) {
    send_error(res, e.status, e.what(), e.param);
  } catch (const Json::exception& e) {
    send_error(res, 400, std::string("invalid JSON body: ") + e.what());
  } catch (const std::invalid_argument& e) {
    send_error(res, 400, e.what());
  } catch (const std::exception& e) {
    send_error(res, 500, e.what());
  }
}

void ChatServer::handle_post_dual_polarity_retry(const httplib::Request& req, httplib::Response& res) {
  if (!is_loopback_peer(req.remote_addr)) {
    send_error(res, 403, "non-loopback requests are forbidden for POST /v1/ngram/retry");
    return;
  }
  if (!is_allowed_pack_host_header(req, bound_host_)) {
    send_error(res, 403, "foreign Host header is forbidden for /v1/ngram/retry");
    return;
  }
  if (req.has_header("Origin")) {
    send_error(res, 403, "cross-origin requests are forbidden for /v1/ngram/retry");
    return;
  }
  if (normalized_media_type(req) != "application/json") {
    send_error(res, 415, "POST /v1/ngram/retry requires Content-Type: application/json");
    return;
  }
  if (req.body.size() > kMaxDualPolarityHttpBodyBytes) {
    send_error(res, 413, "dual-polarity request body exceeds 4 MiB limit");
    return;
  }
  try {
    const Json body = parse_strict_http_json(req.body, kMaxStrictJsonDepth, /*reject_duplicate_keys=*/true);
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    std::string scope_id = "default";
    if (const auto it = body.find("scope_id"); it != body.end() && !it->is_null()) {
      if (!it->is_string() || it->get_ref<const std::string&>().empty()) {
        throw BadRequest("'scope_id' must be a non-empty string", "scope_id");
      }
      scope_id = it->get<std::string>();
    }
    const auto sit = body.find("state_id");
    if (sit == body.end() || !sit->is_string() || sit->get_ref<const std::string&>().empty()) {
      throw BadRequest("'state_id' must be a non-empty string", "state_id");
    }
    const auto cit = body.find("cas_epoch");
    if (cit == body.end() || cit->is_null()) {
      throw BadRequest("'cas_epoch' is required", "cas_epoch");
    }
    const std::uint64_t new_epoch = parse_strict_cas_epoch(*cit, "cas_epoch");

    model::DualPolarityScopeState st;
    std::string err;
    {
      std::lock_guard<std::mutex> lk(policy_mu_);
      if (!verified_ledger_->record_dual_polarity_retry(scope_id, new_epoch, sit->get_ref<const std::string&>(), &st,
                                                        &err)) {
        throw BadRequest(err, "cas_epoch");
      }
    }
    Json out{{"status", "ok"},
             {"scope_id", st.scope_id},
             {"state_id", st.state_id},
             {"state_hash", format_u64_hex(st.state_hash)},
             {"cas_epoch", st.cas_epoch},
             {"scope_generation", st.scope_generation},
             {"retries_preserved_tombstones", st.retries_preserved_tombstones},
             {"dual_polarity", dual_polarity_snapshot_json()}};
    send_json(res, 200, out);
  } catch (const BadRequest& e) {
    send_error(res, e.status, e.what(), e.param);
  } catch (const Json::exception& e) {
    send_error(res, 400, std::string("invalid JSON body: ") + e.what());
  } catch (const std::invalid_argument& e) {
    send_error(res, 400, e.what());
  } catch (const std::exception& e) {
    send_error(res, 500, e.what());
  }
}

void ChatServer::handle_post_dual_polarity_scope_reset(const httplib::Request& req, httplib::Response& res) {
  if (!is_loopback_peer(req.remote_addr)) {
    send_error(res, 403, "non-loopback requests are forbidden for POST /v1/ngram/scope-reset");
    return;
  }
  if (!is_allowed_pack_host_header(req, bound_host_)) {
    send_error(res, 403, "foreign Host header is forbidden for /v1/ngram/scope-reset");
    return;
  }
  if (req.has_header("Origin")) {
    send_error(res, 403, "cross-origin requests are forbidden for /v1/ngram/scope-reset");
    return;
  }
  if (normalized_media_type(req) != "application/json") {
    send_error(res, 415, "POST /v1/ngram/scope-reset requires Content-Type: application/json");
    return;
  }
  if (req.body.size() > kMaxDualPolarityHttpBodyBytes) {
    send_error(res, 413, "dual-polarity request body exceeds 4 MiB limit");
    return;
  }
  try {
    const Json body = parse_strict_http_json(req.body, kMaxStrictJsonDepth, /*reject_duplicate_keys=*/true);
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    std::string scope_id = "default";
    if (const auto it = body.find("scope_id"); it != body.end() && !it->is_null()) {
      if (!it->is_string() || it->get_ref<const std::string&>().empty()) {
        throw BadRequest("'scope_id' must be a non-empty string", "scope_id");
      }
      scope_id = it->get<std::string>();
    }
    const auto sit = body.find("state_id");
    if (sit == body.end() || !sit->is_string() || sit->get_ref<const std::string&>().empty()) {
      throw BadRequest("'state_id' must be a non-empty string", "state_id");
    }
    const auto cit = body.find("expected_cas_epoch");
    if (cit == body.end() || cit->is_null()) {
      throw BadRequest("'expected_cas_epoch' is required", "expected_cas_epoch");
    }
    const std::uint64_t expected_epoch = parse_strict_cas_epoch(*cit, "expected_cas_epoch");
    const auto rit = body.find("reason");
    if (rit == body.end() || !rit->is_string() || rit->get_ref<const std::string&>().empty()) {
      throw BadRequest("explicit non-empty 'reason' is required for scope-reset", "reason");
    }

    std::size_t cleared = 0;
    std::string err;
    {
      std::lock_guard<std::mutex> lk(policy_mu_);
      if (!verified_ledger_->reset_dual_polarity_scope(scope_id, sit->get_ref<const std::string&>(), expected_epoch,
                                                       rit->get_ref<const std::string&>(), &cleared, &err)) {
        throw BadRequest(err, "expected_cas_epoch");
      }
    }
    Json out{{"status", "ok"},
             {"scope_id", scope_id},
             {"state_id", sit->get_ref<const std::string&>()},
             {"cleared_scoped_tombstones", cleared},
             {"dual_polarity", dual_polarity_snapshot_json()}};
    send_json(res, 200, out);
  } catch (const BadRequest& e) {
    send_error(res, e.status, e.what(), e.param);
  } catch (const Json::exception& e) {
    send_error(res, 400, std::string("invalid JSON body: ") + e.what());
  } catch (const std::invalid_argument& e) {
    send_error(res, 400, e.what());
  } catch (const std::exception& e) {
    send_error(res, 500, e.what());
  }
}

void ChatServer::handle_get(const httplib::Request& req, httplib::Response& res) {
  const std::string path = route_path(req);
  if (path == "/health") {
    const engine::SchedulerStats st = scheduler_.stats();
    res.set_header("X-Ingine-Kv-Mode", server_kv_mode_);
    res.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
    res.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
    res.set_header("X-Ingine-LoopCD", model::to_string(loopcd_mode_));
    res.set_header("X-Ingine-Ngram-Draft", model::to_string(ngram_draft_policy_));
    Json health{{"status", "ok"},
                {"model", model_id_},
                {"model_family", model_family_},
                {"max_model_len", max_model_len_},
                {"dense_max_model_len", dense_max_model_len_},
                {"elastic_kv_enabled", elastic_kv_enabled_},
                {"elastic_kv_mode", server_kv_mode_},
                {"elastic_repulsor_enabled", model::kElasticKvRepulsorDefaultEnabled},
                {"max_context", max_model_len_},
                {"kv_cache_mode", model::to_string(kv_cache_mode_)},
                {"supported_kv_cache_modes", supported_kv_cache_modes_json()},
                {"kv_cache_mode_mutable", false},
                {"loop_passes", loop_passes_},
                {"loopcd", model::to_string(loopcd_mode_)},
                {"ngram_draft", model::to_string(ngram_draft_policy_)},
                {"supports_structured_output", supports_logit_masker_},
                {"supports_embeddings", supports_embeddings_},
                {"supports_qsa_widen", supports_qsa_widen_},
                {"supports_ple_overlay", supports_ple_overlay_},
                {"ngram_capabilities", ngram_capabilities_json(generator_.ngram_capabilities())},
                {"embedding_dim", embedding_dim_},
                {"num_tap_layers", num_tap_layers_},
                {"platos_key_loaded", has_platos_key_},
                {"platos_key_out_dim", platos_key_out_dim_},
                {"warm_start", warm_start_},
                {"warm_start_tokens", warm_start_tokens_},
                {"waiting", st.waiting},
                {"running", st.running},
                {"active", st.active},
                {"embed_waiting", st.embed_waiting},
                {"embed_running", st.embed_running},
                {"max_batch", st.max_batch},
                {"max_queue", st.max_queue}};
    Json modalities = Json::array({"text"});
    if (image_options_.enabled) modalities.push_back("image");
    if (supports_audio_) modalities.push_back("audio");
    health["input_modalities"] = std::move(modalities);
    if (is_encoder_only_) health["encoder_only"] = true;
    if (!backend_name_.empty()) health["backend"] = backend_name_;
    if (!device_arch_.empty()) health["selected_device_arch"] = device_arch_;
    if (content_sha256_.has_value() && !content_sha256_->empty()) health["content_sha256"] = *content_sha256_;
    if (!matryoshka_dims_.empty()) health["matryoshka_dims"] = matryoshka_dims_;
    if (!platos_key_tap_spec_.empty()) health["platos_key_tap_spec"] = platos_key_tap_spec_;
    if (platos_key_) {
      const auto& pm = platos_key_->metadata();
      health["platos_key_sha256"] = pm.file_sha256;
      health["platos_key_layout"] = pm.tensor_layout;
      if (!pm.donor_model.empty()) health["platos_key_donor_model"] = pm.donor_model;
      if (!pm.cartridge_id.empty()) health["platos_key_cartridge_id"] = pm.cartridge_id;
      if (pm.expected_tap_layer.has_value()) health["platos_key_tap_layer"] = *pm.expected_tap_layer;
    }
    if (tandem_.enabled && deep_scheduler_) {
      const engine::SchedulerStats dst = deep_scheduler_->stats();
      res.set_header("X-Ingine-Mode", "tandem-array");
      health["mode"] = "tandem-array";
      health["tandem_policy"] = to_string(tandem_.policy);
      health["fast_model"] = model_id_;
      health["deep_model"] = deep_model_id_;
      health["deep_model_family"] = deep_model_family_;
      health["deep_max_model_len"] = deep_max_model_len_;
      health["deep_devices"] = tandem_.deep_device_ids;
      health["deep_split_layer"] = tandem_.deep_split_layer;
      health["clause_min_tokens"] = tandem_.clause_min_tokens;
      health["clause_max_tokens"] = tandem_.clause_max_tokens;
      health["deep_waiting"] = dst.waiting;
      health["deep_running"] = dst.running;
      health["deep_active"] = dst.active;
    }
    Json auto_scale_tiers = Json::array();
    auto_scale_tiers.push_back(to_string(auto_scale_.local_tier));
    if (auto_scale_.enabled) {
      if (auto_scale_.desktop.configured()) auto_scale_tiers.push_back("desktop");
      if (auto_scale_.home_server.configured()) auto_scale_tiers.push_back("home_server");
      if (auto_scale_.allow_paid_dc && auto_scale_.dc.configured()) auto_scale_tiers.push_back("dc");
    }
    health["auto_scale"] = Json{{"enabled", auto_scale_.enabled},
                                {"local_tier", to_string(auto_scale_.local_tier)},
                                {"allow_paid_dc", auto_scale_.allow_paid_dc},
                                {"configured_tiers", std::move(auto_scale_tiers)}};
    const QsaDecodeStats qs = generator_.qsa_decode_stats();
    if (qs.enabled) health["qsa_stats"] = qsa_decode_stats_json(qs);
    if (supports_ple_overlay_) health["ple_overlay"] = ple_overlay_status_json(generator_.ple_overlay_status());
    const ngram::NGramCapabilities ng_caps = generator_.ngram_capabilities();
    const ngram::NGramTelemetry ng_tel = generator_.ngram_telemetry();
    if (supports_ple_overlay_ || ng_caps.has_native_engram_table ||
        ng_tel.active_kind != ngram::NGramBackendKind::Off || ng_tel.human_override) {
      health["ngram"] = ngram_telemetry_json(ng_tel);
    }
    bool health_ledger_loaded = false;
    bool health_ledger_chain_ok = false;
    if (verified_ledger_) {
      const ledger::VerifiedLedgerStatus lst = verified_ledger_->status();
      health_ledger_loaded = lst.loaded;
      health_ledger_chain_ok = lst.chain_verified;
      health["verified_ledger"] = verified_ledger_status_json(lst);
    }
    health["supports_cow_fork"] = generator_.supports_cow_fork();
    if (generator_.supports_cow_fork()) {
      const model::CowForkGeneratorStats cs = generator_.cow_fork_stats();
      health["cow_fork"] = Json{{"supported", cs.supported},
                                {"cow_forks_total", cs.cow_forks_total},
                                {"parent_pages_shared", cs.parent_pages_shared},
                                {"parent_kv_bytes_copied_on_fork", cs.parent_kv_bytes_copied_on_fork},
                                {"private_pages_allocated", cs.private_pages_allocated},
                                {"snapbacks_total", cs.snapbacks_total},
                                {"pages_reclaimed_total", cs.pages_reclaimed_total}};
    }
    const model::MtpCutoffStats mtp_st = generator_.mtp_cutoff_stats();
    if (mtp_st.active) {
      health["mtp_cutoff"] = Json{{"max_concurrency", mtp_st.max_concurrency},
                                  {"spec_steps", mtp_st.spec_steps},
                                  {"cutoff_bypass_steps", mtp_st.cutoff_bypass_steps}};
    }
    health["loop_guard"] = loop_guard_stats_json();
    health["policy"] = policy_snapshot_json();
    health["dual_polarity"] = dual_polarity_snapshot_json();
    health["lfg_bestfit"] = lfg_bestfit_status_snapshot_json(health_ledger_loaded, health_ledger_chain_ok);
    PackRuntimeStatus hpack = pack_status_snapshot();
    if (!is_loopback_peer(req.remote_addr) || !is_allowed_pack_host_header(req, bound_host_)) {
      hpack.source_path.clear();
    }
    health["pack"] = pack_runtime_status_json(hpack);
    if (const auto tel = generator_.elastic_kv_telemetry(); tel.has_value()) {
      health["elastic_kv"] = elastic_kv_telemetry_json(*tel);
    }
    if (const std::string tj = generator_.telemetry_json(); !tj.empty()) {
      try {
        health["muse_glimmer"] = Json::parse(tj);
      } catch (...) {
      }
    }
    send_json(res, 200, health);
  } else if (path == "/stats") {
    Json st = live_stats();
    if (!is_loopback_peer(req.remote_addr) || !is_allowed_pack_host_header(req, bound_host_)) {
      if (st.contains("pack") && st["pack"].is_object()) {
        st["pack"]["source_path"] = "";
      }
    }
    send_json(res, 200, st);
  } else if (path == "/v1/policy") {
    handle_get_policy(req, res);
  } else if (path == "/v1/ngram/dual-polarity") {
    send_json(res, 200, dual_polarity_snapshot_json());
  } else if (path == "/v1/pack") {
    handle_get_pack(req, res);
  } else if (path == "/v1/preflight/quant") {
    const std::string tj = generator_.telemetry_json();
    if (tj.empty()) {
      send_error(res, 404, "preflight quant telemetry is not exposed by this model backend");
      return;
    }
    try {
      send_json(res, 200, Json::parse(tj));
    } catch (const std::exception& e) {
      send_error(res, 500, std::string("invalid backend telemetry JSON: ") + e.what());
    }
  } else if (path == "/v1/models") {
    res.set_header("X-Ingine-Kv-Mode", server_kv_mode_);
    res.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
    res.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
    res.set_header("X-Ingine-LoopCD", model::to_string(loopcd_mode_));
    if (tandem_.enabled) res.set_header("X-Ingine-Mode", "tandem-array");
    send_json(res, 200, Json{{"object", "list"}, {"data", Json::array({model_card()})}});
  } else if (path == "/v1/models/" + model_id_) {
    res.set_header("X-Ingine-Kv-Mode", server_kv_mode_);
    res.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
    res.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
    res.set_header("X-Ingine-LoopCD", model::to_string(loopcd_mode_));
    if (tandem_.enabled) res.set_header("X-Ingine-Mode", "tandem-array");
    send_json(res, 200, model_card());
  } else if (path == "/v1/personas") {
    send_json(res, 200, personas_list());
  } else if (path == "/v1/platonic/catalog") {
    try {
      ingine::wave37::PlatonicSuggestionQuery q;
      if (req.has_param("vram_gb")) q.vram_gb = std::stod(req.get_param_value("vram_gb"));
      if (req.has_param("sm")) q.sm_arch = std::stoi(req.get_param_value("sm"));
      if (req.has_param("family") && !req.get_param_value("family").empty()) {
        q.family_filter = req.get_param_value("family");
      }
      if (req.has_param("multiscript")) {
        const std::string v = req.get_param_value("multiscript");
        q.prefer_multiscript = (v == "1" || v == "true");
      }
      if (req.has_param("static_params_m")) {
        q.static_model_params_m = std::stod(req.get_param_value("static_params_m"));
      }
      if (req.has_param("require_full_weight_only")) {
        const std::string v = req.get_param_value("require_full_weight_only");
        q.require_full_weight_only = (v == "1" || v == "true");
      }
      send_json(res, 200, ingine::wave37::emit_platonic_catalog_json(q));
    } catch (const std::exception& ex) {
      send_error(res, 400, std::string("invalid /v1/platonic/catalog query: ") + ex.what());
    }
  } else if (path == "/v1/platonic/controls") {
    try {
      const double freq = req.has_param("frequency_mhz") ? std::stod(req.get_param_value("frequency_mhz")) : 101.7;
      const std::string mode = req.has_param("monkey_ball_mode") ? req.get_param_value("monkey_ball_mode") : "11_both_ratchet";
      const std::string sz = req.has_param("model_size") ? req.get_param_value("model_size") : "small";
      const std::string qt = req.has_param("quant_tier") ? req.get_param_value("quant_tier") : "balanced_awq_int4_g64";
      const std::string tok = req.has_param("tokenizer_id") ? req.get_param_value("tokenizer_id") : "flat_bpe_default";
      const int rank = req.has_param("subspace_rank") ? std::stoi(req.get_param_value("subspace_rank")) : 8;
      const int la = req.has_param("lookahead_frames") ? std::stoi(req.get_param_value("lookahead_frames")) : 4;
      const auto payload = ingine::wave37::build_platonic_controls_preset(freq, mode, sz, qt, tok, rank, la);
      send_json(res, 200, ingine::wave37::emit_platonic_controls_json(payload));
    } catch (const std::exception& ex) {
      send_error(res, 400, std::string("invalid /v1/platonic/controls query: ") + ex.what());
    }
  } else if (path == "/v1/platonic/visual-diphthongs") {
    try {
      ingine::wave37::VisualDiphthongsQuery q;
      if (req.has_param("anchor_id") && !req.get_param_value("anchor_id").empty()) {
        q.anchor_id = req.get_param_value("anchor_id");
      }
      if (req.has_param("dicke_polarity")) q.dicke_polarity = std::stod(req.get_param_value("dicke_polarity"));
      if (req.has_param("w0")) q.simplex_weights[0] = std::stod(req.get_param_value("w0"));
      if (req.has_param("w1")) q.simplex_weights[1] = std::stod(req.get_param_value("w1"));
      if (req.has_param("w2")) q.simplex_weights[2] = std::stod(req.get_param_value("w2"));
      if (req.has_param("w3")) q.simplex_weights[3] = std::stod(req.get_param_value("w3"));
      if (req.has_param("enable_layer0_opcodes")) {
        const std::string v = req.get_param_value("enable_layer0_opcodes");
        q.enable_layer0_opcodes = !(v == "0" || v == "false");
      }
      if (req.has_param("pack_id") && !req.get_param_value("pack_id").empty()) {
        q.pack_id = req.get_param_value("pack_id");
      }
      if (req.has_param("consent_granted")) {
        const std::string v = req.get_param_value("consent_granted");
        q.consent_granted = (v == "1" || v == "true");
      }
      const auto payload = ingine::wave37::run_visual_diphthongs_preset(q);
      send_json(res, 200, ingine::wave37::emit_visual_diphthongs_json(payload));
    } catch (const std::exception& ex) {
      send_error(res, 400, std::string("invalid /v1/platonic/visual-diphthongs query: ") + ex.what());
    }
  } else if (path == "/v1/platonic/robot-glass-gate") {
    try {
      ingine::wave37::RobotGlassGateQuery q;
      if (req.has_param("enabled")) {
        const std::string v = req.get_param_value("enabled");
        q.gate_enabled = !(v == "0" || v == "false");
      }
      if (req.has_param("n_dofs")) q.n_dofs = std::stoi(req.get_param_value("n_dofs"));
      if (req.has_param("n_zones")) q.n_zones = std::stoi(req.get_param_value("n_zones"));
      if (req.has_param("ticks")) q.ticks_tested = std::clamp(std::stoi(req.get_param_value("ticks")), 1, 100000);
      if (req.has_param("leaf_enabled")) {
        const std::string v = req.get_param_value("leaf_enabled");
        q.leaf_enabled = !(v == "0" || v == "false");
      }
      if (req.has_param("leaf_id") && !req.get_param_value("leaf_id").empty()) {
        q.leaf_id = req.get_param_value("leaf_id");
      }
      const auto payload = ingine::wave37::run_robot_glass_gate_preset(q);
      send_json(res, 200, ingine::wave37::emit_robot_glass_gate_json(payload));
    } catch (const std::exception& ex) {
      send_error(res, 400, std::string("invalid /v1/platonic/robot-glass-gate query: ") + ex.what());
    }
  } else if (path == "/v1/platonic/belief-isa") {
    try {
      ingine::wave37::BeliefIsaQuery q;
      if (req.has_param("ticks")) q.ticks_tested = std::clamp(std::stoi(req.get_param_value("ticks")), 1, 100000);
      if (req.has_param("clamp_enabled")) {
        const std::string v = req.get_param_value("clamp_enabled");
        q.clamp_enabled = !(v == "0" || v == "false");
      }
      if (req.has_param("forbidden_mask")) {
        const long long v = std::stoll(req.get_param_value("forbidden_mask"));
        if (v < 0 || v > 65535) throw std::invalid_argument("forbidden_mask must be in [0, 65535]");
        q.forbidden_action_mask = static_cast<std::uint32_t>(v);
      }
      if (req.has_param("leaf_enabled")) {
        const std::string v = req.get_param_value("leaf_enabled");
        q.leaf_enabled = !(v == "0" || v == "false");
      }
      if (req.has_param("baird_centered")) {
        const std::string v = req.get_param_value("baird_centered");
        q.baird_advantage_centered = !(v == "0" || v == "false");
      }
      if (req.has_param("leaf_id") && !req.get_param_value("leaf_id").empty()) {
        q.leaf_id = req.get_param_value("leaf_id");
      }
      const auto payload = ingine::wave37::run_belief_isa_preset(q);
      send_json(res, 200, ingine::wave37::emit_belief_isa_json(payload));
    } catch (const std::exception& ex) {
      send_error(res, 400, std::string("invalid /v1/platonic/belief-isa query: ") + ex.what());
    }
  } else if (path == "/v1/platonic/residual-lattice-gate") {
    try {
      ingine::wave37::ResidualLatticeGateQuery q;
      if (req.has_param("scenario") && !req.get_param_value("scenario").empty()) {
        q.scenario = req.get_param_value("scenario");
      }
      if (req.has_param("enabled")) {
        const std::string v = req.get_param_value("enabled");
        q.enabled = !(v == "0" || v == "false");
      }
      if (req.has_param("z4_max")) q.z4_max = std::stod(req.get_param_value("z4_max"));
      if (req.has_param("z_axial_max")) q.z_axial_max = std::stod(req.get_param_value("z_axial_max"));
      if (req.has_param("n_rings")) q.n_rings = std::stoi(req.get_param_value("n_rings"));
      const auto payload = ingine::wave37::run_residual_lattice_gate_preset(q);
      send_json(res, 200, ingine::wave37::emit_residual_lattice_gate_json(payload));
    } catch (const std::exception& ex) {
      send_error(res, 400, std::string("invalid /v1/platonic/residual-lattice-gate query: ") + ex.what());
    }
  } else if (path == "/v1/platonic/speculative-cascade") {
    try {
      ingine::wave37::SpeculativeCascadeQuery q;
      if (req.has_param("profile") && !req.get_param_value("profile").empty()) {
        q.profile = req.get_param_value("profile");
      }
      if (req.has_param("enabled")) {
        if (req.get_param_value_count("enabled") != 1) throw std::invalid_argument("duplicate enabled");
        const std::string v = req.get_param_value("enabled");
        if (v == "1" || v == "true") q.enabled = true;
        else if (v == "0" || v == "false") q.enabled = false;
        else throw std::invalid_argument("enabled must be 0|1|false|true");
      }
      if (req.has_param("warm_rel_bpt_thresh")) {
        q.knee_dials.warm_rel_bpt_thresh = std::stod(req.get_param_value("warm_rel_bpt_thresh"));
      }
      if (req.has_param("recal_lr")) {
        q.knee_dials.recal_lr = std::stod(req.get_param_value("recal_lr"));
      }
      if (req.has_param("type4_min_mi_bits")) {
        q.knee_dials.type4_min_mi_bits = std::stod(req.get_param_value("type4_min_mi_bits"));
      }
      if (req.has_param("max_draft_k")) {
        q.max_draft_k = std::stoi(req.get_param_value("max_draft_k"));
      }
      const auto payload = ingine::wave37::run_speculative_cascade_preset(q);
      send_json(res, 200, ingine::wave37::emit_speculative_cascade_json(payload));
    } catch (const std::exception& ex) {
      send_error(res, 400, std::string("invalid /v1/platonic/speculative-cascade query: ") + ex.what());
    }
  } else if (path == "/v1/platonic/tenet-vm") {
    try {
      ingine::wave37::TenetVmQuery q;
      if (req.has_param("scenario") && !req.get_param_value("scenario").empty()) {
        q.scenario = req.get_param_value("scenario");
      }
      if (req.has_param("enabled")) {
        if (req.get_param_value_count("enabled") != 1) throw std::invalid_argument("duplicate enabled");
        const std::string v = req.get_param_value("enabled");
        if (v == "1" || v == "true") q.enabled = true;
        else if (v == "0" || v == "false") q.enabled = false;
        else throw std::invalid_argument("enabled must be 0|1|false|true");
      }
      if (req.has_param("seam_decay_shift")) q.seam_decay_shift = std::stoi(req.get_param_value("seam_decay_shift"));
      if (req.has_param("ticks_phase_a")) q.ticks_phase_a = std::stoi(req.get_param_value("ticks_phase_a"));
      if (req.has_param("ticks_phase_b")) q.ticks_phase_b = std::stoi(req.get_param_value("ticks_phase_b"));
      const auto payload = ingine::wave37::run_tenet_vm_preset(q);
      send_json(res, 200, ingine::wave37::emit_tenet_vm_json(payload));
    } catch (const std::exception& ex) {
      send_error(res, 400, std::string("invalid /v1/platonic/tenet-vm query: ") + ex.what());
    }
  } else if (path == "/v1/platonic/jepa-seam") {
    try {
      bool enabled = false;
      if (req.has_param("enabled")) {
        if (req.get_param_value_count("enabled") != 1) throw std::invalid_argument("duplicate enabled");
        const std::string v = req.get_param_value("enabled");
        if (v == "1" || v == "true") {
          enabled = true;
        } else if (v == "0" || v == "false") {
          enabled = false;
        } else {
          throw std::invalid_argument("enabled must be 0|1|false|true");
        }
      }
      send_json(res, 200, ingine::wave37::run_jepa_seam_probe(enabled));
    } catch (const std::exception& ex) {
      send_error(res, 400, std::string("invalid /v1/platonic/jepa-seam query: ") + ex.what());
    }
  } else if (path == "/v1/platonic/atlas-learner") {
    try {
      const std::string mode = req.has_param("mode") ? req.get_param_value("mode") : "fixtures";
      if (mode == "fixtures") {
        const auto fixtures = ingine::wave37::canonical_learner_fixtures();
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& cell : fixtures) arr.push_back(ingine::wave37::emit_learner_cell_json(cell));
        send_json(res, 200, arr);
      } else if (mode == "ephemeral_probe") {
        const std::string cname = req.has_param("consumer") ? req.get_param_value("consumer") : "ingine";
        const auto consumer = ingine::wave37::parse_learner_consumer(cname);
        bool enabled = false;
        if (req.has_param("enabled")) {
          const std::string v = req.get_param_value("enabled");
          if (v == "1" || v == "true") enabled = true;
          else if (v == "0" || v == "false") enabled = false;
          else throw std::invalid_argument("enabled must be 0|1|false|true");
        }
        send_json(res, 200, ingine::wave37::run_learner_ephemeral_probe(consumer, enabled));
      } else {
        throw std::invalid_argument("mode must be fixtures or ephemeral_probe");
      }
    } catch (const std::exception& ex) {
      send_error(res, 400, std::string("invalid /v1/platonic/atlas-learner query: ") + ex.what());
    }
  } else if (path == "/v1/platonic/stack-opt") {
    try {
      const std::string arch = req.has_param("arch") ? req.get_param_value("arch") : "sm89";
      bool enabled = false;
      if (req.has_param("enabled")) {
        const std::string v = req.get_param_value("enabled");
        if (v == "1" || v == "true") enabled = true;
        else if (v == "0" || v == "false") enabled = false;
        else throw std::invalid_argument("enabled must be 0|1|false|true");
      }
      send_json(res, 200, ingine::wave37::run_stack_opt_runtime_probe(arch, enabled));
    } catch (const std::exception& ex) {
      send_error(res, 400, std::string("invalid /v1/platonic/stack-opt query: ") + ex.what());
    }
  } else if (path == "/v1/ledger/status") {
    send_json(res, 200, verified_ledger_status_json(verified_ledger_->status()));
  } else if (path == "/v1/ple-overlay" || path == "/v1/ngram-overlay") {
    if (!supports_ple_overlay_) {
      send_error(res, 400, "ple_overlay is not supported by this model backend");
      return;
    }
    send_json(res, 200, ple_overlay_status_json(generator_.ple_overlay_status()));
  } else if (path == "/v1/ple-overlay/export" || path == "/v1/ngram-overlay/export") {
    if (!is_loopback_peer(req.remote_addr)) {
      send_error(res, 403, "non-loopback requests are forbidden for /v1/ple-overlay/export");
      return;
    }
    if (!is_allowed_pack_host_header(req, bound_host_)) {
      send_error(res, 403, "foreign Host header is forbidden for /v1/ple-overlay/export");
      return;
    }
    if (req.has_header("Origin")) {
      send_error(res, 403, "cross-origin requests are forbidden for /v1/ple-overlay/export");
      return;
    }
    if (!supports_ple_overlay_) {
      send_error(res, 400, "ple_overlay is not supported by this model backend");
      return;
    }
    try {
      const auto bin = generator_.export_ple_overlay_binary();
      if (!bin.has_value()) {
        send_error(res, 404, "no active ple_overlay to export");
        return;
      }
      res.status = 200;
      res.set_content(reinterpret_cast<const char*>(bin->data()), bin->size(), "application/octet-stream");
    } catch (const std::invalid_argument& e) {
      send_error(res, 400, e.what());
    } catch (const std::exception& e) {
      send_error(res, 500, e.what());
    }
  } else {
    send_error(res, 404, "no route for GET " + path);
  }
}

void ChatServer::handle_delete(const httplib::Request& req, httplib::Response& res) {
  const std::string path = route_path(req);
  if (path == "/v1/pack") {
    handle_delete_pack(req, res);
    return;
  }
  if (path == "/v1/ledger") {
    if (!is_loopback_peer(req.remote_addr)) {
      send_error(res, 403, "non-loopback requests are forbidden for DELETE /v1/ledger");
      return;
    }
    if (!is_allowed_pack_host_header(req, bound_host_)) {
      send_error(res, 403, "foreign Host header is forbidden for /v1/ledger");
      return;
    }
    if (req.has_header("Origin")) {
      send_error(res, 403, "cross-origin requests are forbidden for /v1/ledger");
      return;
    }
    ledger::VerifiedLedgerStatus cleared_st;
    {
      std::lock_guard<std::mutex> op_lk(pack_op_mu_);
      std::lock_guard<std::mutex> pol_lk(policy_mu_);
      user_ledger_backup_.clear();
      pack_state_.l2_owned_by_pack = false;
      pack_state_.l2_active = false;
      pack_state_.l2_entries = 0;
      pack_state_.l2_var_entries = 0;
      pack_state_.l2_fact_prose_entries = 0;
      pack_state_.l2_ngram_aliases = 0;
      cleared_st = verified_ledger_->clear();
      if (!supports_qsa_widen_) {
        if (runtime_policy_overrides_.verified_ledger == model::PolicyMode::ForceOn) {
          runtime_policy_overrides_.verified_ledger.reset();
        }
        if (cli_policy_defaults_.verified_ledger == model::PolicyMode::ForceOn) {
          cli_policy_defaults_.verified_ledger.reset();
        }
      }
    }
    send_json(res, 200, verified_ledger_status_json(cleared_st));
    return;
  }
  if (path != "/v1/ple-overlay" && path != "/v1/ngram-overlay") {
    send_error(res, 404, "no route for DELETE " + path);
    return;
  }
  if (!is_loopback_peer(req.remote_addr)) {
    send_error(res, 403, "non-loopback requests are forbidden for DELETE /v1/ple-overlay");
    return;
  }
  if (!is_allowed_pack_host_header(req, bound_host_)) {
    send_error(res, 403, "foreign Host header is forbidden for DELETE /v1/ple-overlay");
    return;
  }
  if (req.has_header("Origin")) {
    send_error(res, 403, "cross-origin requests are forbidden for /v1/ple-overlay");
    return;
  }
  if (!supports_ple_overlay_) {
    send_error(res, 400, "ple_overlay is not supported by this model backend");
    return;
  }
  try {
    const model::PleOverlayStatus st = generator_.clear_ple_overlay();
    {
      std::lock_guard<std::mutex> lk(policy_mu_);
      if (runtime_policy_overrides_.ple_overlay == model::PolicyMode::ForceOn) {
        runtime_policy_overrides_.ple_overlay.reset();
      }
      if (cli_policy_defaults_.ple_overlay == model::PolicyMode::ForceOn) {
        cli_policy_defaults_.ple_overlay.reset();
      }
    }
    send_json(res, 200, ple_overlay_status_json(st));
  } catch (const std::invalid_argument& e) {
    send_error(res, 400, e.what());
  } catch (const std::exception& e) {
    send_error(res, 500, e.what());
  }
}

void ChatServer::handle_post(const httplib::Request& req, httplib::Response& res) {
  const std::string path = route_path(req);
  const bool is_openai = (path == "/v1/chat/completions");
  const bool is_embeddings = (path == "/v1/embeddings");
  const bool is_anthropic = (path == "/v1/messages");
  const bool is_anthropic_count = (path == "/v1/messages/count_tokens");
  const bool is_ple_overlay = (path == "/v1/ple-overlay" || path == "/v1/ngram-overlay");
  const bool is_ledger_query = (path == "/v1/ledger/query");
  const bool is_ledger_sync = (path == "/v1/ledger/sync");
  const bool is_policy = (path == "/v1/policy");
  const bool is_dp_positive = (path == "/v1/ngram/positive");
  const bool is_dp_tombstone = (path == "/v1/ngram/tombstone");
  const bool is_dp_retry = (path == "/v1/ngram/retry");
  const bool is_dp_scope_reset = (path == "/v1/ngram/scope-reset");
  const bool is_pack = (path == "/v1/pack");
  if (!is_openai && !is_embeddings && !is_anthropic && !is_anthropic_count && !is_ple_overlay &&
      !is_ledger_query && !is_ledger_sync && !is_policy && !is_dp_positive && !is_dp_tombstone &&
      !is_dp_retry && !is_dp_scope_reset && !is_pack) {
    send_error(res, 404, "no route for POST " + path);
    return;
  }
  auto fail_post = [&](int status, std::string_view msg, const std::optional<std::string>& param = std::nullopt) {
    if (is_anthropic || is_anthropic_count) send_anthropic_error(res, status, msg);
    else send_error(res, status, msg, param);
  };
  if (!req.has_header("Content-Length")) {
    res.set_header("Connection", "close");
    fail_post(411, "Content-Length required");
    return;
  }
  if (is_policy) {
    handle_post_policy(req, res);
    return;
  }
  if (is_dp_positive) {
    handle_post_dual_polarity_positive(req, res);
    return;
  }
  if (is_dp_tombstone) {
    handle_post_dual_polarity_tombstone(req, res);
    return;
  }
  if (is_dp_retry) {
    handle_post_dual_polarity_retry(req, res);
    return;
  }
  if (is_dp_scope_reset) {
    handle_post_dual_polarity_scope_reset(req, res);
    return;
  }
  if (is_pack) {
    handle_post_pack(req, res);
    return;
  }
  if (is_ledger_sync) {
    if (!is_loopback_peer(req.remote_addr)) {
      send_error(res, 403, "non-loopback requests are forbidden for POST /v1/ledger/sync");
      return;
    }
    if (!is_allowed_pack_host_header(req, bound_host_)) {
      send_error(res, 403, "foreign Host header is forbidden for /v1/ledger/sync");
      return;
    }
    if (req.has_header("Origin")) {
      send_error(res, 403, "cross-origin requests are forbidden for /v1/ledger/sync");
      return;
    }
    if (normalized_media_type(req) != "application/json") {
      send_error(res, 415, "POST /v1/ledger/sync requires Content-Type: application/json");
      return;
    }
    if (req.body.size() > kMaxLedgerSyncHttpBodyBytes) {
      send_error(res, 413, "ledger sync request body exceeds 16 MiB limit");
      return;
    }
    try {
      (void)parse_strict_http_json(req.body);
      std::lock_guard<std::mutex> op_lk(pack_op_mu_);
      std::lock_guard<std::mutex> pol_lk(policy_mu_);
      const ledger::VerifiedLedgerStatus st = verified_ledger_->load_snapshot_json(req.body, /*replace_all=*/true);
      user_ledger_backup_ = verified_ledger_->snapshot_entries();
      pack_state_.l2_owned_by_pack = false;
      pack_state_.l2_active = false;
      pack_state_.l2_entries = 0;
      pack_state_.l2_var_entries = 0;
      pack_state_.l2_fact_prose_entries = 0;
      pack_state_.l2_ngram_aliases = 0;
      send_json(res, 200, verified_ledger_status_json(st));
    } catch (const Json::exception& e) {
      send_error(res, 400, std::string("invalid JSON body: ") + e.what());
    } catch (const std::invalid_argument& e) {
      send_error(res, 400, e.what());
    } catch (const std::exception& e) {
      send_error(res, 500, e.what());
    }
    return;
  }
  if (is_ledger_query) {
    if (!is_loopback_peer(req.remote_addr)) {
      send_error(res, 403, "non-loopback requests are forbidden for POST /v1/ledger/query");
      return;
    }
    if (!is_allowed_pack_host_header(req, bound_host_)) {
      send_error(res, 403, "foreign Host header is forbidden for POST /v1/ledger/query");
      return;
    }
    if (req.has_header("Origin")) {
      send_error(res, 403, "cross-origin requests are forbidden for /v1/ledger/query");
      return;
    }
    if (normalized_media_type(req) != "application/json") {
      send_error(res, 415, "POST /v1/ledger/query requires Content-Type: application/json");
      return;
    }
    try {
      const Json body = parse_strict_http_json(req.body);
      if (!body.is_object()) {
        send_error(res, 400, "request body must be a JSON object");
        return;
      }
      const auto qit = body.find("query");
      if (qit == body.end() || !qit->is_string()) {
        send_error(res, 400, "'query' must be a string", "query");
        return;
      }
      const std::string ns = body.contains("namespace") && body["namespace"].is_string()
                                 ? body["namespace"].get<std::string>()
                                 : std::string{};
      const std::int64_t now_s =
          body.contains("now_epoch_s") && body["now_epoch_s"].is_number_integer()
              ? body["now_epoch_s"].get<std::int64_t>()
              : std::int64_t{0};
      const int max_hits =
          body.contains("max_hits") && body["max_hits"].is_number_integer() ? body["max_hits"].get<int>() : 0;
      const ledger::RecallQueryResult qres =
          verified_ledger_->query(qit->get_ref<const std::string&>(), ns, now_s, max_hits);
      Json resp = recall_query_result_json(qres);
      if (const auto lpit = body.find("logprobs"); lpit != body.end() && !lpit->is_null()) {
        if (!lpit->is_array()) {
          send_error(res, 400, "'logprobs' must be an array", "logprobs");
          return;
        }
        std::vector<ledger::LogprobTokenSample> samples;
        samples.reserve(lpit->size());
        for (const Json& item : *lpit) {
          if (!item.is_object()) {
            send_error(res, 400, "each item in 'logprobs' must be an object", "logprobs");
            return;
          }
          ledger::LogprobTokenSample s;
          s.logprob = item.value("logprob", -5.0);
          if (const auto tit = item.find("top_logprobs"); tit != item.end() && tit->is_array()) {
            for (const Json& t : *tit) {
              if (t.is_object() && t.contains("logprob") && t["logprob"].is_number()) {
                s.top_logprobs.push_back(t["logprob"].get<double>());
              } else if (t.is_number()) {
                s.top_logprobs.push_back(t.get<double>());
              }
            }
          }
          samples.push_back(std::move(s));
        }
        const double threshold =
            body.contains("threshold") && body["threshold"].is_number() ? body["threshold"].get<double>() : 0.45;
        const ledger::MissGateDecision gate = ledger::evaluate_miss_gate_1x(
            samples, threshold, /*has_exact_key=*/!qres.hits.empty(), /*expired_ttl=*/qres.expired_skipped > 0);
        resp["miss_gate_1x"] = miss_gate_decision_json(gate);
      }
      send_json(res, 200, resp);
    } catch (const Json::exception& e) {
      send_error(res, 400, std::string("invalid JSON body: ") + e.what());
    } catch (const std::invalid_argument& e) {
      send_error(res, 400, e.what());
    } catch (const std::exception& e) {
      send_error(res, 500, e.what());
    }
    return;
  }
  if (is_ple_overlay) {
    if (!is_loopback_peer(req.remote_addr)) {
      send_error(res, 403, "non-loopback requests are forbidden for POST /v1/ple-overlay");
      return;
    }
    if (!is_allowed_pack_host_header(req, bound_host_)) {
      send_error(res, 403, "foreign Host header is forbidden for POST /v1/ple-overlay");
      return;
    }
    if (req.has_header("Origin")) {
      send_error(res, 403, "cross-origin requests are forbidden for /v1/ple-overlay");
      return;
    }
    if (!supports_ple_overlay_) {
      send_error(res, 400, "ple_overlay is not supported by this model backend");
      return;
    }
    const std::string media_type = normalized_media_type(req);
    const bool is_json_ct = (media_type == "application/json");
    const bool is_bin_ct = (media_type == "application/octet-stream");
    if (!is_json_ct && !is_bin_ct) {
      send_error(res, 415, "POST /v1/ple-overlay requires Content-Type: application/json or application/octet-stream");
      return;
    }
    if (req.body.size() > kMaxPleOverlayHttpBodyBytes) {
      send_error(res, 413, "ple_overlay request body exceeds 64 MiB limit");
      return;
    }
    try {
      if (is_bin_ct) {
        const auto bytes = std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(req.body.data()),
                                                         req.body.size());
        const model::PleOverlayStatus st = generator_.install_ple_overlay_binary(bytes);
        send_json(res, 200, ple_overlay_status_json(st));
        return;
      }
      Json body = parse_strict_http_json(req.body);
      if (!body.is_object()) {
        send_error(res, 400, "request body must be a JSON object");
        return;
      }
      if (body.contains("path")) {
        send_error(res, 400,
                   "ple_overlay: 'path' is forbidden over HTTP; use startup --ple-overlay or POST application/octet-stream");
        return;
      }
      if (body.contains("save_path")) {
        send_error(res, 400, "ple_overlay: 'save_path' is forbidden over HTTP; use GET /v1/ple-overlay/export");
        return;
      }
      bool modified_body = false;
      if (auto eit = body.find("edits"); eit != body.end() && eit->is_array()) {
        for (Json& ed : *eit) {
          if (!ed.is_object()) continue;
          auto resolve_text = [&](const char* text_key, const char* tok_key) {
            auto tit = ed.find(text_key);
            if (tit == ed.end()) return;
            if (ed.contains(tok_key)) {
              throw std::invalid_argument(std::string("edit cannot specify both '") + text_key + "' and '" + tok_key +
                                          "'");
            }
            if (!tit->is_string() || tit->get_ref<const std::string&>().empty()) {
              throw std::invalid_argument(std::string("'") + text_key + "' must be a non-empty string");
            }
            const std::vector<int32_t> ids = fmt_.tokenizer().encode(tit->get_ref<const std::string&>(), false);
            if (ids.size() < 2u) {
              throw std::invalid_argument(std::string("'") + text_key +
                                          "' must tokenize to at least 2 tokens for n-gram PLE patching");
            }
            ed[tok_key] = ids;
            ed.erase(text_key);
            modified_body = true;
          };
          resolve_text("target_text", "target_tokens");
          resolve_text("donor_text", "donor_tokens");
        }
      }
      const model::PleOverlayStatus st =
          modified_body ? generator_.install_ple_overlay_json(body.dump())
                        : generator_.install_ple_overlay_json(req.body);
      send_json(res, 200, ple_overlay_status_json(st));
    } catch (const Json::exception& e) {
      send_error(res, 400, std::string("invalid JSON body: ") + e.what());
    } catch (const std::invalid_argument& e) {
      send_error(res, 400, e.what());
    } catch (const std::out_of_range& e) {
      send_error(res, 400, e.what());
    } catch (const std::exception& e) {
      send_error(res, 500, e.what());
    }
    return;
  }
  if (is_embeddings) {
    if (req.has_header("Origin")) {
      send_error(res, 403, "cross-origin requests are forbidden for /v1/embeddings");
      return;
    }
    if (normalized_media_type(req) != "application/json") {
      send_error(res, 415, "POST /v1/embeddings requires Content-Type: application/json");
      return;
    }
    if (!supports_embeddings_) {
      send_error(res, 400, "embeddings are not supported by this model backend");
      return;
    }
    ParsedEmbeddingRequest emb_req;
    try {
      Json body;
      try {
        body = parse_strict_http_json(req.body);
      } catch (const std::invalid_argument& e) {
        send_error(res, 400, e.what());
        return;
      } catch (const Json::exception& e) {
        send_error(res, 400, std::string("invalid JSON body: ") + e.what());
        return;
      }
      if (!body.is_object()) throw BadRequest("request body must be a JSON object");
      EmbeddingParseOptions popts;
      popts.max_model_len = dense_max_model_len_;
      popts.embedding_dim = embedding_dim_;
      popts.tap_embedding_dim = tap_embedding_dim_;
      popts.num_tap_layers = num_tap_layers_;
      popts.has_platos_key = has_platos_key_;
      popts.loaded_platos_key = platos_key_.get();
      popts.supports_images = image_options_.enabled;
      popts.supports_audio = supports_audio_;
      popts.image_limits = image_options_.limits;
      popts.max_images = image_options_.max_images;
      popts.max_total_tokens = image_options_.max_total_tokens;
      popts.matryoshka_dims = matryoshka_dims_;
      popts.prompt_prefixes = embedding_prompt_prefixes_;
      emb_req = parse_embedding_request(body, fmt_, popts);
    } catch (const BadRequest& e) {
      send_error(res, e.status, e.what(), e.param);
      return;
    } catch (const text::ChatError& e) {
      send_error(res, 400, e.what(), e.param);
      return;
    }
    complete_embedding(req, res, std::move(emb_req));
    return;
  }
  if (is_encoder_only_) {
    fail_post(400, "model '" + model_id_ + "' is an embeddings-only encoder; use POST /v1/embeddings", "model");
    return;
  }
  if (req.has_header("X-Ingine-Expected-Loop-Passes")) {
    const std::string raw_lp = req.get_header_value("X-Ingine-Expected-Loop-Passes");
    int expected_lp = 0;
    bool valid_lp = !raw_lp.empty();
    for (char c : raw_lp) {
      if (c < '0' || c > '9') {
        valid_lp = false;
        break;
      }
      expected_lp = expected_lp * 10 + (c - '0');
      if (expected_lp > 8) {
        valid_lp = false;
        break;
      }
    }
    if (!valid_lp || expected_lp < 1 || expected_lp > 8) {
      res.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
      res.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
      fail_post(400, "invalid X-Ingine-Expected-Loop-Passes header: expected integer in 1..8",
                "X-Ingine-Expected-Loop-Passes");
      return;
    }
    if (expected_lp != loop_passes_) {
      res.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
      res.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
      fail_post(409,
                "worker loop_passes mismatch: expected=" + std::to_string(expected_lp) +
                    ", server=" + std::to_string(loop_passes_),
                "X-Ingine-Expected-Loop-Passes");
      return;
    }
  }
  if (req.has_header("Origin") && !is_same_origin_chat_request(req)) {
    fail_post(403, "cross-origin requests are forbidden");
    return;
  }
  if (!is_compatible_chat_media_type(req)) {
    fail_post(415, "request requires Content-Type: application/json");
    return;
  }
  ChatRequest request;
  Json parsed_body;
  Json lfg_forward_body;
  TandemPolicy effective_tandem_policy = tandem_.policy;
  bool effective_lfg_bestfit = false;
  bool explicit_lfg_toggle_off = false;
  try {
    try {
      parsed_body = parse_strict_http_json(req.body);
      // Reject duplicate JSON keys (including Unicode-escaped keys) whenever lfg_bestfit is present
      // so nogood or toggle smuggling via duplicate keys cannot bypass fail-closed validation.
      if (parsed_body.is_object() && parsed_body.contains("lfg_bestfit")) {
        parsed_body = parse_strict_http_json(req.body, kMaxStrictJsonDepth, /*reject_duplicate_keys=*/true);
      }
    } catch (const std::invalid_argument& e) {
      fail_post(400, e.what());
      return;
    } catch (const Json::exception& e) {
      fail_post(400, std::string("invalid JSON body: ") + e.what());
      return;
    }
    if (!parsed_body.is_object()) throw BadRequest("request body must be a JSON object");

    // Enforce strict iterative O(n) depth<=64 + finite-float validation on nested stringified
    // tool_calls[].function.arguments and legacy function_call.arguments over HTTP (0 HTTP 500s).
    if (const auto mit = parsed_body.find("messages"); mit != parsed_body.end() && mit->is_array()) {
      for (const Json& msg : *mit) {
        if (!msg.is_object()) continue;
        if (const auto tcit = msg.find("tool_calls"); tcit != msg.end() && tcit->is_array()) {
          for (const Json& tc : *tcit) {
            if (!tc.is_object()) continue;
            const auto fit = tc.find("function");
            if (fit == tc.end() || !fit->is_object()) continue;
            const auto ait = fit->find("arguments");
            if (ait == fit->end() || !ait->is_string()) continue;
            const std::string& raw_args = ait->get_ref<const std::string&>();
            if (raw_args.empty()) continue;
            try {
              (void)parse_strict_http_json(raw_args, kMaxStrictJsonDepth, /*reject_duplicate_keys=*/false);
            } catch (const std::invalid_argument& e) {
              throw BadRequest(std::string("invalid tool_calls[].function.arguments JSON: ") + e.what(), "messages");
            } catch (const Json::exception& e) {
              throw BadRequest(std::string("invalid tool_calls[].function.arguments JSON: ") + e.what(), "messages");
            }
          }
        }
        if (const auto fcit = msg.find("function_call"); fcit != msg.end() && fcit->is_object()) {
          if (const auto ait = fcit->find("arguments"); ait != fcit->end() && ait->is_string()) {
            const std::string& raw_args = ait->get_ref<const std::string&>();
            if (!raw_args.empty()) {
              try {
                (void)parse_strict_http_json(raw_args, kMaxStrictJsonDepth, /*reject_duplicate_keys=*/false);
              } catch (const std::invalid_argument& e) {
                throw BadRequest(std::string("invalid function_call.arguments JSON: ") + e.what(), "messages");
              } catch (const Json::exception& e) {
                throw BadRequest(std::string("invalid function_call.arguments JSON: ") + e.what(), "messages");
              }
            }
          }
        }
      }
    }

    // Resolve and validate LFG-v1.0-BestFit toggle, Brine Pool nogood rejection, and header syntax
    // BEFORE auto-scale forwarding so remote tiers can never bypass nogood blocks, stream=true checks,
    // or server-default LFG verification.
    std::optional<LfgBestFitRequestConfig> early_lfg_req;
    std::optional<bool> hdr_lfg_toggle;
    if (!is_anthropic_count) {
      early_lfg_req = parse_lfg_bestfit_request(parsed_body);
      if (req.has_header("X-Ingine-Lfg-Bestfit")) {
        const std::string raw_lfg = req.get_header_value("X-Ingine-Lfg-Bestfit");
        if (!raw_lfg.empty()) {
          try {
            hdr_lfg_toggle = parse_lfg_toggle_header(raw_lfg);
          } catch (const std::invalid_argument& e) {
            throw BadRequest(e.what(), "X-Ingine-Lfg-Bestfit");
          }
        }
      }
      if (early_lfg_req.has_value()) {
        effective_lfg_bestfit = early_lfg_req->enabled;
      } else if (hdr_lfg_toggle.has_value()) {
        effective_lfg_bestfit = *hdr_lfg_toggle;
      } else {
        effective_lfg_bestfit = is_openai && !tandem_.enabled && lfg_bestfit_.enabled;
      }
      explicit_lfg_toggle_off =
          !effective_lfg_bestfit && (lfg_bestfit_.enabled || early_lfg_req.has_value() || hdr_lfg_toggle.has_value());
      if (effective_lfg_bestfit) {
        if (!is_openai) {
          throw BadRequest("lfg_bestfit is supported on single-model POST /v1/chat/completions", "lfg_bestfit");
        }
        if (tandem_.enabled) {
          throw BadRequest("lfg_bestfit cannot be combined with --mode tandem-array", "lfg_bestfit");
        }
        if (early_lfg_req.has_value() && early_lfg_req->critic_threshold.has_value() &&
            lfg_bestfit_.escalate.configured() &&
            *early_lfg_req->critic_threshold < lfg_bestfit_.critic_threshold) {
          throw BadRequest(
              "lfg_bestfit.critic_threshold cannot be lowered below the server floor when escalation is configured",
              "lfg_bestfit.critic_threshold");
        }
        if (parsed_body.contains("stream") && parsed_body["stream"].is_boolean() &&
            parsed_body["stream"].get<bool>()) {
          throw BadRequest(
              "lfg_bestfit requires stream=false so unverified candidate tokens are never streamed "
              "(pass lfg_bestfit=false or X-Ingine-Lfg-Bestfit: off for unverified streaming)",
              "stream");
        }
      }
    }

    // Resolve tri-state X-Ingine-Recall policy:
    //   JSON "recall_mode" > JSON "policy.verified_ledger" > header "X-Ingine-Recall"
    //   > header "X-Ingine-Verified-Ledger" > /v1/policy "verified_ledger" > CLI default > auto.
    // "off"/"force_off" is a strict 0-diff bypass; "on"/"force_on" fails closed HTTP 400 without a loaded ledger.
    auto policy_mode_to_recall = [](model::PolicyMode m) -> ledger::RecallMode {
      switch (m) {
        case model::PolicyMode::ForceOn: return ledger::RecallMode::On;
        case model::PolicyMode::ForceOff: return ledger::RecallMode::Off;
        case model::PolicyMode::Auto: return ledger::RecallMode::Auto;
      }
      return ledger::RecallMode::Auto;
    };
    ledger::RecallRequestOutcome recall_outcome;
    recall_outcome.effective_mode = verified_ledger_ ? verified_ledger_->default_mode() : ledger::RecallMode::Auto;
    recall_outcome.mode_source = "auto";
    {
      std::optional<model::PolicyMode> rt_vl;
      {
        std::lock_guard<std::mutex> lk(policy_mu_);
        rt_vl = runtime_policy_overrides_.verified_ledger;
      }
      if (rt_vl.has_value()) {
        recall_outcome.effective_mode = policy_mode_to_recall(*rt_vl);
        recall_outcome.mode_source = "runtime_policy";
      }
    }
    if (req.has_header("X-Ingine-Verified-Ledger")) {
      const std::string raw_vl = req.get_header_value("X-Ingine-Verified-Ledger");
      if (!raw_vl.empty()) {
        try {
          recall_outcome.effective_mode = policy_mode_to_recall(model::parse_policy_mode(raw_vl));
          recall_outcome.mode_source = "human_override";
        } catch (const std::invalid_argument& e) {
          throw BadRequest(std::string("X-Ingine-Verified-Ledger: ") + e.what(), "X-Ingine-Verified-Ledger");
        }
      }
    }
    if (req.has_header("X-Ingine-Recall")) {
      const std::string raw_hdr = req.get_header_value("X-Ingine-Recall");
      const auto parsed_mode = ledger::parse_recall_mode(raw_hdr);
      if (!parsed_mode.has_value()) {
        throw BadRequest("invalid X-Ingine-Recall header '" + raw_hdr + "' (expected 'auto', 'on', or 'off')",
                         "X-Ingine-Recall");
      }
      recall_outcome.effective_mode = *parsed_mode;
      recall_outcome.mode_source = "human_override";
    }
    for (const char* pk : {"policy", "atlas_policy"}) {
      if (const auto pit = parsed_body.find(pk); pit != parsed_body.end() && pit->is_object()) {
        if (const auto vlit = pit->find("verified_ledger"); vlit != pit->end() && !vlit->is_null()) {
          if (vlit->is_boolean()) {
            recall_outcome.effective_mode = vlit->get<bool>() ? ledger::RecallMode::On : ledger::RecallMode::Off;
            recall_outcome.mode_source = "human_override";
          } else if (vlit->is_string()) {
            try {
              recall_outcome.effective_mode =
                  policy_mode_to_recall(model::parse_policy_mode(vlit->get_ref<const std::string&>()));
              recall_outcome.mode_source = "human_override";
            } catch (const std::invalid_argument& e) {
              throw BadRequest(std::string(pk) + ".verified_ledger: " + e.what(), pk);
            }
          }
        }
      }
    }
    if (const auto rmit = parsed_body.find("recall_mode"); rmit != parsed_body.end() && !rmit->is_null()) {
      if (!rmit->is_string()) {
        throw BadRequest("'recall_mode' must be a string ('auto', 'on', or 'off')", "recall_mode");
      }
      const auto parsed_mode = ledger::parse_recall_mode(rmit->get_ref<const std::string&>());
      if (!parsed_mode.has_value()) {
        throw BadRequest("invalid 'recall_mode' (expected 'auto', 'on', or 'off')", "recall_mode");
      }
      recall_outcome.effective_mode = *parsed_mode;
      recall_outcome.mode_source = "human_override";
    }

    Json recall_augmented_body;
    const Json* body_for_parse = &parsed_body;
    std::vector<std::pair<std::string, std::string>> recalled_ledger_vars;
    if (recall_outcome.effective_mode == ledger::RecallMode::Off) {
      if (verified_ledger_) verified_ledger_->record_bypass_off();
    } else if (recall_outcome.effective_mode == ledger::RecallMode::On &&
               (!verified_ledger_ || !verified_ledger_->is_loaded())) {
      throw BadRequest("X-Ingine-Recall: on requires a loaded Verified Ledger (--verified-ledger or POST /v1/ledger/sync)",
                       "X-Ingine-Recall");
    } else if (verified_ledger_ && verified_ledger_->is_loaded() && parsed_body.contains("messages") &&
               parsed_body["messages"].is_array()) {
      const std::string user_text = extract_latest_user_message_text(parsed_body["messages"]);
      if (!user_text.empty()) {
        const std::string recall_ns =
            (parsed_body.contains("recall_namespace") && parsed_body["recall_namespace"].is_string())
                ? parsed_body["recall_namespace"].get<std::string>()
                : (req.has_header("X-Ingine-Recall-Namespace") ? req.get_header_value("X-Ingine-Recall-Namespace")
                                                               : std::string{});
        const ledger::RecallQueryResult qres = verified_ledger_->query(user_text, recall_ns);
        recall_outcome.hits = static_cast<int>(qres.hits.size());
        recall_outcome.quarantined = qres.quarantined_candidates;
        for (const ledger::RecallHit& hit : qres.hits) {
          if (hit.entry.kind == ledger::LedgerEntryKind::Var) {
            recalled_ledger_vars.emplace_back(hit.entry.entity_key, hit.entry.canonical_value);
          }
        }
        if (!qres.hits.empty() && !qres.formatted_block.empty()) {
          recall_augmented_body = parsed_body;
          recall_augmented_body["messages"] =
              inject_recall_block_after_root_prefix(parsed_body["messages"], qres.formatted_block);
          body_for_parse = &recall_augmented_body;
          recall_outcome.injected = true;
          // Recall block was strictly appended AFTER any leading system/tools turns; record immediately
          // so auto-scale forwarding paths emit X-Ingine-Recall-Root-Preserved: true accurately.
          recall_outcome.root_prefix_preserved = true;
          verified_ledger_->record_root_prefix_preserved();
        }
      }
    }

    if (is_openai) {
      if (!auto_scale_.enabled) {
        // Strictly default-OFF privacy invariant: zero outbound HTTP calls ever.
        res.set_header("x-ingine-tier", to_string(auto_scale_.local_tier));
        res.set_header("x-ingine-route-reason", "auto_scale_disabled");
      } else if (effective_lfg_bestfit) {
        // Active LFG-v1.0-BestFit executes locally so monotonic verification, SNARK-Kill, and trace are never bypassed.
        res.set_header("x-ingine-tier", to_string(auto_scale_.local_tier));
        res.set_header("x-ingine-route-reason", "lfg_bestfit_local");
      } else if (req.has_header("X-Ingine-Auto-Scale-Hop")) {
        // Loop guard: an upstream auto-scale hop always executes locally.
        res.set_header("x-ingine-tier", to_string(auto_scale_.local_tier));
        res.set_header("x-ingine-route-reason", "local_upstream_hop");
      } else {
        // Evaluate 4-tier routing BEFORE local parse_request so prompts exceeding local max_model_len
        // can seamlessly escalate to desktop / home_server / dc.
        if (!parsed_body.contains("messages") || !parsed_body["messages"].is_array() ||
            parsed_body["messages"].empty()) {
          throw BadRequest("messages must be a non-empty array", "messages");
        }
        std::optional<std::string> hdr_tier;
        if (req.has_header("X-Ingine-Target-Tier")) hdr_tier = req.get_header_value("X-Ingine-Target-Tier");
        bool hdr_ledger = false;
        if (req.has_header("X-Ingine-Ledger-Escalate")) {
          const std::string v = req.get_header_value("X-Ingine-Ledger-Escalate");
          hdr_ledger = (v == "1" || v == "true" || v == "TRUE" || v == "yes");
        }
        // Measure exact tokenized prompt length via local ChatFormat so prompts that exceed local
        // max_model_len (even with low char count) escalate cleanly before local parse_request would 400.
        int actual_prompt_tokens = -1;
        try {
          const std::string probe_raw = recall_outcome.injected ? recall_augmented_body.dump() : req.body;
          const ChatRequest probe =
              parse_request(*body_for_parse, fmt_, std::numeric_limits<int>::max(), sampling_defaults_, image_options_,
                            probe_raw, /*allow_logit_masker=*/true);
          actual_prompt_tokens = static_cast<int>(probe.prompt_ids.size());
        } catch (const BadRequest&) {
        } catch (const text::ChatError&) {
        }
        const AutoScalePlan plan = classify_auto_scale_route(
            *body_for_parse, hdr_tier, hdr_ledger, auto_scale_, max_model_len_, actual_prompt_tokens);
        auto opt_hdr = [&](const char* name) -> std::optional<std::string> {
          if (req.has_header(name)) return req.get_header_value(name);
          return std::nullopt;
        };
        const AutoScaleBridgeContext bridge_ctx = resolve_auto_scale_bridge_context(
            *body_for_parse, opt_hdr("X-Ingine-Bridge-Mode"), opt_hdr("X-Ingine-Ledger-Context"),
            opt_hdr("X-Ingine-Heatmap-Context"), opt_hdr("X-Ingine-Lace-Steering"), auto_scale_);
        const std::vector<AutoScaleTier> chain = build_auto_scale_fallback_chain(plan.target_tier, auto_scale_);
        const bool want_stream =
            body_for_parse->contains("stream") && (*body_for_parse)["stream"].is_boolean() &&
            (*body_for_parse)["stream"].get<bool>();
        // Propagate explicit LFG opt-out (INT-001 R3 MIN #11) and LFG hop chain (R3 MIN #1) across auto-scale tiers.
        httplib::Headers extra_fwd_hdrs;
        if (explicit_lfg_toggle_off) {
          extra_fwd_hdrs.emplace("X-Ingine-Lfg-Bestfit", "off");
        }
        if (req.has_header("X-Ingine-Lfg-Bestfit-Hop")) {
          const std::string raw_hop = req.get_header_value("X-Ingine-Lfg-Bestfit-Hop");
          if (!raw_hop.empty()) extra_fwd_hdrs.emplace("X-Ingine-Lfg-Bestfit-Hop", raw_hop);
        }
        const httplib::Headers* extra_fwd_ptr = extra_fwd_hdrs.empty() ? nullptr : &extra_fwd_hdrs;

        std::string failures;
        for (AutoScaleTier candidate : chain) {
          if (candidate == auto_scale_.local_tier) break;
          const AutoScaleEndpoint* ep = auto_scale_.endpoint_for(candidate);
          if (!ep || !ep->configured()) continue;
          std::string eff_reason = plan.reason;
          if (!failures.empty()) eff_reason += ";fallback_after_" + failures;
          else if (candidate != plan.requested_tier) eff_reason += std::string(";routed_available_") + to_string(candidate);
          const AutoScaleForwardResult fwd = forward_chat_completion_to_tier(
              candidate, *ep, *body_for_parse, want_stream, eff_reason, plan.requested_tier, &bridge_ctx, &auto_scale_,
              res, extra_fwd_ptr);
          if (fwd.ok) {
            if (explicit_lfg_toggle_off) {
              {
                std::lock_guard<std::mutex> lk(policy_mu_);
                ++lfg_bestfit_stats_.toggle_off_bypasses_total;
              }
              res.set_header("X-Ingine-Lfg-Bestfit", "off");
            }
            set_recall_headers(res, recall_outcome);
            engine::server_log().info("auto-scale: routed turn to tier={} (requested={}, bridge={}, reason={})",
                                      to_string(candidate), to_string(plan.requested_tier), to_string(bridge_ctx.mode),
                                      eff_reason);
            return;
          }
          if (!failures.empty()) failures.push_back(',');
          failures += fwd.failure_reason;
          engine::server_log().warn("auto-scale: tier={} failed ({}); falling back",
                                    to_string(candidate), fwd.failure_reason);
        }
        if (auto_scale_.phone_uses_fast_talker && auto_scale_.fast_talker.configured() && failures.empty() &&
            plan.target_tier == auto_scale_.local_tier && auto_scale_fast_talker_eligible(*body_for_parse)) {
          const AutoScaleForwardResult ft = forward_chat_completion_to_fast_talker(
              auto_scale_.fast_talker, *body_for_parse, want_stream, plan.reason + ";phone_fast_talker_0.8b",
              plan.requested_tier, res, extra_fwd_ptr);
          if (ft.ok) {
            if (explicit_lfg_toggle_off) {
              {
                std::lock_guard<std::mutex> lk(policy_mu_);
                ++lfg_bestfit_stats_.toggle_off_bypasses_total;
              }
              res.set_header("X-Ingine-Lfg-Bestfit", "off");
            }
            set_recall_headers(res, recall_outcome);
            engine::server_log().info("auto-scale: routed simple turn to phone_fast_talker (reason={})", plan.reason);
            return;
          }
          failures += ft.failure_reason;
          engine::server_log().warn("auto-scale: phone_fast_talker failed ({}); falling back to local engine",
                                    ft.failure_reason);
        }
        std::string local_reason = plan.reason;
        if (!failures.empty()) local_reason += ";fallback_to_" + std::string(to_string(auto_scale_.local_tier)) + "_after_" + failures;
        else if (plan.requested_tier != auto_scale_.local_tier) {
          local_reason += ";no_remote_tier_configured_fallback_" + std::string(to_string(auto_scale_.local_tier));
        }
        res.set_header("x-ingine-tier", to_string(auto_scale_.local_tier));
        res.set_header("x-ingine-route-reason", local_reason);
        if (plan.requested_tier != auto_scale_.local_tier) {
          res.set_header("x-ingine-requested-tier", to_string(plan.requested_tier));
        }
      }
      if (tandem_.enabled) {
        std::optional<std::string> hdr_policy;
        if (req.has_header("X-Ingine-Tandem-Policy")) hdr_policy = req.get_header_value("X-Ingine-Tandem-Policy");
        effective_tandem_policy = resolve_tandem_policy(parsed_body, hdr_policy, tandem_.policy);
      }
      request = parse_request(*body_for_parse, fmt_, max_model_len_, sampling_defaults_, image_options_, req.body,
                              supports_logit_masker_);
      if (!request.sampling.ngram_draft_policy.has_value() && req.has_header("X-Ingine-Ngram-Draft")) {
        try {
          request.sampling.ngram_draft_policy =
              model::parse_ngram_draft_policy(req.get_header_value("X-Ingine-Ngram-Draft"));
        } catch (const std::invalid_argument& e) {
          throw BadRequest(e.what(), "X-Ingine-Ngram-Draft");
        }
      }
      if (request.sampling.logit_masker && !supports_logit_masker_) {
        throw BadRequest(
            "structured JSON response_format ('json_object'/'json_schema') is not supported by this model backend",
            "response_format");
      }
    } else {
      request = parse_anthropic_request(*body_for_parse, fmt_, max_model_len_, sampling_defaults_, image_options_,
                                        /*require_max_tokens=*/is_anthropic);
      if (is_anthropic) {
        request.qsa_widen = parse_qsa_widen_request(parsed_body);
        request.lfg_bestfit = std::move(early_lfg_req);
      }
    }
    request.recall_outcome = std::move(recall_outcome);
    request.recalled_ledger_vars = std::move(recalled_ledger_vars);
    if (is_anthropic_count) {
      res.set_header("X-Ingine-Kv-Mode", server_kv_mode_);
      res.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
      res.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
      send_json(res, 200, Json{{"input_tokens", int(request.prompt_ids.size())}});
      return;
    }
    if (effective_lfg_bestfit) {
      if (request.qsa_widen.has_value()) {
        throw BadRequest("lfg_bestfit cannot be combined with qsa_widen in the same request", "lfg_bestfit");
      }
      lfg_forward_body = *body_for_parse;
    }
    if (request.qsa_widen.has_value()) {
      if (!supports_qsa_widen_) {
        throw BadRequest("qsa_widen is not supported by this model backend", "qsa_widen");
      }
      if (request.stream) {
        throw BadRequest("qsa_widen requires stream=false so unverified candidate tokens are never streamed", "stream");
      }
    }
    resolve_request_policies(req, request);
    attach_dual_polarity_to_request(req, request);
    if (personas_) {
      try {
        request.sampling.persona = personas_->resolve(request.persona_name);
      } catch (const std::invalid_argument& e) {
        throw BadRequest(e.what(), "persona");
      }
    } else if (!request.persona_name.empty() && request.persona_name != "none") {
      throw BadRequest("unknown persona '" + request.persona_name + "' (no --persona-spec loaded)", "persona");
    }
  } catch (const BadRequest& e) {
    if (e.param.has_value() && e.param->rfind("lfg_bestfit.nogood.", 0) == 0) {
      std::lock_guard<std::mutex> lk(policy_mu_);
      ++lfg_bestfit_stats_.nogood_rejections_total;
    }
    res.set_header("X-Ingine-Kv-Mode", server_kv_mode_);
    fail_post(e.status, e.what(), e.param);
    return;
  } catch (const text::ChatError& e) {
    res.set_header("X-Ingine-Kv-Mode", server_kv_mode_);
    fail_post(400, e.what(), e.param);
    return;
  } catch (const Json::exception& e) {
    res.set_header("X-Ingine-Kv-Mode", server_kv_mode_);
    fail_post(400, std::string("invalid JSON body: ") + e.what());
    return;
  } catch (const std::invalid_argument& e) {
    res.set_header("X-Ingine-Kv-Mode", server_kv_mode_);
    fail_post(400, e.what());
    return;
  } catch (const std::runtime_error& e) {
    res.set_header("X-Ingine-Kv-Mode", server_kv_mode_);
    fail_post(500, e.what());
    return;
  }
  const model::ElasticKvAdmission kv_adm =
      generator_.check_kv_admission(int(request.prompt_ids.size()), request.max_new_tokens);
  res.set_header("X-Ingine-Kv-Mode", kv_adm.kv_mode);
  if (kv_adm.decision == model::ElasticKvDecision::Refuse) {
    engine::server_log().warn("elastic-kv refused upfront: {}", kv_adm.error);
    fail_post(400, kv_adm.error, "messages");
    return;
  }
  if (kv_adm.decision == model::ElasticKvDecision::AllowWarn && !kv_adm.warning.empty()) {
    engine::server_log().warn("{}", kv_adm.warning);
    res.set_header("X-Ingine-Kv-Warning", kv_adm.warning);
  }
  if (is_anthropic) {
    complete_anthropic(req, res, std::move(request), kv_adm);
  } else if (tandem_.enabled) {
    complete_tandem(req, res, std::move(parsed_body), std::move(request), effective_tandem_policy, kv_adm);
  } else if (effective_lfg_bestfit) {
    complete_lfg_bestfit(req, res, std::move(lfg_forward_body), std::move(request), kv_adm);
  } else {
    if (explicit_lfg_toggle_off) {
      {
        std::lock_guard<std::mutex> lk(policy_mu_);
        ++lfg_bestfit_stats_.toggle_off_bypasses_total;
      }
      res.set_header("X-Ingine-Lfg-Bestfit", "off");
    }
    complete(req, res, std::move(request), kv_adm);
  }
}

void ChatServer::complete(const httplib::Request& req, httplib::Response& res, ChatRequest request,
                          const model::ElasticKvAdmission& kv_adm) {
  std::string cache_namespace;
  bool bypass_prefix_cache = false;
  if (!cache_namespace_header_.empty()) {
    // Trusted reverse-proxy scope mode: require the configured header; fail closed if absent/empty.
    if (req.has_header(cache_namespace_header_)) {
      cache_namespace = req.get_header_value(cache_namespace_header_);
    }
    if (cache_namespace.empty()) bypass_prefix_cache = true;
  } else {
    // Single-trusted-scope server mode: fail closed for requests signaling caller/tenant isolation.
    const bool has_auth = (req.has_header("Authorization") && !req.get_header_value("Authorization").empty()) ||
                          (req.has_header("x-api-key") && !req.get_header_value("x-api-key").empty());
    if (request.has_isolation_hint || request.has_user_or_cache_key || has_auth) bypass_prefix_cache = true;
  }
  std::optional<engine::QsaWidenJobConfig> widen_job_cfg;
  if (request.qsa_widen.has_value()) {
    widen_job_cfg = make_qsa_widen_job_config(*request.qsa_widen, fmt_, request.prefill_ids, request.stop,
                                              request.forbid_thinking);
  }
  auto job = std::make_shared<engine::Job>(request.prompt_ids, request.max_new_tokens, request.sampling,
                                           std::move(request.images), request.root_prefix_tokens,
                                           std::move(cache_namespace), bypass_prefix_cache,
                                           request.pre_think_prefix_tokens, std::move(widen_job_cfg));
  if (!scheduler_.submit(job)) {
    res.set_header("Retry-After", "1");
    send_error(res, 503, "server busy: request queue is full");
    return;
  }
  text::StreamParser parser = fmt_.parser(request.prefill_ids, request.stop, {}, request.forbid_thinking);
  configure_parser_loop_guard(parser, request);
  auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), std::move(request));
  live_begin(x->job->id, int(x->job->prompt_ids.size()), x->req.max_new_tokens);

  if (!x->req.stream) {
    auto live_guard = std::shared_ptr<void>(static_cast<void*>(nullptr), [this, x](void*) {
      live_end(x->job->id, x->parser.num_tokens());
    });
    try {
      pump(*x, [&req] { return req.is_connection_closed(); },
           [this, x](std::vector<text::Delta>&) {
             live_update(x->job->id, x->parser.num_tokens(), x->t_first.has_value());
           });
    } catch (const ClientDisconnected&) {
      scheduler_.withdraw(x->job);
      log_disconnected(*x);
      res.set_header("Connection", "close");
      send_error(res, 500, "client disconnected");
      return;
    }
    x->prefill_stats = x->job->wait_final_stats();
    if (x->prefill_stats) record_dual_polarity_request_stats(x->prefill_stats->ngram_draft);
    record_loop_stats(x->req.sampling.loop_guard, x->parser.num_tokens(), x->parser.loop_witness(),
                      x->job->loop_events(), x->job->loop_bans_applied(), x->job->loop_rollbacks_applied(),
                      x->parser.tool_loop_hits());
    log_done(*x, kv_cache_mode_);
    if (x->failure) {
      send_error(res, 500, *x->failure);
      return;
    }
    const text::Completion result = x->parser.result();
    Json message{{"role", "assistant"},
                 {"content", !result.content.empty() || result.tool_calls.empty() ? Json(result.content) : Json()},
                 {"reasoning_content", result.reasoning_content.empty() ? Json() : Json(result.reasoning_content)},
                 {"refusal", nullptr}};
    if (!result.tool_calls.empty()) {
      Json calls = Json::array();
      for (const text::ToolCall& tc : result.tool_calls) {
        calls.push_back(Json{{"id", tc.id},
                             {"type", "function"},
                             {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
      }
      message["tool_calls"] = std::move(calls);
    }
    Json choice_logprobs = nullptr;
    if (x->req.sampling.logprobs) {
      choice_logprobs = logprobs_json(x->collected_logprobs, fmt_.tokenizer());
    }
    Json resp{{"id", x->job->id},
              {"object", "chat.completion"},
              {"created", x->created},
              {"model", model_id_},
              {"kv_mode", kv_adm.kv_mode},
              {"kv_cache_mode", model::to_string(kv_cache_mode_)},
              {"loop_passes", loop_passes_},
              {"system_fingerprint", nullptr},
              {"choices", Json::array({Json{{"index", 0},
                                            {"message", std::move(message)},
                                            {"logprobs", std::move(choice_logprobs)},
                                            {"finish_reason", result.finish_reason ? Json(*result.finish_reason)
                                                                                   : Json()}}})},
              {"usage", usage(*x)}};
    if (!kv_adm.warning.empty()) resp["kv_warning"] = kv_adm.warning;
    if (x->req.sampling.persona) resp["persona_metadata"] = persona_meta_json(*x->req.sampling.persona);
    if (result.loop_witness.has_value()) resp["atlas_loop_event"] = loop_witness_json(*result.loop_witness);
    if (const auto wtr = x->job->qsa_widen_trace(); wtr.has_value()) {
      resp["qsa_widen_trace"] = qsa_widen_trace_json(*wtr);
      set_qsa_widen_headers(res, *wtr);
    }
    if (x->req.return_first_logits_b64 && x->prefill_stats && !x->prefill_stats->first_step_logits.empty()) {
      const auto& fl = x->prefill_stats->first_step_logits;
      resp["first_step_logits_dim"] = fl.size();
      resp["first_step_logits_f32_b64"] = encode_embedding_base64(fl);
      resp["first_step_logits_sha256"] = persona::sha256_hex(fl.data(), fl.size() * sizeof(float));
    }
    const model::NgramDraftPolicy eff_nd = x->req.sampling.ngram_draft_policy.value_or(ngram_draft_policy_);
    res.set_header("X-Ingine-Kv-Mode", kv_adm.kv_mode);
    if (!kv_adm.warning.empty()) res.set_header("X-Ingine-Kv-Warning", kv_adm.warning);
    res.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
    res.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
    res.set_header("X-Ingine-LoopCD", model::to_string(loopcd_mode_));
    res.set_header("X-Ingine-Ngram-Draft", model::to_string(eff_nd));
    if (x->prefill_stats && x->prefill_stats->ngram_draft.queries > 0) {
      const auto& nd = x->prefill_stats->ngram_draft;
      res.set_header("X-Ingine-Ngram-Draft-Rounds", std::to_string(nd.verify_rounds));
      res.set_header("X-Ingine-Ngram-Draft-Accepted", std::to_string(nd.accepted_tokens));
      res.set_header("X-Ingine-Ngram-Draft-Proposed", std::to_string(nd.proposed_tokens));
      res.set_header("X-Ingine-Ngram-Voi-State", ingine::ngram::to_string(nd.voi_state));
      res.set_header("X-Ingine-Ngram-Cost-Guard-Triggers", std::to_string(nd.cost_guard_cooloff_triggers));
      res.set_header("X-Ingine-Ngram-Cost-Guard-Muted-Steps", std::to_string(nd.cost_guard_muted_steps));
      res.set_header("X-Ingine-Ngram-Verify-Ratio", fmt::format("{:.4f}", nd.ewma_verify_to_1tok_ratio));
      res.set_header("X-Ingine-Ngram-Voi-Net-Us", fmt::format("{:.2f}", nd.voi_net_us));
    }
    if (x->prefill_stats &&
        (x->prefill_stats->ngram_draft.dual_polarity_lookups > 0 ||
         x->prefill_stats->ngram_draft.tombstone_hits > 0 ||
         x->prefill_stats->ngram_draft.tombstone_tokens_masked > 0 ||
         !x->req.dual_polarity_state_id.empty())) {
      const auto& nd = x->prefill_stats->ngram_draft;
      res.set_header("X-Ingine-Dual-Polarity-State-Hash", format_u64_hex(x->req.sampling.dual_polarity_state_hash));
      res.set_header("X-Ingine-Dual-Polarity-Positive-Hits", std::to_string(nd.positive_corpus_hits));
      res.set_header("X-Ingine-Dual-Polarity-Tombstone-Hits", std::to_string(nd.tombstone_hits));
      res.set_header("X-Ingine-Dual-Polarity-Tokens-Masked", std::to_string(nd.tombstone_tokens_masked));
      res.set_header("X-Ingine-Dual-Polarity-Steps-Saved", std::to_string(nd.single_pass_verify_steps_saved));
      res.set_header("X-Ingine-Dual-Polarity-Prefix-Invalidations", "0");
    }
    set_recall_headers(res, x->req.recall_outcome);
    set_policy_headers(res, x->req, x->job->loop_events() + x->parser.tool_loop_hits());
    send_json(res, 200, resp);
    return;
  }

  const model::NgramDraftPolicy eff_nd_stream = x->req.sampling.ngram_draft_policy.value_or(ngram_draft_policy_);
  auto state = std::make_shared<StreamState>(std::move(x));
  res.set_header("Cache-Control", "no-cache");
  res.set_header("X-Ingine-Kv-Mode", kv_adm.kv_mode);
  if (!kv_adm.warning.empty()) res.set_header("X-Ingine-Kv-Warning", kv_adm.warning);
  res.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
  res.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
  res.set_header("X-Ingine-LoopCD", model::to_string(loopcd_mode_));
  res.set_header("X-Ingine-Ngram-Draft", model::to_string(eff_nd_stream));
  set_recall_headers(res, state->x->req.recall_outcome);
  set_policy_headers(res, state->x->req, 0);
  res.set_chunked_content_provider(
      "text/event-stream",
      [this, state](size_t, httplib::DataSink& sink) -> bool {
        if (state->started.exchange(true, std::memory_order_acq_rel)) {
          sink.done();
          return true;
        }
        Exchange& x = *state->x;
        SseTransport transport(sink, state->cancelled);
        try {
          transport.write(sse(dump(chunk(x, model_id_, Json{{"role", "assistant"}, {"content", ""}}, std::nullopt))));
          pump(x, [&] { return transport.poll(); },
               [&](std::vector<text::Delta>& deltas) {
                 const auto merged = text::merge_deltas(deltas);
                 for (std::size_t mi = 0; mi < merged.size(); ++mi) {
                   Json lp_chunk = nullptr;
                   if (mi == 0 && x.req.sampling.logprobs && !x.pending_stream_logprobs.empty()) {
                     lp_chunk = logprobs_json(x.pending_stream_logprobs, fmt_.tokenizer());
                     x.pending_stream_logprobs.clear();
                   }
                   transport.write(sse(dump(chunk(x, model_id_, delta_json(merged[mi]), std::nullopt, std::move(lp_chunk)))));
                 }
                 live_update(x.job->id, x.parser.num_tokens(), x.t_first.has_value());
               });
        } catch (const ClientDisconnected&) {
          scheduler_.withdraw(x.job);
          log_disconnected(x);
          return false;
        }
        x.prefill_stats = x.job->wait_final_stats();
        if (x.prefill_stats) record_dual_polarity_request_stats(x.prefill_stats->ngram_draft);
        record_loop_stats(x.req.sampling.loop_guard, x.parser.num_tokens(), x.parser.loop_witness(),
                          x.job->loop_events(), x.job->loop_bans_applied(), x.job->loop_rollbacks_applied(),
                          x.parser.tool_loop_hits());
        log_done(x, kv_cache_mode_);
        try {
          if (x.failure) {
            transport.write(sse(dump(error_body(500, *x.failure))));
          } else {
            Json final_lp = nullptr;
            if (x.req.sampling.logprobs && !x.pending_stream_logprobs.empty()) {
              final_lp = logprobs_json(x.pending_stream_logprobs, fmt_.tokenizer());
              x.pending_stream_logprobs.clear();
            }
            transport.write(
                sse(dump(chunk(x, model_id_, Json::object(), x.parser.finish_reason(), std::move(final_lp)))));
            if (x.req.include_usage) {
              transport.write(sse(dump(Json{{"id", x.job->id},
                                            {"object", "chat.completion.chunk"},
                                            {"created", x.created},
                                            {"model", model_id_},
                                            {"system_fingerprint", nullptr},
                                            {"choices", Json::array()},
                                            {"usage", usage(x)}})));
            }
          }
          transport.write(sse("[DONE]"));
        } catch (const ClientDisconnected&) {
          return false;
        }
        sink.done();
        return true;
      },
      [this, state](bool success) {
        // The client left before or while streaming: the job must not keep (or start) generating.
        live_end(state->x->job->id, state->x->parser.num_tokens());
        if (!success || !state->started.load(std::memory_order_acquire)) scheduler_.withdraw(state->x->job);
      });
}

void ChatServer::complete_lfg_bestfit(const httplib::Request& req, httplib::Response& res, Json forward_body,
                                      ChatRequest request, const model::ElasticKvAdmission& kv_adm) {
  // Enforce separate RMSNorm/overlay slot isolation fail-closed.
  const bool overlay_slot_isolated = !supports_ple_overlay_ || (generator_.ple_overlay_status().base_ple_edits == 0u);
  if (!overlay_slot_isolated) {
    send_error(res, 500, "lfg_bestfit: base weights modified; separate RMSNorm/overlay slot isolation violated");
    return;
  }

  // Enforce Verified Ledger SHA-256 hash-chain integrity fail-closed before serving verified output.
  bool ledger_loaded = false;
  bool ledger_chain_ok = false;
  if (verified_ledger_ && verified_ledger_->is_loaded()) {
    ledger_loaded = true;
    ledger_chain_ok = verified_ledger_->verify_integrity();
    if (!ledger_chain_ok) {
      send_error(res, 500, "lfg_bestfit: Verified Ledger hash-chain integrity check failed (tamper detected)");
      return;
    }
  }

  const LfgBestFitRequestConfig req_cfg = request.lfg_bestfit.value_or(LfgBestFitRequestConfig{});
  const int eff_max_retries = req_cfg.max_retries.value_or(lfg_bestfit_.max_retries);
  const bool eff_snark_kill = req_cfg.snark_kill.value_or(lfg_bestfit_.snark_kill);
  const LfgSparsePokeMode eff_poke = req_cfg.sparse_poke.value_or(lfg_bestfit_.sparse_poke);
  const LfgVerifierMode eff_verifier = req_cfg.verifier_mode;
  const std::string eff_expected = req_cfg.expected;
  const double eff_critic_threshold = req_cfg.critic_threshold.value_or(lfg_bestfit_.critic_threshold);

  std::string cache_namespace;
  bool bypass_prefix_cache = false;
  if (!cache_namespace_header_.empty()) {
    if (req.has_header(cache_namespace_header_)) {
      cache_namespace = req.get_header_value(cache_namespace_header_);
    }
    if (cache_namespace.empty()) bypass_prefix_cache = true;
  } else {
    const bool has_auth = (req.has_header("Authorization") && !req.get_header_value("Authorization").empty()) ||
                          (req.has_header("x-api-key") && !req.get_header_value("x-api-key").empty());
    if (request.has_isolation_hint || request.has_user_or_cache_key || has_auth) bypass_prefix_cache = true;
  }

  struct LocalCandidatePayload {
    std::string job_id;
    int64_t created = 0;
    text::Completion completion;
    std::optional<model::GenerateStats> prefill_stats;
    std::vector<model::TokenLogprob> collected_logprobs;
    Json usage_json;
    int loop_events_total = 0;
    model::Sampling sampling_used;
    bool capture_first_logits = false;
  };

  MonotonicCandidateSelector selector;
  std::optional<LocalCandidatePayload> best_local;
  std::optional<LfgEscalateResult> best_escalate;
  std::optional<std::string> last_failure;
  int total_attempts_run = 0;
  int total_retries_run = 0;
  int total_prompt_tokens_all = 0;
  int total_completion_tokens_all = 0;

  for (int attempt = 0; attempt <= eff_max_retries; ++attempt) {
    if (attempt > 0 && req.is_connection_closed()) {
      res.set_header("Connection", "close");
      send_error(res, 500, "client disconnected");
      return;
    }

    ChatRequest attempt_req = request;
    std::string poke_label = "primary";
    if (attempt > 0) {
      LfgRetrySamplingPlan plan =
          prepare_lfg_retry_sampling(request.sampling, request.prompt_ids, attempt, eff_poke, eff_snark_kill);
      attempt_req.sampling = std::move(plan.sampling);
      poke_label = std::move(plan.poke_label);
      ++total_retries_run;
    }
    // Always build a fresh composite TokenMasker (JSON FSM + DualPolarityTokenMasker) per attempt
    // so retries never drop operator tombstones or inherit a stale suffix state from attempt 0.
    attempt_req.sampling.logit_masker = build_request_logit_masker(attempt_req);

    auto job = std::make_shared<engine::Job>(attempt_req.prompt_ids, attempt_req.max_new_tokens, attempt_req.sampling,
                                             attempt_req.images, attempt_req.root_prefix_tokens, cache_namespace,
                                             bypass_prefix_cache, attempt_req.pre_think_prefix_tokens);
    if (!scheduler_.submit(job)) {
      if (!selector.has_best()) {
        res.set_header("Retry-After", "1");
        send_error(res, 503, "server busy: request queue is full");
        return;
      }
      // Monotonic keep-best: retain incumbent candidate when queue is temporarily saturated on retry.
      break;
    }

    text::StreamParser parser =
        fmt_.parser(attempt_req.prefill_ids, attempt_req.stop, {}, attempt_req.forbid_thinking);
    configure_parser_loop_guard(parser, attempt_req);
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), std::move(attempt_req));
    live_begin(x->job->id, int(x->job->prompt_ids.size()), x->req.max_new_tokens);
    {
      auto live_guard = std::shared_ptr<void>(static_cast<void*>(nullptr), [this, x](void*) {
        live_end(x->job->id, x->parser.num_tokens());
      });
      try {
        pump(*x, [&req] { return req.is_connection_closed(); },
             [this, x](std::vector<text::Delta>&) {
               live_update(x->job->id, x->parser.num_tokens(), x->t_first.has_value());
             });
      } catch (const ClientDisconnected&) {
        scheduler_.withdraw(x->job);
        log_disconnected(*x);
        res.set_header("Connection", "close");
        send_error(res, 500, "client disconnected");
        return;
      }
    }

    x->prefill_stats = x->job->wait_final_stats();
    if (x->prefill_stats) record_dual_polarity_request_stats(x->prefill_stats->ngram_draft);
    record_loop_stats(x->req.sampling.loop_guard, x->parser.num_tokens(), x->parser.loop_witness(),
                      x->job->loop_events(), x->job->loop_bans_applied(), x->job->loop_rollbacks_applied(),
                      x->parser.tool_loop_hits());
    log_done(*x, kv_cache_mode_);
    ++total_attempts_run;
    total_prompt_tokens_all += int(x->job->prompt_ids.size());
    total_completion_tokens_all += x->parser.num_tokens();

    if (x->failure) {
      last_failure = *x->failure;
      continue;
    }

    text::Completion result = x->parser.result();
    const bool has_tools = !result.tool_calls.empty();
    const LfgVerifyOutcome ver =
        evaluate_lfg_verifier(eff_verifier, eff_expected, result.content, has_tools, request.recalled_ledger_vars);
    const bool stopped_by_loop = x->prefill_stats && x->prefill_stats->stopped_by_loop;
    const int stopping_tool_loop_hits =
        (x->req.sampling.loop_guard.action == model::LoopAction::TelemetryOnly) ? 0 : x->parser.tool_loop_hits();
    const LfgSnarkOutcome snark =
        eff_snark_kill
            ? evaluate_lfg_snark_kill(result.content, has_tools, result.finish_reason, stopped_by_loop,
                                      stopping_tool_loop_hits,
                                      /*check_call_markers=*/eff_verifier == LfgVerifierMode::CallEndCallBalanced)
            : LfgSnarkOutcome{true, "snark_disabled"};

    std::string hash_input = result.content;
    for (const text::ToolCall& tc : result.tool_calls) {
      hash_input.push_back('\0');
      hash_input.append(tc.name).append(":").append(tc.arguments);
    }

    LfgCandidateQuality q;
    q.attempt_index = attempt;
    q.source = "local";
    q.poke_label = poke_label;
    q.verifier_passed = ver.passed;
    q.snark_clean = snark.clean;
    q.truncated = result.finish_reason.has_value() && (*result.finish_reason == "length");
    q.completion_tokens = x->parser.num_tokens();
    q.output_sha256 = ingine::sha256_hex(ingine::sha256_bytes(hash_input.data(), hash_input.size()));
    q.verifier_reason = ver.reason;
    q.snark_reason = snark.reason;

    if (selector.consider(q, /*escalated_after_critic_flag=*/false)) {
      LocalCandidatePayload payload;
      payload.job_id = x->job->id;
      payload.created = x->created;
      payload.completion = std::move(result);
      payload.prefill_stats = std::move(x->prefill_stats);
      payload.collected_logprobs = std::move(x->collected_logprobs);
      payload.usage_json = usage(*x);
      payload.loop_events_total = x->job->loop_events() + x->parser.tool_loop_hits();
      payload.sampling_used = x->req.sampling;
      payload.capture_first_logits = x->req.return_first_logits_b64;
      best_local = std::move(payload);
    }

    if (selector.has_best() && selector.best().verifier_passed && selector.best().snark_clean &&
        !selector.best().truncated) {
      break;
    }
  }

  // Optional 1-token Atlas/LFG-Critic-4B silent-failure router & escalation (strictly outside all locks).
  // Multi-hop unspoofable cycle guard: incoming X-Ingine-Lfg-Bestfit-Hop is a comma-separated chain of server
  // random 32-hex hop tokens; this server halts escalation iff its own secret lfg_hop_token_ already appears
  // in the chain (stopping both A->A and A->B->...->A cycles while preventing external client spoofing).
  bool is_lfg_hop = false;
  std::string outbound_hop_hdr;
  {
    auto is_hex32 = [](std::string_view tok) noexcept {
      if (tok.size() != 32u) return false;
      for (char ch : tok) {
        const bool ok = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
        if (!ok) return false;
      }
      return true;
    };
    std::vector<std::string> valid_hops;
    if (req.has_header("X-Ingine-Lfg-Bestfit-Hop")) {
      const std::string raw_hop = req.get_header_value("X-Ingine-Lfg-Bestfit-Hop");
      std::size_t p = 0;
      while (p < raw_hop.size()) {
        std::size_t comma = raw_hop.find(',', p);
        if (comma == std::string::npos) comma = raw_hop.size();
        std::string_view tok = std::string_view(raw_hop).substr(p, comma - p);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
        if (tok == lfg_hop_token_) {
          is_lfg_hop = true;
          break;
        }
        if (is_hex32(tok)) {
          valid_hops.emplace_back(tok);
        }
        p = (comma < raw_hop.size()) ? (comma + 1u) : raw_hop.size();
      }
    }
    // INT-001 R3 MIN #1: halt escalation fail-closed when the hop chain reaches kLfgMaxHopChain (4)
    // instead of trimming earlier tokens (which allowed 5+-server cycles A->B->C->D->E->A to loop forever).
    if (!is_lfg_hop && valid_hops.size() >= kLfgMaxHopChain) {
      is_lfg_hop = true;
    }
    for (const std::string& ht : valid_hops) {
      outbound_hop_hdr.append(ht).push_back(',');
    }
    outbound_hop_hdr.append(lfg_hop_token_);
  }
  bool critic_called = false;
  bool critic_flagged = false;
  int critic_calls_run = 0;
  int critic_errors_run = 0;
  std::optional<LfgCriticResult> critic_res;
  bool escalation_attempted = false;
  bool escalation_committed = false;
  bool escalation_rejected_monotonic = false;
  std::string escalation_note = "not_needed";

  const std::string user_text =
      (forward_body.contains("messages") && forward_body["messages"].is_array())
          ? extract_latest_user_message_text(forward_body["messages"])
          : std::string{};

  if (!is_lfg_hop && selector.has_best() && best_local.has_value() && lfg_bestfit_.critic.configured() &&
      selector.best().verifier_passed && selector.best().snark_clean) {
    if (req.is_connection_closed()) {
      res.set_header("Connection", "close");
      send_error(res, 500, "client disconnected");
      return;
    }
    Json local_tool_calls = Json::array();
    for (const text::ToolCall& tc : best_local->completion.tool_calls) {
      local_tool_calls.push_back(Json{{"id", tc.id},
                                      {"type", "function"},
                                      {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
    }
    const std::string local_critic_candidate =
        format_lfg_candidate_for_critic(best_local->completion.content, local_tool_calls);
    critic_called = true;
    ++critic_calls_run;
    critic_res = call_lfg_critic_1tok(lfg_bestfit_.critic, user_text, local_critic_candidate,
                                      selector.best().verifier_reason, request.recalled_ledger_vars, outbound_hop_hdr);
    if (critic_res->ok) {
      selector.attach_incumbent_critic_score(critic_res->p_fail);
      if (critic_res->p_fail >= eff_critic_threshold) {
        critic_flagged = true;
      }
    } else {
      ++critic_errors_run;
    }
  }

  const bool need_escalate =
      !is_lfg_hop && lfg_bestfit_.escalate.configured() &&
      (!selector.has_best() || critic_flagged || !selector.best().verifier_passed || !selector.best().snark_clean);
  if (need_escalate) {
    if (req.is_connection_closed()) {
      res.set_header("Connection", "close");
      send_error(res, 500, "client disconnected");
      return;
    }
    escalation_attempted = true;
    LfgEscalateResult esc = call_lfg_escalate_completion(lfg_bestfit_.escalate, forward_body, outbound_hop_hdr);
    if (!esc.ok) {
      escalation_note = "fail_closed_kept_incumbent:" + esc.error;
    } else {
      const bool esc_has_tools = esc.tool_calls.is_array() && !esc.tool_calls.empty();
      // INT-001 R3 MIN #2: verify that any tool_calls returned by an escalation upstream were actually
      // declared in the caller's request.tools (never let unsolicited tool calls bypass response_format!).
      bool esc_tools_authorized = false;
      if (esc_has_tools && forward_body.contains("tools") && forward_body["tools"].is_array() &&
          !forward_body["tools"].empty()) {
        std::vector<std::string> allowed_tool_names;
        for (const Json& tdef : forward_body["tools"]) {
          if (!tdef.is_object()) continue;
          if (const auto fit = tdef.find("function"); fit != tdef.end() && fit->is_object()) {
            if (const auto nit = fit->find("name"); nit != fit->end() && nit->is_string()) {
              allowed_tool_names.push_back(nit->get<std::string>());
            }
          } else if (const auto nit = tdef.find("name"); nit != tdef.end() && nit->is_string()) {
            allowed_tool_names.push_back(nit->get<std::string>());
          }
        }
        esc_tools_authorized = !allowed_tool_names.empty();
        for (const Json& tc : esc.tool_calls) {
          if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object() ||
              !tc["function"].contains("name") || !tc["function"]["name"].is_string()) {
            esc_tools_authorized = false;
            break;
          }
          const std::string& nm = tc["function"]["name"].get_ref<const std::string&>();
          if (std::find(allowed_tool_names.begin(), allowed_tool_names.end(), nm) == allowed_tool_names.end()) {
            esc_tools_authorized = false;
            break;
          }
        }
      }
      const bool esc_unsolicited_tools = esc_has_tools && !esc_tools_authorized;
      const bool esc_schema_invalid =
          esc_unsolicited_tools ||
          ((request.json_format_spec.mode != text::JsonFormatMode::None) &&
           (!esc_tools_authorized || !esc.content.empty()) &&
           !validate_lfg_json_format(esc.content, request.json_format_spec));
      LfgVerifyOutcome esc_ver =
          esc_unsolicited_tools
              ? LfgVerifyOutcome{false, "fail_unsolicited_tool_calls"}
              : (esc_schema_invalid
                     ? LfgVerifyOutcome{false, "fail_response_format_schema"}
                     : evaluate_lfg_verifier(eff_verifier, eff_expected, esc.content, esc_has_tools,
                                             request.recalled_ledger_vars));
      const LfgSnarkOutcome esc_snark =
          eff_snark_kill
              ? evaluate_lfg_snark_kill(esc.content, esc_has_tools, esc.finish_reason, /*stopped_by_loop=*/false,
                                        /*tool_loop_hits=*/0,
                                        /*check_call_markers=*/eff_verifier == LfgVerifierMode::CallEndCallBalanced)
              : LfgSnarkOutcome{true, "snark_disabled"};

      std::string esc_hash_in = esc.content;
      if (esc_has_tools) {
        esc_hash_in.push_back('\0');
        esc_hash_in.append(dump(esc.tool_calls));
      }
      int esc_comp_tokens = 0;
      if (esc.usage.is_object() && esc.usage.contains("completion_tokens") &&
          esc.usage["completion_tokens"].is_number_integer()) {
        esc_comp_tokens = esc.usage["completion_tokens"].get<int>();
      }

      LfgCandidateQuality esc_q;
      esc_q.attempt_index = total_attempts_run;
      esc_q.source = "escalate";
      esc_q.poke_label = critic_flagged ? "critic_escalate" : "verifier_fail_escalate";
      esc_q.verifier_passed = esc_ver.passed;
      esc_q.snark_clean = esc_snark.clean;
      esc_q.truncated = esc.finish_reason.has_value() && (*esc.finish_reason == "length");
      esc_q.completion_tokens = esc_comp_tokens;
      esc_q.output_sha256 = ingine::sha256_hex(ingine::sha256_bytes(esc_hash_in.data(), esc_hash_in.size()));
      esc_q.verifier_reason = esc_ver.reason;
      esc_q.snark_reason = esc_snark.reason;
      ++total_attempts_run;

      if (esc_schema_invalid) {
        // Hard-reject escalations that violate request.json_format_spec before consider() so schema-invalid
        // prose can never outrank a truncated incumbent or commit when all local attempts errored.
        selector.record_rejected_candidate(esc_q, "rejected_invalid_response_format");
        escalation_rejected_monotonic = true;
        escalation_note = "rejected_invalid_response_format";
      } else {
        // Re-score escalated candidate with the 1-token critic when escalation was triggered by a critic flag;
        // MonotonicCandidateSelector commits ONLY if the re-scored p_fail is strictly lower than the incumbent's.
        if (critic_flagged && esc_ver.passed && esc_snark.clean && lfg_bestfit_.critic.configured()) {
          if (req.is_connection_closed()) {
            res.set_header("Connection", "close");
            send_error(res, 500, "client disconnected");
            return;
          }
          const std::string esc_critic_candidate = format_lfg_candidate_for_critic(esc.content, esc.tool_calls);
          const LfgCriticResult esc_critic = call_lfg_critic_1tok(
              lfg_bestfit_.critic, user_text, esc_critic_candidate, esc_ver.reason, request.recalled_ledger_vars,
              outbound_hop_hdr);
          ++critic_calls_run;
          if (esc_critic.ok) {
            esc_q.critic_p_fail = esc_critic.p_fail;
          } else {
            ++critic_errors_run;
          }
        }

        if (selector.consider(esc_q, /*escalated_after_critic_flag=*/critic_flagged)) {
          best_escalate = std::move(esc);
          escalation_committed = true;
          escalation_note = "committed_escalate";
        } else {
          escalation_rejected_monotonic = true;
          escalation_note = "rejected_monotonic_kept_incumbent";
        }
      }
    }
  } else if (critic_flagged && !lfg_bestfit_.escalate.configured()) {
    escalation_note = "critic_flagged_no_escalate_endpoint";
  }

  if (!selector.has_best() || (!best_local.has_value() && !best_escalate.has_value())) {
    {
      std::lock_guard<std::mutex> lk(policy_mu_);
      ++lfg_bestfit_stats_.requests_total;
      lfg_bestfit_stats_.attempts_total += static_cast<std::uint64_t>(total_attempts_run);
      lfg_bestfit_stats_.retries_total += static_cast<std::uint64_t>(total_retries_run);
      ++lfg_bestfit_stats_.verifier_failures_total;
      if (escalation_attempted) ++lfg_bestfit_stats_.escalations_attempted_total;
    }
    send_error(res, 500, last_failure.value_or("lfg_bestfit: all generation attempts failed"));
    return;
  }

  // Update aggregate telemetry under policy_mu_.
  {
    std::lock_guard<std::mutex> lk(policy_mu_);
    ++lfg_bestfit_stats_.requests_total;
    lfg_bestfit_stats_.attempts_total += static_cast<std::uint64_t>(total_attempts_run);
    lfg_bestfit_stats_.retries_total += static_cast<std::uint64_t>(total_retries_run);
    if (selector.best().verifier_passed) ++lfg_bestfit_stats_.verifier_passes_total;
    else ++lfg_bestfit_stats_.verifier_failures_total;
    lfg_bestfit_stats_.snark_kills_total += selector.snark_kills();
    lfg_bestfit_stats_.w_to_r_commits_total += selector.w_to_r_commits();
    lfg_bestfit_stats_.r_to_w_prevented_total += selector.r_to_w_prevented();
    lfg_bestfit_stats_.r_to_w_regressions_total += selector.r_to_w_regressions();
    lfg_bestfit_stats_.critic_calls_total += static_cast<std::uint64_t>(critic_calls_run);
    lfg_bestfit_stats_.critic_errors_total += static_cast<std::uint64_t>(critic_errors_run);
    if (critic_flagged) ++lfg_bestfit_stats_.critic_flags_total;
    if (escalation_attempted) ++lfg_bestfit_stats_.escalations_attempted_total;
    if (escalation_committed) ++lfg_bestfit_stats_.escalations_committed_total;
    if (escalation_rejected_monotonic) ++lfg_bestfit_stats_.escalations_rejected_monotonic_total;
  }

  // Assemble standard OpenAI chat.completion JSON from the monotonic winning candidate.
  Json resp;
  const bool use_escalate = (selector.best().source == "escalate" && best_escalate.has_value());
  if (use_escalate) {
    const LfgEscalateResult& esc = *best_escalate;
    const bool has_tools = esc.tool_calls.is_array() && !esc.tool_calls.empty();
    Json message{{"role", "assistant"},
                 {"content", !esc.content.empty() || !has_tools ? Json(esc.content) : Json()},
                 {"reasoning_content", esc.reasoning_content.empty() ? Json() : Json(esc.reasoning_content)},
                 {"refusal", nullptr}};
    if (has_tools) message["tool_calls"] = esc.tool_calls;
    Json esc_usage = esc.usage.is_object() && !esc.usage.empty()
                         ? esc.usage
                         : Json{{"prompt_tokens", int(request.prompt_ids.size())},
                                {"completion_tokens", selector.best().completion_tokens},
                                {"total_tokens", int(request.prompt_ids.size()) + selector.best().completion_tokens}};
    resp = Json{{"id", best_local ? best_local->job_id : std::string("chatcmpl-lfg-escalate")},
                {"object", "chat.completion"},
                {"created", best_local ? best_local->created : static_cast<int64_t>(std::time(nullptr))},
                {"model", esc.model.empty() ? model_id_ : esc.model},
                {"kv_mode", kv_adm.kv_mode},
                {"kv_cache_mode", model::to_string(kv_cache_mode_)},
                {"loop_passes", loop_passes_},
                {"system_fingerprint", nullptr},
                {"choices", Json::array({Json{{"index", 0},
                                              {"message", std::move(message)},
                                              {"logprobs", nullptr},
                                              {"finish_reason", esc.finish_reason ? Json(*esc.finish_reason) : Json()}}})},
                {"usage", std::move(esc_usage)}};
  } else {
    const LocalCandidatePayload& win = *best_local;
    const text::Completion& result = win.completion;
    Json message{{"role", "assistant"},
                 {"content", !result.content.empty() || result.tool_calls.empty() ? Json(result.content) : Json()},
                 {"reasoning_content", result.reasoning_content.empty() ? Json() : Json(result.reasoning_content)},
                 {"refusal", nullptr}};
    if (!result.tool_calls.empty()) {
      Json calls = Json::array();
      for (const text::ToolCall& tc : result.tool_calls) {
        calls.push_back(Json{{"id", tc.id},
                             {"type", "function"},
                             {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
      }
      message["tool_calls"] = std::move(calls);
    }
    Json choice_logprobs = nullptr;
    if (win.sampling_used.logprobs) {
      choice_logprobs = logprobs_json(win.collected_logprobs, fmt_.tokenizer());
    }
    resp = Json{{"id", win.job_id},
                {"object", "chat.completion"},
                {"created", win.created},
                {"model", model_id_},
                {"kv_mode", kv_adm.kv_mode},
                {"kv_cache_mode", model::to_string(kv_cache_mode_)},
                {"loop_passes", loop_passes_},
                {"system_fingerprint", nullptr},
                {"choices", Json::array({Json{{"index", 0},
                                              {"message", std::move(message)},
                                              {"logprobs", std::move(choice_logprobs)},
                                              {"finish_reason", result.finish_reason ? Json(*result.finish_reason) : Json()}}})},
                {"usage", win.usage_json}};
    if (win.sampling_used.persona) resp["persona_metadata"] = persona_meta_json(*win.sampling_used.persona);
    if (result.loop_witness.has_value()) resp["atlas_loop_event"] = loop_witness_json(*result.loop_witness);
    if (win.capture_first_logits && win.prefill_stats && !win.prefill_stats->first_step_logits.empty()) {
      const auto& fl = win.prefill_stats->first_step_logits;
      resp["first_step_logits_dim"] = fl.size();
      resp["first_step_logits_f32_b64"] = encode_embedding_base64(fl);
      resp["first_step_logits_sha256"] = persona::sha256_hex(fl.data(), fl.size() * sizeof(float));
    }
  }

  const bool separate_rmsnorm_isolated = lfg_bestfit_.require_separate_rmsnorm_slot && overlay_slot_isolated;
  if (!kv_adm.warning.empty()) resp["kv_warning"] = kv_adm.warning;
  Json trace_json = lfg_bestfit_trace_json(
      selector, eff_verifier, eff_poke, eff_snark_kill, critic_called, critic_flagged, critic_res, eff_critic_threshold,
      escalation_attempted, escalation_committed, escalation_note, ledger_loaded, ledger_chain_ok,
      request.recall_outcome.hits, overlay_slot_isolated, separate_rmsnorm_isolated);
  trace_json["total_local_prompt_tokens"] = total_prompt_tokens_all;
  trace_json["total_local_completion_tokens"] = total_completion_tokens_all;
  resp["lfg_bestfit_trace"] = std::move(trace_json);

  const model::NgramDraftPolicy eff_nd = request.sampling.ngram_draft_policy.value_or(ngram_draft_policy_);
  res.set_header("X-Ingine-Kv-Mode", kv_adm.kv_mode);
  if (!kv_adm.warning.empty()) res.set_header("X-Ingine-Kv-Warning", kv_adm.warning);
  res.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
  res.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
  res.set_header("X-Ingine-LoopCD", model::to_string(loopcd_mode_));
  res.set_header("X-Ingine-Ngram-Draft", model::to_string(eff_nd));
  if (!use_escalate && best_local.has_value()) {
    const LocalCandidatePayload& win = *best_local;
    if (win.prefill_stats && win.prefill_stats->ngram_draft.queries > 0) {
      const auto& nd = win.prefill_stats->ngram_draft;
      res.set_header("X-Ingine-Ngram-Draft-Rounds", std::to_string(nd.verify_rounds));
      res.set_header("X-Ingine-Ngram-Draft-Accepted", std::to_string(nd.accepted_tokens));
      res.set_header("X-Ingine-Ngram-Draft-Proposed", std::to_string(nd.proposed_tokens));
      res.set_header("X-Ingine-Ngram-Voi-State", ingine::ngram::to_string(nd.voi_state));
      res.set_header("X-Ingine-Ngram-Cost-Guard-Triggers", std::to_string(nd.cost_guard_cooloff_triggers));
      res.set_header("X-Ingine-Ngram-Cost-Guard-Muted-Steps", std::to_string(nd.cost_guard_muted_steps));
      res.set_header("X-Ingine-Ngram-Verify-Ratio", fmt::format("{:.4f}", nd.ewma_verify_to_1tok_ratio));
      res.set_header("X-Ingine-Ngram-Voi-Net-Us", fmt::format("{:.2f}", nd.voi_net_us));
    }
    if (win.prefill_stats &&
        (win.prefill_stats->ngram_draft.dual_polarity_lookups > 0 ||
         win.prefill_stats->ngram_draft.tombstone_hits > 0 ||
         win.prefill_stats->ngram_draft.tombstone_tokens_masked > 0 ||
         !request.dual_polarity_state_id.empty())) {
      const auto& nd = win.prefill_stats->ngram_draft;
      res.set_header("X-Ingine-Dual-Polarity-State-Hash", format_u64_hex(win.sampling_used.dual_polarity_state_hash));
      res.set_header("X-Ingine-Dual-Polarity-Positive-Hits", std::to_string(nd.positive_corpus_hits));
      res.set_header("X-Ingine-Dual-Polarity-Tombstone-Hits", std::to_string(nd.tombstone_hits));
      res.set_header("X-Ingine-Dual-Polarity-Tokens-Masked", std::to_string(nd.tombstone_tokens_masked));
      res.set_header("X-Ingine-Dual-Polarity-Steps-Saved", std::to_string(nd.single_pass_verify_steps_saved));
      res.set_header("X-Ingine-Dual-Polarity-Prefix-Invalidations", "0");
    }
  }
  res.set_header("X-Ingine-Lfg-Bestfit", "on");
  res.set_header("X-Ingine-Lfg-Bestfit-Version", std::string(kLfgBestFitVersion));
  res.set_header("X-Ingine-Lfg-Bestfit-Attempts", std::to_string(total_attempts_run));
  res.set_header("X-Ingine-Lfg-Bestfit-Selected", std::to_string(selector.selected_attempt()));
  res.set_header("X-Ingine-Lfg-Bestfit-Source", selector.best().source);
  res.set_header("X-Ingine-Lfg-Bestfit-Verified", selector.best().verifier_passed ? "true" : "false");
  res.set_header("X-Ingine-Lfg-Bestfit-R-To-W", std::to_string(selector.r_to_w_regressions()));
  set_recall_headers(res, request.recall_outcome);
  set_policy_headers(res, request, best_local ? best_local->loop_events_total : 0);
  send_json(res, 200, resp);
}

void ChatServer::complete_tandem(const httplib::Request& req, httplib::Response& res, Json body,
                                 ChatRequest fast_request, TandemPolicy effective_policy,
                                 const model::ElasticKvAdmission& kv_adm) {
  std::string cache_namespace;
  bool bypass_prefix_cache = false;
  if (!cache_namespace_header_.empty()) {
    if (req.has_header(cache_namespace_header_)) cache_namespace = req.get_header_value(cache_namespace_header_);
    if (cache_namespace.empty()) bypass_prefix_cache = true;
  } else {
    const bool has_auth = (req.has_header("Authorization") && !req.get_header_value("Authorization").empty()) ||
                          (req.has_header("x-api-key") && !req.get_header_value("x-api-key").empty());
    if (fast_request.has_isolation_hint || fast_request.has_user_or_cache_key || has_auth) bypass_prefix_cache = true;
  }

  const TandemRoutePlan plan = classify_tandem_route(body, fast_request, effective_policy, deep_supports_images_,
                                                     deep_supports_logit_masker_);
  const bool stream = fast_request.stream;
  const bool include_usage = fast_request.include_usage;
  const int64_t created = std::time(nullptr);
  const auto persona_profile = fast_request.sampling.persona;

  // Pre-build & submit the initial job before sending HTTP headers so full queues return a clean HTTP 503.
  std::shared_ptr<engine::Job> initial_fast_job;
  std::shared_ptr<engine::Job> initial_deep_job;
  ChatRequest initial_deep_req;
  if (plan.action == TandemAction::DeepDirect) {
    try {
      initial_deep_req = build_deep_continuation_request(body, *tandem_.deep_fmt, deep_max_model_len_,
                                                         tandem_.deep_sampling, "", plan.thinking_requested,
                                                         fast_request.max_new_tokens);
    } catch (const BadRequest& e) {
      send_error(res, e.status, e.what(), e.param);
      return;
    } catch (const text::ChatError& e) {
      send_error(res, 400, e.what(), e.param);
      return;
    }
    initial_deep_job = std::make_shared<engine::Job>(initial_deep_req.prompt_ids, initial_deep_req.max_new_tokens,
                                                     initial_deep_req.sampling, std::vector<model::PromptImage>{},
                                                     initial_deep_req.root_prefix_tokens, cache_namespace,
                                                     bypass_prefix_cache, initial_deep_req.pre_think_prefix_tokens);
    if (!deep_scheduler_->submit(initial_deep_job)) {
      res.set_header("Retry-After", "1");
      send_error(res, 503, "server busy: deep request queue is full");
      return;
    }
  } else {
    const int fast_max_new = (plan.action == TandemAction::PrefixHandoff)
                                 ? std::min(fast_request.max_new_tokens, tandem_.clause_max_tokens + 8)
                                 : fast_request.max_new_tokens;
    initial_fast_job = std::make_shared<engine::Job>(fast_request.prompt_ids, fast_max_new, fast_request.sampling,
                                                     fast_request.images, fast_request.root_prefix_tokens,
                                                     cache_namespace, bypass_prefix_cache,
                                                     fast_request.pre_think_prefix_tokens);
    if (!scheduler_.submit(initial_fast_job)) {
      res.set_header("Retry-After", "1");
      send_error(res, 503, "server busy: request queue is full");
      return;
    }
  }

  const std::string exchange_id = initial_fast_job ? initial_fast_job->id : initial_deep_job->id;

  struct TandemRunState {
    std::mutex jobs_mu;
    std::shared_ptr<engine::Job> fast_job;
    std::shared_ptr<engine::Job> deep_job;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> started{false};
    Json body;
    ChatRequest fast_req;
    ChatRequest deep_req;
    TandemRoutePlan plan;
    std::string cache_ns;
    bool bypass_cache = false;
    std::string id;
    int64_t created = 0;
    bool include_usage = false;
    std::shared_ptr<const persona::PersonaProfile> persona;
  };
  auto tstate = std::make_shared<TandemRunState>();
  tstate->fast_job = std::move(initial_fast_job);
  tstate->deep_job = std::move(initial_deep_job);
  tstate->body = std::move(body);
  tstate->fast_req = std::move(fast_request);
  tstate->deep_req = std::move(initial_deep_req);
  tstate->plan = plan;
  tstate->cache_ns = std::move(cache_namespace);
  tstate->bypass_cache = bypass_prefix_cache;
  tstate->id = exchange_id;
  tstate->created = created;
  tstate->include_usage = include_usage;
  tstate->persona = persona_profile;

  struct TandemOutcome {
    std::string content;
    std::string reasoning_content;
    std::vector<text::ToolCall> tool_calls;
    std::optional<std::string> finish_reason;
    std::optional<std::string> failure;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    std::optional<int> cached_tokens;
    TandemTelemetry telemetry;
  };

  auto execute_tandem = [this](TandemRunState& st, const std::function<bool()>& gone,
                               const std::function<void(const std::vector<text::Delta>&)>& emit_deltas) -> TandemOutcome {
    TandemOutcome out;
    out.telemetry.route = st.plan.route_label;
    out.telemetry.policy = to_string(st.plan.effective_policy);
    out.telemetry.fast_model = model_id_;
    out.telemetry.deep_model = deep_model_id_;

    auto withdraw_all = [&] {
      std::shared_ptr<engine::Job> fj, dj;
      {
        std::lock_guard lock(st.jobs_mu);
        fj = st.fast_job;
        dj = st.deep_job;
      }
      if (fj) scheduler_.withdraw(fj);
      if (dj && deep_scheduler_) deep_scheduler_->withdraw(dj);
    };

    auto pump_job_full = [&](const std::shared_ptr<engine::Job>& job, text::StreamParser& parser,
                             std::optional<Clock::time_point>& t_first, std::optional<std::string>& failure,
                             const std::function<void(const std::vector<text::Delta>&)>& on_batch,
                             const std::function<bool(const text::Delta&)>& should_stop_early = {}) {
      Clock::time_point last_check = Clock::now();
      bool stopped_early = false;
      for (;;) {
        engine::JobBatch batch = job->take(kPollInterval);
        const Clock::time_point now = Clock::now();
        if (now - last_check >= kPollInterval) {
          last_check = now;
          if (gone()) throw ClientDisconnected();
        }
        if (batch.empty()) continue;
        std::vector<text::Delta> deltas;
        for (int32_t tok : batch.tokens) {
          if (parser.finished() || stopped_early) continue;
          if (!t_first) t_first = Clock::now();
          std::vector<text::Delta> d = parser.feed(tok);
          for (auto& item : d) {
            const bool trig = should_stop_early && should_stop_early(item);
            deltas.push_back(std::move(item));
            if (trig) {
              stopped_early = true;
              job->cancel();
              break;
            }
          }
          if (parser.finished()) job->cancel();
        }
        if (batch.failure) failure = std::move(batch.failure);
        if (parser.error() && !failure) failure = parser.error();
        if (parser.finished() || batch.end || stopped_early) {
          std::vector<text::Delta> tail = parser.finish();
          deltas.insert(deltas.end(), std::make_move_iterator(tail.begin()), std::make_move_iterator(tail.end()));
        }
        if (!deltas.empty() && on_batch) on_batch(deltas);
        if (stopped_early || parser.finish_reason() || parser.error()) break;
      }
      return stopped_early;
    };

    auto run_deep_phase = [&](std::string_view prefix_text, bool deep_in_thinking, int remaining_max_new,
                              std::optional<Clock::time_point> seam_start) {
      ChatRequest dreq;
      std::shared_ptr<engine::Job> djob;
      if (st.deep_job) {
        dreq = st.deep_req;
        djob = st.deep_job;
      } else {
        dreq = build_deep_continuation_request(st.body, *tandem_.deep_fmt, deep_max_model_len_, tandem_.deep_sampling,
                                               prefix_text, deep_in_thinking, remaining_max_new);
        djob = std::make_shared<engine::Job>(dreq.prompt_ids, dreq.max_new_tokens, dreq.sampling,
                                             std::vector<model::PromptImage>{}, dreq.root_prefix_tokens, st.cache_ns,
                                             st.bypass_cache, dreq.pre_think_prefix_tokens);
        if (!deep_scheduler_->submit(djob)) {
          out.failure = "deep request queue is full";
          return;
        }
        {
          std::lock_guard lock(st.jobs_mu);
          st.deep_job = djob;
        }
      }
      text::StreamParser dparser = tandem_.deep_fmt->parser(dreq.prefill_ids, dreq.stop, {}, dreq.forbid_thinking);
      std::optional<Clock::time_point> t_first_deep;
      std::optional<std::string> deep_fail;
      const auto t_deep0 = Clock::now();
      pump_job_full(djob, dparser, t_first_deep, deep_fail, [&](const std::vector<text::Delta>& ds) {
        if (emit_deltas) emit_deltas(ds);
      });
      const auto dpst = djob->wait_prefill_stats();
      const auto t_deep_end = Clock::now();

      out.telemetry.deep_prompt_tokens = static_cast<int>(djob->prompt_ids.size());
      out.telemetry.deep_completion_tokens = dparser.num_tokens();
      if (dpst) {
        out.telemetry.deep_prefill_ms = dpst->prefill_seconds * 1e3;
        out.telemetry.deep_decode_ms = dpst->decode_seconds * 1e3;
      }
      if (seam_start && t_first_deep) {
        out.telemetry.handoff_seam_ms = seconds(*t_first_deep - *seam_start) * 1e3;
      }
      if (out.telemetry.fast_ttft_ms == 0.0 && t_first_deep) {
        out.telemetry.fast_ttft_ms = seconds(*t_first_deep - djob->t_submit) * 1e3;
      }
      if (out.telemetry.deep_decode_ms == 0.0 && t_first_deep) {
        out.telemetry.deep_decode_ms = seconds(t_deep_end - *t_first_deep) * 1e3;
      }
      if (deep_fail) {
        out.failure = std::move(deep_fail);
        return;
      }
      const text::Completion dres = dparser.result();
      out.reasoning_content += dres.reasoning_content;
      out.content += dres.content;
      out.tool_calls.insert(out.tool_calls.end(), dres.tool_calls.begin(), dres.tool_calls.end());
      out.finish_reason = dres.finish_reason;
      if (out.prompt_tokens == 0) out.prompt_tokens = static_cast<int>(djob->prompt_ids.size());
      out.completion_tokens += dparser.num_tokens();
      if (!out.cached_tokens && dpst) {
        out.cached_tokens = std::clamp(dpst->reused_tokens, 0, static_cast<int>(djob->prompt_ids.size()));
      }
      (void)t_deep0;
    };

    try {
      if (st.plan.action == TandemAction::FastDirect) {
        text::StreamParser fparser =
            fmt_.parser(st.fast_req.prefill_ids, st.fast_req.stop, {}, st.fast_req.forbid_thinking);
        std::optional<Clock::time_point> t_first;
        pump_job_full(st.fast_job, fparser, t_first, out.failure, emit_deltas);
        const auto fpst = st.fast_job->wait_prefill_stats();
        out.telemetry.fast_prompt_tokens = static_cast<int>(st.fast_job->prompt_ids.size());
        out.telemetry.fast_completion_tokens = fparser.num_tokens();
        if (t_first) out.telemetry.fast_ttft_ms = seconds(*t_first - st.fast_job->t_submit) * 1e3;
        out.prompt_tokens = out.telemetry.fast_prompt_tokens;
        out.completion_tokens = out.telemetry.fast_completion_tokens;
        if (fpst) out.cached_tokens = std::clamp(fpst->reused_tokens, 0, out.prompt_tokens);
        if (!out.failure) {
          const text::Completion fres = fparser.result();
          out.reasoning_content = fres.reasoning_content;
          out.content = fres.content;
          out.tool_calls = fres.tool_calls;
          out.finish_reason = fres.finish_reason;
        }
      } else if (st.plan.action == TandemAction::DeepDirect) {
        run_deep_phase("", st.plan.thinking_requested, st.fast_req.max_new_tokens, std::nullopt);
      } else if (st.plan.action == TandemAction::PrefixHandoff) {
        text::StreamParser fparser =
            fmt_.parser(st.fast_req.prefill_ids, st.fast_req.stop, {}, st.fast_req.forbid_thinking);
        std::optional<Clock::time_point> t_first;
        std::optional<std::string> fast_fail;
        std::string fast_content, fast_reasoning;
        std::string seen_content, seen_reasoning;
        int body_tokens = 0;

        const bool handoff_triggered = pump_job_full(
            st.fast_job, fparser, t_first, fast_fail,
            [&](const std::vector<text::Delta>& ds) {
              for (const text::Delta& d : ds) {
                fast_content += d.content;
                fast_reasoning += d.reasoning_content;
              }
              if (emit_deltas) emit_deltas(ds);
            },
            [&](const text::Delta& d) -> bool {
              seen_content += d.content;
              seen_reasoning += d.reasoning_content;
              if (!d.content.empty() || !d.reasoning_content.empty()) ++body_tokens;
              if (d.tool_call.has_value()) return false;
              const std::string& active = !seen_content.empty() ? seen_content : seen_reasoning;
              if (body_tokens >= tandem_.clause_min_tokens && is_clean_clause_boundary(active)) return true;
              if (body_tokens >= tandem_.clause_max_tokens) return true;
              if (fparser.num_tokens() >= tandem_.clause_max_tokens + 6) return true;
              return false;
            });

        const auto fpst = st.fast_job->wait_prefill_stats();
        out.telemetry.fast_prompt_tokens = static_cast<int>(st.fast_job->prompt_ids.size());
        out.telemetry.fast_completion_tokens = fparser.num_tokens();
        if (t_first) out.telemetry.fast_ttft_ms = seconds(*t_first - st.fast_job->t_submit) * 1e3;
        out.prompt_tokens = out.telemetry.fast_prompt_tokens;
        out.completion_tokens = out.telemetry.fast_completion_tokens;
        if (fpst) out.cached_tokens = std::clamp(fpst->reused_tokens, 0, out.prompt_tokens);

        const text::Completion fres = fparser.result();
        out.reasoning_content = fres.reasoning_content;
        out.content = fres.content;
        out.tool_calls = fres.tool_calls;

        if (fast_fail && !fparser.error() && out.content.empty() && out.reasoning_content.empty()) {
          // Fast errored before emitting anything (non-protocol failure): fall back cleanly to Deep.
          out.telemetry.route = "deep_fallback";
          run_deep_phase("", st.plan.thinking_requested, st.fast_req.max_new_tokens, Clock::now());
        } else if (fast_fail) {
          out.failure = std::move(fast_fail);
        } else if (!handoff_triggered && fres.finish_reason && *fres.finish_reason == "stop" &&
                   st.plan.effective_policy == TandemPolicy::Auto && !out.content.empty()) {
          // Fast completed the entire turn cleanly within the clause window: commit directly.
          out.telemetry.route = "fast_completed";
          out.finish_reason = fres.finish_reason;
        } else if (fparser.num_tokens() >= st.fast_req.max_new_tokens) {
          // Token budget already exhausted during Fast phase (even if a clause boundary also fired).
          out.telemetry.route = "fast_completed";
          out.finish_reason = fres.finish_reason.value_or("length");
        } else {
          const bool has_content = !out.content.empty();
          const bool has_reasoning = !out.reasoning_content.empty();
          const bool deep_in_thinking = has_content ? false : (has_reasoning ? true : st.plan.thinking_requested);
          const std::string& prefix = has_content ? out.content : (has_reasoning ? out.reasoning_content : std::string());
          out.telemetry.clause_bytes = prefix.size();
          out.telemetry.route =
              prefix.empty() ? "deep_fallback" : (deep_in_thinking ? "tandem_think_handoff" : "tandem_prefix_handoff");
          const int remaining = st.fast_req.max_new_tokens - fparser.num_tokens();
          run_deep_phase(prefix, deep_in_thinking, remaining, Clock::now());
        }
      } else {
        // TandemAction::VerifyEscalate: buffer Fast completion -> deterministic verifier -> commit OR escalate to Deep.
        text::StreamParser fparser =
            fmt_.parser(st.fast_req.prefill_ids, st.fast_req.stop, {}, st.fast_req.forbid_thinking);
        std::optional<Clock::time_point> t_first;
        std::optional<std::string> fast_fail;
        pump_job_full(st.fast_job, fparser, t_first, fast_fail, {});
        const auto fpst = st.fast_job->wait_prefill_stats();
        out.telemetry.fast_prompt_tokens = static_cast<int>(st.fast_job->prompt_ids.size());
        out.telemetry.fast_completion_tokens = fparser.num_tokens();
        if (t_first) out.telemetry.fast_ttft_ms = seconds(*t_first - st.fast_job->t_submit) * 1e3;

        const text::Completion fres = fparser.result();
        if (fparser.error()) {
          out.failure = std::move(fast_fail);
        } else {
        const std::string fail_reason =
            fast_fail ? ("fast_error:" + *fast_fail) : verify_fast_completion_for_escalation(st.body, fres);
        if (fail_reason.empty()) {
          out.telemetry.route = "fast_verified";
          out.telemetry.verified_fast = true;
          out.telemetry.escalated = false;
          out.prompt_tokens = out.telemetry.fast_prompt_tokens;
          out.completion_tokens = out.telemetry.fast_completion_tokens;
          if (fpst) out.cached_tokens = std::clamp(fpst->reused_tokens, 0, out.prompt_tokens);
          out.reasoning_content = fres.reasoning_content;
          out.content = fres.content;
          out.tool_calls = fres.tool_calls;
          out.finish_reason = fres.finish_reason;
          if (emit_deltas) {
            std::vector<text::Delta> ds;
            if (!fres.reasoning_content.empty()) ds.push_back(text::Delta{fres.reasoning_content, "", std::nullopt});
            if (!fres.content.empty()) ds.push_back(text::Delta{"", fres.content, std::nullopt});
            if (!ds.empty()) emit_deltas(ds);
          }
        } else {
          out.telemetry.route = "deep_escalated";
          out.telemetry.verified_fast = false;
          out.telemetry.escalated = true;
          out.telemetry.escalation_reason = fail_reason;
          run_deep_phase("", st.plan.thinking_requested, st.fast_req.max_new_tokens, Clock::now());
        }
        }
      }
    } catch (const ClientDisconnected&) {
      withdraw_all();
      throw;
    } catch (const std::exception& e) {
      withdraw_all();
      out.failure = e.what();
    }
    return out;
  };

  auto tandem_usage_json = [](const TandemOutcome& out) {
    Json details = Json::object();
    details["cached_tokens"] = out.cached_tokens ? Json(*out.cached_tokens) : Json();
    return Json{{"prompt_tokens", out.prompt_tokens},
                {"completion_tokens", out.completion_tokens},
                {"total_tokens", out.prompt_tokens + out.completion_tokens},
                {"prompt_tokens_details", std::move(details)}};
  };

  auto set_common_headers = [&](httplib::Response& r, const std::string& route) {
    r.set_header("X-Ingine-Mode", "tandem-array");
    r.set_header("X-Ingine-Tandem-Route", route);
    r.set_header("X-Ingine-Kv-Mode", kv_adm.kv_mode);
    if (!kv_adm.warning.empty()) r.set_header("X-Ingine-Kv-Warning", kv_adm.warning);
    r.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
    r.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
    r.set_header("X-Ingine-LoopCD", model::to_string(loopcd_mode_));
    set_recall_headers(r, tstate->fast_req.recall_outcome);
    set_policy_headers(r, tstate->fast_req, 0);
  };

  if (!stream) {
    TandemOutcome out;
    try {
      out = execute_tandem(*tstate, [&req] { return req.is_connection_closed(); }, {});
    } catch (const ClientDisconnected&) {
      res.set_header("Connection", "close");
      send_error(res, 500, "client disconnected");
      return;
    }
    engine::server_log().info(
        "{}: tandem route={} policy={} fast_tok={} deep_tok={} clause_bytes={} fast_ttft={:.1f}ms seam={:.1f}ms "
        "deep_prefill={:.1f}ms deep_decode={:.1f}ms{}",
        tstate->id, out.telemetry.route, out.telemetry.policy, out.telemetry.fast_completion_tokens,
        out.telemetry.deep_completion_tokens, out.telemetry.clause_bytes, out.telemetry.fast_ttft_ms,
        out.telemetry.handoff_seam_ms, out.telemetry.deep_prefill_ms, out.telemetry.deep_decode_ms,
        out.failure ? " error=" + *out.failure : std::string());
    if (out.failure) {
      send_error(res, 500, *out.failure);
      return;
    }
    Json message{{"role", "assistant"},
                 {"content", !out.content.empty() || out.tool_calls.empty() ? Json(out.content) : Json()},
                 {"reasoning_content", out.reasoning_content.empty() ? Json() : Json(out.reasoning_content)},
                 {"refusal", nullptr}};
    if (!out.tool_calls.empty()) {
      Json calls = Json::array();
      for (const text::ToolCall& tc : out.tool_calls) {
        calls.push_back(Json{{"id", tc.id},
                             {"type", "function"},
                             {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
      }
      message["tool_calls"] = std::move(calls);
    }
    Json resp{{"id", tstate->id},
              {"object", "chat.completion"},
              {"created", tstate->created},
              {"model", model_id_},
              {"mode", "tandem-array"},
              {"kv_cache_mode", model::to_string(kv_cache_mode_)},
              {"loop_passes", loop_passes_},
              {"system_fingerprint", nullptr},
              {"choices", Json::array({Json{{"index", 0},
                                            {"message", std::move(message)},
                                            {"logprobs", nullptr},
                                            {"finish_reason", out.finish_reason ? Json(*out.finish_reason) : Json()}}})},
              {"usage", tandem_usage_json(out)},
              {"tandem_telemetry", tandem_telemetry_json(out.telemetry)}};
    if (tstate->persona) resp["persona_metadata"] = persona_meta_json(*tstate->persona);
    set_common_headers(res, out.telemetry.route);
    send_json(res, 200, resp);
    return;
  }

  // Streaming SSE path: emits Fast Clause-1 deltas immediately, then seamlessly continues with Deep in one stream!
  res.set_header("Cache-Control", "no-cache");
  set_common_headers(res, plan.route_label);
  res.set_chunked_content_provider(
      "text/event-stream",
      [this, tstate, execute_tandem, tandem_usage_json](size_t, httplib::DataSink& sink) -> bool {
        if (tstate->started.exchange(true, std::memory_order_acq_rel)) {
          sink.done();
          return true;
        }
        SseTransport transport(sink, tstate->cancelled);
        auto make_chunk = [&](Json delta, const std::optional<std::string>& finish) {
          Json c{{"id", tstate->id},
                 {"object", "chat.completion.chunk"},
                 {"created", tstate->created},
                 {"model", model_id_},
                 {"system_fingerprint", nullptr},
                 {"choices", Json::array({Json{{"index", 0},
                                               {"delta", std::move(delta)},
                                               {"logprobs", nullptr},
                                               {"finish_reason", finish ? Json(*finish) : Json()}}})}};
          if (tstate->include_usage) c["usage"] = nullptr;
          if (finish && tstate->persona) c["persona_metadata"] = persona_meta_json(*tstate->persona);
          return c;
        };
        TandemOutcome out;
        try {
          transport.write(sse(dump(make_chunk(Json{{"role", "assistant"}, {"content", ""}}, std::nullopt))));
          out = execute_tandem(
              *tstate, [&] { return transport.poll(); },
              [&](const std::vector<text::Delta>& deltas) {
                for (const text::Delta& d : text::merge_deltas(deltas)) {
                  transport.write(sse(dump(make_chunk(delta_json(d), std::nullopt))));
                }
              });
        } catch (const ClientDisconnected&) {
          return false;
        }
        engine::server_log().info(
            "{}: tandem-sse route={} policy={} fast_tok={} deep_tok={} clause_bytes={} fast_ttft={:.1f}ms seam={:.1f}ms "
            "deep_prefill={:.1f}ms deep_decode={:.1f}ms{}",
            tstate->id, out.telemetry.route, out.telemetry.policy, out.telemetry.fast_completion_tokens,
            out.telemetry.deep_completion_tokens, out.telemetry.clause_bytes, out.telemetry.fast_ttft_ms,
            out.telemetry.handoff_seam_ms, out.telemetry.deep_prefill_ms, out.telemetry.deep_decode_ms,
            out.failure ? " error=" + *out.failure : std::string());
        try {
          if (out.failure) {
            transport.write(sse(dump(error_body(500, *out.failure))));
          } else {
            transport.write(sse(dump(make_chunk(Json::object(), out.finish_reason))));
            if (tstate->include_usage) {
              transport.write(sse(dump(Json{{"id", tstate->id},
                                            {"object", "chat.completion.chunk"},
                                            {"created", tstate->created},
                                            {"model", model_id_},
                                            {"system_fingerprint", nullptr},
                                            {"choices", Json::array()},
                                            {"usage", tandem_usage_json(out)},
                                            {"tandem_telemetry", tandem_telemetry_json(out.telemetry)}})));
            }
          }
          transport.write(sse("[DONE]"));
        } catch (const ClientDisconnected&) {
          return false;
        }
        sink.done();
        return true;
      },
      [this, tstate](bool success) {
        if (!success || !tstate->started.load(std::memory_order_acquire)) {
          std::shared_ptr<engine::Job> fj, dj;
          {
            std::lock_guard lock(tstate->jobs_mu);
            fj = tstate->fast_job;
            dj = tstate->deep_job;
          }
          if (fj) scheduler_.withdraw(fj);
          if (dj && deep_scheduler_) deep_scheduler_->withdraw(dj);
        }
      });
}

void ChatServer::complete_anthropic(const httplib::Request& req, httplib::Response& res, ChatRequest request,
                                    const model::ElasticKvAdmission& kv_adm) {
  std::string cache_namespace;
  bool bypass_prefix_cache = false;
  if (!cache_namespace_header_.empty()) {
    if (req.has_header(cache_namespace_header_)) {
      cache_namespace = req.get_header_value(cache_namespace_header_);
    }
    if (cache_namespace.empty()) bypass_prefix_cache = true;
  } else {
    // Scope /v1/messages prefix caching by SHA-256 of caller credentials and metadata.user_id so multi-turn
    // Anthropic/Claude Code sessions get prefix-cache reuse while keeping distinct keys, users, and unscoped
    // callers strictly isolated (raw secrets are never stored in cache namespaces).
    const std::string auth = req.has_header("Authorization") ? req.get_header_value("Authorization") : std::string();
    const std::string api_key = req.has_header("x-api-key") ? req.get_header_value("x-api-key") : std::string();
    const std::string& user_id = request.user_id;
    if (!auth.empty() || !api_key.empty() || !user_id.empty()) {
      const std::string scope = "anthropic:v1:" + std::to_string(auth.size()) + ":" + auth + ":" +
                                std::to_string(api_key.size()) + ":" + api_key + ":" +
                                std::to_string(user_id.size()) + ":" + user_id;
      cache_namespace = "anthropic:" + persona::sha256_hex(scope);
    } else if (request.has_isolation_hint || request.has_user_or_cache_key) {
      bypass_prefix_cache = true;
    }
  }
  std::optional<engine::QsaWidenJobConfig> widen_job_cfg;
  if (request.qsa_widen.has_value()) {
    widen_job_cfg = make_qsa_widen_job_config(*request.qsa_widen, fmt_, request.prefill_ids, request.stop,
                                              request.forbid_thinking);
  }
  auto job = std::make_shared<engine::Job>(request.prompt_ids, request.max_new_tokens, request.sampling,
                                           std::move(request.images), request.root_prefix_tokens,
                                           std::move(cache_namespace), bypass_prefix_cache,
                                           request.pre_think_prefix_tokens, std::move(widen_job_cfg));
  if (!scheduler_.submit(job)) {
    res.set_header("Retry-After", "1");
    send_anthropic_error(res, 503, "server busy: request queue is full");
    return;
  }
  text::StreamParser parser = fmt_.parser(request.prefill_ids, request.stop, {}, request.forbid_thinking);
  configure_parser_loop_guard(parser, request);
  auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), std::move(request));
  const std::string msg_id = "msg_" + x->job->id;

  if (!x->req.stream) {
    try {
      pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {});
    } catch (const ClientDisconnected&) {
      scheduler_.withdraw(x->job);
      log_disconnected(*x);
      res.set_header("Connection", "close");
      send_anthropic_error(res, 500, "client disconnected");
      return;
    }
    x->prefill_stats = x->job->wait_final_stats();
    if (x->prefill_stats) record_dual_polarity_request_stats(x->prefill_stats->ngram_draft);
    record_loop_stats(x->req.sampling.loop_guard, x->parser.num_tokens(), x->parser.loop_witness(),
                      x->job->loop_events(), x->job->loop_bans_applied(), x->job->loop_rollbacks_applied(),
                      x->parser.tool_loop_hits());
    log_done(*x, kv_cache_mode_);
    if (x->failure) {
      send_anthropic_error(res, 500, *x->failure);
      return;
    }
    const int prompt_tokens = int(x->job->prompt_ids.size());
    const int cached = x->prefill_stats ? std::clamp(x->prefill_stats->reused_tokens, 0, prompt_tokens) : 0;
    const text::Completion ares = x->parser.result();
    Json resp = anthropic_message_response(msg_id, model_id_, ares, prompt_tokens,
                                           x->parser.num_tokens(), cached);
    if (ares.loop_witness.has_value()) resp["atlas_loop_event"] = loop_witness_json(*ares.loop_witness);
    if (const auto wtr = x->job->qsa_widen_trace(); wtr.has_value()) {
      resp["qsa_widen_trace"] = qsa_widen_trace_json(*wtr);
      set_qsa_widen_headers(res, *wtr);
    }
    res.set_header("X-Ingine-Kv-Mode", kv_adm.kv_mode);
    if (!kv_adm.warning.empty()) res.set_header("X-Ingine-Kv-Warning", kv_adm.warning);
    res.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
    res.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
    res.set_header("X-Ingine-LoopCD", model::to_string(loopcd_mode_));
    set_recall_headers(res, x->req.recall_outcome);
    set_policy_headers(res, x->req, x->job->loop_events() + x->parser.tool_loop_hits());
    send_json(res, 200, resp);
    return;
  }

  auto state = std::make_shared<StreamState>(std::move(x));
  res.set_header("Cache-Control", "no-cache");
  res.set_header("X-Ingine-Kv-Mode", kv_adm.kv_mode);
  if (!kv_adm.warning.empty()) res.set_header("X-Ingine-Kv-Warning", kv_adm.warning);
  res.set_header("X-Ingine-Kv-Cache-Mode", model::to_string(kv_cache_mode_));
  res.set_header("X-Ingine-Loop-Passes", std::to_string(loop_passes_));
  res.set_header("X-Ingine-LoopCD", model::to_string(loopcd_mode_));
  set_recall_headers(res, state->x->req.recall_outcome);
  set_policy_headers(res, state->x->req, 0);
  res.set_chunked_content_provider(
      "text/event-stream",
      [this, state, msg_id](size_t, httplib::DataSink& sink) -> bool {
        if (state->started.exchange(true, std::memory_order_acq_rel)) {
          sink.done();
          return true;
        }
        Exchange& x = *state->x;
        SseTransport transport(sink, state->cancelled);
        const int prompt_tokens = int(x.job->prompt_ids.size());

        enum class BlockKind { None, Thinking, Text, ToolUse };
        BlockKind cur_kind = BlockKind::None;
        int cur_tool_idx = -1;
        int cur_block = -1;
        int next_block = 0;

        auto close_block = [&] {
          if (cur_kind != BlockKind::None) {
            transport.write(anthropic_sse("content_block_stop",
                                          Json{{"type", "content_block_stop"}, {"index", cur_block}}));
            cur_kind = BlockKind::None;
            cur_tool_idx = -1;
            cur_block = -1;
          }
        };

        try {
          transport.write(anthropic_sse(
              "message_start",
              Json{{"type", "message_start"},
                   {"message",
                    {{"id", msg_id},
                     {"type", "message"},
                     {"role", "assistant"},
                     {"model", model_id_},
                     {"content", Json::array()},
                     {"stop_reason", nullptr},
                     {"stop_sequence", nullptr},
                     {"usage",
                      {{"input_tokens", prompt_tokens},
                       {"output_tokens", 0},
                       {"cache_creation_input_tokens", 0},
                       {"cache_read_input_tokens", 0}}}}}}));

          pump(x, [&] { return transport.poll(); },
               [&](std::vector<text::Delta>& deltas) {
                 for (const text::Delta& d : text::merge_deltas(deltas)) {
                   if (!d.reasoning_content.empty()) {
                     if (cur_kind != BlockKind::Thinking) {
                       close_block();
                       cur_kind = BlockKind::Thinking;
                       cur_block = next_block++;
                       transport.write(anthropic_sse(
                           "content_block_start",
                           Json{{"type", "content_block_start"},
                                {"index", cur_block},
                                {"content_block", {{"type", "thinking"}, {"thinking", ""}}}}));
                     }
                     transport.write(anthropic_sse(
                         "content_block_delta",
                         Json{{"type", "content_block_delta"},
                              {"index", cur_block},
                              {"delta", {{"type", "thinking_delta"}, {"thinking", d.reasoning_content}}}}));
                   } else if (!d.content.empty()) {
                     if (cur_kind != BlockKind::Text) {
                       close_block();
                       cur_kind = BlockKind::Text;
                       cur_block = next_block++;
                       transport.write(anthropic_sse(
                           "content_block_start",
                           Json{{"type", "content_block_start"},
                                {"index", cur_block},
                                {"content_block", {{"type", "text"}, {"text", ""}}}}));
                     }
                     transport.write(anthropic_sse(
                         "content_block_delta",
                         Json{{"type", "content_block_delta"},
                              {"index", cur_block},
                              {"delta", {{"type", "text_delta"}, {"text", d.content}}}}));
                   } else if (d.tool_call) {
                     const text::ToolCallDelta& tc = *d.tool_call;
                     if (cur_kind != BlockKind::ToolUse || cur_tool_idx != tc.index) {
                       close_block();
                       cur_kind = BlockKind::ToolUse;
                       cur_tool_idx = tc.index;
                       cur_block = next_block++;
                       transport.write(anthropic_sse(
                           "content_block_start",
                           Json{{"type", "content_block_start"},
                                {"index", cur_block},
                                {"content_block",
                                 {{"type", "tool_use"},
                                  {"id", tc.id ? *tc.id : ("call_" + std::to_string(tc.index))},
                                  {"name", tc.name ? *tc.name : ""},
                                  {"input", Json::object()}}}}));
                     }
                     if (!tc.arguments.empty()) {
                       transport.write(anthropic_sse(
                           "content_block_delta",
                           Json{{"type", "content_block_delta"},
                                {"index", cur_block},
                                {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments}}}}));
                     }
                   }
                 }
               });
        } catch (const ClientDisconnected&) {
          scheduler_.withdraw(x.job);
          log_disconnected(x);
          return false;
        }
        x.prefill_stats = x.job->wait_final_stats();
        if (x.prefill_stats) record_dual_polarity_request_stats(x.prefill_stats->ngram_draft);
        record_loop_stats(x.req.sampling.loop_guard, x.parser.num_tokens(), x.parser.loop_witness(),
                          x.job->loop_events(), x.job->loop_bans_applied(), x.job->loop_rollbacks_applied(),
                          x.parser.tool_loop_hits());
        log_done(x, kv_cache_mode_);
        try {
          close_block();
          if (x.failure) {
            transport.write(anthropic_sse("error", anthropic_error_body(500, *x.failure)));
          } else {
            const int cached = x.prefill_stats ? std::clamp(x.prefill_stats->reused_tokens, 0, prompt_tokens) : 0;
            const auto& matched_stop = x.parser.stop_sequence();
            const auto stop = anthropic_stop_reason(x.parser.finish_reason(), matched_stop);
            Json mdelta{{"type", "message_delta"},
                        {"delta",
                         {{"stop_reason", stop ? Json(*stop) : Json()},
                          {"stop_sequence", matched_stop ? Json(*matched_stop) : Json()}}},
                        {"usage",
                         {{"input_tokens", prompt_tokens},
                          {"output_tokens", x.parser.num_tokens()},
                          {"cache_creation_input_tokens", 0},
                          {"cache_read_input_tokens", cached}}}};
            if (x.parser.loop_witness().has_value()) {
              mdelta["atlas_loop_event"] = loop_witness_json(*x.parser.loop_witness());
            }
            transport.write(anthropic_sse("message_delta", mdelta));
            transport.write(anthropic_sse("message_stop", Json{{"type", "message_stop"}}));
          }
        } catch (const ClientDisconnected&) {
          return false;
        }
        sink.done();
        return true;
      },
      [this, state](bool success) {
        if (!success || !state->started.load(std::memory_order_acquire)) scheduler_.withdraw(state->x->job);
      });
}

void ChatServer::complete_embedding(const httplib::Request& req, httplib::Response& res,
                                    ParsedEmbeddingRequest parsed) {
  const EmbeddingEncodingFormat encoding_format = parsed.encoding_format;
  auto job = std::make_shared<engine::EmbeddingJob>(std::move(parsed.request));
  if (!scheduler_.submit_embedding(job)) {
    res.set_header("Retry-After", "1");
    send_error(res, 503, "server busy: embedding request queue is full");
    return;
  }
  while (!job->wait(kPollInterval)) {
    if (req.is_connection_closed()) {
      scheduler_.withdraw_embedding(job);
      engine::server_log().info("{}: embedding client disconnected; cancelled", job->id);
      res.set_header("Connection", "close");
      send_error(res, 500, "client disconnected");
      return;
    }
  }
  if (job->failure()) {
    send_error(res, 500, *job->failure());
    return;
  }
  const model::EmbeddingResult& result = *job->result();
  const double total_s = seconds(Clock::now() - job->t_submit);
  const double queued_s = seconds(job->t_start().value_or(Clock::now()) - job->t_submit);
  engine::server_log().info(
      "{}: embeddings batch={} tokens={} dim={} tap={} platos_key={} prefill_ms={:.2f} pk_ms={:.3f} "
      "kv_slots={} lm_head_skipped={} queued={:.3f}s total={:.3f}s",
      job->id, result.embeddings.size(), result.stats.total_prompt_tokens, result.stats.output_dim,
      result.stats.effective_tap_layer >= 0 ? std::to_string(result.stats.effective_tap_layer) : std::string("full"),
      job->request.use_platos_key ? "true" : "false", result.stats.prefill_seconds * 1e3,
      result.stats.platos_key_seconds * 1e3, result.stats.kv_slots_allocated,
      result.stats.lm_head_skipped ? "true" : "false", queued_s, total_s);

  res.set_header("X-Ingine-Kv-Slots-Allocated", std::to_string(result.stats.kv_slots_allocated));
  res.set_header("X-Ingine-Lm-Head-Skipped", result.stats.lm_head_skipped ? "true" : "false");
  res.set_header("X-Ingine-Embedding-Dim", std::to_string(result.stats.output_dim));
  res.set_header("X-Ingine-Tap-Layer", result.stats.effective_tap_layer >= 0
                                           ? std::to_string(result.stats.effective_tap_layer)
                                           : "full");
  res.set_header("X-Ingine-Platos-Key", job->request.use_platos_key ? "true" : "false");
  if (job->request.use_platos_key) {
    res.set_header("X-Ingine-Platos-Key-Ms", fmt::format("{:.4f}", result.stats.platos_key_seconds * 1e3));
  }
  send_json(res, 200, embedding_response_json(model_id_, result, encoding_format));
}

bool ChatServer::bind(const std::string& host, int port) {
  bound_host_ = host;
  if (port == 0) {
    port_ = server_.bind_to_any_port(host);
    return port_ > 0;
  }
  port_ = port;
  return server_.bind_to_port(host, port);
}

bool ChatServer::listen() { return server_.listen_after_bind(); }

void ChatServer::start() {
  thread_ = std::thread([this] { server_.listen_after_bind(); });
  server_.wait_until_ready();
}

void ChatServer::stop() {
  scheduler_.close();
  if (deep_scheduler_) deep_scheduler_->close();
  server_.stop();
  if (thread_.joinable()) thread_.join();
}

}  // namespace ingine::serve
