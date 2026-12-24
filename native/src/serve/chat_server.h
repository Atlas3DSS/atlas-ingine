// OpenAI-compatible HTTP server (mirror of engine/ingine/server.py App/Handler/ChatServer): POST
// /v1/chat/completions (streaming SSE and non-streaming), GET /v1/models[/<id>], GET /health.
//
// cpp-httplib gives each connection a pool thread that validates the request, renders the prompt and submits a
// Job to the Scheduler (full -> 503). The request thread drains the job's tokens, runs the StreamParser and
// writes the response; it polls the socket while waiting and cancels the job when the client disconnects (or a
// stop string / stop token ends the turn).
#pragma once

#include "engine/scheduler.h"
#include "ingine/generator.h"
#include "ingine/persona.h"
#include "serve/auto_scale_router.h"
#include "serve/dropin_pack.h"
#include "serve/lfg_bestfit.h"
#include "serve/openai.h"
#include "serve/tandem_array.h"
#include "serve/verified_ledger_bridge.h"
#include "text/chat.h"

#include <httplib.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace ingine::serve {

struct ServerOptions {
  int max_queue = 4;      // requests allowed to wait behind the running one
  int max_model_len = 0;  // context limit; 0: generator.max_model_len()
  std::string model_id;   // model name reported by the API; empty: generator.model_id()
  model::Sampling sampling;  // temperature / top_p / top_k of requests that omit them
  ImageOptions images;       // image input; in effect only when the generator supports images
  std::shared_ptr<const persona::PersonaCatalog> personas;  // optional loaded persona spec catalog
  // Optional trusted proxy HTTP header carrying tenant/scope isolation namespace for prefix caching.
  // When set: requests carrying the header are scoped to its value; missing/empty header fails closed (bypass_prefix_cache=true).
  // When unset (default single trusted scope): requests with Authorization header or JSON "user"/"prompt_cache_key"
  // fail closed (bypass_prefix_cache=true).
  std::string cache_namespace_header;
  // Optional startup system prompt pre-prefilled into the prefix cache before serving (#887).
  // When empty (default): zero startup prefill work and /health reports warm_start=false.
  std::string warm_start_prompt;
  // Cache namespace for startup warm-start; required when combining warm_start_prompt with cache_namespace_header,
  // and rejected when cache_namespace_header is unset.
  std::string warm_start_namespace;
  // Optional Dual-Model Tandem Array Mode (--mode tandem-array, #1012): coordinates Fast (this server's primary
  // generator, e.g. Inkling-2-Mini on GPU 0) with Deep (e.g. Qwen3.8-Flash-Next PP=2 across GPU 0+1).
  TandemOptions tandem;
  // Opt-in 4-Tier Invisible Auto-Scale Router (#1049 / #1051): strictly default-OFF (zero outbound calls).
  AutoScaleOptions auto_scale;
  // Opt-in LFG-v1.0-BestFit Live Mode: strictly default-OFF (exact 0.000000 KLD Toggle-OFF parity).
  LfgBestFitOptions lfg_bestfit;
  // Verified Ledger external recall bridge (--verified-ledger / X-Ingine-Recall: auto|on|off).
  VerifiedLedgerOptions verified_ledger;
  // Optional pre-constructed bridge (for tests or shared callers; overrides verified_ledger.ledger_path when set).
  std::shared_ptr<VerifiedLedgerBridge> verified_ledger_bridge;
  // Server CLI tri-state policy defaults (lower precedence than /v1/policy, headers, and request body).
  model::PolicyLayer cli_policy_defaults;
  // True when --ngram-draft was explicitly passed by the user (human override wins over implicit pack auto-enable).
  bool cli_ngram_draft_explicit = false;
  // Server CLI loop-detector defaults (action, max_period, strict_5gram, enable_latent_simhash).
  model::LoopDetectorConfig cli_loop_guard_defaults;
  // Optional Zero-Chrome drop-in repo/docs directory or portable .ong pack auto-indexed at boot (--pack).
  std::filesystem::path pack_path;
  DropinPackOptions pack_options;
};

class ChatServer {
 public:
  ChatServer(model::Generator& generator, const text::ChatFormat& fmt, ServerOptions options = {});
  ~ChatServer();
  ChatServer(const ChatServer&) = delete;
  ChatServer& operator=(const ChatServer&) = delete;

  // Binds the listening socket (port 0: any free port, see port()).
  bool bind(const std::string& host, int port);
  int port() const { return port_; }
  // Blocking accept loop on the bound socket; returns after stop().
  bool listen();
  // Serves on a background thread (tests).
  void start();
  // Fails waiting jobs, cancels the running one, stops accepting and joins the background thread.
  void stop();

  const std::string& model_id() const { return model_id_; }
  int max_model_len() const { return max_model_len_; }
  engine::Scheduler& scheduler() { return scheduler_; }
  std::shared_ptr<VerifiedLedgerBridge> verified_ledger() const { return verified_ledger_; }
  std::shared_ptr<model::NgramCorpusRing> dual_polarity_ring() const;

 private:
  void register_routes();
  void handle_get(const httplib::Request& req, httplib::Response& res);
  void handle_post(const httplib::Request& req, httplib::Response& res);
  void handle_delete(const httplib::Request& req, httplib::Response& res);
  void complete(const httplib::Request& req, httplib::Response& res, ChatRequest request,
                const model::ElasticKvAdmission& kv_adm);
  void complete_lfg_bestfit(const httplib::Request& req, httplib::Response& res, Json forward_body,
                            ChatRequest request, const model::ElasticKvAdmission& kv_adm);
  void complete_tandem(const httplib::Request& req, httplib::Response& res, Json body, ChatRequest fast_request,
                       TandemPolicy effective_policy, const model::ElasticKvAdmission& kv_adm);
  void complete_anthropic(const httplib::Request& req, httplib::Response& res, ChatRequest request,
                          const model::ElasticKvAdmission& kv_adm);
  void complete_embedding(const httplib::Request& req, httplib::Response& res, ParsedEmbeddingRequest request);
  Json model_card() const;
  Json supported_kv_cache_modes_json() const;
  Json personas_list() const;
  Json policy_snapshot_json() const;
  Json loop_guard_stats_json() const;
  Json dual_polarity_snapshot_json() const;
  Json lfg_bestfit_status_snapshot_json(bool ledger_loaded, bool ledger_chain_ok) const;
  std::shared_ptr<model::TokenMasker> build_request_logit_masker(const ChatRequest& request) const;
  bool validate_lfg_json_format(std::string_view content, const text::JsonFormatSpec& spec) const;
  model::PolicyCapabilities effective_policy_capabilities(bool verifiable_request) const;
  void handle_get_policy(const httplib::Request& req, httplib::Response& res);
  void handle_post_policy(const httplib::Request& req, httplib::Response& res);
  void handle_post_dual_polarity_positive(const httplib::Request& req, httplib::Response& res);
  void handle_post_dual_polarity_tombstone(const httplib::Request& req, httplib::Response& res);
  void handle_post_dual_polarity_retry(const httplib::Request& req, httplib::Response& res);
  void handle_post_dual_polarity_scope_reset(const httplib::Request& req, httplib::Response& res);
  void attach_dual_polarity_to_request(const httplib::Request& req, ChatRequest& request);
  void record_dual_polarity_request_stats(const model::NgramDraftTelemetry& tel);
  void handle_get_pack(const httplib::Request& req, httplib::Response& res);
  void handle_post_pack(const httplib::Request& req, httplib::Response& res);
  void handle_delete_pack(const httplib::Request& req, httplib::Response& res);
  PackRuntimeStatus install_prepared_pack(PreparedDropinPack&& prepared);
  PackRuntimeStatus clear_pack_atomic();
  PackRuntimeStatus pack_status_snapshot() const;
  PackRuntimeStatus pack_status_snapshot_locked() const;
  void resolve_request_policies(const httplib::Request& req, ChatRequest& request);
  void record_loop_stats(const model::LoopDetectorConfig& cfg, int tokens_generated,
                         const std::optional<model::LoopWitness>& witness, int job_events, int job_bans,
                         int job_rollbacks, int tool_hits);

  model::Generator& generator_;
  // Live per-request counters behind GET /stats (the dashboard's live token counter).
  struct LiveRequest {
    int prompt_tokens = 0;
    int max_tokens = 0;
    int generated = 0;
    bool first_token = false;
    std::chrono::system_clock::time_point started;         // epoch, for the JSON
    std::chrono::steady_clock::time_point started_steady;   // elapsed_s, immune to wall-clock jumps
  };
  void live_begin(const std::string& id, int prompt_tokens, int max_tokens);
  void live_update(const std::string& id, int generated, bool first_token);
  void live_end(const std::string& id, int generated);
  Json live_stats();

  const text::ChatFormat& fmt_;
  const std::string model_id_;
  const std::string model_family_;
  const int max_model_len_;
  const int dense_max_model_len_;
  const bool elastic_kv_enabled_;
  const std::string server_kv_mode_;
  const model::KvCacheMode kv_cache_mode_;
  const std::vector<model::KvCacheMode> supported_kv_cache_modes_;
  const int loop_passes_;
  const model::LoopCdMode loopcd_mode_;
  const model::NgramDraftPolicy ngram_draft_policy_;
  const std::string backend_name_;
  const std::string device_arch_;
  const std::optional<std::string> content_sha256_;
  const bool supports_logit_masker_;
  const bool supports_audio_;
  const bool is_encoder_only_;
  const bool supports_embeddings_;
  const bool supports_qsa_widen_;
  const bool supports_ple_overlay_;
  const bool supports_kv_rollback_;
  const bool supports_ngram_draft_;
  model::PolicyLayer cli_policy_defaults_;  // guarded by policy_mu_ after construction
  const bool cli_ngram_draft_explicit_ = false;
  const model::LoopDetectorConfig cli_loop_guard_defaults_;
  DropinPackOptions pack_options_;
  // Lock ordering: pack_op_mu_ -> policy_mu_ -> (generator_, verified_ledger_). Never invert.
  mutable std::mutex pack_op_mu_;
  mutable std::mutex policy_mu_;
  PackRuntimeStatus pack_state_{};
  // Independent user Verified Ledger entries (from --verified-ledger or POST /v1/ledger/sync),
  // guarded by policy_mu_, so loading or deleting a pack never wipes user-owned ledger state.
  std::vector<ledger::VerifiedLedgerEntry> user_ledger_backup_;
  std::string bound_host_;
  model::PolicyLayer runtime_policy_overrides_;
  std::optional<model::LoopAction> runtime_loop_action_;
  std::optional<int> runtime_loop_max_period_;
  std::optional<bool> runtime_loop_strict_5gram_;
  std::optional<bool> runtime_loop_simhash_;
  model::LoopGuardAggregateStats loop_guard_stats_{};
  std::optional<model::LoopWitness> last_loop_witness_;
  struct DualPolarityAggregateStats {
    std::uint64_t requests_served = 0;
    std::uint64_t requests_with_tombstone_hits = 0;
    std::uint64_t tokens_masked_total = 0;
    std::uint64_t positive_accepted_tokens_total = 0;
    std::uint64_t verify_steps_saved_total = 0;
  };
  std::string dual_polarity_tokenizer_sha256_;
  std::shared_ptr<model::NgramCorpusRing> dual_polarity_ring_;  // guarded by policy_mu_
  DualPolarityAggregateStats dual_polarity_agg_{};              // guarded by policy_mu_
  const int embedding_dim_;
  const int tap_embedding_dim_;
  const int num_tap_layers_;
  const std::vector<int> matryoshka_dims_;
  const std::map<std::string, std::string> embedding_prompt_prefixes_;
  const bool has_platos_key_;
  const int platos_key_out_dim_;
  const std::string platos_key_tap_spec_;
  const std::shared_ptr<const PlatosKey> platos_key_;
  const model::Sampling sampling_defaults_;
  const ImageOptions image_options_;
  const std::shared_ptr<const persona::PersonaCatalog> personas_;
  const std::string cache_namespace_header_;
  bool warm_start_ = false;
  int warm_start_tokens_ = 0;
  const int64_t created_;
  engine::Scheduler scheduler_;
  TandemOptions tandem_;
  AutoScaleOptions auto_scale_;
  LfgBestFitOptions lfg_bestfit_;
  std::string lfg_hop_token_;                      // random per-server 128-bit hex self-loop guard
  LfgBestFitAggregateStats lfg_bestfit_stats_{};   // guarded by policy_mu_
  std::shared_ptr<VerifiedLedgerBridge> verified_ledger_;
  std::string deep_model_id_;
  std::string deep_model_family_;
  int deep_max_model_len_ = 0;
  bool deep_supports_images_ = false;
  bool deep_supports_logit_masker_ = false;
  std::unique_ptr<engine::Scheduler> deep_scheduler_;
  httplib::Server server_;
  mutable std::mutex live_mu_;
  std::unordered_map<std::string, LiveRequest> live_;
  long long live_requests_ = 0;
  long long live_prompt_tokens_ = 0;
  long long live_output_tokens_ = 0;
  int port_ = 0;
  std::thread thread_;
};

}  // namespace ingine::serve
