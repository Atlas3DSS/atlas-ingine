// Canned-output generator (mirror of engine/ingine/server.py FakeGenerator) for tests and `ingine-serve --fake`.
#pragma once

#include "ingine/generator.h"
#include "ingine/platos_key.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace ingine::text {
class Tokenizer;
}

namespace ingine::engine {

// Replays canned token ids, honouring max_new_tokens, stop_ids and cancellation. responder(prompt_ids) returns
// the full output as token ids or as text (encoded with added tokens recognised); the default echoes the last
// user message as thinking + answer, or as a tool call when it reads `call NAME {json args}`. calls() records
// every request and how it ended.
class FakeGenerator final : public model::Generator {
 public:
  using Output = std::variant<std::vector<int32_t>, std::string>;
  using Responder = std::function<Output(std::span<const int32_t>)>;
  using LogitsResponder = std::function<std::vector<float>(std::span<const int32_t>, int step, int32_t token_id)>;
  using WidenResponder = std::function<Output(std::span<const int32_t>, int budget_tokens)>;
  // Optional test hook invoked after prompt prefill (before emitting token 0) to populate reuse stats.
  using PrefillStatsFn = std::function<void(std::span<const int32_t>, model::GenerateStats&)>;

  struct Call {
    std::vector<int32_t> prompt_ids;
    int max_new_tokens = 0;
    model::Sampling sampling;
    int images = 0, image_tokens = 0;  // of the prompt
    int root_prefix_tokens = 0;
    std::string cache_namespace;
    bool bypass_prefix_cache = false;
    int pre_think_prefix_tokens = 0;
    int yielded = 0;
    bool cancelled = false;
    bool done = false;
  };

  struct EmbeddingCall {
    std::vector<std::vector<int32_t>> inputs;
    model::EmbeddingPooling pooling = model::EmbeddingPooling::Mean;
    bool normalize = true;
    std::optional<int> tap_layer;
    bool use_platos_key = false;
    std::optional<int> dimensions;
    std::optional<std::string> prompt_name;
    int kv_slots_allocated = 0;
    bool lm_head_skipped = true;
  };

  explicit FakeGenerator(const text::Tokenizer& tokenizer, std::string model_id = "Inkling-2-Mini-fake",
                         int max_model_len = 1 << 20, Responder responder = {}, double token_delay = 0.0,
                         int loop_passes = 3, model::KvCacheMode kv_cache_mode = model::KvCacheMode::PerPass,
                         bool allow_last_full = true);

  std::string model_id() const override { return model_id_; }
  int max_model_len() const override {
    return elastic_kv_enabled_ ? std::max(dense_max_model_len_, elastic_max_model_len_) : max_model_len_;
  }
  bool elastic_kv_enabled() const override { return elastic_kv_enabled_; }
  int dense_max_model_len() const override { return elastic_kv_enabled_ ? dense_max_model_len_ : max_model_len_; }
  model::ElasticKvAdmission check_kv_admission(int prompt_tokens, int max_new_tokens = 1) const override {
    const std::uint64_t avail =
        mock_available_host_ram_bytes_.value_or(model::detect_available_host_ram_bytes());
    return model::evaluate_elastic_kv_admission(prompt_tokens, dense_max_model_len(), max_model_len(),
                                                /*strict_dense=*/!elastic_kv_enabled_, elastic_kv_enabled_, avail,
                                                /*reserve_tokens=*/0, /*prefill_chunk=*/3072, max_new_tokens);
  }
  void configure_elastic_kv(bool enabled, int dense_max_ctx, int elastic_max_ctx = model::kElasticKvDefaultMaxCtx,
                            std::optional<std::uint64_t> mock_available_host_ram_bytes = std::nullopt) {
    elastic_kv_enabled_ = enabled;
    dense_max_model_len_ = dense_max_ctx;
    elastic_max_model_len_ = elastic_max_ctx;
    mock_available_host_ram_bytes_ = mock_available_host_ram_bytes;
    if (!enabled) max_model_len_ = dense_max_ctx;
  }
  std::optional<model::ElasticKvTelemetry> elastic_kv_telemetry() const override {
    std::lock_guard<std::mutex> lk(mutex_);
    return elastic_kv_telemetry_;
  }
  void set_elastic_kv_telemetry(std::optional<model::ElasticKvTelemetry> telemetry) {
    std::lock_guard<std::mutex> lk(mutex_);
    elastic_kv_telemetry_ = std::move(telemetry);
  }
  int loop_passes() const override { return loop_passes_; }
  model::LoopCdMode loopcd_mode() const override { return loopcd_mode_; }
  void set_loopcd_mode(model::LoopCdMode mode) { loopcd_mode_ = mode; }
  model::NgramDraftPolicy ngram_draft_policy() const override { return ngram_draft_cfg_.policy; }
  void set_ngram_draft_config(model::NgramDraftConfig cfg) {
    cfg.validate();
    ngram_draft_cfg_ = cfg;
    if (cfg.enabled()) supports_ngram_draft_ = true;
  }
  void set_logits_responder(LogitsResponder fn) {
    std::lock_guard lock(mutex_);
    logits_responder_ = std::move(fn);
  }
  std::string backend_name() const override { return backend_name_; }
  std::string device_arch() const override { return device_arch_; }
  std::optional<std::string> content_sha256() const override { return content_sha256_; }
  void set_runtime_identity(std::string backend, std::string arch,
                            std::optional<std::string> content_sha256 = std::nullopt) {
    backend_name_ = std::move(backend);
    device_arch_ = std::move(arch);
    content_sha256_ = std::move(content_sha256);
  }
  model::GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens,
                                const model::Sampling& sampling, std::span<const int32_t> stop_ids,
                                const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    return generate(model::Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens, model::PrefillCallback{});
  }
  // Images are recorded, not looked at (their tokens are negative ids, which echo() skips).
  model::GenerateStats generate(const model::Prompt& prompt, int max_new_tokens, const model::Sampling& sampling,
                                std::span<const int32_t> stop_ids,
                                const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    return generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, model::PrefillCallback{});
  }
  model::GenerateStats generate(const model::Prompt& prompt, int max_new_tokens, const model::Sampling& sampling,
                                std::span<const int32_t> stop_ids,
                                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                const model::PrefillCallback& on_prefill) override;
  model::GenerateStats warm_start(const model::Prompt& prompt, const model::Sampling& sampling) override;
  bool supports_images() const override { return supports_images_; }
  bool supports_audio() const override { return supports_audio_; }
  bool is_encoder_only() const override { return is_encoder_only_; }
  bool supports_logit_masker() const override { return supports_logit_masker_; }
  bool supports_kv_rollback() const override { return supports_kv_rollback_; }
  bool supports_ngram_draft() const override {
    std::lock_guard lock(mutex_);
    return supports_ngram_draft_ || ngram_corpus_ring_ != nullptr;
  }
  bool supports_ple_overlay() const override {
    std::lock_guard lock(mutex_);
    return supports_ple_overlay_;
  }
  model::PleOverlayStatus ple_overlay_status() const override {
    std::lock_guard lock(mutex_);
    return ple_overlay_status_;
  }
  model::PleOverlayStatus install_ple_overlay_json(std::string_view json_body) override;
  model::PleOverlayStatus install_ple_overlay_binary(std::span<const std::uint8_t> bytes) override;
  model::PleOverlayStatus clear_ple_overlay() override {
    std::lock_guard lock(mutex_);
    if (!supports_ple_overlay_) {
      throw std::invalid_argument("ple_overlay is not supported by this generator backend");
    }
    ple_overlay_status_.active = false;
    ple_overlay_status_.entry_count = 0;
    ple_overlay_status_.overlay_bytes = 0;
    ple_overlay_status_.serialized_bytes = 0;
    return ple_overlay_status_;
  }
  void set_ngram_corpus_ring(std::shared_ptr<const model::NgramCorpusRing> ring,
                             std::string tokenizer_sha256) override {
    std::lock_guard lock(mutex_);
    ngram_corpus_ring_ = std::move(ring);
    ngram_corpus_tokenizer_sha256_ = std::move(tokenizer_sha256);
  }
  void clear_ngram_corpus_ring() override {
    std::lock_guard lock(mutex_);
    ngram_corpus_ring_.reset();
    ngram_corpus_tokenizer_sha256_.clear();
  }
  std::shared_ptr<const model::NgramCorpusRing> ngram_corpus_ring() const override {
    std::lock_guard lock(mutex_);
    return ngram_corpus_ring_;
  }
  bool handles_loop_guard_internally() const override { return true; }
  std::string model_family() const override { return model_family_; }
  model::KvCacheMode kv_cache_mode() const override { return kv_cache_mode_; }
  std::vector<model::KvCacheMode> supported_kv_cache_modes() const override { return supported_kv_cache_modes_; }
  void set_kv_cache_mode(model::KvCacheMode mode);
  void set_supported_kv_cache_modes(std::vector<model::KvCacheMode> modes) {
    supported_kv_cache_modes_ = std::move(modes);
  }
  void set_model_family(std::string family) { model_family_ = std::move(family); }
  void set_supports_logit_masker(bool enabled) { supports_logit_masker_ = enabled; }
  void set_supports_kv_rollback(bool enabled) { supports_kv_rollback_ = enabled; }
  void set_supports_ngram_draft(bool enabled) {
    std::lock_guard lock(mutex_);
    supports_ngram_draft_ = enabled;
  }
  void set_supports_ple_overlay(bool enabled, bool active = false) {
    std::lock_guard lock(mutex_);
    supports_ple_overlay_ = enabled;
    ple_overlay_status_.supported = enabled;
    ple_overlay_status_.active = enabled && active;
  }
  void set_loop_ban_escape_token(std::optional<int32_t> tok) { loop_ban_escape_token_ = tok; }
  std::uint64_t ngram_draft_calls() const { return ngram_draft_calls_.load(std::memory_order_relaxed); }
  std::uint64_t ple_overlay_calls() const { return ple_overlay_calls_.load(std::memory_order_relaxed); }
  void reset_policy_call_counters() {
    ngram_draft_calls_.store(0, std::memory_order_relaxed);
    ple_overlay_calls_.store(0, std::memory_order_relaxed);
  }
  void set_supports_images(bool enabled) { supports_images_ = enabled; }
  void set_supports_audio(bool enabled) { supports_audio_ = enabled; }
  void set_is_encoder_only(bool enabled) { is_encoder_only_ = enabled; }

  bool supports_embeddings() const override { return supports_embeddings_; }
  int embedding_dim() const override { return embedding_dim_; }
  int tap_embedding_dim() const override { return tap_embedding_dim_ > 0 ? tap_embedding_dim_ : embedding_dim_; }
  int num_tap_layers() const override { return num_tap_layers_; }
  std::vector<int> matryoshka_dims() const override { return matryoshka_dims_; }
  std::map<std::string, std::string> embedding_prompt_prefixes() const override { return embedding_prompt_prefixes_; }
  bool has_platos_key() const override { return platos_key_ != nullptr; }
  int platos_key_out_dim() const override { return platos_key_ ? platos_key_->out_dim() : 0; }
  std::string platos_key_tap_spec() const override { return platos_key_ ? platos_key_->metadata().tap_spec : ""; }
  std::shared_ptr<const PlatosKey> platos_key() const override { return platos_key_; }
  model::EmbeddingResult embed(const model::EmbeddingRequest& req) override;

  void set_supports_embeddings(bool enabled) { supports_embeddings_ = enabled; }
  void set_embedding_dim(int dim) { embedding_dim_ = dim; }
  void set_tap_embedding_dim(int dim) { tap_embedding_dim_ = dim; }
  void set_num_tap_layers(int layers) { num_tap_layers_ = layers; }
  void set_matryoshka_dims(std::vector<int> dims) { matryoshka_dims_ = std::move(dims); }
  void set_embedding_prompt_prefixes(std::map<std::string, std::string> prefixes) {
    embedding_prompt_prefixes_ = std::move(prefixes);
  }
  void set_platos_key(std::shared_ptr<const PlatosKey> key);
  void load_platos_key(const std::filesystem::path& safetensors_path,
                       const std::filesystem::path& metadata_json_path = {});
  std::vector<EmbeddingCall> embedding_calls() const;

  bool supports_qsa_widen() const override { return supports_qsa_widen_; }
  QsaDecodeStats qsa_decode_stats() const override;
  void set_qsa_widen_responder(WidenResponder responder, std::string default_schedule = {});
  QsaWidenAuditTrace generate_with_qsa_widen(
      const model::Prompt& prompt, int max_new_tokens, const model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids, bool is_verifiable,
      const std::function<std::string(std::span<const std::int32_t>)>& detokenize_fn,
      const std::function<QsaVerifyOutcome(const std::string&)>& verifier_fn,
      const QsaWidenSchedule* schedule_override, std::vector<std::int32_t>* out_generated_tokens,
      model::GenerateStats* out_stats) override;

  void set_prefill_stats_hook(PrefillStatsFn hook);
  std::string echo(std::span<const int32_t> prompt_ids) const;
  std::vector<Call> calls() const;
  std::vector<Call> warm_start_calls() const;

 private:
  const text::Tokenizer& tokenizer_;
  std::string model_id_;
  std::string model_family_ = "inkling2";
  int max_model_len_;
  bool elastic_kv_enabled_ = false;
  int dense_max_model_len_ = 0;
  int elastic_max_model_len_ = model::kElasticKvDefaultMaxCtx;
  std::optional<std::uint64_t> mock_available_host_ram_bytes_;
  std::optional<model::ElasticKvTelemetry> elastic_kv_telemetry_;
  int loop_passes_;
  model::LoopCdMode loopcd_mode_ = model::LoopCdMode::Off;
  model::NgramDraftConfig ngram_draft_cfg_;
  std::shared_ptr<const model::NgramCorpusRing> ngram_corpus_ring_;
  std::string ngram_corpus_tokenizer_sha256_;
  LogitsResponder logits_responder_;
  std::string backend_name_;
  std::string device_arch_;
  std::optional<std::string> content_sha256_;
  bool supports_images_ = true;
  bool supports_audio_ = false;
  bool is_encoder_only_ = false;
  bool supports_logit_masker_ = true;
  bool supports_kv_rollback_ = true;
  bool supports_ngram_draft_ = false;
  bool supports_ple_overlay_ = false;
  model::PleOverlayStatus ple_overlay_status_{};
  std::atomic<std::uint64_t> ngram_draft_calls_{0};
  std::atomic<std::uint64_t> ple_overlay_calls_{0};
  std::optional<int32_t> loop_ban_escape_token_;
  bool supports_embeddings_ = true;
  int embedding_dim_ = 64;
  int tap_embedding_dim_ = 0;
  int num_tap_layers_ = 48;
  std::vector<int> matryoshka_dims_;
  std::map<std::string, std::string> embedding_prompt_prefixes_;
  std::shared_ptr<const PlatosKey> platos_key_;
  Responder responder_;
  double token_delay_;
  model::KvCacheMode kv_cache_mode_ = model::KvCacheMode::PerPass;
  std::vector<model::KvCacheMode> supported_kv_cache_modes_ = {model::KvCacheMode::PerPass,
                                                                model::KvCacheMode::LastFull};
  mutable std::mutex mutex_;
  PrefillStatsFn prefill_stats_hook_;
  std::vector<Call> calls_;
  std::vector<Call> warm_start_calls_;
  std::vector<EmbeddingCall> embedding_calls_;
  std::vector<int32_t> warmed_ids_;
  std::string warmed_namespace_;
  std::string warmed_persona_fp_;
  bool supports_qsa_widen_ = false;
  WidenResponder qsa_widen_responder_;
  QsaWidenSchedule qsa_widen_default_schedule_;
  QsaDecodeStats qsa_stats_{};
};

}  // namespace ingine::engine
