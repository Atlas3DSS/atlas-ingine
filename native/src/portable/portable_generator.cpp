#include "portable/portable_generator.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ingine::portable {

PortableGenerator::PortableGenerator(std::unique_ptr<PortableEngine> engine,
                                     std::string model_id,
                                     bool prefix_cache_enabled)
    : engine_(std::move(engine)),
      model_id_(std::move(model_id)),
      prefix_cache_enabled_(prefix_cache_enabled),
      st_(engine_->make_state(engine_->config().max_ctx)) {}

model::KvCacheMode PortableGenerator::kv_cache_mode() const {
  return engine_->config().kv_last_full ? model::KvCacheMode::LastFull : model::KvCacheMode::PerPass;
}

void PortableGenerator::clear_cached_state() noexcept {
  st_.reset();
  state_cacheable_ = false;
  state_namespace_.clear();
}

model::GenerateStats PortableGenerator::generate(
    std::span<const std::int32_t> prompt,
    int max_new_tokens,
    const model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids,
    const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  const model::Prompt p{prompt, {}, 0, {}, false};
  return generate(p, max_new_tokens, sampling, stop_ids, on_tokens, nullptr);
}

model::GenerateStats PortableGenerator::generate(
    const model::Prompt& prompt,
    int max_new_tokens,
    const model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids,
    const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
    const model::PrefillCallback& on_prefill) {
  if (!prompt.images.empty()) {
    throw std::invalid_argument("PortableGenerator does not take images");
  }
  const auto ids = prompt.ids;
  const int n = static_cast<int>(ids.size());
  const int max_len = max_model_len();
  if (n < 1 || n >= max_len) {
    throw std::invalid_argument("prompt length " + std::to_string(n) + " does not fit max_ctx " +
                                std::to_string(max_len));
  }
  if (n + max_new_tokens > max_len) max_new_tokens = max_len - n;
  const int V = engine_->weights().unpadded_vocab_size;
  std::vector<float> logits(static_cast<std::size_t>(V), 0.0f);

  // Honor both global --no-prefix-cache and per-request bypass_prefix_cache for reads AND writes,
  // and scope retained state strictly to prompt.cache_namespace.
  const bool allow_cache = prefix_cache_enabled_ && !prompt.bypass_prefix_cache;
  bool committed_ok = false;
  struct CacheGuard {
    PortableGenerator* self;
    bool allow;
    bool* ok;
    const std::string* ns;
    ~CacheGuard() {
      if (allow && *ok) {
        self->state_cacheable_ = true;
        self->state_namespace_ = *ns;
      } else {
        self->clear_cached_state();
      }
    }
  } guard{this, allow_cache, &committed_ok, &prompt.cache_namespace};

  const auto t0 = std::chrono::steady_clock::now();
  int reused = 0;
  if (allow_cache && state_cacheable_ && state_namespace_ == prompt.cache_namespace &&
      st_.length > 0 && st_.length <= n && static_cast<int>(st_.history_tokens.size()) >= st_.length) {
    bool match = true;
    for (int i = 0; i < st_.length; ++i) {
      if (st_.history_tokens[static_cast<std::size_t>(i)] != ids[static_cast<std::size_t>(i)]) {
        match = false;
        break;
      }
    }
    if (match && (st_.length < n || st_.has_logits)) {
      reused = st_.length;
    } else {
      clear_cached_state();
    }
  } else {
    clear_cached_state();
  }

  if (reused < n) {
    engine_->prefill(st_, ids.subspan(static_cast<std::size_t>(reused)), reused, logits.data());
  } else {
    std::memcpy(logits.data(), st_.last_logits.data(), static_cast<std::size_t>(V) * sizeof(float));
  }
  const auto t1 = std::chrono::steady_clock::now();

  model::GenerateStats stats;
  stats.prompt_tokens = n;
  stats.reused_tokens = reused;
  stats.prefill_seconds = std::chrono::duration<double>(t1 - t0).count();
  stats.reuse = (reused > 0) ? model::Reuse::Extend : model::Reuse::None;
  if (on_prefill) on_prefill(stats);

  PortableSampling ps;
  ps.temperature = sampling.temperature;
  ps.top_k = sampling.top_k;
  ps.top_p = sampling.top_p;
  ps.seed = sampling.seed.value_or(42u);
  ps.banned_tokens = sampling.banned_tokens;
  std::uint64_t rng_ctr = 0;

  model::StopChannelTracker stop_tracker(sampling.stop_channel);
  stop_tracker.prime(ids);
  auto is_stop = [&](std::int32_t tok) {
    return stop_tracker.should_stop(tok, stop_ids);
  };

  const auto td0 = std::chrono::steady_clock::now();
  auto emit_lp = [&](std::int32_t chosen) {
    if (sampling.logprobs && sampling.on_logprob) {
      sampling.on_logprob(model::compute_token_logprob(
          std::span<const float>(logits.data(), static_cast<std::size_t>(V)), chosen, sampling.top_logprobs,
          sampling.banned_tokens));
    }
  };
  std::int32_t tok = engine_->sample_token(logits.data(), V, ps, rng_ctr);
  emit_lp(tok);
  int emitted = 1;
  stats.generated_tokens = 1;
  const std::int32_t first[1] = {tok};
  bool go_on = on_tokens(first);
  while (go_on && emitted < max_new_tokens && !is_stop(tok)) {
    engine_->decode_step(st_, tok, st_.length, logits.data());
    tok = engine_->sample_token(logits.data(), V, ps, rng_ctr);
    emit_lp(tok);
    ++emitted;
    stats.generated_tokens = emitted;
    const std::int32_t out[1] = {tok};
    go_on = on_tokens(out);
  }
  stats.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
  committed_ok = true;
  return stats;
}

}  // namespace ingine::portable
