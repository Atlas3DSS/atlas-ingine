#include "engine/scheduler.h"

#include "engine/log.h"

#if !defined(_WIN32)
#include <cxxabi.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <random>
#include <span>
#include <typeinfo>
#include <utility>

namespace ingine::engine {
namespace {

// uuid.uuid4().hex: 32 random hex digits.
std::string random_hex32() {
  thread_local std::mt19937_64 rng{std::random_device{}() ^ (uint64_t(std::random_device{}()) << 32)};
  char buf[33];
  std::snprintf(buf, sizeof buf, "%016llx%016llx", static_cast<unsigned long long>(rng()),
                static_cast<unsigned long long>(rng()));
  return buf;
}

std::string type_name(const std::exception& e) {
#if !defined(_WIN32)
  int status = 0;
  char* name = abi::__cxa_demangle(typeid(e).name(), nullptr, nullptr, &status);
  std::string out = status == 0 && name ? name : typeid(e).name();
  std::free(name);
  return out;
#else
  std::string out = typeid(e).name();
  if (out.rfind("class ", 0) == 0) {
    out.erase(0, 6);
  } else if (out.rfind("struct ", 0) == 0) {
    out.erase(0, 7);
  }
  return out;
#endif
}

}  // namespace

Job::Job(std::vector<int32_t> prompt_ids_, int max_new_tokens_, model::Sampling sampling_,
         std::vector<model::PromptImage> images_, int root_prefix_tokens_, std::string cache_namespace_,
         bool bypass_prefix_cache_, int pre_think_prefix_tokens_, std::optional<QsaWidenJobConfig> qsa_widen_)
    : id("chatcmpl-" + random_hex32()),
      prompt_ids(std::move(prompt_ids_)),
      images(std::move(images_)),
      root_prefix_tokens(root_prefix_tokens_),
      pre_think_prefix_tokens(pre_think_prefix_tokens_),
      cache_namespace(std::move(cache_namespace_)),
      bypass_prefix_cache(bypass_prefix_cache_),
      max_new_tokens(max_new_tokens_),
      sampling(sampling_),
      qsa_widen(std::move(qsa_widen_)),
      t_submit(Clock::now()) {}

std::optional<Clock::time_point> Job::t_start() const {
  std::lock_guard lock(mutex_);
  return t_start_;
}

std::optional<model::GenerateStats> Job::prefill_stats() const {
  std::lock_guard lock(mutex_);
  return prefill_stats_;
}

std::optional<model::GenerateStats> Job::wait_prefill_stats() const {
  std::unique_lock lock(mutex_);
  cv_.wait(lock, [&] { return prefill_stats_.has_value() || finished_ || failure_.has_value(); });
  return prefill_stats_;
}

std::optional<model::GenerateStats> Job::wait_final_stats() const {
  std::unique_lock lock(mutex_);
  cv_.wait(lock, [&] { return finished_ || failure_.has_value(); });
  return prefill_stats_;
}

std::optional<QsaWidenAuditTrace> Job::qsa_widen_trace() const {
  std::lock_guard lock(mutex_);
  return qsa_widen_trace_;
}

void Job::set_qsa_widen_trace(QsaWidenAuditTrace trace) {
  std::lock_guard lock(mutex_);
  qsa_widen_trace_ = std::move(trace);
}

std::optional<model::LoopWitness> Job::loop_witness() const {
  std::lock_guard lock(mutex_);
  return loop_witness_;
}

int Job::loop_events() const {
  std::lock_guard lock(mutex_);
  return loop_events_;
}

int Job::loop_bans_applied() const {
  std::lock_guard lock(mutex_);
  return loop_bans_applied_;
}

int Job::loop_rollbacks_applied() const {
  std::lock_guard lock(mutex_);
  return loop_rollbacks_applied_;
}

bool Job::stopped_by_loop() const {
  std::lock_guard lock(mutex_);
  return stopped_by_loop_;
}

void Job::record_loop_telemetry(const model::LoopWitness& witness, int events, int bans, int rollbacks,
                                bool stopped_by_loop) {
  std::lock_guard lock(mutex_);
  loop_witness_ = witness;
  loop_events_ = std::max(loop_events_, events);
  loop_bans_applied_ = std::max(loop_bans_applied_, bans);
  loop_rollbacks_applied_ = std::max(loop_rollbacks_applied_, rollbacks);
  stopped_by_loop_ = stopped_by_loop_ || stopped_by_loop;
}

JobBatch Job::take(Clock::duration timeout) {
  std::unique_lock lock(mutex_);
  cv_.wait_for(lock, timeout, [&] { return !tokens_.empty() || failure_ || end_; });
  JobBatch batch;
  // Reserve both outgoing vectors BEFORE mutating or clearing either source queue so OOM never
  // discards already-committed tokens while leaving logprobs behind.
  batch.tokens.reserve(tokens_.size());
  if (!logprobs_.empty()) batch.logprobs.reserve(logprobs_.size());
  batch.tokens.assign(tokens_.begin(), tokens_.end());
  tokens_.clear();
  if (!logprobs_.empty()) {
    for (auto& lp : logprobs_) batch.logprobs.push_back(std::move(lp));
    logprobs_.clear();
  }
  // The failure and the end are reported once, after every token pushed before them.
  batch.failure = std::exchange(failure_, std::nullopt);
  batch.end = std::exchange(end_, false);
  return batch;
}

void Job::started() {
  std::lock_guard lock(mutex_);
  t_start_ = Clock::now();
}

void Job::set_prefill_stats(model::GenerateStats stats) {
  {
    std::lock_guard lock(mutex_);
    prefill_stats_ = std::move(stats);
  }
  cv_.notify_all();
}

void Job::reserve_output(std::size_t extra_tokens, std::size_t extra_logprobs) {
  std::lock_guard lock(mutex_);
  if (extra_tokens > 0 && tokens_.capacity() - tokens_.size() < extra_tokens) {
    const std::size_t need = tokens_.size() + extra_tokens;
    const std::size_t grown =
        (tokens_.capacity() <= (~std::size_t{0} / 2u)) ? (tokens_.capacity() * 2u) : need;
    tokens_.reserve(std::max(need, grown));
  }
  if (extra_logprobs > 0 && logprobs_.capacity() - logprobs_.size() < extra_logprobs) {
    const std::size_t need = logprobs_.size() + extra_logprobs;
    const std::size_t grown =
        (logprobs_.capacity() <= (~std::size_t{0} / 2u)) ? (logprobs_.capacity() * 2u) : need;
    logprobs_.reserve(std::max(need, grown));
  }
}

void Job::push(const std::vector<int32_t>& tokens, std::vector<model::TokenLogprob> logprobs) {
  if (tokens.empty()) return;
  {
    std::lock_guard lock(mutex_);
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    for (auto& lp : logprobs) logprobs_.push_back(std::move(lp));
  }
  cv_.notify_all();
}

void Job::push_prepared_noexcept(const int32_t* tokens, std::size_t n_tokens,
                                 std::vector<model::TokenLogprob>& logprobs) noexcept {
  if (!tokens || n_tokens == 0) return;
  {
    std::lock_guard lock(mutex_);
    // Caller pre-reserved capacity via reserve_output() BEFORE decode; Job::take() clears without shrinking.
    const std::size_t tok_room = tokens_.capacity() - tokens_.size();
    const std::size_t tok_take = std::min(n_tokens, tok_room);
    for (std::size_t k = 0; k < tok_take; ++k) tokens_.push_back(tokens[k]);
    const std::size_t lp_room = logprobs_.capacity() - logprobs_.size();
    const std::size_t lp_take = std::min(logprobs.size(), lp_room);
    for (std::size_t k = 0; k < lp_take; ++k) logprobs_.push_back(std::move(logprobs[k]));
  }
  logprobs.clear();
  cv_.notify_all();
}

void Job::fail(std::string message) {
  {
    std::lock_guard lock(mutex_);
    failure_ = std::move(message);
  }
  cv_.notify_all();
}

void Job::finish() {
  {
    std::lock_guard lock(mutex_);
    end_ = true;
    finished_ = true;
  }
  cv_.notify_all();
}

EmbeddingJob::EmbeddingJob(model::EmbeddingRequest request_)
    : id("embd-" + random_hex32()), request(std::move(request_)), t_submit(Clock::now()) {}

std::optional<Clock::time_point> EmbeddingJob::t_start() const {
  std::lock_guard lock(mutex_);
  return t_start_;
}

bool EmbeddingJob::wait(Clock::duration timeout) const {
  std::unique_lock lock(mutex_);
  return cv_.wait_for(lock, timeout, [&] { return done_; });
}

bool EmbeddingJob::done() const {
  std::lock_guard lock(mutex_);
  return done_;
}

void EmbeddingJob::started() {
  std::lock_guard lock(mutex_);
  t_start_ = Clock::now();
}

void EmbeddingJob::complete(model::EmbeddingResult result) {
  {
    std::lock_guard lock(mutex_);
    result_ = std::move(result);
    done_ = true;
  }
  cv_.notify_all();
}

void EmbeddingJob::fail(std::string message) {
  {
    std::lock_guard lock(mutex_);
    failure_ = std::move(message);
    done_ = true;
  }
  cv_.notify_all();
}

Scheduler::Scheduler(model::Generator& generator, std::vector<int32_t> stop_ids, int max_queue,
                     model::StopChannelConfig stop_channel)
    : generator_(generator),
      stop_list_(std::move(stop_ids)),
      stop_ids_(stop_list_.begin(), stop_list_.end()),
      stop_channel_(stop_channel),
      max_queue_(max_queue),
      max_batch_(std::max(1, generator.max_batch_size())),
      thread_([this] {
        if (max_batch_ > 1) loop_batched();
        else loop();
      }) {}

Scheduler::~Scheduler() { close(); }

bool Scheduler::submit(std::shared_ptr<Job> job) {
  {
    std::lock_guard lock(mutex_);
    const int cap = max_batch_ + max_queue_;
    if (closed_ || int(waiting_.size()) + int(active_.size()) >= cap) return false;
    waiting_.push_back(std::move(job));
  }
  cv_.notify_all();
  return true;
}

void Scheduler::withdraw(const std::shared_ptr<Job>& job) {
  job->cancel();
  std::lock_guard lock(mutex_);
  auto it = std::find(waiting_.begin(), waiting_.end(), job);
  if (it != waiting_.end()) waiting_.erase(it);
}

bool Scheduler::submit_embedding(std::shared_ptr<EmbeddingJob> job) {
  {
    std::lock_guard lock(mutex_);
    const int cap = std::max(1, max_queue_ + 1);
    if (closed_ || int(embed_waiting_.size()) + (embed_running_ ? 1 : 0) >= cap) return false;
    embed_waiting_.push_back(std::move(job));
  }
  cv_.notify_all();
  return true;
}

void Scheduler::withdraw_embedding(const std::shared_ptr<EmbeddingJob>& job) {
  job->cancel();
  std::lock_guard lock(mutex_);
  auto it = std::find(embed_waiting_.begin(), embed_waiting_.end(), job);
  if (it != embed_waiting_.end()) embed_waiting_.erase(it);
}

SchedulerStats Scheduler::stats() const {
  std::lock_guard lock(mutex_);
  const int act = int(active_.size());
  return {int(waiting_.size()), act > 0 || embed_running_, act, max_batch_, max_queue_,
          int(embed_waiting_.size()), embed_running_};
}

void Scheduler::close() {
  {
    std::lock_guard lock(mutex_);
    closed_ = true;
    for (auto& job : waiting_) {
      job->cancel();
      job->fail("server shutting down");
      job->finish();
    }
    waiting_.clear();
    for (auto& job : active_) job->cancel();
    for (auto& ejob : embed_waiting_) {
      ejob->cancel();
      ejob->fail("server shutting down");
    }
    embed_waiting_.clear();
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void Scheduler::loop() {
  bool prefer_embed = false;
  for (;;) {
    std::shared_ptr<Job> chat_job;
    std::shared_ptr<EmbeddingJob> embed_job;
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [&] { return !waiting_.empty() || !embed_waiting_.empty() || closed_; });
      if (closed_) return;
      // Fair alternation whenever both chat and embedding queues have waiting work so neither starves.
      const bool take_embed = !embed_waiting_.empty() && (waiting_.empty() || prefer_embed);
      if (take_embed) {
        embed_job = embed_waiting_.front();
        embed_waiting_.pop_front();
        embed_running_ = true;
        prefer_embed = false;
      } else {
        chat_job = waiting_.front();
        waiting_.pop_front();
        active_.push_back(chat_job);
        prefer_embed = true;
      }
    }
    if (embed_job) {
      run_embedding(*embed_job);
      std::lock_guard lock(mutex_);
      embed_running_ = false;
    } else {
      run(*chat_job);
      chat_job->finish();
      std::lock_guard lock(mutex_);
      active_.clear();
    }
  }
}

void Scheduler::loop_batched() {
  struct SlotEntry {
    std::shared_ptr<Job> job;
    int slot = -1;
    int32_t last_token = 0;
    int generated = 0;
    int max_new_tokens = 0;
    model::StopChannelTracker stop_tracker{};
    std::shared_ptr<std::vector<model::TokenLogprob>> pending_lps;
    model::ExactTokenLoopDetector loop_detector{};
    int loop_events = 0;
    // Pre-allocated at slot admission so decode/OOM retirement is 100% allocation-free even if round prep throws.
    std::string fallback_step_err = "generation failed: batched step failed";
    std::string fallback_post_commit_err = "generation failed: BatchPostCommitError";
  };
  struct PrefillEntry {
    std::shared_ptr<Job> job;
    int slot = -1;
    int max_new_tokens = 0;
    std::shared_ptr<std::vector<model::TokenLogprob>> pending_lps;
    std::string fallback_prefill_err = "generation failed: chunked prefill failed";
  };
  auto drain_slot_lps = [](const std::shared_ptr<std::vector<model::TokenLogprob>>& q, std::size_t count) {
    std::vector<model::TokenLogprob> out;
    if (!q || q->empty() || count == 0) return out;
    const std::size_t n_take = std::min(count, q->size());
    out.reserve(n_take);
    for (std::size_t k = 0; k < n_take; ++k) {
      out.push_back(std::move((*q)[k]));
    }
    if (n_take == q->size()) {
      q->clear();
    } else {
      q->erase(q->begin(), q->begin() + std::ptrdiff_t(n_take));
    }
    return out;
  };
  const bool chunked_prefill = generator_.supports_chunked_prefill();
  std::vector<SlotEntry> live;
  std::vector<PrefillEntry> prefilling;
  live.reserve(std::size_t(max_batch_));
  prefilling.reserve(std::size_t(max_batch_));
  {
    std::lock_guard lock(mutex_);
    active_.reserve(std::size_t(max_batch_));
  }

  auto remove_active_job = [&](const std::shared_ptr<Job>& job) {
    std::lock_guard lock(mutex_);
    auto it = std::find(active_.begin(), active_.end(), job);
    if (it != active_.end()) active_.erase(it);
  };

  auto retire = [&](SlotEntry& e) {
    if (e.slot >= 0) {
      generator_.release_slot(e.slot);
      e.slot = -1;
    }
    e.job->finish();
    remove_active_job(e.job);
  };

  auto retire_prefill = [&](PrefillEntry& p) {
    if (p.slot >= 0) {
      generator_.release_slot(p.slot);
      p.slot = -1;
    }
    p.job->finish();
    remove_active_job(p.job);
  };

  auto log_prefill_done = [&](const Job& job, int slot, const model::GenerateStats& st) {
    const int recomputed = std::max(0, st.prompt_tokens - std::clamp(st.reused_tokens, 0, st.prompt_tokens));
    const std::string restored_str = st.restored_bytes ? std::to_string(*st.restored_bytes) : std::string("n/a");
    server_log().info("{}: slot={} reuse={} reused={} recomputed={} restored_bytes={} prefill={:.3f}s", job.id, slot,
                      model::to_string(st.reuse), st.reused_tokens, recomputed, restored_str, st.prefill_seconds);
    if (!job.images.empty()) {
      server_log().info("{}: images={} image_tokens={} encoded={} vit={:.3f}s", job.id, job.images.size(),
                        st.image_tokens, st.images_encoded, st.vision_seconds);
    }
  };

  for (;;) {
    // 1. Check shutdown & retire any cancelled active/prefilling slots immediately.
    bool shutting_down = false;
    {
      std::lock_guard lock(mutex_);
      shutting_down = closed_;
    }
    if (shutting_down) {
      for (auto& e : live) retire(e);
      live.clear();
      for (auto& p : prefilling) retire_prefill(p);
      prefilling.clear();
      return;
    }
    for (auto it = live.begin(); it != live.end();) {
      if (it->job->cancelled()) {
        retire(*it);
        it = live.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = prefilling.begin(); it != prefilling.end();) {
      if (it->job->cancelled()) {
        retire_prefill(*it);
        it = prefilling.erase(it);
      } else {
        ++it;
      }
    }

    // 2. Admit newly arrived waiting jobs into free slots (new requests join mid-generation or mid-prefill).
    while (int(live.size() + prefilling.size()) < max_batch_) {
      std::shared_ptr<Job> candidate;
      bool need_admit_check = false;
      {
        std::lock_guard lock(mutex_);
        if (closed_ || waiting_.empty()) break;
        const auto& front = waiting_.front();
        if (front->cancelled()) {
          candidate = front;
          waiting_.pop_front();
        } else if (!live.empty() || !prefilling.empty()) {
          candidate = front;
          need_admit_check = true;
        } else {
          candidate = front;
          active_.push_back(candidate);
          waiting_.pop_front();
        }
      }
      if (!need_admit_check && candidate->cancelled()) {
        candidate->finish();
        continue;
      }
      if (need_admit_check) {
        // Perform prompt-aware admission check OUTSIDE mutex_ and inside a per-job try/catch so any
        // exception fails only `candidate` while active live slots and subsequent waiting jobs continue.
        const int cn = int(candidate->prompt_ids.size());
        int c_eff = candidate->max_new_tokens;
        if (!candidate->sampling.forced.empty()) c_eff = std::min(c_eff, int(candidate->sampling.forced.size()));
        const int max_len = generator_.max_model_len();
        if (cn + c_eff > max_len) c_eff = std::max(0, max_len - cn);
        bool admitted = false;
        std::optional<std::string> admit_err;
        try {
          admitted = generator_.can_admit_slot(
              model::Prompt{candidate->prompt_ids, candidate->images, candidate->root_prefix_tokens,
                            candidate->cache_namespace, candidate->bypass_prefix_cache,
                            candidate->pre_think_prefix_tokens},
              c_eff, candidate->sampling);
        } catch (const std::exception& e) {
          server_log().error("admission check failed: {}: {}", type_name(e), e.what());
          admit_err = "generation failed: " + type_name(e) + ": " + e.what();
        } catch (...) {
          server_log().error("admission check failed: unknown exception");
          admit_err = "generation failed: unknown exception";
        }
        if (admit_err) {
          bool owned = false;
          {
            std::lock_guard lock(mutex_);
            auto it = std::find(waiting_.begin(), waiting_.end(), candidate);
            if (it != waiting_.end()) {
              waiting_.erase(it);
              owned = true;
            }
          }
          if (owned) {
            candidate->fail(*admit_err);
            candidate->finish();
          }
          continue;
        }
        if (!admitted) break;  // wait until an active slot frees KV pages
        {
          std::lock_guard lock(mutex_);
          if (closed_ || waiting_.empty() || waiting_.front() != candidate) continue;
          if (candidate->cancelled()) {
            waiting_.pop_front();
            candidate->finish();
            continue;
          }
          active_.push_back(candidate);
          waiting_.pop_front();
        }
      }
      std::shared_ptr<Job> job = std::move(candidate);
      job->started();
      const int n = int(job->prompt_ids.size());
      int eff_max = job->max_new_tokens;
      if (!job->sampling.forced.empty()) eff_max = std::min(eff_max, int(job->sampling.forced.size()));
      const int max_len = generator_.max_model_len();
      if (n + eff_max > max_len) eff_max = max_len - n;
      std::string admission_fallback_err;
      try {
        admission_fallback_err = "generation failed: slot admission failed";
        if (eff_max <= 0) {
          throw std::invalid_argument("prompt of " + std::to_string(n) + " tokens does not fit max_ctx " +
                                      std::to_string(max_len));
        }
        model::Prompt prompt{job->prompt_ids, job->images, job->root_prefix_tokens, job->cache_namespace,
                             job->bypass_prefix_cache, job->pre_think_prefix_tokens};
        model::Sampling eff_sampling = job->sampling;
        std::shared_ptr<std::vector<model::TokenLogprob>> pending_lps;
        if (eff_sampling.logprobs) {
          pending_lps = std::make_shared<std::vector<model::TokenLogprob>>();
          pending_lps->reserve(static_cast<std::size_t>(model::BatchSlotResult::kMaxTokens));
          eff_sampling.on_logprob = [q = pending_lps](model::TokenLogprob lp) { q->push_back(std::move(lp)); };
        }
        if (chunked_prefill) {
          const int slot = generator_.begin_slot_prefill(prompt, eff_max, eff_sampling);
          if (slot < 0) {
            std::lock_guard lock(mutex_);
            auto it = std::find(active_.begin(), active_.end(), job);
            if (it != active_.end()) active_.erase(it);
            if (!closed_) waiting_.push_front(std::move(job));
            else {
              job->fail("server shutting down");
              job->finish();
            }
            break;
          }
          struct PrefillSlotGuard {
            model::Generator* gen = nullptr;
            int slot = -1;
            void release() noexcept { slot = -1; }
            ~PrefillSlotGuard() {
              if (gen && slot >= 0) gen->release_slot(slot);
            }
          } pslot_guard{&generator_, slot};
          const int admitted_max = std::max(1, std::min(eff_max, generator_.slot_max_new_tokens(slot, eff_max)));
          // Construct PrefillEntry fallback string and reserve storage BEFORE moving `job`.
          PrefillEntry pentry;
          pentry.slot = slot;
          pentry.max_new_tokens = admitted_max;
          prefilling.reserve(prefilling.size() + 1u);
          pentry.job = std::move(job);
          pentry.pending_lps = std::move(pending_lps);
          prefilling.push_back(std::move(pentry));
          pslot_guard.release();
          continue;
        }
        int32_t first_tok = 0;
        model::GenerateStats st;
        const int slot = generator_.start_slot(prompt, eff_max, eff_sampling, first_tok, st);
        if (slot < 0) {
          // Put back at front of queue; retry after next step frees resources.
          std::lock_guard lock(mutex_);
          auto it = std::find(active_.begin(), active_.end(), job);
          if (it != active_.end()) active_.erase(it);
          if (!closed_) waiting_.push_front(std::move(job));
          else {
            job->fail("server shutting down");
            job->finish();
          }
          break;
        }
        struct SlotGuard {
          model::Generator* gen = nullptr;
          int slot = -1;
          void release() noexcept { slot = -1; }
          ~SlotGuard() {
            if (gen && slot >= 0) gen->release_slot(slot);
          }
        } slot_guard{&generator_, slot};
        job->set_prefill_stats(st);
        log_prefill_done(*job, slot, st);
        if (job->cancelled()) {
          job->finish();
          remove_active_job(job);
          continue;
        }
        const int admitted_max = std::max(1, std::min(eff_max, generator_.slot_max_new_tokens(slot, eff_max)));
        model::StopChannelTracker tracker(job->sampling.stop_channel.enabled() ? job->sampling.stop_channel
                                                                             : stop_channel_);
        tracker.prime(job->prompt_ids);
        model::LoopDetectorConfig lcfg = job->sampling.loop_guard;
        lcfg.backend_supports_ban = false;
        lcfg.backend_supports_rollback = false;
        model::ExactTokenLoopDetector loop_det(lcfg);
        int slot_loop_events = 0;
        bool loop_stopped = false;
        if (lcfg.enabled()) {
          const auto dec =
              loop_det.push(first_tok, model::LoopTokenContext{tracker.in_thinking(), false, false});
          if (dec.triggered) {
            ++slot_loop_events;
            loop_stopped = dec.should_stop;
            job->record_loop_telemetry(dec.witness, slot_loop_events, loop_det.bans_applied(),
                                       loop_det.rollbacks_applied(), loop_stopped);
          }
        }
        job->push({first_tok}, drain_slot_lps(pending_lps, 1));
        if (tracker.should_stop(first_tok, stop_list_) || loop_stopped || admitted_max <= 1 || job->cancelled()) {
          job->finish();
          remove_active_job(job);
        } else {
          // Construct SlotEntry fallback strings and reserve `live` BEFORE moving `job` so OOM leaves
          // `job` intact for the catch handler.
          SlotEntry entry;
          entry.slot = slot;
          entry.last_token = first_tok;
          entry.generated = 1;
          entry.max_new_tokens = admitted_max;
          entry.stop_tracker = tracker;
          entry.loop_events = slot_loop_events;
          live.reserve(live.size() + 1u);
          entry.job = std::move(job);
          entry.pending_lps = std::move(pending_lps);
          entry.loop_detector = std::move(loop_det);
          live.push_back(std::move(entry));
          slot_guard.release();
        }
      } catch (const std::bad_alloc&) {
        if (job) {
          if (admission_fallback_err.empty()) admission_fallback_err = "oom";
          job->fail(std::move(admission_fallback_err));
          job->finish();
          remove_active_job(job);
        }
      } catch (const std::exception& e) {
        try {
          server_log().error("generator failed: {}: {}", type_name(e), e.what());
        } catch (...) {
        }
        if (job) {
          std::string msg;
          try {
            msg = "generation failed: " + type_name(e) + ": " + e.what();
          } catch (...) {
            msg = admission_fallback_err.empty() ? std::string("oom") : std::move(admission_fallback_err);
          }
          job->fail(std::move(msg));
          job->finish();
          remove_active_job(job);
        }
      } catch (...) {
        try {
          server_log().error("generator failed: unknown exception");
        } catch (...) {
        }
        if (job) {
          if (admission_fallback_err.empty()) admission_fallback_err = "oom";
          job->fail(std::move(admission_fallback_err));
          job->finish();
          remove_active_job(job);
        }
      }
    }

    // 2b. Advance ONE prefill chunk on the shortest-remaining prefill slot (SRPT) so cached/short
    // prompts achieve immediate TTFT without head-of-line blocking behind a long cold prefill.
    if (chunked_prefill && !prefilling.empty()) {
      std::size_t best_idx = 0;
      int best_rem = generator_.slot_prefill_remaining_tokens(prefilling[0].slot);
      for (std::size_t i = 1; i < prefilling.size(); ++i) {
        const int rem = generator_.slot_prefill_remaining_tokens(prefilling[i].slot);
        if (rem < best_rem) {
          best_rem = rem;
          best_idx = i;
        }
      }
      PrefillEntry& p = prefilling[best_idx];
      try {
        int32_t first_tok = 0;
        model::GenerateStats st;
        static const int kLivePrefillBudget = []() {
          const char* env = std::getenv("INGINE_PREFILL_LIVE_CHUNK");
          if (!env || !env[0]) return 512;
          char* end = nullptr;
          errno = 0;
          const long v = std::strtol(env, &end, 10);
          while (end && (*end == ' ' || *end == '\t')) ++end;
          if (end == env || !end || *end != '\0' || errno == ERANGE || v < 0 ||
              v > static_cast<long>(std::numeric_limits<int>::max())) {
            return 512;
          }
          return static_cast<int>(v);
        }();
        const int prefill_budget = live.empty() ? 0 : kLivePrefillBudget;
        const bool ready = generator_.step_slot_prefill_budget(p.slot, prefill_budget, first_tok, st);
        if (ready) {
          // Keep `p` intact inside `prefilling[best_idx]` through ALL potentially throwing work so any
          // exception cleanly retires the exact original slot once without touching sibling entries.
          p.job->set_prefill_stats(st);
          log_prefill_done(*p.job, p.slot, st);
          if (p.job->cancelled()) {
            retire_prefill(p);
            prefilling.erase(prefilling.begin() + std::ptrdiff_t(best_idx));
          } else {
            model::StopChannelTracker tracker(p.job->sampling.stop_channel.enabled()
                                                  ? p.job->sampling.stop_channel
                                                  : stop_channel_);
            tracker.prime(p.job->prompt_ids);
            model::LoopDetectorConfig lcfg = p.job->sampling.loop_guard;
            lcfg.backend_supports_ban = false;
            lcfg.backend_supports_rollback = false;
            model::ExactTokenLoopDetector loop_det(lcfg);
            int slot_loop_events = 0;
            bool loop_stopped = false;
            if (lcfg.enabled()) {
              const auto dec =
                  loop_det.push(first_tok, model::LoopTokenContext{tracker.in_thinking(), false, false});
              if (dec.triggered) {
                ++slot_loop_events;
                loop_stopped = dec.should_stop;
                p.job->record_loop_telemetry(dec.witness, slot_loop_events, loop_det.bans_applied(),
                                             loop_det.rollbacks_applied(), loop_stopped);
              }
            }
            p.job->push({first_tok}, drain_slot_lps(p.pending_lps, 1));
            if (tracker.should_stop(first_tok, stop_list_) || loop_stopped || p.max_new_tokens <= 1 ||
                p.job->cancelled()) {
              retire_prefill(p);
              prefilling.erase(prefilling.begin() + std::ptrdiff_t(best_idx));
            } else {
              SlotEntry entry;
              entry.slot = p.slot;
              entry.last_token = first_tok;
              entry.generated = 1;
              entry.max_new_tokens = p.max_new_tokens;
              entry.stop_tracker = tracker;
              entry.loop_events = slot_loop_events;
              live.reserve(live.size() + 1u);
              // Zero-throw commit: transfer ownership to `live` and erase `best_idx` once.
              entry.job = std::move(p.job);
              entry.pending_lps = std::move(p.pending_lps);
              entry.loop_detector = std::move(loop_det);
              p.slot = -1;
              live.push_back(std::move(entry));
              prefilling.erase(prefilling.begin() + std::ptrdiff_t(best_idx));
            }
          }
        }
      } catch (const std::bad_alloc&) {
        p.job->fail(std::move(p.fallback_prefill_err));
        try {
          retire_prefill(p);
        } catch (...) {
          p.slot = -1;
          p.job->finish();
          remove_active_job(p.job);
        }
        prefilling.erase(prefilling.begin() + std::ptrdiff_t(best_idx));
      } catch (const std::exception& e) {
        try {
          server_log().error("chunked prefill failed: {}: {}", type_name(e), e.what());
        } catch (...) {
        }
        std::string msg;
        try {
          msg = "generation failed: " + type_name(e) + ": " + e.what();
        } catch (...) {
          msg = std::move(p.fallback_prefill_err);
        }
        p.job->fail(std::move(msg));
        try {
          retire_prefill(p);
        } catch (...) {
          p.slot = -1;
          p.job->finish();
          remove_active_job(p.job);
        }
        prefilling.erase(prefilling.begin() + std::ptrdiff_t(best_idx));
      } catch (...) {
        try {
          server_log().error("chunked prefill failed: unknown exception");
        } catch (...) {
        }
        p.job->fail(std::move(p.fallback_prefill_err));
        try {
          retire_prefill(p);
        } catch (...) {
          p.slot = -1;
          p.job->finish();
          remove_active_job(p.job);
        }
        prefilling.erase(prefilling.begin() + std::ptrdiff_t(best_idx));
      }
    }

    // 3. Interleave at most ONE queued zero-KV embedding batch per iteration so active chat slots stay
    // parked untouched in paged KV and always advance at least one batched decode step before another
    // embedding batch runs (prevents starving either chat or embedding traffic).
    {
      std::shared_ptr<EmbeddingJob> embed_job;
      {
        std::lock_guard lock(mutex_);
        if (!closed_ && !embed_waiting_.empty()) {
          embed_job = embed_waiting_.front();
          embed_waiting_.pop_front();
          embed_running_ = true;
        }
      }
      if (embed_job) {
        run_embedding(*embed_job);
        std::lock_guard lock(mutex_);
        embed_running_ = false;
      }
    }

    // 4. Sleep if no active/prefilling sequences and nothing waiting in either queue.
    if (live.empty() && prefilling.empty()) {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [&] { return !waiting_.empty() || !embed_waiting_.empty() || closed_; });
      continue;
    }

    if (live.empty()) continue;

    // 5. Execute batched decode step(s) across all live slots and stream immediately.
    // When chunked prefill is running concurrently, interleave up to 4 decode steps per prefill chunk
    // so live decoding lanes maintain tight ITL without starving long-context prefill progress.
    const int decode_rounds = prefilling.empty() ? 1 : 4;
    for (int round = 0; round < decode_rounds && !live.empty(); ++round) {
      if (round > 0) {
        bool stop_early = false;
        {
          std::lock_guard lock(mutex_);
          stop_early = closed_ || (!waiting_.empty() && int(live.size() + prefilling.size()) < max_batch_);
        }
        if (stop_early) break;
      }
      const bool use_multi = generator_.supports_batched_spec();
      std::vector<model::BatchSlotStep> inputs;
      std::vector<model::BatchSlotResult> multi_out;
      std::vector<int32_t> next_tokens;
      std::vector<bool> post_commit_failed;
      std::vector<SlotEntry> kept;
      std::vector<int32_t> emit_buf;
      std::vector<std::vector<model::TokenLogprob>> prepared_lps;

      auto retire_safe = [&](SlotEntry& entry) noexcept {
        try {
          retire(entry);
        } catch (...) {
          entry.slot = -1;
          entry.job->finish();
          remove_active_job(entry.job);
        }
      };

      bool step_failed_all = false;
      try {
        // Reserve ALL round input, output, logprob, and job-delivery buffers BEFORE decode so neither
        // round preparation nor post-commit delivery of healthy rows can terminate the scheduler on OOM.
        inputs.resize(live.size());
        for (std::size_t i = 0; i < live.size(); ++i) inputs[i] = {live[i].slot, live[i].last_token};
        post_commit_failed.assign(live.size(), false);
        kept.reserve(live.size());
        emit_buf.reserve(model::BatchSlotResult::kMaxTokens);
        prepared_lps.resize(live.size());
        const std::size_t max_emit = use_multi ? static_cast<std::size_t>(model::BatchSlotResult::kMaxTokens) : 1u;
        for (std::size_t i = 0; i < live.size(); ++i) {
          prepared_lps[i].reserve(max_emit);
          if (live[i].pending_lps) {
            const std::size_t need_lp = live[i].pending_lps->size() + max_emit;
            if (live[i].pending_lps->capacity() < need_lp) live[i].pending_lps->reserve(need_lp);
          }
          live[i].job->reserve_output(max_emit, max_emit);
        }
        if (use_multi) {
          multi_out.resize(live.size());
          generator_.step_slots_multi(inputs, multi_out);
        } else {
          next_tokens.assign(live.size(), 0);
          generator_.step_slots(inputs, next_tokens);
        }
      } catch (const model::BatchPostCommitError& e) {
        try {
          server_log().error("batched post-commit slot callback failed: {}", e.what());
        } catch (...) {
        }
        std::string detail;
        try {
          detail = "generation failed: " + type_name(e) + ": " + e.what();
        } catch (...) {
        }
        for (std::size_t i = 0; i < live.size(); ++i) {
          const int sid = live[i].slot;
          if (std::find(e.failed_slots.begin(), e.failed_slots.end(), sid) != e.failed_slots.end()) {
            post_commit_failed[i] = true;
            std::string slot_msg;
            if (!detail.empty()) {
              try {
                slot_msg = detail;
              } catch (...) {
                slot_msg = std::move(live[i].fallback_post_commit_err);
              }
            } else {
              slot_msg = std::move(live[i].fallback_post_commit_err);
            }
            live[i].job->fail(std::move(slot_msg));
            retire_safe(live[i]);
          }
        }
      } catch (const std::bad_alloc&) {
        // Strictly zero-allocation OOM retirement using pre-allocated per-slot fallback strings.
        step_failed_all = true;
        for (std::size_t i = 0; i < live.size(); ++i) {
          live[i].job->fail(std::move(live[i].fallback_step_err));
          retire_safe(live[i]);
        }
        live.clear();
      } catch (const std::exception& e) {
        step_failed_all = true;
        try {
          server_log().error("batched step failed: {}: {}", type_name(e), e.what());
        } catch (...) {
        }
        std::string detail;
        try {
          detail = "generation failed: " + type_name(e) + ": " + e.what();
        } catch (...) {
        }
        for (std::size_t i = 0; i < live.size(); ++i) {
          std::string slot_msg;
          if (!detail.empty()) {
            try {
              slot_msg = detail;
            } catch (...) {
              slot_msg = std::move(live[i].fallback_step_err);
            }
          } else {
            slot_msg = std::move(live[i].fallback_step_err);
          }
          live[i].job->fail(std::move(slot_msg));
          retire_safe(live[i]);
        }
        live.clear();
      } catch (...) {
        step_failed_all = true;
        try {
          server_log().error("batched step failed: unknown exception");
        } catch (...) {
        }
        for (std::size_t i = 0; i < live.size(); ++i) {
          live[i].job->fail(std::move(live[i].fallback_step_err));
          retire_safe(live[i]);
        }
        live.clear();
      }
      if (step_failed_all) break;

      auto drain_slot_lps_into_noexcept = [](const std::shared_ptr<std::vector<model::TokenLogprob>>& q,
                                             std::size_t count,
                                             std::vector<model::TokenLogprob>& dst) noexcept {
        dst.clear();
        if (!q || q->empty() || count == 0) return;
        const std::size_t n_take = std::min({count, q->size(), dst.capacity()});
        for (std::size_t k = 0; k < n_take; ++k) {
          dst.push_back(std::move((*q)[k]));
        }
        if (n_take == q->size()) {
          q->clear();
        } else {
          for (std::size_t k = n_take; k < q->size(); ++k) {
            (*q)[k - n_take] = std::move((*q)[k]);
          }
          q->resize(q->size() - n_take);
        }
      };

      for (std::size_t i = 0; i < live.size(); ++i) {
        if (post_commit_failed[i]) continue;
        SlotEntry& e = live[i];
        if (e.job->cancelled()) {
          retire_safe(e);
          continue;
        }
        if (use_multi) {
          const model::BatchSlotResult& res = multi_out[i];
          emit_buf.clear();
          bool done = false;
          bool loop_failed = false;
          for (int k = 0; k < res.count; ++k) {
            if (e.job->cancelled()) {
              done = true;
              break;
            }
            const int32_t tok = res.tokens[k];
            emit_buf.push_back(tok);
            ++e.generated;
            bool loop_stopped = false;
            if (e.loop_detector.config().enabled()) {
              try {
                const auto dec =
                    e.loop_detector.push(tok, model::LoopTokenContext{e.stop_tracker.in_thinking(), false, false});
                if (dec.triggered) {
                  ++e.loop_events;
                  loop_stopped = dec.should_stop;
                  e.job->record_loop_telemetry(dec.witness, e.loop_events, e.loop_detector.bans_applied(),
                                               e.loop_detector.rollbacks_applied(), loop_stopped);
                }
              } catch (...) {
                loop_failed = true;
                done = true;
                break;
              }
            }
            if (e.stop_tracker.should_stop(tok, stop_list_) || loop_stopped || e.generated >= e.max_new_tokens ||
                e.job->cancelled()) {
              done = true;
              break;
            }
          }
          if (!emit_buf.empty()) {
            drain_slot_lps_into_noexcept(e.pending_lps, emit_buf.size(), prepared_lps[i]);
            if (e.pending_lps) e.pending_lps->clear();
            e.job->push_prepared_noexcept(emit_buf.data(), emit_buf.size(), prepared_lps[i]);
            e.last_token = emit_buf.back();
          }
          if (loop_failed) {
            e.job->fail(std::move(e.fallback_step_err));
            retire_safe(e);
          } else if (done || emit_buf.empty() || e.job->cancelled()) {
            retire_safe(e);
          } else {
            kept.push_back(std::move(e));
          }
        } else {
          const int32_t tok = next_tokens[i];
          emit_buf.clear();
          emit_buf.push_back(tok);
          drain_slot_lps_into_noexcept(e.pending_lps, 1u, prepared_lps[i]);
          e.job->push_prepared_noexcept(emit_buf.data(), 1u, prepared_lps[i]);
          e.last_token = tok;
          ++e.generated;
          bool loop_stopped = false;
          bool loop_failed = false;
          if (e.loop_detector.config().enabled()) {
            try {
              const auto dec =
                  e.loop_detector.push(tok, model::LoopTokenContext{e.stop_tracker.in_thinking(), false, false});
              if (dec.triggered) {
                ++e.loop_events;
                loop_stopped = dec.should_stop;
                e.job->record_loop_telemetry(dec.witness, e.loop_events, e.loop_detector.bans_applied(),
                                             e.loop_detector.rollbacks_applied(), loop_stopped);
              }
            } catch (...) {
              loop_failed = true;
            }
          }
          if (loop_failed) {
            e.job->fail(std::move(e.fallback_step_err));
            retire_safe(e);
          } else if (e.stop_tracker.should_stop(tok, stop_list_) || loop_stopped || e.generated >= e.max_new_tokens ||
                     e.job->cancelled()) {
            retire_safe(e);
          } else {
            kept.push_back(std::move(e));
          }
        }
      }
      live = std::move(kept);
    }
  }
}
void Scheduler::run(Job& job) {
  if (job.cancelled()) return;
  job.started();
  int n = 0;
  std::vector<int32_t> out;
  std::deque<model::TokenLogprob> pending_lps;
  model::Sampling eff_sampling = job.sampling;
  if (eff_sampling.logprobs) {
    eff_sampling.on_logprob = [&](model::TokenLogprob lp) { pending_lps.push_back(std::move(lp)); };
  }
  model::StopChannelTracker stop_tracker(eff_sampling.stop_channel.enabled() ? eff_sampling.stop_channel
                                                                           : stop_channel_);
  stop_tracker.prime(job.prompt_ids);
  const bool run_scheduler_loop_guard = !generator_.handles_loop_guard_internally() && job.sampling.loop_guard.enabled();
  model::LoopDetectorConfig sched_lcfg = job.sampling.loop_guard;
  sched_lcfg.backend_supports_ban = false;
  sched_lcfg.backend_supports_rollback = false;
  if (!run_scheduler_loop_guard) sched_lcfg.mode = model::PolicyMode::ForceOff;
  model::ExactTokenLoopDetector sched_loop_det(sched_lcfg);
  int sched_loop_events = 0;
  const auto on_tokens = [&](std::span<const int32_t> tokens) -> bool {
    out.clear();
    bool more = true;
    for (int32_t tok : tokens) {
      if (job.cancelled()) {
        more = false;
        break;
      }
      out.push_back(tok);
      ++n;
      bool loop_stopped = false;
      if (run_scheduler_loop_guard) {
        const auto dec =
            sched_loop_det.push(tok, model::LoopTokenContext{stop_tracker.in_thinking(), false, false});
        if (dec.triggered) {
          ++sched_loop_events;
          loop_stopped = dec.should_stop;
          job.record_loop_telemetry(dec.witness, sched_loop_events, sched_loop_det.bans_applied(),
                                    sched_loop_det.rollbacks_applied(), loop_stopped);
        }
      }
      if (stop_tracker.should_stop(tok, stop_list_) || loop_stopped || n >= job.max_new_tokens || job.cancelled()) {
        more = false;
        break;
      }
    }
    std::vector<model::TokenLogprob> out_lps;
    if (eff_sampling.logprobs && !pending_lps.empty()) {
      const std::size_t n_take = std::min(out.size(), pending_lps.size());
      out_lps.reserve(n_take);
      for (std::size_t k = 0; k < n_take; ++k) {
        out_lps.push_back(std::move(pending_lps.front()));
        pending_lps.pop_front();
      }
      // Drop any logprobs produced for un-emitted tail tokens in a cancelled/stopped multi-token batch.
      if (out.size() < tokens.size()) {
        const std::size_t drop = std::min(tokens.size() - out.size(), pending_lps.size());
        for (std::size_t k = 0; k < drop; ++k) pending_lps.pop_front();
      }
    }
    job.push(out, std::move(out_lps));
    return more;
  };
  try {
    const model::Prompt prompt{job.prompt_ids, job.images, job.root_prefix_tokens, job.cache_namespace,
                               job.bypass_prefix_cache, job.pre_think_prefix_tokens};
    model::GenerateStats st;
    if (job.qsa_widen.has_value()) {
      std::vector<int32_t> final_tokens;
      QsaWidenAuditTrace trace = generator_.generate_with_qsa_widen(
          prompt, job.max_new_tokens, eff_sampling, stop_list_, job.qsa_widen->is_verifiable,
          job.qsa_widen->detokenize_fn, job.qsa_widen->verifier_fn,
          job.qsa_widen->schedule_override ? &*job.qsa_widen->schedule_override : nullptr,
          &final_tokens, &st);
      job.set_qsa_widen_trace(std::move(trace));
      if (st.loop_witness.has_value()) {
        job.record_loop_telemetry(*st.loop_witness, st.loop_events, st.loop_bans_applied, st.loop_rollbacks_applied,
                                  st.stopped_by_loop);
      }
      job.set_prefill_stats(st);
      if (!final_tokens.empty()) {
        (void)on_tokens(final_tokens);
      }
    } else {
      const auto on_prefill = [&](const model::GenerateStats& pst) { job.set_prefill_stats(pst); };
      st = generator_.generate(prompt, job.max_new_tokens, eff_sampling, stop_list_, on_tokens, on_prefill);
      if (st.loop_witness.has_value()) {
        job.record_loop_telemetry(*st.loop_witness, st.loop_events, st.loop_bans_applied, st.loop_rollbacks_applied,
                                  st.stopped_by_loop);
      }
      job.set_prefill_stats(st);
    }
    // prefix reuse of the prompt: the path, the tokens reused and recomputed, restored bytes, prefill time
    const int recomputed = std::max(0, st.prompt_tokens - std::clamp(st.reused_tokens, 0, st.prompt_tokens));
    const std::string restored_str =
        st.restored_bytes ? std::to_string(*st.restored_bytes) : std::string("n/a");
    server_log().info("{}: reuse={} reused={} recomputed={} restored_bytes={} prefill={:.3f}s", job.id,
                      model::to_string(st.reuse), st.reused_tokens, recomputed, restored_str,
                      st.prefill_seconds);
    if (!job.images.empty()) {  // images: all of the prompt, those the vision tower encoded now, its time
      server_log().info("{}: images={} image_tokens={} encoded={} vit={:.3f}s", job.id, job.images.size(),
                        st.image_tokens, st.images_encoded, st.vision_seconds);
    }
  } catch (const std::exception& e) {  // report to the client instead of killing the worker
    server_log().error("generator failed: {}: {}", type_name(e), e.what());
    job.fail("generation failed: " + type_name(e) + ": " + e.what());
  } catch (...) {
    server_log().error("generator failed: unknown exception");
    job.fail("generation failed: unknown exception");
  }
}

void Scheduler::run_embedding(EmbeddingJob& job) {
  if (job.cancelled()) {
    job.fail("embedding request cancelled");
    return;
  }
  job.started();
  try {
    model::EmbeddingResult res = generator_.embed(job.request);
    job.complete(std::move(res));
  } catch (const std::exception& e) {
    server_log().error("embedding failed: {}: {}", type_name(e), e.what());
    job.fail("embedding failed: " + type_name(e) + ": " + e.what());
  } catch (...) {
    server_log().error("embedding failed: unknown exception");
    job.fail("embedding failed: unknown exception");
  }
}

}  // namespace ingine::engine
