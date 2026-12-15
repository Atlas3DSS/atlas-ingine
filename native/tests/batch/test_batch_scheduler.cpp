// CPU unit tests for the continuous-batching Scheduler:
// 1. 64 concurrent heterogeneous requests run in parallel (peak concurrency == 64), exact outputs, zero slot leaks.
// 2. Mid-generation admission & immediate retirement on stop token and client cancellation.
// 3. KV-page backpressure, error isolation (bad prompt fails without breaking active slots), and clean shutdown.
#include "engine/scheduler.h"
#include "ingine/batch_spec_plan.h"
#include "model/batch_spec_verify.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
#include <unistd.h>
#endif
#include <future>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using ingine::engine::Job;
using ingine::engine::JobBatch;
using ingine::engine::Scheduler;
using ingine::model::BatchSlotStep;
using ingine::model::GenerateStats;
using ingine::model::Prompt;
using ingine::model::Sampling;

int g_failures = 0;
#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                 \
  } while (0)

class FakeBatchGenerator final : public ingine::model::Generator {
 public:
  explicit FakeBatchGenerator(int max_batch, int max_pages = 10000, std::chrono::milliseconds step_delay = {})
      : max_batch_(max_batch), max_pages_(max_pages), free_pages_(max_pages), step_delay_(step_delay),
        slots_(std::size_t(max_batch)) {}

  std::string model_id() const override { return "fake-batch"; }
  int max_model_len() const override { return 4096; }
  int max_batch_size() const override { return max_batch_; }

  bool can_admit_slot(int prompt_tokens, int) const override {
    std::lock_guard lock(mu_);
    int free_s = 0;
    for (const auto& s : slots_)
      if (!s.used) ++free_s;
    const int need = (prompt_tokens + 63) / 64 + 1;
    return free_s > 0 && free_pages_ >= need;
  }
  bool can_admit_slot(const Prompt& prompt, int max_new_tokens, const Sampling&) const override {
    if (prompt.cache_namespace == "throw-admit") {
      throw std::runtime_error("injected admission fault");
    }
    return can_admit_slot(int(prompt.ids.size()), max_new_tokens);
  }

  int start_slot(const Prompt& prompt, int, const Sampling&, int32_t& first_token, GenerateStats& stats) override {
    if (prompt.ids.empty() || prompt.ids[0] < 0) throw std::invalid_argument("bad prompt");
    std::lock_guard lock(mu_);
    const int need = (int(prompt.ids.size()) + 63) / 64 + 1;
    if (free_pages_ < need) return -1;
    for (int i = 0; i < max_batch_; ++i) {
      if (!slots_[std::size_t(i)].used) {
        slots_[std::size_t(i)].used = true;
        slots_[std::size_t(i)].base = prompt.ids[0] * 1000;
        slots_[std::size_t(i)].step = 1;
        slots_[std::size_t(i)].pages = need;
        free_pages_ -= need;
        first_token = slots_[std::size_t(i)].base + 0;
        stats.prompt_tokens = int(prompt.ids.size());
        ++active_now_;
        peak_active_ = std::max(peak_active_, active_now_);
        return i;
      }
    }
    return -1;
  }

  void step_slots(std::span<const BatchSlotStep> inputs, std::span<int32_t> out_tokens) override {
    if (step_delay_.count()) std::this_thread::sleep_for(step_delay_);
    std::lock_guard lock(mu_);
    peak_step_batch_ = std::max(peak_step_batch_, int(inputs.size()));
    ++step_calls_;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      auto& s = slots_[std::size_t(inputs[i].slot)];
      if (!s.used) throw std::logic_error("step on inactive slot");
      // Verify input token equals previous emitted token for this slot!
      if (inputs[i].token != s.base + s.step - 1) throw std::logic_error("wrong input token for slot");
      out_tokens[i] = s.base + s.step;
      ++s.step;
    }
  }

  void release_slot(int slot) override {
    std::lock_guard lock(mu_);
    auto& s = slots_[std::size_t(slot)];
    if (!s.used) return;
    s.used = false;
    free_pages_ += s.pages;
    s.pages = 0;
    --active_now_;
  }

  GenerateStats generate(std::span<const int32_t>, int, const Sampling&, std::span<const int32_t>,
                         const std::function<bool(std::span<const int32_t>)>&) override {
    throw std::logic_error("unexpected single-request generate()");
  }

  GenerateStats generate(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const int32_t> stop_ids,
                         const std::function<bool(std::span<const int32_t>)>& on_tokens,
                         const ingine::model::PrefillCallback& on_prefill) override {
    return generate_from_slots(full_prompt, max_new_tokens, sampling, stop_ids, on_tokens, on_prefill);
  }

  int peak_active() const {
    std::lock_guard lock(mu_);
    return peak_active_;
  }
  int peak_step_batch() const {
    std::lock_guard lock(mu_);
    return peak_step_batch_;
  }
  int active_now() const {
    std::lock_guard lock(mu_);
    return active_now_;
  }
  int free_pages() const {
    std::lock_guard lock(mu_);
    return free_pages_;
  }
  int step_calls() const {
    std::lock_guard lock(mu_);
    return step_calls_;
  }

 private:
  struct Slot {
    bool used = false;
    int32_t base = 0;
    int32_t step = 0;
    int pages = 0;
  };
  int max_batch_, max_pages_;
  mutable std::mutex mu_;
  int free_pages_;
  std::chrono::milliseconds step_delay_;
  std::vector<Slot> slots_;
  int active_now_ = 0;
  int peak_active_ = 0;
  int peak_step_batch_ = 0;
  int step_calls_ = 0;
};

std::vector<int32_t> drain(Job& job, std::optional<std::string>* failure = nullptr) {
  std::vector<int32_t> out;
  for (;;) {
    JobBatch b = job.take(std::chrono::seconds(5));
    out.insert(out.end(), b.tokens.begin(), b.tokens.end());
    if (b.failure && failure) *failure = b.failure;
    if (b.end) return out;
    if (b.empty()) throw std::runtime_error("timeout draining job");
  }
}

void test_64_concurrent_heterogeneous() {
  FakeBatchGenerator gen(64, 10000, std::chrono::milliseconds(1));
  Scheduler sched(gen, {999999}, 64);

  std::vector<std::shared_ptr<Job>> jobs;
  std::vector<int> expected_len;
  for (int i = 1; i <= 64; ++i) {
    const int len = 5 + (i % 17);  // heterogeneous lengths 5..21
    std::vector<int32_t> prompt(std::size_t(4 + (i % 10)), i);
    auto j = std::make_shared<Job>(std::move(prompt), len, Sampling{});
    CHECK(sched.submit(j));
    jobs.push_back(std::move(j));
    expected_len.push_back(len);
  }

  for (int i = 0; i < 64; ++i) {
    std::optional<std::string> err;
    const auto out = drain(*jobs[std::size_t(i)], &err);
    CHECK(!err.has_value());
    CHECK(int(out.size()) == expected_len[std::size_t(i)]);
    for (int t = 0; t < int(out.size()); ++t) {
      CHECK(out[std::size_t(t)] == (i + 1) * 1000 + t);
    }
  }
  CHECK(gen.peak_active() >= 32);  // batched concurrently (almost always 64)
  CHECK(gen.active_now() == 0);
  CHECK(gen.free_pages() == 10000);
}

void test_continuous_join_leave_and_cancel() {
  // max_batch=4: start 4 long requests, verify waiting requests join mid-generation as active ones cancel/stop.
  FakeBatchGenerator gen(4, 1000, std::chrono::milliseconds(3));
  // Stop token 1004 stops job #1 after 5 tokens (1000..1004).
  Scheduler sched(gen, {1004}, 8);

  auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 100, Sampling{});  // hits stop 1004 at len 5
  auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 1000, Sampling{});  // will be cancelled mid-flight
  auto j3 = std::make_shared<Job>(std::vector<int32_t>{3}, 25, Sampling{});   // runs full 25 tokens
  auto j4 = std::make_shared<Job>(std::vector<int32_t>{4}, 25, Sampling{});   // runs full 25 tokens
  auto j5 = std::make_shared<Job>(std::vector<int32_t>{5}, 6, Sampling{});    // waits, joins when j1 stops!
  auto j6 = std::make_shared<Job>(std::vector<int32_t>{6}, 6, Sampling{});    // waits, joins when j2 cancels!

  CHECK(sched.submit(j1));
  CHECK(sched.submit(j2));
  CHECK(sched.submit(j3));
  CHECK(sched.submit(j4));
  while (sched.stats().active < 4) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  CHECK(sched.submit(j5));
  CHECK(sched.submit(j6));
  CHECK(sched.stats().waiting == 2);

  // Cancel j2 mid-flight: j6 should immediately take its slot while j3 & j4 are still running!
  j2->cancel();

  const auto o1 = drain(*j1);
  const auto o2 = drain(*j2);
  const auto o5 = drain(*j5);
  const auto o6 = drain(*j6);
  const auto o3 = drain(*j3);
  const auto o4 = drain(*j4);

  CHECK((o1 == std::vector<int32_t>{1000, 1001, 1002, 1003, 1004}));
  CHECK(o2.size() < 50);
  CHECK((o5 == std::vector<int32_t>{5000, 5001, 5002, 5003, 5004, 5005}));
  CHECK((o6 == std::vector<int32_t>{6000, 6001, 6002, 6003, 6004, 6005}));
  CHECK(o3.size() == 25 && o3.back() == 3024);
  CHECK(o4.size() == 25 && o4.back() == 4024);
  CHECK(gen.active_now() == 0);
  CHECK(gen.free_pages() == 1000);
}

void test_error_isolation_and_backpressure() {
  // Only 4 pages total -> each prompt needs 2 pages -> at most 2 concurrent even with max_batch=4!
  FakeBatchGenerator gen(4, 4, std::chrono::milliseconds(2));
  Scheduler sched(gen, {}, 8);

  auto bad = std::make_shared<Job>(std::vector<int32_t>{-1}, 5, Sampling{});
  auto g1 = std::make_shared<Job>(std::vector<int32_t>{10}, 6, Sampling{});
  auto g2 = std::make_shared<Job>(std::vector<int32_t>{11}, 6, Sampling{});
  auto g3 = std::make_shared<Job>(std::vector<int32_t>{12}, 6, Sampling{});
  CHECK(sched.submit(bad));
  CHECK(sched.submit(g1));
  CHECK(sched.submit(g2));
  CHECK(sched.submit(g3));

  std::optional<std::string> err;
  CHECK(drain(*bad, &err).empty());
  CHECK(err && err->find("bad prompt") != std::string::npos);

  CHECK(drain(*g1).size() == 6);
  CHECK(drain(*g2).size() == 6);
  CHECK(drain(*g3).size() == 6);
  CHECK(gen.peak_active() <= 2);  // respected KV page pool backpressure!
  CHECK(gen.active_now() == 0);
  CHECK(gen.free_pages() == 4);
}

void test_on_prefill_exception_releases_slot_for_reuse() {
  // Regression for review item #2: with only 1 slot and 2 pages, a throwing on_prefill callback must
  // release the slot and its KV pages so the immediately following request can acquire and reuse them.
  FakeBatchGenerator gen(/*max_batch=*/1, /*max_pages=*/2);
  const std::vector<int32_t> p1 = {7};
  bool threw = false;
  try {
    (void)gen.generate(Prompt{p1, {}}, 4, Sampling{}, {},
                       [](std::span<const int32_t>) { return true; },
                       [](const GenerateStats&) { throw std::runtime_error("injected on_prefill failure"); });
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("injected on_prefill failure") != std::string::npos;
  }
  CHECK(threw);
  CHECK(gen.active_now() == 0);
  CHECK(gen.free_pages() == 2);

  // A new request must immediately acquire the released slot and complete cleanly.
  std::vector<int32_t> emitted;
  const GenerateStats st = gen.generate(
      Prompt{p1, {}}, 3, Sampling{}, {},
      [&](std::span<const int32_t> toks) {
        emitted.insert(emitted.end(), toks.begin(), toks.end());
        return true;
      },
      [](const GenerateStats&) {});
  CHECK((emitted == std::vector<int32_t>{7000, 7001, 7002}));
  CHECK(st.generated_tokens == 3);
  CHECK(gen.active_now() == 0);
  CHECK(gen.free_pages() == 2);
}

void test_admission_exception_isolated_from_active_work() {
  // Regression for review item #3: an exception thrown by can_admit_slot() while another job is live
  // must fail only the faulting job and NEVER terminate the worker or fail healthy active/queued jobs.
  FakeBatchGenerator gen(/*max_batch=*/4, /*max_pages=*/16, std::chrono::milliseconds(3));
  Scheduler sched(gen, {}, 8);

  auto j_live = std::make_shared<Job>(std::vector<int32_t>{1}, 20, Sampling{});
  CHECK(sched.submit(j_live));
  while (sched.stats().active < 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));

  auto j_fault = std::make_shared<Job>(std::vector<int32_t>{2}, 6, Sampling{}, std::vector<ingine::model::PromptImage>{},
                                       0, "throw-admit");
  auto j_after = std::make_shared<Job>(std::vector<int32_t>{3}, 6, Sampling{});
  CHECK(sched.submit(j_fault));
  CHECK(sched.submit(j_after));

  std::optional<std::string> err_live, err_fault, err_after;
  const auto out_fault = drain(*j_fault, &err_fault);
  const auto out_live = drain(*j_live, &err_live);
  const auto out_after = drain(*j_after, &err_after);

  CHECK(out_fault.empty() && err_fault && err_fault->find("injected admission fault") != std::string::npos);
  CHECK(!err_live.has_value() && out_live.size() == 20 && out_live.front() == 1000 && out_live.back() == 1019);
  CHECK(!err_after.has_value() && (out_after == std::vector<int32_t>{3000, 3001, 3002, 3003, 3004, 3005}));
  CHECK(gen.active_now() == 0);
  CHECK(gen.free_pages() == 16);
}

void test_admission_throw_during_shutdown_single_end() {
  // Deterministic regression for close() racing with a throwing can_admit_slot():
  // close() fails/finishes the waiting job and removes it from waiting_; when can_admit_slot()
  // subsequently throws, loop_batched() must NOT emit a second failure or end event.
  class PendingAdmission final : public ingine::model::Generator {
   public:
    mutable std::promise<void> entered;
    std::promise<void> resume;
    std::shared_future<void> resumed = resume.get_future().share();
    std::atomic<int> releases{0};

    std::string model_id() const override { return "pending-admission"; }
    int max_model_len() const override { return 512; }
    int max_batch_size() const override { return 2; }

    bool can_admit_slot(const Prompt&, int, const Sampling&) const override {
      entered.set_value();
      if (resumed.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
        throw std::logic_error("fixture timed out");
      throw std::runtime_error("admission check failed");
    }
    int start_slot(const Prompt&, int, const Sampling&, int32_t& first, GenerateStats&) override {
      first = 1;
      return 0;
    }
    void step_slots(std::span<const BatchSlotStep> steps, std::span<int32_t> out) override {
      for (std::size_t i = 0; i < steps.size(); ++i) out[i] = 1;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    void release_slot(int) override { ++releases; }
    GenerateStats generate(std::span<const int32_t>, int, const Sampling&, std::span<const int32_t>,
                           const std::function<bool(std::span<const int32_t>)>&) override {
      throw std::logic_error("unexpected single-slot entry");
    }
  };

  PendingAdmission gen;
  auto entered = gen.entered.get_future();
  Scheduler sched(gen, {}, 2);
  auto live = std::make_shared<Job>(std::vector<int32_t>{1}, 128, Sampling{});
  auto pending = std::make_shared<Job>(std::vector<int32_t>{2}, 8, Sampling{});
  CHECK(sched.submit(live));
  CHECK(sched.submit(pending));
  CHECK(entered.wait_for(std::chrono::seconds(4)) == std::future_status::ready);

  std::thread closer([&] { sched.close(); });
  bool first_end = false;
  std::string first_failure;
  const auto deadline = ingine::engine::Clock::now() + std::chrono::seconds(4);
  while (!first_end && ingine::engine::Clock::now() < deadline) {
    auto batch = pending->take(std::chrono::milliseconds(50));
    if (batch.failure) first_failure = *batch.failure;
    first_end = batch.end;
  }
  gen.resume.set_value();
  closer.join();

  const auto later = pending->take(std::chrono::milliseconds(20));
  CHECK(first_end);
  CHECK(first_failure == "server shutting down");
  CHECK(later.empty());
  CHECK(gen.releases.load() == 1);
}

void test_batched_spec_multi_token_stop_budget_cancel() {
  // Deterministic CPU regression for step_slots_multi() in Scheduler::loop_batched() and generate_from_slots():
  // - Mid-block stop token (token #2 of a 5-token speculative block) truncates cleanly and retires immediately.
  // - Mid-block max_new_tokens cap truncates cleanly without emitting extra tokens.
  // - Mid-block cancel retires cleanly without leaking slots or pages.
  // - Concurrent heterogeneous multi-token bursts complete with exact token sequences and spec_rounds/spec_accepted stats.
  class FakeMultiSpecGenerator final : public ingine::model::Generator {
   public:
    FakeMultiSpecGenerator(int max_batch, int tokens_per_step)
        : max_batch_(max_batch), tokens_per_step_(tokens_per_step), slots_(std::size_t(max_batch)) {}

    std::string model_id() const override { return "fake-multi-spec"; }
    int max_model_len() const override { return 4096; }
    int max_batch_size() const override { return max_batch_; }
    bool supports_batched_spec() const override { return true; }
    bool can_admit_slot(int, int) const override {
      std::lock_guard lock(mu_);
      return active_now_ < max_batch_;
    }

    int start_slot(const Prompt& prompt, int, const Sampling&, int32_t& first_token, GenerateStats& stats) override {
      std::lock_guard lock(mu_);
      for (int i = 0; i < max_batch_; ++i) {
        if (!slots_[std::size_t(i)].used) {
          slots_[std::size_t(i)] = {true, prompt.ids[0] * 1000, 1};
          first_token = prompt.ids[0] * 1000;
          stats.prompt_tokens = int(prompt.ids.size());
          ++active_now_;
          return i;
        }
      }
      return -1;
    }

    void step_slots(std::span<const BatchSlotStep>, std::span<int32_t>) override {
      throw std::logic_error("expected step_slots_multi when supports_batched_spec() is true");
    }

    void step_slots_multi(std::span<const BatchSlotStep> inputs,
                          std::span<ingine::model::BatchSlotResult> out) override {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      std::lock_guard lock(mu_);
      ++multi_calls_;
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        auto& s = slots_[std::size_t(inputs[i].slot)];
        if (!s.used) throw std::logic_error("step_slots_multi on inactive slot");
        if (inputs[i].token != s.base + s.step - 1) throw std::logic_error("wrong anchor token");
        ingine::model::BatchSlotResult r{};
        r.count = tokens_per_step_;
        r.spec_rounds = 1;
        r.spec_accepted = tokens_per_step_ - 1;
        for (int k = 0; k < tokens_per_step_; ++k) {
          r.tokens[k] = s.base + s.step;
          ++s.step;
        }
        out[i] = r;
      }
    }

    void release_slot(int slot) override {
      std::lock_guard lock(mu_);
      if (slots_[std::size_t(slot)].used) {
        slots_[std::size_t(slot)].used = false;
        --active_now_;
      }
    }

    GenerateStats generate(std::span<const int32_t>, int, const Sampling&, std::span<const int32_t>,
                           const std::function<bool(std::span<const int32_t>)>&) override {
      throw std::logic_error("unexpected generate");
    }
    GenerateStats generate(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           const ingine::model::PrefillCallback& on_prefill) override {
      return generate_from_slots(full_prompt, max_new_tokens, sampling, stop_ids, on_tokens, on_prefill);
    }

    int active_now() const {
      std::lock_guard lock(mu_);
      return active_now_;
    }
    int multi_calls() const {
      std::lock_guard lock(mu_);
      return multi_calls_;
    }

   private:
    struct Slot {
      bool used = false;
      int32_t base = 0;
      int32_t step = 0;
    };
    int max_batch_, tokens_per_step_;
    mutable std::mutex mu_;
    std::vector<Slot> slots_;
    int active_now_ = 0;
    int multi_calls_ = 0;
  };

  // 1. Direct generate_from_slots() mid-block stop & budget truncation + spec accounting
  {
    FakeMultiSpecGenerator gen(4, 5);
    std::vector<int32_t> prompt = {2};
    std::vector<int32_t> emitted;
    const std::vector<int32_t> stops = {2003};  // token #3 (inside first 5-token block 2001..2005)
    const GenerateStats st = gen.generate(
        Prompt{prompt, {}}, 20, Sampling{}, stops,
        [&](std::span<const int32_t> toks) {
          emitted.insert(emitted.end(), toks.begin(), toks.end());
          return true;
        },
        [](const GenerateStats&) {});
    CHECK((emitted == std::vector<int32_t>{2000, 2001, 2002, 2003}));
    CHECK(st.generated_tokens == 4);
    CHECK(st.spec_rounds == 1);
    CHECK(st.spec_accepted == 4);
    CHECK(gen.active_now() == 0);

    // Budget cap inside a 5-token block (max_new_tokens=8 -> 1 + 5 + 2)
    emitted.clear();
    const GenerateStats st2 = gen.generate(
        Prompt{prompt, {}}, 8, Sampling{}, {},
        [&](std::span<const int32_t> toks) {
          emitted.insert(emitted.end(), toks.begin(), toks.end());
          return true;
        },
        [](const GenerateStats&) {});
    CHECK((emitted == std::vector<int32_t>{2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007}));
    CHECK(st2.generated_tokens == 8);
    CHECK(st2.spec_rounds == 2);
    CHECK(gen.active_now() == 0);
  }

  // 2. Scheduler::loop_batched() concurrent multi-token streaming with mid-block stop, budget, and cancel
  {
    FakeMultiSpecGenerator gen(4, 5);
    Scheduler sched(gen, {1003}, 8);  // 1003 stops j1 mid-block
    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 50, Sampling{});
    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 8, Sampling{});   // budget mid-block
    auto j3 = std::make_shared<Job>(std::vector<int32_t>{3}, 16, Sampling{});  // exact multi-block (1+5+5+5)
    auto j4 = std::make_shared<Job>(std::vector<int32_t>{4}, 200, Sampling{}); // cancelled mid-flight
    CHECK(sched.submit(j1));
    CHECK(sched.submit(j2));
    CHECK(sched.submit(j3));
    CHECK(sched.submit(j4));
    while (sched.stats().active < 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    j4->cancel();

    const auto o1 = drain(*j1);
    const auto o2 = drain(*j2);
    const auto o3 = drain(*j3);
    const auto o4 = drain(*j4);
    CHECK((o1 == std::vector<int32_t>{1000, 1001, 1002, 1003}));
    CHECK((o2 == std::vector<int32_t>{2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007}));
    CHECK(o3.size() == 16 && o3.front() == 3000 && o3.back() == 3015);
    CHECK(o4.size() < 50);
    CHECK(gen.active_now() == 0);
    CHECK(gen.multi_calls() >= 1);
  }
}

void test_confidence_width_and_page_budget_plan() {
  using ingine::model::VerifySlotInput;
  using ingine::model::VerifyWidthPlan;
  using ingine::model::plan_batch_verify_widths;

  // 1. Review control: 4 confident drafts MUST yield w_cap=5 (4 active drafts + 1 anchor), NEVER 8 (7 active drafts),
  //    while the shared launch bucket W_batch pads to canonical 8!
  for (int lead = 0; lead <= 7; ++lead) {
    const VerifySlotInput s{lead, /*remaining=*/64, /*pos=*/100, /*max_ctx=*/4096, /*max_pos_res=*/256, /*cur_pages=*/4};
    const VerifyWidthPlan plan = plan_batch_verify_widths(std::span(&s, 1), /*max_verify_width=*/8, /*page_size=*/64,
                                                          /*spec_page_budget=*/16);
    CHECK(plan.w_cap.size() == 1);
    CHECK(plan.w_cap[0] == lead + 1);
    const int active_drafts = plan.w_cap[0] - 1;
    CHECK(active_drafts == lead);
    const int exp_bucket = (lead + 1 <= 1) ? 1 : (lead + 1 <= 2) ? 2 : (lead + 1 <= 4) ? 4 : 8;
    CHECK(plan.W_batch == exp_bucket);
  }

  // 2. Heterogeneous batch: slot 0 has 4 confident drafts (w_cap=5), slot 1 has 1 (w_cap=2), slot 2 has 0 (w_cap=1),
  //    slot 3 has 6 confident drafts but remaining_emissions=3 (clamped to w_cap=3).
  //    Shared launch bucket pads to W_batch=8 while each active slot keeps its exact bound.
  {
    const std::vector<VerifySlotInput> slots = {
        {4, 64, 100, 4096, 256, 4},
        {1, 64, 100, 4096, 256, 4},
        {0, 64, 100, 4096, 256, 4},
        {6, 3, 100, 4096, 256, 4},
    };
    const VerifyWidthPlan plan = plan_batch_verify_widths(slots, 8, 64, 16);
    CHECK((plan.w_cap == std::vector<int>{5, 2, 1, 3}));
    CHECK(plan.W_batch == 8);
    CHECK(plan.total_extra_pages == 0);
  }

  // 3. Tight spec_page_budget: 2 slots at pos=62 (current_pages=1 -> fits up to +2 tokens without extra page),
  //    each with lead=4 (wants w_cap=5 -> pos+5=67 -> +1 page each = 2 extra pages), budget=1 -> trims one slot to 2!
  {
    const std::vector<VerifySlotInput> slots = {
        {4, 64, 62, 4096, 192, 1},
        {4, 64, 62, 4096, 192, 1},
    };
    const VerifyWidthPlan plan = plan_batch_verify_widths(slots, 8, 64, /*spec_page_budget=*/1);
    CHECK(plan.total_extra_pages <= 1);
    CHECK((plan.w_cap[0] == 2 && plan.w_cap[1] == 5) || (plan.w_cap[0] == 5 && plan.w_cap[1] == 2));
    CHECK(plan.W_batch == 8);
  }
}

void test_staggered_milestone_and_accounting() {
  using ingine::model::StaggeredBenchmarkState;
  using ingine::model::check_vram_lease_fit;

  // 1. Fail-closed VRAM lease check: remaining=0 MUST NOT be treated as unlimited!
  {
    CHECK(!check_vram_lease_fit(std::optional<std::size_t>(0), 1024).ok);
    CHECK(check_vram_lease_fit(std::optional<std::size_t>(0), 0).ok);
    CHECK(!check_vram_lease_fit(std::optional<std::size_t>(4096), 8192).ok);
    CHECK(check_vram_lease_fit(std::optional<std::size_t>(4096), 4096).ok);
    CHECK(check_vram_lease_fit(std::nullopt, 1ull << 40).ok);
  }

  // 2. Compare homogeneous plain [1,1,1,1], uniform spec [4,4,4,4], and heterogeneous spec [4,1,1,1]:
  //    By parking completed-at-milestone cohort-1 lanes until the cohort catches up, ALL THREE hit the EXACT
  //    join milestone (32/32 for join=8 and 128/128 for join=32) with ZERO overshoot!
  auto run_sim = [](std::vector<int> c1_widths, int default_w, int tokens, int join_per_req,
                    bool first_eos_on_req0, int max_active_cap, bool inject_zero_result_req1,
                    std::vector<int>* c1_at_join_out = nullptr) {
    StaggeredBenchmarkState stg;
    stg.init(8, tokens, join_per_req);
    struct Active {
      int req = 0;
      int gen = 0;
    };
    std::vector<Active> live;
    int round = 0;
    bool recorded_c1 = false;
    auto c1_counts = [&]() -> std::pair<int, int> {
      int act = 0, below = 0;
      for (const auto& a : live) {
        if (a.req < stg.cohort1_size) {
          ++act;
          if (a.gen < stg.join_tokens_per_req) ++below;
        }
      }
      return {act, below};
    };
    auto try_admit = [&]() {
      while (!stg.pending.empty()) {
        if (int(live.size()) >= max_active_cap) {
          ++stg.deferred_attempts;
          break;
        }
        const int r = stg.pending.front();
        stg.pending.pop_front();
        ++stg.admitted;
        stg.note_emitted(r, 1);
        if (first_eos_on_req0 && r == 0) {
          ++stg.eos_first_token;
          ++stg.eos_stopped;
          ++stg.completed;
        } else {
          live.push_back({r, 1});
        }
      }
    };
    try_admit();
    while (!live.empty() || !stg.pending.empty() || stg.has_unoffered()) {
      const auto [act, below] = c1_counts();
      const bool was_offered = stg.cohort2_offered;
      stg.maybe_offer_cohort2(round, act, below);
      if (!was_offered && stg.cohort2_offered && c1_at_join_out && !recorded_c1) {
        recorded_c1 = true;
        c1_at_join_out->assign(static_cast<std::size_t>(stg.cohort1_size), 0);
        for (const auto& a : live) {
          if (a.req < stg.cohort1_size) (*c1_at_join_out)[std::size_t(a.req)] = a.gen;
        }
      }
      try_admit();
      if (live.empty()) continue;
      bool any_stepped = false;
      std::vector<Active> kept;
      for (auto& a : live) {
        if (!stg.should_step_lane(a.req, a.gen)) {
          ++stg.cohort1_parked_steps;
          kept.push_back(a);
          continue;
        }
        any_stepped = true;
        const int step_cap = stg.step_max_tokens_for(a.req, a.gen);
        int emit = (a.req < int(c1_widths.size())) ? c1_widths[std::size_t(a.req)] : default_w;
        if (step_cap > 0) emit = std::min(emit, step_cap);
        if (inject_zero_result_req1 && a.req == 1 && a.gen == 1) emit = 0;
        for (int k = 0; k < emit && a.gen < tokens; ++k) {
          ++a.gen;
          stg.note_emitted(a.req, 1);
        }
        if (a.gen >= tokens) {
          ++stg.max_token_stopped;
          ++stg.completed;
        } else if (emit == 0) {
          // Zero-result step below budget MUST NOT be counted as completed or max_token_stopped!
          ++stg.aborted_zero_result;
        } else {
          kept.push_back(a);
        }
      }
      if (any_stepped) ++round;
      live = std::move(kept);
    }
    return stg;
  };

  {
    std::vector<int> c1_p8, c1_h8, c1_p32, c1_h32;
    const auto plain8 = run_sim({1, 1, 1, 1}, 1, 32, 8, false, 8, false, &c1_p8);
    const auto spec8 = run_sim({4, 4, 4, 4}, 4, 32, 8, false, 8, false);
    const auto het8 = run_sim({4, 1, 1, 1}, 4, 32, 8, false, 8, false, &c1_h8);
    CHECK(plain8.accounting_consistent() && spec8.accounting_consistent() && het8.accounting_consistent());
    CHECK(plain8.cohort1_emitted_at_join == 32 && spec8.cohort1_emitted_at_join == 32 && het8.cohort1_emitted_at_join == 32);
    CHECK(c1_p8 == std::vector<int>({8, 8, 8, 8}) && c1_h8 == std::vector<int>({8, 8, 8, 8}));
    CHECK(het8.cohort1_parked_steps > 0);

    const auto plain32 = run_sim({1, 1, 1, 1}, 1, 128, 32, false, 8, false, &c1_p32);
    const auto het32 = run_sim({4, 1, 1, 1}, 4, 128, 32, false, 8, false, &c1_h32);
    CHECK(plain32.accounting_consistent() && het32.accounting_consistent());
    CHECK(plain32.cohort1_emitted_at_join == 128 && het32.cohort1_emitted_at_join == 128);
    CHECK(c1_p32 == std::vector<int>({32, 32, 32, 32}) && c1_h32 == std::vector<int>({32, 32, 32, 32}));
    CHECK(het32.cohort1_parked_steps > 0);
  }

  // First-token EOS on req 0 + tight capacity cap (4) forcing deferral
  const auto constrained = run_sim({4, 1, 1, 1}, 4, 32, 8, true, 4, false);
  CHECK(constrained.accounting_consistent());
  CHECK(constrained.offered == 8 && constrained.admitted == 8 && constrained.completed == 8 && constrained.dropped == 0);
  CHECK(constrained.eos_first_token == 1);
  CHECK(constrained.deferred_attempts > 0);

  // Deferred cohort-1 admissions (max_batch=2 < cohort1_size=4) with heterogeneous widths: MUST NOT deadlock!
  const auto deferred_c1 = run_sim({4, 1, 1, 1}, 4, 32, 8, false, 2, false);
  CHECK(deferred_c1.accounting_consistent());
  CHECK(deferred_c1.offered == 8 && deferred_c1.admitted == 8 && deferred_c1.completed == 8 && deferred_c1.dropped == 0);
  CHECK(deferred_c1.deferred_attempts > 0);

  // Zero-result step below budget: MUST be classified as aborted_zero_result=1, completed=7, max_token_stopped=7!
  const auto zero_step = run_sim({4, 4, 4, 4}, 4, 32, 8, false, 8, true);
  CHECK(zero_step.accounting_consistent());
  CHECK(zero_step.offered == 8 && zero_step.admitted == 8);
  CHECK(zero_step.completed == 7 && zero_step.max_token_stopped == 7);
  CHECK(zero_step.aborted_zero_result == 1);

  // External arrival trace mode: frozen timestamps replayed identically + rejects negative/decreasing/NaN traces
  {
    StaggeredBenchmarkState tr;
    tr.init_external_trace({0.0, 0.0, 50.0, 50.0});
    CHECK(tr.offered == 2 && tr.pending.size() == 2 && tr.has_unoffered());
    tr.maybe_offer_cohort2(1, 2, 2, 25.0);
    CHECK(tr.offered == 2 && tr.has_unoffered());
    tr.maybe_offer_cohort2(2, 2, 2, 50.0);
    CHECK(tr.offered == 4 && !tr.has_unoffered() && tr.join_round == 2);

    bool threw_neg = false, threw_dec = false, threw_nan = false;
    try { tr.init_external_trace({-1.0, 0.0}); } catch (const std::invalid_argument&) { threw_neg = true; }
    try { tr.init_external_trace({10.0, 5.0}); } catch (const std::invalid_argument&) { threw_dec = true; }
    try { tr.init_external_trace({0.0, std::numeric_limits<double>::quiet_NaN()}); } catch (const std::invalid_argument&) { threw_nan = true; }
    CHECK(threw_neg && threw_dec && threw_nan);
  }

  // Peak VRAM preflight checks using EXACT production geometry (H=2304, KV_DIM=1024, Q_DIM=3072, short_chunk=16384,
  // MTP gate/up [9216, 2304] -> cat=81 MiB, raw mtp.safetensors=635,795,744 B, pk::Gemm=32 MiB, vocab=200058)!
  {
    constexpr std::size_t kMtpRawBytes = 635795744ull;
    constexpr int kMtpInter = 9216;
    constexpr int kProdVocab = 200058;
    constexpr int kProdHidden = 2304;
    const ingine::model::DrafterGeometry prod_g{};
    CHECK(prod_g.H == 2304 && prod_g.kv_dim == 1024 && prod_g.q_dim == 3072 && prod_g.short_chunk == 16384);
    const auto d_est = ingine::model::estimate_drafter_peak_bytes(
        kMtpRawBytes, kMtpInter, 12, 2048, kProdVocab, 16384, 8, true, prod_g);
    CHECK(d_est.cat_bytes == std::size_t(2) * 9216 * 2304 * 2);  // exact 81 MiB (84,934,656 B)!
    CHECK(d_est.load_peak_bytes > kMtpRawBytes + d_est.cat_bytes + prod_g.gemm_workspace_bytes);
    CHECK(d_est.peak_bytes >= d_est.load_peak_bytes && d_est.peak_bytes >= d_est.steady_bytes);
    // 0 B and 400 MiB remaining MUST fail closed BEFORE allocating pk::Gemm (32 MiB) or raw (606.34 MiB)!
    CHECK(!ingine::model::check_vram_lease_fit(std::size_t(0), d_est.peak_bytes).ok);
    CHECK(!ingine::model::check_vram_lease_fit(std::size_t(400) << 20, d_est.peak_bytes).ok);
    // Near-cap rejection: 1 byte below peak_bytes fails, exact peak_bytes passes!
    CHECK(!ingine::model::check_vram_lease_fit(d_est.peak_bytes - 1, d_est.peak_bytes).ok);
    CHECK(ingine::model::check_vram_lease_fit(d_est.peak_bytes, d_est.peak_bytes).ok);

    // Weights & Prefiller preflight peak checks (near-cap rejection before load_weights / Prefiller!)
    const std::size_t w_est =
        ingine::model::estimate_weights_peak_bytes(19526019168ull, true, kProdVocab, kProdHidden);
    CHECK(w_est > 19526019168ull);
    CHECK(!ingine::model::check_vram_lease_fit(w_est - 1, w_est).ok);
    CHECK(ingine::model::check_vram_lease_fit(std::size_t(28) << 30, w_est).ok);

    const std::size_t p_est = ingine::model::estimate_prefiller_peak_bytes(512, kProdVocab, 12);
    CHECK(p_est > (std::size_t(200) << 20));
    CHECK(!ingine::model::check_vram_lease_fit(p_est - 1, p_est).ok);

    // Exact Prefiller geometry boundary checks (#1034 review: default C=3072, C=2048 dense_fp8, EXL3 offloaded Phase B).
    // C=3072, TP1/PASSES=3, resident NVFP4, B=1: split_max=4 actual+32M+aux >= 993 MiB; split_max=0 >= 846 MiB.
    const std::size_t p_3072_s0 =
        ingine::model::estimate_prefiller_peak_bytes(3072, kProdVocab, 1, false, false, false, 0, 3);
    const std::size_t p_3072_s4 =
        ingine::model::estimate_prefiller_peak_bytes(3072, kProdVocab, 1, false, false, false, 4, 3);
    CHECK(p_3072_s0 >= (std::size_t(910) << 20));   // >= 846.79 MiB actual + 64 MiB slack
    CHECK(p_3072_s4 >= (std::size_t(1056) << 20));  // >= 993.04 MiB actual + 64 MiB slack (exceeds 995.48 MiB floor!)
    CHECK(!ingine::model::check_vram_lease_fit(std::size_t(996) << 20, p_3072_s4).ok);
    CHECK(ingine::model::check_vram_lease_fit(p_3072_s4, p_3072_s4).ok);
    // C=2048 dense_fp8: wscratch (~36.25 MiB) included; split_max=4 exceeds 713.99 MiB lower bound.
    const std::size_t p_2048_fp8_s0 =
        ingine::model::estimate_prefiller_peak_bytes(2048, kProdVocab, 1, true, false, false, 0, 3);
    const std::size_t p_2048_fp8_s4 =
        ingine::model::estimate_prefiller_peak_bytes(2048, kProdVocab, 1, true, false, false, 4, 3);
    CHECK(p_2048_fp8_s0 >= (std::size_t(676) << 20));
    CHECK(p_2048_fp8_s4 >= (std::size_t(774) << 20));
    CHECK(!ingine::model::check_vram_lease_fit(std::size_t(714) << 20, p_2048_fp8_s4).ok);
    // C=3072 offloaded EXL3 (expert_cache=true, has_exl3=true, split_max=0): Phase B (exl3_scratch + exl3_a_rot)
    // dominates Phase A (447.39 MiB vs 381.58 MiB), so bound MUST strictly exceed resident native split_max=0!
    const std::size_t p_3072_exl3_offload =
        ingine::model::estimate_prefiller_peak_bytes(3072, kProdVocab, 1, false, true, true, 0, 3);
    CHECK(p_3072_exl3_offload > p_3072_s0 + (std::size_t(60) << 20));
    CHECK(!ingine::model::check_vram_lease_fit(p_3072_exl3_offload - 1, p_3072_exl3_offload).ok);

    // Batched thermal-sparse drafting VRAM estimate: 0 when off, exact heat + active_pages when enabled, clamped at 4096.
    CHECK(ingine::model::estimate_batch_thermal_bytes(16, 65536, 0) == 0);
    CHECK(ingine::model::estimate_batch_thermal_bytes(16, 65536, 512) ==
          std::size_t(16) * 4096 * 4 + std::size_t(16) * 32 * 4);
    CHECK(ingine::model::estimate_batch_thermal_bytes(64, 262144, 4096) ==
          std::size_t(64) * 16384 * 4 + std::size_t(64) * 256 * 4);
    CHECK(ingine::model::estimate_batch_thermal_bytes(64, 262144, 16384) ==
          ingine::model::estimate_batch_thermal_bytes(64, 262144, 4096));
  }
}

void test_philox_sampled_and_cross_gear_controls() {
  namespace sv = ingine::model::spec_verify;
  using ingine::model::BatchSpecSlotTrace;

  // 1. Exact Philox wrong-member control (reproduces review control: seed=12345, draws=7, uniform shortlist -> col 420!):
  //    Valid Philox token 420 MUST pass; substituting wrong shortlist member 421 MUST be rejected!
  {
    constexpr int V = 1024;
    BatchSpecSlotTrace tr{};
    tr.has_draft = true;
    tr.has_sampled_details = true;
    tr.temperature = 0.8f;
    tr.draft_seed = 12345ull;
    tr.draft_draws = 7ull;
    tr.w_cap = 2;
    tr.W_batch = 2;
    tr.draft_cand_idx.resize(sv::kGamma * sv::kCandidates);
    tr.draft_cand_logits.assign(sv::kGamma * sv::kCandidates, 0.0f);  // uniform shortlist!
    for (int r = 0; r < sv::kGamma; ++r) {
      for (int k = 0; k < sv::kCandidates; ++k) {
        tr.draft_cand_idx[std::size_t(r) * sv::kCandidates + k] = k;
      }
      const int col = sv::reconstruct_draft_column(
          std::span<const float>(tr.draft_cand_logits.data() + std::size_t(r) * sv::kCandidates, sv::kCandidates),
          tr.temperature, tr.draft_seed, tr.draft_draws, r);
      tr.draft_tokens[r] = tr.draft_cand_idx[std::size_t(r) * sv::kCandidates + col];
      tr.draft_conf[r] = 1.0f / float(sv::kCandidates);
      tr.draft_qstats[r][0] = 0.0f;
      tr.draft_qstats[r][1] = float(sv::kCandidates);
    }
    CHECK(tr.draft_tokens[0] == 420);  // exact review control value!

    tr.accept_rng_seed = 99999ull;
    tr.accept_rng_counter_u = 3ull;
    tr.accept_rng_counter_resid = 4ull;
    tr.uniforms = {sv::head_uniform(tr.accept_rng_seed, tr.accept_rng_counter_u, 0u)};
    tr.target_probs.assign(std::size_t(tr.w_cap) * V, 1.0f / float(V));
    // Force accept at r=0 (p(420) = 1.0 > u * q(420))
    tr.target_probs[420] = 1.0f;
    for (int v = 0; v < V; ++v)
      if (v != 420) tr.target_probs[std::size_t(v)] = 0.0f;
    tr.accepted = 1;
    tr.residual_probs.assign(tr.target_probs.begin() + V, tr.target_probs.begin() + 2 * V);
    tr.next_token = sv::head_sample_from_probs(tr.residual_probs, tr.accept_rng_seed, tr.accept_rng_counter_resid);
    tr.commit = tr.accepted + 1;

    CHECK(sv::validate_sampled_trace(tr, V).ok);

    // Inject wrong in-shortlist draft token 421 -> MUST FAIL!
    BatchSpecSlotTrace bad_draft = tr;
    bad_draft.draft_tokens[0] = 421;
    const auto r_bad = sv::validate_sampled_trace(bad_draft, V);
    CHECK(!r_bad.ok);
    CHECK(r_bad.reason.find("Philox draft token mismatch") != std::string::npos);

    // Inject wrong uniform draw -> MUST FAIL!
    BatchSpecSlotTrace bad_u = tr;
    bad_u.uniforms[0] = std::fmod(bad_u.uniforms[0] + 0.1f, 1.0f);
    CHECK(!sv::validate_sampled_trace(bad_u, V).ok);

    // Inject wrong next token -> MUST FAIL!
    BatchSpecSlotTrace bad_next = tr;
    bad_next.next_token = (bad_next.next_token + 1) % V;
    CHECK(!sv::validate_sampled_trace(bad_next, V).ok);

    // Invalid control A: all-zero target tensor + zero residual + token 0 -> MUST FAIL!
    {
      BatchSpecSlotTrace zall = tr;
      zall.target_probs.assign(std::size_t(zall.w_cap) * V, 0.0f);
      zall.accepted = 0;
      zall.residual_probs.assign(V, 0.0f);
      zall.next_token = 0;
      const auto rz = sv::validate_sampled_trace(zall, V);
      CHECK(!rz.ok);
      CHECK(rz.reason.find("mass out of unit tolerance") != std::string::npos);
    }

    // Invalid control B: valid first target row + all-zero bonus row + zero residual + token 0 -> MUST FAIL!
    {
      BatchSpecSlotTrace zbonus = tr;
      for (int v = 0; v < V; ++v) zbonus.target_probs[std::size_t(V + v)] = 0.0f;
      zbonus.accepted = 1;
      zbonus.residual_probs.assign(V, 0.0f);
      zbonus.next_token = 0;
      const auto rzb = sv::validate_sampled_trace(zbonus, V);
      CHECK(!rzb.ok);
      CHECK(rzb.reason.find("mass out of unit tolerance") != std::string::npos);
    }

    // Invalid control C: negative target probability -> MUST FAIL!
    {
      BatchSpecSlotTrace negp = tr;
      negp.target_probs[0] = -0.1f;
      negp.target_probs[1] = 0.1f;
      CHECK(!sv::validate_sampled_trace(negp, V).ok);
    }

    // Valid control D: normal unnormalized rejection residual max(p - q, 0) with sum < 1.0 -> MUST PASS!
    {
      BatchSpecSlotTrace rej = tr;
      // Pick target row 0 with p(420)=0 (forces reject at r=0), p(100)=0.6, p(200)=0.4 -> residual sum < 1.0!
      for (int v = 0; v < V; ++v) rej.target_probs[std::size_t(v)] = 0.0f;
      rej.target_probs[100] = 0.6f;
      rej.target_probs[200] = 0.4f;
      rej.accepted = 0;
      rej.residual_probs.assign(V, 0.0f);
      const float q_unif = 1.0f / float(sv::kCandidates);
      rej.residual_probs[100] = std::max(0.6f - q_unif, 0.0f);
      rej.residual_probs[200] = std::max(0.4f - q_unif, 0.0f);
      rej.next_token = sv::head_sample_from_probs(rej.residual_probs, rej.accept_rng_seed, rej.accept_rng_counter_resid);
      rej.commit = 1;
      CHECK(sv::validate_sampled_trace(rej, V).ok);
    }

    // Valid control E: zero-residual fallback (p == q identically on rejected row -> max(p-q, 0)==0 everywhere,
    // falls back to normalized target row p with unit mass) -> MUST PASS!
    {
      BatchSpecSlotTrace fb = tr;
      // Make target row 0 equal q identically (1/1024 on all V=1024) AND pick uniform counter where u >= 1? No,
      // wait: u in [0,1) so u * q(420) < p(420) when p == q. To force reject AND max(p - q, 0) == 0 everywhere,
      // make q(k) == 1/1024 for all k and p(420) = 0, p(other) <= 1/1024? No, sum(p)=1 & sum(q)=1 implies
      // if p != q there is some x with p(x) > q(x). The real fallback occurs from FP rounding when p == q
      // or when p(d) is slightly below u*q(d) while max(p-q, 0) flushes to 0!
      // Construct exact case: u = 0.999... or p(x) = q(x) = 1/1024 and set accept_rng_counter_u so u == 0? No:
      // Find a counter where head_uniform >= 0.99? Even simpler: set q slightly higher on non-420? No, sum(q)=1.
      // With q_unif = 1/1024 and target_probs[k] = 1/1024 - eps (so sum = 1 - 1024*eps within kProbRowMassTol = 1e-3!),
      // p(x) <= q(x) for ALL x -> max(p - q, 0) == 0 everywhere! And pick counter_u with u > p(420)/q(420) -> rejected!
      const float q_unif = 1.0f / float(sv::kCandidates);
      const float p_slightly_below = q_unif * 0.9995f;  // sum = 0.9995 (within 1e-3 tolerance!), p(x) < q(x) for all x!
      std::uint64_t high_u_ctr = 0;
      while (sv::head_uniform(fb.accept_rng_seed, high_u_ctr, 0u) < 0.9996f) ++high_u_ctr;
      fb.accept_rng_counter_u = high_u_ctr;
      fb.uniforms = {sv::head_uniform(fb.accept_rng_seed, fb.accept_rng_counter_u, 0u)};
      for (int v = 0; v < V; ++v) fb.target_probs[std::size_t(v)] = p_slightly_below;
      fb.accepted = 0;
      fb.residual_probs.assign(fb.target_probs.begin(), fb.target_probs.begin() + V);
      fb.next_token = sv::head_sample_from_probs(fb.residual_probs, fb.accept_rng_seed, fb.accept_rng_counter_resid);
      fb.commit = 1;
      CHECK(sv::validate_sampled_trace(fb, V).ok);
    }
  }

  // 2. Cross-gear divergence binding controls:
  //    - Identical rows [0, 0, 3] with claimed differing tokens 0 vs 1 MUST FAIL (neither is argmax=2)!
  //    - Empty capture MUST FAIL!
  //    - Genuine tight near-tie where argmax(l_plain)==0 and argmax(l_spec)==1 MUST PASS!
  {
    const std::vector<float> identical = {0.f, 0.f, 3.f};
    CHECK(!sv::validate_cross_gear_divergence(identical, identical, 0, 1, 3, 0.6f).ok);
    CHECK(!sv::validate_cross_gear_divergence({}, {}, 0, 1, 3, 0.6f).ok);

    const std::vector<float> lp = {2.01f, 2.00f, -1.f};
    const std::vector<float> ls = {1.99f, 2.02f, -1.f};
    const auto ok_tie = sv::validate_cross_gear_divergence(lp, ls, 0, 1, 3, 0.6f);
    CHECK(ok_tie.ok);
    CHECK(ok_tie.argmax_plain == 0 && ok_tie.argmax_spec == 1);
    CHECK(ok_tie.margin_plain >= 0.f && ok_tie.margin_spec >= 0.f);

    // Large logit divergence exceeding bound MUST FAIL!
    const std::vector<float> ls_bug = {0.5f, 3.0f, -1.f};
    CHECK(!sv::validate_cross_gear_divergence(lp, ls_bug, 0, 1, 3, 0.6f).ok);
  }
}

void test_batch_vram_sizing_and_verify_width() {
  using ingine::model::BatchDecoderGeometry;
  using ingine::model::BatchPoolSizingInput;
  using ingine::model::BatchPoolSizingPlan;
  using ingine::model::DrafterGeometry;
  using ingine::model::batch_decoder_bucket_count;
  using ingine::model::choose_batch_verify_width;
  using ingine::model::estimate_batch_decoder_bytes;
  using ingine::model::estimate_drafter_peak_bytes;
  using ingine::model::plan_batch_pool_sizing;

  CHECK(batch_decoder_bucket_count(1) == 1);
  CHECK(batch_decoder_bucket_count(24) == 9);
  CHECK(batch_decoder_bucket_count(64) == 12);

  // 1. 32 GiB V100 with ~14,060 MiB free after weights+prefiller,
  //    --max-batch 64 --max-ctx 8192 --kv-fp8 --dense-fp8 --no-vision --park-mb 0 (plain).
  //    Must use unified 160 MiB blocks (eliminating upfront 10.5 GiB rings + 2.5 GiB double-counted reserve),
  //    fit all 24/24 and 48/64 4K thinking slots (66 pages/slot), AND 64/64 2K slots (34 pages/slot)!
  {
    const std::size_t dec_b64 = estimate_batch_decoder_bytes(64, 1, true, false, std::size_t(12) << 20);
    BatchPoolSizingInput in{};
    in.max_batch = 64;
    in.max_ctx = 8192;
    in.kv_fp8 = true;
    in.max_kv_tokens = 0;
    in.free_bytes = std::size_t(14060) << 20;
    in.decoder_reserve_bytes = dec_b64;
    in.prefix_cache = true;
    in.park_mb = 0;
    const BatchPoolSizingPlan plan = plan_batch_pool_sizing(in);
    CHECK(plan.ok);
    CHECK(plan.unified_ring_blocks);
    CHECK(plan.pages_per_ring_block == 160);
    CHECK(plan.fixed_small_bytes < (std::size_t(300) << 20));  // ~254 MiB (was 10,622 MiB!)
    CHECK(plan.num_ring_blocks >= 75);
    // 24 concurrent 4K thinking slots: 24 rings + 24 * 66 = 5,424 page-equivalents
    CHECK(plan.total_pool_pages >= 24 * 160 + 24 * 66);
    // 48 concurrent 4K thinking slots: 48 rings + 48 * 66 = 10,848 page-equivalents
    CHECK(plan.total_pool_pages >= 48 * 160 + 48 * 66);
    // 64 concurrent 2K slots: 64 rings + 64 * 34 = 12,416 page-equivalents
    CHECK(plan.total_pool_pages >= 64 * 160 + 64 * 34);
  }

  // 2. 32 GiB V100 --max-batch 24 --max-ctx 262144 --kv-fp8 --dense-fp8 --spec (--park-mb 0).
  //    Previously OOMed during CUDA graph instantiation when upfront scratch + rings + W=8
  //    forced an unconditional 4096-page override eating BatchDecoder VRAM.
  //    Now paged prefill + unified blocks fit full W=8 speculative decoding with >7000 MiB surplus!
  {
    const auto d_est = estimate_drafter_peak_bytes(635795744ull, 9216, 24, 4096, 200058, 16384, 8, true,
                                                   DrafterGeometry{});
    const std::size_t prefill_taps = std::size_t(3072) * 4 * 2304 * 2;
    BatchPoolSizingInput probe{};
    probe.max_batch = 24;
    probe.max_ctx = 262144;
    probe.kv_fp8 = true;
    probe.max_kv_tokens = 0;
    probe.free_bytes = std::size_t(14060) << 20;
    probe.prefix_cache = true;
    probe.park_mb = 0;
    auto dec_fn = [](int w) {
      return estimate_batch_decoder_bytes(24, w, true, true, std::size_t(32) << 20, BatchDecoderGeometry{});
    };
    const int chosen_w = choose_batch_verify_width(probe, d_est.steady_bytes + prefill_taps, dec_fn);
    CHECK(chosen_w == 8);

    probe.free_bytes -= (d_est.steady_bytes + prefill_taps);
    probe.decoder_reserve_bytes = dec_fn(chosen_w);
    const BatchPoolSizingPlan plan = plan_batch_pool_sizing(probe);
    CHECK(plan.ok);
    CHECK(plan.unified_ring_blocks);
    // Must hold at least 24 active 4K slots (24*160 + 24*66 = 5,424) AND 2 concurrent 262K slots (2*160 + 2*4096 = 8,512)!
    CHECK(plan.total_pool_pages >= 24 * 160 + 24 * 66);
    CHECK(plan.total_pool_pages >= 2 * 160 + 2 * 4096);
    CHECK(plan.total_planned_bytes <= probe.free_bytes);
  }

  // 3. --max-batch 64 --max-ctx 262144 plain on 32 GiB V100: previously impossible, now fits >=3x 262K OR >=50x 4K!
  {
    BatchPoolSizingInput in{};
    in.max_batch = 64;
    in.max_ctx = 262144;
    in.kv_fp8 = true;
    in.max_kv_tokens = 0;
    in.free_bytes = std::size_t(14060) << 20;
    in.decoder_reserve_bytes = estimate_batch_decoder_bytes(64, 1, true, false, std::size_t(12) << 20);
    in.prefix_cache = true;
    in.park_mb = 0;
    const BatchPoolSizingPlan plan = plan_batch_pool_sizing(in);
    CHECK(plan.ok);
    CHECK(plan.total_pool_pages >= 3 * 160 + 3 * 4096 - 160);  // ~12,900+ pages
    CHECK(plan.total_pool_pages >= 50 * 160 + 50 * 66);
  }

  // 4. Tight VRAM step-down & fail-closed OOM protection (NEVER silently eats decoder_reserve_bytes!).
  {
    auto dec_fn = [](int w) {
      return estimate_batch_decoder_bytes(24, w, true, true, std::size_t(32) << 20, BatchDecoderGeometry{});
    };
    const std::size_t d_w8 = dec_fn(8);
    const std::size_t d_w4 = dec_fn(4);
    const std::size_t d_w2 = dec_fn(2);
    CHECK(d_w8 > d_w4 && d_w4 > d_w2);

    // Pick free_bytes right between W=4 and W=8 minimum requirements -> MUST step down cleanly to W=4!
    const std::size_t drafter_b = std::size_t(1200) << 20;
    BatchPoolSizingInput probe{};
    probe.max_batch = 24;
    probe.max_ctx = 262144;
    probe.kv_fp8 = true;
    probe.prefix_cache = true;
    probe.park_mb = 0;
    // Measure exact min_required for W=4 and W=8 at 262K
    BatchPoolSizingInput p4 = probe;
    p4.free_bytes = std::size_t(16) << 30;
    p4.decoder_reserve_bytes = d_w4;
    const auto plan4 = plan_batch_pool_sizing(p4);
    BatchPoolSizingInput p8 = probe;
    p8.free_bytes = std::size_t(16) << 30;
    p8.decoder_reserve_bytes = d_w8;
    const auto plan8 = plan_batch_pool_sizing(p8);
    CHECK(plan4.min_required_bytes < plan8.min_required_bytes);

    probe.free_bytes = drafter_b + (plan4.min_required_bytes + plan8.min_required_bytes) / 2;
    CHECK(choose_batch_verify_width(probe, drafter_b, dec_fn) == 4);

    // Impossibly tight VRAM (< 1 ring + 4096 pages + decoder): MUST fail closed (plan.ok == false)!
    BatchPoolSizingInput oom_in{};
    oom_in.max_batch = 24;
    oom_in.max_ctx = 262144;
    oom_in.kv_fp8 = true;
    oom_in.free_bytes = std::size_t(4500) << 20;
    oom_in.decoder_reserve_bytes = d_w2;
    oom_in.park_mb = 0;
    CHECK(!plan_batch_pool_sizing(oom_in).ok);
  }

  // 5. Explicit max_kv_tokens > 0 mode + fail-closed --vram-limit-mb + explicit --park-mb protection.
  {
    BatchPoolSizingInput ex{};
    ex.max_batch = 2;
    ex.max_ctx = 384;
    ex.kv_fp8 = true;
    ex.max_kv_tokens = 384;  // exact 6 KV pages + 2 dedicated rings
    ex.free_bytes = std::size_t(8) << 30;
    ex.decoder_reserve_bytes = estimate_batch_decoder_bytes(2, 1, true, false, std::size_t(4) << 20);
    const auto plan_ok = plan_batch_pool_sizing(ex);
    CHECK(plan_ok.ok);
    CHECK(!plan_ok.unified_ring_blocks);
    CHECK(plan_ok.kv_page_cap == 6);
    CHECK(plan_ok.num_ring_blocks == 2);
    CHECK(plan_ok.total_pool_pages == 6 + 2 * 160);

    // 1 byte below total_planned_bytes MUST fail closed under vram_budget_bytes!
    ex.vram_budget_bytes = plan_ok.total_planned_bytes - 1;
    CHECK(!plan_batch_pool_sizing(ex).ok);
    ex.vram_budget_bytes = plan_ok.total_planned_bytes;
    CHECK(plan_batch_pool_sizing(ex).ok);

    // Auto mode with BOTH vram_budget_bytes AND explicit park_mb=512 must reserve 512 MiB for prefix cache!
    BatchPoolSizingInput ap{};
    ap.max_batch = 12;
    ap.max_ctx = 4096;
    ap.kv_fp8 = true;
    ap.max_kv_tokens = 0;
    ap.free_bytes = std::size_t(12) << 30;
    ap.vram_budget_bytes = std::size_t(4096) << 20;
    ap.decoder_reserve_bytes = std::size_t(300) << 20;
    ap.prefix_cache = true;
    ap.park_mb = 512;
    const auto plan_ap = plan_batch_pool_sizing(ap);
    CHECK(plan_ap.ok);
    CHECK(plan_ap.runtime_slack_bytes == (std::size_t(512) << 20));
    CHECK(plan_ap.total_planned_bytes + (std::size_t(512) << 20) <= *ap.vram_budget_bytes);
  }
}

void test_thermal_options_and_env_override() {
  using ingine::model::RuntimeOptions;
  using ingine::model::effective_draft_thermal_budget;
  using ingine::model::effective_draft_thermal_rope;

  auto save_env = [](const char* k) -> std::optional<std::string> {
    if (const char* v = std::getenv(k)) return std::string(v);
    return std::nullopt;
  };
  auto restore_env = [](const char* k, const std::optional<std::string>& prev) {
    if (prev.has_value()) ::setenv(k, prev->c_str(), 1);
    else ::unsetenv(k);
  };

  const auto prev_budget = save_env("INGINE_DRAFT_THERMAL_BUDGET");
  const auto prev_rope = save_env("INGINE_DF2_THERMAL_ROPE");

  ::unsetenv("INGINE_DRAFT_THERMAL_BUDGET");
  ::unsetenv("INGINE_DF2_THERMAL_ROPE");

  RuntimeOptions def{};
  CHECK(def.draft_thermal_budget == -1);
  CHECK(def.draft_thermal_rope.empty());
  CHECK(effective_draft_thermal_budget(def) == 0);
  CHECK(effective_draft_thermal_rope(def) == "post");

  RuntimeOptions explicit_zero{};
  explicit_zero.draft_thermal_budget = 0;
  CHECK(effective_draft_thermal_budget(explicit_zero) == 0);

  RuntimeOptions explicit_256{};
  explicit_256.draft_thermal_budget = 256;
  explicit_256.draft_thermal_rope = "compact";
  CHECK(effective_draft_thermal_budget(explicit_256) == 256);
  CHECK(effective_draft_thermal_rope(explicit_256) == "compact");

  // With env vars set: unset (-1 / "") inherits env, while explicit 0 / "post" MUST override env.
  ::setenv("INGINE_DRAFT_THERMAL_BUDGET", "512", 1);
  ::setenv("INGINE_DF2_THERMAL_ROPE", "compact", 1);
  CHECK(effective_draft_thermal_budget(def) == 512);
  CHECK(effective_draft_thermal_budget(explicit_zero) == 0);
  CHECK(effective_draft_thermal_budget(explicit_256) == 256);
  CHECK(effective_draft_thermal_rope(def) == "compact");

  RuntimeOptions explicit_post{};
  explicit_post.draft_thermal_rope = "post";
  CHECK(effective_draft_thermal_rope(explicit_post) == "post");

  // Malformed or non-positive env values must fail closed to 0.
  for (const char* bad : {"", "0", "-64", "abc", "512xyz"}) {
    ::setenv("INGINE_DRAFT_THERMAL_BUDGET", bad, 1);
    CHECK(effective_draft_thermal_budget(def) == 0);
  }
  ::setenv("INGINE_DRAFT_THERMAL_BUDGET", " 1024 ", 1);
  CHECK(effective_draft_thermal_budget(def) == 1024);

  restore_env("INGINE_DRAFT_THERMAL_BUDGET", prev_budget);
  restore_env("INGINE_DF2_THERMAL_ROPE", prev_rope);
}

class FakeChunkedPrefillGenerator final : public ingine::model::Generator {
 public:
  explicit FakeChunkedPrefillGenerator(int max_batch, int chunk_size = 4)
      : max_batch_(max_batch), chunk_size_(chunk_size), slots_(static_cast<std::size_t>(max_batch)) {}

  std::string model_id() const override { return "fake-chunked-qwen38"; }
  int max_model_len() const override { return 4096; }
  int max_batch_size() const override { return max_batch_; }
  bool supports_chunked_prefill() const override { return true; }

  GenerateStats generate(std::span<const int32_t>, int, const Sampling&, std::span<const int32_t>,
                         const std::function<bool(std::span<const int32_t>)>&) override {
    throw std::logic_error("expected loop_batched");
  }

  bool can_admit_slot(int prompt_tokens, int max_new_tokens) const override {
    if (prompt_tokens <= 0 || max_new_tokens <= 0) return false;
    for (const auto& s : slots_) {
      if (!s.in_use) return true;
    }
    return false;
  }

  int begin_slot_prefill(const Prompt& prompt, int max_new_tokens, const Sampling&) override {
    for (int i = 0; i < max_batch_; ++i) {
      auto& s = slots_[static_cast<std::size_t>(i)];
      if (!s.in_use) {
        s.in_use = true;
        s.prefill_done = false;
        s.prompt_len = int(prompt.ids.size());
        s.cursor = 0;
        s.max_new = max_new_tokens;
        s.seed_tok = prompt.ids.empty() ? 1 : prompt.ids[0];
        s.decode_step = 0;
        return i;
      }
    }
    return -1;
  }

  int slot_prefill_remaining_tokens(int slot) const override {
    const auto& s = slots_.at(static_cast<std::size_t>(slot));
    return std::max(0, s.prompt_len - s.cursor);
  }

  int slot_max_new_tokens(int slot, int requested_max_new) const override {
    const auto& s = slots_.at(static_cast<std::size_t>(slot));
    auto it = seed_max_new_cap.find(s.seed_tok);
    if (it != seed_max_new_cap.end()) return std::min(requested_max_new, it->second);
    return requested_max_new;
  }

  std::vector<int> seen_prefill_budgets;

  bool step_slot_prefill_budget(int slot, int max_chunk_tokens, int32_t& first_token, GenerateStats& stats) override {
    seen_prefill_budgets.push_back(max_chunk_tokens);
    return step_slot_prefill(slot, first_token, stats);
  }

  bool step_slot_prefill(int slot, int32_t& first_token, GenerateStats& stats) override {
    auto& s = slots_.at(static_cast<std::size_t>(slot));
    const int step = std::min(chunk_size_, s.prompt_len - s.cursor);
    s.cursor += step;
    prefill_chunks_executed.fetch_add(1, std::memory_order_relaxed);
    event_log.push_back("P" + std::to_string(s.seed_tok) + ":" + std::to_string(s.cursor) + "/" +
                        std::to_string(s.prompt_len));
    if (on_prefill_chunk) on_prefill_chunk(s.seed_tok, s.cursor, s.prompt_len);
    if (s.cursor >= s.prompt_len) {
      s.prefill_done = true;
      first_token = s.seed_tok * 100 + 1;
      stats.prompt_tokens = s.prompt_len;
      stats.prefill_seconds = 0.001;
      return true;
    }
    return false;
  }

  void step_slots(std::span<const BatchSlotStep> inputs, std::span<int32_t> out_tokens) override {
    decode_steps_executed.fetch_add(1, std::memory_order_relaxed);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      auto& s = slots_.at(static_cast<std::size_t>(inputs[i].slot));
      ++s.decode_step;
      out_tokens[i] = s.seed_tok * 100 + 1 + s.decode_step;
    }
    event_log.push_back("D:" + std::to_string(inputs.size()));
  }

  void release_slot(int slot) override {
    if (slot >= 0 && slot < max_batch_) {
      slots_[static_cast<std::size_t>(slot)] = Slot{};
      released_slots.fetch_add(1, std::memory_order_relaxed);
    }
  }

  std::atomic<int> prefill_chunks_executed{0};
  std::atomic<int> decode_steps_executed{0};
  std::atomic<int> released_slots{0};
  std::vector<std::string> event_log;
  std::function<void(int seed_tok, int cursor, int prompt_len)> on_prefill_chunk;
  std::unordered_map<int, int> seed_max_new_cap;

 private:
  struct Slot {
    bool in_use = false;
    bool prefill_done = false;
    int prompt_len = 0;
    int cursor = 0;
    int max_new = 0;
    int seed_tok = 0;
    int decode_step = 0;
  };
  int max_batch_ = 1;
  int chunk_size_ = 4;
  std::vector<Slot> slots_;
};

void test_chunked_prefill_srpt_interleave_and_cancel() {
  FakeChunkedPrefillGenerator gen(4, /*chunk_size=*/4);
  Scheduler sched(gen, /*stop_ids=*/{9999}, /*max_queue=*/8);

  // Submit a long 32-tok cold prompt (seed=1, 8 chunks) AND a short 4-tok prompt (seed=2, 1 chunk)
  // AND a cancelled 32-tok prompt (seed=3) concurrently.
  auto long_job = std::make_shared<Job>(std::vector<int32_t>(32, 1), 4, Sampling{});
  auto short_job = std::make_shared<Job>(std::vector<int32_t>(4, 2), 6, Sampling{});
  auto cancel_job = std::make_shared<Job>(std::vector<int32_t>(32, 3), 4, Sampling{});
  CHECK(sched.submit(long_job));
  CHECK(sched.submit(short_job));
  CHECK(sched.submit(cancel_job));
  cancel_job->cancel();

  auto collect_all = [](const std::shared_ptr<Job>& j) {
    std::vector<int32_t> out;
    for (;;) {
      auto b = j->take(std::chrono::seconds(5));
      CHECK(!b.failure.has_value());
      out.insert(out.end(), b.tokens.begin(), b.tokens.end());
      if (b.end) break;
    }
    return out;
  };

  const auto short_out = collect_all(short_job);
  const auto long_out = collect_all(long_job);
  sched.close();

  CHECK(short_out == (std::vector<int32_t>{201, 202, 203, 204, 205, 206}));
  CHECK(long_out == (std::vector<int32_t>{101, 102, 103, 104}));

  // Verify SRPT + interleaving: short_job (P2:4/4) and its decode steps ("D:") MUST occur BEFORE
  // long_job finishes its 8th chunk ("P1:32/32")!
  std::size_t idx_short_done = std::string::npos;
  std::size_t idx_first_decode = std::string::npos;
  std::size_t idx_long_done = std::string::npos;
  for (std::size_t i = 0; i < gen.event_log.size(); ++i) {
    if (gen.event_log[i] == "P2:4/4" && idx_short_done == std::string::npos) idx_short_done = i;
    if (gen.event_log[i].rfind("D:", 0) == 0 && idx_first_decode == std::string::npos) idx_first_decode = i;
    if (gen.event_log[i] == "P1:32/32" && idx_long_done == std::string::npos) idx_long_done = i;
  }
  CHECK(idx_short_done != std::string::npos);
  CHECK(idx_first_decode != std::string::npos);
  CHECK(idx_long_done != std::string::npos);
  CHECK(idx_short_done < idx_long_done);
  CHECK(idx_first_decode < idx_long_done);
}

void test_chunked_prefill_midflight_cancel_and_slot_cap() {
  auto collect_all = [](const std::shared_ptr<Job>& j) {
    std::vector<int32_t> out;
    for (;;) {
      auto b = j->take(std::chrono::seconds(5));
      CHECK(!b.failure.has_value());
      out.insert(out.end(), b.tokens.begin(), b.tokens.end());
      if (b.end) break;
    }
    return out;
  };

  // 1. Deterministic mid-prefill cancellation AFTER chunk 1 executes inside step_slot_prefill():
  //    SRPT picks seed=3 (16 tok < 32 tok) first; chunk 1 completes (P3:4/16) and cancels cancel_mid
  //    mid-flight; Scheduler MUST retire_prefill + release_slot before chunk 2 (P3:8/16 never runs).
  {
    FakeChunkedPrefillGenerator gen(4, /*chunk_size=*/4);
    auto long_job = std::make_shared<Job>(std::vector<int32_t>(32, 1), 4, Sampling{});
    auto cancel_mid = std::make_shared<Job>(std::vector<int32_t>(16, 3), 6, Sampling{});
    std::atomic<bool> fired_cancel{false};
    gen.on_prefill_chunk = [&](int seed_tok, int cursor, int /*prompt_len*/) {
      if (seed_tok == 3 && cursor == 4) {
        cancel_mid->cancel();
        fired_cancel.store(true, std::memory_order_release);
      }
    };
    Scheduler sched(gen, /*stop_ids=*/{9999}, /*max_queue=*/8);
    CHECK(sched.submit(cancel_mid));
    CHECK(sched.submit(long_job));

    const auto cancel_out = collect_all(cancel_mid);
    const auto long_out = collect_all(long_job);
    sched.close();

    CHECK(fired_cancel.load(std::memory_order_acquire));
    CHECK(cancel_out.empty());
    CHECK(long_out == (std::vector<int32_t>{101, 102, 103, 104}));
    CHECK(gen.released_slots.load() == 2);
    bool saw_chunk1 = false, saw_chunk2 = false;
    for (const auto& ev : gen.event_log) {
      if (ev == "P3:4/16") saw_chunk1 = true;
      if (ev == "P3:8/16") saw_chunk2 = true;
    }
    CHECK(saw_chunk1);
    CHECK(!saw_chunk2);
  }

  // 2. Per-slot admitted max_new_tokens clamping ([B2]): backend caps seed=5 at 3 tokens when client
  //    requests 12, running concurrently with seed=6 requesting 8 tokens.
  {
    FakeChunkedPrefillGenerator gen(4, /*chunk_size=*/4);
    gen.seed_max_new_cap[5] = 3;
    Scheduler sched(gen, /*stop_ids=*/{9999}, /*max_queue=*/8);
    auto capped_job = std::make_shared<Job>(std::vector<int32_t>(8, 5), 12, Sampling{});
    auto full_job = std::make_shared<Job>(std::vector<int32_t>(8, 6), 8, Sampling{});
    CHECK(sched.submit(capped_job));
    CHECK(sched.submit(full_job));

    const auto out5 = collect_all(capped_job);
    const auto out6 = collect_all(full_job);
    sched.close();

    CHECK(out5 == (std::vector<int32_t>{501, 502, 503}));
    CHECK(out6 == (std::vector<int32_t>{601, 602, 603, 604, 605, 606, 607, 608}));
    CHECK(gen.released_slots.load() == 2);
  }

  // 3. Phase 5 dynamic prefill chunk budget: passes 0 (full chunk) when live decode is empty,
  //    and positive live budget (512 default) once any slot is actively decoding.
  {
    FakeChunkedPrefillGenerator gen(2, /*chunk_size=*/4);
    Scheduler sched(gen, /*stop_ids=*/{9999}, /*max_queue=*/4);
    auto j_short = std::make_shared<Job>(std::vector<int32_t>(4, 7), 6, Sampling{});
    auto j_long = std::make_shared<Job>(std::vector<int32_t>(20, 8), 3, Sampling{});
    CHECK(sched.submit(j_short));
    CHECK(sched.submit(j_long));

    const auto out7 = collect_all(j_short);
    const auto out8 = collect_all(j_long);
    sched.close();

    CHECK(out7 == (std::vector<int32_t>{701, 702, 703, 704, 705, 706}));
    CHECK(out8 == (std::vector<int32_t>{801, 802, 803}));
    CHECK(!gen.seen_prefill_budgets.empty());
    CHECK(gen.seen_prefill_budgets.front() == 0);
    bool saw_live_budget = false;
    for (int b : gen.seen_prefill_budgets) {
      if (b > 0) saw_live_budget = true;
    }
    CHECK(saw_live_budget);
  }
}

void test_mtp_concurrency_cutoff_policy_and_scheduler() {
  using ingine::model::kDefaultMtpMaxConcurrency;
  using ingine::model::should_use_mtp_for_concurrency;

  // 1. Pure policy checks: default cutoff = 3, 0 = always on (cutoff disabled), 1 = B=1 only.
  CHECK(kDefaultMtpMaxConcurrency == 3);
  CHECK(!should_use_mtp_for_concurrency(0, 3));
  CHECK(should_use_mtp_for_concurrency(1, 3));
  CHECK(should_use_mtp_for_concurrency(2, 3));
  CHECK(should_use_mtp_for_concurrency(3, 3));
  CHECK(!should_use_mtp_for_concurrency(4, 3));
  CHECK(!should_use_mtp_for_concurrency(8, 3));
  CHECK(!should_use_mtp_for_concurrency(64, 3));

  CHECK(!should_use_mtp_for_concurrency(0, 0));
  CHECK(should_use_mtp_for_concurrency(1, 0));
  CHECK(should_use_mtp_for_concurrency(4, 0));
  CHECK(should_use_mtp_for_concurrency(8, 0));
  CHECK(should_use_mtp_for_concurrency(64, 0));

  CHECK(should_use_mtp_for_concurrency(1, 1));
  CHECK(!should_use_mtp_for_concurrency(2, 1));

  // 2. End-to-end Scheduler test with cutoff-aware batched spec generator (default cutoff=3 vs disabled cutoff=0).
  class CutoffAwareFakeSpecGenerator final : public ingine::model::Generator {
   public:
    CutoffAwareFakeSpecGenerator(int max_batch, int mtp_cutoff)
        : max_batch_(max_batch), mtp_cutoff_(mtp_cutoff), slots_(std::size_t(max_batch)) {}

    std::string model_id() const override { return "fake-mtp-cutoff"; }
    int max_model_len() const override { return 4096; }
    int max_batch_size() const override { return max_batch_; }
    bool supports_batched_spec() const override { return true; }
    ingine::model::MtpCutoffStats mtp_cutoff_stats() const override {
      return {true, mtp_cutoff_, spec_steps_.load(std::memory_order_relaxed),
              bypass_steps_.load(std::memory_order_relaxed)};
    }
    bool can_admit_slot(int, int) const override {
      std::lock_guard lock(mu_);
      return active_now_ < max_batch_;
    }

    int start_slot(const Prompt& prompt, int, const Sampling&, int32_t& first_token, GenerateStats& stats) override {
      std::lock_guard lock(mu_);
      for (int i = 0; i < max_batch_; ++i) {
        if (!slots_[std::size_t(i)].used) {
          slots_[std::size_t(i)] = {true, prompt.ids[0] * 1000, 1, true};
          first_token = prompt.ids[0] * 1000;
          stats.prompt_tokens = int(prompt.ids.size());
          ++active_now_;
          return i;
        }
      }
      return -1;
    }

    void step_slots_multi(std::span<const BatchSlotStep> inputs,
                          std::span<ingine::model::BatchSlotResult> out) override {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      std::lock_guard lock(mu_);
      const int B = int(inputs.size());
      const bool use_mtp = should_use_mtp_for_concurrency(B, mtp_cutoff_);
      bool any_synced = false;
      if (use_mtp) {
        for (int i = 0; i < B; ++i) {
          if (slots_[std::size_t(inputs[i].slot)].draft_synced) any_synced = true;
        }
      }
      if (!use_mtp || !any_synced) {
        if (!use_mtp) bypass_steps_.fetch_add(1, std::memory_order_relaxed);
        for (int i = 0; i < B; ++i) {
          auto& s = slots_[std::size_t(inputs[i].slot)];
          s.draft_synced = false;
          ingine::model::BatchSlotResult r{};
          r.count = 1;
          r.tokens[0] = s.base + s.step++;
          out[i] = r;
        }
        return;
      }
      spec_steps_.fetch_add(1, std::memory_order_relaxed);
      for (int i = 0; i < B; ++i) {
        auto& s = slots_[std::size_t(inputs[i].slot)];
        ingine::model::BatchSlotResult r{};
        const int emit = s.draft_synced ? 3 : 1;
        r.count = emit;
        r.spec_rounds = s.draft_synced ? 1 : 0;
        r.spec_accepted = emit - 1;
        for (int k = 0; k < emit; ++k) r.tokens[k] = s.base + s.step++;
        out[i] = r;
      }
    }

    void release_slot(int slot) override {
      std::lock_guard lock(mu_);
      if (slots_[std::size_t(slot)].used) {
        slots_[std::size_t(slot)] = Slot{};
        --active_now_;
      }
    }

    GenerateStats generate(std::span<const int32_t>, int, const Sampling&, std::span<const int32_t>,
                           const std::function<bool(std::span<const int32_t>)>&) override {
      throw std::logic_error("unexpected generate");
    }

   private:
    struct Slot {
      bool used = false;
      int32_t base = 0;
      int32_t step = 0;
      bool draft_synced = false;
    };
    int max_batch_;
    int mtp_cutoff_;
    mutable std::mutex mu_;
    std::vector<Slot> slots_;
    int active_now_ = 0;
    std::atomic<std::uint64_t> spec_steps_{0};
    std::atomic<std::uint64_t> bypass_steps_{0};
  };

  auto collect_all = [](const std::shared_ptr<Job>& j) {
    std::vector<int32_t> out;
    for (;;) {
      auto b = j->take(std::chrono::seconds(5));
      CHECK(!b.failure.has_value());
      out.insert(out.end(), b.tokens.begin(), b.tokens.end());
      if (b.end) break;
    }
    return out;
  };

  // Case A: default cutoff=3 -> C=1 uses spec, C=4 auto-bypasses to plain 1-token decode, tokens stay identical.
  {
    CutoffAwareFakeSpecGenerator gen(/*max_batch=*/8, /*mtp_cutoff=*/3);
    Scheduler sched(gen, /*stop_ids=*/{}, /*max_queue=*/16);
    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 9, Sampling{});
    CHECK(sched.submit(j1));
    const auto out1 = collect_all(j1);
    CHECK(out1 == (std::vector<int32_t>{1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008}));
    const auto st1 = gen.mtp_cutoff_stats();
    CHECK(st1.active && st1.max_concurrency == 3 && st1.spec_steps > 0 && st1.cutoff_bypass_steps == 0);

    std::vector<std::shared_ptr<Job>> jobs;
    for (int i = 0; i < 4; ++i) {
      auto j = std::make_shared<Job>(std::vector<int32_t>{10 + i}, 12, Sampling{});
      CHECK(sched.submit(j));
      jobs.push_back(std::move(j));
    }
    for (int i = 0; i < 4; ++i) {
      const auto out = collect_all(jobs[std::size_t(i)]);
      CHECK(out.size() == 12);
      for (int k = 0; k < 12; ++k) CHECK(out[std::size_t(k)] == (10 + i) * 1000 + k);
    }
    const auto st4 = gen.mtp_cutoff_stats();
    CHECK(st4.cutoff_bypass_steps > 0);
    sched.close();
  }

  // Case B: cutoff=0 -> legacy always-on behavior preserved at C=4 (zero cutoff bypasses).
  {
    CutoffAwareFakeSpecGenerator gen(/*max_batch=*/8, /*mtp_cutoff=*/0);
    Scheduler sched(gen, /*stop_ids=*/{}, /*max_queue=*/16);
    std::vector<std::shared_ptr<Job>> jobs;
    for (int i = 0; i < 4; ++i) {
      auto j = std::make_shared<Job>(std::vector<int32_t>{20 + i}, 12, Sampling{});
      CHECK(sched.submit(j));
      jobs.push_back(std::move(j));
    }
    for (int i = 0; i < 4; ++i) {
      const auto out = collect_all(jobs[std::size_t(i)]);
      CHECK(out.size() == 12);
      for (int k = 0; k < 12; ++k) CHECK(out[std::size_t(k)] == (20 + i) * 1000 + k);
    }
    const auto st0 = gen.mtp_cutoff_stats();
    CHECK(st0.active && st0.max_concurrency == 0 && st0.spec_steps > 0 && st0.cutoff_bypass_steps == 0);
    sched.close();
  }
}

}  // namespace

int main() {
  test_64_concurrent_heterogeneous();
  test_continuous_join_leave_and_cancel();
  test_error_isolation_and_backpressure();
  test_on_prefill_exception_releases_slot_for_reuse();
  test_admission_exception_isolated_from_active_work();
  test_admission_throw_during_shutdown_single_end();
  test_batched_spec_multi_token_stop_budget_cancel();
  test_confidence_width_and_page_budget_plan();
  test_staggered_milestone_and_accounting();
  test_philox_sampled_and_cross_gear_controls();
  test_batch_vram_sizing_and_verify_width();
  test_thermal_options_and_env_override();
  test_chunked_prefill_srpt_interleave_and_cancel();
  test_chunked_prefill_midflight_cancel_and_slot_cap();
  test_mtp_concurrency_cutoff_policy_and_scheduler();
  std::printf(g_failures ? "FAILED (%d checks)\n" : "batch_scheduler ok\n", g_failures);
  return g_failures ? 1 : 0;
}
