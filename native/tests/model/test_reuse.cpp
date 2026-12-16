// Prompt checkpoints on the full model with speculative decoding (DSpark drafter + verify graphs): a follow-up
// that restores the checkpoint of its prompt prefix generates exactly what the strict-prefix path generates
// (same prefill chunk boundaries), greedy and sampled, with the generation between them longer than the
// 1024-slot rings and crossing drafter context buckets. Needs the model (~22 GB of GPU memory).
#include "common/test_util.h"
#include "core/arena.h"
#include "model/runtime.h"

#include "ingine/generator.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace ingine::model;

int main() {
  if (ingine::test::skip_without_gpu()) return ingine::test::kSkip;
  const std::filesystem::path dir = INGINE_MODEL_DIR;
  if (!std::filesystem::exists(dir / "mtp.safetensors")) {
    std::printf("skip: no model at %s\n", dir.c_str());
    return ingine::test::kSkip;
  }
  RuntimeOptions opt;
  opt.model_dir = dir;
  opt.max_ctx = 8192;  // drafter buckets 1024, 2048, 4096, 8192
  opt.dense_fp8 = opt.kv_fp8 = opt.spec = true;
  opt.prefill_chunk = 512;
  opt.park_mb = 0;  // the checkpoint tests below see no parked conversations
  auto gen = make_generator(opt);

  ingine::test::Rng rng(3);
  // a prompt of ordinary token ids (no special tokens), 900 long: generation crosses the 1024 bucket
  auto random_ids = [&](int n) {
    std::vector<std::int32_t> v(static_cast<std::size_t>(n));
    for (auto& t : v) t = std::int32_t(1000 + rng.next() % 50000);
    return v;
  };
  const std::vector<std::int32_t> prompt = random_ids(900), other = random_ids(300);
  struct Out {
    std::vector<std::int32_t> tokens;
    GenerateStats stats;
  };
  auto run = [&](const std::vector<std::int32_t>& ids, int max_new, const Sampling& sp) {
    Out o;
    o.stats = gen->generate(ids, max_new, sp, {}, [&](std::span<const std::int32_t> t) {
      o.tokens.insert(o.tokens.end(), t.begin(), t.end());
      return true;
    });
    return o;
  };
  bool ok = true;
  struct FailSampled200 {
    bool captured = false;
    std::vector<std::int32_t> follow, x, z, z2, z3;
    Sampling follow_sp;
  } fail200;
  auto first_diff_idx = [](const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
    std::size_t i = 0;
    const std::size_t n = std::min(a.size(), b.size());
    while (i < n && a[i] == b[i]) ++i;
    return i;
  };
  Sampling greedy;
  greedy.temperature = 0.f;
  greedy.loop_guard.mode = PolicyMode::ForceOff;
  Sampling sampled;
  sampled.temperature = 1.f;
  sampled.seed = 5;
  sampled.loop_guard.mode = PolicyMode::ForceOff;
  for (const auto& [name, sp] : {std::pair{"greedy", greedy}, std::pair{"sampled", sampled}}) {
    Sampling follow_sp = sp;
    follow_sp.seed = 9;
    for (const int g_len : {200, 1300}) {
      run(other, 4, sp);
      const Out g = run(prompt, g_len, sp);
      std::vector<std::int32_t> follow = prompt;
      follow.insert(follow.end(), g.tokens.begin(), g.tokens.begin() + 2);
      const std::vector<std::int32_t> y = random_ids(40);
      follow.insert(follow.end(), y.begin(), y.end());
      const Out x = run(follow, 64, follow_sp);
      run(other, 4, sp);
      run(prompt, 0, sp);
      const Out z = run(follow, 64, follow_sp);
      const bool good = int(g.tokens.size()) == g_len && x.stats.reuse == Reuse::Checkpoint &&
                        z.stats.reuse == Reuse::Extend && x.stats.reused_tokens == int(prompt.size()) &&
                        z.stats.reused_tokens == int(prompt.size()) && x.tokens == z.tokens;
      std::printf("%s checkpoint restore equals the strict-prefix path with spec (%s, G %d tokens): %zu tokens\n",
                  good ? "PASS" : "FAIL", name, g_len, x.tokens.size());
      if (!good) {
        std::size_t first = 0;
        const std::size_t nmin = std::min(x.tokens.size(), z.tokens.size());
        while (first < nmin && x.tokens[first] == z.tokens[first]) ++first;
        std::printf("  DIAG %s G=%d: g_len=%zu x_reuse=%s/%d z_reuse=%s/%d first_diff=%zu len=(%zu vs %zu) "
                    "tok=(%d vs %d) rounds=(%d vs %d) acc=(%d vs %d)\n",
                    name, g_len, g.tokens.size(), to_string(x.stats.reuse), x.stats.reused_tokens,
                    to_string(z.stats.reuse), z.stats.reused_tokens, first, x.tokens.size(), z.tokens.size(),
                    first < x.tokens.size() ? x.tokens[first] : -1, first < z.tokens.size() ? z.tokens[first] : -1,
                    x.stats.spec_rounds, z.stats.spec_rounds, x.stats.spec_accepted, z.stats.spec_accepted);
        const Out oz2 = run(other, 4, sp);
        run(prompt, 0, sp);
        const Out z2 = run(follow, 64, follow_sp);
        std::size_t d_z2z = 0, d_z2x = 0;
        const std::size_t n2z = std::min(z2.tokens.size(), z.tokens.size());
        while (d_z2z < n2z && z2.tokens[d_z2z] == z.tokens[d_z2z]) ++d_z2z;
        const std::size_t n2x = std::min(z2.tokens.size(), x.tokens.size());
        while (d_z2x < n2x && z2.tokens[d_z2x] == x.tokens[d_z2x]) ++d_z2x;
        std::printf("  DIAG %s G=%d repeat: z2_eq_z=%d z2_eq_x=%d diff(z2,z)=%zu diff(z2,x)=%zu "
                    "z2_reuse=%s/%d z2_rounds=%d z2_acc=%d\n",
                    name, g_len, z2.tokens == z.tokens ? 1 : 0, z2.tokens == x.tokens ? 1 : 0,
                    d_z2z, d_z2x, to_string(z2.stats.reuse), z2.stats.reused_tokens,
                    z2.stats.spec_rounds, z2.stats.spec_accepted);
        const Out oz3 = run(other, 4, sp);
        run(prompt, 0, sp);
        const Out z3 = run(follow, 64, follow_sp);
        std::size_t d_z3z2 = 0, d_z3z = 0;
        const std::size_t n32 = std::min(z3.tokens.size(), z2.tokens.size());
        while (d_z3z2 < n32 && z3.tokens[d_z3z2] == z2.tokens[d_z3z2]) ++d_z3z2;
        const std::size_t n3z = std::min(z3.tokens.size(), z.tokens.size());
        while (d_z3z < n3z && z3.tokens[d_z3z] == z.tokens[d_z3z]) ++d_z3z;
        std::printf("  DIAG %s G=%d repeat3: other_eq=%d z3_eq_z2=%d z3_eq_z=%d z3_eq_x=%d "
                    "diff(z3,z2)=%zu diff(z3,z)=%zu z3_reuse=%s/%d z3_rounds=%d z3_acc=%d tok0=(%d,%d,%d,%d)\n",
                    name, g_len, oz3.tokens == oz2.tokens ? 1 : 0, z3.tokens == z2.tokens ? 1 : 0,
                    z3.tokens == z.tokens ? 1 : 0, z3.tokens == x.tokens ? 1 : 0, d_z3z2, d_z3z,
                    to_string(z3.stats.reuse), z3.stats.reused_tokens, z3.stats.spec_rounds, z3.stats.spec_accepted,
                    x.tokens.empty() ? -1 : x.tokens[0], z.tokens.empty() ? -1 : z.tokens[0],
                    z2.tokens.empty() ? -1 : z2.tokens[0], z3.tokens.empty() ? -1 : z3.tokens[0]);
        auto dump_window = [](const char* label, const std::vector<std::int32_t>& v, std::size_t at) {
          const std::size_t lo = at > 0 ? at - 1 : 0;
          const std::size_t hi = std::min(v.size(), at + 3);
          std::printf("    %s[%zu..%zu):", label, lo, hi);
          for (std::size_t i = lo; i < hi; ++i) std::printf(" %d", v[i]);
          std::printf("\n");
        };
        dump_window("x", x.tokens, first);
        dump_window("z", z.tokens, first);
        dump_window("z2", z2.tokens, first);
        if (d_z2z < n2z && d_z2z != first) {
          dump_window("z@z2", z.tokens, d_z2z);
          dump_window("z2@z2", z2.tokens, d_z2z);
        }
        if (d_z3z2 < n32 && d_z3z2 != first && d_z3z2 != d_z2z) {
          dump_window("z2@z3", z2.tokens, d_z3z2);
          dump_window("z3@z3", z3.tokens, d_z3z2);
        }
        if (std::string(name) == "sampled" && g_len == 200 && !fail200.captured) {
          fail200 = {true, follow, x.tokens, z.tokens, z2.tokens, z3.tokens, follow_sp};
        }
      }
      ok &= good;
    }
  }
  gen.reset();

  // Fail-only isolation probes for sampled G=200 (zero runtime cost when the checkpoint test passes).
  if (fail200.captured) {
    auto run_on = [](Generator& g_inst, const std::vector<std::int32_t>& ids, int max_new, const Sampling& sp) {
      Out o;
      o.stats = g_inst.generate(ids, max_new, sp, {}, [&](std::span<const std::int32_t> t) {
        o.tokens.insert(o.tokens.end(), t.begin(), t.end());
        return true;
      });
      return o;
    };
    {
      auto gf = make_generator(opt);
      run_on(*gf, prompt, 0, sampled);
      const Out c1 = run_on(*gf, fail200.follow, 64, fail200.follow_sp);
      run_on(*gf, other, 4, sampled);
      run_on(*gf, prompt, 0, sampled);
      const Out c2 = run_on(*gf, fail200.follow, 64, fail200.follow_sp);
      run_on(*gf, other, 4, sampled);
      run_on(*gf, prompt, 0, sampled);
      const Out c3 = run_on(*gf, fail200.follow, 64, fail200.follow_sp);
      std::printf("  DIAG iso fresh_spec: c1_eq_c2=%d c2_eq_c3=%d d(c1,c2)=%zu d(c2,c3)=%zu "
                  "d(c1,x)=%zu d(c1,z)=%zu d(c1,z2)=%zu rounds=(%d,%d,%d) acc=(%d,%d,%d) tok0=(%d,%d,%d)\n",
                  c1.tokens == c2.tokens ? 1 : 0, c2.tokens == c3.tokens ? 1 : 0,
                  first_diff_idx(c1.tokens, c2.tokens), first_diff_idx(c2.tokens, c3.tokens),
                  first_diff_idx(c1.tokens, fail200.x), first_diff_idx(c1.tokens, fail200.z),
                  first_diff_idx(c1.tokens, fail200.z2),
                  c1.stats.spec_rounds, c2.stats.spec_rounds, c3.stats.spec_rounds,
                  c1.stats.spec_accepted, c2.stats.spec_accepted, c3.stats.spec_accepted,
                  c1.tokens.empty() ? -1 : c1.tokens[0], c2.tokens.empty() ? -1 : c2.tokens[0],
                  c3.tokens.empty() ? -1 : c3.tokens[0]);
    }
    {
      RuntimeOptions opt_ns = opt;
      opt_ns.spec = false;
      auto gn = make_generator(opt_ns);
      run_on(*gn, other, 4, sampled);
      run_on(*gn, prompt, 200, sampled);
      const Out x_ns = run_on(*gn, fail200.follow, 64, fail200.follow_sp);
      run_on(*gn, other, 4, sampled);
      run_on(*gn, prompt, 0, sampled);
      const Out z_ns = run_on(*gn, fail200.follow, 64, fail200.follow_sp);
      run_on(*gn, other, 4, sampled);
      run_on(*gn, prompt, 0, sampled);
      const Out z2_ns = run_on(*gn, fail200.follow, 64, fail200.follow_sp);
      std::printf("  DIAG iso nospec: x_eq_z=%d z2_eq_z=%d d(x,z)=%zu d(z2,z)=%zu "
                  "x_reuse=%s/%d z_reuse=%s/%d tok0=(%d,%d,%d)\n",
                  x_ns.tokens == z_ns.tokens ? 1 : 0, z2_ns.tokens == z_ns.tokens ? 1 : 0,
                  first_diff_idx(x_ns.tokens, z_ns.tokens), first_diff_idx(z2_ns.tokens, z_ns.tokens),
                  to_string(x_ns.stats.reuse), x_ns.stats.reused_tokens,
                  to_string(z_ns.stats.reuse), z_ns.stats.reused_tokens,
                  x_ns.tokens.empty() ? -1 : x_ns.tokens[0], z_ns.tokens.empty() ? -1 : z_ns.tokens[0],
                  z2_ns.tokens.empty() ? -1 : z2_ns.tokens[0]);
    }
    {
      RuntimeOptions opt_bf = opt;
      opt_bf.kv_fp8 = false;
      auto gb = make_generator(opt_bf);
      run_on(*gb, prompt, 0, sampled);
      const Out c1 = run_on(*gb, fail200.follow, 64, fail200.follow_sp);
      run_on(*gb, other, 4, sampled);
      run_on(*gb, prompt, 0, sampled);
      const Out c2 = run_on(*gb, fail200.follow, 64, fail200.follow_sp);
      run_on(*gb, other, 4, sampled);
      run_on(*gb, prompt, 0, sampled);
      const Out c3 = run_on(*gb, fail200.follow, 64, fail200.follow_sp);
      std::printf("  DIAG iso bf16kv: c1_eq_c2=%d c2_eq_c3=%d d(c1,c2)=%zu d(c2,c3)=%zu "
                  "rounds=(%d,%d,%d) acc=(%d,%d,%d) tok0=(%d,%d,%d)\n",
                  c1.tokens == c2.tokens ? 1 : 0, c2.tokens == c3.tokens ? 1 : 0,
                  first_diff_idx(c1.tokens, c2.tokens), first_diff_idx(c2.tokens, c3.tokens),
                  c1.stats.spec_rounds, c2.stats.spec_rounds, c3.stats.spec_rounds,
                  c1.stats.spec_accepted, c2.stats.spec_accepted, c3.stats.spec_accepted,
                  c1.tokens.empty() ? -1 : c1.tokens[0], c2.tokens.empty() ? -1 : c2.tokens[0],
                  c3.tokens.empty() ? -1 : c3.tokens[0]);
    }
  }

  // Conversation parking: A (prompt, generate), B (unrelated prompt), A's follow-up, B's follow-up. The
  // follow-ups restore their parked conversation (only the new tokens prefilled) and generate what they
  // generate on a generator that never saw the other conversation; the follow-ups re-render the answer
  // differently from the generated tokens (the Checkpoint case). With room for one conversation (~200 MB
  // each), C after B evicts A; with room for none nothing is parked; the outputs stay the same.
  const std::vector<std::int32_t> a = random_ids(1500), b = random_ids(700), c = random_ids(400);
  auto follow_up = [&](const std::vector<std::int32_t>& p, const Out& o) {
    std::vector<std::int32_t> f = p;
    f.insert(f.end(), o.tokens.begin(), o.tokens.begin() + 2);
    const std::vector<std::int32_t> y = random_ids(40);
    f.insert(f.end(), y.begin(), y.end());
    return f;
  };
  for (const bool spec : {false, true}) {
    opt.spec = spec;
    const char* tag = spec ? "with spec" : "without spec";
    // the reference: each conversation alone
    opt.park_mb = 0;
    gen = make_generator(opt);
    const Out ra = run(a, 300, greedy), rb = run(b, 300, greedy);
    const std::vector<std::int32_t> fa = follow_up(a, ra), fb = follow_up(b, rb);
    run(a, 300, greedy);
    const Out rfa = run(fa, 64, greedy);
    run(b, 300, greedy);
    const Out rfb = run(fb, 64, greedy);
    // a follow-up without its conversation prefills everything (other chunk boundaries than the restore path)
    run(c, 8, greedy);
    const Out nfa = run(fa, 64, greedy);
    run(c, 8, greedy);
    const Out nfb = run(fb, 64, greedy);
    gen.reset();
    for (const int mb : {2048, 300, 40}) {
      opt.park_mb = mb;
      gen = make_generator(opt);
      const Out oa = run(a, 300, greedy), ob = run(b, 300, greedy);
      Out ofa, ofb;
      if (mb == 300) {
        run(c, 8, greedy);  // parks B, evicting A
        ofb = run(fb, 64, greedy);
        ofa = run(fa, 64, greedy);
      } else {
        ofa = run(fa, 64, greedy);
        ofb = run(fb, 64, greedy);
      }
      gen.reset();
      const Reuse want_a = mb == 2048 ? Reuse::Parked : Reuse::None;
      const Reuse want_b = mb == 40 ? Reuse::None : Reuse::Parked;
      const bool same = ofa.tokens == (want_a == Reuse::Parked ? rfa : nfa).tokens &&
                        ofb.tokens == (want_b == Reuse::Parked ? rfb : nfb).tokens;
      const bool good = oa.tokens == ra.tokens && ob.tokens == rb.tokens && same && ofa.stats.reuse == want_a &&
                        ofb.stats.reuse == want_b &&
                        (want_a != Reuse::Parked || ofa.stats.reused_tokens == int(a.size())) &&
                        (want_b != Reuse::Parked || ofb.stats.reused_tokens == int(b.size()));
      std::printf("%s interleaved conversations, %d MiB parking %s: follow-ups reuse %s %d / %s %d, outputs %s\n",
                  good ? "PASS" : "FAIL", mb, tag, to_string(ofa.stats.reuse), ofa.stats.reused_tokens,
                  to_string(ofb.stats.reuse), ofb.stats.reused_tokens, same ? "equal" : "DIFFER");
      ok &= good;
    }
    // memory pressure: a device allocation inside a request (plain decoding's forced-token buffer) fails once
    // while A and B are parked: they are released, the allocation retried, the request completes unchanged; B,
    // released, is prefilled again
    if (!spec) {
      opt.park_mb = 2048;
      gen = make_generator(opt);
      run(a, 300, greedy);
      run(b, 300, greedy);
      run(fa, 64, greedy);  // parks B, restores A (still parked too)
      Sampling forced = greedy;
      forced.forced = rfa.tokens;
      ingine::fail_next_allocations(1);
      const Out ofa = run(fa, 64, forced);  // the checkpoint of fa: nothing to park before the allocation
      const Out ofb = run(fb, 64, greedy);
      gen.reset();
      const bool good = ofa.stats.reuse == Reuse::Checkpoint && ofa.tokens == rfa.tokens &&
                        ofb.stats.reuse == Reuse::None && ofb.tokens == nfb.tokens;
      std::printf("%s a failed allocation releases the parked conversations and the request completes (reuse %s, "
                  "then %s)\n",
                  good ? "PASS" : "FAIL", to_string(ofa.stats.reuse), to_string(ofb.stats.reuse));
      ok &= good;
    }
  }
  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
