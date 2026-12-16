// Long-prompt prefill parity & throughput verification harness (#1034 Phase 2).
// Runs Prefiller::run on an identical deterministic tokenized long prompt (exact prompt_len tokens),
// saves or compares raw next-token FP32 logits (tensor equality) and multi-token greedy raw token IDs
// (token equality) separately, and reports confirmed Split-K dispatch count.
#include "kernels/prefill/prefill.h"
#include "model/prefill.h"
#include "model/runtime.h"
#include "text/chat.h"

#include "core/gpu_compat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ingine::model;
namespace pk = ingine::kernels::prefill;

#define CHECK_CUDA(call)                                                                          \
  do {                                                                                            \
    const cudaError_t err__ = (call);                                                             \
    if (err__ != cudaSuccess)                                                                     \
      throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(err__));            \
  } while (0)

struct DumpHeader {
  uint32_t magic = 0x34333031u;  // "1034"
  uint32_t version = 1;
  int32_t prompt_len = 0;
  int32_t chunk = 0;
  int32_t gen_tokens = 0;
  int32_t vocab = 0;
  uint64_t split_dispatches = 0;
  double prefill_ms = 0.0;
};

int32_t argmax_f32(const std::vector<float>& v) {
  return int32_t(std::max_element(v.begin(), v.end()) - v.begin());
}

std::vector<int32_t> topk_indices(const std::vector<float>& v, int k) {
  std::vector<int32_t> idx(v.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) { return v[a] > v[b]; });
  idx.resize(k);
  return idx;
}

double kl_div(const std::vector<float>& p_logits, const std::vector<float>& q_logits) {
  const double mp = *std::max_element(p_logits.begin(), p_logits.end());
  const double mq = *std::max_element(q_logits.begin(), q_logits.end());
  double zp = 0.0, zq = 0.0;
  for (size_t i = 0; i < p_logits.size(); ++i) {
    zp += std::exp(double(p_logits[i]) - mp);
    zq += std::exp(double(q_logits[i]) - mq);
  }
  const double lzp = std::log(zp), lzq = std::log(zq);
  double k = 0.0;
  for (size_t i = 0; i < p_logits.size(); ++i) {
    const double lp = double(p_logits[i]) - mp - lzp;
    const double lq = double(q_logits[i]) - mq - lzq;
    k += std::exp(lp) * (lp - lq);
  }
  return k;
}

std::vector<int32_t> build_prompt_ids(const ingine::text::ChatFormat& fmt, int prompt_len) {
  static constexpr const char* kBlock =
      "Section: Distributed Consensus and Storage Replication Notes.\n"
      "A replicated state machine applies deterministic transitions from an ordered log.\n"
      "Each follower validates term numbers, compares log prefixes, and persists entries\n"
      "before acknowledging quorum commit. Snapshots compact prefixes while preserving\n"
      "exact linearizability for subsequent reads and conditional compare-and-swap writes.\n"
      "def apply_entry(state, key, value, expected_version):\n"
      "    cur = state.get(key)\n"
      "    if cur is not None and cur[0] != expected_version:\n"
      "        return False, cur[0]\n"
      "    nxt = expected_version + 1\n"
      "    state[key] = (nxt, value)\n"
      "    return True, nxt\n\n";
  static constexpr const char* kTail =
      "\nQuestion: Explain in two concise technical sentences how snapshots preserve linearizability.\nAnswer:";
  const auto& tok = fmt.tokenizer();
  const std::vector<int32_t> body = tok.encode(kBlock, /*special=*/false);
  const std::vector<int32_t> tail = tok.encode(kTail, /*special=*/false);
  if (body.empty()) throw std::runtime_error("empty body tokenization");
  const int body_budget = std::max(1, prompt_len - int(tail.size()));
  std::vector<int32_t> ids;
  ids.reserve(size_t(prompt_len) + body.size());
  while (int(ids.size()) < body_budget) ids.insert(ids.end(), body.begin(), body.end());
  ids.resize(size_t(body_budget));
  ids.insert(ids.end(), tail.begin(), tail.end());
  ids.resize(size_t(prompt_len));
  return ids;
}

void save_dump(const std::string& path, const DumpHeader& hdr, const std::vector<int32_t>& prompt_ids,
               const std::vector<float>& logits, const std::vector<int32_t>& gen_ids) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot open dump for write: " + path);
  out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  out.write(reinterpret_cast<const char*>(prompt_ids.data()), std::streamsize(prompt_ids.size() * sizeof(int32_t)));
  out.write(reinterpret_cast<const char*>(logits.data()), std::streamsize(logits.size() * sizeof(float)));
  out.write(reinterpret_cast<const char*>(gen_ids.data()), std::streamsize(gen_ids.size() * sizeof(int32_t)));
  if (!out) throw std::runtime_error("failed writing dump: " + path);
}

void load_dump(const std::string& path, DumpHeader& hdr, std::vector<int32_t>& prompt_ids,
               std::vector<float>& logits, std::vector<int32_t>& gen_ids) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open dump for read: " + path);
  in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (!in || hdr.magic != 0x34333031u || hdr.version != 1)
    throw std::runtime_error("invalid dump header: " + path);
  prompt_ids.resize(size_t(hdr.prompt_len));
  logits.resize(size_t(hdr.vocab));
  gen_ids.resize(size_t(hdr.gen_tokens));
  in.read(reinterpret_cast<char*>(prompt_ids.data()), std::streamsize(prompt_ids.size() * sizeof(int32_t)));
  in.read(reinterpret_cast<char*>(logits.data()), std::streamsize(logits.size() * sizeof(float)));
  in.read(reinterpret_cast<char*>(gen_ids.data()), std::streamsize(gen_ids.size() * sizeof(int32_t)));
  if (!in) throw std::runtime_error("truncated dump: " + path);
}

struct CaseSpec {
  int prompt_len = 16384;
  int chunk = 2048;
  std::string save_path;
  std::string compare_path;
};

CaseSpec parse_case(const std::string& spec) {
  // format: <prompt_len>:<chunk>:<save|compare>:<path>
  const size_t p1 = spec.find(':');
  const size_t p2 = p1 == std::string::npos ? std::string::npos : spec.find(':', p1 + 1);
  const size_t p3 = p2 == std::string::npos ? std::string::npos : spec.find(':', p2 + 1);
  if (p1 == std::string::npos || p2 == std::string::npos || p3 == std::string::npos)
    throw std::runtime_error("invalid --case (want len:chunk:save|compare:path): " + spec);
  CaseSpec c;
  c.prompt_len = std::stoi(spec.substr(0, p1));
  c.chunk = std::stoi(spec.substr(p1 + 1, p2 - p1 - 1));
  const std::string mode = spec.substr(p2 + 1, p3 - p2 - 1);
  const std::string path = spec.substr(p3 + 1);
  if (mode == "save") c.save_path = path;
  else if (mode == "compare") c.compare_path = path;
  else throw std::runtime_error("invalid --case mode (want save|compare): " + mode);
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model_dir, save_path, compare_path;
    std::vector<CaseSpec> cases;
    int prompt_len = 16384;
    int chunk = 2048;
    int max_ctx = 0;
    int gen_tokens = 32;
    bool kv_fp8 = false;
    bool dense_fp8 = false;

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto need = [&](const char* f) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + f);
        return argv[++i];
      };
      if (a == "--model-dir") model_dir = need("--model-dir");
      else if (a == "--prompt-len") prompt_len = std::stoi(need("--prompt-len"));
      else if (a == "--prefill-chunk") chunk = std::stoi(need("--prefill-chunk"));
      else if (a == "--max-ctx") max_ctx = std::stoi(need("--max-ctx"));
      else if (a == "--gen-tokens") gen_tokens = std::stoi(need("--gen-tokens"));
      else if (a == "--kv-fp8") kv_fp8 = true;
      else if (a == "--dense-fp8") dense_fp8 = true;
      else if (a == "--save") save_path = need("--save");
      else if (a == "--compare") compare_path = need("--compare");
      else if (a == "--case") cases.push_back(parse_case(need("--case")));
      else throw std::runtime_error("unknown arg: " + a);
    }
    if (model_dir.empty()) throw std::runtime_error("--model-dir is required");
    if (cases.empty()) cases.push_back(CaseSpec{prompt_len, chunk, save_path, compare_path});
    int max_prompt = 0;
    for (const auto& c : cases) max_prompt = std::max(max_prompt, c.prompt_len);
    if (max_ctx <= 0) max_ctx = max_prompt + gen_tokens + 64;

    const auto fmt = ingine::text::ChatFormat::load(model_dir);

    RuntimeOptions opt;
    opt.model_dir = model_dir;
    opt.max_ctx = max_ctx;
    opt.kv_fp8 = kv_fp8;
    opt.dense_fp8 = dense_fp8;
    Runtime rt(opt);
    const cudaStream_t s = rt.stream();
    State& st = rt.state();

    for (const auto& cs : cases) {
      const int cur_prompt_len = cs.prompt_len;
      const int cur_chunk = cs.chunk;
      const std::vector<int32_t> prompt_ids = build_prompt_ids(fmt, cur_prompt_len);
      Prefiller pre(rt.weights(), rt.ablation(), cur_chunk, s);

      int32_t* d_ids = nullptr;
      float* d_logits = nullptr;
      CHECK_CUDA(cudaMalloc(&d_ids, size_t(cur_prompt_len) * sizeof(int32_t)));
      CHECK_CUDA(cudaMalloc(&d_logits, size_t(UNPADDED_VOCAB) * sizeof(float)));
      CHECK_CUDA(cudaMemcpy(d_ids, prompt_ids.data(), size_t(cur_prompt_len) * sizeof(int32_t), cudaMemcpyHostToDevice));

      reset_state(st, s);
      CHECK_CUDA(cudaStreamSynchronize(s));

#ifdef INGINE_HAS_ATTENTION_SPLIT_DISPATCHES
      const uint64_t split_before = pk::attention_split_dispatches();
#else
      const uint64_t split_before = 0;
#endif
      cudaEvent_t ev0{}, ev1{};
      CHECK_CUDA(cudaEventCreate(&ev0));
      CHECK_CUDA(cudaEventCreate(&ev1));
      CHECK_CUDA(cudaEventRecord(ev0, s));
      for (int p0 = 0; p0 < cur_prompt_len; p0 += cur_chunk) {
        const int T = std::min(cur_chunk, cur_prompt_len - p0);
        pre.run(st, d_ids + p0, T, p0, d_logits, nullptr);
      }
      CHECK_CUDA(cudaEventRecord(ev1, s));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      float prefill_ms_f = 0.f;
      CHECK_CUDA(cudaEventElapsedTime(&prefill_ms_f, ev0, ev1));
      CHECK_CUDA(cudaEventDestroy(ev0));
      CHECK_CUDA(cudaEventDestroy(ev1));
#ifdef INGINE_HAS_ATTENTION_SPLIT_DISPATCHES
      const uint64_t split_after = pk::attention_split_dispatches();
#else
      const uint64_t split_after = 0;
#endif
      const uint64_t split_dispatches = split_after - split_before;

      std::vector<float> prefill_logits(static_cast<size_t>(UNPADDED_VOCAB));
      CHECK_CUDA(cudaMemcpy(prefill_logits.data(), d_logits, size_t(UNPADDED_VOCAB) * sizeof(float),
                            cudaMemcpyDeviceToHost));

      std::vector<int32_t> gen_ids;
      gen_ids.reserve(size_t(gen_tokens));
      std::vector<float> step_logits(static_cast<size_t>(UNPADDED_VOCAB));
      int32_t next_tok = argmax_f32(prefill_logits);
      gen_ids.push_back(next_tok);
      for (int i = 1; i < gen_tokens; ++i) {
        const float* dl = rt.decode_logits(next_tok, cur_prompt_len + i - 1);
        CHECK_CUDA(cudaStreamSynchronize(s));
        CHECK_CUDA(cudaMemcpy(step_logits.data(), dl, size_t(UNPADDED_VOCAB) * sizeof(float), cudaMemcpyDeviceToHost));
        next_tok = argmax_f32(step_logits);
        gen_ids.push_back(next_tok);
      }

      CHECK_CUDA(cudaFree(d_ids));
      CHECK_CUDA(cudaFree(d_logits));

      const double prefill_tok_s = double(cur_prompt_len) / (double(prefill_ms_f) * 1e-3);
      std::printf(
          "RUN: prompt_tokens=%d chunk=%d gen_tokens=%d kv_fp8=%d dense_fp8=%d prefill_ms=%.2f prefill_tok_s=%.1f "
          "split_k_dispatches=%llu top1_id=%d\n",
          cur_prompt_len, cur_chunk, gen_tokens, int(kv_fp8), int(dense_fp8), double(prefill_ms_f), prefill_tok_s,
          static_cast<unsigned long long>(split_dispatches), gen_ids[0]);
      std::printf("RAW_GEN_IDS:");
      for (int i = 0; i < gen_tokens; ++i) std::printf(" %d", gen_ids[i]);
      std::printf("\n");

      DumpHeader hdr;
      hdr.prompt_len = cur_prompt_len;
      hdr.chunk = cur_chunk;
      hdr.gen_tokens = gen_tokens;
      hdr.vocab = UNPADDED_VOCAB;
      hdr.split_dispatches = split_dispatches;
      hdr.prefill_ms = double(prefill_ms_f);
      if (!cs.save_path.empty()) {
        save_dump(cs.save_path, hdr, prompt_ids, prefill_logits, gen_ids);
        std::printf("SAVED_REF: %s\n", cs.save_path.c_str());
      }

      if (!cs.compare_path.empty()) {
        DumpHeader ref_hdr;
        std::vector<int32_t> ref_prompt, ref_gen;
        std::vector<float> ref_logits;
        load_dump(cs.compare_path, ref_hdr, ref_prompt, ref_logits, ref_gen);
        if (ref_prompt != prompt_ids)
          throw std::runtime_error("prompt_ids mismatch between reference and candidate!");
        if (ref_logits.size() != prefill_logits.size() || ref_gen.size() != gen_ids.size())
          throw std::runtime_error("shape mismatch between reference and candidate!");

        // 1. Tensor equality (next-token FP32 prefill logits)
        size_t bit_diffs = 0;
        double max_abs = 0.0, sum_sq = 0.0;
        for (size_t i = 0; i < ref_logits.size(); ++i) {
          uint32_t ra = 0, rb = 0;
          std::memcpy(&ra, &ref_logits[i], 4);
          std::memcpy(&rb, &prefill_logits[i], 4);
          if (ra != rb) ++bit_diffs;
          const double d = std::fabs(double(ref_logits[i]) - double(prefill_logits[i]));
          if (d > max_abs) max_abs = d;
          sum_sq += d * d;
        }
        const double rms = std::sqrt(sum_sq / double(ref_logits.size()));
        const double kl = kl_div(ref_logits, prefill_logits);
        const int32_t ref_top1 = argmax_f32(ref_logits);
        const int32_t cand_top1 = argmax_f32(prefill_logits);
        const auto ref_top5 = topk_indices(ref_logits, 5);
        const auto cand_top5 = topk_indices(prefill_logits, 5);
        int top5_overlap = 0;
        for (int32_t id : cand_top5)
          if (std::find(ref_top5.begin(), ref_top5.end(), id) != ref_top5.end()) ++top5_overlap;

        // 2. Token equality (greedy raw IDs)
        int tok_match = 0;
        int first_diff = -1;
        for (int i = 0; i < gen_tokens; ++i) {
          if (ref_gen[i] == gen_ids[i]) ++tok_match;
          else if (first_diff < 0) first_diff = i;
        }

        const double ref_tok_s = double(ref_hdr.prompt_len) / (ref_hdr.prefill_ms * 1e-3);
        std::printf(
            "TENSOR_EQUALITY (next-token logits, vocab=%zu): exact_bit_equal=%s bit_diffs=%zu max_abs_diff=%.3e "
            "rms_diff=%.3e kl=%.3e top1=%d/%d(%s) top5_overlap=%d/5\n",
            ref_logits.size(), bit_diffs == 0 ? "YES" : "NO", bit_diffs, max_abs, rms, kl, ref_top1, cand_top1,
            ref_top1 == cand_top1 ? "MATCH" : "DIFF", top5_overlap);
        std::printf("TOKEN_EQUALITY (greedy raw IDs, %d tokens after %d-token prefill): matched=%d/%d (%s) first_diff=%d\n",
                    gen_tokens, cur_prompt_len, tok_match, gen_tokens, tok_match == gen_tokens ? "EXACT" : "DIFF",
                    first_diff);
        std::printf("SPEEDUP (exact %d tokens, chunk=%d): ref=%.1f tok/s (%.2f ms, split_k=%llu) -> cand=%.1f tok/s "
                    "(%.2f ms, split_k=%llu) = %.3fx\n",
                    cur_prompt_len, cur_chunk, ref_tok_s, ref_hdr.prefill_ms,
                    static_cast<unsigned long long>(ref_hdr.split_dispatches), prefill_tok_s, double(prefill_ms_f),
                    static_cast<unsigned long long>(split_dispatches), prefill_tok_s / ref_tok_s);
      }
      std::fflush(stdout);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "eval_prefill_parity_1034: %s\n", e.what());
    return 1;
  }
}
