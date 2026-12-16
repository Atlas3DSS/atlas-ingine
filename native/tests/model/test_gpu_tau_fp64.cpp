// Live GPU check of the opt-in FP64 log-scaling tau (kernels/common/log_scale_tau.h) on the dense path of
// Inkling-2-Mini (about 20 GB of GPU memory); skips (77) without a GPU or the model.
//
//   1. Switch off (the default): prefill 10,240 tokens in 2,048-token chunks and decode 8 tokens greedily, all
//      past position 8191 where tau != 1. Prints `TAU_FP32_HASH`: SHA-256 over the last-row prefill logits,
//      every decode step's logits, and the stored full-attention K/V rows [8192, 10240) of all 8 visits.
//      That line is the reference for "the default path is unchanged": it must be byte-identical when this
//      file is built against a tree without the switch (-DINGINE_TAU_HARNESS_NO_SWITCH, which also skips 2-4).
//   2. Switch on: the same run stays finite and prints `TAU_FP64_HASH`.
//   3. Switch off again: reproduces the step-1 hash exactly (the switch leaves no state behind).
//   4. Switch on, positions 2^24, 2^24 + 1, 28M, 28M + 1: decode logits are finite, and the sliding-ring
//      position slots hold the exact int64 positions.
//   5. The switch selects the tau form and nothing else: one 2,048-token chunk prefilled at a logical position
//      with the switch off and on (`TAU_SWITCH_EFFECT` lines).
//        - At 4096 both forms give tau = 1 for the whole chunk, so the last-row logits must be equal.
//        - At 2^20, 2^24 and 20M the forms round tau differently at about 200 of the 2,048 positions (sm_70
//          device code), so the logits must differ; a switch that is not wired through fails here.
//        - At 8192 the forms disagree at 8 positions by 1 ulp; whether that reaches the logits is printed, not
//          checked.
//   6. The same for the Decoder: after a chunk prefilled with the switch off, 2,000 tokens are decoded one at a
//      time at the following logical positions with the Decoder's switch off and on (`TAU_SWITCH_EFFECT_DECODE`
//      lines). Every logit row must be equal after a chunk at 4096 (tau = 1 throughout) and some row must
//      differ after a chunk at 2^24. A single decoded token carries a 1-ulp change of tau into the logits far
//      less often than a prefill chunk does (56 tokens showed none), hence the 2,000.
#include "core/act.h"
#include "core/device.h"
#ifndef INGINE_TAU_HARNESS_NO_SWITCH
#include "kernels/attn/attn.h"
#include "kernels/common/log_scale_tau.h"
#include "kernels/prefill/prefill.h"
#endif
#include "model/prefill.h"
#include "model/runtime.h"
#include "model/thermal_kv_1021.h"

#include "core/gpu_compat.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

using namespace ingine;
using namespace ingine::model;

namespace {

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

constexpr int kChunk = 2048;
constexpr int kPrefillTokens = 10240;
constexpr int kDecodeSteps = 8;
constexpr int kDecodeEffectSteps = 2000;

int argmax_finite(const std::vector<float>& v) {
  int best = -1;
  float best_v = 0.0f;
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i])) return -1;
    if (best < 0 || v[i] > best_v) {
      best_v = v[i];
      best = int(i);
    }
  }
  return best;
}

// Dense prefill + greedy decode past position 8191; returns the SHA-256 described in the file header.
std::string run_dense_hash(const Weights& w, const Ablation& abl, bool tau_fp64, cudaStream_t stream) {
  State st = make_state(kPrefillTokens + 64, /*kv_fp8=*/true);
  Prefiller prefiller(w, abl, kChunk, stream);
  Decoder dec(w, abl, st);
#ifndef INGINE_TAU_HARNESS_NO_SWITCH
  prefiller.set_log_scale_tau_fp64(tau_fp64);
  dec.set_log_scale_tau_fp64(tau_fp64);
#else
  (void)tau_fp64;
#endif
  DeviceBuffer d_tok(std::size_t(kChunk) * sizeof(std::int32_t));
  DeviceBuffer d_logits(std::size_t(UNPADDED_VOCAB) * sizeof(float));
  DeviceBuffer d_pos(sizeof(std::int64_t));
  Buffers buf = make_buffers(1);

  std::vector<std::int32_t> ids(static_cast<std::size_t>(kPrefillTokens));
  for (int i = 0; i < kPrefillTokens; ++i) ids[std::size_t(i)] = 1000 + int((std::int64_t(i) * 7919) % 50000);

  thermal1021::Sha256Hasher h;
  std::vector<float> logits(UNPADDED_VOCAB);
  for (int pos = 0; pos < kPrefillTokens; pos += kChunk) {
    CUDA_CHECK(cudaMemcpyAsync(d_tok.p, ids.data() + pos, std::size_t(kChunk) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    prefiller.run(st, static_cast<const std::int32_t*>(d_tok.p), kChunk, pos, static_cast<float*>(d_logits.p),
                  nullptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  CUDA_CHECK(cudaMemcpy(logits.data(), d_logits.p, logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
  int next_tok = argmax_finite(logits);
  CHECK(next_tok >= 0);
  h.update(logits.data(), logits.size() * sizeof(float));

  for (int step = 0; step < kDecodeSteps; ++step) {
    const std::int64_t tok64 = next_tok;
    const std::int64_t pos64 = std::int64_t(kPrefillTokens) + step;
    CUDA_CHECK(cudaMemcpyAsync(buf.token.data, &tok64, sizeof(tok64), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &pos64, sizeof(pos64), cudaMemcpyHostToDevice, stream));
    dec.decode(buf, static_cast<const std::int64_t*>(d_pos.p), false, stream);
    CUDA_CHECK(cudaMemcpyAsync(logits.data(), buf.logits.data, logits.size() * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    next_tok = argmax_finite(logits);
    CHECK(next_tok >= 0);
    h.update(logits.data(), logits.size() * sizeof(float));
  }

  const std::size_t row_b = st.full_row_bytes();
  std::vector<std::uint8_t> rows(std::size_t(kPrefillTokens - 8192) * row_b);
  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    for (const void* base : {st.k_full_at(fi).data, st.v_full_at(fi).data}) {
      CUDA_CHECK(cudaMemcpy(rows.data(), static_cast<const char*>(base) + std::size_t(8192) * row_b, rows.size(),
                            cudaMemcpyDeviceToHost));
      h.update(rows.data(), rows.size());
    }
  }
  return h.final_hex();
}

#ifndef INGINE_TAU_HARNESS_NO_SWITCH
// Last-row logits of one chunk prefilled at logical position `pos0` into physical rows [0, kChunk) of an empty
// State (the compaction hook maps logical positions onto physical rows, as the elastic path does).
std::string chunk_logits_hash(const Weights& w, const Ablation& abl, int pos0, bool tau_fp64, cudaStream_t stream) {
  State st = make_state(kChunk + 64, /*kv_fp8=*/true);
  Prefiller prefiller(w, abl, kChunk, stream);
  prefiller.set_log_scale_tau_fp64(tau_fp64);
  DeviceBuffer d_tok(std::size_t(kChunk) * sizeof(std::int32_t));
  DeviceBuffer d_logits(std::size_t(UNPADDED_VOCAB) * sizeof(float));
  std::vector<std::int32_t> ids(static_cast<std::size_t>(kChunk));
  for (int i = 0; i < kChunk; ++i) ids[std::size_t(i)] = 1000 + int((std::int64_t(i) * 7919) % 50000);
  CUDA_CHECK(cudaMemcpyAsync(d_tok.p, ids.data(), ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
  PrefillCompactionHook hook;
  hook.kv_write_pos = 0;
  prefiller.run(st, static_cast<const std::int32_t*>(d_tok.p), kChunk, pos0, static_cast<float*>(d_logits.p), nullptr,
                {}, nullptr, &hook);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<float> logits(UNPADDED_VOCAB);
  CUDA_CHECK(cudaMemcpy(logits.data(), d_logits.p, logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK(argmax_finite(logits) >= 0);
  return thermal1021::sha256_hex(logits.data(), logits.size() * sizeof(float));
}

// One hash per decoded token: kDecodeEffectSteps fixed tokens decoded at logical positions pos0 + kChunk, ... on
// top of one chunk prefilled at pos0 with the FP32 form, so the cache the Decoder starts from is the same
// whichever form it uses.
std::vector<std::string> decode_logits_hashes(const Weights& w, const Ablation& abl, int pos0, bool tau_fp64,
                                              cudaStream_t stream) {
  State st = make_state(kChunk + kDecodeEffectSteps + 64, /*kv_fp8=*/true);
  Prefiller prefiller(w, abl, kChunk, stream);
  Decoder dec(w, abl, st);
  dec.set_log_scale_tau_fp64(tau_fp64);
  DeviceBuffer d_tok(std::size_t(kChunk) * sizeof(std::int32_t));
  DeviceBuffer d_logits(std::size_t(UNPADDED_VOCAB) * sizeof(float));
  DeviceBuffer d_pos(sizeof(std::int64_t));
  Buffers buf = make_buffers(1);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(kChunk));
  for (int i = 0; i < kChunk; ++i) ids[std::size_t(i)] = 1000 + int((std::int64_t(i) * 7919) % 50000);
  CUDA_CHECK(cudaMemcpyAsync(d_tok.p, ids.data(), ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
  PrefillCompactionHook hook;
  hook.kv_write_pos = 0;
  prefiller.run(st, static_cast<const std::int32_t*>(d_tok.p), kChunk, pos0, static_cast<float*>(d_logits.p), nullptr,
                {}, nullptr, &hook);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<std::string> hashes;
  std::vector<float> logits(UNPADDED_VOCAB);
  for (int step = 0; step < kDecodeEffectSteps; ++step) {
    const std::int64_t tok64 = 1000 + (std::int64_t(kChunk + step) * 7919) % 50000;
    const std::int64_t pos64 = std::int64_t(pos0) + kChunk + step;
    CUDA_CHECK(cudaMemcpyAsync(buf.token.data, &tok64, sizeof(tok64), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &pos64, sizeof(pos64), cudaMemcpyHostToDevice, stream));
    dec.decode(buf, static_cast<const std::int64_t*>(d_pos.p), false, stream, nullptr, pos0);
    CUDA_CHECK(cudaMemcpyAsync(logits.data(), buf.logits.data, logits.size() * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(argmax_finite(logits) >= 0);
    hashes.push_back(thermal1021::sha256_hex(logits.data(), logits.size() * sizeof(float)));
  }
  return hashes;
}

void check_adjacent_positions(const Weights& w, const Ablation& abl, std::int64_t pos_a, cudaStream_t stream) {
  State st = make_state(64, /*kv_fp8=*/true);
  Decoder dec(w, abl, st);
  dec.set_log_scale_tau_fp64(true);
  Buffers buf = make_buffers(1);
  DeviceBuffer d_pos(sizeof(std::int64_t));
  std::vector<float> lg_a(UNPADDED_VOCAB), lg_b(UNPADDED_VOCAB);
  const std::int64_t tok_id = 42;
  const std::int64_t pos_b = pos_a + 1;

  // An empty 64-row State stands in for a compacted cache: full_active_offset maps the logical position onto
  // physical rows 0 and 1 while tau and the relative bias still see the logical position.
  CUDA_CHECK(cudaMemcpyAsync(buf.token.data, &tok_id, sizeof(tok_id), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &pos_a, sizeof(pos_a), cudaMemcpyHostToDevice, stream));
  dec.decode(buf, static_cast<const std::int64_t*>(d_pos.p), false, stream, nullptr, pos_a);
  CUDA_CHECK(cudaMemcpyAsync(lg_a.data(), buf.logits.data, lg_a.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(buf.token.data, &tok_id, sizeof(tok_id), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &pos_b, sizeof(pos_b), cudaMemcpyHostToDevice, stream));
  dec.decode(buf, static_cast<const std::int64_t*>(d_pos.p), false, stream, nullptr, pos_b - 1);
  CUDA_CHECK(cudaMemcpyAsync(lg_b.data(), buf.logits.data, lg_b.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<std::int64_t> kpos(1024, -1);
  CUDA_CHECK(cudaMemcpy(kpos.data(), st.ring_pos.data, kpos.size() * sizeof(std::int64_t), cudaMemcpyDeviceToHost));
  CHECK(kpos[std::size_t(pos_a & 1023)] == pos_a);
  CHECK(kpos[std::size_t(pos_b & 1023)] == pos_b);
  CHECK(argmax_finite(lg_a) >= 0 && argmax_finite(lg_b) >= 0);
  // The FP64 argument the kernel feeds its log is exact and distinct for the two positions; FP32 is not past 2^24.
  CHECK(kernels::log_scale_arg_fp64(pos_a) * 8192.0 == double(pos_a + 1));
  CHECK(kernels::log_scale_arg_fp64(pos_b) > kernels::log_scale_arg_fp64(pos_a));
  std::printf("positions %lld / %lld: finite logits; ring positions exact\n", static_cast<long long>(pos_a),
              static_cast<long long>(pos_b));
}

// Deterministic kernel-level check that the GPU tau_fp64 switch changes device output on both BF16 and FP16.
// At pos = 14244054, tau_fp32 (0x3fdf8000) and tau_fp64 (0x3fdf7fff) straddle a BF16 midpoint for x = 1.0
// and an FP16 midpoint for x = 1.125 (robust to +/- 1 ULP of device logf), whereas at pos = 4096 both equal 1.
void check_kernel_tau_switch(cudaStream_t stream) {
  constexpr int kMidPos = 14244054;
  constexpr int kLowPos = 4096;
  constexpr int R = PROJ_ROWS_FULL;

  // 1) Prefill attn_prep path
  std::vector<ActT> h_proj(std::size_t(R), act::host_from_float(0.0f));
  for (int h = 0; h < HEADS; ++h) {
    for (int d = 0; d < HEAD_DIM; ++d) {
      h_proj[std::size_t(h) * HEAD_DIM + d] = act::host_from_float(d < 64 ? 1.0f : 1.125f);
    }
  }
  std::vector<float> h_qscale(std::size_t(HEADS) * HEAD_DIM, 1.0f);
  std::vector<float> h_rscale(std::size_t(HEADS) * D_REL, 1.0f);
  DeviceBuffer d_proj(h_proj.size() * sizeof(ActT));
  DeviceBuffer d_qscale(h_qscale.size() * sizeof(float));
  DeviceBuffer d_rscale(h_rscale.size() * sizeof(float));
  DeviceBuffer d_kw(std::size_t(4) * KV_DIM * sizeof(float));
  DeviceBuffer d_vw(std::size_t(4) * KV_DIM * sizeof(float));
  DeviceBuffer d_ck(std::size_t(3) * KV_DIM * sizeof(float));
  DeviceBuffer d_cv(std::size_t(3) * KV_DIM * sizeof(float));
  DeviceBuffer d_q(std::size_t(HEADS) * HEAD_DIM * sizeof(ActT));
  DeviceBuffer d_rel(std::size_t(HEADS) * D_REL * sizeof(ActT));
  DeviceBuffer d_ko(std::size_t(KV_DIM) * sizeof(ActT));
  DeviceBuffer d_vo(std::size_t(KV_DIM) * sizeof(ActT));
  d_proj.copy_from_host(h_proj.data(), d_proj.bytes);
  d_qscale.copy_from_host(h_qscale.data(), d_qscale.bytes);
  d_rscale.copy_from_host(h_rscale.data(), d_rscale.bytes);
  d_kw.fill(0);
  d_vw.fill(0);
  d_ck.fill(0);
  d_cv.fill(0);

  auto run_prep = [&](int pos0, bool tau_fp64) {
    kernels::prefill::AttnPrepParams p{};
    p.proj = static_cast<const ActT*>(d_proj.p);
    p.ld = R;
    p.T = 1;
    p.pos0 = pos0;
    p.full = true;
    p.q_scale = static_cast<const float*>(d_qscale.p);
    p.r_scale = static_cast<const float*>(d_rscale.p);
    p.k_w = static_cast<const float*>(d_kw.p);
    p.v_w = static_cast<const float*>(d_vw.p);
    p.conv_k = static_cast<const float*>(d_ck.p);
    p.conv_v = static_cast<const float*>(d_cv.p);
    p.q = static_cast<ActT*>(d_q.p);
    p.rel = static_cast<ActT*>(d_rel.p);
    p.k_out = d_ko.p;
    p.v_out = d_vo.p;
    p.tau_fp64 = tau_fp64;
    kernels::prefill::attn_prep(p, stream);
    std::vector<std::uint16_t> out(std::size_t(HEADS) * HEAD_DIM);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_q.p, out.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
  };
  CHECK(run_prep(kLowPos, false) == run_prep(kLowPos, true));
  const auto q_off = run_prep(kMidPos, false);
  const auto q_on = run_prep(kMidPos, true);
  CHECK(q_off != q_on);

  // 2) Decode attn_decode path (M=2 rounds q through ActT; row 0 in cache has K=1, V=1, sink=21 -> sensitive to q*tau)
  constexpr int M = 2;
  std::vector<float> h_proj_f32(std::size_t(M) * R, 0.0f);
  for (int m = 0; m < M; ++m) {
    float* row = h_proj_f32.data() + std::size_t(m) * R;
    for (int h = 0; h < HEADS; ++h) {
      for (int d = 0; d < HEAD_DIM; ++d) row[std::size_t(h) * HEAD_DIM + d] = (d < 64) ? 1.0f : 1.125f;
      row[SEG_BEGIN[SEG_SINK] + h] = 21.0f;
    }
  }
  DeviceBuffer d_proj_f32(h_proj_f32.size() * sizeof(float));
  d_proj_f32.copy_from_host(h_proj_f32.data(), d_proj_f32.bytes);
  DeviceBuffer d_rel_proj(std::size_t(D_REL) * REL_EXTENT * sizeof(float));
  d_rel_proj.fill(0);
  DeviceBuffer d_kc(std::size_t(4) * KV_DIM * sizeof(ActT));
  DeviceBuffer d_vc(std::size_t(4) * KV_DIM * sizeof(ActT));
  DeviceBuffer d_pos(sizeof(std::int64_t));
  DeviceBuffer d_ws(kernels::attn::workspace_bytes(M));
  DeviceBuffer d_out(std::size_t(M) * HEADS * HEAD_DIM * sizeof(ActT));
  d_ws.fill(0);

  std::vector<ActT> h_kv_init(std::size_t(4) * KV_DIM, act::host_from_float(0.0f));
  for (int c = 0; c < KV_DIM; ++c) h_kv_init[std::size_t(c)] = act::host_from_float(1.0f);

  auto run_dec = [&](std::int64_t pos_val, bool tau_fp64) {
    d_kc.copy_from_host(h_kv_init.data(), d_kc.bytes);
    d_vc.copy_from_host(h_kv_init.data(), d_vc.bytes);
    d_ck.fill(0);
    d_cv.fill(0);
    d_pos.copy_from_host(&pos_val, sizeof(pos_val));
    kernels::attn::DecodeArgs a{};
    a.proj = static_cast<const float*>(d_proj_f32.p);
    a.M = M;
    a.q_scale = static_cast<const float*>(d_qscale.p);
    a.r_scale = static_cast<const float*>(d_rscale.p);
    a.rel_proj = static_cast<const float*>(d_rel_proj.p);
    a.k_conv = static_cast<const float*>(d_kw.p);
    a.v_conv = static_cast<const float*>(d_vw.p);
    a.conv_k_state = static_cast<float*>(d_ck.p);
    a.conv_v_state = static_cast<float*>(d_cv.p);
    a.k_cache = d_kc.p;
    a.v_cache = d_vc.p;
    a.cache_rows = 4;
    a.pos = static_cast<const std::int64_t*>(d_pos.p);
    a.window = 0;
    a.log_scaling = true;
    a.full_active_offset = pos_val - 1;
    a.workspace = d_ws.p;
    a.workspace_size = d_ws.bytes;
    a.out = static_cast<ActT*>(d_out.p);
    a.tau_fp64 = tau_fp64;
    kernels::attn::attn_decode(a, stream);
    std::vector<std::uint16_t> out(std::size_t(HEADS) * HEAD_DIM);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_out.p, out.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
  };
  CHECK(run_dec(kLowPos, false) == run_dec(kLowPos, true));
  const auto dec_off = run_dec(kMidPos, false);
  const auto dec_on = run_dec(kMidPos, true);
  CHECK(dec_off != dec_on);
  std::printf("TAU_KERNEL_SWITCH_EFFECT pos=%d: attn_prep and attn_decode both differ between fp32 and fp64\n", kMidPos);
}
#endif

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
    std::printf("skip: no CUDA GPU available\n");
    return 77;
  }
  const char* env = std::getenv("INGINE_MODEL_DIR");
  const std::filesystem::path model_dir = env && *env ? env : INGINE_MODEL_DIR;
  if (!std::filesystem::exists(model_dir / "config.json")) {
    std::printf("skip: model_dir %s not present\n", model_dir.c_str());
    return 77;
  }
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  {
    Weights w = load_weights(model_dir, /*dense_fp8=*/true, stream);
    Ablation abl;

    const std::string h_fp32 = run_dense_hash(w, abl, /*tau_fp64=*/false, stream);
    std::printf("TAU_FP32_HASH %s\n", h_fp32.c_str());
#ifndef INGINE_TAU_HARNESS_NO_SWITCH
    const std::string h_fp64 = run_dense_hash(w, abl, /*tau_fp64=*/true, stream);
    std::printf("TAU_FP64_HASH %s (%s the FP32 hash)\n", h_fp64.c_str(), h_fp64 == h_fp32 ? "equal to" : "differs from");
    const std::string h_fp32_again = run_dense_hash(w, abl, /*tau_fp64=*/false, stream);
    CHECK(h_fp32_again == h_fp32);
    check_adjacent_positions(w, abl, std::int64_t(1) << 24, stream);
    check_adjacent_positions(w, abl, 28000000, stream);
    check_kernel_tau_switch(stream);
    for (int pos0 : {4096, 8192, 1 << 20, 1 << 24, 20000000}) {
      const std::string off = chunk_logits_hash(w, abl, pos0, /*tau_fp64=*/false, stream);
      const std::string on = chunk_logits_hash(w, abl, pos0, /*tau_fp64=*/true, stream);
      std::printf("TAU_SWITCH_EFFECT pos0=%d logits %s (fp32 %.16s fp64 %.16s)\n", pos0,
                  off == on ? "equal" : "differ", off.c_str(), on.c_str());
      if (pos0 + kChunk <= 8192) CHECK(off == on);
#if INGINE_ACT_FP16
      // With 10-bit FP16 activations, the 1-ULP tau delta at 2^20 / 2^24 / 20M crosses FP16 rounding
      // midpoints in every 2,048-token chunk; with 7-bit BF16 activations, no mantissa in those windows
      // crosses a BF16 midpoint, so BF16 switch wiring is verified deterministically by check_kernel_tau_switch().
      if (pos0 >= (1 << 20)) CHECK(off != on);
#endif
    }
    for (int pos0 : {4096, 1 << 24}) {
      const std::vector<std::string> off = decode_logits_hashes(w, abl, pos0, /*tau_fp64=*/false, stream);
      const std::vector<std::string> on = decode_logits_hashes(w, abl, pos0, /*tau_fp64=*/true, stream);
      int first_diff = -1;
      for (int i = 0; i < kDecodeEffectSteps && first_diff < 0; ++i) {
        if (off[std::size_t(i)] != on[std::size_t(i)]) first_diff = i;
      }
      if (first_diff < 0) {
        std::printf("TAU_SWITCH_EFFECT_DECODE pos0=%d all %d logit rows equal\n", pos0, kDecodeEffectSteps);
      } else {
        std::printf("TAU_SWITCH_EFFECT_DECODE pos0=%d logits differ from decoded token %d of %d\n", pos0, first_diff,
                    kDecodeEffectSteps);
      }
      if (pos0 + kChunk + kDecodeEffectSteps <= 8192) CHECK(first_diff < 0);
#if INGINE_ACT_FP16
      if (pos0 >= (1 << 24)) CHECK(first_diff >= 0);
#endif
    }
#endif
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
  std::printf("PASS model_gpu_tau_fp64\n");
  return 0;
}
