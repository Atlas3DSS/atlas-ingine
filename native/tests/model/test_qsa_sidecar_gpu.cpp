// GPU CUDA kernel parity, NaN-poisoned page-skip proof, 32K/128K dense-vs-sparse microbench,
// and optional live Qwen3.8-27B / Qwen3.5-4B end-to-end verification for QSA FP32 sidecars.
//
// Attribution:
//   - QSA FP32 indexer architecture & head_dim^-0.5 scaling adapted from higa2515 / kuraneko1
//     (@_ryu15_, Apache-2.0): qsa-indexer-forge, Qwen3.8-27B-QSA-BF16, Qwen3.8-27B-QSA-GGUF.
//   - Dense look-alike structured ledger evaluation informed by @net_termina (https://x.com/net_termina).

#include "backends/qwen38/qwen38_cuda_ops.h"
#include "backends/qwen38/qwen38_dense_gpu.h"
#include "ingine/qsa_sidecar.h"
#include "ingine/qsa_sidecar_cuda.h"
#include "text/tokenizer.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond << "\n";                 \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

#define CUDA_OK(expr)                                                                              \
  do {                                                                                             \
    cudaError_t _e = (expr);                                                                       \
    if (_e != cudaSuccess) {                                                                       \
      std::cerr << "CUDA FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #expr " -> "              \
                << cudaGetErrorString(_e) << "\n";                                                 \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

std::uint16_t host_f32_to_bf16(float v) {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
    return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  }
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

float host_bf16_to_f32(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void write_single_layer_sidecar(const fs::path& path, int layer_idx, int hidden, int num_heads, int head_dim,
                                int rope_dim, int block_size, std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, 0.08f);
  auto mk = [&](int n) {
    std::vector<float> v(static_cast<std::size_t>(n));
    for (float& x : v) x = dist(rng);
    return v;
  };
  const std::string p = "model.layers." + std::to_string(layer_idx) + ".self_attn._qsa_indexer.";
  struct Item {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<float> vals;
  };
  std::vector<Item> items = {
      {p + "q_proj.weight", {num_heads * head_dim, hidden}, mk(num_heads * head_dim * hidden)},
      {p + "k_proj.weight", {head_dim, hidden}, mk(head_dim * hidden)},
      {p + "q_norm", {head_dim}, mk(head_dim)},
      {p + "k_norm", {head_dim}, mk(head_dim)},
      {p + "k_block_norm", {head_dim}, mk(head_dim)},
  };

  nlohmann::json hdr = nlohmann::json::object();
  hdr["__metadata__"] = {
      {"qsa_block_size", std::to_string(block_size)},
      {"qsa_rope_dim", std::to_string(rope_dim)},
      {"qsa_zero_centered_norm", "true"},
  };
  std::uint64_t off = 0;
  for (const auto& it : items) {
    const std::uint64_t bytes = it.vals.size() * sizeof(float);
    hdr[it.name] = {{"dtype", "F32"}, {"shape", it.shape}, {"data_offsets", {off, off + bytes}}};
    off += bytes;
  }
  const std::string hdr_str = hdr.dump();
  const std::uint64_t hdr_len = hdr_str.size();
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  CHECK(out.good());
  out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& it : items) {
    out.write(reinterpret_cast<const char*>(it.vals.data()),
              static_cast<std::streamsize>(it.vals.size() * sizeof(float)));
  }
  out.flush();
  CHECK(out.good());
}

// GPU vs CPU parity for multi-chunk prefill ingest, decode step scoring, bit-exact page selection, and truncate/restore.
nlohmann::json test_indexer_and_selection_gpu_parity(const fs::path& tmp_dir) {
  constexpr int kHidden = 256;
  constexpr int kIdxHeads = 4;
  constexpr int kIdxDim = 128;
  constexpr int kRopeDim = 64;
  constexpr int kBlockSize = 4;
  constexpr int kSeqLen = 515;  // intentionally not divisible by block_size (tests partial tail!)
  constexpr float kRopeTheta = 10000000.0f;

  std::mt19937 rng(20261203u);
  const fs::path sp = tmp_dir / "gpu_parity_sidecar.safetensors";
  write_single_layer_sidecar(sp, 3, kHidden, kIdxHeads, kIdxDim, kRopeDim, kBlockSize, rng);

  auto sidecar = ingine::QsaSidecar::load(sp, kHidden);
  auto gpu_sc = ingine::QsaSidecarGpu::create(sidecar);
  const auto& lw = sidecar->layers().front();
  const auto& dp = gpu_sc->layer_at_slot(0);

  std::normal_distribution<float> hdist(0.0f, 1.0f);
  std::vector<float> hidden(static_cast<std::size_t>(kSeqLen) * kHidden);
  for (float& x : hidden) x = hdist(rng);

  float* d_hidden = nullptr;
  CUDA_OK(cudaMalloc(&d_hidden, hidden.size() * sizeof(float)));
  CUDA_OK(cudaMemcpy(d_hidden, hidden.data(), hidden.size() * sizeof(float), cudaMemcpyHostToDevice));

  ingine::QsaLayerStateGpu state(1024, kIdxHeads, kIdxDim, kBlockSize);

  // 1. Multi-chunk unaligned prefill ingest [0 .. kSeqLen - 1).
  const std::vector<int> chunks = {13, 17, 64, 5, 193, 222};  // sum = 514 = kSeqLen - 1
  int pos = 0;
  for (int m : chunks) {
    ingine::qsa_cuda_ingest_prefill_chunk(dp, state, d_hidden + static_cast<std::size_t>(pos) * kHidden, m, pos,
                                          kRopeTheta);
    pos += m;
  }
  CHECK(pos == kSeqLen - 1);
  CHECK(state.valid_tokens() == kSeqLen - 1);

  // Save checkpoint tail at pos = 514 (tail_len = 2) for truncate test later.
  const std::vector<float> saved_tail = state.save_tail_to_host();
  CHECK(saved_tail.size() == static_cast<std::size_t>(2 * kIdxDim));

  // 2. Decode step at pos = kSeqLen - 1 = 514 (kv_len = 515) with top_k = 128.
  ingine::qsa_cuda_decode_step_select(dp, state, d_hidden + static_cast<std::size_t>(kSeqLen - 1) * kHidden,
                                      kSeqLen - 1, kRopeTheta, /*top_k=*/128, 16, 64);
  CUDA_OK(cudaDeviceSynchronize());

  // Compute exact CPU reference.
  const int n_complete = kSeqLen / kBlockSize;
  std::vector<float> cpu_k_blocks(static_cast<std::size_t>(n_complete) * kIdxDim);
  std::vector<float> blk_tmp(static_cast<std::size_t>(kBlockSize) * kIdxDim);
  for (int b = 0; b < n_complete; ++b) {
    for (int o = 0; o < kBlockSize; ++o) {
      lw.project_k_cpu(hidden.data() + static_cast<std::size_t>(b * kBlockSize + o) * kHidden,
                       blk_tmp.data() + static_cast<std::size_t>(o) * kIdxDim);
    }
    lw.pool_k_block_cpu(blk_tmp.data(), kBlockSize, static_cast<std::int64_t>(b) * kBlockSize, kRopeTheta,
                        cpu_k_blocks.data() + static_cast<std::size_t>(b) * kIdxDim);
  }
  std::vector<float> cpu_q(static_cast<std::size_t>(kIdxHeads) * kIdxDim);
  lw.project_q_cpu(hidden.data() + static_cast<std::size_t>(kSeqLen - 1) * kHidden, kSeqLen - 1, kRopeTheta,
                   cpu_q.data());
  std::vector<float> cpu_scores(static_cast<std::size_t>(n_complete));
  lw.score_blocks_cpu(cpu_q.data(), cpu_k_blocks.data(), n_complete, cpu_scores.data());
  const auto cpu_sel = ingine::select_qsa_pages_cpu(cpu_scores.data(), n_complete, kBlockSize, kSeqLen, 128, 16, 64);

  std::vector<float> gpu_k_blocks(cpu_k_blocks.size());
  CUDA_OK(cudaMemcpy(gpu_k_blocks.data(), state.k_blocks_rot_dev(), gpu_k_blocks.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
  float max_kblk_err = 0.0f;
  for (std::size_t i = 0; i < cpu_k_blocks.size(); ++i) {
    max_kblk_err = std::max(max_kblk_err, std::fabs(cpu_k_blocks[i] - gpu_k_blocks[i]));
  }
  CHECK(max_kblk_err < 1e-4f);

  std::vector<float> gpu_scores(cpu_scores.size());
  CUDA_OK(cudaMemcpy(gpu_scores.data(), state.block_scores_dev(), gpu_scores.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
  // Compare scores over eligible interior blocks [sink_blocks, local_start).
  const int elig_b = 4;
  const int elig_e = (kSeqLen - 64) / kBlockSize;
  float max_score_err = 0.0f;
  for (int b = elig_b; b < elig_e; ++b) {
    max_score_err = std::max(max_score_err, std::fabs(cpu_scores[b] - gpu_scores[b]));
  }
  CHECK(max_score_err < 1e-4f);

  std::int32_t gpu_sel_cnt = 0;
  CUDA_OK(cudaMemcpy(&gpu_sel_cnt, state.selected_count_dev(), sizeof(std::int32_t), cudaMemcpyDeviceToHost));
  CHECK(gpu_sel_cnt == static_cast<std::int32_t>(cpu_sel.block_ids.size()));
  std::vector<std::int32_t> gpu_sel(static_cast<std::size_t>(gpu_sel_cnt));
  CUDA_OK(cudaMemcpy(gpu_sel.data(), state.selected_blocks_dev(), gpu_sel.size() * sizeof(std::int32_t),
                     cudaMemcpyDeviceToHost));
  CHECK(gpu_sel == cpu_sel.block_ids);  // 100% bit-exact page ID match!

  // 3. Truncate back to 514 and replay step 514 -> must reproduce identical page IDs & scores.
  state.truncate(kSeqLen - 1, saved_tail);
  ingine::qsa_cuda_decode_step_select(dp, state, d_hidden + static_cast<std::size_t>(kSeqLen - 1) * kHidden,
                                      kSeqLen - 1, kRopeTheta, /*top_k=*/128, 16, 64);
  CUDA_OK(cudaDeviceSynchronize());
  std::vector<std::int32_t> gpu_sel_replay(static_cast<std::size_t>(gpu_sel_cnt));
  CUDA_OK(cudaMemcpy(gpu_sel_replay.data(), state.selected_blocks_dev(), gpu_sel_replay.size() * sizeof(std::int32_t),
                     cudaMemcpyDeviceToHost));
  CHECK(gpu_sel_replay == gpu_sel);

  // 4. Large-context (32,771 tokens, 8,192 blocks -> triggers 64-CTA 3-pass radix histogram selector) bit-exact parity.
  {
    constexpr int kBigCtx = 32771;
    constexpr int kBigBlocks = kBigCtx / kBlockSize;
    ingine::QsaLayerStateGpu big_st(kBigCtx + 16, kIdxHeads, kIdxDim, kBlockSize);
    std::vector<float> big_k_blocks(static_cast<std::size_t>(kBigBlocks) * kIdxDim);
    for (int b = 0; b < kBigBlocks; ++b) {
      // Force repeating ties every 13 blocks to stress tie-breaking across CTA boundaries.
      const int src_b = (b % 13 == 0) ? 0 : (b % n_complete);
      std::memcpy(big_k_blocks.data() + static_cast<std::size_t>(b) * kIdxDim,
                  cpu_k_blocks.data() + static_cast<std::size_t>(src_b) * kIdxDim,
                  static_cast<std::size_t>(kIdxDim) * sizeof(float));
    }
    CUDA_OK(cudaMemcpy(big_st.k_blocks_rot_dev(), big_k_blocks.data(), big_k_blocks.size() * sizeof(float),
                       cudaMemcpyHostToDevice));
    big_st.set_valid_tokens(kBigCtx - 1);
    ingine::qsa_cuda_decode_step_select(dp, big_st, d_hidden + static_cast<std::size_t>(kSeqLen - 1) * kHidden,
                                        kBigCtx - 1, kRopeTheta, /*top_k=*/2048, 16, 64);
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> big_gpu_scores(static_cast<std::size_t>(kBigBlocks));
    CUDA_OK(cudaMemcpy(big_gpu_scores.data(), big_st.block_scores_dev(), big_gpu_scores.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
    const auto big_cpu_sel =
        ingine::select_qsa_pages_cpu(big_gpu_scores.data(), kBigBlocks, kBlockSize, kBigCtx, 2048, 16, 64);

    std::int32_t big_gpu_cnt = 0;
    CUDA_OK(cudaMemcpy(&big_gpu_cnt, big_st.selected_count_dev(), sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    CHECK(big_gpu_cnt == static_cast<std::int32_t>(big_cpu_sel.block_ids.size()));
    std::vector<std::int32_t> big_gpu_sel(static_cast<std::size_t>(big_gpu_cnt));
    CUDA_OK(cudaMemcpy(big_gpu_sel.data(), big_st.selected_blocks_dev(), big_gpu_sel.size() * sizeof(std::int32_t),
                       cudaMemcpyDeviceToHost));
    CHECK(big_gpu_sel == big_cpu_sel.block_ids);  // 100% bit-exact multi-CTA radix parity!
  }

  CUDA_OK(cudaFree(d_hidden));
  return {
      {"k_blocks_max_abs_err", max_kblk_err},
      {"block_scores_max_abs_err", max_score_err},
      {"selected_pages_bit_exact", true},
      {"multi_cta_radix_32k_bit_exact", true},
      {"truncate_replay_bit_exact", true},
  };
}

// NaN-poisoned proof that qsa_cuda_indexed_paged_decode_attn_bf16 skips ALL unselected pages
// AND matches exact CPU FP32 reference for both gated (Qwen3.5/3.8 hd=256) & ungated (Qwen4-Dense hd=128).
nlohmann::json test_indexed_decode_attn_parity_and_nan_skip() {
  auto run_shape = [](int num_heads, int num_kv_heads, int head_dim, bool gated, int kv_len, int block_size,
                      int top_k) -> float {
    std::mt19937 rng(777u + num_heads * 17 + head_dim);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    const int n_blocks = kv_len / block_size;
    std::vector<float> scores(static_cast<std::size_t>(n_blocks));
    for (float& s : scores) s = dist(rng);
    const auto sel = ingine::select_qsa_pages_cpu(scores.data(), n_blocks, block_size, kv_len, top_k, 16, 64);
    std::vector<std::uint8_t> is_sel(static_cast<std::size_t>((kv_len + block_size - 1) / block_size), 0);
    for (std::int32_t b : sel.block_ids) is_sel[static_cast<std::size_t>(b)] = 1;

    const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;
    std::vector<std::uint16_t> h_k(static_cast<std::size_t>(kv_len) * kv_stride);
    std::vector<std::uint16_t> h_v(static_cast<std::size_t>(kv_len) * kv_stride);
    constexpr std::uint16_t kBf16Nan = 0x7fc0u;
    for (int t = 0; t < kv_len; ++t) {
      const bool keep = (is_sel[static_cast<std::size_t>(t / block_size)] != 0);
      for (std::size_t j = 0; j < kv_stride; ++j) {
        h_k[static_cast<std::size_t>(t) * kv_stride + j] = keep ? host_f32_to_bf16(dist(rng)) : kBf16Nan;
        h_v[static_cast<std::size_t>(t) * kv_stride + j] = keep ? host_f32_to_bf16(dist(rng)) : kBf16Nan;
      }
    }

    std::vector<float> h_q(static_cast<std::size_t>(num_heads) * head_dim);
    std::vector<float> h_gate(static_cast<std::size_t>(num_heads) * head_dim);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_gate) x = dist(rng);

    // Exact CPU reference over selected blocks ONLY.
    std::vector<float> cpu_out(h_q.size(), 0.0f);
    const int group = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int h = 0; h < num_heads; ++h) {
      const int kvh = h / group;
      const float* qh = h_q.data() + static_cast<std::size_t>(h) * head_dim;
      double max_s = -1e300;
      std::vector<std::pair<int, double>> ts;
      for (std::int32_t b : sel.block_ids) {
        const int t0 = b * block_size;
        const int t1 = std::min(t0 + block_size, kv_len);
        for (int t = t0; t < t1; ++t) {
          const std::size_t off = static_cast<std::size_t>(t) * kv_stride + static_cast<std::size_t>(kvh) * head_dim;
          double dot = 0.0;
          for (int d = 0; d < head_dim; ++d) dot += static_cast<double>(qh[d]) * host_bf16_to_f32(h_k[off + d]);
          const double sc = dot * scale;
          max_s = std::max(max_s, sc);
          ts.emplace_back(t, sc);
        }
      }
      double sum_p = 0.0;
      std::vector<double> acc(static_cast<std::size_t>(head_dim), 0.0);
      for (const auto& [t, sc] : ts) {
        const double p = std::exp(sc - max_s);
        sum_p += p;
        const std::size_t off = static_cast<std::size_t>(t) * kv_stride + static_cast<std::size_t>(kvh) * head_dim;
        for (int d = 0; d < head_dim; ++d) acc[static_cast<std::size_t>(d)] += p * host_bf16_to_f32(h_v[off + d]);
      }
      for (int d = 0; d < head_dim; ++d) {
        double v = acc[static_cast<std::size_t>(d)] / sum_p;
        if (gated) {
          const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(h_gate[static_cast<std::size_t>(h) * head_dim + d])));
          v *= g;
        }
        cpu_out[static_cast<std::size_t>(h) * head_dim + d] = static_cast<float>(v);
      }
    }

    float *d_q = nullptr, *d_g = nullptr, *d_out = nullptr, *d_split = nullptr;
    __nv_bfloat16 *d_k = nullptr, *d_v = nullptr;
    std::int32_t *d_sel = nullptr, *d_cnt = nullptr;
    const std::size_t split_floats = ingine::qsa_cuda_decode_split_scratch_floats(num_heads, head_dim);
    CUDA_OK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    if (gated) CUDA_OK(cudaMalloc(&d_g, h_gate.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out, h_q.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_split, split_floats * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_k, h_k.size() * sizeof(std::uint16_t)));
    CUDA_OK(cudaMalloc(&d_v, h_v.size() * sizeof(std::uint16_t)));
    CUDA_OK(cudaMalloc(&d_sel, sel.block_ids.size() * sizeof(std::int32_t)));
    CUDA_OK(cudaMalloc(&d_cnt, sizeof(std::int32_t)));

    const std::int32_t cnt = static_cast<std::int32_t>(sel.block_ids.size());
    CUDA_OK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (gated) CUDA_OK(cudaMemcpy(d_g, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_sel, sel.block_ids.data(), sel.block_ids.size() * sizeof(std::int32_t),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_cnt, &cnt, sizeof(std::int32_t), cudaMemcpyHostToDevice));

    ingine::qsa_cuda_indexed_paged_decode_attn_bf16(d_q, gated ? d_g : nullptr, d_k, d_v, d_sel, d_cnt, cnt, block_size,
                                                    kv_len, num_heads, num_kv_heads, head_dim, d_split, split_floats,
                                                    d_out);
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> gpu_out(h_q.size());
    CUDA_OK(cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (std::size_t i = 0; i < cpu_out.size(); ++i) {
      CHECK(std::isfinite(gpu_out[i]));  // NaN here would prove unselected pages were touched!
      max_err = std::max(max_err, std::fabs(cpu_out[i] - gpu_out[i]));
    }
    CHECK(max_err < 1e-4f);

    CUDA_OK(cudaFree(d_q));
    if (d_g) CUDA_OK(cudaFree(d_g));
    CUDA_OK(cudaFree(d_out));
    CUDA_OK(cudaFree(d_split));
    CUDA_OK(cudaFree(d_k));
    CUDA_OK(cudaFree(d_v));
    CUDA_OK(cudaFree(d_sel));
    CUDA_OK(cudaFree(d_cnt));
    return max_err;
  };

  const float err_qwen38 = run_shape(24, 4, 256, /*gated=*/true, 2051, 4, 256);   // Qwen3.8-27B (G=6, hd=256)
  const float err_qwen35 = run_shape(16, 4, 256, /*gated=*/true, 2051, 4, 256);   // Qwen3.5-4B  (G=4, hd=256)
  const float err_qwen4 = run_shape(32, 4, 128, /*gated=*/false, 2051, 16, 256);  // Qwen4-Dense (G=8, hd=128 ungated)
  return {
      {"qwen38_hd256_g6_gated_nan_poison_max_abs_err", err_qwen38},
      {"qwen35_hd256_g4_gated_nan_poison_max_abs_err", err_qwen35},
      {"qwen4_hd128_g8_ungated_nan_poison_max_abs_err", err_qwen4},
      {"nan_unselected_pages_skipped_zero_reads", true},
  };
}

// Single-layer real GPU kernel microbenchmark: Dense decode vs QSA Fused Indexed Sparse-Page Decode at 32K & 128K.
nlohmann::json bench_single_layer_decode_32k_128k(const fs::path& tmp_dir) {
  constexpr int kHidden = 5120;  // Qwen3.8-27B full-attention layer geometry
  constexpr int kNumHeads = 24;
  constexpr int kNumKvHeads = 4;
  constexpr int kHeadDim = 256;
  constexpr int kRotaryDim = 64;
  constexpr int kIdxHeads = 4;
  constexpr int kIdxDim = 128;
  constexpr int kBlockSize = 4;
  constexpr int kMaxCtx = 131072;
  constexpr float kRopeTheta = 10000000.0f;

  std::mt19937 rng(1188u);
  const fs::path sp = tmp_dir / "bench_qwen38_layer.safetensors";
  write_single_layer_sidecar(sp, 3, kHidden, kIdxHeads, kIdxDim, kRotaryDim, kBlockSize, rng);
  auto sidecar = ingine::QsaSidecar::load(sp, kHidden);
  auto gpu_sc = ingine::QsaSidecarGpu::create(sidecar);
  const auto& dp = gpu_sc->layer_at_slot(0);

  ingine::QsaLayerStateGpu qsa_state(kMaxCtx, kIdxHeads, kIdxDim, kBlockSize);

  const std::size_t kv_elems = static_cast<std::size_t>(kMaxCtx) * kNumKvHeads * kHeadDim;
  const std::size_t dense_split_floats =
      ingine::backends::qwen38::qwen38_cuda_full_attn_split_scratch_floats(kNumHeads, kMaxCtx, kHeadDim);
  const std::size_t qsa_split_floats = ingine::qsa_cuda_decode_split_scratch_floats(kNumHeads, kHeadDim);

  __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_qnw = nullptr, *d_knw = nullptr;
  float *d_x = nullptr, *d_qg = nullptr, *d_kr = nullptr, *d_vr = nullptr;
  float *d_qt = nullptr, *d_gt = nullptr, *d_out = nullptr, *d_dense_sp = nullptr, *d_qsa_sp = nullptr;

  CUDA_OK(cudaMalloc(&d_k, kv_elems * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_v, kv_elems * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_qnw, kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_knw, kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMalloc(&d_x, kHidden * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_qg, kNumHeads * 2 * kHeadDim * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_kr, kNumKvHeads * kHeadDim * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_vr, kNumKvHeads * kHeadDim * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_qt, kNumHeads * kHeadDim * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_gt, kNumHeads * kHeadDim * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_out, kNumHeads * kHeadDim * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_dense_sp, dense_split_floats * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_qsa_sp, qsa_split_floats * sizeof(float)));

  CUDA_OK(cudaMemset(d_k, 0, kv_elems * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMemset(d_v, 0, kv_elems * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMemset(d_qnw, 0, kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMemset(d_knw, 0, kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_OK(cudaMemset(d_x, 0, kHidden * sizeof(float)));
  CUDA_OK(cudaMemset(d_qg, 0, kNumHeads * 2 * kHeadDim * sizeof(float)));
  CUDA_OK(cudaMemset(d_kr, 0, kNumKvHeads * kHeadDim * sizeof(float)));
  CUDA_OK(cudaMemset(d_vr, 0, kNumKvHeads * kHeadDim * sizeof(float)));
  CUDA_OK(cudaMemset(qsa_state.k_blocks_rot_dev(), 0,
                     static_cast<std::size_t>(qsa_state.max_blocks()) * kIdxDim * sizeof(float)));

  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  CUDA_OK(cudaEventCreate(&ev0));
  CUDA_OK(cudaEventCreate(&ev1));

  nlohmann::json report = nlohmann::json::array();
  for (int ctx_len : {32768, 131072}) {
    const int pos = ctx_len - 1;
    qsa_state.set_valid_tokens(pos);
    constexpr int kWarmup = 10;
    constexpr int kIters = 50;

    // 1. Dense full-attention decode baseline.
    for (int i = 0; i < kWarmup; ++i) {
      ingine::backends::qwen38::qwen38_cuda_full_attn_gated_f32_kvbf16(
          d_qg, d_kr, d_vr, d_qnw, d_knw, 1e-6f, kRopeTheta, 1, pos, kNumHeads, kNumKvHeads, kHeadDim, kRotaryDim, d_k,
          d_v, kMaxCtx, d_qt, d_gt, d_out, nullptr, d_dense_sp, dense_split_floats, true);
    }
    CUDA_OK(cudaEventRecord(ev0));
    for (int i = 0; i < kIters; ++i) {
      ingine::backends::qwen38::qwen38_cuda_full_attn_gated_f32_kvbf16(
          d_qg, d_kr, d_vr, d_qnw, d_knw, 1e-6f, kRopeTheta, 1, pos, kNumHeads, kNumKvHeads, kHeadDim, kRotaryDim, d_k,
          d_v, kMaxCtx, d_qt, d_gt, d_out, nullptr, d_dense_sp, dense_split_floats, true);
    }
    CUDA_OK(cudaEventRecord(ev1));
    CUDA_OK(cudaEventSynchronize(ev1));
    float dense_ms_tot = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&dense_ms_tot, ev0, ev1));
    const double dense_ms = dense_ms_tot / kIters;
    const double dense_kv_mib = (static_cast<double>(ctx_len) * kNumKvHeads * kHeadDim * 4.0) / (1024.0 * 1024.0);

    nlohmann::json row = {
        {"context_len", ctx_len},
        {"dense_attn_ms", dense_ms},
        {"dense_kv_read_mib_per_layer", dense_kv_mib},
        {"qsa_arms", nlohmann::json::array()},
    };

    for (int top_k : {128, 256, 512, 2048}) {
      const int max_sel_blocks = (top_k + kBlockSize - 1) / kBlockSize;
      auto run_one = [&]() {
        qsa_state.set_valid_tokens(pos);
        ingine::qsa_cuda_decode_step_select(dp, qsa_state, d_x, pos, kRopeTheta, top_k, 16, 64);
        ingine::qsa_cuda_full_attn_gated_sparse_decode_f32_kvbf16(
            d_qg, d_kr, d_vr, d_qnw, d_knw, 1e-6f, kRopeTheta, pos, kNumHeads, kNumKvHeads, kHeadDim, kRotaryDim, d_k,
            d_v, kMaxCtx, qsa_state.selected_blocks_dev(), qsa_state.selected_count_dev(), max_sel_blocks, kBlockSize,
            d_qt, d_gt, d_qsa_sp, qsa_split_floats, d_out, true);
      };
      for (int i = 0; i < kWarmup; ++i) run_one();
      CUDA_OK(cudaEventRecord(ev0));
      for (int i = 0; i < kIters; ++i) run_one();
      CUDA_OK(cudaEventRecord(ev1));
      CUDA_OK(cudaEventSynchronize(ev1));
      float qsa_ms_tot = 0.0f;
      CUDA_OK(cudaEventElapsedTime(&qsa_ms_tot, ev0, ev1));
      const double qsa_ms = qsa_ms_tot / kIters;
      const double qsa_kv_mib = (static_cast<double>(top_k) * kNumKvHeads * kHeadDim * 4.0) / (1024.0 * 1024.0);
      const double qsa_idx_mib =
          (static_cast<double>(ctx_len / kBlockSize) * kIdxDim * sizeof(float)) / (1024.0 * 1024.0);

      row["qsa_arms"].push_back({
          {"top_k_tokens", top_k},
          {"qsa_total_attn_ms", qsa_ms},
          {"speedup_vs_dense", dense_ms / std::max(1e-6, qsa_ms)},
          {"kv_read_mib_per_layer", qsa_kv_mib},
          {"idx_kblock_read_mib_per_layer", qsa_idx_mib},
          {"total_read_reduction_x", dense_kv_mib / (qsa_kv_mib + qsa_idx_mib)},
      });
    }
    report.push_back(std::move(row));
  }

  CUDA_OK(cudaEventDestroy(ev0));
  CUDA_OK(cudaEventDestroy(ev1));
  CUDA_OK(cudaFree(d_k));
  CUDA_OK(cudaFree(d_v));
  CUDA_OK(cudaFree(d_qnw));
  CUDA_OK(cudaFree(d_knw));
  CUDA_OK(cudaFree(d_x));
  CUDA_OK(cudaFree(d_qg));
  CUDA_OK(cudaFree(d_kr));
  CUDA_OK(cudaFree(d_vr));
  CUDA_OK(cudaFree(d_qt));
  CUDA_OK(cudaFree(d_gt));
  CUDA_OK(cudaFree(d_out));
  CUDA_OK(cudaFree(d_dense_sp));
  CUDA_OK(cudaFree(d_qsa_sp));
  return report;
}

// Opt-in live end-to-end model verification & 32K/128K benchmark on real Qwen3.8-27B / Qwen3.5-4B weights.
nlohmann::json run_live_model_e2e(const fs::path& model_dir, const fs::path& sidecar_path,
                                  const std::vector<int>& ctx_lengths, int decode_tokens,
                                  const std::vector<int>& qsa_top_ks) {
  CHECK(!qsa_top_ks.empty());
  auto tok = ingine::text::Tokenizer::load(model_dir);

  // Build deterministic dense 6-digit look-alike ledger prompt sized cleanly to `target_tokens` without truncating
  // the trailing query or assistant turn header.
  struct LedgerEpisode {
    std::vector<std::int32_t> prompt_ids;
    std::vector<std::string> target_recs;
    std::vector<std::string> target_codes;
    std::vector<std::string> target_tags;
    std::vector<std::int32_t> single_prompt_ids;
  };
  auto build_ledger = [&](int target_tokens, std::uint32_t seed) -> LedgerEpisode {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d6(100000, 999999);
    const std::string sys_multi =
        "<|im_start|>system\nYou are an exact lookup assistant. For each requested Record ID, output one line "
        "`Record NNNNNN: CODE` in the exact order asked.<|im_end|>\n<|im_start|>user\n";
    const std::string sys_single =
        "<|im_start|>system\nYou are an exact lookup assistant. Output ONLY `CODE|TAG` for the requested Record ID."
        "<|im_end|>\n<|im_start|>user\n";
    const std::string sample_row = "Record 000001: code=123456 tag=abcd\n";
    const int toks_per_row = std::max(8, static_cast<int>(tok.encode(sample_row, false).size()));
    const int overhead_toks = 192;
    const int est_rows = std::max(40, (target_tokens - overhead_toks) / toks_per_row);

    std::vector<std::string> rec_ids;
    std::vector<std::string> codes;
    std::vector<std::string> tags;
    std::vector<std::string> rows;
    rec_ids.reserve(static_cast<std::size_t>(est_rows));
    codes.reserve(static_cast<std::size_t>(est_rows));
    tags.reserve(static_cast<std::size_t>(est_rows));
    rows.reserve(static_cast<std::size_t>(est_rows));
    for (int i = 0; i < est_rows; ++i) {
      std::ostringstream rs;
      rs << std::setw(6) << std::setfill('0') << (i + 1);
      const std::string rid = rs.str();
      const std::string code = std::to_string(d6(rng));
      const std::string payload = rid + "|" + code;
      const std::string tag = ingine::qsa_sha256_hex(payload.data(), payload.size()).substr(0, 4);
      rec_ids.push_back(rid);
      codes.push_back(code);
      tags.push_back(tag);
      rows.push_back("Record " + rid + ": code=" + code + " tag=" + tag + "\n");
    }

    auto assemble = [&](std::size_t n_rows) -> LedgerEpisode {
      std::string ledger_text;
      ledger_text.reserve(n_rows * 38);
      for (std::size_t i = 0; i < n_rows; ++i) ledger_text += rows[i];
      const std::array<double, 6> fracs = {0.10, 0.25, 0.40, 0.55, 0.70, 0.85};
      LedgerEpisode ep;
      std::string q_multi = "\nList the exact 6-digit code for these 6 records:\n";
      for (double f : fracs) {
        const std::size_t idx = std::min<std::size_t>(n_rows - 1, static_cast<std::size_t>(f * n_rows));
        ep.target_recs.push_back(rec_ids[idx]);
        ep.target_codes.push_back(codes[idx]);
        ep.target_tags.push_back(tags[idx]);
        q_multi += "- Record " + rec_ids[idx] + "\n";
      }
      const std::string full_multi =
          sys_multi + ledger_text + q_multi + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
      const std::string full_single =
          sys_single + ledger_text + "\nReturn `CODE|TAG` for Record " + ep.target_recs[2] +
          " only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
      ep.prompt_ids = tok.encode(full_multi, true);
      ep.single_prompt_ids = tok.encode(full_single, true);
      return ep;
    };

    std::size_t n_use = rows.size();
    LedgerEpisode ep = assemble(n_use);
    // Shrink cleanly by whole rows if tokenizer produced slightly more tokens than `target_tokens`.
    while (static_cast<int>(ep.prompt_ids.size()) > target_tokens && n_use > 24) {
      const int over = static_cast<int>(ep.prompt_ids.size()) - target_tokens;
      const std::size_t drop = std::max<std::size_t>(1, static_cast<std::size_t>((over + toks_per_row - 1) / toks_per_row));
      n_use = (n_use > drop + 24) ? (n_use - drop) : 24;
      ep = assemble(n_use);
    }
    return ep;
  };

  int max_ctx_needed = 4096;
  for (int l : ctx_lengths) max_ctx_needed = std::max(max_ctx_needed, l + decode_tokens + 256);

  // 1. Load stock Dense backend (no sidecar) -> capture core_weights_sha256 & 1K reference greedy output.
  ingine::backends::qwen38::Qwen38DenseLoadOptions base_opts;
  base_opts.model_dir = model_dir;
  base_opts.max_ctx = 4096;
  base_opts.prefill_chunk = 512;
  base_opts.verify_pins = false;
  base_opts.park_mb = 0;
  base_opts.prefix_cache = false;

  std::string dense_weights_sha;
  std::vector<std::int32_t> toggle_off_ref_tokens;
  const auto short_ep = build_ledger(1024, 20261203u);
  {
    std::cerr << "[E2E] loading stock dense backend for core_weights_sha256 + toggle-OFF reference...\n";
    ingine::backends::qwen38::Qwen38DenseBackend base_be(base_opts);
    dense_weights_sha = base_be.core_weights_sha256();
    base_be.generate_greedy_exact(short_ep.prompt_ids, 24, true, true, toggle_off_ref_tokens);
    std::cerr << "[E2E] stock dense core_weights_sha256=" << dense_weights_sha.substr(0, 16) << "...\n";
  }

  // 2. Load QSA-enabled backend at full `max_ctx_needed` (tests 0 core weight edits + toggle-OFF parity + benchmarks).
  ingine::backends::qwen38::Qwen38DenseLoadOptions qsa_opts = base_opts;
  qsa_opts.max_ctx = max_ctx_needed;
  qsa_opts.qsa_sidecar = sidecar_path;
  qsa_opts.qsa_top_k = qsa_top_ks.front();
  qsa_opts.qsa_widen_schedule = "128,256,512,dense";

  std::cerr << "[E2E] loading QSA-sidecar backend (max_ctx=" << max_ctx_needed << ")...\n";
  ingine::backends::qwen38::Qwen38DenseBackend be(qsa_opts);
  const std::string qsa_weights_sha = be.core_weights_sha256();
  CHECK(dense_weights_sha == qsa_weights_sha);  // 0 base model bytes modified!
  std::cerr << "[E2E] core_weights_sha256 exact match verified (0 base bytes modified)!\n";

  // Verify toggle-OFF (budget=0 => dense) matches stock backend bit-for-bit!
  be.set_qsa_top_k_override(0);
  std::vector<std::int32_t> toggle_off_qsa_tokens;
  be.generate_greedy_exact(short_ep.prompt_ids, 24, true, true, toggle_off_qsa_tokens);
  CHECK(toggle_off_qsa_tokens == toggle_off_ref_tokens);
  std::cerr << "[E2E] toggle-OFF 0-ULP token-exact parity verified!\n";

  // Fast-fail smoke verification of checkpoint truncate + relative capture position {0} before long prefills.
  {
    auto* sm_sess = dynamic_cast<ingine::backends::qwen38::Qwen38DenseSession*>(be.acquire_session(0));
    CHECK(sm_sess != nullptr);
    sm_sess->reset();
    const std::size_t sm_pref = std::min<std::size_t>(short_ep.prompt_ids.size() - 1, 256u);
    be.set_qsa_top_k_override(0);
    be.evaluate_teacher_forced_mode(std::span<const std::int32_t>(short_ep.prompt_ids.data(), sm_pref), {}, true, {},
                                    nullptr, sm_sess, true);
    (void)sm_sess->save_checkpoint();
    for (int test_k : {0, 128}) {
      sm_sess->truncate(sm_pref);
      be.set_qsa_top_k_override(test_k);
      int got_cb = 0;
      const std::array<std::int32_t, 1> last_t = {short_ep.prompt_ids[sm_pref]};
      const std::array<int, 1> cap_zero = {0};
      be.evaluate_teacher_forced_mode(
          last_t, cap_zero, false, [&](const ingine::model::LogitStep& st) { CHECK(!st.logits.empty()); ++got_cb; },
          nullptr, sm_sess, false);
      CHECK(got_cb == 1);
    }
    std::cerr << "[E2E] checkpoint truncate + sparse decode smoke check PASS!\n";
  }

  auto detok = [&](std::span<const std::int32_t> ids) -> std::string { return tok.decode(ids); };
  ingine::model::Sampling greedy;
  greedy.temperature = 0.0f;
  greedy.top_k = 1;
  const std::vector<std::int32_t> stops = {248044, 248046};

  // 3. Live Verified-Ledger widen-on-fail + unverifiable control on a 4,096-token look-alike ledger.
  nlohmann::json widen_json = nullptr;
  {
    const auto wep = build_ledger(4096, 20261204u);
    const std::string& ver_rec = wep.target_recs[2];
    auto ledger_verifier = [&](const std::string& text) -> ingine::QsaVerifyOutcome {
      // Zero-leakage public verifier: parses `CODE|TAG` and checks SHA256(target_rec|CODE)[:4] == TAG.
      const std::size_t bar = text.find('|');
      if (bar == std::string::npos || bar < 6 || bar + 5 > text.size()) {
        return {false, "format_mismatch"};
      }
      const std::string cand_code = text.substr(bar - 6, 6);
      const std::string cand_tag = text.substr(bar + 1, 4);
      const std::string payload = ver_rec + "|" + cand_code;
      const std::string exp_tag = ingine::qsa_sha256_hex(payload.data(), payload.size()).substr(0, 4);
      const bool ok = (cand_tag == exp_tag);
      return {ok, ok ? "sha256_tag_verified" : "sha256_tag_mismatch"};
    };
    std::cerr << "[E2E] running live Verified-Ledger widen-on-fail (ctx=" << wep.single_prompt_ids.size()
              << ", schedule=128,256,512,dense)...\n";
    const auto ver_trace =
        be.generate_with_qsa_widen(wep.single_prompt_ids, 20, greedy, stops, true, detok, ledger_verifier);
    CHECK(ingine::verify_qsa_widen_audit_trace(ver_trace).empty());

    const auto chat_ids = tok.encode(
        "<|im_start|>user\nWrite a two-sentence summary of why paged KV caches reduce memory fragmentation.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        true);
    const auto unver_trace = be.generate_with_qsa_widen(chat_ids, 24, greedy, stops, false, detok, nullptr);
    CHECK(unver_trace.widen_fires == 0 && unver_trace.attempts == 1);
    CHECK(ingine::verify_qsa_widen_audit_trace(unver_trace).empty());

    widen_json = {
        {"prompt_tokens", static_cast<int>(wep.single_prompt_ids.size())},
        {"verifiable_target_rec", ver_rec},
        {"verifiable_expected_code", wep.target_codes[2]},
        {"verifiable_expected_tag", wep.target_tags[2]},
        {"verifiable_attempts", ver_trace.attempts},
        {"verifiable_widen_fires", ver_trace.widen_fires},
        {"verifiable_committed", ver_trace.committed},
        {"verifiable_final_budget", ver_trace.final_budget_tokens},
        {"verifiable_used_dense_fallback", ver_trace.used_dense_fallback},
        {"verifiable_output", ver_trace.final_output},
        {"verifiable_chain_valid", true},
        {"unverifiable_attempts", unver_trace.attempts},
        {"unverifiable_widen_fires", unver_trace.widen_fires},
        {"unverifiable_chain_valid", true},
    };
    std::cerr << "[E2E] widen verifiable: attempts=" << ver_trace.attempts
              << " widen_fires=" << ver_trace.widen_fires << " committed=" << ver_trace.committed
              << " final_K=" << ver_trace.final_budget_tokens << " out='" << ver_trace.final_output
              << "' | unverifiable: attempts=" << unver_trace.attempts
              << " widen_fires=" << unver_trace.widen_fires << "\n";
  }

  nlohmann::json out = {
      {"model_dir", model_dir.string()},
      {"sidecar_path", sidecar_path.string()},
      {"sidecar_sha256", be.qsa_decode_stats().sidecar_sha256},
      {"sidecar_schema", be.qsa_decode_stats().schema_variant},
      {"sidecar_layers", be.qsa_decode_stats().num_sidecar_layers},
      {"sidecar_device_bytes", be.qsa_decode_stats().sidecar_device_bytes},
      {"core_weights_sha256_dense", dense_weights_sha},
      {"core_weights_sha256_with_qsa", qsa_weights_sha},
      {"core_weights_exact_parity", dense_weights_sha == qsa_weights_sha},
      {"toggle_off_token_exact_parity", toggle_off_qsa_tokens == toggle_off_ref_tokens},
      {"widen_verification", widen_json},
      {"context_benchmarks", nlohmann::json::array()},
  };

  for (int target_len : ctx_lengths) {
    auto ep = build_ledger(target_len, 20261203u + static_cast<std::uint32_t>(target_len));
    const int actual_prompt_len = static_cast<int>(ep.prompt_ids.size());
    CHECK(actual_prompt_len + decode_tokens + 16 <= max_ctx_needed);
    std::cerr << "[E2E] context target=" << target_len << " actual_prompt=" << actual_prompt_len
              << " decode_tokens=" << decode_tokens << "...\n";

    // Prefill prompt prefix [0..S-1) ONCE and save exact checkpoint so Dense (K=0) and all QSA K arms
    // share identical prompt KV cache & evaluate token 0 + all decode steps cleanly without redundant prefills!
    auto* sess = dynamic_cast<ingine::backends::qwen38::Qwen38DenseSession*>(be.acquire_session(0));
    CHECK(sess != nullptr);
    sess->reset();
    const std::size_t prefix_len = ep.prompt_ids.size() - 1;
    double shared_pf_ms = 0.0;
    be.set_qsa_top_k_override(0);
    be.evaluate_teacher_forced_mode(std::span<const std::int32_t>(ep.prompt_ids.data(), prefix_len), {}, true, {},
                                    &shared_pf_ms, sess, true);
    (void)sess->save_checkpoint();
    std::cerr << "[E2E] shared prefill done in " << shared_pf_ms << " ms\n";

    auto decode_from_ckpt = [&](int budget_k, std::vector<std::int32_t>& out_toks, double& dec_ms,
                                ingine::QsaDecodeStats& out_qst) {
      sess->truncate(prefix_len);
      be.reset_qsa_decode_stats();
      be.set_qsa_top_k_override(budget_k);
      out_toks.clear();
      out_toks.reserve(static_cast<std::size_t>(decode_tokens));
      const auto t0 = std::chrono::steady_clock::now();
      std::int32_t next_tok = 0;
      auto pick_argmax = [&](const ingine::model::LogitStep& st) {
        float best = -1e30f;
        std::int32_t bid = 0;
        for (std::size_t vi = 0; vi < st.logits.size(); ++vi) {
          if (st.logits[vi] > best) {
            best = st.logits[vi];
            bid = static_cast<std::int32_t>(vi);
          }
        }
        next_tok = bid;
      };
      const std::array<std::int32_t, 1> last_p = {ep.prompt_ids.back()};
      const std::array<int, 1> cap0 = {0};
      be.evaluate_teacher_forced_mode(last_p, cap0, false, pick_argmax, nullptr, sess, false);
      for (int step = 0; step < decode_tokens; ++step) {
        out_toks.push_back(next_tok);
        if (step + 1 == decode_tokens) break;
        const std::array<std::int32_t, 1> one = {next_tok};
        const std::array<int, 1> cap_cur = {0};
        be.evaluate_teacher_forced_mode(one, cap_cur, false, pick_argmax, nullptr, sess, false);
      }
      dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      out_qst = be.qsa_decode_stats();
    };

    auto count_hits = [&](const std::string& txt) -> int {
      int hits = 0;
      for (std::size_t i = 0; i < ep.target_codes.size(); ++i) {
        if (txt.find(ep.target_codes[i]) != std::string::npos) ++hits;
      }
      return hits;
    };

    // Dense arm (budget=0, zero QSA kernels launched during decode).
    std::vector<std::int32_t> dense_toks;
    double dense_dec_ms = 0.0;
    ingine::QsaDecodeStats dense_qst;
    decode_from_ckpt(0, dense_toks, dense_dec_ms, dense_qst);
    const std::string dense_txt = detok(dense_toks);
    const double dense_tps =
        (dense_dec_ms > 0.0) ? (1000.0 * static_cast<double>(dense_toks.size()) / dense_dec_ms) : 0.0;
    const int dense_hits = count_hits(dense_txt);
    std::cerr << "[E2E] ctx=" << actual_prompt_len << " DENSE: " << dense_tps << " tok/s (" << dense_dec_ms
              << " ms) recall=" << dense_hits << "/" << ep.target_codes.size() << "\n";

    nlohmann::json qsa_arms = nlohmann::json::array();
    for (int k_budget : qsa_top_ks) {
      std::vector<std::int32_t> qsa_toks;
      double qsa_dec_ms = 0.0;
      ingine::QsaDecodeStats qst;
      decode_from_ckpt(k_budget, qsa_toks, qsa_dec_ms, qst);
      const std::string qsa_txt = detok(qsa_toks);
      const double qsa_tps = (qsa_dec_ms > 0.0) ? (1000.0 * static_cast<double>(qsa_toks.size()) / qsa_dec_ms) : 0.0;
      const int qsa_hits = count_hits(qsa_txt);
      const double sp = (dense_tps > 0.0) ? (qsa_tps / dense_tps) : 0.0;
      std::cerr << "[E2E] ctx=" << actual_prompt_len << " QSA(K=" << k_budget << "): " << qsa_tps << " tok/s ("
                << qsa_dec_ms << " ms) speedup=" << sp << "x recall=" << qsa_hits << "/" << ep.target_codes.size()
                << " kv_read_frac=" << qst.decode_kv_read_fraction() << "\n";
      qsa_arms.push_back({
          {"qsa_top_k", k_budget},
          {"qsa_decode_ms", qsa_dec_ms},
          {"qsa_decode_tok_s", qsa_tps},
          {"decode_speedup_x", sp},
          {"qsa_recall_hits", qsa_hits},
          {"qsa_recall_total", static_cast<int>(ep.target_codes.size())},
          {"qsa_output_preview", qsa_txt.substr(0, 180)},
          {"qsa_decode_kv_read_fraction", qst.decode_kv_read_fraction()},
          {"qsa_sparse_decode_steps", qst.sparse_decode_steps},
      });
    }

    std::size_t vram_free = 0, vram_total = 0;
    CUDA_OK(cudaMemGetInfo(&vram_free, &vram_total));

    out["context_benchmarks"].push_back({
        {"target_context", target_len},
        {"actual_prompt_tokens", actual_prompt_len},
        {"decode_tokens", decode_tokens},
        {"shared_prefill_ms", shared_pf_ms},
        {"dense_decode_ms", dense_dec_ms},
        {"dense_decode_tok_s", dense_tps},
        {"dense_recall_hits", dense_hits},
        {"dense_recall_total", static_cast<int>(ep.target_codes.size())},
        {"dense_output_preview", dense_txt.substr(0, 180)},
        {"qsa_arms", qsa_arms},
        {"vram_used_mib", static_cast<double>(vram_total - vram_free) / (1024.0 * 1024.0)},
    });
  }
  return out;
}

// Native Qwen4 3-Delta GPU parity: fused BF16 index_qk_proj + skip_pre_pool_k_norm + sink=0,local=0 (1-CTA & 64-CTA 32K).
nlohmann::json test_qwen4_native_3deltas_gpu_parity(const fs::path& tmp_dir) {
  constexpr int kHidden = 256;
  constexpr int kIdxHeads = 4;
  constexpr int kIdxDim = 128;
  constexpr int kRopeDim = 32;  // 0.25 * 128 matching Qwen4-35B-A3B partial_rotary_factor=0.25
  constexpr int kBlockSize = 4;
  constexpr float kRopeTheta = 10000000.0f;

  std::mt19937 rng(20261204u);
  std::normal_distribution<float> dist(0.0f, 0.08f);
  auto mk_bf16 = [&](int n) {
    std::vector<std::uint16_t> b(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) b[static_cast<std::size_t>(i)] = host_f32_to_bf16(dist(rng));
    return b;
  };

  const fs::path p = tmp_dir / "qwen4_native_gpu.safetensors";
  const std::string pfx = "model.language_model.layers.3.self_attn.indexer.";
  const auto qk = mk_bf16((kIdxHeads + 1) * kIdxDim * kHidden);
  const auto qn = mk_bf16(kIdxDim);
  const auto kn = mk_bf16(kIdxDim);
  {
    nlohmann::json hdr = nlohmann::json::object();
    hdr["__metadata__"] = {
        {"qsa_block_size", std::to_string(kBlockSize)},
        {"qsa_rope_dim", std::to_string(kRopeDim)},
    };
    std::uint64_t off = 0;
    auto add = [&](const std::string& name, std::vector<std::int64_t> sh, const std::vector<std::uint16_t>& v) {
      const std::uint64_t nb = v.size() * 2u;
      hdr[name] = {{"dtype", "BF16"}, {"shape", sh}, {"data_offsets", {off, off + nb}}};
      off += nb;
    };
    add(pfx + "index_qk_proj.weight", {(kIdxHeads + 1) * kIdxDim, kHidden}, qk);
    add(pfx + "q_layernorm.weight", {kIdxDim}, qn);
    add(pfx + "k_layernorm.weight", {kIdxDim}, kn);
    const std::string hs = hdr.dump();
    const std::uint64_t hl = hs.size();
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    CHECK(out.good());
    out.write(reinterpret_cast<const char*>(&hl), sizeof(hl));
    out.write(hs.data(), static_cast<std::streamsize>(hs.size()));
    out.write(reinterpret_cast<const char*>(qk.data()), static_cast<std::streamsize>(qk.size() * 2u));
    out.write(reinterpret_cast<const char*>(qn.data()), static_cast<std::streamsize>(qn.size() * 2u));
    out.write(reinterpret_cast<const char*>(kn.data()), static_cast<std::streamsize>(kn.size() * 2u));
    CHECK(out.good());
  }

  auto sidecar = ingine::QsaSidecar::load(p, kHidden);
  CHECK(sidecar->metadata().skip_pre_pool_k_norm == true);
  auto gpu_sc = ingine::QsaSidecarGpu::create(sidecar);
  const auto& lw = sidecar->layers().front();
  const auto& dp = gpu_sc->layer_at_slot(0);
  CHECK(dp.skip_pre_pool_k_norm == true);

  auto check_seq = [&](int seq_len, int top_k) -> std::pair<float, float> {
    std::normal_distribution<float> hdist(0.0f, 1.0f);
    std::vector<float> hidden(static_cast<std::size_t>(seq_len) * kHidden);
    for (float& x : hidden) x = hdist(rng);
    // Amplify token 0 of block 0 so Delta-2 pre-pool vs post-pool norm difference is strongly exercised!
    for (int d = 0; d < kHidden; ++d) hidden[static_cast<std::size_t>(d)] *= 6.0f;

    float* d_hidden = nullptr;
    CUDA_OK(cudaMalloc(&d_hidden, hidden.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_hidden, hidden.data(), hidden.size() * sizeof(float), cudaMemcpyHostToDevice));

    ingine::QsaLayerStateGpu state(seq_len + 16, kIdxHeads, kIdxDim, kBlockSize);
    int pos = 0;
    const int prefill_n = seq_len - 1;
    while (pos < prefill_n) {
      const int m = std::min(67, prefill_n - pos);
      ingine::qsa_cuda_ingest_prefill_chunk(dp, state, d_hidden + static_cast<std::size_t>(pos) * kHidden, m, pos,
                                            kRopeTheta);
      pos += m;
    }
    ingine::qsa_cuda_decode_step_select(dp, state, d_hidden + static_cast<std::size_t>(seq_len - 1) * kHidden,
                                        seq_len - 1, kRopeTheta, top_k, 0, 0);
    CUDA_OK(cudaDeviceSynchronize());

    const int n_complete = seq_len / kBlockSize;
    std::vector<float> cpu_k_blocks(static_cast<std::size_t>(n_complete) * kIdxDim);
    std::vector<float> blk_tmp(static_cast<std::size_t>(kBlockSize) * kIdxDim);
    for (int b = 0; b < n_complete; ++b) {
      for (int o = 0; o < kBlockSize; ++o) {
        lw.project_k_cpu(hidden.data() + static_cast<std::size_t>(b * kBlockSize + o) * kHidden,
                         blk_tmp.data() + static_cast<std::size_t>(o) * kIdxDim);
      }
      lw.pool_k_block_cpu(blk_tmp.data(), kBlockSize, static_cast<std::int64_t>(b) * kBlockSize, kRopeTheta,
                          cpu_k_blocks.data() + static_cast<std::size_t>(b) * kIdxDim);
    }
    std::vector<float> cpu_q(static_cast<std::size_t>(kIdxHeads) * kIdxDim);
    lw.project_q_cpu(hidden.data() + static_cast<std::size_t>(seq_len - 1) * kHidden, seq_len - 1, kRopeTheta,
                     cpu_q.data());
    std::vector<float> cpu_scores(static_cast<std::size_t>(n_complete));
    lw.score_blocks_cpu(cpu_q.data(), cpu_k_blocks.data(), n_complete, cpu_scores.data());
    const auto cpu_sel = ingine::select_qsa_pages_cpu(cpu_scores.data(), n_complete, kBlockSize, seq_len, top_k, 0, 0);

    std::vector<float> gpu_k_blocks(cpu_k_blocks.size());
    CUDA_OK(cudaMemcpy(gpu_k_blocks.data(), state.k_blocks_rot_dev(), gpu_k_blocks.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
    float max_k_err = 0.0f;
    for (std::size_t i = 0; i < cpu_k_blocks.size(); ++i) {
      max_k_err = std::max(max_k_err, std::fabs(cpu_k_blocks[i] - gpu_k_blocks[i]));
    }
    CHECK(max_k_err < 1e-4f);

    std::vector<float> gpu_scores(static_cast<std::size_t>(n_complete));
    CUDA_OK(cudaMemcpy(gpu_scores.data(), state.block_scores_dev(), gpu_scores.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
    float max_s_err = 0.0f;
    for (int b = 0; b < n_complete; ++b) {
      max_s_err = std::max(max_s_err, std::fabs(cpu_scores[static_cast<std::size_t>(b)] -
                                                gpu_scores[static_cast<std::size_t>(b)]));
    }
    CHECK(max_s_err < 1e-4f);

    std::int32_t gpu_cnt = 0;
    CUDA_OK(cudaMemcpy(&gpu_cnt, state.selected_count_dev(), sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    CHECK(gpu_cnt == static_cast<std::int32_t>(cpu_sel.block_ids.size()));
    std::vector<std::int32_t> gpu_sel(static_cast<std::size_t>(gpu_cnt));
    CUDA_OK(cudaMemcpy(gpu_sel.data(), state.selected_blocks_dev(), gpu_sel.size() * sizeof(std::int32_t),
                       cudaMemcpyDeviceToHost));
    CHECK(gpu_sel == cpu_sel.block_ids);

    // Confirm non-commutativity on GPU too: toggling skip_pre_pool_k_norm=false changes block 0 score!
    auto dp_double = dp;
    dp_double.skip_pre_pool_k_norm = false;
    dp_double.k_norm = dp.k_block_norm;
    ingine::QsaLayerStateGpu st_dbl(seq_len + 16, kIdxHeads, kIdxDim, kBlockSize);
    ingine::qsa_cuda_ingest_prefill_chunk(dp_double, st_dbl, d_hidden, prefill_n, 0, kRopeTheta);
    ingine::qsa_cuda_decode_step_select(dp_double, st_dbl, d_hidden + static_cast<std::size_t>(seq_len - 1) * kHidden,
                                        seq_len - 1, kRopeTheta, top_k, 0, 0);
    CUDA_OK(cudaDeviceSynchronize());
    float sc0_dbl = 0.0f;
    CUDA_OK(cudaMemcpy(&sc0_dbl, st_dbl.block_scores_dev(), sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(std::fabs(sc0_dbl - gpu_scores[0]) > 1e-3f);

    CUDA_OK(cudaFree(d_hidden));
    return {max_k_err, max_s_err};
  };

  const auto [k_err_div, s_err_div] = check_seq(512, 128);   // divisible by 4 -> exact 32 blocks (128 tokens)
  const auto [k_err_tail, s_err_tail] = check_seq(515, 128); // tail=3 -> 32 complete + partial block 128 (131 tokens)

  // 64-CTA radix selector with sink=0, local=0 at 32,771 tokens (8,192 complete blocks + tail=3).
  {
    constexpr int kBigCtx = 32771;
    constexpr int kBigBlocks = kBigCtx / kBlockSize;
    std::normal_distribution<float> hdist(0.0f, 1.0f);
    std::vector<float> h_q(kHidden);
    for (float& x : h_q) x = hdist(rng);
    std::vector<float> h_kb(static_cast<std::size_t>(kBigBlocks) * kIdxDim);
    for (int b = 0; b < kBigBlocks; ++b) {
      const int src = (b % 11 == 0) ? 0 : (b % 64);
      for (int d = 0; d < kIdxDim; ++d) {
        h_kb[static_cast<std::size_t>(b) * kIdxDim + d] = std::sin(static_cast<float>(src * 13 + d) * 0.07f);
      }
    }
    float* d_q = nullptr;
    CUDA_OK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    ingine::QsaLayerStateGpu big_st(kBigCtx + 16, kIdxHeads, kIdxDim, kBlockSize);
    CUDA_OK(cudaMemcpy(big_st.k_blocks_rot_dev(), h_kb.data(), h_kb.size() * sizeof(float), cudaMemcpyHostToDevice));
    big_st.set_valid_tokens(kBigCtx - 1);
    ingine::qsa_cuda_decode_step_select(dp, big_st, d_q, kBigCtx - 1, kRopeTheta, 2048, 0, 0);
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> big_scores(static_cast<std::size_t>(kBigBlocks));
    CUDA_OK(cudaMemcpy(big_scores.data(), big_st.block_scores_dev(), big_scores.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
    const auto big_cpu = ingine::select_qsa_pages_cpu(big_scores.data(), kBigBlocks, kBlockSize, kBigCtx, 2048, 0, 0);
    std::int32_t big_cnt = 0;
    CUDA_OK(cudaMemcpy(&big_cnt, big_st.selected_count_dev(), sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    CHECK(big_cnt == static_cast<std::int32_t>(big_cpu.block_ids.size()));
    std::vector<std::int32_t> big_gpu(static_cast<std::size_t>(big_cnt));
    CUDA_OK(cudaMemcpy(big_gpu.data(), big_st.selected_blocks_dev(), big_gpu.size() * sizeof(std::int32_t),
                       cudaMemcpyDeviceToHost));
    CHECK(big_gpu == big_cpu.block_ids);
    CUDA_OK(cudaFree(d_q));
  }

  return {
      {"div4_k_blocks_max_abs_err", k_err_div},
      {"div4_scores_max_abs_err", s_err_div},
      {"tail3_k_blocks_max_abs_err", k_err_tail},
      {"tail3_scores_max_abs_err", s_err_tail},
      {"sink0_local0_32k_radix_bit_exact", true},
      {"delta2_non_commutativity_gpu_proven", true},
  };
}

// Standalone cross-parity oracle dump for comparing C++/CUDA QsaSidecar against PyTorch qwen4_qsa_hook_1200.py
// on synthetic or real Qwen4-35B-A3B-FP8 checkpoints.
nlohmann::json run_qwen4_parity_dump(const fs::path& req_json_path) {
  std::ifstream in(req_json_path);
  CHECK(in.good());
  const nlohmann::json req = nlohmann::json::parse(in);

  const fs::path src_path = req.at("checkpoint_path").get<std::string>();
  const int layer_index = req.at("layer_index").get<int>();
  const fs::path hidden_bin = req.at("hidden_f32_bin").get<std::string>();
  const int seq_len = req.at("seq_len").get<int>();
  const int hidden_size = req.at("hidden_size").get<int>();
  const float rope_theta = req.value("rope_theta", 10000000.0f);
  const int sink_tokens = req.value("sink_tokens", 0);
  const int local_tokens = req.value("local_tokens", 0);
  const std::vector<int> budgets = req.at("budgets").get<std::vector<int>>();

  std::vector<float> hidden(static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(hidden_size));
  {
    std::ifstream bf(hidden_bin, std::ios::binary);
    CHECK(bf.good());
    bf.read(reinterpret_cast<char*>(hidden.data()), static_cast<std::streamsize>(hidden.size() * sizeof(float)));
    CHECK(bf.gcount() == static_cast<std::streamsize>(hidden.size() * sizeof(float)));
  }

  auto sidecar = fs::is_directory(src_path) ? ingine::QsaSidecar::load_from_checkpoint_dir(src_path, hidden_size)
                                            : ingine::QsaSidecar::load(src_path, hidden_size);
  const auto* lw = sidecar->find_layer(layer_index);
  CHECK(lw != nullptr);

  auto gpu_sc = ingine::QsaSidecarGpu::create(sidecar);
  const auto* dp = gpu_sc->find_layer(layer_index);
  CHECK(dp != nullptr);

  const int bs = lw->block_size;
  const int n_complete = seq_len / bs;

  // CPU path.
  std::vector<float> cpu_k_blocks(static_cast<std::size_t>(n_complete) * static_cast<std::size_t>(lw->head_dim));
  std::vector<float> blk_tmp(static_cast<std::size_t>(bs) * static_cast<std::size_t>(lw->head_dim));
  for (int b = 0; b < n_complete; ++b) {
    for (int o = 0; o < bs; ++o) {
      lw->project_k_cpu(hidden.data() + static_cast<std::size_t>(b * bs + o) * static_cast<std::size_t>(hidden_size),
                        blk_tmp.data() + static_cast<std::size_t>(o) * static_cast<std::size_t>(lw->head_dim));
    }
    lw->pool_k_block_cpu(blk_tmp.data(), bs, static_cast<std::int64_t>(b) * bs, rope_theta,
                         cpu_k_blocks.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(lw->head_dim));
  }
  std::vector<float> cpu_q(static_cast<std::size_t>(lw->num_heads) * static_cast<std::size_t>(lw->head_dim));
  lw->project_q_cpu(hidden.data() + static_cast<std::size_t>(seq_len - 1) * static_cast<std::size_t>(hidden_size),
                    seq_len - 1, rope_theta, cpu_q.data());
  std::vector<float> cpu_scores(static_cast<std::size_t>(n_complete));
  lw->score_blocks_cpu(cpu_q.data(), cpu_k_blocks.data(), n_complete, cpu_scores.data());

  // GPU path: ingest [0 .. seq_len - 2] once, then evaluate each requested budget on seq_len - 1.
  float* d_hidden = nullptr;
  CUDA_OK(cudaMalloc(&d_hidden, hidden.size() * sizeof(float)));
  CUDA_OK(cudaMemcpy(d_hidden, hidden.data(), hidden.size() * sizeof(float), cudaMemcpyHostToDevice));

  ingine::QsaLayerStateGpu state(seq_len + 16, lw->num_heads, lw->head_dim, bs);
  const int prefill_n = seq_len - 1;
  for (int pos = 0; pos < prefill_n; pos += 128) {
    const int m = std::min(128, prefill_n - pos);
    ingine::qsa_cuda_ingest_prefill_chunk(*dp, state, d_hidden + static_cast<std::size_t>(pos) * hidden_size, m, pos,
                                          rope_theta);
  }
  CUDA_OK(cudaDeviceSynchronize());
  const std::vector<float> saved_tail = state.save_tail_to_host();

  std::vector<float> gpu_scores(static_cast<std::size_t>(n_complete));
  float max_cpu_gpu_err = 0.0f;
  nlohmann::json per_budget = nlohmann::json::object();
  for (std::size_t bi = 0; bi < budgets.size(); ++bi) {
    const int k = budgets[bi];
    if (bi > 0) state.truncate(prefill_n, saved_tail);
    ingine::qsa_cuda_decode_step_select(*dp, state, d_hidden + static_cast<std::size_t>(seq_len - 1) * hidden_size,
                                        seq_len - 1, rope_theta, k, sink_tokens, local_tokens);
    CUDA_OK(cudaDeviceSynchronize());
    if (bi == 0) {
      CUDA_OK(cudaMemcpy(gpu_scores.data(), state.block_scores_dev(), gpu_scores.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
      for (int b = 0; b < n_complete; ++b) {
        max_cpu_gpu_err = std::max(max_cpu_gpu_err, std::fabs(cpu_scores[static_cast<std::size_t>(b)] -
                                                              gpu_scores[static_cast<std::size_t>(b)]));
      }
    }
    const auto cpu_sel = ingine::select_qsa_pages_cpu(cpu_scores.data(), n_complete, bs, seq_len, k, sink_tokens,
                                                      local_tokens);
    const auto cpu_on_gpu_sel = ingine::select_qsa_pages_cpu(gpu_scores.data(), n_complete, bs, seq_len, k, sink_tokens,
                                                             local_tokens);
    std::int32_t gpu_cnt = 0;
    CUDA_OK(cudaMemcpy(&gpu_cnt, state.selected_count_dev(), sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    std::vector<std::int32_t> gpu_sel(static_cast<std::size_t>(gpu_cnt));
    CUDA_OK(cudaMemcpy(gpu_sel.data(), state.selected_blocks_dev(), gpu_sel.size() * sizeof(std::int32_t),
                       cudaMemcpyDeviceToHost));
    per_budget[std::to_string(k)] = {
        {"cpu_selected_blocks", cpu_sel.block_ids},
        {"gpu_selected_blocks", gpu_sel},
        {"cpu_gpu_bit_exact", gpu_sel == cpu_sel.block_ids},
        {"gpu_selector_exact_on_gpu_scores", gpu_sel == cpu_on_gpu_sel.block_ids},
        {"attended_tokens", cpu_sel.attended_tokens},
        {"dense_fallback", cpu_sel.dense_fallback},
        {"kv_read_fraction", cpu_sel.kv_read_fraction()},
    };
  }
  CUDA_OK(cudaFree(d_hidden));

  return {
      {"schema_variant", sidecar->metadata().schema_variant},
      {"layer_index", layer_index},
      {"layer_indices", sidecar->layer_indices()},
      {"hidden_size", sidecar->metadata().hidden_size},
      {"num_heads", lw->num_heads},
      {"head_dim", lw->head_dim},
      {"rope_dim", lw->rope_dim},
      {"block_size", bs},
      {"skip_pre_pool_k_norm", lw->skip_pre_pool_k_norm},
      {"seq_len", seq_len},
      {"n_complete_blocks", n_complete},
      {"sink_tokens", sink_tokens},
      {"local_tokens", local_tokens},
      {"cpu_scores", cpu_scores},
      {"gpu_scores", gpu_scores},
      {"cpu_gpu_max_abs_err", max_cpu_gpu_err},
      {"per_budget", per_budget},
  };
}

}  // namespace

int main(int argc, char** argv) {
  std::string e2e_model;
  std::string e2e_sidecar;
  std::string json_out;
  std::string qwen4_parity_req;
  std::vector<int> e2e_ctxs = {32768};
  int e2e_decode_tokens = 32;
  std::vector<int> e2e_top_ks = {2048};
  bool skip_unit = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--e2e-model" && i + 1 < argc) {
      e2e_model = argv[++i];
    } else if (a == "--e2e-sidecar" && i + 1 < argc) {
      e2e_sidecar = argv[++i];
    } else if (a == "--qwen4-parity-dump" && i + 1 < argc) {
      qwen4_parity_req = argv[++i];
      skip_unit = true;
    } else if (a == "--e2e-ctxs" && i + 1 < argc) {
      e2e_ctxs.clear();
      std::stringstream ss(argv[++i]);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) e2e_ctxs.push_back(std::stoi(tok));
      }
    } else if (a == "--e2e-decode-tokens" && i + 1 < argc) {
      e2e_decode_tokens = std::stoi(argv[++i]);
    } else if ((a == "--e2e-top-k" || a == "--e2e-top-ks") && i + 1 < argc) {
      e2e_top_ks.clear();
      std::stringstream ss(argv[++i]);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) e2e_top_ks.push_back(std::stoi(tok));
      }
    } else if (a == "--e2e-skip-unit") {
      skip_unit = true;
    } else if (a == "--json-out" && i + 1 < argc) {
      json_out = argv[++i];
    }
  }

  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::cerr << "No CUDA device available\n";
    return 77;
  }
  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, 0));

  const fs::path tmp_dir = fs::temp_directory_path() / "ingine_test_qsa_sidecar_gpu";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir);

  nlohmann::json result = {
      {"gpu_name", std::string(prop.name)},
      {"sm_major", prop.major},
      {"sm_minor", prop.minor},
  };
  if (!skip_unit) {
    result["indexer_parity"] = test_indexer_and_selection_gpu_parity(tmp_dir);
    result["qwen4_native_3deltas_parity"] = test_qwen4_native_3deltas_gpu_parity(tmp_dir);
    result["indexed_decode_attn_parity"] = test_indexed_decode_attn_parity_and_nan_skip();
    result["single_layer_decode_microbench"] = bench_single_layer_decode_32k_128k(tmp_dir);
  }
  if (!qwen4_parity_req.empty()) {
    result["qwen4_parity_dump"] = run_qwen4_parity_dump(qwen4_parity_req);
  }

  if (!e2e_model.empty() && !e2e_sidecar.empty()) {
    result["live_e2e"] = run_live_model_e2e(e2e_model, e2e_sidecar, e2e_ctxs, e2e_decode_tokens, e2e_top_ks);
  }

  fs::remove_all(tmp_dir, ec);

  if (!json_out.empty()) {
    std::ofstream jf(json_out, std::ios::trunc);
    CHECK(jf.good());
    jf << result.dump(2) << "\n";
  }
  std::cout << result.dump(2) << "\n";
  std::cout << "test_qsa_sidecar_gpu: ALL GPU SUITES PASS\n";
  return 0;
}
