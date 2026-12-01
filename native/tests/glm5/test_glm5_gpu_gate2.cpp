#include "common/home_path.h"
#include "glm5/glm5_chat.h"
#include "glm5/glm5_config.h"
#include "glm5/glm5_cuda_ops.h"
#include "glm5/glm5_cuda_quant.h"
#include "glm5/glm5_cuda_runner.h"
#include "glm5/glm5_expert_profile.h"
#include "glm5/glm5_gate1_metrics.h"
#include "glm5/glm5_gate2_metrics.h"
#include "glm5/glm5_gguf.h"
#include "glm5/glm5_quant_cpu.h"
#include "glm5/glm5_ref_cpu.h"
#include "glm5/glm5_runtime_backend.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ingine::glm5;

namespace {

volatile std::sig_atomic_t g_stop_signal = 0;

void handle_stop_signal(int sig) { g_stop_signal = sig; }

void write_f32_file_atomic(const std::filesystem::path& path, const std::vector<float>& data) {
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  const auto tmp = path.string() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open f32 output file: " + tmp);
    if (!data.empty()) {
      out.write(reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size() * sizeof(float)));
    }
    out.flush();
    if (!out) throw std::runtime_error("write failed for f32 output file: " + tmp);
  }
  std::filesystem::rename(tmp, path);
}

void install_signal_handlers() {
  struct sigaction sa {};
  sa.sa_handler = handle_stop_signal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGTERM, &sa, nullptr);
  ::sigaction(SIGINT, &sa, nullptr);
}

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

#define CUDA_OK(expr)                                                                        \
  do {                                                                                       \
    cudaError_t err_ = (expr);                                                               \
    if (err_ != cudaSuccess) {                                                               \
      throw std::runtime_error(std::string(#expr) + " failed: " + cudaGetErrorString(err_)); \
    }                                                                                        \
  } while (0)

struct TempDirGuard {
  std::filesystem::path dir;
  explicit TempDirGuard(std::string_view suffix)
      : dir(std::filesystem::temp_directory_path() /
            ("ingine_" + std::string(suffix) + "_" + std::to_string(static_cast<long>(::getpid())))) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
  }
  ~TempDirGuard() { std::filesystem::remove_all(dir); }
};

void put_u32(std::vector<std::uint8_t>& b, std::uint32_t v) {
  b.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  b.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
  b.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
  b.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

void put_u64(std::vector<std::uint8_t>& b, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}

void put_i32(std::vector<std::uint8_t>& b, std::int32_t v) { put_u32(b, static_cast<std::uint32_t>(v)); }

void put_f32(std::vector<std::uint8_t>& b, float v) {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  put_u32(b, u);
}

void put_str(std::vector<std::uint8_t>& b, std::string_view s) {
  put_u64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}

struct SynKV {
  std::string key;
  std::vector<std::uint8_t> val;
};

struct SynTensor {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::uint32_t type_id = 0;
  std::vector<std::uint8_t> raw;
};

SynKV mk_str(std::string k, std::string_view v) {
  std::vector<std::uint8_t> b;
  put_u32(b, 8);
  put_str(b, v);
  return {std::move(k), std::move(b)};
}
SynKV mk_u32(std::string k, std::uint32_t v) {
  std::vector<std::uint8_t> b;
  put_u32(b, 4);
  put_u32(b, v);
  return {std::move(k), std::move(b)};
}
SynKV mk_f32(std::string k, float v) {
  std::vector<std::uint8_t> b;
  put_u32(b, 6);
  put_f32(b, v);
  return {std::move(k), std::move(b)};
}
SynKV mk_bool(std::string k, bool v) {
  std::vector<std::uint8_t> b;
  put_u32(b, 7);
  b.push_back(v ? 1 : 0);
  return {std::move(k), std::move(b)};
}
SynKV mk_i32_arr(std::string k, const std::vector<std::int32_t>& vs) {
  std::vector<std::uint8_t> b;
  put_u32(b, 9);
  put_u32(b, 5);
  put_u64(b, vs.size());
  for (std::int32_t v : vs) put_i32(b, v);
  return {std::move(k), std::move(b)};
}
SynKV mk_f32_arr(std::string k, const std::vector<float>& vs) {
  std::vector<std::uint8_t> b;
  put_u32(b, 9);
  put_u32(b, 6);
  put_u64(b, vs.size());
  for (float v : vs) put_f32(b, v);
  return {std::move(k), std::move(b)};
}

void write_shard(const std::filesystem::path& path, const std::vector<SynKV>& kvs, const std::vector<SynTensor>& ts) {
  const std::uint64_t align = 32;
  std::vector<std::uint8_t> hdr;
  put_u32(hdr, 0x46554747u);
  put_u32(hdr, 3);
  put_u64(hdr, ts.size());
  put_u64(hdr, kvs.size());
  for (const auto& kv : kvs) {
    put_str(hdr, kv.key);
    hdr.insert(hdr.end(), kv.val.begin(), kv.val.end());
  }
  std::uint64_t data_off = 0;
  std::vector<std::uint64_t> offs(ts.size());
  for (std::size_t i = 0; i < ts.size(); ++i) {
    while ((data_off % align) != 0) ++data_off;
    offs[i] = data_off;
    put_str(hdr, ts[i].name);
    put_u32(hdr, static_cast<std::uint32_t>(ts[i].dims.size()));
    for (std::uint64_t d : ts[i].dims) put_u64(hdr, d);
    put_u32(hdr, ts[i].type_id);
    put_u64(hdr, data_off);
    data_off += ts[i].raw.size();
  }
  while ((hdr.size() % align) != 0) hdr.push_back(0);
  const std::uint64_t hdr_size = hdr.size();
  std::vector<std::uint8_t> buf = std::move(hdr);
  buf.resize(static_cast<std::size_t>(hdr_size + data_off), 0);
  for (std::size_t i = 0; i < ts.size(); ++i) {
    if (!ts[i].raw.empty()) std::memcpy(buf.data() + hdr_size + offs[i], ts[i].raw.data(), ts[i].raw.size());
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  out.flush();
  if (!out) throw std::runtime_error("failed writing synthetic shard");
}

std::vector<std::uint8_t> make_valid_random_blocks(std::uint32_t type_id, std::uint64_t numel, std::mt19937& rng) {
  const std::size_t qk = glm5_quant_block_elems(type_id);
  const std::size_t qb = glm5_quant_block_bytes(type_id);
  const std::size_t nb = static_cast<std::size_t>(numel / qk);
  std::vector<std::uint8_t> raw(nb * qb);
  for (std::uint8_t& b : raw) b = static_cast<std::uint8_t>(rng() & 0xFFu);

  const std::uint16_t small_scales[4] = {0x2400u, 0x2600u, 0x2800u, 0xA400u};  // +/- tiny finite FP16 (~0.004..0.015)
  for (std::size_t i = 0; i < nb; ++i) {
    std::uint8_t* blk = raw.data() + i * qb;
    const std::uint16_t sc = small_scales[(i + rng()) % 4];
    auto put16 = [&](std::size_t off, std::uint16_t v) {
      blk[off] = static_cast<std::uint8_t>(v & 0xFFu);
      blk[off + 1] = static_cast<std::uint8_t>(v >> 8);
    };
    if (type_id == 0u) {
      float f = static_cast<float>((static_cast<int>(rng() % 21) - 10)) * 0.01f;
      std::memcpy(blk, &f, 4);
    } else if (type_id == 1u) {
      put16(0, sc);
    } else if (type_id == 30u) {
      float f = static_cast<float>((static_cast<int>(rng() % 21) - 10)) * 0.01f;
      put16(0, glm5_f32_to_bf16(f));
    } else if (type_id == 39u) {
      blk[0] = static_cast<std::uint8_t>(118 + (rng() % 6));
    } else if (type_id == 29u) {
      for (int k = 0; k < 4; ++k) blk[48 + 2 * k + 1] = static_cast<std::uint8_t>((blk[48 + 2 * k + 1] & 0xF0u) | 0x2Cu);
      blk[55] = static_cast<std::uint8_t>((blk[55] & 0x0Fu) | 0x20u);
    } else if (type_id == 10u) {
      put16(80, sc);
      put16(82, 0x2000u);
    } else if (type_id == 11u) {
      put16(108, sc);
    } else if (type_id == 14u) {
      put16(208, sc);
    } else {
      put16(0, sc);
      if (type_id == 3u || type_id == 7u || type_id == 12u || type_id == 13u) put16(2, 0x2000u);
    }
  }
  return raw;
}

std::vector<std::uint8_t> make_f32_vec(std::uint64_t n, float val, float step = 0.0f) {
  std::vector<std::uint8_t> b(static_cast<std::size_t>(n) * 4);
  for (std::uint64_t i = 0; i < n; ++i) {
    const float v = val + step * static_cast<float>(i % 13);
    std::memcpy(b.data() + i * 4, &v, 4);
  }
  return b;
}

void build_synthetic_two_shard_model(const std::filesystem::path& dir, std::uint64_t& out_total_exp_bytes,
                                     std::filesystem::path& out_entry) {
  // Block-aligned 256-dim, 4-layer (2 KDA + 2 DSA, 1 dense + 3 MoE, 8 experts, 2 active), 2 shards!
  const int H = 256;
  const int V = 256;
  const int n_layers = 4;
  const int n_head = 4;
  const int dk = 64;  // n_head * dk == 256 == d_inner
  const int d_inner = n_head * dk;
  const int d_conv = 4;
  const int q_lora = 256;
  const int kv_lora = 256;
  const int mla_k = 256;
  const int mla_v = 256;
  const int idx_h = 2;
  const int idx_d = 256;
  const int kpool = 2;
  const int n_ff = 256;
  const int ff_exp = 256;
  const int n_expert = 8;

  std::vector<SynKV> base_kvs = {
      mk_str("general.architecture", "glm5-next"),
      mk_str("general.name", "glm5-synth-quant"),
      mk_u32("general.alignment", 32),
      mk_u32("glm5-next.embedding_length", H),
      mk_u32("glm5-next.block_count", n_layers),
      mk_u32("glm5-next.vocab_size", V),
      mk_u32("glm5-next.context_length", 1024),
      mk_u32("glm5-next.attention.head_count", n_head),
      mk_i32_arr("glm5-next.attention.head_count_kv", {0, 4, 0, 4}),
      mk_u32("glm5-next.attention.key_length_mla", mla_k),
      mk_u32("glm5-next.attention.value_length_mla", mla_v),
      mk_u32("glm5-next.attention.q_lora_rank", q_lora),
      mk_u32("glm5-next.attention.kv_lora_rank", kv_lora),
      mk_u32("glm5-next.rope.dimension_count", 0),
      mk_u32("glm5-next.ssm.conv_kernel", d_conv),
      mk_u32("glm5-next.kda.head_dim", dk),
      mk_f32("glm5-next.kda.gate_lower_bound", -5.0f),
      mk_u32("glm5-next.expert_count", n_expert),
      mk_u32("glm5-next.expert_used_count", 2),
      mk_u32("glm5-next.expert_shared_count", 1),
      mk_u32("glm5-next.leading_dense_block_count", 1),
      mk_u32("glm5-next.feed_forward_length", n_ff),
      mk_i32_arr("glm5-next.expert_feed_forward_length", {ff_exp, ff_exp, ff_exp, ff_exp}),
      mk_f32("glm5-next.expert_weights_scale", 2.5f),
      mk_bool("glm5-next.expert_weights_norm", true),
      mk_u32("glm5-next.expert_gating_func", 2),
      mk_u32("glm5-next.attention.indexer.head_count", idx_h),
      mk_u32("glm5-next.attention.indexer.key_length", idx_d),
      mk_u32("glm5-next.attention.indexer.top_k", 8),
      mk_u32("glm5-next.attention.indexer.kpool", kpool),
      mk_bool("glm5-next.attention.indexer.kpool_select_tail", true),
      mk_i32_arr("glm5-next.attention.indexer.types", {1, 1, 1, 1}),
      mk_u32("glm5-next.hyper_connection.count", 4),
      mk_u32("glm5-next.hyper_connection.sinkhorn_iterations", 4),
      mk_f32("glm5-next.hyper_connection.epsilon", 1e-6f),
      mk_f32_arr("glm5-next.swiglu_clamp_exp", {10.0f, 10.0f, 10.0f, 10.0f}),
      mk_f32_arr("glm5-next.swiglu_clamp_shexp", {10.0f, 10.0f, 10.0f, 10.0f}),
  };

  std::mt19937 rng(20261125);
  std::vector<SynTensor> shard0;
  std::vector<SynTensor> shard1;
  out_total_exp_bytes = 0;

  auto numel_of = [](const std::vector<std::uint64_t>& d) {
    std::uint64_t p = 1;
    for (auto x : d) p *= x;
    return p;
  };
  auto push_quant = [&](std::vector<SynTensor>& dst, std::string name, std::vector<std::uint64_t> dims,
                        std::uint32_t tid) {
    const std::uint64_t n = numel_of(dims);
    auto raw = make_valid_random_blocks(tid, n, rng);
    dst.push_back({std::move(name), std::move(dims), tid, std::move(raw)});
  };
  auto push_f32 = [&](std::vector<SynTensor>& dst, std::string name, std::vector<std::uint64_t> dims, float v,
                      float step = 0.0f) {
    dst.push_back({std::move(name), dims, 0u, make_f32_vec(numel_of(dims), v, step)});
  };

  push_quant(shard0, "token_embd.weight", {H, V}, static_cast<std::uint32_t>(GgmlType::Q6_K));
  push_f32(shard1, "output_norm.weight", {H}, 1.0f);
  push_quant(shard1, "output.weight", {H, V}, static_cast<std::uint32_t>(GgmlType::Q6_K));

  for (int il = 0; il < n_layers; ++il) {
    auto& s = (il < 2) ? shard0 : shard1;
    const std::string p = "blk." + std::to_string(il) + ".";
    push_f32(s, p + "attn_norm.weight", {H}, 1.0f);
    push_f32(s, p + "ffn_norm.weight", {H}, 1.0f);
    push_quant(s, p + "hc_attn_fn.weight", {4 * H, 24}, static_cast<std::uint32_t>(GgmlType::Q8_0));
    push_f32(s, p + "hc_attn_base.weight", {24}, 0.02f, 0.003f);
    push_f32(s, p + "hc_attn_scale.weight", {3}, 0.01f);
    push_quant(s, p + "hc_ffn_fn.weight", {4 * H, 24}, static_cast<std::uint32_t>(GgmlType::Q8_0));
    push_f32(s, p + "hc_ffn_base.weight", {24}, 0.02f, 0.002f);
    push_f32(s, p + "hc_ffn_scale.weight", {3}, 0.01f);

    if (il == 0 || il == 2) {
      push_quant(s, p + "attn_q.weight", {H, d_inner}, static_cast<std::uint32_t>(GgmlType::Q4_K));
      push_quant(s, p + "attn_k.weight", {H, d_inner}, static_cast<std::uint32_t>(GgmlType::Q4_K));
      push_quant(s, p + "attn_v.weight", {H, d_inner}, static_cast<std::uint32_t>(GgmlType::Q4_K));
      push_f32(s, p + "ssm_conv1d_q.weight", {d_conv, 1, d_inner}, 0.1f, 0.01f);
      push_f32(s, p + "ssm_conv1d_k.weight", {d_conv, 1, d_inner}, 0.1f, 0.01f);
      push_f32(s, p + "ssm_conv1d_v.weight", {d_conv, 1, d_inner}, 0.1f, 0.01f);
      push_quant(s, p + "ssm_f_a.weight", {H, dk}, static_cast<std::uint32_t>(GgmlType::Q8_0));
      push_f32(s, p + "ssm_f_b.weight", {dk, d_inner}, 0.01f, 0.001f);
      push_f32(s, p + "ssm_dt.bias", {d_inner}, 0.05f);
      push_f32(s, p + "ssm_a", {n_head}, 0.1f);
      push_quant(s, p + "ssm_beta.weight", {H, n_head}, static_cast<std::uint32_t>(GgmlType::Q8_0));
      push_quant(s, p + "ssm_g_a.weight", {H, dk}, static_cast<std::uint32_t>(GgmlType::Q8_0));
      push_f32(s, p + "ssm_g_b.weight", {dk, d_inner}, 0.01f, 0.001f);
      push_f32(s, p + "ssm_norm.weight", {dk}, 1.0f);
      push_quant(s, p + "attn_output.weight", {d_inner, H}, static_cast<std::uint32_t>(GgmlType::Q4_K));
    } else {
      push_f32(s, p + "attn_q_a_norm.weight", {q_lora}, 1.0f);
      push_f32(s, p + "attn_kv_a_norm.weight", {kv_lora}, 1.0f);
      push_quant(s, p + "attn_q_a.weight", {H, q_lora}, static_cast<std::uint32_t>(GgmlType::Q4_K));
      push_quant(s, p + "attn_q_b.weight", {q_lora, n_head * mla_k}, static_cast<std::uint32_t>(GgmlType::Q4_K));
      push_quant(s, p + "attn_kv_a_mqa.weight", {H, kv_lora}, static_cast<std::uint32_t>(GgmlType::Q4_K));
      push_quant(s, p + "attn_k_b.weight", {mla_k, kv_lora, n_head}, static_cast<std::uint32_t>(GgmlType::Q6_K));
      push_quant(s, p + "attn_v_b.weight", {kv_lora, mla_v, n_head}, static_cast<std::uint32_t>(GgmlType::Q6_K));
      push_quant(s, p + "attn_output.weight", {n_head * mla_v, H}, static_cast<std::uint32_t>(GgmlType::Q4_K));
      push_f32(s, p + "indexer.k_norm.weight", {idx_d}, 1.0f);
      push_f32(s, p + "indexer.k_norm.bias", {idx_d}, 0.0f);
      push_quant(s, p + "indexer.proj.weight", {H, idx_h}, static_cast<std::uint32_t>(GgmlType::Q8_0));
      push_quant(s, p + "indexer.attn_k.weight", {H, idx_d}, static_cast<std::uint32_t>(GgmlType::Q8_0));
      push_quant(s, p + "indexer.attn_q_b.weight", {q_lora, idx_h * idx_d}, static_cast<std::uint32_t>(GgmlType::Q8_0));
      push_quant(s, p + "indexer_compressor_gate.weight", {H, idx_d}, static_cast<std::uint32_t>(GgmlType::Q8_0));
      push_f32(s, p + "indexer_compressor_ape.weight", {idx_d, kpool}, 0.05f);
    }

    if (il == 0) {
      push_quant(s, p + "ffn_gate.weight", {H, n_ff}, static_cast<std::uint32_t>(GgmlType::Q6_K));
      push_quant(s, p + "ffn_up.weight", {H, n_ff}, static_cast<std::uint32_t>(GgmlType::Q6_K));
      push_quant(s, p + "ffn_down.weight", {n_ff, H}, static_cast<std::uint32_t>(GgmlType::Q6_K));
    } else {
      push_f32(s, p + "ffn_gate_inp.weight", {H, n_expert}, 0.02f, 0.01f);
      push_f32(s, p + "exp_probs_b.bias", {n_expert}, 0.01f, 0.002f);
      const std::uint32_t exp_t =
          (il == 1) ? static_cast<std::uint32_t>(GgmlType::IQ2_XXS) : static_cast<std::uint32_t>(GgmlType::IQ1_S);
      // Deliberately put gate/up on shard0 for layer 1 and down on shard1 to test cross-shard expert bundles!
      auto& s_gate = (il == 1) ? shard0 : s;
      auto& s_down = shard1;
      push_quant(s_gate, p + "ffn_gate_exps.weight", {H, ff_exp, n_expert}, exp_t);
      push_quant(s_gate, p + "ffn_up_exps.weight", {H, ff_exp, n_expert}, exp_t);
      push_quant(s_down, p + "ffn_down_exps.weight", {ff_exp, H, n_expert}, exp_t);
      out_total_exp_bytes += s_gate[s_gate.size() - 2].raw.size() + s_gate.back().raw.size() + s_down.back().raw.size();
      push_quant(s, p + "ffn_gate_shexp.weight", {H, ff_exp}, static_cast<std::uint32_t>(GgmlType::Q4_K));
      push_quant(s, p + "ffn_up_shexp.weight", {H, ff_exp}, static_cast<std::uint32_t>(GgmlType::Q4_K));
      push_quant(s, p + "ffn_down_shexp.weight", {ff_exp, H}, static_cast<std::uint32_t>(GgmlType::Q4_K));
    }
  }

  std::uint64_t total_t = static_cast<std::uint64_t>(shard0.size() + shard1.size());
  auto kvs0 = base_kvs;
  kvs0.push_back(mk_u32("split.no", 0));
  kvs0.push_back(mk_u32("split.count", 2));
  kvs0.push_back(mk_u32("split.tensors.count", static_cast<std::uint32_t>(total_t)));
  auto kvs1 = base_kvs;
  kvs1.push_back(mk_u32("split.no", 1));
  kvs1.push_back(mk_u32("split.count", 2));
  kvs1.push_back(mk_u32("split.tensors.count", static_cast<std::uint32_t>(total_t)));

  const auto p0 = dir / "synth-00001-of-00002.gguf";
  const auto p1 = dir / "synth-00002-of-00002.gguf";
  write_shard(p0, kvs0, shard0);
  write_shard(p1, kvs1, shard1);
  out_entry = p0;
}

Glm5KvFormat parse_kv_mode_arg(std::string_view mode, std::string& out_kv_cache_mode, Glm5IndexerFormat& out_idx_fmt) {
  if (mode == "bf16") {
    out_kv_cache_mode = "kda_f32_dsa_bf16";
    out_idx_fmt = Glm5IndexerFormat::BF16;
    return Glm5KvFormat::BF16;
  }
  if (mode == "fp16") {
    out_kv_cache_mode = "kda_f32_dsa_fp16";
    out_idx_fmt = Glm5IndexerFormat::FP16;
    return Glm5KvFormat::FP16;
  }
  if (mode == "fp8") {
    out_kv_cache_mode = "kda_f32_dsa_fp8_e4m3";
    out_idx_fmt = Glm5IndexerFormat::FP8_E4M3;
    return Glm5KvFormat::FP8_E4M3;
  }
  throw std::invalid_argument("unsupported --kv-mode (use bf16|fp16|fp8)");
}

std::vector<std::int32_t> parse_csv_i32(std::string_view csv) {
  std::vector<std::int32_t> out;
  std::size_t start = 0;
  while (start < csv.size()) {
    const std::size_t comma = csv.find(',', start);
    const std::string tok(csv.substr(start, comma == std::string_view::npos ? csv.size() - start : comma - start));
    if (tok.empty()) {
      throw std::invalid_argument("parse_csv_i32: empty token in --prompt-ids");
    }
    std::size_t idx = 0;
    const int val = std::stoi(tok, &idx, 10);
    if (idx != tok.size()) {
      throw std::invalid_argument("parse_csv_i32: invalid integer '" + tok + "'");
    }
    out.push_back(static_cast<std::int32_t>(val));
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  if (out.empty()) {
    throw std::invalid_argument("parse_csv_i32: --prompt-ids cannot be empty");
  }
  return out;
}

std::string utf8_from_cp(std::int32_t cp) {
  std::string out;
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else {
    out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

std::string byte_to_symbol(int b) {
  static const auto map = [] {
    std::array<int, 256> m{};
    int next = 256;
    for (int i = 0; i < 256; ++i) {
      const bool vis = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
      m[static_cast<std::size_t>(i)] = vis ? i : next++;
    }
    return m;
  }();
  return utf8_from_cp(map[static_cast<std::size_t>(b)]);
}

std::string make_gate2_glm_tokenizer_json() {
  constexpr std::string_view kChatGlm4Regex =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}"
      "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  nlohmann::json vocab = nlohmann::json::object();
  int next_id = 0;
  for (int b = 0; b < 256; ++b) vocab[byte_to_symbol(b)] = next_id++;
  nlohmann::json added = nlohmann::json::array();
  const std::vector<std::pair<std::string, bool>> specials = {
      {"<|endoftext|>", true}, {"[gMASK]", true}, {"<sop>", true}, {"<|system|>", true},
      {"<|user|>", true}, {"<|assistant|>", true}, {"<|observation|>", true},
      {"<think>", false}, {"</think>", false}, {"<tool_call>", false}, {"</tool_call>", false},
      {"<tool_response>", false}, {"</tool_response>", false},
      {"<arg_key>", false}, {"</arg_key>", false}, {"<arg_value>", false}, {"</arg_value>", false},
  };
  for (const auto& [c, sp] : specials) {
    added.push_back({{"id", next_id++}, {"content", c}, {"special", sp}, {"single_word", false},
                     {"lstrip", false}, {"rstrip", false}, {"normalized", false}});
  }
  nlohmann::json root = {
      {"version", "1.0"},
      {"normalizer", nullptr},
      {"pre_tokenizer", {{"type", "Sequence"}, {"pretokenizers", nlohmann::json::array({
          {{"type", "Split"}, {"pattern", {{"Regex", kChatGlm4Regex}}}, {"behavior", "Isolated"}, {"invert", false}},
          {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
      {"added_tokens", added},
      {"model", {{"type", "BPE"}, {"dropout", nullptr}, {"unk_token", nullptr}, {"continuing_subword_prefix", nullptr},
                 {"end_of_word_suffix", nullptr}, {"fuse_unk", false}, {"byte_fallback", false},
                 {"ignore_merges", true}, {"vocab", vocab}, {"merges", nlohmann::json::array()}}},
  };
  return root.dump();
}

std::string read_text_file(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open file: " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

template <typename T>
std::string write_binary_atomic_and_sha256(const std::filesystem::path& path, const std::vector<T>& vec) {
  std::filesystem::create_directories(path.parent_path());
  const std::filesystem::path tmp = path.string() + ".tmp." + std::to_string(static_cast<long>(::getpid()));
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open dump file: " + tmp.string());
    if (!vec.empty()) {
      out.write(reinterpret_cast<const char*>(vec.data()),
                static_cast<std::streamsize>(vec.size() * sizeof(T)));
    }
    out.flush();
    if (!out) throw std::runtime_error("failed writing dump file: " + tmp.string());
  }
  std::filesystem::rename(tmp, path);
  return sha256_to_hex(sha256_file(path));
}

std::vector<Glm5DecodedToolCall> convert_decoded_tools(const std::vector<ingine::text::ToolCall>& src) {
  std::vector<Glm5DecodedToolCall> out;
  out.reserve(src.size());
  for (const auto& tc : src) {
    out.push_back({tc.id, tc.name, tc.arguments});
  }
  return out;
}

void verify_tool_thinking_contract(const std::filesystem::path& template_override, Glm5Phase2Report& report) {
  report.reference.tool_thinking_contract_checked = true;
  report.reference.tool_thinking_contract_passed = false;
  report.reference.tool_thinking_cases_passed = 0;

  std::filesystem::path tmpl_path = template_override;
  if (tmpl_path.empty()) {
    const auto bundled = std::filesystem::path(GLM5_TEST_FIXTURES_DIR) / "glm5_tools_chat_template.jinja";
    const std::filesystem::path maya_tmpl =
        ingine::test::home_path("dev_genius/engines/atlas-v6-refs/project-maya/tools/glm_chat_template.jinja");
    tmpl_path = std::filesystem::is_regular_file(bundled) ? bundled : maya_tmpl;
  }
  check(std::filesystem::is_regular_file(tmpl_path), "GLM-5 standalone tools chat template exists");

  const std::filesystem::path fix_path =
      std::filesystem::path(GLM5_TEST_FIXTURES_DIR) / "glm5_multi_tool_ordered_ref.json";
  check(std::filesystem::is_regular_file(fix_path), "glm5_multi_tool_ordered_ref.json exists");
  if (!std::filesystem::is_regular_file(tmpl_path) || !std::filesystem::is_regular_file(fix_path)) {
    return;
  }

  report.reference.tool_thinking_fixture_sha256 = sha256_to_hex(sha256_file(fix_path));
  const Glm5ChatFormat fmt = Glm5ChatFormat::from_strings(make_gate2_glm_tokenizer_json(), read_text_file(tmpl_path));
  check(fmt.supports_ordered_tool_responses(), "Glm5ChatFormat supports ordered tool responses");

  const nlohmann::ordered_json fix = nlohmann::ordered_json::parse(read_text_file(fix_path));
  int passed_cases = 0;
  nlohmann::ordered_json ordered_case;
  for (const auto& c : fix.at("cases")) {
    const std::string name = c.at("name").get<std::string>();
    if (name == "ordered_3tool_reordered") ordered_case = c;
    ingine::text::ChatOptions opts;
    opts.reasoning_effort = c.at("options").at("reasoning_effort").get<std::string>();
    opts.enable_thinking = c.at("options").at("enable_thinking").get<bool>();
    const ingine::text::RenderedPrompt got = fmt.render(c.at("messages"), c.at("tools"), opts);
    const std::string expected = c.at("expected_text").get<std::string>();
    const bool eq = (got.text == expected);
    check(eq, "tool/thinking fixture byte parity: " + name);
    if (eq) ++passed_cases;
  }

  bool rt_ok = false;
  if (!ordered_case.is_null()) {
    const std::string stream_src =
        "<think>Call all three tools in parallel.</think>\n"
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>"
        "<tool_call>get_time<arg_key>tz</arg_key><arg_value>Asia/Tokyo</arg_value></tool_call>"
        "<tool_call>convert_fx<arg_key>amount</arg_key><arg_value>100</arg_value><arg_key>pair</arg_key><arg_value>USD/JPY</arg_value></tool_call>"
        "<|user|>";
    const auto gen_ids = fmt.tokenizer().encode(stream_src, true);
    int call_idx = 0;
    const ingine::text::Completion comp = fmt.parse(gen_ids, {}, {}, [&] {
      static constexpr const char* kIds[] = {"call_a", "call_b", "call_c"};
      return std::string(kIds[call_idx++ % 3]);
    });
    if (comp.tool_calls.size() == 3 && comp.reasoning_content == "Call all three tools in parallel." &&
        comp.finish_reason && *comp.finish_reason == "tool_calls") {
      nlohmann::ordered_json tc_arr = nlohmann::ordered_json::array();
      for (const auto& tc : comp.tool_calls) {
        tc_arr.push_back({{"id", tc.id}, {"type", "function"}, {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
      }
      const nlohmann::ordered_json rt_msgs = nlohmann::ordered_json::array({
          {{"role", "user"}, {"content", "Check Tokyo weather, time, and FX."}},
          {{"role", "assistant"}, {"content", ""}, {"reasoning_content", comp.reasoning_content}, {"tool_calls", tc_arr}},
          {{"role", "tool"}, {"tool_call_id", "call_c"}, {"content", "{\"jpy\":15000}"}},
          {{"role", "tool"}, {"tool_call_id", "call_a"}, {"content", "{\"temp_c\":18}"}},
          {{"role", "tool"}, {"tool_call_id", "call_b"}, {"content", "{\"time\":\"14:30\"}"}},
      });
      ingine::text::ChatOptions opts;
      opts.reasoning_effort = "high";
      opts.enable_thinking = true;
      const ingine::text::RenderedPrompt rt = fmt.render(rt_msgs, ordered_case.at("tools"), opts);
      rt_ok = (rt.text == ordered_case.at("expected_text").get<std::string>());
    }
    check(rt_ok, "Glm5StreamParser <think> + 3-tool roundtrip byte-identical to fixture");
  }

  report.reference.tool_thinking_cases_passed = passed_cases;
  report.reference.tool_thinking_contract_passed =
      fmt.supports_ordered_tool_responses() && (passed_cases == static_cast<int>(fix.at("cases").size())) && rt_ok;
}

bool is_lower_64_hex_str(std::string_view s) noexcept {
  if (s.size() != 64) return false;
  for (unsigned char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

std::filesystem::path resolve_safe_causal_rel_path(const std::filesystem::path& base_dir, std::string_view rel_str) {
  if (rel_str.empty()) {
    throw std::invalid_argument("--causal-replay-manifest contains empty file path");
  }
  const std::filesystem::path rel(rel_str);
  if (rel.is_absolute()) {
    throw std::invalid_argument("--causal-replay-manifest forbids absolute path: " + std::string(rel_str));
  }
  for (const auto& part : rel) {
    if (part == "..") {
      throw std::invalid_argument("--causal-replay-manifest forbids '..' traversal: " + std::string(rel_str));
    }
  }
  return base_dir / rel;
}

std::vector<std::string> skipped_legacy_suite3_check_names() {
  return {
      "suite3_teacher_forced_eval_logits_and_perplexity",
      "suite3_reference_logit_and_routing_audit",
      "suite3_827_checkpoint_rollback_restore_bitwise_parity",
      "suite3_836_park_weights_vram_free_and_post_park_bitwise_parity",
      "suite3_evict_caches_and_post_evict_bitwise_parity",
      "suite3_827_cache_on_off_full_logits_and_greedy_parity",
      "suite3_cold_generate_throughput_and_64tok_greedy_ref",
      "suite3_tool_thinking_live_parity",
      "suite3_cross_arm_comparison",
      "suite3_diag_dump_and_paired_references",
  };
}

struct VerifiedCausalReplayInputs {
  std::string checkpoint_manifest_sha256;
  std::string ref_label;
  std::string ref_logits_sha256;
  std::string ref_ffn_norm_sha256;
  bool has_ref_nl_logits = false;
  int probes = 0;
  int nl_rows = 0;
  int greedy_prefix_tokens = 65;
  int greedy_decode_tokens = 64;
  double routing_tie_epsilon = 1e-6;
  double routing_tie_margin_max = 1e-4;
  std::vector<std::int32_t> prompt_ids;
  std::vector<float> ref_nl_logits;
  std::vector<std::int32_t> ref_greedy_tokens;
  std::vector<std::int32_t> ref_topk;
  std::vector<float> ref_biased;
  std::vector<float> ref_ffn_norm;
  std::vector<float> ref_rlogits;
  std::vector<float> ref_rweights;
};

VerifiedCausalReplayInputs load_and_verify_causal_replay_inputs(
    const std::filesystem::path& manifest_path, const Glm5Config& cfg,
    std::string_view expected_manifest_sha256, int max_ctx, bool allow_missing_nl_logits) {
  const nlohmann::json cm = nlohmann::json::parse(read_text_file(manifest_path));
  if (!cm.is_object()) {
    throw std::invalid_argument("--causal-replay-manifest must be a JSON object");
  }
  const std::filesystem::path cm_base = manifest_path.parent_path();

  VerifiedCausalReplayInputs out;
  out.checkpoint_manifest_sha256 = cm.value("checkpoint_manifest_sha256", std::string{});
  if (!is_lower_64_hex_str(out.checkpoint_manifest_sha256) ||
      out.checkpoint_manifest_sha256 != expected_manifest_sha256) {
    throw std::invalid_argument("--causal-replay-manifest checkpoint_manifest_sha256 mismatch (got '" +
                                out.checkpoint_manifest_sha256 + "', expected '" +
                                std::string(expected_manifest_sha256) + "')");
  }

  out.probes = cm.at("moe_routing_probes_checked").get<int>();
  const int c_n_moe = cfg.num_moe_layers();
  const int c_ne = cfg.n_expert;
  const int c_ku = cfg.n_expert_used;
  const int c_h = cfg.n_embd;
  if (out.probes <= 0 || c_n_moe <= 0) {
    throw std::invalid_argument("--causal-replay-manifest requires positive moe_routing_probes_checked and MoE layers");
  }
  out.routing_tie_epsilon = cm.value("routing_tie_epsilon", 1e-6);
  out.routing_tie_margin_max = cm.value("routing_tie_margin_max", 1e-4);
  if (!std::isfinite(out.routing_tie_epsilon) || out.routing_tie_epsilon < 0.0 ||
      !std::isfinite(out.routing_tie_margin_max) || out.routing_tie_margin_max < out.routing_tie_epsilon) {
    throw std::invalid_argument("--causal-replay-manifest has invalid routing tie tolerances");
  }
  out.ref_label = cm.value("runtime_id", std::string{"f32_nommvq"});
  const std::size_t c_rows = static_cast<std::size_t>(out.probes) * static_cast<std::size_t>(c_n_moe);

  const auto read_manifest_f32 = [&](const char* fkey, const char* skey, std::size_t count) {
    const std::string want_sha = cm.at(skey).get<std::string>();
    if (!is_lower_64_hex_str(want_sha)) {
      throw std::invalid_argument(std::string("--causal-replay-manifest invalid 64-hex digest for ") + skey);
    }
    const auto p = resolve_safe_causal_rel_path(cm_base, cm.at(fkey).get<std::string>());
    if (!std::filesystem::is_regular_file(p)) {
      throw std::runtime_error(std::string("--causal-replay-manifest missing artifact for ") + fkey + ": " + p.string());
    }
    const auto got_sha = sha256_to_hex(sha256_file(p));
    if (got_sha != want_sha) {
      throw std::runtime_error(std::string("causal replay manifest sha256 mismatch for ") + fkey);
    }
    return read_f32_file_strict(p, count);
  };
  const auto read_manifest_i32 = [&](const char* fkey, const char* skey, std::size_t count) {
    const std::string want_sha = cm.at(skey).get<std::string>();
    if (!is_lower_64_hex_str(want_sha)) {
      throw std::invalid_argument(std::string("--causal-replay-manifest invalid 64-hex digest for ") + skey);
    }
    const auto p = resolve_safe_causal_rel_path(cm_base, cm.at(fkey).get<std::string>());
    if (!std::filesystem::is_regular_file(p)) {
      throw std::runtime_error(std::string("--causal-replay-manifest missing artifact for ") + fkey + ": " + p.string());
    }
    const auto got_sha = sha256_to_hex(sha256_file(p));
    if (got_sha != want_sha) {
      throw std::runtime_error(std::string("causal replay manifest sha256 mismatch for ") + fkey);
    }
    return read_i32_file_strict(p, count);
  };

  out.prompt_ids = read_manifest_i32("prompt_ids_file", "prompt_ids_sha256", 0);
  if (out.prompt_ids.size() < 2 || out.prompt_ids.size() > static_cast<std::size_t>(max_ctx)) {
    throw std::invalid_argument("--causal-replay-manifest prompt_ids length must be in [2, max_ctx]");
  }
  for (std::int32_t tok : out.prompt_ids) {
    if (tok < 0 || tok >= cfg.vocab_size) {
      throw std::out_of_range("--causal-replay-manifest prompt_ids contains out-of-vocab token id");
    }
  }
  out.nl_rows = static_cast<int>(out.prompt_ids.size() - 1);
  if (cm.contains("positions_checked") && cm.at("positions_checked").get<int>() != out.nl_rows) {
    throw std::invalid_argument("--causal-replay-manifest positions_checked mismatch vs prompt_ids length - 1");
  }
  if (out.probes > out.nl_rows) {
    throw std::invalid_argument("--causal-replay-manifest moe_routing_probes_checked exceeds nl_rows");
  }

  out.ref_logits_sha256 = cm.at("reference_logits_sha256").get<std::string>();
  if (!is_lower_64_hex_str(out.ref_logits_sha256)) {
    throw std::invalid_argument("--causal-replay-manifest invalid 64-hex reference_logits_sha256");
  }
  const auto ref_logits_path = resolve_safe_causal_rel_path(cm_base, cm.at("reference_logits_file").get<std::string>());
  out.has_ref_nl_logits = std::filesystem::is_regular_file(ref_logits_path);
  if (out.has_ref_nl_logits) {
    out.ref_nl_logits = read_manifest_f32(
        "reference_logits_file", "reference_logits_sha256",
        static_cast<std::size_t>(out.nl_rows) * static_cast<std::size_t>(cfg.vocab_size));
  } else if (!allow_missing_nl_logits) {
    throw std::runtime_error(
        "--causal-replay-manifest missing reference_logits_file (" + ref_logits_path.string() +
        "); pass --causal-allow-missing-nl-logits for explicitly labeled routing-and-greedy-only mode");
  }

  out.greedy_prefix_tokens = cm.value("greedy_prefix_tokens", 65);
  out.greedy_decode_tokens = cm.value("greedy_decode_tokens", 64);
  if (!cm.contains("reference_greedy_tokens_file") || !cm.contains("reference_greedy_tokens_sha256")) {
    throw std::invalid_argument(
        "--causal-replay-manifest missing reference_greedy_tokens_file (capture with --export-ffn-norm --skip-tool-thinking)");
  }
  if (out.greedy_prefix_tokens <= 0 || out.greedy_prefix_tokens > static_cast<int>(out.prompt_ids.size()) ||
      out.greedy_decode_tokens < 64 ||
      out.greedy_prefix_tokens + out.greedy_decode_tokens > max_ctx) {
    throw std::invalid_argument("--causal-replay-manifest invalid greedy_prefix_tokens or greedy_decode_tokens");
  }

  out.ref_greedy_tokens = read_manifest_i32(
      "reference_greedy_tokens_file", "reference_greedy_tokens_sha256",
      static_cast<std::size_t>(out.greedy_decode_tokens));
  out.ref_topk = read_manifest_i32("reference_routing_file", "reference_routing_sha256", c_rows * c_ku);
  out.ref_biased = read_manifest_f32("reference_routing_scores_file", "reference_routing_scores_sha256", c_rows * c_ne);
  out.ref_ffn_norm = read_manifest_f32("reference_ffn_norm_file", "reference_ffn_norm_sha256", c_rows * c_h);
  out.ref_ffn_norm_sha256 = cm.at("reference_ffn_norm_sha256").get<std::string>();
  out.ref_rlogits =
      read_manifest_f32("reference_routing_logits_file", "reference_routing_logits_sha256", c_rows * c_ne);
  out.ref_rweights =
      read_manifest_f32("reference_routing_weights_file", "reference_routing_weights_sha256", c_rows * c_ku);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  install_signal_handlers();

  bool no_gpu_ok = false;
  bool diagnostic_smoke = false;
  bool causal_replay_only = false;
  std::string mode = "synthetic";
  std::string expect_tier_mode = "auto";
  std::filesystem::path model_path;
  std::filesystem::path pin_json = std::filesystem::path(GLM5_TEST_FIXTURES_DIR) / "glm5_phase2_maya_xs_pin.json";
  std::filesystem::path expert_profile_path;
  std::filesystem::path reference_logits_path;
  std::filesystem::path reference_manifest_path;
  std::filesystem::path compare_arm_report_path;
  std::filesystem::path maya_tools_template_path;
  std::filesystem::path tokenizer_json_path;
  std::filesystem::path output_json;
  std::filesystem::path diag_dump_dir;
  std::filesystem::path diag_compare_dir;
  std::filesystem::path causal_replay_manifest;
  std::filesystem::path causal_replay_out;
  std::string causal_replay_profile = "v1";  // v1 | v2-l20-pos8 | v2-l20-pos8-gated-c5
  std::string causal_expect_c0_routing_sha256;
  std::string causal_expect_c0_greedy_sha256;
  std::vector<std::int32_t> causal_expect_c0_counts;  // exact,boundary,unexplained
  std::string causal_expect_c3_routing_sha256;
  std::vector<std::int32_t> causal_expect_c3_counts;  // exact,boundary,unexplained
  std::string causal_expect_c3_mismatch_sig_sha256;
  std::string causal_expect_c3_greedy_sha256;
  bool causal_allow_missing_nl_logits = false;
  std::filesystem::path causal_export_greedy_decode_logits_dir;
  int causal_greedy_decode_logits_steps = 15;
  std::vector<std::int32_t> causal_expect_greedy_prefix_tokens;
  std::string causal_expect_greedy_common_seq_sha256;
  std::vector<std::pair<std::string, std::filesystem::path>> diag_references;
  std::vector<std::int32_t> custom_prompt_ids;
  std::string kv_mode_arg = "bf16";
  long long vram_budget_mb = -1;
  long long hot_vram_mb = -1;
  long long lru_vram_mb = 256;
  long long warm_ram_mb = 32768;
  int max_ctx = 512;
  int decode_tokens = 64;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--no-gpu-ok") {
      no_gpu_ok = true;
    } else if (arg == "--diagnostic-smoke") {
      diagnostic_smoke = true;
    } else if (arg == "--causal-replay-only") {
      causal_replay_only = true;
    } else if (arg == "--mode" && i + 1 < argc) {
      mode = argv[++i];
    } else if (arg == "--expect-tier-mode" && i + 1 < argc) {
      expect_tier_mode = argv[++i];
    } else if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--pin-json" && i + 1 < argc) {
      pin_json = argv[++i];
    } else if (arg == "--expert-profile" && i + 1 < argc) {
      expert_profile_path = argv[++i];
    } else if (arg == "--reference-logits" && i + 1 < argc) {
      reference_logits_path = argv[++i];
    } else if (arg == "--reference-manifest" && i + 1 < argc) {
      reference_manifest_path = argv[++i];
    } else if (arg == "--compare-arm-report" && i + 1 < argc) {
      compare_arm_report_path = argv[++i];
    } else if (arg == "--maya-tools-template" && i + 1 < argc) {
      maya_tools_template_path = argv[++i];
    } else if (arg == "--tokenizer-json" && i + 1 < argc) {
      tokenizer_json_path = argv[++i];
    } else if (arg == "--diag-dump-dir" && i + 1 < argc) {
      diag_dump_dir = argv[++i];
    } else if (arg == "--diag-compare-dir" && i + 1 < argc) {
      diag_compare_dir = argv[++i];
    } else if (arg == "--causal-replay-manifest" && i + 1 < argc) {
      causal_replay_manifest = argv[++i];
    } else if (arg == "--causal-replay-out" && i + 1 < argc) {
      causal_replay_out = argv[++i];
    } else if (arg == "--causal-replay-profile" && i + 1 < argc) {
      causal_replay_profile = argv[++i];
      if (causal_replay_profile != "v1" && causal_replay_profile != "v2-l20-pos8" &&
          causal_replay_profile != "v2-l20-pos8-gated-c5") {
        std::fprintf(stderr,
                     "Invalid --causal-replay-profile (expected v1|v2-l20-pos8|v2-l20-pos8-gated-c5): %s\n",
                     causal_replay_profile.c_str());
        return 2;
      }
    } else if (arg == "--causal-expect-c0-routing-sha256" && i + 1 < argc) {
      causal_expect_c0_routing_sha256 = argv[++i];
      if (!is_lower_64_hex_str(causal_expect_c0_routing_sha256)) {
        std::fprintf(stderr, "Invalid --causal-expect-c0-routing-sha256 (expected 64-char lowercase hex)\n");
        return 2;
      }
    } else if (arg == "--causal-expect-c0-greedy-sha256" && i + 1 < argc) {
      causal_expect_c0_greedy_sha256 = argv[++i];
      if (!is_lower_64_hex_str(causal_expect_c0_greedy_sha256)) {
        std::fprintf(stderr, "Invalid --causal-expect-c0-greedy-sha256 (expected 64-char lowercase hex)\n");
        return 2;
      }
    } else if (arg == "--causal-expect-c0-counts" && i + 1 < argc) {
      causal_expect_c0_counts = parse_csv_i32(argv[++i]);
      if (causal_expect_c0_counts.size() != 3) {
        std::fprintf(stderr, "Invalid --causal-expect-c0-counts (expected exact,boundary,unexplained)\n");
        return 2;
      }
    } else if (arg == "--causal-expect-c3-routing-sha256" && i + 1 < argc) {
      causal_expect_c3_routing_sha256 = argv[++i];
      if (!is_lower_64_hex_str(causal_expect_c3_routing_sha256)) {
        std::fprintf(stderr, "Invalid --causal-expect-c3-routing-sha256 (expected 64-char lowercase hex)\n");
        return 2;
      }
    } else if (arg == "--causal-expect-c3-counts" && i + 1 < argc) {
      causal_expect_c3_counts = parse_csv_i32(argv[++i]);
      if (causal_expect_c3_counts.size() != 3) {
        std::fprintf(stderr, "Invalid --causal-expect-c3-counts (expected exact,boundary,unexplained)\n");
        return 2;
      }
    } else if (arg == "--causal-expect-c3-mismatch-sig-sha256" && i + 1 < argc) {
      causal_expect_c3_mismatch_sig_sha256 = argv[++i];
      if (!is_lower_64_hex_str(causal_expect_c3_mismatch_sig_sha256)) {
        std::fprintf(stderr, "Invalid --causal-expect-c3-mismatch-sig-sha256 (expected 64-char lowercase hex)\n");
        return 2;
      }
    } else if (arg == "--causal-expect-c3-greedy-sha256" && i + 1 < argc) {
      causal_expect_c3_greedy_sha256 = argv[++i];
      if (!is_lower_64_hex_str(causal_expect_c3_greedy_sha256)) {
        std::fprintf(stderr, "Invalid --causal-expect-c3-greedy-sha256 (expected 64-char lowercase hex)\n");
        return 2;
      }
    } else if (arg == "--causal-allow-missing-nl-logits") {
      causal_allow_missing_nl_logits = true;
    } else if (arg == "--causal-export-greedy-decode-logits" && i + 1 < argc) {
      causal_export_greedy_decode_logits_dir = argv[++i];
    } else if (arg == "--causal-greedy-decode-logits-steps" && i + 1 < argc) {
      causal_greedy_decode_logits_steps = std::stoi(argv[++i]);
      if (causal_greedy_decode_logits_steps <= 0) {
        std::fprintf(stderr, "--causal-greedy-decode-logits-steps must be positive\n");
        return 2;
      }
    } else if (arg == "--causal-expect-greedy-prefix-tokens" && i + 1 < argc) {
      causal_expect_greedy_prefix_tokens = parse_csv_i32(argv[++i]);
    } else if (arg == "--causal-expect-greedy-common-seq-sha256" && i + 1 < argc) {
      causal_expect_greedy_common_seq_sha256 = argv[++i];
      if (!is_lower_64_hex_str(causal_expect_greedy_common_seq_sha256)) {
        std::fprintf(stderr, "Invalid --causal-expect-greedy-common-seq-sha256 (expected 64-char lowercase hex)\n");
        return 2;
      }
    } else if (arg == "--diag-reference" && i + 1 < argc) {
      const std::string spec = argv[++i];
      const std::size_t eq = spec.find('=');
      if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
        std::fprintf(stderr, "Invalid --diag-reference (expected label=manifest_path): %s\n", spec.c_str());
        return 2;
      }
      diag_references.emplace_back(spec.substr(0, eq), std::filesystem::path(spec.substr(eq + 1)));
    } else if (arg == "--prompt-ids" && i + 1 < argc) {
      custom_prompt_ids = parse_csv_i32(argv[++i]);
    } else if (arg == "--vram-budget-mb" && i + 1 < argc) {
      vram_budget_mb = std::stoll(argv[++i]);
    } else if (arg == "--hot-vram-mb" && i + 1 < argc) {
      hot_vram_mb = std::stoll(argv[++i]);
    } else if (arg == "--lru-vram-mb" && i + 1 < argc) {
      lru_vram_mb = std::stoll(argv[++i]);
    } else if (arg == "--warm-ram-mb" && i + 1 < argc) {
      warm_ram_mb = std::stoll(argv[++i]);
    } else if (arg == "--kv-mode" && i + 1 < argc) {
      kv_mode_arg = argv[++i];
    } else if (arg == "--max-ctx" && i + 1 < argc) {
      max_ctx = std::stoi(argv[++i]);
    } else if (arg == "--decode-tokens" && i + 1 < argc) {
      decode_tokens = std::stoi(argv[++i]);
    } else if (arg == "--output" && i + 1 < argc) {
      output_json = argv[++i];
    } else {
      std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
      return 2;
    }
  }

  if (mode == "bench-phase3") {
    // Standalone Phase-3 CUDA kernel benchmark at real GLM-5.3-Flash dimensions (H=4096, 288E, k=8, ff_exp=1536, IQ1_S).
    auto time_cuda_ms = [](int iters, auto&& fn) -> double {
      fn();
      CUDA_OK(cudaDeviceSynchronize());
      cudaEvent_t ev0 = nullptr, ev1 = nullptr;
      CUDA_OK(cudaEventCreate(&ev0));
      CUDA_OK(cudaEventCreate(&ev1));
      CUDA_OK(cudaEventRecord(ev0, nullptr));
      for (int i = 0; i < iters; ++i) fn();
      CUDA_OK(cudaEventRecord(ev1, nullptr));
      CUDA_OK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
      return static_cast<double>(ms) / static_cast<double>(iters);
    };

    std::mt19937 brng(18581858);
    constexpr int H = 4096;
    constexpr int FF = 1536;
    constexpr int E = 288;
    constexpr int K = 8;
    constexpr int T_PRE = 512;

    // 1) Dense 4096x4096 IQ1_S & Q8_0 linear at T=1 and T=512
    const auto iq1_mat = make_valid_random_blocks(19u, static_cast<std::uint64_t>(H) * H, brng);
    const auto q8_mat = make_valid_random_blocks(8u, static_cast<std::uint64_t>(H) * H, brng);
    std::vector<float> h_x(static_cast<std::size_t>(T_PRE) * H, 0.01f);
    void* d_iq1 = nullptr;
    void* d_q8 = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    CUDA_OK(cudaMalloc(&d_iq1, iq1_mat.size()));
    CUDA_OK(cudaMalloc(&d_q8, q8_mat.size()));
    CUDA_OK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_y, h_x.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_iq1, iq1_mat.data(), iq1_mat.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_q8, q8_mat.data(), q8_mat.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    const double lin_iq1_t1 = time_cuda_ms(20, [&] { glm5_cuda_linear_quant(19u, d_iq1, d_x, d_y, 1, H, H, nullptr); });
    const double lin_iq1_t512 = time_cuda_ms(5, [&] { glm5_cuda_linear_quant(19u, d_iq1, d_x, d_y, T_PRE, H, H, nullptr); });
    const double lin_q8_t1 = time_cuda_ms(20, [&] { glm5_cuda_linear_quant(8u, d_q8, d_x, d_y, 1, H, H, nullptr); });
    const double lin_q8_t512 = time_cuda_ms(5, [&] { glm5_cuda_linear_quant(8u, d_q8, d_x, d_y, T_PRE, H, H, nullptr); });
    cudaFree(d_iq1);
    cudaFree(d_q8);

    // 2) MoE 288E x k=8 x (H=4096, FF=1536) IQ1_S: ungrouped indexed vs grouped
    const std::size_t gate_exp_bytes = (static_cast<std::size_t>(FF) * H / 256u) * 50u;
    const std::size_t down_exp_bytes = (static_cast<std::size_t>(H) * FF / 256u) * 50u;
    // Allocate 16 distinct random expert blobs and alias across 288 ptr slots to keep benchmark VRAM < 1 GB
    constexpr int kUniqueExp = 16;
    const auto g_blob = make_valid_random_blocks(19u, static_cast<std::uint64_t>(kUniqueExp) * FF * H, brng);
    const auto u_blob = make_valid_random_blocks(19u, static_cast<std::uint64_t>(kUniqueExp) * FF * H, brng);
    const auto d_blob = make_valid_random_blocks(19u, static_cast<std::uint64_t>(kUniqueExp) * H * FF, brng);
    std::uint8_t* d_g_pool = nullptr;
    std::uint8_t* d_u_pool = nullptr;
    std::uint8_t* d_d_pool = nullptr;
    CUDA_OK(cudaMalloc(&d_g_pool, g_blob.size()));
    CUDA_OK(cudaMalloc(&d_u_pool, u_blob.size()));
    CUDA_OK(cudaMalloc(&d_d_pool, d_blob.size()));
    CUDA_OK(cudaMemcpy(d_g_pool, g_blob.data(), g_blob.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_u_pool, u_blob.data(), u_blob.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_d_pool, d_blob.data(), d_blob.size(), cudaMemcpyHostToDevice));

    std::vector<const void*> h_gptrs(E), h_uptrs(E), h_dptrs(E);
    for (int e = 0; e < E; ++e) {
      h_gptrs[e] = d_g_pool + static_cast<std::size_t>(e % kUniqueExp) * gate_exp_bytes;
      h_uptrs[e] = d_u_pool + static_cast<std::size_t>(e % kUniqueExp) * gate_exp_bytes;
      h_dptrs[e] = d_d_pool + static_cast<std::size_t>(e % kUniqueExp) * down_exp_bytes;
    }
    void** d_gptrs = nullptr;
    void** d_uptrs = nullptr;
    void** d_dptrs = nullptr;
    CUDA_OK(cudaMalloc(&d_gptrs, E * sizeof(void*)));
    CUDA_OK(cudaMalloc(&d_uptrs, E * sizeof(void*)));
    CUDA_OK(cudaMalloc(&d_dptrs, E * sizeof(void*)));
    CUDA_OK(cudaMemcpy(d_gptrs, h_gptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_uptrs, h_uptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_dptrs, h_dptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

    std::vector<std::int32_t> h_topk(static_cast<std::size_t>(T_PRE) * K);
    std::vector<float> h_tw(static_cast<std::size_t>(T_PRE) * K, 0.125f);
    for (int t = 0; t < T_PRE; ++t) {
      for (int i = 0; i < K; ++i) h_topk[t * K + i] = static_cast<std::int32_t>((t * 17 + i * 31) % E);
    }
    std::int32_t* d_topk = nullptr;
    float* d_tw = nullptr;
    float* d_eh = nullptr;
    float* d_dslots = nullptr;
    std::int32_t* d_tiles = nullptr;
    std::int32_t* d_tot_tiles = nullptr;
    std::int32_t* d_stok = nullptr;
    std::int32_t* d_sti = nullptr;
    const int max_tiles = glm5_cuda_moe_group_max_tiles(T_PRE, K, E, kGlm5MoeGroupTileT);
    CUDA_OK(cudaMalloc(&d_topk, h_topk.size() * sizeof(std::int32_t)));
    CUDA_OK(cudaMalloc(&d_tw, h_tw.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_eh, static_cast<std::size_t>(T_PRE) * K * FF * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_dslots, static_cast<std::size_t>(T_PRE) * K * H * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_tiles, static_cast<std::size_t>(max_tiles) * 3u * sizeof(std::int32_t)));
    CUDA_OK(cudaMalloc(&d_tot_tiles, sizeof(std::int32_t)));
    CUDA_OK(cudaMalloc(&d_stok, h_topk.size() * sizeof(std::int32_t)));
    CUDA_OK(cudaMalloc(&d_sti, h_topk.size() * sizeof(std::int32_t)));
    CUDA_OK(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_tw, h_tw.data(), h_tw.size() * sizeof(float), cudaMemcpyHostToDevice));

    const double moe_t1_ms = time_cuda_ms(20, [&] {
      glm5_cuda_moe_gate_up_swiglu_indexed(d_x, d_topk, d_gptrs, d_uptrs, 19u, 19u, d_eh, 1, H, K, FF, 7.0f, nullptr);
      glm5_cuda_moe_down_accum_indexed(d_eh, d_topk, d_tw, d_dptrs, 19u, d_y, 1, H, K, FF, nullptr);
    });
    const double moe_t512_idx_ms = time_cuda_ms(2, [&] {
      glm5_cuda_moe_gate_up_swiglu_indexed(d_x, d_topk, d_gptrs, d_uptrs, 19u, 19u, d_eh, T_PRE, H, K, FF, 7.0f, nullptr);
      glm5_cuda_moe_down_accum_indexed(d_eh, d_topk, d_tw, d_dptrs, 19u, d_y, T_PRE, H, K, FF, nullptr);
    });
    const double moe_grp_sort_ms = time_cuda_ms(5, [&] {
      glm5_cuda_moe_group_tokens(d_topk, T_PRE, K, E, kGlm5MoeGroupTileT, d_tiles, d_tot_tiles, d_stok, d_sti, nullptr);
    });
    std::int32_t h_tot_tiles = 0;
    CUDA_OK(cudaMemcpy(&h_tot_tiles, d_tot_tiles, sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    const double moe_grp_gu_ms = time_cuda_ms(5, [&] {
      glm5_cuda_moe_gate_up_swiglu_grouped(d_x, d_gptrs, d_uptrs, 19u, 19u, d_tiles, d_tot_tiles, max_tiles, d_stok,
                                           d_sti, d_eh, H, K, FF, 7.0f, nullptr);
    });
    const double moe_grp_dn_ms = time_cuda_ms(5, [&] {
      glm5_cuda_moe_down_grouped(d_eh, d_tw, d_dptrs, 19u, d_tiles, d_tot_tiles, max_tiles, d_sti, d_dslots, d_y,
                                 T_PRE, H, K, FF, nullptr);
    });
    const double moe_t512_grp_ms = time_cuda_ms(5, [&] {
      glm5_cuda_moe_group_tokens(d_topk, T_PRE, K, E, kGlm5MoeGroupTileT, d_tiles, d_tot_tiles, d_stok, d_sti, nullptr);
      glm5_cuda_moe_gate_up_swiglu_grouped(d_x, d_gptrs, d_uptrs, 19u, 19u, d_tiles, d_tot_tiles, max_tiles, d_stok,
                                           d_sti, d_eh, H, K, FF, 7.0f, nullptr);
      glm5_cuda_moe_down_grouped(d_eh, d_tw, d_dptrs, 19u, d_tiles, d_tot_tiles, max_tiles, d_sti, d_dslots, d_y,
                                 T_PRE, H, K, FF, nullptr);
    });

    cudaFree(d_g_pool); cudaFree(d_u_pool); cudaFree(d_d_pool);
    cudaFree(d_gptrs); cudaFree(d_uptrs); cudaFree(d_dptrs);
    cudaFree(d_topk); cudaFree(d_tw); cudaFree(d_eh); cudaFree(d_dslots);
    cudaFree(d_tiles); cudaFree(d_tot_tiles); cudaFree(d_stok); cudaFree(d_sti);
    cudaFree(d_x); cudaFree(d_y);

    // 3) KDA scan (nh=32, dk=128, T=512)
    constexpr int NH_KDA = 32, DK = 128;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g1 = nullptr, *d_beta = nullptr, *d_S = nullptr, *d_o = nullptr;
    CUDA_OK(cudaMalloc(&d_q, static_cast<std::size_t>(T_PRE) * NH_KDA * DK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_k, static_cast<std::size_t>(T_PRE) * NH_KDA * DK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_v, static_cast<std::size_t>(T_PRE) * NH_KDA * DK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_g1, static_cast<std::size_t>(T_PRE) * NH_KDA * DK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_beta, static_cast<std::size_t>(T_PRE) * NH_KDA * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_S, static_cast<std::size_t>(NH_KDA) * DK * DK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_o, static_cast<std::size_t>(T_PRE) * NH_KDA * DK * sizeof(float)));
    CUDA_OK(cudaMemset(d_q, 0, static_cast<std::size_t>(T_PRE) * NH_KDA * DK * sizeof(float)));
    CUDA_OK(cudaMemset(d_k, 0, static_cast<std::size_t>(T_PRE) * NH_KDA * DK * sizeof(float)));
    CUDA_OK(cudaMemset(d_v, 0, static_cast<std::size_t>(T_PRE) * NH_KDA * DK * sizeof(float)));
    CUDA_OK(cudaMemset(d_g1, 0, static_cast<std::size_t>(T_PRE) * NH_KDA * DK * sizeof(float)));
    CUDA_OK(cudaMemset(d_beta, 0, static_cast<std::size_t>(T_PRE) * NH_KDA * sizeof(float)));
    CUDA_OK(cudaMemset(d_S, 0, static_cast<std::size_t>(NH_KDA) * DK * DK * sizeof(float)));
    const double kda_t512_ms = time_cuda_ms(10, [&] {
      glm5_cuda_kda_scan_stateful(d_q, d_k, d_v, d_g1, d_beta, d_S, d_o, T_PRE, NH_KDA, DK, nullptr);
    });
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g1); cudaFree(d_beta); cudaFree(d_S); cudaFree(d_o);

    // 4) DSA pool scoring + parallel radix top-k at pos=15000, T=512, total_pools=3878
    constexpr int POS0 = 15000, TOTAL_POOLS = (POS0 + T_PRE) / 4, IDX_H = 32, IDX_D = 128, TOPK = 2048, KPOOL = 4;
    constexpr int MAX_CELLS = TOPK + KPOOL;
    float *d_iq = nullptr, *d_iw = nullptr, *d_scores = nullptr;
    void* d_pk = nullptr;
    std::int32_t *d_cc = nullptr, *d_ci = nullptr;
    CUDA_OK(cudaMalloc(&d_iq, static_cast<std::size_t>(T_PRE) * IDX_H * IDX_D * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_pk, static_cast<std::size_t>(TOTAL_POOLS) * IDX_D * 2u));  // BF16
    CUDA_OK(cudaMalloc(&d_iw, static_cast<std::size_t>(T_PRE) * IDX_H * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_scores, static_cast<std::size_t>(T_PRE) * TOTAL_POOLS * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_cc, static_cast<std::size_t>(T_PRE) * sizeof(std::int32_t)));
    CUDA_OK(cudaMalloc(&d_ci, static_cast<std::size_t>(T_PRE) * MAX_CELLS * sizeof(std::int32_t)));
    std::vector<float> h_sc(static_cast<std::size_t>(T_PRE) * TOTAL_POOLS);
    std::uniform_real_distribution<float> dist(-2.0f, 10.0f);
    for (float& v : h_sc) v = dist(brng);
    CUDA_OK(cudaMemset(d_iq, 0, static_cast<std::size_t>(T_PRE) * IDX_H * IDX_D * sizeof(float)));
    CUDA_OK(cudaMemset(d_pk, 0, static_cast<std::size_t>(TOTAL_POOLS) * IDX_D * 2u));
    CUDA_OK(cudaMemset(d_iw, 0, static_cast<std::size_t>(T_PRE) * IDX_H * sizeof(float)));
    const double dsa_score_ms = time_cuda_ms(5, [&] {
      glm5_cuda_dsa_score_pools_typed(d_iq, d_pk, Glm5DsaStorageFormat::BF16, d_iw, d_scores, T_PRE, TOTAL_POOLS, IDX_H,
                                      IDX_D, nullptr);
    });
    CUDA_OK(cudaMemcpy(d_scores, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    const double dsa_sel_ms = time_cuda_ms(10, [&] {
      glm5_cuda_dsa_select_cells(d_scores, nullptr, d_cc, d_ci, POS0, T_PRE, TOTAL_POOLS, KPOOL, TOPK, true, MAX_CELLS,
                                 nullptr);
    });
    cudaFree(d_iq); cudaFree(d_pk); cudaFree(d_iw); cudaFree(d_scores); cudaFree(d_cc); cudaFree(d_ci);

    std::printf(
        "bench-phase3 (real GLM-5.3-Flash dims, T_pre=%d, pos=%d):\n"
        "  linear 4096x4096 IQ1_S : T=1 %.3f ms | T=512 %.3f ms (%.1f tok/s single-op)\n"
        "  linear 4096x4096 Q8_0  : T=1 %.3f ms | T=512 %.3f ms (%.1f tok/s single-op)\n"
        "  MoE 288E k=8 IQ1_S     : T=1 %.3f ms | T=512 indexed %.3f ms | T=512 grouped %.3f ms (grouped speedup %.2fx)\n"
        "    grouped breakdown    : sort %.3f ms | gate_up %.3f ms | down+red %.3f ms | tiles=%d (max=%d)\n"
        "  KDA scan nh=32 dk=128  : T=512 %.3f ms\n"
        "  DSA score pos=15k BF16 : T=512 %.3f ms\n"
        "  DSA select pos=15k     : T=512 %.3f ms\n",
        T_PRE, POS0,
        lin_iq1_t1, lin_iq1_t512, 512000.0 / lin_iq1_t512,
        lin_q8_t1, lin_q8_t512, 512000.0 / lin_q8_t512,
        moe_t1_ms, moe_t512_idx_ms, moe_t512_grp_ms, moe_t512_idx_ms / moe_t512_grp_ms,
        moe_grp_sort_ms, moe_grp_gu_ms, moe_grp_dn_ms, h_tot_tiles, max_tiles,
        kda_t512_ms, dsa_score_ms, dsa_sel_ms);
    return 0;
  }

  Glm5Phase2Report report;
  report.mode = mode;
  report.diagnostic_smoke = diagnostic_smoke;
  report.causal_replay_only = causal_replay_only;

  if (!causal_export_greedy_decode_logits_dir.empty()) {
    if (!diagnostic_smoke) {
      std::fprintf(stderr,
                   "Refusing release qualification: --causal-export-greedy-decode-logits requires --diagnostic-smoke\n");
      return 2;
    }
    if (causal_replay_manifest.empty() || causal_replay_out.empty()) {
      std::fprintf(stderr,
                   "--causal-export-greedy-decode-logits requires --causal-replay-manifest and --causal-replay-out\n");
      return 2;
    }
    if (causal_greedy_decode_logits_steps <= 0 || causal_greedy_decode_logits_steps > decode_tokens) {
      std::fprintf(stderr,
                   "--causal-greedy-decode-logits-steps (%d) must be in [1, decode_tokens (%d)]\n",
                   causal_greedy_decode_logits_steps, decode_tokens);
      return 2;
    }
    if (static_cast<int>(causal_expect_greedy_prefix_tokens.size()) > decode_tokens) {
      std::fprintf(stderr, "--causal-expect-greedy-prefix-tokens length exceeds --decode-tokens\n");
      return 2;
    }
  }

  // Fail-closed CLI validation and upfront pin/bundle preflight for opt-in --causal-replay-only mode
  std::optional<Glm5Phase2PinProfile> preflight_pin;
  std::shared_ptr<Glm5GgufSet> preflight_gguf;
  std::optional<Glm5Config> preflight_cfg;
  std::optional<VerifiedCausalReplayInputs> preflight_causal_inputs;
  if (causal_replay_only) {
    if (!diagnostic_smoke) {
      std::fprintf(
          stderr,
          "Refusing release qualification: --causal-replay-only is diagnostic-only and requires --diagnostic-smoke\n");
      return 2;
    }
    if (mode == "synthetic") {
      std::fprintf(stderr, "--causal-replay-only requires a real model --mode (e.g. maya-xs)\n");
      return 2;
    }
    if (model_path.empty()) {
      std::fprintf(stderr, "--causal-replay-only requires --model\n");
      return 2;
    }
    if (causal_replay_manifest.empty() || causal_replay_out.empty()) {
      std::fprintf(stderr, "--causal-replay-only requires both --causal-replay-manifest and --causal-replay-out\n");
      return 2;
    }
    if (!reference_manifest_path.empty() || !reference_logits_path.empty() || !compare_arm_report_path.empty() ||
        !diag_dump_dir.empty() || !diag_references.empty() || !diag_compare_dir.empty() || !custom_prompt_ids.empty()) {
      std::fprintf(
          stderr,
          "--causal-replay-only skips legacy Suite 3 reference/cross-arm/diag paths; do not combine with "
          "--reference-manifest/--reference-logits/--compare-arm-report/--diag-*/--prompt-ids\n");
      return 2;
    }
    if (expect_tier_mode != "auto" && expect_tier_mode != "all-hot") {
      std::fprintf(stderr, "--causal-replay-only requires --expect-tier-mode auto|all-hot (constrained is forbidden)\n");
      return 2;
    }
    if (decode_tokens <= 0 || max_ctx < std::max(68, 65 + decode_tokens)) {
      std::fprintf(stderr,
                   "--causal-replay-only requires positive --decode-tokens and --max-ctx >= max(68, 65 + decode_tokens)\n");
      return 2;
    }
    if (vram_budget_mb == 0) {
      std::fprintf(stderr, "--vram-budget-mb must be positive\n");
      return 2;
    }
    try {
      std::string dummy_kv_mode;
      Glm5IndexerFormat dummy_idx_fmt = Glm5IndexerFormat::BF16;
      (void)parse_kv_mode_arg(kv_mode_arg, dummy_kv_mode, dummy_idx_fmt);

      const std::string prof_name = (mode == "maya-xs")
                                        ? "maya_xs_iq1_s"
                                        : (mode == "rco-152e") ? "rco_152e_iq2_xxs" : mode;
      preflight_pin = load_phase2_pin_profile(pin_json, prof_name);
      const std::string expected_pin_manifest_hex = sha256_to_hex(preflight_pin->expected_manifest_sha256());

      preflight_gguf = std::make_shared<Glm5GgufSet>(model_path);
      if (preflight_gguf->shards().size() != preflight_pin->shards.size()) {
        throw std::invalid_argument("Glm5Phase2PinProfile: shard count mismatch against pin '" + prof_name + "'");
      }
      std::map<std::string, std::uint64_t> expected_sizes;
      for (const auto& s : preflight_pin->shards) expected_sizes.emplace(s.filename, s.byte_size);
      for (const Glm5GgufFile& f : preflight_gguf->shards()) {
        const std::string fname = f.path().filename().string();
        const auto it = expected_sizes.find(fname);
        if (it == expected_sizes.end()) {
          throw std::invalid_argument("Glm5Phase2PinProfile: unexpected shard filename '" + fname + "'");
        }
        if (f.file_size() != it->second) {
          throw std::invalid_argument("Glm5Phase2PinProfile: file size mismatch on '" + fname + "'");
        }
      }
      preflight_cfg = Glm5Config::from_gguf_metadata(preflight_gguf->metadata());
      validate_glm5_gguf_tensors(*preflight_cfg, *preflight_gguf);
      if (!expert_profile_path.empty()) {
        (void)read_strp_expert_profile(expert_profile_path, preflight_cfg->n_layers, preflight_cfg->n_expert);
      }
      preflight_causal_inputs = load_and_verify_causal_replay_inputs(
          causal_replay_manifest, *preflight_cfg, expected_pin_manifest_hex, max_ctx, causal_allow_missing_nl_logits);
      if (!causal_export_greedy_decode_logits_dir.empty()) {
        if (causal_greedy_decode_logits_steps > preflight_causal_inputs->greedy_decode_tokens) {
          throw std::invalid_argument("--causal-greedy-decode-logits-steps exceeds manifest greedy_decode_tokens");
        }
        if (!causal_expect_greedy_prefix_tokens.empty() && !causal_expect_greedy_common_seq_sha256.empty()) {
          std::vector<std::int32_t> pre_seq(
              preflight_causal_inputs->prompt_ids.begin(),
              preflight_causal_inputs->prompt_ids.begin() + preflight_causal_inputs->greedy_prefix_tokens);
          pre_seq.insert(pre_seq.end(), causal_expect_greedy_prefix_tokens.begin(),
                         causal_expect_greedy_prefix_tokens.end());
          const std::string pre_sha =
              sha256_to_hex(sha256_bytes(pre_seq.data(), pre_seq.size() * sizeof(std::int32_t)));
          if (pre_sha != causal_expect_greedy_common_seq_sha256) {
            throw std::invalid_argument("Upfront --causal-expect-greedy-common-seq-sha256 mismatch: computed=" +
                                        pre_sha + " expected=" + causal_expect_greedy_common_seq_sha256);
          }
        }
      }
    } catch (const std::exception& ex) {
      ++g_failures;
      std::cerr << "FAIL (causal-replay-only preflight): " << ex.what() << "\n";
      report.total_failures = g_failures;
      report.stop_signal = static_cast<int>(g_stop_signal);
      (void)evaluate_phase2_qualification(report, true);
      if (!output_json.empty()) {
        (void)write_json_atomic(output_json, phase2_report_to_json(report));
      }
      return 1;
    }
  }

  int dev_count = 0;
  const cudaError_t dev_err = cudaGetDeviceCount(&dev_count);
  if (dev_err != cudaSuccess || dev_count <= 0) {
    std::cout << "test_glm5_gpu_gate2: no CUDA device available (" << cudaGetErrorString(dev_err) << ")\n";
    if (!output_json.empty()) {
      (void)evaluate_phase2_qualification(report, mode != "synthetic");
      (void)write_json_atomic(output_json, phase2_report_to_json(report));
    }
    return no_gpu_ok ? 77 : 1;
  }

  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, 0));
  report.gpu_present = true;
  report.gpu_name = prop.name;
  verify_tool_thinking_contract(maya_tools_template_path, report);

  // =========================================================================
  // Suite 1: 24-type CUDA dequant bit-exactness + 2-shard quantized E2E parity
  // =========================================================================
  report.suite1_quant_parity.ran = true;
  try {
    const std::vector<std::uint32_t> all24 = {
        0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 42,
    };
    std::mt19937 rng(424242);
    for (std::uint32_t id : all24) {
      const std::uint64_t n = std::max<std::uint64_t>(256, glm5_quant_block_elems(id) * 4);
      const std::vector<std::uint8_t> raw = make_valid_random_blocks(id, n, rng);
      std::vector<float> cpu_out(static_cast<std::size_t>(n));
      glm5_dequantize_row_f32(id, raw.data(), n, cpu_out.data());

      void* d_src = nullptr;
      float* d_dst = nullptr;
      CUDA_OK(cudaMalloc(&d_src, raw.size()));
      CUDA_OK(cudaMalloc(&d_dst, cpu_out.size() * sizeof(float)));
      CUDA_OK(cudaMemcpy(d_src, raw.data(), raw.size(), cudaMemcpyHostToDevice));
      glm5_cuda_dequant_rows(id, d_src, d_dst, n, nullptr);
      CUDA_OK(cudaDeviceSynchronize());
      std::vector<float> gpu_out(cpu_out.size());
      CUDA_OK(cudaMemcpy(gpu_out.data(), d_dst, gpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      cudaFree(d_src);
      cudaFree(d_dst);

      const Glm5QuantParityRecord rec = compute_quant_parity_record(id, gpu_out, cpu_out);
      report.quant_parity.push_back(rec);
      check(rec.non_finite_count == 0 && rec.max_abs_diff <= 1e-6,
            "CUDA dequant matches CPU for " + rec.type_name + " (max_abs=" + std::to_string(rec.max_abs_diff) + ")");
    }

    TempDirGuard tg("glm5_gate2_s1");
    std::uint64_t exp_bytes = 0;
    std::filesystem::path syn_entry;
    build_synthetic_two_shard_model(tg.dir, exp_bytes, syn_entry);

    auto syn_gguf = std::make_shared<Glm5GgufSet>(syn_entry);
    const auto dlist = syn_gguf->compute_shard_digests();
    std::map<std::string, std::array<std::uint8_t, 32>> dmap;
    for (const auto& d : dlist) dmap.emplace(d.filename, d.sha256);
    const auto manifest_sha = syn_gguf->verify_digests(dmap);
    const Glm5Config syn_cfg = Glm5Config::from_gguf_metadata(syn_gguf->metadata());

    // Exact weight-quantized kernel parity against FP64 CPU reference (with FP32 DSA cache)
    const std::vector<std::int32_t> prompt = {1, 5, 9, 13, 2, 7};
    const std::vector<float> cpu_logits = glm5_forward_cpu(syn_cfg, *syn_gguf, prompt);

    Glm5RunnerConfig rc_f32;
    rc_f32.max_ctx = 64;
    rc_f32.kv_storage = Glm5DsaStorageFormat::FP32;
    rc_f32.indexer_storage = Glm5DsaStorageFormat::FP32;
    rc_f32.use_quantized_weights = true;
    Glm5CudaRunner gpu_q(syn_cfg, *syn_gguf, rc_f32);
    const std::vector<float> gpu_logits = gpu_q.forward_chunk(prompt);

    const Glm5LogitParityMetrics par =
        compute_logit_parity(gpu_logits, cpu_logits, static_cast<int>(prompt.size()), syn_cfg.vocab_size);
    check(par.non_finite_count == 0 && par.kl_max < 1e-5 && par.top1_agreement == 1.0,
          "2-shard quantized 4-layer GPU parity vs CPU ref (kl_max=" + std::to_string(par.kl_max) +
              " top1=" + std::to_string(par.top1_agreement) + ")");
    report.suite1_quant_parity.passed = (g_failures == 0);

    // =======================================================================
    // Suite 2: 3-tier HOT/WARM/COLD + cross-shard + token slice + #836 + #827
    // =======================================================================
    report.suite2_tier_and_park.ran = true;
    const int fail_before_s2 = g_failures;

    // 2A: All-HOT BF16 baseline (after writing STRP expert priority profile)
    const auto strp_path = tg.dir / "synth_profile.bin";
    std::vector<std::pair<int, int>> rank_order;
    for (int il = 1; il < syn_cfg.n_layers; ++il) {
      for (int e = 0; e < syn_cfg.n_expert; ++e) rank_order.emplace_back(il, e);
    }
    write_strp_expert_profile(strp_path, syn_cfg.n_layers, syn_cfg.n_expert, 8, rank_order);

    const auto ckpt = Glm5VerifiedCheckpoint::from_gguf_set(*syn_gguf, dmap);
    (void)manifest_sha;

    // 2A: All-HOT BF16 baseline
    Glm5RuntimeBackendConfig cfg_hot;
    cfg_hot.max_ctx = 64;
    cfg_hot.prefill_chunk = 8;
    cfg_hot.kv_cache_mode = "kda_f32_dsa_bf16";
    cfg_hot.tier_config.hot_vram_budget_bytes = exp_bytes + (64ull << 20);
    cfg_hot.tier_config.expert_profile_path = strp_path;
    Glm5RuntimeBackend backend_hot(syn_cfg, syn_gguf, ckpt, cfg_hot);

    std::vector<std::int32_t> gen_hot;
    ingine::model::Sampling greedy;
    greedy.temperature = 0.0f;
    backend_hot.generate_request(ingine::model::BackendRequest{ingine::model::Prompt{prompt, {}}, {}, {}, false}, 4,
                                 greedy, {}, [&](std::span<const std::int32_t> toks) {
                                   gen_hot.insert(gen_hot.end(), toks.begin(), toks.end());
                                   return true;
                                 });

    // 2B: Constrained 3-tier (~33% HOT, ~33% WARM, ~33% COLD) + min_lru_slots=4 forcing multi-token slicing
    Glm5RuntimeBackendConfig cfg_tier = cfg_hot;
    cfg_tier.tier_config.hot_vram_budget_bytes = exp_bytes / 3;
    cfg_tier.tier_config.warm_ram_budget_bytes = exp_bytes / 3;
    cfg_tier.tier_config.lru_vram_budget_bytes = 0;
    cfg_tier.tier_config.min_lru_slots = 4;
    cfg_tier.tier_config.enable_willneed = true;
    Glm5RuntimeBackend backend_tier(syn_cfg, syn_gguf, ckpt, cfg_tier);

    std::vector<float> logits_tier_before;
    const std::vector<int> cap_prompt_last = {static_cast<int>(prompt.size() - 1)};
    backend_tier.evaluate_teacher_forced(prompt, cap_prompt_last, false,
                                         [&](const ingine::model::LogitStep& st) {
                                           logits_tier_before.assign(st.logits.begin(), st.logits.end());
                                         });

    std::vector<std::int32_t> gen_tier;
    backend_tier.generate_request(ingine::model::BackendRequest{ingine::model::Prompt{prompt, {}}, {}, {}, false}, 4,
                                  greedy, {}, [&](std::span<const std::int32_t> toks) {
                                    gen_tier.insert(gen_tier.end(), toks.begin(), toks.end());
                                    return true;
                                  });
    check(gen_tier == gen_hot && !gen_tier.empty(), "3-tier greedy tokens match all-HOT baseline identically");

    const Glm5ExpertTierStats ts2 = backend_tier.tier_stats();
    check(ts2.hot_experts > 0 && ts2.warm_experts > 0 && ts2.cold_experts > 0,
          "3-tier holds HOT, WARM, and COLD experts simultaneously");
    check(ts2.willneed_calls > 0 && ts2.h2d_bytes > 0, "COLD/WARM experts trigger willneed + H2D DMA");

    // 2B-2: Forced multi-slice LRU eviction within a single forward_chunk (min_lru_slots == k_used == 2)
    {
      const std::vector<std::int32_t> slice_prompt = {1, 5, 9, 13, 2, 7, 11, 4, 8, 12, 3, 6, 10, 14, 15, 20};
      backend_hot.reset_session();
      const std::vector<float> hot_all_logits = backend_hot.runner().forward_chunk(slice_prompt);

      Glm5RuntimeBackendConfig cfg_evict = cfg_hot;
      cfg_evict.prefill_chunk = 16;
      cfg_evict.tier_config.hot_vram_budget_bytes = 0;
      cfg_evict.tier_config.warm_ram_budget_bytes = exp_bytes / 2;
      cfg_evict.tier_config.lru_vram_budget_bytes = 0;
      cfg_evict.tier_config.min_lru_slots = 2;
      cfg_evict.tier_config.enable_willneed = true;
      Glm5RuntimeBackend backend_evict(syn_cfg, syn_gguf, ckpt, cfg_evict);
      const std::vector<float> evict_all_logits = backend_evict.runner().forward_chunk(slice_prompt);
      const Glm5ExpertTierStats ev_stats = backend_evict.tier_stats();

      report.budget.forced_multislice_evictions = ev_stats.evictions;
      report.budget.forced_multislice_reader_waits = ev_stats.reader_wait_events;
      report.budget.forced_multislice_all_hot_bitwise_equal = bitwise_equal_f32(hot_all_logits, evict_all_logits);
      check(ev_stats.evictions > 0 && ev_stats.reader_wait_events > 0 &&
                ev_stats.warm_hits > 0 && ev_stats.cold_hits > 0 && ev_stats.h2d_bytes > 0,
            "2B-2 forced multi-slice exercises WARM/COLD evictions and prior-reader DMA waits (evictions=" +
                std::to_string(ev_stats.evictions) + " reader_waits=" + std::to_string(ev_stats.reader_wait_events) + ")");
      check(report.budget.forced_multislice_all_hot_bitwise_equal,
            "2B-2 forced multi-slice 16-token full logits bitwise equal to all-HOT baseline");
    }

    // 2C: #836 park_weights() + post-park bitwise parity + evict_caches()
    const auto rep_before = backend_tier.residency_report();
    backend_tier.park_weights();
    const auto rep_parked = backend_tier.residency_report();
    report.budget.post_park_freed_bytes =
        (rep_before.device_bytes > rep_parked.device_bytes) ? (rep_before.device_bytes - rep_parked.device_bytes) : 0;
    check(report.budget.post_park_freed_bytes > 0 && backend_tier.tier_stats().parked,
          "#836 park_weights frees HOT/LRU/scratch VRAM");

    std::vector<float> logits_tier_after;
    backend_tier.evaluate_teacher_forced(prompt, cap_prompt_last, false,
                                         [&](const ingine::model::LogitStep& st) {
                                           logits_tier_after.assign(st.logits.begin(), st.logits.end());
                                         });
    report.budget.post_park_bitwise_equal = bitwise_equal_f32(logits_tier_before, logits_tier_after);
    check(report.budget.post_park_bitwise_equal, "post-park logits match pre-park bitwise");
    (void)backend_tier.evict_caches(1);
    std::vector<float> logits_tier_evict;
    backend_tier.evaluate_teacher_forced(prompt, cap_prompt_last, false,
                                         [&](const ingine::model::LogitStep& st) {
                                           logits_tier_evict.assign(st.logits.begin(), st.logits.end());
                                         });
    report.budget.post_evict_bitwise_equal = bitwise_equal_f32(logits_tier_before, logits_tier_evict);
    check(report.budget.post_evict_bitwise_equal, "post-evict logits match pre-park bitwise");

    // 2D: #827 checkpoint restore vs uninterrupted forward bitwise parity (real rollback from > 6 tokens)
    std::vector<std::int32_t> long_toks = {1, 5, 9, 13, 2, 7, 11, 4, 8, 12, 3, 6};
    std::vector<float> full_last;
    const std::vector<int> cap_long_last = {static_cast<int>(long_toks.size() - 1)};
    backend_tier.evaluate_teacher_forced(long_toks, cap_long_last, false,
                                         [&](const ingine::model::LogitStep& st) {
                                           full_last.assign(st.logits.begin(), st.logits.end());
                                         });

    backend_tier.reset_session();
    const std::vector<std::int32_t> half_prefix(long_toks.begin(), long_toks.begin() + 6);
    std::vector<std::int32_t> tmp_gen;
    backend_tier.generate_request(ingine::model::BackendRequest{ingine::model::Prompt{half_prefix, {}}, {}, {}, false},
                                  4, greedy, {}, [&](std::span<const std::int32_t> toks) {
                                    tmp_gen.insert(tmp_gen.end(), toks.begin(), toks.end());
                                    return true;
                                  });
    // Roll back from len > 6 to prefix len 6 (saved at end of half_prefix prefill) and continue remaining 6 tokens
    auto& live_sess = backend_tier.live_session();
    const std::size_t committed_before_restore = live_sess.committed_tokens().size();
    const std::size_t restorable = live_sess.restorable_prefix_len(6);
    const bool restore_ok = live_sess.try_restore_prefix(6);
    const std::uint64_t restored_bytes = live_sess.last_restored_bytes();
    report.budget.ckpt_restored_bytes = restored_bytes;
    check(committed_before_restore > 6 && restorable == 6 && restore_ok && restored_bytes > 0,
          "#827 real checkpoint rollback from len " + std::to_string(committed_before_restore) + " to 6 succeeds");
    const std::vector<float> cont_logits =
        backend_tier.runner().forward_chunk_last_logits(std::span<const std::int32_t>(long_toks).subspan(6));
    report.budget.post_ckpt_restore_bitwise_equal = bitwise_equal_f32(full_last, cont_logits);
    check(report.budget.post_ckpt_restore_bitwise_equal, "#827 checkpoint continuation bitwise identical");

    // 2F: Worker-thread CUDA device binding & restoration (ChatServer/Tandem multi-GPU guard)
    // Run before 2E because 2E intentionally mutates synth-00001-of-00002.gguf on disk.
    {
      const int worker_target_dev = (dev_count > 1) ? 1 : 0;
      Glm5RuntimeBackendConfig cfg_worker = cfg_hot;
      cfg_worker.device_id = worker_target_dev;
      Glm5RuntimeBackend be_worker(syn_cfg, syn_gguf, ckpt, cfg_worker);

      bool worker_ok = false;
      std::string worker_err;
      std::thread worker([&]() {
        try {
          if (cudaSetDevice(0) != cudaSuccess) {
            worker_err = "worker cudaSetDevice(0) failed";
            return;
          }
          be_worker.reset_session();
          std::vector<std::int32_t> gen_w;
          be_worker.generate_request(ingine::model::BackendRequest{ingine::model::Prompt{prompt, {}}, {}, {}, false},
                                     4, greedy, {}, [&](std::span<const std::int32_t> toks) {
                                       gen_w.insert(gen_w.end(), toks.begin(), toks.end());
                                       return true;
                                     });
          if (gen_w != gen_hot) {
            worker_err = "worker thread generate_request tokens mismatch";
            return;
          }
          std::vector<float> logits_w;
          be_worker.evaluate_teacher_forced(prompt, cap_prompt_last, false,
                                            [&](const ingine::model::LogitStep& st) {
                                              logits_w.assign(st.logits.begin(), st.logits.end());
                                            });
          if (logits_w.size() != static_cast<std::size_t>(syn_cfg.vocab_size)) {
            worker_err = "worker thread evaluate_teacher_forced logits size mismatch";
            return;
          }
          auto sess = be_worker.create_session();
          if (!sess) {
            worker_err = "worker create_session returned null";
            return;
          }
          sess->reset();
          sess.reset();
          (void)be_worker.acquire_session(0);
          be_worker.release_session(0);
          (void)be_worker.evict_caches(0);
          be_worker.park_weights();
          int dev_after = -1;
          if (cudaGetDevice(&dev_after) != cudaSuccess || dev_after != 0) {
            worker_err = "worker thread device was not restored to 0";
            return;
          }
          worker_ok = true;
        } catch (const std::exception& ex) {
          worker_err = std::string("worker exception: ") + ex.what();
        }
      });
      worker.join();
      check(worker_ok,
            worker_ok ? ("worker-thread Glm5ScopedCudaDeviceGuard binds device " + std::to_string(worker_target_dev) +
                         " and restores caller device 0")
                      : worker_err);
    }

    // 2G: Security & isolation invariants (allow_unverified never forges PinnedVerified; cache_namespace + root_prefix_tokens)
    {
      auto unv_gguf = std::make_shared<Glm5GgufSet>(tg.dir);
      Glm5VerifiedCheckpoint unv_ckpt;
      unv_ckpt.shard_count = static_cast<std::uint32_t>(unv_gguf->shards().size());
      unv_ckpt.source_format = "gguf";
      unv_ckpt.weight_backing = Glm5WeightBacking::DiskBackedOpenSet;
      unv_ckpt.verified = false;
      Glm5RuntimeBackendConfig cfg_unv = cfg_hot;
      cfg_unv.allow_unverified = true;
      cfg_unv.prefix_cache = true;  // must be forced off when allow_unverified=true
      Glm5RuntimeBackend be_unv(syn_cfg, unv_gguf, unv_ckpt, cfg_unv);
      check(be_unv.state_identity().checkpoint.verification_level == ingine::model::VerificationLevel::Unverified &&
                !be_unv.state_identity().checkpoint.shard_digests_verified &&
                !be_unv.capabilities().supports_prefix_cache &&
                !be_unv.state_identity().is_reusable_with(be_unv.state_identity()),
            "allow_unverified stays VerificationLevel::Unverified with prefix-cache disabled");
      const auto unv_st1 = be_unv.generate(ingine::model::Prompt{prompt, {}, 0, "anthropic:unv", false}, 2, greedy, {}, {}, {});
      const auto unv_st2 = be_unv.generate(ingine::model::Prompt{prompt, {}, 0, "anthropic:unv", false}, 2, greedy, {}, {}, {});
      check(unv_st1.reused_tokens == 0 && unv_st2.reused_tokens == 0,
            "allow_unverified never reuses cached prefixes across calls");

      // Scoped namespace reuse + root-prefix checkpoint + cross-namespace isolation
      Glm5RuntimeBackendConfig cfg_ns = cfg_hot;
      cfg_ns.prefix_cache = true;
      Glm5RuntimeBackend be_ns(syn_cfg, syn_gguf, ckpt, cfg_ns);
      check(be_ns.model_family() == "glm_flash" && be_ns.loop_passes() == 1,
            "Glm5RuntimeBackend reports model_family == glm_flash and loop_passes == 1");
      const int root_len = std::max(2, static_cast<int>(prompt.size()) / 2);
      const auto st_a1 = be_ns.generate(ingine::model::Prompt{prompt, {}, root_len, "anthropic:tenantA", false}, 2, greedy, {}, {}, {});
      std::vector<std::int32_t> prompt_a2(prompt.begin(), prompt.begin() + root_len);
      prompt_a2.push_back((prompt.back() + 7) % syn_cfg.vocab_size);
      prompt_a2.push_back((prompt.back() + 11) % syn_cfg.vocab_size);
      const auto st_a2 = be_ns.generate(ingine::model::Prompt{prompt_a2, {}, root_len, "anthropic:tenantA", false}, 2, greedy, {}, {}, {});
      const auto st_b1 = be_ns.generate(ingine::model::Prompt{prompt_a2, {}, root_len, "anthropic:tenantB", false}, 2, greedy, {}, {}, {});
      check(st_a1.reused_tokens == 0 && st_a2.reused_tokens == root_len && st_b1.reused_tokens == 0,
            "scoped cache_namespace reuses pinned root_prefix_tokens within tenantA and isolates tenantB");
    }

    // 2H: Phase-3 fast kernels — bitwise parity (parallel radix DSA select, tiled linear, grouped MoE, no-logits prefill)
    {
      // 2H.1: Parallel radix-select + bitonic-sort dsa_select_cells vs CPU exact selection sort at pos=15000 (with ties)
      constexpr int T_SEL = 8;
      constexpr int POS0_SEL = 15000;
      constexpr int KPOOL_SEL = 4;
      constexpr int TOPK_SEL = 2048;
      constexpr int TOT_POOLS_SEL = (POS0_SEL + T_SEL) / KPOOL_SEL;
      constexpr int MAX_CELLS_SEL = TOPK_SEL + KPOOL_SEL;
      std::mt19937 sel_rng(185801);
      std::vector<float> h_scores(static_cast<std::size_t>(T_SEL) * TOT_POOLS_SEL);
      for (int t = 0; t < T_SEL; ++t) {
        for (int p = 0; p < TOT_POOLS_SEL; ++p) {
          // Deliberate exact ties (including -0.0f / +0.0f and quantized values) to test tie-breaking
          const int bucket = static_cast<int>(sel_rng() % 200);
          if (bucket == 0) h_scores[t * TOT_POOLS_SEL + p] = -0.0f;
          else if (bucket == 1) h_scores[t * TOT_POOLS_SEL + p] = 0.0f;
          else if (bucket < 20) h_scores[t * TOT_POOLS_SEL + p] = 3.5f;  // heavy tie band
          else h_scores[t * TOT_POOLS_SEL + p] = static_cast<float>(bucket - 50) * 0.25f;
        }
      }
      float* d_sc = nullptr;
      std::int32_t* d_cc = nullptr;
      std::int32_t* d_ci = nullptr;
      CUDA_OK(cudaMalloc(&d_sc, h_scores.size() * sizeof(float)));
      CUDA_OK(cudaMalloc(&d_cc, T_SEL * sizeof(std::int32_t)));
      CUDA_OK(cudaMalloc(&d_ci, static_cast<std::size_t>(T_SEL) * MAX_CELLS_SEL * sizeof(std::int32_t)));
      CUDA_OK(cudaMemcpy(d_sc, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));
      glm5_cuda_dsa_select_cells(d_sc, nullptr, d_cc, d_ci, POS0_SEL, T_SEL, TOT_POOLS_SEL, KPOOL_SEL, TOPK_SEL, true,
                                 MAX_CELLS_SEL, nullptr);
      CUDA_OK(cudaDeviceSynchronize());
      std::vector<std::int32_t> g_cc(T_SEL);
      std::vector<std::int32_t> g_ci(static_cast<std::size_t>(T_SEL) * MAX_CELLS_SEL);
      CUDA_OK(cudaMemcpy(g_cc.data(), d_cc, T_SEL * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
      CUDA_OK(cudaMemcpy(g_ci.data(), d_ci, g_ci.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
      cudaFree(d_sc); cudaFree(d_cc); cudaFree(d_ci);

      bool sel_exact = true;
      for (int t = 0; t < T_SEL && sel_exact; ++t) {
        const int abs_pos = POS0_SEL + t;
        const int n_vis = (abs_pos + 1) / KPOOL_SEL;
        const int take = std::min(n_vis, TOPK_SEL / KPOOL_SEL);
        std::vector<int> idx(n_vis);
        std::iota(idx.begin(), idx.end(), 0);
        const float* sc = h_scores.data() + static_cast<std::size_t>(t) * TOT_POOLS_SEL;
        std::partial_sort(idx.begin(), idx.begin() + take, idx.end(), [&](int a, int b) {
          if (sc[a] != sc[b]) return sc[a] > sc[b];
          return a < b;
        });
        std::vector<std::int32_t> ref_cells;
        for (int s = 0; s < take; ++s) {
          for (int m = 0; m < KPOOL_SEL; ++m) ref_cells.push_back(idx[s] * KPOOL_SEL + m);
        }
        for (int c = n_vis * KPOOL_SEL; c <= abs_pos; ++c) ref_cells.push_back(c);
        if (g_cc[t] != static_cast<std::int32_t>(ref_cells.size())) sel_exact = false;
        for (std::size_t i = 0; i < ref_cells.size() && sel_exact; ++i) {
          if (g_ci[static_cast<std::size_t>(t) * MAX_CELLS_SEL + i] != ref_cells[i]) sel_exact = false;
        }
      }
      check(sel_exact, "Phase-3 parallel radix-select dsa_select_cells matches CPU exact top-k + ties at pos=15000");

      // 2H.2: Tiled linear_quant T=1 vs T=19 bitwise identity across IQ1_S, IQ2_XXS, Q4_K, Q6_K, Q8_0
      bool lin_exact = true;
      constexpr int LT = 19, LOUT = 48, LIN = 512;
      std::vector<float> hx(LT * LIN);
      for (int i = 0; i < LT * LIN; ++i) hx[i] = static_cast<float>((i % 29) - 14) * 0.03125f;
      float *dlx = nullptr, *dly_bat = nullptr, *dly_one = nullptr;
      CUDA_OK(cudaMalloc(&dlx, hx.size() * sizeof(float)));
      CUDA_OK(cudaMalloc(&dly_bat, static_cast<std::size_t>(LT) * LOUT * sizeof(float)));
      CUDA_OK(cudaMalloc(&dly_one, static_cast<std::size_t>(LT) * LOUT * sizeof(float)));
      CUDA_OK(cudaMemcpy(dlx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
      for (std::uint32_t tid_q : {19u, 16u, 12u, 14u, 8u}) {
        const auto raw_w = make_valid_random_blocks(tid_q, static_cast<std::uint64_t>(LOUT) * LIN, sel_rng);
        void* dlw = nullptr;
        CUDA_OK(cudaMalloc(&dlw, raw_w.size()));
        CUDA_OK(cudaMemcpy(dlw, raw_w.data(), raw_w.size(), cudaMemcpyHostToDevice));
        glm5_cuda_linear_quant(tid_q, dlw, dlx, dly_bat, LT, LOUT, LIN, nullptr);
        for (int t = 0; t < LT; ++t) {
          glm5_cuda_linear_quant(tid_q, dlw, dlx + static_cast<std::size_t>(t) * LIN,
                                 dly_one + static_cast<std::size_t>(t) * LOUT, 1, LOUT, LIN, nullptr);
        }
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> y_bat(LT * LOUT), y_one(LT * LOUT);
        CUDA_OK(cudaMemcpy(y_bat.data(), dly_bat, y_bat.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(y_one.data(), dly_one, y_one.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (!bitwise_equal_f32(y_bat, y_one)) lin_exact = false;
        cudaFree(dlw);
      }
      cudaFree(dlx); cudaFree(dly_bat); cudaFree(dly_one);
      check(lin_exact, "Phase-3 tiled linear_quant T=19 matches T=1 bitwise across IQ1_S/IQ2_XXS/Q4_K/Q6_K/Q8_0");

      // 2H.3: GPU-resident grouped MoE vs ungrouped indexed MoE bitwise identity on IQ1_S (T=33, 16E, k=4)
      constexpr int MT = 33, MH = 512, MFF = 256, ME = 16, MK = 4;
      const std::size_t mg_eb = (static_cast<std::size_t>(MFF) * MH / 256u) * 50u;
      const std::size_t md_eb = (static_cast<std::size_t>(MH) * MFF / 256u) * 50u;
      const auto mg_raw = make_valid_random_blocks(19u, static_cast<std::uint64_t>(ME) * MFF * MH, sel_rng);
      const auto mu_raw = make_valid_random_blocks(19u, static_cast<std::uint64_t>(ME) * MFF * MH, sel_rng);
      const auto md_raw = make_valid_random_blocks(19u, static_cast<std::uint64_t>(ME) * MH * MFF, sel_rng);
      std::uint8_t *dmg = nullptr, *dmu = nullptr, *dmd = nullptr;
      CUDA_OK(cudaMalloc(&dmg, mg_raw.size())); CUDA_OK(cudaMalloc(&dmu, mu_raw.size())); CUDA_OK(cudaMalloc(&dmd, md_raw.size()));
      CUDA_OK(cudaMemcpy(dmg, mg_raw.data(), mg_raw.size(), cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(dmu, mu_raw.data(), mu_raw.size(), cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(dmd, md_raw.data(), md_raw.size(), cudaMemcpyHostToDevice));
      std::vector<const void*> hmgp(ME), hmup(ME), hmdp(ME);
      for (int e = 0; e < ME; ++e) {
        hmgp[e] = dmg + static_cast<std::size_t>(e) * mg_eb;
        hmup[e] = dmu + static_cast<std::size_t>(e) * mg_eb;
        hmdp[e] = dmd + static_cast<std::size_t>(e) * md_eb;
      }
      void **dmgp = nullptr, **dmup = nullptr, **dmdp = nullptr;
      CUDA_OK(cudaMalloc(&dmgp, ME * sizeof(void*))); CUDA_OK(cudaMalloc(&dmup, ME * sizeof(void*))); CUDA_OK(cudaMalloc(&dmdp, ME * sizeof(void*)));
      CUDA_OK(cudaMemcpy(dmgp, hmgp.data(), ME * sizeof(void*), cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(dmup, hmup.data(), ME * sizeof(void*), cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(dmdp, hmdp.data(), ME * sizeof(void*), cudaMemcpyHostToDevice));

      std::vector<float> hmx(MT * MH), hmw(MT * MK);
      std::vector<std::int32_t> hmtk(MT * MK);
      for (int i = 0; i < MT * MH; ++i) hmx[i] = static_cast<float>((i % 23) - 11) * 0.0625f;
      for (int t = 0; t < MT; ++t) {
        for (int i = 0; i < MK; ++i) {
          hmtk[t * MK + i] = static_cast<std::int32_t>((t * 5 + i * 3) % ME);
          hmw[t * MK + i] = 0.25f + 0.05f * static_cast<float>(i);
        }
      }
      float *dmx = nullptr, *dmw = nullptr, *dmeh_i = nullptr, *dmeh_g = nullptr, *dmo_i = nullptr, *dmo_g = nullptr, *dmslots = nullptr;
      std::int32_t *dmtk = nullptr, *dmtiles = nullptr, *dmtot = nullptr, *dmstok = nullptr, *dmsti = nullptr;
      const int mmax_t = glm5_cuda_moe_group_max_tiles(MT, MK, ME, kGlm5MoeGroupTileT);
      CUDA_OK(cudaMalloc(&dmx, hmx.size() * sizeof(float)));
      CUDA_OK(cudaMalloc(&dmw, hmw.size() * sizeof(float)));
      CUDA_OK(cudaMalloc(&dmtk, hmtk.size() * sizeof(std::int32_t)));
      CUDA_OK(cudaMalloc(&dmeh_i, static_cast<std::size_t>(MT) * MK * MFF * sizeof(float)));
      CUDA_OK(cudaMalloc(&dmeh_g, static_cast<std::size_t>(MT) * MK * MFF * sizeof(float)));
      CUDA_OK(cudaMalloc(&dmo_i, static_cast<std::size_t>(MT) * MH * sizeof(float)));
      CUDA_OK(cudaMalloc(&dmo_g, static_cast<std::size_t>(MT) * MH * sizeof(float)));
      CUDA_OK(cudaMalloc(&dmslots, static_cast<std::size_t>(MT) * MK * MH * sizeof(float)));
      CUDA_OK(cudaMalloc(&dmtiles, static_cast<std::size_t>(mmax_t) * 3u * sizeof(std::int32_t)));
      CUDA_OK(cudaMalloc(&dmtot, sizeof(std::int32_t)));
      CUDA_OK(cudaMalloc(&dmstok, hmtk.size() * sizeof(std::int32_t)));
      CUDA_OK(cudaMalloc(&dmsti, hmtk.size() * sizeof(std::int32_t)));
      CUDA_OK(cudaMemcpy(dmx, hmx.data(), hmx.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(dmw, hmw.data(), hmw.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(dmtk, hmtk.data(), hmtk.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

      glm5_cuda_moe_gate_up_swiglu_indexed(dmx, dmtk, dmgp, dmup, 19u, 19u, dmeh_i, MT, MH, MK, MFF, 7.0f, nullptr);
      glm5_cuda_moe_down_accum_indexed(dmeh_i, dmtk, dmw, dmdp, 19u, dmo_i, MT, MH, MK, MFF, nullptr);

      glm5_cuda_moe_group_tokens(dmtk, MT, MK, ME, kGlm5MoeGroupTileT, dmtiles, dmtot, dmstok, dmsti, nullptr);
      glm5_cuda_moe_gate_up_swiglu_grouped(dmx, dmgp, dmup, 19u, 19u, dmtiles, dmtot, mmax_t, dmstok, dmsti, dmeh_g,
                                           MH, MK, MFF, 7.0f, nullptr);
      glm5_cuda_moe_down_grouped(dmeh_g, dmw, dmdp, 19u, dmtiles, dmtot, mmax_t, dmsti, dmslots, dmo_g, MT, MH, MK,
                                 MFF, nullptr);
      CUDA_OK(cudaDeviceSynchronize());

      std::vector<float> eh_i(MT * MK * MFF), eh_g(MT * MK * MFF), mo_i(MT * MH), mo_g(MT * MH);
      CUDA_OK(cudaMemcpy(eh_i.data(), dmeh_i, eh_i.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_OK(cudaMemcpy(eh_g.data(), dmeh_g, eh_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_OK(cudaMemcpy(mo_i.data(), dmo_i, mo_i.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_OK(cudaMemcpy(mo_g.data(), dmo_g, mo_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
      check(bitwise_equal_f32(eh_i, eh_g) && bitwise_equal_f32(mo_i, mo_g),
            "Phase-3 GPU-grouped IQ1_S MoE (T=33) matches ungrouped indexed MoE bitwise");

      cudaFree(dmg); cudaFree(dmu); cudaFree(dmd); cudaFree(dmgp); cudaFree(dmup); cudaFree(dmdp);
      cudaFree(dmx); cudaFree(dmw); cudaFree(dmtk); cudaFree(dmeh_i); cudaFree(dmeh_g);
      cudaFree(dmo_i); cudaFree(dmo_g); cudaFree(dmslots); cudaFree(dmtiles); cudaFree(dmtot);
      cudaFree(dmstok); cudaFree(dmsti);

      // 2H.4: forward_chunk_no_logits + forward_chunk_last_logits matches single-chunk forward_chunk_last_logits bitwise
      // (both unequal 2-chunk split and pre-warmed 4x equal-size multi-chunk split with zero scratch realloc)
      backend_hot.runner().reset();
      const std::vector<float> one_shot_logits = backend_hot.runner().forward_chunk_last_logits(long_toks);
      backend_hot.runner().reset();
      backend_hot.runner().forward_chunk_no_logits(std::span<const std::int32_t>(long_toks).first(5));
      const std::vector<float> split_logits =
          backend_hot.runner().forward_chunk_last_logits(std::span<const std::int32_t>(long_toks).subspan(5));
      check(bitwise_equal_f32(one_shot_logits, split_logits),
            "Phase-3 forward_chunk_no_logits intermediate prefill matches single-chunk logits bitwise");

      backend_hot.runner().reset();
      const auto res_before_warm = backend_hot.residency_report();
      const auto long_span = std::span<const std::int32_t>(long_toks);
      backend_hot.runner().forward_chunk_no_logits(long_span.subspan(0, 3));
      backend_hot.runner().forward_chunk_no_logits(long_span.subspan(3, 3));
      backend_hot.runner().forward_chunk_no_logits(long_span.subspan(6, 3));
      const std::vector<float> warm_4chunk_logits =
          backend_hot.runner().forward_chunk_last_logits(long_span.subspan(9, 3));
      const auto res_after_warm = backend_hot.residency_report();
      check(bitwise_equal_f32(one_shot_logits, warm_4chunk_logits) &&
                res_after_warm.cache_device_bytes == res_before_warm.cache_device_bytes,
            "Phase-3 warm 4-chunk forward_chunk_no_logits (zero scratch realloc) matches one-shot bitwise");
    }

    // 2E: In-place mutation fail-closed on runtime backend
    {
      std::ofstream app(tg.dir / "synth-00001-of-00002.gguf", std::ios::binary | std::ios::app);
      char z = 0;
      app.write(&z, 1);
      app.flush();
    }
    bool threw_mut = false;
    try {
      (void)backend_tier.generate_request(ingine::model::BackendRequest{ingine::model::Prompt{prompt, {}}, {}, {}, false},
                                          1, greedy, {}, {});
    } catch (const std::exception&) {
      threw_mut = true;
    }
    check(threw_mut, "Glm5RuntimeBackend fails closed after shard mutation");

    report.suite2_tier_and_park.passed = (g_failures == fail_before_s2);
  } catch (const std::exception& ex) {
    ++g_failures;
    std::cerr << "FAIL (Suite 1/2 exception): " << ex.what() << "\n";
  }

  // =========================================================================
  // Suite 3: Real Quantized GLM-5.3-Flash End-to-End (Maya-XS / RCO-152E)
  // =========================================================================
  if (mode != "synthetic") {
    report.suite3_real_model.ran = true;
    const int fail_before_s3 = g_failures;
    // Suite 3 must independently verify park/evict/rollback/prefix-cache/budget gates on real weights.
    report.budget.post_park_freed_bytes = 0;
    report.budget.post_park_bitwise_equal = false;
    report.budget.post_evict_bitwise_equal = false;
    report.budget.post_ckpt_restore_bitwise_equal = false;
    report.budget.ckpt_restored_bytes = 0;
    report.budget.cache_on_off_greedy_equal = false;
    report.budget.cache_on_off_full_logits_bitwise_equal = false;
    report.budget.vram_budget_enforced = false;
    report.budget.vram_preflight_fits = false;
    report.budget.vram_peak_bytes = 0;
    report.budget.constrained_tier_expected = false;
    report.budget.constrained_tier_verified = false;
    report.budget.reader_wait_events = 0;
    report.throughput.logit_std_min = 0.0;
    report.throughput.reference_parity_checked = false;
    try {
      if (model_path.empty()) {
        throw std::invalid_argument("--model is required when --mode != synthetic");
      }
      if (decode_tokens <= 0) {
        throw std::invalid_argument("--decode-tokens must be positive");
      }
      if (!diagnostic_smoke && decode_tokens < 64) {
        throw std::invalid_argument("--decode-tokens must be >= 64 unless --diagnostic-smoke is specified");
      }
      if (expect_tier_mode != "auto" && expect_tier_mode != "all-hot" && expect_tier_mode != "constrained") {
        throw std::invalid_argument("--expect-tier-mode must be auto|all-hot|constrained");
      }
      if (max_ctx < std::max(68, 65 + decode_tokens)) {
        throw std::invalid_argument("--max-ctx must be >= max(68, 65 + decode_tokens)");
      }
      const std::string prof_name = (mode == "maya-xs")
                                        ? "maya_xs_iq1_s"
                                        : (mode == "rco-152e") ? "rco_152e_iq2_xxs" : mode;
      const Glm5Phase2PinProfile pin =
          preflight_pin.has_value() ? *preflight_pin : load_phase2_pin_profile(pin_json, prof_name);

      auto real_gguf = preflight_gguf ? preflight_gguf : std::make_shared<Glm5GgufSet>(model_path);
      const auto t_pin0 = std::chrono::steady_clock::now();
      const auto manifest_sha = pin.verify_gguf_set(*real_gguf);
      const double pin_verify_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pin0).count();
      report.checkpoint_pin_verified = true;
      report.manifest_sha256 = sha256_to_hex(manifest_sha);

      const Glm5Config real_cfg =
          preflight_cfg.has_value() ? *preflight_cfg : Glm5Config::from_gguf_metadata(real_gguf->metadata());
      if (!preflight_cfg.has_value()) {
        validate_glm5_gguf_tensors(real_cfg, *real_gguf);
      }
      const auto ckpt = Glm5VerifiedCheckpoint::from_verified_digest(
          real_gguf->verified_manifest_sha256(), static_cast<std::uint32_t>(real_gguf->shards().size()), "gguf",
          Glm5WeightBacking::DiskBackedOpenSet);
      check(ckpt.manifest_sha256 == manifest_sha, "Suite 3 verified checkpoint manifest matches verify_gguf_set");

      std::optional<Glm5Phase2ReferenceBundle> ref_bundle;
      if (!reference_manifest_path.empty()) {
        ref_bundle = load_and_verify_phase2_reference_bundle(reference_manifest_path, report.manifest_sha256);
        report.reference.bundle_bound = true;
        report.reference.runtime_id = ref_bundle->runtime_id;
        report.reference.oracle_revision = ref_bundle->oracle_revision;
        report.reference.tokenizer_sha256 = ref_bundle->tokenizer_sha256;
        report.reference.prompt_ids_sha256 = ref_bundle->prompt_ids_sha256;
        report.reference.positions_checked = ref_bundle->positions_checked;
        report.reference.reference_logits_sha256 = ref_bundle->reference_logits_sha256;
        report.reference.reference_routing_sha256 = ref_bundle->reference_routing_sha256;
        report.reference.moe_routing_probes_checked = ref_bundle->moe_routing_probes_checked;
        report.reference.routing_scores_bound = ref_bundle->has_routing_scores;
        report.reference.routing_tie_rule = ref_bundle->routing_tie_rule;
        report.reference.routing_tie_epsilon = ref_bundle->routing_tie_epsilon;
        report.reference.routing_tie_margin_max = ref_bundle->routing_tie_margin_max;
        report.reference.reference_routing_scores_sha256 = ref_bundle->reference_routing_scores_sha256;
        custom_prompt_ids = ref_bundle->prompt_ids;
        reference_logits_path = ref_bundle->reference_logits_path;
      }

      std::string kv_cache_mode;
      Glm5IndexerFormat idx_fmt = Glm5IndexerFormat::BF16;
      const Glm5KvFormat kv_fmt = parse_kv_mode_arg(kv_mode_arg, kv_cache_mode, idx_fmt);

      std::uint64_t budget_limit_bytes = 0;
      if (vram_budget_mb > 0) {
        budget_limit_bytes = static_cast<std::uint64_t>(vram_budget_mb) << 20;
      } else if (vram_budget_mb == 0) {
        throw std::invalid_argument("--vram-budget-mb must be positive");
      } else {
        std::size_t free_b = 0;
        std::size_t total_b = 0;
        CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
        budget_limit_bytes = (static_cast<std::uint64_t>(free_b) * 95ull) / 100ull;
      }

      const int eff_prefill_chunk = std::min(64, max_ctx);
      const std::uint64_t warm_bytes =
          (warm_ram_mb >= 0) ? (static_cast<std::uint64_t>(warm_ram_mb) << 20) : 0ull;
      const std::uint64_t lru_bytes =
          (lru_vram_mb >= 0) ? (static_cast<std::uint64_t>(lru_vram_mb) << 20) : (256ull << 20);

      const Glm5VramPreflightPlan plan = compute_glm5_vram_preflight(
          real_cfg, *real_gguf, max_ctx, eff_prefill_chunk, kv_fmt, idx_fmt, budget_limit_bytes,
          warm_bytes, lru_bytes, 0, expert_profile_path);
      report.budget.vram_budget_limit_bytes = plan.vram_budget_limit_bytes;
      report.budget.vram_preflight_fixed_bytes = plan.fixed_non_expert_bytes;
      report.budget.vram_preflight_state_bytes = plan.session_state_bytes;
      report.budget.vram_preflight_scratch_bytes = plan.peak_scratch_bytes;
      report.budget.vram_preflight_min_lru_bytes = plan.min_lru_vram_bytes;
      report.budget.vram_preflight_planned_total_bytes = plan.planned_total_vram_bytes;
      report.budget.vram_preflight_fits = plan.fits_within_budget;
      check(plan.fits_within_budget,
            "Suite 3 VRAM preflight fits limit=" + std::to_string(plan.vram_budget_limit_bytes) +
                " planned=" + std::to_string(plan.planned_total_vram_bytes) + " reason=" + plan.failure_reason);
      if (!plan.fits_within_budget) {
        throw std::runtime_error("Suite 3 VRAM preflight failed: " + plan.failure_reason);
      }
      if (expect_tier_mode == "constrained") {
        report.budget.constrained_tier_expected = true;
        check(plan.planned_hot_experts > 0 && plan.planned_warm_experts > 0 && plan.planned_cold_experts > 0,
              "Suite 3 constrained preflight places HOT, WARM, and COLD experts");
      } else if (expect_tier_mode == "all-hot") {
        check(plan.planned_warm_experts == 0 && plan.planned_cold_experts == 0,
              "Suite 3 all-hot preflight leaves zero WARM/COLD experts");
      }

      Glm5RuntimeBackendConfig bcfg;
      bcfg.max_ctx = max_ctx;
      bcfg.prefill_chunk = eff_prefill_chunk;
      bcfg.kv_cache_mode = kv_cache_mode;
      bcfg.indexer_format = idx_fmt;
      bcfg.use_quantized_weights = true;
      bcfg.tier_config.expert_profile_path = expert_profile_path;
      bcfg.tier_config.warm_ram_budget_bytes = warm_bytes;
      bcfg.tier_config.lru_vram_budget_bytes = plan.planned_lru_vram_bytes;
      bcfg.tier_config.min_lru_slots = plan.planned_lru_slots;
      bcfg.tier_config.hot_vram_budget_bytes =
          (hot_vram_mb >= 0) ? (static_cast<std::uint64_t>(hot_vram_mb) << 20) : plan.planned_hot_vram_bytes;

      const auto t_load0 = std::chrono::steady_clock::now();
      Glm5RuntimeBackend backend(real_cfg, real_gguf, ckpt, bcfg);
      const double backend_load_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

      if (!causal_replay_only) {
      // Deterministic token sequence (or --prompt-ids / --reference-manifest override) valid across GLM vocabulary
      std::vector<std::int32_t> eval_tokens;
      if (!custom_prompt_ids.empty()) {
        if (custom_prompt_ids.size() < 65 || custom_prompt_ids.size() > static_cast<std::size_t>(max_ctx)) {
          throw std::invalid_argument("--prompt-ids length must be within [65, max_ctx]");
        }
        for (std::int32_t tok : custom_prompt_ids) {
          if (tok < 0 || tok >= real_cfg.vocab_size) {
            throw std::out_of_range("--prompt-ids contains out-of-vocab token id");
          }
        }
        eval_tokens = custom_prompt_ids;
      } else {
        const int eval_len = std::min(128, max_ctx);
        eval_tokens.resize(static_cast<std::size_t>(eval_len));
        for (std::size_t i = 0; i < eval_tokens.size(); ++i) {
          eval_tokens[i] = static_cast<std::int32_t>(100 + ((i * 73 + 17) % std::max(1, real_cfg.vocab_size - 200)));
        }
      }

      const int n_eval_rows = static_cast<int>(eval_tokens.size() - 1);
      std::vector<int> cap_pos;
      cap_pos.reserve(static_cast<std::size_t>(n_eval_rows));
      for (int p = 0; p < n_eval_rows; ++p) cap_pos.push_back(p);
      std::vector<float> eval_logits(static_cast<std::size_t>(n_eval_rows) * static_cast<std::size_t>(real_cfg.vocab_size));
      backend.evaluate_teacher_forced(eval_tokens, cap_pos, false, [&](const ingine::model::LogitStep& st) {
        std::memcpy(eval_logits.data() + static_cast<std::size_t>(st.position) * real_cfg.vocab_size, st.logits.data(),
                    st.logits.size() * sizeof(float));
      });
      report.outputs.eval_logits_sha256 =
          sha256_to_hex(sha256_bytes(eval_logits.data(), eval_logits.size() * sizeof(float)));

      compute_teacher_forced_nll_and_perplexity(
          eval_logits, std::span<const std::int32_t>(eval_tokens).subspan(1), real_cfg.vocab_size,
          report.throughput.teacher_forced_nll, report.throughput.teacher_forced_perplexity,
          report.throughput.non_finite_count);
      check(report.throughput.non_finite_count == 0 && std::isfinite(report.throughput.teacher_forced_perplexity) &&
                report.throughput.teacher_forced_perplexity > 0.0,
            "Suite 3 finite teacher-forced perplexity");

      report.throughput.logit_std_min =
          compute_min_logit_row_std(eval_logits, n_eval_rows, real_cfg.vocab_size);
      check(std::isfinite(report.throughput.logit_std_min) && report.throughput.logit_std_min > 0.1,
            "Suite 3 non-degenerate logit distribution (logit_std_min=" +
                std::to_string(report.throughput.logit_std_min) + ")");

      bool nl_non_monotonic_drift_ok = true;
      if (!reference_logits_path.empty()) {
        const std::vector<float> ref_raw = read_f32_file_strict(reference_logits_path);
        const std::size_t expected_prev = static_cast<std::size_t>(n_eval_rows) * real_cfg.vocab_size;
        const std::size_t expected_full = eval_tokens.size() * static_cast<std::size_t>(real_cfg.vocab_size);
        if (ref_raw.size() != expected_prev && ref_raw.size() != expected_full) {
          throw std::invalid_argument("--reference-logits float count does not match (eval_len-1)*vocab or eval_len*vocab");
        }
        const std::span<const float> ref_prev_span(ref_raw.data(), expected_prev);
        compute_reference_logit_parity(
            eval_logits, ref_prev_span, n_eval_rows, real_cfg.vocab_size,
            report.throughput.ref_median_abs_diff, report.throughput.ref_min_cosine, report.throughput.ref_kl_p99,
            report.throughput.greedy_top1_agreement);
        nl_non_monotonic_drift_ok = evaluate_non_monotonic_logit_drift(
            eval_logits, ref_prev_span, n_eval_rows, real_cfg.vocab_size,
            report.reference.nl_first_half_mean_abs_diff, report.reference.nl_second_half_mean_abs_diff, 2.0);
        report.throughput.reference_parity_checked = true;
        report.reference.positions_checked = n_eval_rows;
        report.reference.got_logits_sha256 = report.outputs.eval_logits_sha256;
        if (report.reference.reference_logits_sha256.empty()) {
          report.reference.reference_logits_sha256 =
              sha256_to_hex(sha256_bytes(ref_raw.data(), expected_prev * sizeof(float)));
        }
        check(std::isfinite(report.throughput.ref_median_abs_diff) && report.throughput.ref_median_abs_diff < 1.5 &&
                  std::isfinite(report.throughput.ref_min_cosine) && report.throughput.ref_min_cosine > 0.65 &&
                  nl_non_monotonic_drift_ok,
              "Suite 3 quantized logit parity vs external reference (med_abs=" +
                  std::to_string(report.throughput.ref_median_abs_diff) +
                  " min_cos=" + std::to_string(report.throughput.ref_min_cosine) +
                  " half1=" + std::to_string(report.reference.nl_first_half_mean_abs_diff) +
                  " half2=" + std::to_string(report.reference.nl_second_half_mean_abs_diff) + ")");
      }

      std::vector<std::int32_t> captured_got_topk;
      std::vector<float> captured_got_rscores;
      int captured_routing_probes = 0;
      if (ref_bundle.has_value()) {
        const int n_moe = real_cfg.num_moe_layers();
        const int k_used = real_cfg.n_expert_used;
        const int probes = ref_bundle->moe_routing_probes_checked;
        if (probes > n_eval_rows) {
          throw std::invalid_argument("reference bundle moe_routing_probes_checked exceeds eval rows");
        }
        const std::vector<std::int32_t> ref_topk = read_i32_file_strict(
            ref_bundle->reference_routing_path,
            static_cast<std::size_t>(probes) * static_cast<std::size_t>(n_moe) * static_cast<std::size_t>(k_used));
        std::vector<float> ref_rscores;
        std::vector<float> got_rscores;
        if (ref_bundle->has_routing_scores) {
          const std::size_t sc_elems =
              static_cast<std::size_t>(probes) * static_cast<std::size_t>(n_moe) * static_cast<std::size_t>(real_cfg.n_expert);
          ref_rscores = read_f32_file_strict(ref_bundle->reference_routing_scores_path, sc_elems);
          got_rscores.assign(sc_elems, std::numeric_limits<float>::quiet_NaN());
        }
        std::vector<std::int32_t> got_topk(ref_topk.size(), -1);
        backend.reset_session();
        int done = 0;
        while (done < probes) {
          const int chunk = std::min(eff_prefill_chunk, probes - done);
          Glm5ForwardTrace rtrace;
          (void)backend.runner().forward_chunk(
              std::span<const std::int32_t>(eval_tokens.data() + done, static_cast<std::size_t>(chunk)), &rtrace);
          int moe_idx = 0;
          for (int il = 0; il < real_cfg.n_layers; ++il) {
            if (real_cfg.is_dense_ffn_layer(il)) continue;
            const auto& vec = rtrace.int_seams.at("ffn_moe_topk-" + std::to_string(il));
            const std::vector<float>* sc_vec =
                ref_bundle->has_routing_scores ? &rtrace.seams.at("ffn_moe_probs_biased-" + std::to_string(il)) : nullptr;
            for (int t = 0; t < chunk; ++t) {
              const std::size_t p = static_cast<std::size_t>(done + t);
              const std::size_t dst_off =
                  (p * static_cast<std::size_t>(n_moe) + static_cast<std::size_t>(moe_idx)) * k_used;
              const std::int32_t* g_row = vec.data() + static_cast<std::size_t>(t) * k_used;
              std::copy(g_row, g_row + k_used, got_topk.data() + dst_off);
              if (sc_vec != nullptr) {
                const std::size_t sc_off =
                    (p * static_cast<std::size_t>(n_moe) + static_cast<std::size_t>(moe_idx)) * real_cfg.n_expert;
                const float* s_row = sc_vec->data() + static_cast<std::size_t>(t) * real_cfg.n_expert;
                std::copy(s_row, s_row + real_cfg.n_expert, got_rscores.data() + sc_off);
              }
            }
            ++moe_idx;
          }
          done += chunk;
        }
        const Glm5MoeRoutingAuditSummary raudit = evaluate_moe_routing_with_ties(
            got_topk, ref_topk, got_rscores, ref_rscores, probes, n_moe, real_cfg.n_expert, k_used,
            ref_bundle->routing_tie_epsilon, ref_bundle->routing_tie_margin_max, real_cfg.n_layer_dense_lead);
        report.reference.moe_routing_checked = true;
        report.reference.got_routing_sha256 =
            sha256_to_hex(sha256_bytes(got_topk.data(), got_topk.size() * sizeof(std::int32_t)));
        report.reference.moe_routing_exact_match_rate = raudit.exact_match_rate;
        report.reference.moe_routing_tie_resolved_match_rate = raudit.tie_resolved_match_rate;
        report.reference.moe_routing_first_layer_exact_match_rate = raudit.first_layer_exact_match_rate;
        report.reference.moe_routing_first_layer_tie_resolved_match_rate = raudit.first_layer_tie_resolved_match_rate;
        report.reference.moe_routing_exact_ties_count = raudit.exact_tie_rows;
        report.reference.moe_routing_boundary_flips_count = raudit.boundary_flip_rows;
        report.reference.moe_routing_unexplained_flips_count = raudit.unexplained_flip_rows;
        report.reference.moe_routing_max_unexplained_exchange_gap = raudit.max_unexplained_exchange_gap;
        report.reference.moe_routing_first_any_flip_by_layer = raudit.first_any_flip_by_layer;
        report.reference.moe_routing_first_unexplained_flip_by_layer = raudit.first_unexplained_flip_by_layer;
        report.reference.moe_routing_first_unexplained_flip_by_pos = raudit.first_unexplained_flip_by_pos;
        report.reference.moe_routing_per_layer = raudit.per_layer_summary;
        captured_got_topk = std::move(got_topk);
        captured_got_rscores = std::move(got_rscores);
        captured_routing_probes = probes;
        const bool routing_ok = ref_bundle->has_routing_scores
                                    ? (raudit.unexplained_flip_rows == 0 && raudit.tie_resolved_match_rate == 1.0 &&
                                       raudit.exact_match_rate >= 0.99 && raudit.first_layer_tie_resolved_match_rate == 1.0)
                                    : (raudit.exact_match_rate == 1.0 && raudit.unexplained_flip_rows == 0);
        check(routing_ok,
              "Suite 3 MoE top-k routing audit vs reference (exact=" + std::to_string(raudit.exact_matched_rows) +
                  "/" + std::to_string(raudit.total_rows) + " ties=" + std::to_string(raudit.exact_tie_rows) +
                  " boundary=" + std::to_string(raudit.boundary_flip_rows) +
                  " unexplained=" + std::to_string(raudit.unexplained_flip_rows) +
                  " first_layer_exact=" + std::to_string(raudit.first_layer_exact_rows) + "/" +
                  std::to_string(raudit.first_layer_total_rows) + ")");
      }

      // #827 real checkpoint rollback from > 64 tokens to 64 vs fresh uninterrupted parity at final position
      std::vector<float> full_64_last;
      const std::vector<int> cap_last = {n_eval_rows};
      {
        backend.reset_session();
        backend.evaluate_teacher_forced(eval_tokens, cap_last, false, [&](const ingine::model::LogitStep& st) {
          full_64_last.assign(st.logits.begin(), st.logits.end());
        });
      }
      report.outputs.final_logit_row_sha256 =
          sha256_to_hex(sha256_bytes(full_64_last.data(), full_64_last.size() * sizeof(float)));

      backend.reset_session();
      ingine::model::Sampling greedy;
      greedy.temperature = 0.0f;
      const std::vector<std::int32_t> prefix64(eval_tokens.begin(), eval_tokens.begin() + 64);
      backend.generate_request(ingine::model::BackendRequest{ingine::model::Prompt{prefix64, {}}, {}, {}, false}, 4,
                               greedy, {}, {});
      auto& real_sess = backend.live_session();
      const std::size_t real_committed_before = real_sess.committed_tokens().size();
      const bool real_restore_ok = (real_sess.restorable_prefix_len(64) == 64) && real_sess.try_restore_prefix(64);
      const std::uint64_t real_restored_bytes = real_sess.last_restored_bytes();
      report.budget.ckpt_restored_bytes = real_restored_bytes;
      check(real_committed_before > 64 && real_restore_ok && real_restored_bytes > 0,
            "Suite 3 #827 real checkpoint rollback from " + std::to_string(real_committed_before) + " to 64");
      const auto cont_last = backend.runner().forward_chunk_last_logits(
          std::span<const std::int32_t>(eval_tokens).subspan(64));
      report.budget.post_ckpt_restore_bitwise_equal = bitwise_equal_f32(full_64_last, cont_last);
      check(report.budget.post_ckpt_restore_bitwise_equal, "Suite 3 #827 restore bitwise equal");

      // #836 park_weights() + post-park parity + evict_caches(1) + post-evict parity
      const auto rep_pre_park = backend.residency_report();
      backend.park_weights();
      const auto rep_post_park = backend.residency_report();
      report.budget.post_park_freed_bytes = (rep_pre_park.device_bytes > rep_post_park.device_bytes)
                                                ? (rep_pre_park.device_bytes - rep_post_park.device_bytes)
                                                : 0;
      check(report.budget.post_park_freed_bytes > 0, "Suite 3 #836 park_weights freed VRAM");
      backend.reset_session();
      backend.evaluate_teacher_forced(eval_tokens, cap_last, false, [&](const ingine::model::LogitStep& st) {
        std::vector<float> after_park(st.logits.begin(), st.logits.end());
        report.budget.post_park_bitwise_equal = bitwise_equal_f32(full_64_last, after_park);
      });
      check(report.budget.post_park_bitwise_equal, "Suite 3 post-park logits bitwise identical");

      (void)backend.evict_caches(1);
      backend.reset_session();
      backend.evaluate_teacher_forced(eval_tokens, cap_last, false, [&](const ingine::model::LogitStep& st) {
        std::vector<float> after_evict(st.logits.begin(), st.logits.end());
        report.budget.post_evict_bitwise_equal = bitwise_equal_f32(full_64_last, after_evict);
      });
      check(report.budget.post_evict_bitwise_equal, "Suite 3 post-evict logits bitwise identical");

      // #827 full-logit cache-off vs cache-on check on 65-token prompt
      const std::vector<std::int32_t> prompt_ext(eval_tokens.begin(), eval_tokens.begin() + 65);
      const std::vector<int> cap_ext_last = {64};
      std::vector<float> cold_pos64_logits;
      backend.reset_session();
      backend.evaluate_teacher_forced(prompt_ext, cap_ext_last, false, [&](const ingine::model::LogitStep& st) {
        cold_pos64_logits.assign(st.logits.begin(), st.logits.end());
      });
      backend.reset_session();
      backend.generate_request(ingine::model::BackendRequest{ingine::model::Prompt{prefix64, {}}, {}, {}, false}, 4,
                               greedy, {}, {});
      std::vector<float> cached_pos64_logits;
      backend.evaluate_teacher_forced(prompt_ext, cap_ext_last, true, [&](const ingine::model::LogitStep& st) {
        cached_pos64_logits.assign(st.logits.begin(), st.logits.end());
      });
      report.budget.cache_on_off_full_logits_bitwise_equal =
          (backend.live_session().last_restored_bytes() > 0 && !cold_pos64_logits.empty() &&
           bitwise_equal_f32(cold_pos64_logits, cached_pos64_logits));
      if (!cold_pos64_logits.empty()) {
        report.outputs.cache_on_off_full_logits_sha256 =
            sha256_to_hex(sha256_bytes(cold_pos64_logits.data(), cold_pos64_logits.size() * sizeof(float)));
      }
      check(report.budget.cache_on_off_full_logits_bitwise_equal,
            "Suite 3 #827 cache-on vs cache-off full logits at pos 64 bitwise identical");

      // Cold prefill + decode throughput vs #827 prefix-cache-on greedy parity on 65-token prompt
      backend.reset_session();
      std::vector<std::int32_t> generated;
      const auto gstats = backend.generate_request(
          ingine::model::BackendRequest{ingine::model::Prompt{prompt_ext, {}}, {}, {}, false}, decode_tokens, greedy, {},
          [&](std::span<const std::int32_t> toks) {
            generated.insert(generated.end(), toks.begin(), toks.end());
            return true;
          });
      check(gstats.generated_tokens == decode_tokens, "Suite 3 cold generate produced full decode_tokens");
      report.outputs.cold_greedy_tokens = generated;
      report.outputs.cold_greedy_tokens_sha256 =
          sha256_to_hex(sha256_bytes(generated.data(), generated.size() * sizeof(std::int32_t)));

      backend.reset_session();
      backend.generate_request(ingine::model::BackendRequest{ingine::model::Prompt{prefix64, {}}, {}, {}, false}, 4,
                               greedy, {}, {});
      std::vector<std::int32_t> generated_cached;
      const auto gstats_cached = backend.generate_request(
          ingine::model::BackendRequest{ingine::model::Prompt{prompt_ext, {}}, {}, {}, true}, decode_tokens, greedy, {},
          [&](std::span<const std::int32_t> toks) {
            generated_cached.insert(generated_cached.end(), toks.begin(), toks.end());
            return true;
          });
      report.outputs.cached_greedy_tokens_sha256 =
          sha256_to_hex(sha256_bytes(generated_cached.data(), generated_cached.size() * sizeof(std::int32_t)));
      report.budget.cache_on_off_greedy_equal =
          (gstats_cached.reuse == ingine::model::Reuse::Checkpoint && gstats_cached.reused_tokens == 64 &&
           gstats_cached.restored_bytes > 0 && generated_cached == generated &&
           static_cast<int>(generated.size()) == decode_tokens);
      check(report.budget.cache_on_off_greedy_equal,
            "Suite 3 #827 prefix-cache-on checkpoint reuse matches cold greedy output identically");

      std::vector<float> captured_tt_got_logits;
      std::vector<std::int32_t> captured_tt_generated;
      std::optional<Glm5ChatFormat> captured_live_fmt;
      std::optional<ingine::text::Completion> captured_got_comp;
      if (ref_bundle.has_value()) {
        report.reference.greedy_64tok_ref_checked =
            (generated.size() >= 64 && ref_bundle->reference_greedy_tokens.size() >= 64);
        report.reference.greedy_ref_tokens = ref_bundle->reference_greedy_tokens;
        const std::size_t cmp_len = std::min(generated.size(), ref_bundle->reference_greedy_tokens.size());
        int pfx = 0;
        int exact_toks = 0;
        bool pfx_open = true;
        for (std::size_t i = 0; i < cmp_len; ++i) {
          if (generated[i] == ref_bundle->reference_greedy_tokens[i]) {
            ++exact_toks;
            if (pfx_open) ++pfx;
          } else {
            if (pfx_open) {
              report.reference.greedy_first_divergent_index = static_cast<int>(i);
              report.reference.greedy_got_token_at_divergence = generated[i];
              report.reference.greedy_ref_token_at_divergence = ref_bundle->reference_greedy_tokens[i];
            }
            pfx_open = false;
          }
        }
        report.reference.greedy_ref_prefix_match = pfx;
        report.reference.greedy_ref_exact_match_rate =
            (cmp_len > 0) ? (static_cast<double>(exact_toks) / static_cast<double>(cmp_len)) : 0.0;
        std::unordered_set<std::int32_t> uniq(generated.begin(), generated.end());
        report.reference.greedy_non_monotonic_divergence_ok =
            report.reference.greedy_64tok_ref_checked && (uniq.size() >= 4) && nl_non_monotonic_drift_ok;
        check(report.reference.greedy_non_monotonic_divergence_ok,
              "Suite 3 64-token greedy vs external reference checked cleanly (uniq=" + std::to_string(uniq.size()) +
                  " ref_prefix=" + std::to_string(pfx) + "/" + std::to_string(cmp_len) + ")");

        // Live model tool/thinking reference parity (Stage 2B)
        if (ref_bundle->has_tool_thinking_live) {
          report.reference.tool_thinking_live_checked = true;
          report.reference.tool_thinking_prompt_ids_sha256 = ref_bundle->tool_thinking_prompt_ids_sha256;
          report.reference.tool_thinking_ref_logits_sha256 = ref_bundle->tool_thinking_logits_sha256;
          report.reference.tool_thinking_ref_tokens_sha256 = ref_bundle->tool_thinking_tokens_sha256;
          report.reference.tool_thinking_ref_tokens_count = static_cast<int>(ref_bundle->tool_thinking_tokens.size());
          report.reference.tool_thinking_ref_tokens = ref_bundle->tool_thinking_tokens;

          const auto& tt_prompt = ref_bundle->tool_thinking_prompt_ids;
          if (tt_prompt.size() + static_cast<std::size_t>(ref_bundle->tool_thinking_decode_max_tokens) >
              static_cast<std::size_t>(max_ctx)) {
            throw std::invalid_argument("tool_thinking prompt + decode_max exceeds --max-ctx");
          }
          const int tt_rows = static_cast<int>(tt_prompt.size() - 1);
          std::vector<int> tt_cap;
          tt_cap.reserve(static_cast<std::size_t>(tt_rows));
          for (int p = 0; p < tt_rows; ++p) tt_cap.push_back(p);
          std::vector<float> tt_got_logits(static_cast<std::size_t>(tt_rows) * static_cast<std::size_t>(real_cfg.vocab_size));
          backend.reset_session();
          backend.evaluate_teacher_forced(tt_prompt, tt_cap, false, [&](const ingine::model::LogitStep& st) {
            std::memcpy(tt_got_logits.data() + static_cast<std::size_t>(st.position) * real_cfg.vocab_size,
                        st.logits.data(), st.logits.size() * sizeof(float));
          });
          report.reference.tool_thinking_got_logits_sha256 =
              sha256_to_hex(sha256_bytes(tt_got_logits.data(), tt_got_logits.size() * sizeof(float)));

          const std::vector<float> tt_ref_logits = read_f32_file_strict(
              ref_bundle->tool_thinking_logits_path,
              static_cast<std::size_t>(tt_rows) * static_cast<std::size_t>(real_cfg.vocab_size));
          compute_reference_logit_parity(
              tt_got_logits, tt_ref_logits, tt_rows, real_cfg.vocab_size,
              report.reference.tool_thinking_ref_median_abs_diff, report.reference.tool_thinking_ref_min_cosine,
              report.reference.tool_thinking_ref_kl_p99, report.reference.tool_thinking_top1_agreement);

          const bool tt_logits_ok =
              std::isfinite(report.reference.tool_thinking_ref_median_abs_diff) &&
              report.reference.tool_thinking_ref_median_abs_diff < 1.5 &&
              std::isfinite(report.reference.tool_thinking_ref_min_cosine) &&
              report.reference.tool_thinking_ref_min_cosine > 0.65;
          check(tt_logits_ok,
                "Suite 3 live tool/thinking logit parity vs reference (med_abs=" +
                    std::to_string(report.reference.tool_thinking_ref_median_abs_diff) +
                    " min_cos=" + std::to_string(report.reference.tool_thinking_ref_min_cosine) + ")");

          // Live greedy generation on the frozen tool/thinking prompt
          std::unordered_set<std::int32_t> tt_stops(ref_bundle->tool_thinking_stop_ids.begin(),
                                                    ref_bundle->tool_thinking_stop_ids.end());
          backend.reset_session();
          std::vector<std::int32_t> tt_generated;
          (void)backend.generate_request(
              ingine::model::BackendRequest{ingine::model::Prompt{tt_prompt, {}}, {}, {}, false},
              ref_bundle->tool_thinking_decode_max_tokens, greedy, {}, [&](std::span<const std::int32_t> toks) {
                for (std::int32_t t : toks) {
                  tt_generated.push_back(t);
                  if (tt_stops.count(t) > 0) return false;
                }
                return true;
              });
          report.reference.tool_thinking_got_tokens_count = static_cast<int>(tt_generated.size());
          report.reference.tool_thinking_got_tokens = tt_generated;
          report.reference.tool_thinking_got_tokens_sha256 =
              sha256_to_hex(sha256_bytes(tt_generated.data(), tt_generated.size() * sizeof(std::int32_t)));

          // Parse both live native & reference outputs using real pinned tokenizer.json + GLM tools template
          bool tt_parse_ok = false;
          if (!tokenizer_json_path.empty() && std::filesystem::is_regular_file(tokenizer_json_path)) {
            const std::string got_tok_sha = sha256_to_hex(sha256_file(tokenizer_json_path));
            const bool tok_pin_ok =
                ref_bundle->tokenizer_sha256.empty() || (got_tok_sha == ref_bundle->tokenizer_sha256);
            check(tok_pin_ok, "Suite 3 --tokenizer-json SHA-256 matches reference manifest pin");
            std::filesystem::path tmpl_p = maya_tools_template_path.empty()
                                               ? (std::filesystem::path(GLM5_TEST_FIXTURES_DIR) /
                                                  "glm5_tools_chat_template.jinja")
                                               : maya_tools_template_path;
            if (tok_pin_ok && std::filesystem::is_regular_file(tmpl_p)) {
              const Glm5ChatFormat live_fmt =
                  Glm5ChatFormat::from_strings(read_text_file(tokenizer_json_path), read_text_file(tmpl_p));
              int id_seq_got = 0;
              const auto got_comp = live_fmt.parse(
                  tt_generated, ref_bundle->tool_thinking_prefill_ids, {},
                  [&] { return "got_call_" + std::to_string(++id_seq_got); });
              int id_seq_ref = 0;
              const auto ref_comp = live_fmt.parse(
                  ref_bundle->tool_thinking_tokens, ref_bundle->tool_thinking_prefill_ids, {},
                  [&] { return "ref_call_" + std::to_string(++id_seq_ref); });

              report.reference.tool_thinking_got_tool_calls = static_cast<int>(got_comp.tool_calls.size());
              report.reference.tool_thinking_ref_tool_calls = static_cast<int>(ref_comp.tool_calls.size());
              report.reference.tool_thinking_got_decoded_tools = convert_decoded_tools(got_comp.tool_calls);
              report.reference.tool_thinking_ref_decoded_tools = convert_decoded_tools(ref_comp.tool_calls);
              report.reference.tool_thinking_got_reasoning_text = got_comp.reasoning_content;
              report.reference.tool_thinking_ref_reasoning_text = ref_comp.reasoning_content;
              report.reference.tool_thinking_got_content_text = got_comp.content;
              report.reference.tool_thinking_ref_content_text = ref_comp.content;
              report.reference.tool_thinking_tool_names_match = decoded_tool_names_match(
                  report.reference.tool_thinking_got_decoded_tools, report.reference.tool_thinking_ref_decoded_tools);
              report.reference.tool_thinking_tool_calls_exact_match = decoded_tool_calls_exact_match(
                  report.reference.tool_thinking_got_decoded_tools, report.reference.tool_thinking_ref_decoded_tools);
              report.reference.tool_thinking_got_reasoning_chars = static_cast<int>(got_comp.reasoning_content.size());
              report.reference.tool_thinking_ref_reasoning_chars = static_cast<int>(ref_comp.reasoning_content.size());
              report.reference.tool_thinking_got_finish_reason = got_comp.finish_reason.value_or("");
              report.reference.tool_thinking_ref_finish_reason = ref_comp.finish_reason.value_or("");

              const bool got_nonempty = !got_comp.reasoning_content.empty() || !got_comp.content.empty() ||
                                        !got_comp.tool_calls.empty();
              const bool ref_nonempty = !ref_comp.reasoning_content.empty() || !ref_comp.content.empty() ||
                                        !ref_comp.tool_calls.empty();
              const bool reasoning_match =
                  ref_comp.reasoning_content.empty() || !got_comp.reasoning_content.empty();
              bool tools_well_formed = true;
              for (const auto& tc : got_comp.tool_calls) {
                if (tc.name.empty() || tc.arguments.empty()) tools_well_formed = false;
              }
              const bool ref_tools_matched = ref_comp.tool_calls.empty() || !got_comp.tool_calls.empty();
              tt_parse_ok = got_nonempty && ref_nonempty && reasoning_match && tools_well_formed &&
                            ref_tools_matched && !tt_generated.empty();
              captured_live_fmt = live_fmt;
              captured_got_comp = got_comp;
            }
          } else {
            check(false, "Suite 3 live tool/thinking parity requires valid --tokenizer-json path");
          }
          captured_tt_got_logits = std::move(tt_got_logits);
          captured_tt_generated = std::move(tt_generated);
          report.reference.tool_thinking_live_parity_passed = tt_logits_ok && tt_parse_ok;
          check(report.reference.tool_thinking_live_parity_passed,
                "Suite 3 live tool/thinking generation + Glm5StreamParser parity (got_toks=" +
                    std::to_string(report.reference.tool_thinking_got_tokens_count) +
                    " ref_toks=" + std::to_string(report.reference.tool_thinking_ref_tokens_count) +
                    " got_tools=" + std::to_string(report.reference.tool_thinking_got_tool_calls) +
                    " ref_tools=" + std::to_string(report.reference.tool_thinking_ref_tool_calls) + ")");
        }

        // Optional raw native diagnostic tensor dumps (routing IDs/scores + greedy/tool tokens)
        if (!diag_dump_dir.empty()) {
          std::filesystem::create_directories(diag_dump_dir);
          nlohmann::ordered_json dm = {
              {"schema_version", 1},
              {"checkpoint_manifest_sha256", report.manifest_sha256},
              {"n_layers", real_cfg.n_layers},
              {"n_layer_dense_lead", real_cfg.n_layer_dense_lead},
              {"n_moe_layers", real_cfg.num_moe_layers()},
              {"n_expert", real_cfg.n_expert},
              {"n_expert_used", real_cfg.n_expert_used},
              {"moe_routing_probes", captured_routing_probes},
          };
          if (!captured_got_topk.empty()) {
            dm["native_routing_file"] = "native_routing.i32";
            dm["native_routing_sha256"] =
                write_binary_atomic_and_sha256(diag_dump_dir / "native_routing.i32", captured_got_topk);
          }
          if (!captured_got_rscores.empty()) {
            dm["native_routing_scores_file"] = "native_routing_scores.f32";
            dm["native_routing_scores_sha256"] =
                write_binary_atomic_and_sha256(diag_dump_dir / "native_routing_scores.f32", captured_got_rscores);
          }
          if (!generated.empty()) {
            dm["native_greedy_tokens_file"] = "native_greedy_tokens.i32";
            dm["native_greedy_tokens_sha256"] =
                write_binary_atomic_and_sha256(diag_dump_dir / "native_greedy_tokens.i32", generated);
          }
          if (!captured_tt_generated.empty()) {
            dm["native_tool_thinking_tokens_file"] = "native_tool_thinking_tokens.i32";
            dm["native_tool_thinking_tokens_sha256"] =
                write_binary_atomic_and_sha256(diag_dump_dir / "native_tool_thinking_tokens.i32", captured_tt_generated);
          }
          if (!write_json_atomic(diag_dump_dir / "native_dump_manifest.json", dm)) {
            throw std::runtime_error("failed writing native_dump_manifest.json");
          }
        }

        // Optional paired single-factor diagnostic comparisons using the exact same native activations
        if (!diag_references.empty()) {
          if (diag_compare_dir.empty()) {
            throw std::invalid_argument("--diag-compare-dir is required when --diag-reference is specified");
          }
          std::filesystem::create_directories(diag_compare_dir);
          const int n_moe = real_cfg.num_moe_layers();
          const int k_used = real_cfg.n_expert_used;
          const std::size_t expected_prev = static_cast<std::size_t>(n_eval_rows) * real_cfg.vocab_size;
          for (const auto& [arm_label, d_manifest_path] : diag_references) {
            const Glm5Phase2ReferenceBundle db =
                load_and_verify_phase2_reference_bundle(d_manifest_path, report.manifest_sha256);
            if (db.prompt_ids != eval_tokens) {
              throw std::invalid_argument("diag-reference '" + arm_label + "' prompt_ids mismatch against primary arm");
            }
            if (db.moe_routing_probes_checked != captured_routing_probes) {
              throw std::invalid_argument("diag-reference '" + arm_label + "' moe_routing_probes_checked mismatch");
            }
            Glm5PairedDiagComparison cmp;
            cmp.arm_label = arm_label;
            cmp.manifest_sha256 = report.manifest_sha256;
            cmp.reference.bundle_bound = true;
            cmp.reference.runtime_id = db.runtime_id;
            cmp.reference.oracle_revision = db.oracle_revision;
            cmp.reference.tokenizer_sha256 = db.tokenizer_sha256;
            cmp.reference.prompt_ids_sha256 = db.prompt_ids_sha256;
            cmp.reference.positions_checked = n_eval_rows;
            cmp.reference.reference_logits_sha256 = db.reference_logits_sha256;
            cmp.reference.got_logits_sha256 = report.outputs.eval_logits_sha256;
            cmp.reference.reference_routing_sha256 = db.reference_routing_sha256;
            cmp.reference.got_routing_sha256 = report.reference.got_routing_sha256;
            cmp.reference.moe_routing_probes_checked = db.moe_routing_probes_checked;
            cmp.reference.routing_scores_bound = db.has_routing_scores;
            cmp.reference.routing_tie_rule = db.routing_tie_rule;
            cmp.reference.routing_tie_epsilon = db.routing_tie_epsilon;
            cmp.reference.routing_tie_margin_max = db.routing_tie_margin_max;
            cmp.reference.reference_routing_scores_sha256 = db.reference_routing_scores_sha256;

            // NL logits
            const std::vector<float> d_ref_logits = read_f32_file_strict(db.reference_logits_path, expected_prev);
            compute_reference_logit_parity(eval_logits, d_ref_logits, n_eval_rows, real_cfg.vocab_size,
                                           cmp.nl_ref_median_abs_diff, cmp.nl_ref_min_cosine, cmp.nl_ref_kl_p99,
                                           cmp.nl_greedy_top1_agreement);
            const bool d_nl_drift_ok = evaluate_non_monotonic_logit_drift(
                eval_logits, d_ref_logits, n_eval_rows, real_cfg.vocab_size,
                cmp.reference.nl_first_half_mean_abs_diff, cmp.reference.nl_second_half_mean_abs_diff, 2.0);
            cmp.would_pass_nl_logit_gate = std::isfinite(cmp.nl_ref_median_abs_diff) && cmp.nl_ref_median_abs_diff < 1.5 &&
                                           std::isfinite(cmp.nl_ref_min_cosine) && cmp.nl_ref_min_cosine > 0.65 &&
                                           d_nl_drift_ok;

            // MoE routing
            const std::vector<std::int32_t> d_ref_topk = read_i32_file_strict(
                db.reference_routing_path, captured_got_topk.size());
            std::vector<float> d_ref_rscores;
            if (db.has_routing_scores) {
              d_ref_rscores = read_f32_file_strict(db.reference_routing_scores_path, captured_got_rscores.size());
            }
            const Glm5MoeRoutingAuditSummary d_raudit = evaluate_moe_routing_with_ties(
                captured_got_topk, d_ref_topk,
                db.has_routing_scores ? std::span<const float>(captured_got_rscores) : std::span<const float>{},
                d_ref_rscores, captured_routing_probes, n_moe, real_cfg.n_expert, k_used,
                db.routing_tie_epsilon, db.routing_tie_margin_max, real_cfg.n_layer_dense_lead);
            cmp.reference.moe_routing_checked = true;
            cmp.reference.moe_routing_exact_match_rate = d_raudit.exact_match_rate;
            cmp.reference.moe_routing_tie_resolved_match_rate = d_raudit.tie_resolved_match_rate;
            cmp.reference.moe_routing_first_layer_exact_match_rate = d_raudit.first_layer_exact_match_rate;
            cmp.reference.moe_routing_first_layer_tie_resolved_match_rate = d_raudit.first_layer_tie_resolved_match_rate;
            cmp.reference.moe_routing_exact_ties_count = d_raudit.exact_tie_rows;
            cmp.reference.moe_routing_boundary_flips_count = d_raudit.boundary_flip_rows;
            cmp.reference.moe_routing_unexplained_flips_count = d_raudit.unexplained_flip_rows;
            cmp.reference.moe_routing_max_unexplained_exchange_gap = d_raudit.max_unexplained_exchange_gap;
            cmp.reference.moe_routing_first_any_flip_by_layer = d_raudit.first_any_flip_by_layer;
            cmp.reference.moe_routing_first_unexplained_flip_by_layer = d_raudit.first_unexplained_flip_by_layer;
            cmp.reference.moe_routing_first_unexplained_flip_by_pos = d_raudit.first_unexplained_flip_by_pos;
            cmp.reference.moe_routing_per_layer = d_raudit.per_layer_summary;
            cmp.would_pass_routing_gate =
                db.has_routing_scores
                    ? (d_raudit.unexplained_flip_rows == 0 && d_raudit.tie_resolved_match_rate == 1.0 &&
                       d_raudit.exact_match_rate >= 0.99 && d_raudit.first_layer_tie_resolved_match_rate == 1.0)
                    : (d_raudit.exact_match_rate == 1.0 && d_raudit.unexplained_flip_rows == 0);

            // 64-tok greedy
            cmp.reference.greedy_64tok_ref_checked =
                (generated.size() >= 64 && db.reference_greedy_tokens.size() >= 64);
            cmp.reference.greedy_ref_tokens = db.reference_greedy_tokens;
            const std::size_t d_cmp_len = std::min(generated.size(), db.reference_greedy_tokens.size());
            int d_pfx = 0, d_exact = 0;
            bool d_open = true;
            for (std::size_t i = 0; i < d_cmp_len; ++i) {
              if (generated[i] == db.reference_greedy_tokens[i]) {
                ++d_exact;
                if (d_open) ++d_pfx;
              } else {
                if (d_open) {
                  cmp.reference.greedy_first_divergent_index = static_cast<int>(i);
                  cmp.reference.greedy_got_token_at_divergence = generated[i];
                  cmp.reference.greedy_ref_token_at_divergence = db.reference_greedy_tokens[i];
                }
                d_open = false;
              }
            }
            cmp.reference.greedy_ref_prefix_match = d_pfx;
            cmp.reference.greedy_ref_exact_match_rate =
                (d_cmp_len > 0) ? (static_cast<double>(d_exact) / static_cast<double>(d_cmp_len)) : 0.0;
            cmp.reference.greedy_non_monotonic_divergence_ok =
                cmp.reference.greedy_64tok_ref_checked && (uniq.size() >= 4) && d_nl_drift_ok;
            cmp.would_pass_greedy_gate = cmp.reference.greedy_non_monotonic_divergence_ok;

            // Live tool/thinking comparison
            if (db.has_tool_thinking_live && ref_bundle->has_tool_thinking_live) {
              if (db.tool_thinking_prompt_ids != ref_bundle->tool_thinking_prompt_ids) {
                throw std::invalid_argument("diag-reference '" + arm_label + "' tool_thinking_prompt_ids mismatch");
              }
              const int tt_rows = static_cast<int>(db.tool_thinking_prompt_ids.size() - 1);
              const std::vector<float> d_tt_ref_logits = read_f32_file_strict(
                  db.tool_thinking_logits_path,
                  static_cast<std::size_t>(tt_rows) * static_cast<std::size_t>(real_cfg.vocab_size));
              cmp.reference.tool_thinking_live_checked = true;
              cmp.reference.tool_thinking_prompt_ids_sha256 = db.tool_thinking_prompt_ids_sha256;
              cmp.reference.tool_thinking_ref_logits_sha256 = db.tool_thinking_logits_sha256;
              cmp.reference.tool_thinking_got_logits_sha256 = report.reference.tool_thinking_got_logits_sha256;
              cmp.reference.tool_thinking_ref_tokens_sha256 = db.tool_thinking_tokens_sha256;
              cmp.reference.tool_thinking_got_tokens_sha256 = report.reference.tool_thinking_got_tokens_sha256;
              cmp.reference.tool_thinking_got_tokens_count = static_cast<int>(captured_tt_generated.size());
              cmp.reference.tool_thinking_ref_tokens_count = static_cast<int>(db.tool_thinking_tokens.size());
              cmp.reference.tool_thinking_got_tokens = captured_tt_generated;
              cmp.reference.tool_thinking_ref_tokens = db.tool_thinking_tokens;
              compute_reference_logit_parity(
                  captured_tt_got_logits, d_tt_ref_logits, tt_rows, real_cfg.vocab_size,
                  cmp.reference.tool_thinking_ref_median_abs_diff, cmp.reference.tool_thinking_ref_min_cosine,
                  cmp.reference.tool_thinking_ref_kl_p99, cmp.reference.tool_thinking_top1_agreement);
              const bool d_tt_logits_ok =
                  std::isfinite(cmp.reference.tool_thinking_ref_median_abs_diff) &&
                  cmp.reference.tool_thinking_ref_median_abs_diff < 1.5 &&
                  std::isfinite(cmp.reference.tool_thinking_ref_min_cosine) &&
                  cmp.reference.tool_thinking_ref_min_cosine > 0.65;
              bool d_tt_parse_ok = false;
              if (captured_live_fmt.has_value() && captured_got_comp.has_value()) {
                int d_ref_seq = 0;
                const auto d_ref_comp = captured_live_fmt->parse(
                    db.tool_thinking_tokens, db.tool_thinking_prefill_ids, {},
                    [&] { return "ref_call_" + std::to_string(++d_ref_seq); });
                cmp.reference.tool_thinking_got_tool_calls = static_cast<int>(captured_got_comp->tool_calls.size());
                cmp.reference.tool_thinking_ref_tool_calls = static_cast<int>(d_ref_comp.tool_calls.size());
                cmp.reference.tool_thinking_got_decoded_tools = convert_decoded_tools(captured_got_comp->tool_calls);
                cmp.reference.tool_thinking_ref_decoded_tools = convert_decoded_tools(d_ref_comp.tool_calls);
                cmp.reference.tool_thinking_got_reasoning_text = captured_got_comp->reasoning_content;
                cmp.reference.tool_thinking_ref_reasoning_text = d_ref_comp.reasoning_content;
                cmp.reference.tool_thinking_got_content_text = captured_got_comp->content;
                cmp.reference.tool_thinking_ref_content_text = d_ref_comp.content;
                cmp.reference.tool_thinking_tool_names_match = decoded_tool_names_match(
                    cmp.reference.tool_thinking_got_decoded_tools, cmp.reference.tool_thinking_ref_decoded_tools);
                cmp.reference.tool_thinking_tool_calls_exact_match = decoded_tool_calls_exact_match(
                    cmp.reference.tool_thinking_got_decoded_tools, cmp.reference.tool_thinking_ref_decoded_tools);
                cmp.reference.tool_thinking_got_reasoning_chars =
                    static_cast<int>(captured_got_comp->reasoning_content.size());
                cmp.reference.tool_thinking_ref_reasoning_chars =
                    static_cast<int>(d_ref_comp.reasoning_content.size());
                cmp.reference.tool_thinking_got_finish_reason = captured_got_comp->finish_reason.value_or("");
                cmp.reference.tool_thinking_ref_finish_reason = d_ref_comp.finish_reason.value_or("");
                const bool g_ne = !captured_got_comp->reasoning_content.empty() || !captured_got_comp->content.empty() ||
                                  !captured_got_comp->tool_calls.empty();
                const bool r_ne = !d_ref_comp.reasoning_content.empty() || !d_ref_comp.content.empty() ||
                                  !d_ref_comp.tool_calls.empty();
                const bool reas_ok =
                    d_ref_comp.reasoning_content.empty() || !captured_got_comp->reasoning_content.empty();
                bool wf = true;
                for (const auto& tc : captured_got_comp->tool_calls) {
                  if (tc.name.empty() || tc.arguments.empty()) wf = false;
                }
                const bool rt_ok = d_ref_comp.tool_calls.empty() || !captured_got_comp->tool_calls.empty();
                d_tt_parse_ok = g_ne && r_ne && reas_ok && wf && rt_ok && !captured_tt_generated.empty();
              }
              cmp.reference.tool_thinking_live_parity_passed = d_tt_logits_ok && d_tt_parse_ok;
              cmp.would_pass_tt_gate = cmp.reference.tool_thinking_live_parity_passed;
            }
            cmp.would_pass_all_reference_gates =
                cmp.would_pass_nl_logit_gate && cmp.would_pass_routing_gate && cmp.would_pass_greedy_gate &&
                (!db.has_tool_thinking_live || cmp.would_pass_tt_gate);

            const auto cmp_out = diag_compare_dir / ("diag_compare_" + arm_label + ".json");
            if (!write_json_atomic(cmp_out, paired_diag_comparison_to_json(cmp))) {
              throw std::runtime_error("failed writing paired diagnostic comparison: " + cmp_out.string());
            }
          }
        }
      }

      report.throughput.model_id = backend.model_id();
      report.throughput.source_format = real_cfg.source_format;
      report.throughput.shard_count = ckpt.shard_count;
      report.throughput.kv_cache_mode = kv_cache_mode;
      report.throughput.prompt_tokens = gstats.prompt_tokens;
      report.throughput.generated_tokens = gstats.generated_tokens;
      report.throughput.prefill_seconds = gstats.prefill_seconds;
      report.throughput.decode_seconds = gstats.decode_seconds;
      report.throughput.ttft_ms = gstats.prefill_seconds * 1000.0;
      report.throughput.prefill_tok_s =
          (gstats.prefill_seconds > 0.0) ? (static_cast<double>(gstats.prompt_tokens) / gstats.prefill_seconds) : 0.0;
      report.throughput.decode_tok_s =
          (gstats.decode_seconds > 0.0) ? (static_cast<double>(gstats.generated_tokens) / gstats.decode_seconds) : 0.0;

      const auto rep_final = backend.residency_report();
      const auto ts_final = backend.tier_stats();
      report.budget.total_routed_experts = ts_final.total_routed_experts;
      report.budget.hot_experts = ts_final.hot_experts;
      report.budget.warm_experts = ts_final.warm_experts;
      report.budget.cold_experts = ts_final.cold_experts;
      report.budget.lru_slots = ts_final.lru_slots;
      report.budget.hot_hits = ts_final.hot_hits;
      report.budget.lru_hits = ts_final.lru_hits;
      report.budget.warm_hits = ts_final.warm_hits;
      report.budget.cold_hits = ts_final.cold_hits;
      report.budget.evictions = ts_final.evictions;
      report.budget.h2d_bytes = ts_final.h2d_bytes;
      report.budget.willneed_calls = ts_final.willneed_calls;
      report.budget.willneed_bytes = ts_final.willneed_bytes;
      report.budget.reader_wait_events = ts_final.reader_wait_events;
      report.budget.vram_device_bytes = rep_final.device_bytes;
      report.budget.vram_weights_bytes = rep_final.weights_device_bytes;
      report.budget.vram_state_bytes = rep_final.state_device_bytes;
      report.budget.vram_cache_bytes = rep_final.cache_device_bytes;
      report.budget.host_ram_bytes = rep_final.host_ram_bytes;
      report.budget.mmap_bytes = rep_final.mmap_bytes;
      report.budget.process_rss_bytes = rep_final.process_rss_bytes;
      report.budget.vram_peak_bytes = backend.peak_device_bytes();
      report.budget.vram_budget_enforced =
          (plan.fits_within_budget && report.budget.vram_peak_bytes > 0 &&
           report.budget.vram_peak_bytes <= plan.vram_budget_limit_bytes &&
           rep_final.device_bytes <= plan.vram_budget_limit_bytes);
      check(report.budget.vram_budget_enforced,
            "Suite 3 peak VRAM (" + std::to_string(report.budget.vram_peak_bytes) +
                " B) <= budget limit (" + std::to_string(plan.vram_budget_limit_bytes) + " B)");

      if (expect_tier_mode == "all-hot") {
        check(ts_final.hot_experts == ts_final.total_routed_experts && ts_final.warm_experts == 0 &&
                  ts_final.cold_experts == 0 && ts_final.hot_hits > 0,
              "Suite 3 all-hot arm served 100% HOT experts");
      } else if (expect_tier_mode == "constrained") {
        report.budget.constrained_tier_verified =
            (ts_final.hot_experts > 0 && ts_final.warm_experts > 0 && ts_final.cold_experts > 0 &&
             ts_final.hot_hits > 0 && ts_final.warm_hits > 0 && ts_final.cold_hits > 0 &&
             ts_final.h2d_bytes > 0 && ts_final.willneed_calls > 0 && ts_final.evictions > 0 &&
             ts_final.reader_wait_events > 0);
        check(report.budget.constrained_tier_verified,
              "Suite 3 constrained arm served HOT/WARM/COLD with H2D, willneed, LRU evictions, and compute-to-DMA reader waits");
      }

      if (!compare_arm_report_path.empty()) {
        const nlohmann::json other = nlohmann::json::parse(read_text_file(compare_arm_report_path));
        report.outputs.cross_arm_compared = true;
        report.outputs.cross_arm_source_report = compare_arm_report_path.string();
        const bool same_ckpt = (other.value("manifest_sha256", std::string{}) == report.manifest_sha256);
        const auto& oo = other.at("outputs");
        report.outputs.cross_arm_logits_match =
            same_ckpt &&
            (oo.at("eval_logits_sha256").get<std::string>() == report.outputs.eval_logits_sha256) &&
            (oo.at("final_logit_row_sha256").get<std::string>() == report.outputs.final_logit_row_sha256);
        report.outputs.cross_arm_greedy_match =
            same_ckpt &&
            (oo.at("cold_greedy_tokens_sha256").get<std::string>() == report.outputs.cold_greedy_tokens_sha256);
        check(report.outputs.cross_arm_logits_match && report.outputs.cross_arm_greedy_match,
              "Suite 3 cross-arm eval logits and 64-token greedy digests match reference arm");
        if (report.reference.tool_thinking_live_checked) {
          const auto& oref = other.at("reference");
          report.reference.tool_thinking_cross_arm_logits_match =
              same_ckpt &&
              (oref.value("tool_thinking_got_logits_sha256", std::string{}) ==
               report.reference.tool_thinking_got_logits_sha256);
          report.reference.tool_thinking_cross_arm_tokens_match =
              same_ckpt &&
              (oref.value("tool_thinking_got_tokens_sha256", std::string{}) ==
               report.reference.tool_thinking_got_tokens_sha256);
          check(report.reference.tool_thinking_cross_arm_logits_match &&
                    report.reference.tool_thinking_cross_arm_tokens_match,
                "Suite 3 cross-arm live tool/thinking logits and generated tokens match reference arm bitwise");
        }
      } else if (expect_tier_mode == "constrained") {
        check(false, "Suite 3 constrained arm requires --compare-arm-report all-HOT baseline");
      }
      } else {
        // Opt-in --causal-replay-only skips all legacy Suite 3 checks (including #836 park_weights() which would
        // trigger a 3rd full HDD read on local storage) and records them explicitly as unexecuted.
        report.skipped_legacy_suite3_checks = skipped_legacy_suite3_check_names();
        report.throughput.model_id = backend.model_id();
        report.throughput.source_format = real_cfg.source_format;
        report.throughput.shard_count = ckpt.shard_count;
        report.throughput.kv_cache_mode = kv_cache_mode;
      }

      if (!causal_replay_manifest.empty() && !causal_replay_out.empty()) {
        const auto t_causal0 = std::chrono::steady_clock::now();
        const VerifiedCausalReplayInputs ci =
            preflight_causal_inputs.has_value()
                ? *preflight_causal_inputs
                : load_and_verify_causal_replay_inputs(causal_replay_manifest, real_cfg, report.manifest_sha256,
                                                       max_ctx, causal_allow_missing_nl_logits);
        if (ci.checkpoint_manifest_sha256 != report.manifest_sha256) {
          throw std::invalid_argument("--causal-replay-manifest checkpoint_manifest_sha256 mismatch vs live GGUF set");
        }
        const int c_probes = ci.probes;
        const int c_n_moe = real_cfg.num_moe_layers();
        const int c_ne = real_cfg.n_expert;
        const int c_ku = real_cfg.n_expert_used;
        const int c_h = real_cfg.n_embd;
        const double c_eps = ci.routing_tie_epsilon;
        const double c_mmax = ci.routing_tie_margin_max;
        const std::string& c_ref_label = ci.ref_label;
        const std::size_t c_rows = static_cast<std::size_t>(c_probes) * static_cast<std::size_t>(c_n_moe);
        const auto& c_prompt_ids = ci.prompt_ids;
        const int c_nl_rows = ci.nl_rows;
        const std::string& ref_logits_sha256 = ci.ref_logits_sha256;
        const bool has_ref_nl_logits = ci.has_ref_nl_logits;
        const auto& ref_nl_logits = ci.ref_nl_logits;
        const int c_greedy_prefix_tokens = ci.greedy_prefix_tokens;
        const int c_greedy_decode_tokens = ci.greedy_decode_tokens;
        const auto& ref_greedy_tokens = ci.ref_greedy_tokens;
        const auto& ref_topk = ci.ref_topk;
        const auto& ref_biased = ci.ref_biased;
        const auto& ref_ffn_norm = ci.ref_ffn_norm;
        const auto& ref_rlogits = ci.ref_rlogits;
        const auto& ref_rweights = ci.ref_rweights;

        // Experiment 1: Shared-router-input replay on identical pre-router ffn_norm-<il>
        const auto t_exp1_0 = std::chrono::steady_clock::now();
        backend.reset_session();
        const auto shared_cuda = backend.runner().eval_router_on_shared_ffn_norm(ref_ffn_norm, c_probes);
        const auto shared_cpu = glm5_eval_router_shared_inputs_cpu(real_cfg, *real_gguf, ref_ffn_norm, c_probes);
        const double exp1_shared_router_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exp1_0).count();
        const auto audit_shared_cuda_vs_ref = audit_shared_router_inputs(
            "native_cuda_router_on_shared_ffn_norm", c_ref_label, shared_cuda.topk_ids, ref_topk,
            shared_cuda.biased_scores, ref_biased, shared_cuda.logits, ref_rlogits, shared_cuda.topk_weights,
            ref_rweights, c_probes, c_n_moe, c_ne, c_ku, c_eps, c_mmax, real_cfg.n_layer_dense_lead);
        const auto audit_shared_cpu_vs_ref = audit_shared_router_inputs(
            "native_cpu_f64acc_router_on_shared_ffn_norm", c_ref_label, shared_cpu.topk_ids, ref_topk,
            shared_cpu.biased_scores, ref_biased, shared_cpu.logits, ref_rlogits, shared_cpu.topk_weights,
            ref_rweights, c_probes, c_n_moe, c_ne, c_ku, c_eps, c_mmax, real_cfg.n_layer_dense_lead);
        const auto audit_shared_cuda_vs_cpu = audit_shared_router_inputs(
            "native_cuda_router_on_shared_ffn_norm", "native_cpu_f64acc_router_on_shared_ffn_norm",
            shared_cuda.topk_ids, shared_cpu.topk_ids, shared_cuda.biased_scores, shared_cpu.biased_scores,
            shared_cuda.logits, shared_cpu.logits, shared_cuda.topk_weights, shared_cpu.topk_weights,
            c_probes, c_n_moe, c_ne, c_ku, c_eps, c_mmax, real_cfg.n_layer_dense_lead);

        // Experiment 2: Causal route-imposition arms on the full 128-token frozen NL prompt + 64-token greedy prefix decode
        struct CausalArmExtraReadouts {
          std::string eval_logits_sha256;
          int nl_positions_checked = 0;
          double nl_ref_median_abs_diff = 0.0;
          double nl_ref_min_cosine = 0.0;
          double nl_ref_kl_p99 = 0.0;
          double nl_greedy_top1_agreement = 0.0;
          double nl_first_half_mean_abs_diff = 0.0;
          double nl_second_half_mean_abs_diff = 0.0;
          bool nl_non_monotonic_drift_ok = false;
          std::vector<std::int32_t> greedy_tokens;
          std::string greedy_tokens_sha256;
          int greedy_ref_prefix_match = 0;
          double greedy_ref_exact_match_rate = 0.0;
          int greedy_first_divergent_index = -1;
          std::int32_t greedy_got_token_at_divergence = -1;
          std::int32_t greedy_ref_token_at_divergence = -1;
          int greedy_vs_c0_prefix_match = 0;
          double arm_seconds = 0.0;
          bool decode_logits_exported = false;
          std::string decode_logits_file;
          std::string decode_logits_sha256;
          int decode_logits_steps = 0;
          int decode_logits_vocab_size = 0;
          std::vector<int> decode_logits_prefill_chunks;
          int decode_logits_cached_advances = 0;
          std::string decode_logits_prompt_prefix_sha256;
          int decode_logits_gen_prefix_count = 0;
          std::string decode_logits_gen_prefix_sha256;
          int decode_logits_common_seq_count = 0;
          std::string decode_logits_common_seq_sha256;
          bool decode_logits_all_finite = false;
          bool decode_logits_step_argmax_verified = false;
          bool decode_logits_prefix_tokens_matched = true;
          bool decode_logits_common_seq_matched = true;
        };

        auto argmax_vocab = [&](const float* row) -> std::int32_t {
          int best = 0;
          for (int v = 1; v < real_cfg.vocab_size; ++v) {
            if (row[v] > row[best]) best = v;
          }
          return static_cast<std::int32_t>(best);
        };

        auto run_causal_arm = [&](const Glm5RouteOverrideSpec* ov_spec, std::vector<std::int32_t>& out_tk,
                                  std::vector<float>& out_bs, std::vector<float>* out_ffn_norm_opt,
                                  CausalArmExtraReadouts& out_extra) {
          const auto t_arm0 = std::chrono::steady_clock::now();
          out_tk.assign(c_rows * c_ku, -1);
          out_bs.assign(c_rows * c_ne, std::numeric_limits<float>::quiet_NaN());
          if (out_ffn_norm_opt != nullptr) {
            out_ffn_norm_opt->assign(c_rows * c_h, std::numeric_limits<float>::quiet_NaN());
          }
          // Pass A: Full 128-token NL teacher-forced prefill (captures routing/scores on first c_probes AND all 127 NL logit rows)
          std::vector<float> arm_nl_logits(
              static_cast<std::size_t>(c_nl_rows) * static_cast<std::size_t>(real_cfg.vocab_size), 0.0f);
          backend.reset_session();
          int done = 0;
          const int total_toks = static_cast<int>(c_prompt_ids.size());
          while (done < total_toks) {
            const int chunk = std::min(eff_prefill_chunk, total_toks - done);
            const bool need_trace = (done < c_probes);
            Glm5ForwardTrace tr;
            const std::vector<float> chunk_logits = backend.runner().forward_chunk(
                std::span<const std::int32_t>(c_prompt_ids.data() + done, static_cast<std::size_t>(chunk)),
                need_trace ? &tr : nullptr, ov_spec);
            for (int t = 0; t < chunk; ++t) {
              const int pos = done + t;
              if (pos < c_nl_rows) {
                std::copy_n(chunk_logits.data() + static_cast<std::size_t>(t) * real_cfg.vocab_size,
                            real_cfg.vocab_size,
                            arm_nl_logits.data() + static_cast<std::size_t>(pos) * real_cfg.vocab_size);
              }
            }
            if (need_trace) {
              const int take = std::min(chunk, c_probes - done);
              for (int m = 0; m < c_n_moe; ++m) {
                const int il = real_cfg.n_layer_dense_lead + m;
                const auto& tk_v = tr.int_seams.at("ffn_moe_topk-" + std::to_string(il));
                const auto& bs_v = tr.seams.at("ffn_moe_probs_biased-" + std::to_string(il));
                const std::vector<float>* fn_v =
                    (out_ffn_norm_opt != nullptr) ? &tr.seams.at("ffn_norm-" + std::to_string(il)) : nullptr;
                for (int t = 0; t < take; ++t) {
                  const std::size_t r = static_cast<std::size_t>(done + t) * c_n_moe + m;
                  std::copy_n(tk_v.data() + static_cast<std::size_t>(t) * c_ku, c_ku, out_tk.data() + r * c_ku);
                  std::copy_n(bs_v.data() + static_cast<std::size_t>(t) * c_ne, c_ne, out_bs.data() + r * c_ne);
                  if (fn_v != nullptr) {
                    std::copy_n(fn_v->data() + static_cast<std::size_t>(t) * c_h, c_h,
                                out_ffn_norm_opt->data() + r * c_h);
                  }
                }
              }
            }
            done += chunk;
          }
          out_extra.eval_logits_sha256 =
              sha256_to_hex(sha256_bytes(arm_nl_logits.data(), arm_nl_logits.size() * sizeof(float)));
          if (has_ref_nl_logits) {
            out_extra.nl_positions_checked = c_nl_rows;
            compute_reference_logit_parity(
                arm_nl_logits, ref_nl_logits, c_nl_rows, real_cfg.vocab_size, out_extra.nl_ref_median_abs_diff,
                out_extra.nl_ref_min_cosine, out_extra.nl_ref_kl_p99, out_extra.nl_greedy_top1_agreement);
            out_extra.nl_non_monotonic_drift_ok = evaluate_non_monotonic_logit_drift(
                arm_nl_logits, ref_nl_logits, c_nl_rows, real_cfg.vocab_size, out_extra.nl_first_half_mean_abs_diff,
                out_extra.nl_second_half_mean_abs_diff, 2.0);
          } else {
            out_extra.nl_positions_checked = 0;
          }

          // Pass B: 64-token greedy decode from frozen 65-token NL prefix (with ov_spec active during prefix prefill!)
          const std::string arm_name_for_dump =
              (ov_spec != nullptr && !ov_spec->arm_id.empty()) ? ov_spec->arm_id : std::string("C0_control_free");
          const bool export_dlog = !causal_export_greedy_decode_logits_dir.empty();
          const int capture_dlog_steps = export_dlog ? causal_greedy_decode_logits_steps : 0;
          std::vector<float> arm_decode_logits;
          if (export_dlog) {
            arm_decode_logits.assign(
                static_cast<std::size_t>(capture_dlog_steps) * static_cast<std::size_t>(real_cfg.vocab_size),
                std::numeric_limits<float>::quiet_NaN());
          }
          std::vector<int> prefill_chunk_sched;
          backend.reset_session();
          std::vector<float> last_logits;
          int pdone = 0;
          while (pdone < c_greedy_prefix_tokens) {
            const int chunk = std::min(eff_prefill_chunk, c_greedy_prefix_tokens - pdone);
            prefill_chunk_sched.push_back(chunk);
            const std::vector<float> clog = backend.runner().forward_chunk(
                std::span<const std::int32_t>(c_prompt_ids.data() + pdone, static_cast<std::size_t>(chunk)), nullptr,
                ov_spec);
            if (pdone + chunk == c_greedy_prefix_tokens) {
              const float* last_row = clog.data() + static_cast<std::size_t>(chunk - 1) * real_cfg.vocab_size;
              last_logits.assign(last_row, last_row + real_cfg.vocab_size);
            }
            pdone += chunk;
          }
          out_extra.greedy_tokens.clear();
          out_extra.greedy_tokens.reserve(static_cast<std::size_t>(c_greedy_decode_tokens));
          bool dlog_all_finite = true;
          bool dlog_argmax_ok = true;
          for (int step = 0; step < c_greedy_decode_tokens; ++step) {
            const std::int32_t next_tok = argmax_vocab(last_logits.data());
            if (export_dlog && step < capture_dlog_steps) {
              if (static_cast<int>(last_logits.size()) != real_cfg.vocab_size) {
                throw std::runtime_error("Pass B decode logits width mismatch on arm " + arm_name_for_dump);
              }
              for (float v : last_logits) {
                if (!std::isfinite(v)) {
                  dlog_all_finite = false;
                  break;
                }
              }
              float* dst = arm_decode_logits.data() +
                           static_cast<std::size_t>(step) * static_cast<std::size_t>(real_cfg.vocab_size);
              std::copy_n(last_logits.data(), real_cfg.vocab_size, dst);
              if (argmax_vocab(dst) != next_tok) {
                dlog_argmax_ok = false;
              }
            }
            out_extra.greedy_tokens.push_back(next_tok);
            if (step + 1 == c_greedy_decode_tokens) break;
            const std::int32_t single[1] = {next_tok};
            last_logits = backend.runner().forward_chunk_last_logits(single);
          }
          if (export_dlog) {
            bool pfx_ok = true;
            if (!causal_expect_greedy_prefix_tokens.empty()) {
              if (out_extra.greedy_tokens.size() < causal_expect_greedy_prefix_tokens.size()) {
                pfx_ok = false;
              } else {
                for (std::size_t pi = 0; pi < causal_expect_greedy_prefix_tokens.size(); ++pi) {
                  if (out_extra.greedy_tokens[pi] != causal_expect_greedy_prefix_tokens[pi]) {
                    pfx_ok = false;
                    break;
                  }
                }
              }
            }
            const std::vector<std::int32_t> prompt_pfx(c_prompt_ids.begin(),
                                                       c_prompt_ids.begin() + c_greedy_prefix_tokens);
            const std::size_t gen_pfx_count = !causal_expect_greedy_prefix_tokens.empty()
                                                  ? causal_expect_greedy_prefix_tokens.size()
                                                  : static_cast<std::size_t>(std::max(0, capture_dlog_steps - 1));
            const std::vector<std::int32_t> gen_pfx(
                out_extra.greedy_tokens.begin(),
                out_extra.greedy_tokens.begin() + static_cast<std::ptrdiff_t>(gen_pfx_count));
            std::vector<std::int32_t> common_seq = prompt_pfx;
            common_seq.insert(common_seq.end(), gen_pfx.begin(), gen_pfx.end());
            const std::string prompt_pfx_sha =
                sha256_to_hex(sha256_bytes(prompt_pfx.data(), prompt_pfx.size() * sizeof(std::int32_t)));
            const std::string gen_pfx_sha =
                sha256_to_hex(sha256_bytes(gen_pfx.data(), gen_pfx.size() * sizeof(std::int32_t)));
            const std::string common_seq_sha =
                sha256_to_hex(sha256_bytes(common_seq.data(), common_seq.size() * sizeof(std::int32_t)));
            const bool cseq_ok = causal_expect_greedy_common_seq_sha256.empty() ||
                                 (common_seq_sha == causal_expect_greedy_common_seq_sha256);
            const auto out_f = causal_export_greedy_decode_logits_dir / (arm_name_for_dump + "_greedy_decode_logits.f32");
            write_f32_file_atomic(out_f, arm_decode_logits);
            out_extra.decode_logits_exported = true;
            out_extra.decode_logits_file = out_f.string();
            out_extra.decode_logits_sha256 = sha256_to_hex(sha256_file(out_f));
            out_extra.decode_logits_steps = capture_dlog_steps;
            out_extra.decode_logits_vocab_size = real_cfg.vocab_size;
            out_extra.decode_logits_prefill_chunks = prefill_chunk_sched;
            out_extra.decode_logits_cached_advances = std::max(0, capture_dlog_steps - 1);
            out_extra.decode_logits_prompt_prefix_sha256 = prompt_pfx_sha;
            out_extra.decode_logits_gen_prefix_count = static_cast<int>(gen_pfx_count);
            out_extra.decode_logits_gen_prefix_sha256 = gen_pfx_sha;
            out_extra.decode_logits_common_seq_count = static_cast<int>(common_seq.size());
            out_extra.decode_logits_common_seq_sha256 = common_seq_sha;
            out_extra.decode_logits_all_finite = dlog_all_finite;
            out_extra.decode_logits_step_argmax_verified = dlog_argmax_ok;
            out_extra.decode_logits_prefix_tokens_matched = pfx_ok;
            out_extra.decode_logits_common_seq_matched = cseq_ok;
            check(dlog_all_finite && dlog_argmax_ok && pfx_ok && cseq_ok,
                  "Pass B decode-step logits capture valid on arm " + arm_name_for_dump + " (finite=" +
                      std::string(dlog_all_finite ? "true" : "false") + " argmax=" +
                      std::string(dlog_argmax_ok ? "true" : "false") + " prefix=" +
                      std::string(pfx_ok ? "true" : "false") + " common_seq=" +
                      std::string(cseq_ok ? "true" : "false") + " sha=" + common_seq_sha + ")");
          }
          out_extra.greedy_tokens_sha256 = sha256_to_hex(
              sha256_bytes(out_extra.greedy_tokens.data(), out_extra.greedy_tokens.size() * sizeof(std::int32_t)));
          const std::size_t cmp_len = std::min(out_extra.greedy_tokens.size(), ref_greedy_tokens.size());
          int pfx = 0, ex = 0;
          bool open = true;
          for (std::size_t i = 0; i < cmp_len; ++i) {
            if (out_extra.greedy_tokens[i] == ref_greedy_tokens[i]) {
              ++ex;
              if (open) ++pfx;
            } else {
              if (open) {
                out_extra.greedy_first_divergent_index = static_cast<int>(i);
                out_extra.greedy_got_token_at_divergence = out_extra.greedy_tokens[i];
                out_extra.greedy_ref_token_at_divergence = ref_greedy_tokens[i];
              }
              open = false;
            }
          }
          out_extra.greedy_ref_prefix_match = pfx;
          out_extra.greedy_ref_exact_match_rate =
              (cmp_len > 0) ? (static_cast<double>(ex) / static_cast<double>(cmp_len)) : 0.0;
          out_extra.arm_seconds =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t_arm0).count();
        };

        std::vector<std::int32_t> c0_tk, c1_tk, c2_tk, c3_tk, w3_tk;
        std::vector<float> c0_bs, c0_fn, c1_bs, c2_bs, c3_bs, w3_bs;
        CausalArmExtraReadouts c0_ex, c1_ex, c2_ex, c3_ex, w3_ex;
        run_causal_arm(nullptr, c0_tk, c0_bs, &c0_fn, c0_ex);

        // Pre-router activation drift ||ffn_norm_native - ffn_norm_oracle|| overall & per layer
        const auto ffn_norm_overall = compute_router_residual_stats(c0_fn, ref_ffn_norm);
        nlohmann::ordered_json ffn_norm_per_layer = nlohmann::ordered_json::array();
        for (int m = 0; m < c_n_moe; ++m) {
          std::vector<float> g_l, r_l;
          g_l.reserve(static_cast<std::size_t>(c_probes) * c_h);
          r_l.reserve(static_cast<std::size_t>(c_probes) * c_h);
          for (int p = 0; p < c_probes; ++p) {
            const std::size_t off = (static_cast<std::size_t>(p) * c_n_moe + m) * c_h;
            g_l.insert(g_l.end(), c0_fn.begin() + static_cast<std::ptrdiff_t>(off),
                       c0_fn.begin() + static_cast<std::ptrdiff_t>(off + c_h));
            r_l.insert(r_l.end(), ref_ffn_norm.begin() + static_cast<std::ptrdiff_t>(off),
                       ref_ffn_norm.begin() + static_cast<std::ptrdiff_t>(off + c_h));
          }
          ffn_norm_per_layer.push_back({
              {"moe_layer_idx", m},
              {"layer_id", real_cfg.n_layer_dense_lead + m},
              {"ffn_norm_residual", router_residual_stats_to_json(compute_router_residual_stats(g_l, r_l))},
          });
        }

        auto make_site_entry = [&](int layer_id, int pos, std::vector<std::int32_t> exp_nat_only,
                                   std::vector<std::int32_t> exp_ora_only, bool use_ora_wt) {
          const int m = layer_id - real_cfg.n_layer_dense_lead;
          const std::size_t r = static_cast<std::size_t>(pos) * c_n_moe + m;
          Glm5RouteOverrideEntry e;
          e.layer_id = layer_id;
          e.position = pos;
          e.topk_ids.assign(ref_topk.begin() + static_cast<std::ptrdiff_t>(r * c_ku),
                            ref_topk.begin() + static_cast<std::ptrdiff_t>((r + 1) * c_ku));
          e.expected_native_only_ids = std::move(exp_nat_only);
          e.expected_oracle_only_ids = std::move(exp_ora_only);
          e.use_oracle_weights = use_ora_wt;
          if (use_ora_wt) {
            e.oracle_weight_expert_ids = e.topk_ids;
            e.oracle_weights.assign(ref_rweights.begin() + static_cast<std::ptrdiff_t>(r * c_ku),
                                    ref_rweights.begin() + static_cast<std::ptrdiff_t>((r + 1) * c_ku));
          }
          return e;
        };

        auto prefix_match_len = [](const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
          int n = 0;
          const std::size_t m = std::min(a.size(), b.size());
          while (static_cast<std::size_t>(n) < m && a[n] == b[n]) ++n;
          return n;
        };

        auto arm_json_with_readouts = [&](const Glm5CausalArmAuditReport& aud, const CausalArmExtraReadouts& ex) {
          nlohmann::ordered_json j = causal_arm_audit_to_json(aud);
          if (has_ref_nl_logits) {
            j["nl_logit_parity"] = {
                {"positions_checked", ex.nl_positions_checked},
                {"eval_logits_sha256", ex.eval_logits_sha256},
                {"ref_median_abs_diff", ex.nl_ref_median_abs_diff},
                {"ref_min_cosine", ex.nl_ref_min_cosine},
                {"ref_kl_p99", ex.nl_ref_kl_p99},
                {"greedy_top1_agreement", ex.nl_greedy_top1_agreement},
                {"first_half_mean_abs_diff", ex.nl_first_half_mean_abs_diff},
                {"second_half_mean_abs_diff", ex.nl_second_half_mean_abs_diff},
                {"non_monotonic_drift_ok", ex.nl_non_monotonic_drift_ok},
            };
          } else {
            j["nl_logit_parity"] = {
                {"status", "pending_missing_reference_logits"},
                {"reference_logits_present", false},
                {"expected_reference_logits_sha256", ref_logits_sha256},
                {"positions_checked", 0},
                {"eval_logits_sha256", ex.eval_logits_sha256},
            };
          }
          j["greedy_64tok_parity"] = {
              {"prefix_tokens", c_greedy_prefix_tokens},
              {"generated_tokens", static_cast<int>(ex.greedy_tokens.size())},
              {"greedy_tokens_sha256", ex.greedy_tokens_sha256},
              {"ref_prefix_match", ex.greedy_ref_prefix_match},
              {"ref_exact_match_rate", ex.greedy_ref_exact_match_rate},
              {"first_divergent_index", ex.greedy_first_divergent_index},
              {"got_token_at_divergence", ex.greedy_got_token_at_divergence},
              {"ref_token_at_divergence", ex.greedy_ref_token_at_divergence},
              {"vs_c0_prefix_match", ex.greedy_vs_c0_prefix_match},
              {"generated_token_ids", ex.greedy_tokens},
          };
          if (ex.decode_logits_exported) {
            j["greedy_64tok_parity"]["decode_logits_capture"] = {
                {"exported", true},
                {"file", ex.decode_logits_file},
                {"sha256", ex.decode_logits_sha256},
                {"steps", ex.decode_logits_steps},
                {"vocab_size", ex.decode_logits_vocab_size},
                {"prefill_chunk_schedule", ex.decode_logits_prefill_chunks},
                {"cached_single_token_advances", ex.decode_logits_cached_advances},
                {"prompt_prefix_sha256", ex.decode_logits_prompt_prefix_sha256},
                {"gen_prefix_count", ex.decode_logits_gen_prefix_count},
                {"gen_prefix_sha256", ex.decode_logits_gen_prefix_sha256},
                {"common_seq_count", ex.decode_logits_common_seq_count},
                {"common_seq_sha256", ex.decode_logits_common_seq_sha256},
                {"all_finite", ex.decode_logits_all_finite},
                {"step_argmax_verified", ex.decode_logits_step_argmax_verified},
                {"prefix_tokens_matched", ex.decode_logits_prefix_tokens_matched},
                {"common_seq_matched", ex.decode_logits_common_seq_matched},
                {"distinct_from_nl_teacher_forced_logits", true},
            };
          }
          return j;
        };

        const std::vector<std::int32_t> nc_nat = {172};
        const std::vector<std::int32_t> nc_ora = {77};
        const std::vector<std::pair<int, int>> s_none = {};
        const std::vector<std::pair<int, int>> s_p5 = {{11, 5}};
        const std::vector<std::pair<int, int>> s_p14 = {{11, 14}};
        const std::vector<std::pair<int, int>> s_both = {{11, 5}, {11, 14}};

        c0_ex.greedy_vs_c0_prefix_match = static_cast<int>(c0_ex.greedy_tokens.size());
        const auto aud_c0 = audit_causal_intervention_arm(
            "C0_control_free", "control_unmodified_native", c_ref_label, c0_tk, c0_bs, c0_tk, c0_bs, ref_topk,
            ref_biased, c_probes, c_n_moe, c_ne, c_ku, s_none, 4, 42, 3, nc_nat, nc_ora, c_eps, c_mmax,
            real_cfg.n_layer_dense_lead, "C0_control_free");

        const std::string c0_routing_sha =
            sha256_to_hex(sha256_bytes(c0_tk.data(), c0_tk.size() * sizeof(std::int32_t)));
        const bool c0_sha_ok =
            causal_expect_c0_routing_sha256.empty() || (c0_routing_sha == causal_expect_c0_routing_sha256);
        const bool c0_greedy_sha_ok =
            causal_expect_c0_greedy_sha256.empty() || (c0_ex.greedy_tokens_sha256 == causal_expect_c0_greedy_sha256);
        const bool c0_counts_ok =
            causal_expect_c0_counts.empty() ||
            (aud_c0.free_exact_rows == causal_expect_c0_counts[0] &&
             aud_c0.free_boundary_flip_rows == causal_expect_c0_counts[1] &&
             aud_c0.free_unexplained_flip_rows == causal_expect_c0_counts[2]);
        const bool c0_baseline_verified = c0_sha_ok && c0_counts_ok && c0_greedy_sha_ok;
        check(c0_sha_ok, "Causal replay C0 native_routing.i32 SHA-256 matches expected pin (" + c0_routing_sha + ")");
        check(c0_greedy_sha_ok,
              "Causal replay C0 64-tok greedy SHA-256 matches expected pin (" + c0_ex.greedy_tokens_sha256 + ")");
        check(c0_counts_ok,
              "Causal replay C0 counts match expected pin (got exact=" + std::to_string(aud_c0.free_exact_rows) +
                  " boundary=" + std::to_string(aud_c0.free_boundary_flip_rows) +
                  " unexplained=" + std::to_string(aud_c0.free_unexplained_flip_rows) + ")");

        nlohmann::ordered_json causal_doc;
        if (causal_replay_profile == "v1") {
          // Explicit native-only -> oracle-only ID assertions verified by astartes-maxima:
          // L11/pos5: E54 -> E137; L11/pos14: E105 -> E279; negative control L42/pos3: E172 vs E77
          Glm5RouteOverrideSpec sp_c1{"C1_impose_l11_pos5_only_ids", "ids_only", {make_site_entry(11, 5, {54}, {137}, false)}};
          Glm5RouteOverrideSpec sp_c2{"C2_impose_l11_pos14_only_ids", "ids_only", {make_site_entry(11, 14, {105}, {279}, false)}};
          Glm5RouteOverrideSpec sp_c3{"C3_impose_l11_pos5_and_pos14_ids",
                                      "ids_only",
                                      {make_site_entry(11, 5, {54}, {137}, false), make_site_entry(11, 14, {105}, {279}, false)}};
          Glm5RouteOverrideSpec sp_w3{"W3_impose_l11_pos5_and_pos14_ids_and_oracle_weights",
                                      "ids_and_oracle_weights_separate",
                                      {make_site_entry(11, 5, {54}, {137}, true), make_site_entry(11, 14, {105}, {279}, true)}};

          run_causal_arm(&sp_c1, c1_tk, c1_bs, nullptr, c1_ex);
          run_causal_arm(&sp_c2, c2_tk, c2_bs, nullptr, c2_ex);
          run_causal_arm(&sp_c3, c3_tk, c3_bs, nullptr, c3_ex);
          run_causal_arm(&sp_w3, w3_tk, w3_bs, nullptr, w3_ex);

          c1_ex.greedy_vs_c0_prefix_match = prefix_match_len(c1_ex.greedy_tokens, c0_ex.greedy_tokens);
          c2_ex.greedy_vs_c0_prefix_match = prefix_match_len(c2_ex.greedy_tokens, c0_ex.greedy_tokens);
          c3_ex.greedy_vs_c0_prefix_match = prefix_match_len(c3_ex.greedy_tokens, c0_ex.greedy_tokens);
          w3_ex.greedy_vs_c0_prefix_match = prefix_match_len(w3_ex.greedy_tokens, c0_ex.greedy_tokens);

          const auto aud_c1 = audit_causal_intervention_arm(
              "C1_impose_l11_pos5_only_ids", "ids_only", c_ref_label, c1_tk, c1_bs, c0_tk, c0_bs, ref_topk,
              ref_biased, c_probes, c_n_moe, c_ne, c_ku, s_p5, 4, 42, 3, nc_nat, nc_ora, c_eps, c_mmax,
              real_cfg.n_layer_dense_lead, "C0_control_free", 10, 11);
          const auto aud_c2 = audit_causal_intervention_arm(
              "C2_impose_l11_pos14_only_ids", "ids_only", c_ref_label, c2_tk, c2_bs, c0_tk, c0_bs, ref_topk,
              ref_biased, c_probes, c_n_moe, c_ne, c_ku, s_p14, 13, 42, 3, nc_nat, nc_ora, c_eps, c_mmax,
              real_cfg.n_layer_dense_lead, "C0_control_free", 10, 11);
          const auto aud_c3 = audit_causal_intervention_arm(
              "C3_impose_l11_pos5_and_pos14_ids", "ids_only", c_ref_label, c3_tk, c3_bs, c0_tk, c0_bs, ref_topk,
              ref_biased, c_probes, c_n_moe, c_ne, c_ku, s_both, 4, 42, 3, nc_nat, nc_ora, c_eps, c_mmax,
              real_cfg.n_layer_dense_lead, "C0_control_free", 10, 11);
          const auto aud_w3 = audit_causal_intervention_arm(
              "W3_impose_l11_pos5_and_pos14_ids_and_oracle_weights", "ids_and_oracle_weights_separate", c_ref_label,
              w3_tk, w3_bs, c0_tk, c0_bs, ref_topk, ref_biased, c_probes, c_n_moe, c_ne, c_ku, s_both, 4, 42, 3,
              nc_nat, nc_ora, c_eps, c_mmax, real_cfg.n_layer_dense_lead, "C0_control_free", 10, 11);

          check(aud_c0.negative_control.target_expected_id_diff_matched &&
                    aud_c1.negative_control.all_prefix_positions_bitwise_equal &&
                    aud_c1.negative_control.all_prefix_layers_bitwise_equal &&
                    aud_c1.negative_control.same_layer_free_positions_bitwise_equal &&
                    aud_c2.negative_control.all_prefix_positions_bitwise_equal &&
                    aud_c2.negative_control.all_prefix_layers_bitwise_equal &&
                    aud_c2.negative_control.same_layer_free_positions_bitwise_equal &&
                    aud_c3.negative_control.all_prefix_positions_bitwise_equal &&
                    aud_c3.negative_control.all_prefix_layers_bitwise_equal &&
                    aud_c3.negative_control.same_layer_free_positions_bitwise_equal &&
                    aud_w3.negative_control.all_prefix_positions_bitwise_equal &&
                    aud_w3.negative_control.all_prefix_layers_bitwise_equal &&
                    aud_w3.negative_control.same_layer_free_positions_bitwise_equal,
                "Causal intervention negative-control invariance (pos0..4, pos0..13 for C2, L3..10, L11 free, L42/pos3 E172 vs E77)");

          const double total_causal_replay_seconds =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t_causal0).count();
          causal_doc = {
              {"schema_version", 3},
              {"plan_id", "glm5_stage2b_local_causal_replay_v1"},
              {"profile", causal_replay_profile},
              {"execution_mode",
               causal_replay_only ? "causal_replay_only_single_backend_load" : "full_suite3_plus_causal_replay"},
              {"single_backend_load", true},
              {"fresh_session_reset_per_arm", true},
              {"skipped_legacy_suite3_checks", report.skipped_legacy_suite3_checks},
              {"diagnostic_only_non_qualifying", true},
              {"diagnostic_mode",
               has_ref_nl_logits ? "full_routing_greedy_and_nl_logits" : "routing_and_greedy_only_pending_nl_logits"},
              {"readouts_complete", has_ref_nl_logits},
              {"routing_and_greedy_readouts_complete", true},
              {"nl_logit_parity_pending", !has_ref_nl_logits},
              {"pending_reference_logits_sha256", has_ref_nl_logits ? "" : ref_logits_sha256},
              {"checkpoint_manifest_sha256", report.manifest_sha256},
              {"reference_manifest_path", causal_replay_manifest.string()},
              {"reference_label", c_ref_label},
              {"control_native_routing_sha256", c0_routing_sha},
              {"expected_c0_routing_sha256", causal_expect_c0_routing_sha256},
              {"c0_greedy_sha256", c0_ex.greedy_tokens_sha256},
              {"expected_c0_greedy_sha256", causal_expect_c0_greedy_sha256},
              {"expected_c0_counts", causal_expect_c0_counts},
              {"c0_baseline_sha_matched", c0_sha_ok},
              {"c0_baseline_greedy_sha_matched", c0_greedy_sha_ok},
              {"c0_baseline_counts_matched", c0_counts_ok},
              {"c0_baseline_verified", c0_baseline_verified},
              {"timings_seconds",
               {
                   {"pin_verify_seconds", pin_verify_seconds},
                   {"backend_load_seconds", backend_load_seconds},
                   {"exp1_shared_router_seconds", exp1_shared_router_seconds},
                   {"c0_arm_seconds", c0_ex.arm_seconds},
                   {"c1_arm_seconds", c1_ex.arm_seconds},
                   {"c2_arm_seconds", c2_ex.arm_seconds},
                   {"c3_arm_seconds", c3_ex.arm_seconds},
                   {"w3_arm_seconds", w3_ex.arm_seconds},
                   {"total_causal_replay_seconds", total_causal_replay_seconds},
               }},
              {"experiment_1_shared_router_inputs",
               {
                   {"reference_ffn_norm_sha256", ci.ref_ffn_norm_sha256},
                   {"native_cuda_vs_reference", shared_router_audit_to_json(audit_shared_cuda_vs_ref)},
                   {"native_cpu_f64acc_vs_reference", shared_router_audit_to_json(audit_shared_cpu_vs_ref)},
                   {"native_cuda_vs_native_cpu", shared_router_audit_to_json(audit_shared_cuda_vs_cpu)},
                   {"upstream_ffn_norm_residual_native_vs_oracle",
                    {
                        {"overall", router_residual_stats_to_json(ffn_norm_overall)},
                        {"per_layer", ffn_norm_per_layer},
                    }},
               }},
              {"experiment_2_causal_route_imposition",
               {
                   {"C0_control_free", arm_json_with_readouts(aud_c0, c0_ex)},
                   {"C1_impose_l11_pos5_only_ids", arm_json_with_readouts(aud_c1, c1_ex)},
                   {"C2_impose_l11_pos14_only_ids", arm_json_with_readouts(aud_c2, c2_ex)},
                   {"C3_impose_l11_pos5_and_pos14_ids", arm_json_with_readouts(aud_c3, c3_ex)},
                   {"W3_impose_l11_pos5_and_pos14_ids_and_oracle_weights", arm_json_with_readouts(aud_w3, w3_ex)},
               }},
          };
        } else {
          // v2 discriminating diagnostic: intervene ONLY at L20/pos8 on C3 with C3 as paired control,
          // then evaluate residual-warrant gate for separate L41/pos5 test (C5 executed only under v2-l20-pos8-gated-c5 if warranted).
          Glm5RouteOverrideSpec sp_c3{"C3_paired_control_l11_pos5_pos14_ids",
                                      "ids_only",
                                      {make_site_entry(11, 5, {54}, {137}, false), make_site_entry(11, 14, {105}, {279}, false)}};
          Glm5RouteOverrideSpec sp_c4{"C4_impose_c3_plus_l20_pos8_ids",
                                      "ids_only",
                                      {make_site_entry(11, 5, {54}, {137}, false),
                                       make_site_entry(11, 14, {105}, {279}, false),
                                       make_site_entry(20, 8, {137}, {172}, false)}};
          std::vector<std::int32_t> c4_tk, c5_tk;
          std::vector<float> c4_bs, c5_bs;
          CausalArmExtraReadouts c4_ex, c5_ex;

          run_causal_arm(&sp_c3, c3_tk, c3_bs, nullptr, c3_ex);
          run_causal_arm(&sp_c4, c4_tk, c4_bs, nullptr, c4_ex);

          c3_ex.greedy_vs_c0_prefix_match = prefix_match_len(c3_ex.greedy_tokens, c0_ex.greedy_tokens);
          c4_ex.greedy_vs_c0_prefix_match = prefix_match_len(c4_ex.greedy_tokens, c0_ex.greedy_tokens);
          const int c4_greedy_vs_c3_pfx = prefix_match_len(c4_ex.greedy_tokens, c3_ex.greedy_tokens);

          const std::vector<std::pair<int, int>> s_c4 = {{11, 5}, {11, 14}, {20, 8}};
          const auto aud_c3_vs_c0 = audit_causal_intervention_arm(
              "C3_paired_control_l11_pos5_pos14_ids", "ids_only", c_ref_label, c3_tk, c3_bs, c0_tk, c0_bs, ref_topk,
              ref_biased, c_probes, c_n_moe, c_ne, c_ku, s_both, 4, 42, 3, nc_nat, nc_ora, c_eps, c_mmax,
              real_cfg.n_layer_dense_lead, "C0_control_free", 10, 11);
          const auto aud_c4_vs_c3 = audit_causal_intervention_arm(
              "C4_impose_c3_plus_l20_pos8_ids", "ids_only", c_ref_label, c4_tk, c4_bs, c3_tk, c3_bs, ref_topk,
              ref_biased, c_probes, c_n_moe, c_ne, c_ku, s_c4, 7, 42, 3, nc_nat, nc_ora, c_eps, c_mmax,
              real_cfg.n_layer_dense_lead, "C3_paired_control_l11_pos5_pos14_ids", 19, 20);
          const auto aud_c4_vs_c0 = audit_causal_intervention_arm(
              "C4_impose_c3_plus_l20_pos8_ids", "ids_only", c_ref_label, c4_tk, c4_bs, c0_tk, c0_bs, ref_topk,
              ref_biased, c_probes, c_n_moe, c_ne, c_ku, s_c4, 4, 42, 3, nc_nat, nc_ora, c_eps, c_mmax,
              real_cfg.n_layer_dense_lead, "C0_control_free", 10, -1);

          const std::string c3_routing_sha =
              sha256_to_hex(sha256_bytes(c3_tk.data(), c3_tk.size() * sizeof(std::int32_t)));
          const std::string c3_mismatch_sig_sha = compute_causal_mismatch_signature_sha256(aud_c3_vs_c0);
          const std::vector<std::int32_t> eff_c3_counts =
              causal_expect_c3_counts.empty() ? std::vector<std::int32_t>{594, 3, 73} : causal_expect_c3_counts;
          const std::string eff_c3_mismatch_sig_sha =
              causal_expect_c3_mismatch_sig_sha256.empty()
                  ? std::string("87b8410daa65a36abcf0e1edf1004162ba22977544d4b6784880c9f1ff317f7b")
                  : causal_expect_c3_mismatch_sig_sha256;
          const std::string eff_c3_greedy_sha =
              causal_expect_c3_greedy_sha256.empty()
                  ? std::string("02e85cc818bad72a777ff9d49e3a6a5840e40f6be4f133a6d6d36ccd77ccfcfe")
                  : causal_expect_c3_greedy_sha256;
          const bool c3_sha_ok =
              causal_expect_c3_routing_sha256.empty() || (c3_routing_sha == causal_expect_c3_routing_sha256);
          const bool c3_counts_ok = (aud_c3_vs_c0.free_exact_rows == eff_c3_counts[0] &&
                                     aud_c3_vs_c0.free_boundary_flip_rows == eff_c3_counts[1] &&
                                     aud_c3_vs_c0.free_unexplained_flip_rows == eff_c3_counts[2]);
          const bool c3_mismatch_sig_ok = (c3_mismatch_sig_sha == eff_c3_mismatch_sig_sha);
          const bool c3_greedy_sha_ok = (c3_ex.greedy_tokens_sha256 == eff_c3_greedy_sha);
          const bool c3_paired_control_verified = c3_sha_ok && c3_counts_ok && c3_mismatch_sig_ok && c3_greedy_sha_ok;
          check(c3_sha_ok, "Causal replay v2 C3 paired control SHA-256 matched (" + c3_routing_sha + ")");
          check(c3_counts_ok,
                "Causal replay v2 C3 paired control counts matched pin (got exact=" +
                    std::to_string(aud_c3_vs_c0.free_exact_rows) +
                    " boundary=" + std::to_string(aud_c3_vs_c0.free_boundary_flip_rows) +
                    " unexplained=" + std::to_string(aud_c3_vs_c0.free_unexplained_flip_rows) + ")");
          check(c3_mismatch_sig_ok,
                "Causal replay v2 C3 paired control 76-mismatch signature SHA-256 matched pin (got " +
                    c3_mismatch_sig_sha + ")");
          check(c3_greedy_sha_ok,
                "Causal replay v2 C3 paired control 64-tok greedy SHA-256 matched pin (got " +
                    c3_ex.greedy_tokens_sha256 + ")");
          check(aud_c0.negative_control.target_expected_id_diff_matched &&
                    aud_c3_vs_c0.negative_control.all_prefix_positions_bitwise_equal &&
                    aud_c3_vs_c0.negative_control.all_prefix_layers_bitwise_equal &&
                    aud_c3_vs_c0.negative_control.same_layer_free_positions_bitwise_equal &&
                    aud_c4_vs_c3.all_imposed_sites_matched_ref &&
                    aud_c4_vs_c3.negative_control.all_prefix_positions_bitwise_equal &&
                    aud_c4_vs_c3.negative_control.all_prefix_layers_bitwise_equal &&
                    aud_c4_vs_c3.negative_control.same_layer_free_positions_bitwise_equal &&
                    aud_c4_vs_c3.negative_control.target_topk_bitwise_equal_vs_control &&
                    aud_c4_vs_c3.negative_control.target_scores_bitwise_equal_vs_control &&
                    aud_c4_vs_c3.negative_control.target_expected_id_diff_matched &&
                    aud_c4_vs_c0.negative_control.all_prefix_positions_bitwise_equal &&
                    aud_c4_vs_c0.negative_control.all_prefix_layers_bitwise_equal,
                "Causal replay v2 C4 vs paired-control C3 causal-cone invariance (pos0..7, L3..19, L20 free, L42/pos3)");

          const auto c5_warrant = evaluate_c5_l41_pos5_warrant(aud_c4_vs_c0, aud_c4_vs_c3);
          const bool run_c5 =
              (causal_replay_profile == "v2-l20-pos8-gated-c5") && c3_paired_control_verified && c5_warrant.warranted;

          nlohmann::ordered_json c4_json = arm_json_with_readouts(aud_c4_vs_c3, c4_ex);
          c4_json["greedy_64tok_parity"]["vs_c3_prefix_match"] = c4_greedy_vs_c3_pfx;
          c4_json["audit_vs_c0"] = causal_arm_audit_to_json(aud_c4_vs_c0);

          nlohmann::ordered_json exp2_v2 = {
              {"C0_control_free", arm_json_with_readouts(aud_c0, c0_ex)},
              {"C3_paired_control_l11_pos5_pos14_ids", arm_json_with_readouts(aud_c3_vs_c0, c3_ex)},
              {"C4_impose_c3_plus_l20_pos8_ids", c4_json},
          };

          nlohmann::ordered_json c5_warrant_json = c5_l41_pos5_warrant_to_json(c5_warrant);
          c5_warrant_json["gated_c5_enabled_by_profile"] = (causal_replay_profile == "v2-l20-pos8-gated-c5");
          c5_warrant_json["c5_executed"] = run_c5;

          if (run_c5) {
            Glm5RouteOverrideSpec sp_c5{"C5_impose_c4_plus_l41_pos5_ids",
                                        "ids_only",
                                        {make_site_entry(11, 5, {54}, {137}, false),
                                         make_site_entry(11, 14, {105}, {279}, false),
                                         make_site_entry(20, 8, {137}, {172}, false),
                                         make_site_entry(41, 5, {150}, {50}, false)}};
            run_causal_arm(&sp_c5, c5_tk, c5_bs, nullptr, c5_ex);
            c5_ex.greedy_vs_c0_prefix_match = prefix_match_len(c5_ex.greedy_tokens, c0_ex.greedy_tokens);
            const int c5_greedy_vs_c3_pfx = prefix_match_len(c5_ex.greedy_tokens, c3_ex.greedy_tokens);
            const int c5_greedy_vs_c4_pfx = prefix_match_len(c5_ex.greedy_tokens, c4_ex.greedy_tokens);
            const std::vector<std::pair<int, int>> s_c5 = {{11, 5}, {11, 14}, {20, 8}, {41, 5}};
            const auto aud_c5_vs_c4 = audit_causal_intervention_arm(
                "C5_impose_c4_plus_l41_pos5_ids", "ids_only", c_ref_label, c5_tk, c5_bs, c4_tk, c4_bs, ref_topk,
                ref_biased, c_probes, c_n_moe, c_ne, c_ku, s_c5, 4, 42, 3, nc_nat, nc_ora, c_eps, c_mmax,
                real_cfg.n_layer_dense_lead, "C4_impose_c3_plus_l20_pos8_ids", 40, 41);
            const auto aud_c5_vs_c0 = audit_causal_intervention_arm(
                "C5_impose_c4_plus_l41_pos5_ids", "ids_only", c_ref_label, c5_tk, c5_bs, c0_tk, c0_bs, ref_topk,
                ref_biased, c_probes, c_n_moe, c_ne, c_ku, s_c5, 4, 42, 3, nc_nat, nc_ora, c_eps, c_mmax,
                real_cfg.n_layer_dense_lead, "C0_control_free", 10, -1);
            check(aud_c5_vs_c4.all_imposed_sites_matched_ref &&
                      aud_c5_vs_c4.negative_control.all_prefix_positions_bitwise_equal &&
                      aud_c5_vs_c4.negative_control.all_prefix_layers_bitwise_equal &&
                      aud_c5_vs_c4.negative_control.same_layer_free_positions_bitwise_equal &&
                      aud_c5_vs_c4.negative_control.target_topk_bitwise_equal_vs_control &&
                      aud_c5_vs_c4.negative_control.target_scores_bitwise_equal_vs_control &&
                      aud_c5_vs_c4.negative_control.target_expected_id_diff_matched &&
                      aud_c5_vs_c0.negative_control.all_prefix_positions_bitwise_equal,
                  "Causal replay v2 gated C5 vs paired-control C4 causal-cone invariance (pos0..4, L3..40, L41 free, L42/pos3)");
            nlohmann::ordered_json c5_json = arm_json_with_readouts(aud_c5_vs_c4, c5_ex);
            c5_json["greedy_64tok_parity"]["vs_c3_prefix_match"] = c5_greedy_vs_c3_pfx;
            c5_json["greedy_64tok_parity"]["vs_c4_prefix_match"] = c5_greedy_vs_c4_pfx;
            c5_json["audit_vs_c0"] = causal_arm_audit_to_json(aud_c5_vs_c0);
            exp2_v2["C5_impose_c4_plus_l41_pos5_ids"] = c5_json;
          }

          const double total_causal_replay_seconds =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t_causal0).count();
          nlohmann::ordered_json v2_timings = {
              {"pin_verify_seconds", pin_verify_seconds},
              {"backend_load_seconds", backend_load_seconds},
              {"exp1_shared_router_seconds", exp1_shared_router_seconds},
              {"c0_arm_seconds", c0_ex.arm_seconds},
              {"c3_arm_seconds", c3_ex.arm_seconds},
              {"c4_arm_seconds", c4_ex.arm_seconds},
              {"total_causal_replay_seconds", total_causal_replay_seconds},
          };
          if (run_c5) {
            v2_timings["c5_arm_seconds"] = c5_ex.arm_seconds;
          }

          causal_doc = {
              {"schema_version", 3},
              {"plan_id", "glm5_stage2b_causal_replay_v2_l20_pos8"},
              {"profile", causal_replay_profile},
              {"execution_mode",
               causal_replay_only ? "causal_replay_only_single_backend_load" : "full_suite3_plus_causal_replay"},
              {"single_backend_load", true},
              {"fresh_session_reset_per_arm", true},
              {"skipped_legacy_suite3_checks", report.skipped_legacy_suite3_checks},
              {"diagnostic_only_non_qualifying", true},
              {"diagnostic_mode",
               has_ref_nl_logits ? "full_routing_greedy_and_nl_logits" : "routing_and_greedy_only_pending_nl_logits"},
              {"readouts_complete", has_ref_nl_logits},
              {"routing_and_greedy_readouts_complete", true},
              {"nl_logit_parity_pending", !has_ref_nl_logits},
              {"pending_reference_logits_sha256", has_ref_nl_logits ? "" : ref_logits_sha256},
              {"checkpoint_manifest_sha256", report.manifest_sha256},
              {"reference_manifest_path", causal_replay_manifest.string()},
              {"reference_label", c_ref_label},
              {"control_native_routing_sha256", c0_routing_sha},
              {"expected_c0_routing_sha256", causal_expect_c0_routing_sha256},
              {"c0_greedy_sha256", c0_ex.greedy_tokens_sha256},
              {"expected_c0_greedy_sha256", causal_expect_c0_greedy_sha256},
              {"expected_c0_counts", causal_expect_c0_counts},
              {"c0_baseline_sha_matched", c0_sha_ok},
              {"c0_baseline_greedy_sha_matched", c0_greedy_sha_ok},
              {"c0_baseline_counts_matched", c0_counts_ok},
              {"c0_baseline_verified", c0_baseline_verified},
              {"c3_paired_control_routing_sha256", c3_routing_sha},
              {"expected_c3_routing_sha256", causal_expect_c3_routing_sha256},
              {"expected_c3_counts", eff_c3_counts},
              {"c3_paired_control_sha_matched", c3_sha_ok},
              {"c3_paired_control_counts_matched", c3_counts_ok},
              {"c3_paired_control_mismatch_signature_sha256", c3_mismatch_sig_sha},
              {"expected_c3_mismatch_signature_sha256", eff_c3_mismatch_sig_sha},
              {"c3_paired_control_mismatch_signature_matched", c3_mismatch_sig_ok},
              {"c3_paired_control_greedy_sha256", c3_ex.greedy_tokens_sha256},
              {"expected_c3_greedy_sha256", eff_c3_greedy_sha},
              {"c3_paired_control_greedy_sha_matched", c3_greedy_sha_ok},
              {"c3_paired_control_verified", c3_paired_control_verified},
              {"c5_l41_pos5_warrant_decision", c5_warrant_json},
              {"timings_seconds", v2_timings},
              {"experiment_1_shared_router_inputs",
               {
                   {"reference_ffn_norm_sha256", ci.ref_ffn_norm_sha256},
                   {"native_cuda_vs_reference", shared_router_audit_to_json(audit_shared_cuda_vs_ref)},
                   {"native_cpu_f64acc_vs_reference", shared_router_audit_to_json(audit_shared_cpu_vs_ref)},
                   {"native_cuda_vs_native_cpu", shared_router_audit_to_json(audit_shared_cuda_vs_cpu)},
                   {"upstream_ffn_norm_residual_native_vs_oracle",
                    {
                        {"overall", router_residual_stats_to_json(ffn_norm_overall)},
                        {"per_layer", ffn_norm_per_layer},
                    }},
               }},
              {"experiment_2_causal_route_imposition", exp2_v2},
          };
        }
        if (!write_json_atomic(causal_replay_out, causal_doc)) {
          throw std::runtime_error("failed writing --causal-replay-out: " + causal_replay_out.string());
        }
        report.causal_replay_executed = true;
      }

      if (causal_replay_only) {
        const auto rep_final = backend.residency_report();
        const auto ts_final = backend.tier_stats();
        report.budget.total_routed_experts = ts_final.total_routed_experts;
        report.budget.hot_experts = ts_final.hot_experts;
        report.budget.warm_experts = ts_final.warm_experts;
        report.budget.cold_experts = ts_final.cold_experts;
        report.budget.lru_slots = ts_final.lru_slots;
        report.budget.hot_hits = ts_final.hot_hits;
        report.budget.lru_hits = ts_final.lru_hits;
        report.budget.warm_hits = ts_final.warm_hits;
        report.budget.cold_hits = ts_final.cold_hits;
        report.budget.evictions = ts_final.evictions;
        report.budget.h2d_bytes = ts_final.h2d_bytes;
        report.budget.willneed_calls = ts_final.willneed_calls;
        report.budget.willneed_bytes = ts_final.willneed_bytes;
        report.budget.reader_wait_events = ts_final.reader_wait_events;
        report.budget.vram_device_bytes = rep_final.device_bytes;
        report.budget.vram_weights_bytes = rep_final.weights_device_bytes;
        report.budget.vram_state_bytes = rep_final.state_device_bytes;
        report.budget.vram_cache_bytes = rep_final.cache_device_bytes;
        report.budget.host_ram_bytes = rep_final.host_ram_bytes;
        report.budget.mmap_bytes = rep_final.mmap_bytes;
        report.budget.process_rss_bytes = rep_final.process_rss_bytes;
        report.budget.vram_peak_bytes = backend.peak_device_bytes();
        report.budget.vram_budget_enforced =
            (plan.fits_within_budget && report.budget.vram_peak_bytes > 0 &&
             report.budget.vram_peak_bytes <= plan.vram_budget_limit_bytes &&
             rep_final.device_bytes <= plan.vram_budget_limit_bytes);
        check(report.budget.vram_budget_enforced,
              "Suite 3 causal-replay-only peak VRAM (" + std::to_string(report.budget.vram_peak_bytes) +
                  " B) <= budget limit (" + std::to_string(plan.vram_budget_limit_bytes) + " B)");
        if (expect_tier_mode == "all-hot") {
          check(ts_final.hot_experts == ts_final.total_routed_experts && ts_final.warm_experts == 0 &&
                    ts_final.cold_experts == 0 && ts_final.hot_hits > 0,
                "Suite 3 causal-replay-only all-hot arm served 100% HOT experts");
        }
        check(report.budget.post_park_freed_bytes == 0,
              "Suite 3 causal-replay-only skipped #836 park_weights() (zero freed/reloaded VRAM)");
      }

      report.suite3_real_model.passed = (g_failures == fail_before_s3);
    } catch (const std::exception& ex) {
      ++g_failures;
      std::cerr << "FAIL (Suite 3 exception): " << ex.what() << "\n";
    }
  } else {
    report.suite3_real_model.skipped = true;
  }

  report.total_failures = g_failures;
  report.stop_signal = static_cast<int>(g_stop_signal);
  (void)evaluate_phase2_qualification(report, mode != "synthetic");

  if (!output_json.empty()) {
    (void)write_json_atomic(output_json, phase2_report_to_json(report));
  }
  const bool pass_ok = (mode == "synthetic" || report.diagnostic_smoke) ? report.diagnostic_passed : report.qualified;
  std::cout << "test_glm5_gpu_gate2: mode=" << mode << " diagnostic_smoke=" << (report.diagnostic_smoke ? "true" : "false")
            << " causal_replay_only=" << (report.causal_replay_only ? "true" : "false")
            << " diagnostic_passed=" << (report.diagnostic_passed ? "true" : "false")
            << " checks=" << g_checks << " failures=" << g_failures
            << " qualified=" << (report.qualified ? "true" : "false") << " reason=" << report.qualification_reason
            << "\n";
  return pass_ok ? 0 : 1;
}
