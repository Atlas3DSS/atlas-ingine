#include "core/arena.h"
#include "glm5/glm5_backend.h"
#include "glm5/glm5_config.h"
#include "glm5/glm5_cuda_runner.h"
#include "glm5/glm5_cuda_tc.h"
#include "glm5/glm5_parked_cache.h"
#include "glm5/glm5_runtime_backend.h"
#include "glm5/glm5_safetensors.h"
#include "ingine/model_backend.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ingine::glm5;
using namespace ingine::model;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

struct StTensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::byte> bytes;
};

void write_safetensors_file(const std::filesystem::path& path, const std::vector<StTensorSpec>& tensors) {
  nlohmann::json hdr = nlohmann::json::object();
  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    hdr[t.name] = {
        {"dtype", t.dtype},
        {"shape", t.shape},
        {"data_offsets", nlohmann::json::array({offset, offset + t.bytes.size()})},
    };
    offset += t.bytes.size();
  }
  const std::string hdr_str = hdr.dump();
  const std::uint64_t hdr_len = hdr_str.size();
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path.string());
  out.write(reinterpret_cast<const char*>(&hdr_len), 8);
  out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& t : tensors) {
    if (!t.bytes.empty()) {
      out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
  }
  out.flush();
}

std::vector<std::byte> to_bytes_f32(const std::vector<float>& v) {
  std::vector<std::byte> out(v.size() * sizeof(float));
  if (!v.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

std::vector<std::byte> to_bytes_bf16(const std::vector<float>& v) {
  std::vector<std::uint16_t> u(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) u[i] = glm5_f32_to_bf16_bits(v[i]);
  std::vector<std::byte> out(u.size() * sizeof(std::uint16_t));
  if (!u.empty()) std::memcpy(out.data(), u.data(), out.size());
  return out;
}

std::vector<float> rand_f32(std::mt19937& rng, std::size_t n, float scale = 0.25f) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (float& x : v) x = dist(rng);
  return v;
}

void add_nvfp4_proj_tensors(std::vector<StTensorSpec>& dst, const std::string& prefix, int out_dim, int in_dim,
                            std::mt19937& rng) {
  const auto w_f32 = rand_f32(rng, static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim), 0.25f);
  const auto bundle = glm5_nvfp4_quantize_bundle_cpu(w_f32, out_dim, in_dim, 1.0f);
  Glm5Nvfp4BundleHeader hdr{};
  std::memcpy(&hdr, bundle.data(), sizeof(hdr));
  const std::size_t w_bytes = static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim / 2);
  const std::size_t s_bytes = static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim / 16);

  std::vector<std::byte> packed(bundle.begin() + sizeof(hdr), bundle.begin() + sizeof(hdr) + w_bytes);
  std::vector<std::byte> scales(bundle.begin() + static_cast<std::ptrdiff_t>(hdr.scales_offset),
                                bundle.begin() + static_cast<std::ptrdiff_t>(hdr.scales_offset + s_bytes));

  dst.push_back(StTensorSpec{prefix + ".weight", "U8",
                             {static_cast<std::uint64_t>(out_dim), static_cast<std::uint64_t>(in_dim / 2)},
                             std::move(packed)});
  dst.push_back(StTensorSpec{prefix + ".weight_scale", "F8_E4M3",
                             {static_cast<std::uint64_t>(out_dim), static_cast<std::uint64_t>(in_dim / 16)},
                             std::move(scales)});
  dst.push_back(StTensorSpec{prefix + ".weight_scale_2", "F32", {1}, to_bytes_f32({hdr.weight_scale_2})});
  dst.push_back(StTensorSpec{prefix + ".input_scale", "F32", {1}, to_bytes_f32({1.0f})});
}

struct SyntheticCheckpoint {
  std::filesystem::path dir;
  std::filesystem::path pins_json;
  std::map<std::string, std::array<std::uint8_t, 32>> pins;
  ~SyntheticCheckpoint() {
    std::error_code ec;
    if (!dir.empty()) std::filesystem::remove_all(dir, ec);
  }
};

SyntheticCheckpoint build_synthetic_nvfp4_checkpoint() {
  SyntheticCheckpoint sc;
  sc.dir = std::filesystem::temp_directory_path() / ("glm5_nvfp4_gpu_test_" + std::to_string(::getpid()));
  std::filesystem::remove_all(sc.dir);
  std::filesystem::create_directories(sc.dir);

  std::mt19937 rng(20261201);
  const int H = 32, V = 48, hc = 2, hc_mix = hc * hc + 2 * hc;
  const int nh = 2, dk = 16, d_inner = nh * dk, d_conv = 4;
  const int q_lora = 16, kv_lora = 32, mk = 16, mv = 16;
  const int idx_h = 2, idx_d = 16, idx_kpool = 4;
  const int n_ff = 64, ff_exp = 32, n_exp = 4, k_used = 2, n_sh = 1;

  nlohmann::json cfg_json = {
      {"architectures", {"Glm5NextForConditionalGeneration"}},
      {"model_type", "glm5_next"},
      {"text_config",
       {
           {"model_type", "glm5_next_text"},
           {"hidden_size", H},
           {"num_hidden_layers", 4},
           {"num_attention_heads", nh},
           {"num_key_value_heads", nh},
           {"vocab_size", V},
           {"max_position_embeddings", 256},
           {"rms_norm_eps", 1e-5},
           {"layer_norm_eps", 1e-5},
           {"q_lora_rank", q_lora},
           {"kv_lora_rank", kv_lora},
           {"qk_nope_head_dim", mk},
           {"qk_rope_head_dim", 0},
           {"v_head_dim", mv},
           {"mla_use_nope", true},
           {"linear_attn_config",
            {{"num_heads", nh}, {"head_dim", dk}, {"short_conv_kernel_size", d_conv}, {"gate_lower_bound", -5.0}}},
           {"layer_types", {"linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention"}},
           {"mlp_layer_types", {"dense", "dense", "sparse", "sparse"}},
           {"first_k_dense_replace", 2},
           {"intermediate_size", n_ff},
           {"moe_intermediate_size", ff_exp},
           {"n_routed_experts", n_exp},
           {"num_experts_per_tok", k_used},
           {"n_shared_experts", n_sh},
           {"routed_scaling_factor", 2.5},
           {"norm_topk_prob", true},
           {"scoring_func", "sigmoid"},
           {"topk_method", "noaux_tc"},
           {"swiglu_limit", 10.0},
           {"index_n_heads", idx_h},
           {"index_head_dim", idx_d},
           {"index_topk", 16},
           {"index_kpool", idx_kpool},
           {"index_kpool_always_select_tail", true},
           {"indexer_types", {"full", "full", "full", "full"}},
           {"mhc", true},
           {"hc_mult", hc},
           {"hc_sinkhorn_iters", 4},
           {"hc_eps", 1e-6},
           {"num_nextn_predict_layers", 0},
       }},
  };
  {
    std::ofstream f(sc.dir / "config.json");
    f << cfg_json.dump(2);
  }
  {
    nlohmann::json qj = {{"producer", {{"name", "modelopt"}}},
                         {"quantization", {{"quant_algo", "NVFP4"}, {"group_size", 16}}}};
    std::ofstream f(sc.dir / "hf_quant_config.json");
    f << qj.dump(2);
  }

  const std::string pfx = "model.language_model.";
  std::vector<StTensorSpec> shard1;
  std::vector<StTensorSpec> shard2;

  auto add_bf16 = [&](std::vector<StTensorSpec>& dst, const std::string& name, std::vector<std::uint64_t> shape,
                      float scale = 0.2f) {
    std::size_t n = 1;
    for (auto d : shape) n *= d;
    dst.push_back(StTensorSpec{name, "BF16", std::move(shape), to_bytes_bf16(rand_f32(rng, n, scale))});
  };
  auto add_norm_bf16 = [&](std::vector<StTensorSpec>& dst, const std::string& name, int dim) {
    std::vector<float> ones(static_cast<std::size_t>(dim), 1.0f);
    dst.push_back(StTensorSpec{name, "BF16", {static_cast<std::uint64_t>(dim)}, to_bytes_bf16(ones)});
  };
  auto add_f32 = [&](std::vector<StTensorSpec>& dst, const std::string& name, std::vector<std::uint64_t> shape,
                     std::vector<float> vals) {
    dst.push_back(StTensorSpec{name, "F32", std::move(shape), to_bytes_f32(vals)});
  };

  add_bf16(shard1, pfx + "embed_tokens.weight", {V, H}, 0.5f);
  add_norm_bf16(shard1, pfx + "norm.weight", H);
  add_bf16(shard1, "lm_head.weight", {V, H}, 0.3f);

  for (int il = 0; il < 4; ++il) {
    const std::string lp = pfx + "layers." + std::to_string(il) + ".";
    add_norm_bf16(shard1, lp + "input_layernorm.weight", H);
    add_norm_bf16(shard1, lp + "post_attention_layernorm.weight", H);
    add_bf16(shard1, lp + "hc_attn_fn", {static_cast<std::uint64_t>(hc_mix), static_cast<std::uint64_t>(hc * H)}, 0.1f);
    add_f32(shard1, lp + "hc_attn_base", {static_cast<std::uint64_t>(hc_mix)}, rand_f32(rng, hc_mix, 0.1f));
    add_f32(shard1, lp + "hc_attn_scale", {3}, {0.1f, 0.1f, 0.1f});
    add_bf16(shard1, lp + "hc_ffn_fn", {static_cast<std::uint64_t>(hc_mix), static_cast<std::uint64_t>(hc * H)}, 0.1f);
    add_f32(shard1, lp + "hc_ffn_base", {static_cast<std::uint64_t>(hc_mix)}, rand_f32(rng, hc_mix, 0.1f));
    add_f32(shard1, lp + "hc_ffn_scale", {3}, {0.1f, 0.1f, 0.1f});

    const std::string ap = lp + "self_attn.";
    if (il < 3) {
      add_bf16(shard1, ap + "q_proj.weight", {d_inner, H});
      add_bf16(shard1, ap + "k_proj.weight", {d_inner, H});
      add_bf16(shard1, ap + "v_proj.weight", {d_inner, H});
      add_f32(shard1, ap + "q_conv1d.weight", {d_inner, 1, d_conv}, rand_f32(rng, d_inner * d_conv, 0.2f));
      add_f32(shard1, ap + "k_conv1d.weight", {d_inner, 1, d_conv}, rand_f32(rng, d_inner * d_conv, 0.2f));
      add_f32(shard1, ap + "v_conv1d.weight", {d_inner, 1, d_conv}, rand_f32(rng, d_inner * d_conv, 0.2f));
      add_bf16(shard1, ap + "f_a_proj.weight", {dk, H});
      add_bf16(shard1, ap + "f_b_proj.weight", {d_inner, dk});
      add_f32(shard1, ap + "dt_bias", {d_inner}, rand_f32(rng, d_inner, 0.1f));
      add_f32(shard1, ap + "A_log", {nh}, rand_f32(rng, nh, 0.3f));
      add_bf16(shard1, ap + "b_proj.weight", {nh, H});
      add_bf16(shard1, ap + "g_a_proj.weight", {dk, H});
      add_bf16(shard1, ap + "g_b_proj.weight", {d_inner, dk});
      add_norm_bf16(shard1, ap + "o_norm.weight", dk);
      add_bf16(shard1, ap + "o_proj.weight", {H, d_inner});
    } else {
      add_norm_bf16(shard1, ap + "q_a_layernorm.weight", q_lora);
      add_norm_bf16(shard1, ap + "kv_a_layernorm.weight", kv_lora);
      add_bf16(shard1, ap + "q_a_proj.weight", {q_lora, H});
      add_bf16(shard1, ap + "q_b_proj.weight", {nh * mk, q_lora});
      add_bf16(shard1, ap + "kv_a_proj_with_mqa.weight", {kv_lora, H});
      add_bf16(shard1, ap + "kv_b_proj.weight", {static_cast<std::uint64_t>(nh) * (mk + mv), kv_lora});
      add_bf16(shard1, ap + "o_proj.weight", {H, nh * mv});

      const std::string ip = ap + "indexer.";
      add_norm_bf16(shard1, ip + "k_norm.weight", idx_d);
      add_f32(shard1, ip + "k_norm.bias", {idx_d}, rand_f32(rng, idx_d, 0.05f));
      add_bf16(shard1, ip + "weights_proj.weight", {idx_h, H});
      add_bf16(shard1, ip + "wk.weight", {idx_d, H});
      add_bf16(shard1, ip + "wq_b.weight", {idx_h * idx_d, q_lora});
      add_bf16(shard1, ip + "index_kpool_compress_ape", {idx_kpool, idx_d}, 0.1f);
      add_bf16(shard1, ip + "index_kpool_compress_gate", {idx_d, H});
    }

    const std::string mp = lp + "mlp.";
    if (il < 2) {
      add_nvfp4_proj_tensors(shard1, mp + "gate_proj", n_ff, H, rng);
      add_nvfp4_proj_tensors(shard1, mp + "up_proj", n_ff, H, rng);
      add_nvfp4_proj_tensors(shard1, mp + "down_proj", H, n_ff, rng);
    } else {
      add_bf16(shard1, mp + "gate.weight", {n_exp, H});
      add_f32(shard1, mp + "gate.e_score_correction_bias", {n_exp}, rand_f32(rng, n_exp, 0.05f));
      add_bf16(shard1, mp + "shared_experts.gate_proj.weight", {ff_exp * n_sh, H});
      add_bf16(shard1, mp + "shared_experts.up_proj.weight", {ff_exp * n_sh, H});
      add_bf16(shard1, mp + "shared_experts.down_proj.weight", {H, ff_exp * n_sh});
      for (int e = 0; e < n_exp; ++e) {
        const std::string ep = mp + "experts." + std::to_string(e) + ".";
        add_nvfp4_proj_tensors(shard2, ep + "gate_proj", ff_exp, H, rng);
        add_nvfp4_proj_tensors(shard2, ep + "up_proj", ff_exp, H, rng);
        add_nvfp4_proj_tensors(shard2, ep + "down_proj", H, ff_exp, rng);
      }
    }
  }

  const std::string f1 = "model-00001-of-00002.safetensors";
  const std::string f2 = "model-00002-of-00002.safetensors";
  write_safetensors_file(sc.dir / f1, shard1);
  write_safetensors_file(sc.dir / f2, shard2);

  nlohmann::json wmap = nlohmann::json::object();
  for (const auto& t : shard1) wmap[t.name] = f1;
  for (const auto& t : shard2) wmap[t.name] = f2;
  {
    std::ofstream f(sc.dir / "model.safetensors.index.json");
    f << nlohmann::json({{"metadata", {{"total_size", 0}}}, {"weight_map", wmap}}).dump(2);
  }

  auto hash_file = [](const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::vector<std::uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return sha256_bytes(buf.data(), buf.size());
  };
  auto to_hex = [](const std::array<std::uint8_t, 32>& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
      out[2 * i] = kHex[(d[i] >> 4) & 0xFu];
      out[2 * i + 1] = kHex[d[i] & 0xFu];
    }
    return out;
  };
  sc.pins = {{f1, hash_file(sc.dir / f1)}, {f2, hash_file(sc.dir / f2)}};
  sc.pins_json = sc.dir / "pins.json";
  nlohmann::json pj = {{"files", {{f1, to_hex(sc.pins[f1])}, {f2, to_hex(sc.pins[f2])}}}};
  {
    std::ofstream f(sc.pins_json);
    f << pj.dump(2);
  }
  return sc;
}

void test_nvfp4_and_tc_kernels_gpu() {
  std::mt19937 rng(777);
  const int N = 48, K = 64;
  const auto w_orig = rand_f32(rng, static_cast<std::size_t>(N) * K, 1.2f);
  const auto bundle = glm5_nvfp4_quantize_bundle_cpu(w_orig, N, K, 1.0f);
  const auto w_cpu = glm5_nvfp4_dequant_bundle_cpu(bundle);

  cudaStream_t stream = nullptr;
  cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

  ingine::DeviceBuffer d_bundle(bundle.size());
  d_bundle.copy_from_host(bundle.data(), bundle.size());
  ingine::DeviceBuffer d_w_out(static_cast<std::size_t>(N) * K * sizeof(float));
  glm5_cuda_dequant_nvfp4_bundle_f32(d_bundle.p, static_cast<float*>(d_w_out.p), N, K, stream);
  cudaStreamSynchronize(stream);

  std::vector<float> w_gpu(static_cast<std::size_t>(N) * K);
  cudaMemcpy(w_gpu.data(), d_w_out.p, w_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
  float max_dq_diff = 0.0f;
  for (std::size_t i = 0; i < w_cpu.size(); ++i) {
    max_dq_diff = std::max(max_dq_diff, std::fabs(w_cpu[i] - w_gpu[i]));
  }
  check(max_dq_diff < 1e-5f,
        "GPU vs CPU NVFP4 dequant max_abs_diff=" + std::to_string(max_dq_diff));

  // Verify direct NVFP4 linear + Glm5TcContext NVFP4/BF16 linear for T=1, 4, 16.
  Glm5TcContext tc(0);
  std::vector<std::uint16_t> w_bf16(w_cpu.size());
  for (std::size_t i = 0; i < w_cpu.size(); ++i) w_bf16[i] = glm5_f32_to_bf16_bits(w_cpu[i]);
  ingine::DeviceBuffer d_w_bf16(w_bf16.size() * sizeof(std::uint16_t));
  d_w_bf16.copy_from_host(w_bf16.data(), d_w_bf16.bytes);

  for (int T : {1, 4, 16}) {
    const auto x_h = rand_f32(rng, static_cast<std::size_t>(T) * K, 1.0f);
    std::vector<float> y_ref(static_cast<std::size_t>(T) * N, 0.0f);
    for (int t = 0; t < T; ++t) {
      for (int o = 0; o < N; ++o) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += static_cast<double>(x_h[static_cast<std::size_t>(t) * K + k]) *
                 static_cast<double>(w_cpu[static_cast<std::size_t>(o) * K + k]);
        }
        y_ref[static_cast<std::size_t>(t) * N + o] = static_cast<float>(acc);
      }
    }

    ingine::DeviceBuffer d_x(x_h.size() * sizeof(float));
    d_x.copy_from_host(x_h.data(), d_x.bytes);
    ingine::DeviceBuffer d_y(y_ref.size() * sizeof(float));

    glm5_cuda_linear_nvfp4_direct(d_bundle.p, static_cast<const float*>(d_x.p), static_cast<float*>(d_y.p), T, N, K,
                                  stream);
    cudaStreamSynchronize(stream);
    std::vector<float> y_direct(y_ref.size());
    cudaMemcpy(y_direct.data(), d_y.p, d_y.bytes, cudaMemcpyDeviceToHost);
    float diff_direct = 0.0f;
    for (std::size_t i = 0; i < y_ref.size(); ++i) diff_direct = std::max(diff_direct, std::fabs(y_ref[i] - y_direct[i]));
    check(diff_direct < 1e-3f,
          "NVFP4 direct linear T=" + std::to_string(T) + " max_diff=" + std::to_string(diff_direct));

    tc.linear_nvfp4(d_bundle.p, static_cast<const float*>(d_x.p), static_cast<float*>(d_y.p), T, N, K, stream);
    cudaStreamSynchronize(stream);
    std::vector<float> y_tc(y_ref.size());
    cudaMemcpy(y_tc.data(), d_y.p, d_y.bytes, cudaMemcpyDeviceToHost);
    float diff_tc = 0.0f;
    for (std::size_t i = 0; i < y_ref.size(); ++i) diff_tc = std::max(diff_tc, std::fabs(y_ref[i] - y_tc[i]));
    check(diff_tc < 2e-2f, "Glm5TcContext::linear_nvfp4 T=" + std::to_string(T) + " max_diff=" + std::to_string(diff_tc));

    const bool uses_tc_bf16 = tc.tc_bf16_supported() && (T >= 8);
    std::vector<float> y_ref_bf16(static_cast<std::size_t>(T) * N, 0.0f);
    std::vector<float> y_ref_bf16_fp32x(static_cast<std::size_t>(T) * N, 0.0f);
    for (int t = 0; t < T; ++t) {
      for (int o = 0; o < N; ++o) {
        double acc_exact = 0.0;
        double acc_fp32x = 0.0;
        for (int k = 0; k < K; ++k) {
          const float x_f32 = x_h[static_cast<std::size_t>(t) * K + k];
          const float x_val = uses_tc_bf16 ? glm5_bf16_bits_to_f32(glm5_f32_to_bf16_bits(x_f32)) : x_f32;
          const double w_val = static_cast<double>(glm5_bf16_bits_to_f32(w_bf16[static_cast<std::size_t>(o) * K + k]));
          acc_exact += static_cast<double>(x_val) * w_val;
          acc_fp32x += static_cast<double>(x_f32) * w_val;
        }
        y_ref_bf16[static_cast<std::size_t>(t) * N + o] = static_cast<float>(acc_exact);
        y_ref_bf16_fp32x[static_cast<std::size_t>(t) * N + o] = static_cast<float>(acc_fp32x);
      }
    }

    tc.linear_bf16(d_w_bf16.p, static_cast<const float*>(d_x.p), static_cast<float*>(d_y.p), T, N, K, stream);
    cudaStreamSynchronize(stream);
    std::vector<float> y_bf16(y_ref.size());
    cudaMemcpy(y_bf16.data(), d_y.p, d_y.bytes, cudaMemcpyDeviceToHost);
    float diff_bf16 = 0.0f;
    float diff_bf16_vs_fp32x = 0.0f;
    for (std::size_t i = 0; i < y_ref_bf16.size(); ++i) {
      diff_bf16 = std::max(diff_bf16, std::fabs(y_ref_bf16[i] - y_bf16[i]));
      diff_bf16_vs_fp32x = std::max(diff_bf16_vs_fp32x, std::fabs(y_ref_bf16_fp32x[i] - y_bf16[i]));
    }
    check(diff_bf16 < 1e-3f,
          "Glm5TcContext::linear_bf16 T=" + std::to_string(T) + " max_diff_exact=" + std::to_string(diff_bf16));
    if (uses_tc_bf16) {
      check(diff_bf16_vs_fp32x < 2e-2f,
            "Glm5TcContext::linear_bf16 TC T=" + std::to_string(T) +
                " max_diff_fp32x=" + std::to_string(diff_bf16_vs_fp32x));
    }
  }

  // Verify non-multiple-of-4 out_dim (N=53) and K>512 (K=768) across M=1 linear_nvfp4_t1_kernel and T=3.
  {
    const int N_odd = 53, K_wide = 768;
    const auto w_odd = rand_f32(rng, static_cast<std::size_t>(N_odd) * K_wide, 0.8f);
    const auto b_odd = glm5_nvfp4_quantize_bundle_cpu(w_odd, N_odd, K_wide, 1.0f);
    const auto w_odd_cpu = glm5_nvfp4_dequant_bundle_cpu(b_odd);
    ingine::DeviceBuffer d_b_odd(b_odd.size());
    d_b_odd.copy_from_host(b_odd.data(), b_odd.size());
    for (int T : {1, 3}) {
      const auto x_h = rand_f32(rng, static_cast<std::size_t>(T) * K_wide, 0.7f);
      std::vector<float> y_ref(static_cast<std::size_t>(T) * N_odd, 0.0f);
      for (int t = 0; t < T; ++t) {
        for (int o = 0; o < N_odd; ++o) {
          double acc = 0.0;
          for (int k = 0; k < K_wide; ++k) {
            acc += static_cast<double>(x_h[static_cast<std::size_t>(t) * K_wide + k]) *
                   static_cast<double>(w_odd_cpu[static_cast<std::size_t>(o) * K_wide + k]);
          }
          y_ref[static_cast<std::size_t>(t) * N_odd + o] = static_cast<float>(acc);
        }
      }
      ingine::DeviceBuffer d_x(x_h.size() * sizeof(float));
      d_x.copy_from_host(x_h.data(), d_x.bytes);
      ingine::DeviceBuffer d_y(y_ref.size() * sizeof(float));
      glm5_cuda_linear_nvfp4_direct(d_b_odd.p, static_cast<const float*>(d_x.p), static_cast<float*>(d_y.p), T, N_odd,
                                    K_wide, stream);
      cudaStreamSynchronize(stream);
      std::vector<float> y_got(y_ref.size());
      cudaMemcpy(y_got.data(), d_y.p, d_y.bytes, cudaMemcpyDeviceToHost);
      float max_d = 0.0f;
      for (std::size_t i = 0; i < y_ref.size(); ++i) max_d = std::max(max_d, std::fabs(y_ref[i] - y_got[i]));
      check(max_d < 5e-3f,
            "NVFP4 direct linear N=53 K=768 T=" + std::to_string(T) + " max_diff=" + std::to_string(max_d));

      tc.linear_nvfp4(d_b_odd.p, static_cast<const float*>(d_x.p), static_cast<float*>(d_y.p), T, N_odd, K_wide,
                      stream);
      cudaStreamSynchronize(stream);
      cudaMemcpy(y_got.data(), d_y.p, d_y.bytes, cudaMemcpyDeviceToHost);
      float max_tc = 0.0f;
      for (std::size_t i = 0; i < y_ref.size(); ++i) max_tc = std::max(max_tc, std::fabs(y_ref[i] - y_got[i]));
      check(max_tc < 2e-2f,
            "Glm5TcContext::linear_nvfp4 N=53 K=768 T=" + std::to_string(T) + " max_diff=" + std::to_string(max_tc));
    }
  }

  cudaStreamDestroy(stream);
}

void test_safetensors_runner_parity_and_fp8_dsa(const SyntheticCheckpoint& sc) {
  auto st = std::make_shared<Glm5SafetensorsSet>(Glm5SafetensorsSet::open_verified(sc.dir, sc.pins));
  const Glm5Config cfg = st->config();

  Glm5RunnerConfig r_fp32;
  r_fp32.max_ctx = 64;
  r_fp32.kv_storage = Glm5DsaStorageFormat::FP32;
  r_fp32.indexer_storage = Glm5DsaStorageFormat::FP32;
  r_fp32.use_quantized_weights = false;

  Glm5RunnerConfig r_nvfp4;
  r_nvfp4.max_ctx = 64;
  r_nvfp4.kv_storage = Glm5DsaStorageFormat::BF16;
  r_nvfp4.indexer_storage = Glm5DsaStorageFormat::BF16;
  r_nvfp4.use_quantized_weights = true;

  Glm5RunnerConfig r_fp8 = r_nvfp4;
  r_fp8.kv_storage = Glm5DsaStorageFormat::FP8_E4M3;
  r_fp8.indexer_storage = Glm5DsaStorageFormat::FP8_E4M3;

  Glm5CudaRunner runner_fp32(cfg, *st, r_fp32);
  Glm5CudaRunner runner_nvfp4(cfg, *st, r_nvfp4);
  Glm5CudaRunner runner_fp8(cfg, *st, r_fp8);

  // T < 8 uses FP32-activation NVFP4/BF16 warp kernels (no BF16 TC activation rounding), isolating dequant accuracy.
  const std::vector<std::int32_t> prompt_short = {1, 5, 9, 13};
  const auto ls_fp32 = runner_fp32.forward_chunk_last_logits(prompt_short);
  const auto ls_nvfp4 = runner_nvfp4.forward_chunk_last_logits(prompt_short);
  float max_diff_short = 0.0f;
  for (std::size_t i = 0; i < ls_fp32.size(); ++i) {
    max_diff_short = std::max(max_diff_short, std::fabs(ls_fp32[i] - ls_nvfp4[i]));
  }
  check(max_diff_short < 5e-3f,
        "Safetensors NVFP4+BF16 direct (T=4) vs FP32 dequant max_diff=" + std::to_string(max_diff_short));

  runner_fp32.reset();
  runner_nvfp4.reset();
  runner_fp8.reset();

  const std::vector<std::int32_t> prompt = {1, 5, 9, 13, 17, 21, 25, 29, 3, 7, 11, 15};
  const auto l_fp32 = runner_fp32.forward_chunk_last_logits(prompt);
  const auto l_nvfp4 = runner_nvfp4.forward_chunk_last_logits(prompt);
  const auto l_fp8 = runner_fp8.forward_chunk_last_logits(prompt);

  check(l_fp32.size() == static_cast<std::size_t>(cfg.vocab_size), "fp32 logits size");
  float max_diff_q = 0.0f;
  float max_diff_fp8 = 0.0f;
  for (std::size_t i = 0; i < l_fp32.size(); ++i) {
    check(std::isfinite(l_fp32[i]) && std::isfinite(l_nvfp4[i]) && std::isfinite(l_fp8[i]), "finite logits");
    max_diff_q = std::max(max_diff_q, std::fabs(l_fp32[i] - l_nvfp4[i]));
    max_diff_fp8 = std::max(max_diff_fp8, std::fabs(l_nvfp4[i] - l_fp8[i]));
  }
  const Glm5TcContext tc_probe(0);
  const bool uses_tc_bf16 = tc_probe.tc_bf16_supported() && (prompt.size() >= 8);
  // At T >= 8 on SM>=80, Glm5TcContext casts FP32 activations to 7-bit BF16 for cuBLASLt TC matmuls across all
  // 4 layers (single-layer TC tolerance is already 2e-2f above); allow 4e-2f for 4-layer accumulated BF16 rounding.
  const float q_tol = uses_tc_bf16 ? 4e-2f : 2e-2f;
  check(max_diff_q < q_tol, "Safetensors NVFP4+BF16 vs FP32 dequant max_diff=" + std::to_string(max_diff_q));
  const auto argmax_fp32 = std::max_element(l_fp32.begin(), l_fp32.end()) - l_fp32.begin();
  const auto argmax_nvfp4 = std::max_element(l_nvfp4.begin(), l_nvfp4.end()) - l_nvfp4.begin();
  check(argmax_fp32 == argmax_nvfp4, "Safetensors NVFP4+BF16 vs FP32 dequant greedy argmax match");
  check(max_diff_fp8 < 5e-2f, "DSA FP8_E4M3 vs BF16 max_diff=" + std::to_string(max_diff_fp8));
  check(runner_fp8.residency_report().state_device_bytes < runner_nvfp4.residency_report().state_device_bytes,
        "FP8_E4M3 DSA strictly reduces state_device_bytes vs BF16");

  // Verify descriptor reader input validation (invalid descriptor & null dst rejected fail-closed).
  {
    Glm5StNvfp4Desc bad_desc{};
    std::array<std::byte, 64> scratch{};
    bool threw_invalid = false;
    try {
      st->read_nvfp4_desc_into(bad_desc, scratch.data());
    } catch (const std::invalid_argument&) {
      threw_invalid = true;
    }
    check(threw_invalid, "read_nvfp4_desc_into rejects default/invalid descriptor");

    Glm5StNvfp4Desc valid_desc = bad_desc;
    valid_desc.valid = true;
    bool threw_null_fp4 = false;
    try {
      st->read_nvfp4_desc_into(valid_desc, nullptr);
    } catch (const std::invalid_argument&) {
      threw_null_fp4 = true;
    }
    check(threw_null_fp4, "read_nvfp4_desc_into rejects null destination buffer");

    Glm5StBf16Desc bf_desc{};
    bf_desc.nbytes = 16;
    bf_desc.raw_bf16 = true;
    bool threw_null_bf16 = false;
    try {
      st->read_bf16_desc_into(bf_desc, nullptr);
    } catch (const std::invalid_argument&) {
      threw_null_bf16 = true;
    }
    check(threw_null_bf16, "read_bf16_desc_into rejects null destination buffer");
  }

  // Verify all-COLD tiered MoE execution (ColdIoPool::run_streaming + prefetch_topk_async +
  // shared-expert overlap + Safetensors willneed stats) matches all-HOT runner logits exactly.
  {
    Glm5RunnerConfig r_cold = r_nvfp4;
    r_cold.vram_budget_is_total = false;
    r_cold.tier_config.hot_vram_budget_bytes = 0;
    r_cold.tier_config.warm_ram_budget_bytes = 0;
    r_cold.tier_config.lru_vram_budget_bytes = 1ull << 20;
    r_cold.tier_config.min_lru_slots = std::max(2, cfg.n_expert_used);
    r_cold.tier_config.bounce_slots = 4;
    r_cold.tier_config.enable_willneed = true;

    Glm5CudaRunner runner_cold(cfg, *st, r_cold);
    const auto l_cold_prefill = runner_cold.forward_chunk_last_logits(prompt_short);
    const std::int32_t dec_tok[1] = {3};
    runner_nvfp4.reset();
    (void)runner_nvfp4.forward_chunk_last_logits(prompt_short);
    const auto l_hot_dec = runner_nvfp4.forward_chunk_last_logits(dec_tok);
    const auto l_cold_dec = runner_cold.forward_chunk_last_logits(dec_tok);

    float max_diff_cold_pre = 0.0f;
    float max_diff_cold_dec = 0.0f;
    for (std::size_t i = 0; i < l_cold_prefill.size(); ++i) {
      max_diff_cold_pre = std::max(max_diff_cold_pre, std::fabs(ls_nvfp4[i] - l_cold_prefill[i]));
      max_diff_cold_dec = std::max(max_diff_cold_dec, std::fabs(l_hot_dec[i] - l_cold_dec[i]));
    }
    const auto cstats = runner_cold.tier_stats();
    check(cstats.cold_experts > 0 && cstats.cold_hits > 0,
          "all-COLD runner executed multi-worker ColdIoPool streaming misses");
    check(cstats.willneed_calls > 0 && cstats.willneed_bytes > 0,
          "all-COLD Safetensors runner records posix_fadvise willneed stats");
    check(max_diff_cold_pre < 1e-4f,
          "all-COLD prefill (T=4) vs all-HOT max_diff=" + std::to_string(max_diff_cold_pre));
    check(max_diff_cold_dec < 1e-4f,
          "all-COLD decode (T=1 overlap_shexp) vs all-HOT max_diff=" + std::to_string(max_diff_cold_dec));
  }
}

void test_c4_srpt_batched_decode_and_parking(const SyntheticCheckpoint& sc) {
  auto st = std::make_shared<Glm5SafetensorsSet>(Glm5SafetensorsSet::open_verified(sc.dir, sc.pins));
  const Glm5Config cfg = st->config();
  const Glm5VerifiedCheckpoint ckpt = st->make_verified_checkpoint();

  // Reference B=1 backend with prefix cache off for ground-truth greedy outputs.
  Glm5RuntimeBackendConfig bcfg_ref;
  bcfg_ref.max_ctx = 128;
  bcfg_ref.max_batch = 1;
  bcfg_ref.prefill_chunk = 4;
  bcfg_ref.kv_cache_mode = "kda_f32_dsa_fp8_e4m3";
  bcfg_ref.indexer_format = Glm5IndexerFormat::FP8_E4M3;
  bcfg_ref.prefix_cache = false;
  bcfg_ref.park_mb = 0;
  Glm5RuntimeBackend ref_be(cfg, st, ckpt, bcfg_ref);

  // Target B=4 continuous-batching backend with SRPT chunked prefill + 2-tier LRU parking.
  Glm5RuntimeBackendConfig bcfg_c4 = bcfg_ref;
  bcfg_c4.max_batch = 4;
  bcfg_c4.prefix_cache = true;
  bcfg_c4.park_mb = 32;
  bcfg_c4.park_host_mb = 32;
  Glm5RuntimeBackend c4_be(cfg, st, ckpt, bcfg_c4);

  check(c4_be.max_batch_size() == 4, "c4 backend max_batch_size == 4");
  check(c4_be.supports_chunked_prefill(), "c4 backend supports_chunked_prefill == true");
  check(c4_be.capabilities().supports_continuous_batching && c4_be.capabilities().max_supported_batch == 4,
        "c4 backend capabilities report continuous batching B=4");

  const std::vector<std::vector<std::int32_t>> convs = {
      {2, 4, 6, 8, 10, 12, 14},
      {2, 4, 6, 8, 20, 22, 24, 26, 28, 30, 32},
      {2, 4, 6, 8, 35},
      {2, 4, 6, 8, 40, 42, 44, 46, 47},
  };
  constexpr int kDecodeTokens = 6;
  Sampling greedy;
  greedy.temperature = 0.0f;

  // Ground truth B=1 outputs for Turn 1.
  std::vector<std::vector<std::int32_t>> ref_outs(4);
  for (int i = 0; i < 4; ++i) {
    Prompt p{convs[static_cast<std::size_t>(i)], {}, 4, "agentx_c4", false};
    (void)ref_be.generate(p, kDecodeTokens, greedy, {}, [&](std::span<const std::int32_t> toks) {
      ref_outs[static_cast<std::size_t>(i)].insert(ref_outs[static_cast<std::size_t>(i)].end(), toks.begin(),
                                                   toks.end());
      return true;
    });
    check(static_cast<int>(ref_outs[static_cast<std::size_t>(i)].size()) == kDecodeTokens,
          "B=1 ref produced 6 tokens for conv " + std::to_string(i));
  }

  // Interleaved SRPT chunked prefill + B=4 batched decode on c4_be!
  std::vector<int> slots(4, -1);
  std::vector<std::vector<std::int32_t>> c4_outs(4);
  std::vector<bool> done_prefill(4, false);
  for (int i = 0; i < 4; ++i) {
    Prompt p{convs[static_cast<std::size_t>(i)], {}, 4, "agentx_c4", false};
    slots[static_cast<std::size_t>(i)] = c4_be.begin_slot_prefill(p, kDecodeTokens, greedy);
    check(slots[static_cast<std::size_t>(i)] >= 0, "admitted conv " + std::to_string(i));
  }
  // 5th concurrent request cannot be admitted while 4 slots are busy.
  check(!c4_be.can_admit_slot(10, 4), "can_admit_slot returns false when all 4 slots busy");

  // SRPT loop: pick prefilling slot with shortest remaining tokens and interleave with batched decode on ready slots!
  while (true) {
    int best_i = -1;
    int best_rem = 1 << 30;
    for (int i = 0; i < 4; ++i) {
      if (!done_prefill[static_cast<std::size_t>(i)]) {
        const int rem = c4_be.slot_prefill_remaining_tokens(slots[static_cast<std::size_t>(i)]);
        if (rem < best_rem) {
          best_rem = rem;
          best_i = i;
        }
      }
    }
    if (best_i >= 0) {
      std::int32_t first_tok = -1;
      GenerateStats st_prefill;
      if (c4_be.step_slot_prefill(slots[static_cast<std::size_t>(best_i)], first_tok, st_prefill)) {
        done_prefill[static_cast<std::size_t>(best_i)] = true;
        c4_outs[static_cast<std::size_t>(best_i)].push_back(first_tok);
      }
    }

    // Step all currently decoding slots in ONE batched M=B_live call!
    std::vector<BatchSlotStep> batch_in;
    std::vector<int> batch_conv_idx;
    for (int i = 0; i < 4; ++i) {
      if (done_prefill[static_cast<std::size_t>(i)] &&
          static_cast<int>(c4_outs[static_cast<std::size_t>(i)].size()) < kDecodeTokens) {
        batch_in.push_back(BatchSlotStep{slots[static_cast<std::size_t>(i)],
                                         c4_outs[static_cast<std::size_t>(i)].back(), 0});
        batch_conv_idx.push_back(i);
      }
    }
    if (!batch_in.empty()) {
      std::vector<std::int32_t> next_toks(batch_in.size(), -1);
      c4_be.step_slots(batch_in, next_toks);
      for (std::size_t b = 0; b < batch_in.size(); ++b) {
        c4_outs[static_cast<std::size_t>(batch_conv_idx[b])].push_back(next_toks[b]);
      }
    }

    bool all_done = true;
    for (int i = 0; i < 4; ++i) {
      if (!done_prefill[static_cast<std::size_t>(i)] ||
          static_cast<int>(c4_outs[static_cast<std::size_t>(i)].size()) < kDecodeTokens) {
        all_done = false;
      }
    }
    if (all_done) break;
  }

  for (int i = 0; i < 4; ++i) {
    check(c4_outs[static_cast<std::size_t>(i)] == ref_outs[static_cast<std::size_t>(i)],
          "B=4 SRPT batched decode exact greedy token match vs B=1 for conv " + std::to_string(i));
    c4_be.release_slot(slots[static_cast<std::size_t>(i)]);
  }

  const auto pstats = c4_be.cache_stats();
  check(pstats.vram_entries >= 4, "all 4 conversations parked in VRAM after release_slot");

  // Turn 2 on SHUFFLED slot order: verify multi-conversation prefix cache HIT + exact parity!
  const std::array<int, 4> shuffled = {3, 1, 0, 2};
  for (int idx : shuffled) {
    std::vector<std::int32_t> turn2 = convs[static_cast<std::size_t>(idx)];
    turn2.insert(turn2.end(), c4_outs[static_cast<std::size_t>(idx)].begin(),
                 c4_outs[static_cast<std::size_t>(idx)].end());
    turn2.push_back(19);
    turn2.push_back(23);

    Prompt p2{turn2, {}, 4, "agentx_c4", false};
    std::vector<std::int32_t> ref_t2;
    (void)ref_be.generate(p2, 3, greedy, {}, [&](std::span<const std::int32_t> toks) {
      ref_t2.insert(ref_t2.end(), toks.begin(), toks.end());
      return true;
    });

    std::int32_t first_tok = -1;
    GenerateStats st2;
    const int s2 = c4_be.start_slot(p2, 3, greedy, first_tok, st2);
    check(s2 >= 0, "Turn 2 admitted conv " + std::to_string(idx));
    check(st2.reused_tokens >= static_cast<int>(convs[static_cast<std::size_t>(idx)].size()),
          "Turn 2 reused parked multi-turn prefix for conv " + std::to_string(idx) + " (reused=" +
              std::to_string(st2.reused_tokens) + ")");
    std::vector<std::int32_t> got_t2 = {first_tok};
    for (int step = 1; step < 3; ++step) {
      const BatchSlotStep in[1] = {{s2, got_t2.back(), 0}};
      std::int32_t out[1] = {-1};
      c4_be.step_slots(in, out);
      got_t2.push_back(out[0]);
    }
    check(got_t2 == ref_t2, "Turn 2 cached continuation exact match vs cold B=1 for conv " + std::to_string(idx));
    c4_be.release_slot(s2);
  }
}

void test_thermal_kv_q4_compaction_and_registry(const SyntheticCheckpoint& sc) {
  auto st = std::make_shared<Glm5SafetensorsSet>(Glm5SafetensorsSet::open_verified(sc.dir, sc.pins));
  const Glm5Config cfg = st->config();
  const Glm5VerifiedCheckpoint ckpt = st->make_verified_checkpoint();

  Glm5RuntimeBackendConfig bcfg;
  bcfg.max_ctx = 96;
  bcfg.max_batch = 2;
  bcfg.prefill_chunk = 8;
  bcfg.kv_cache_mode = "kda_f32_dsa_thermal_q4";
  bcfg.active_kv_fp8 = true;
  bcfg.indexer_format = Glm5IndexerFormat::FP8_E4M3;
  bcfg.thermal_enabled = true;
  bcfg.thermal_vram_max_tokens = 24;
  bcfg.thermal_vram_target_tokens = 16;
  bcfg.thermal_host_ram_cap_bytes = 64ull << 20;
  bcfg.park_mb = 32;
  bcfg.park_host_mb = 32;

  Glm5RuntimeBackend be(cfg, st, ckpt, bcfg);
  check(be.elastic_kv_enabled(), "thermal backend reports elastic_kv_enabled=true");
  check(be.dense_max_model_len() == 24 && be.max_model_len() == 96, "thermal VRAM window=24, logical max_ctx=96");

  std::vector<std::int32_t> long_prompt(40);
  for (int i = 0; i < 40; ++i) long_prompt[static_cast<std::size_t>(i)] = (i * 7 + 3) % cfg.vocab_size;

  Sampling greedy;
  greedy.temperature = 0.0f;
  std::vector<std::int32_t> emitted;
  const auto stats = be.generate(Prompt{long_prompt, {}, 0, "thermal_ns", false}, 8, greedy, {},
                                 [&](std::span<const std::int32_t> toks) {
                                   emitted.insert(emitted.end(), toks.begin(), toks.end());
                                   return true;
                                 });
  check(emitted.size() == 8, "thermal KV generated 8 tokens beyond VRAM window");
  check(stats.kv_mode == "elastic-arm3", "thermal KV stats.kv_mode == elastic-arm3");
  check(stats.elastic_compactions >= 2, "thermal KV performed >=2 cold DSA Q4_0 compactions (got " +
                                            std::to_string(stats.elastic_compactions) + ")");
  check(stats.elastic_parked_ram_bytes > 0, "thermal KV parked Q4_0 host bytes > 0");
  check(be.runner().active_len_slot(0) <= 24, "active VRAM DSA rows stayed <= 24");
  check(be.runner().committed_tokens().size() >= 40, "logical committed tokens >= 40");

  // Verify BackendRegistry auto-detects Safetensors + wires rt.kv_fp8 + rt.max_batch=4!
  register_glm5_cuda_backend();
  RuntimeOptions rt;
  rt.model_dir = sc.dir;
  rt.deep_pins_json = sc.pins_json;
  rt.max_ctx = 64;
  rt.max_batch = 4;
  rt.prefill_chunk = 8;
  rt.kv_fp8 = true;
  rt.park_mb = 16;
  rt.park_host_mb = 16;
  auto reg_be = BackendRegistry::instance().create(ModelFamily::GlmFlash, rt);
  check(reg_be != nullptr, "BackendRegistry created glm5-cuda backend from Safetensors dir");
  check(reg_be->max_batch_size() == 4 && reg_be->supports_chunked_prefill(),
        "registered backend has max_batch=4 and chunked prefill");
  check(reg_be->worker_profile().kv_cache_mode == "kda_f32_dsa_fp8_e4m3",
        "registered backend wired rt.kv_fp8 -> kda_f32_dsa_fp8_e4m3");

  // Verify [B1]: --ram-q4-cap-gib (rt.elastic_ram_q4_cap_gib) propagates into thermal_host_ram_cap_bytes.
  RuntimeOptions rt_q4 = rt;
  rt_q4.kv_q4 = true;
  rt_q4.elastic_vram_max_tokens = 24;
  rt_q4.elastic_vram_target_tokens = 16;
  rt_q4.elastic_ram_q4_cap_gib = 12;
  rt_q4.elastic_host_ram_cap_gib = 0;
  auto reg_q4_base = BackendRegistry::instance().create(ModelFamily::GlmFlash, rt_q4);
  auto* reg_q4 = dynamic_cast<Glm5RuntimeBackend*>(reg_q4_base.get());
  check(reg_q4 != nullptr, "registered thermal Q4 backend created");
  if (reg_q4 != nullptr) {
    check(reg_q4->thermal_host_ram_cap_bytes() == (12ull << 30),
          "elastic_ram_q4_cap_gib propagates to Glm5RuntimeBackend::thermal_host_ram_cap_bytes");
    check(reg_q4->runner().thermal_host_ram_cap_bytes() == (12ull << 30),
          "elastic_ram_q4_cap_gib propagates to Glm5CudaRunner::thermal_host_ram_cap_bytes");
  }

  // Verify [B3]: cross-API slot-0 isolation between session_ (generate_request/evaluate_teacher_forced)
  // and batch_slots_[0] (begin_slot_prefill/release_slot).
  {
    auto* c4_ptr = dynamic_cast<Glm5RuntimeBackend*>(reg_be.get());
    check(c4_ptr != nullptr, "registered c4 backend downcast");
    if (c4_ptr != nullptr) {
      const std::vector<std::int32_t> p_a = {1, 2, 3, 4, 5};
      const std::vector<std::int32_t> p_b = {6, 7, 8, 9, 10};
      const std::vector<std::int32_t> p_b_ext = {6, 7, 8, 9, 10, 11};
      Sampling g;
      g.temperature = 0.0f;

      // 1) Active slot 0 rejects generate_request and evaluate_teacher_forced.
      const int s0 = c4_ptr->begin_slot_prefill(Prompt{p_a, {}, 0, "tenant_A", false}, 2, g);
      check(s0 == 0, "slot 0 acquired by begin_slot_prefill");
      bool gen_threw = false;
      try {
        (void)c4_ptr->generate(Prompt{p_b, {}, 0, "tenant_B", false}, 1, g, {},
                               [](std::span<const std::int32_t>) { return true; });
      } catch (const std::logic_error&) {
        gen_threw = true;
      }
      check(gen_threw, "generate_request rejects when batch_slots_[0] is in_use");

      bool tf_threw = false;
      try {
        const std::array<int, 1> caps = {0};
        c4_ptr->evaluate_teacher_forced(p_b, caps, false, [](const LogitStep&) {});
      } catch (const std::logic_error&) {
        tf_threw = true;
      }
      check(tf_threw, "evaluate_teacher_forced rejects when batch_slots_[0] is in_use");

      std::int32_t first_a = -1;
      GenerateStats st_a;
      while (!c4_ptr->step_slot_prefill(s0, first_a, st_a)) {
      }
      c4_ptr->release_slot(s0);

      // 2) generate_request under tenant_B clears batch_slots_[0].live_id so tenant_A extending P_B cannot Extend.
      (void)c4_ptr->generate(Prompt{p_b, {}, 0, "tenant_B", false}, 1, g, {},
                             [](std::span<const std::int32_t>) { return true; });
      std::int32_t first_cross = -1;
      GenerateStats st_cross;
      const int s_cross = c4_ptr->start_slot(Prompt{p_b_ext, {}, 0, "tenant_A", false}, 1, g, first_cross, st_cross);
      check(s_cross == 0, "slot 0 reacquired after generate_request");
      check(st_cross.reuse == Reuse::None && st_cross.reused_tokens == 0,
            "tenant_A cannot Reuse::Extend tenant_B live slot-0 state written by generate_request");
      // 3) Acquiring slot 0 via begin_slot_prefill cleared session_ metadata.
      check(c4_ptr->live_session().committed_tokens().empty(),
            "begin_slot_prefill on slot 0 cleared Glm5LiveSession metadata");
      c4_ptr->release_slot(s_cross);

      // 4) Regression test: parked-slot restore across namespaces must NOT retain stale middle tokens
      // in Glm5LiveSession::committed_tokens_ when live.front()==committed.front() and
      // live[old_sz-1]==committed.back().
      {
        const std::vector<std::int32_t> p_a = {1, 2, 3, 4};
        (void)c4_ptr->generate(Prompt{p_a, {}, 0, "crit1_ns_A", false}, 1, g, {},
                               [](std::span<const std::int32_t>) { return true; });
        const auto committed_a = c4_ptr->live_session().committed_tokens();
        check(committed_a.size() >= p_a.size(), "parked-restore setup: ns_A committed tokens populated");
        const std::int32_t tail_tok = committed_a.back();
        const std::vector<std::int32_t> p_b = {1, 7, 8, tail_tok, 9};
        (void)c4_ptr->generate(Prompt{p_b, {}, 0, "crit1_ns_B", false}, 1, g, {},
                               [](std::span<const std::int32_t>) { return true; });
        // Restore ns_A into live session (committed_tokens_ = [1, 2, 3, 4, tail_tok]) while ns_B stays parked.
        (void)c4_ptr->generate(Prompt{p_a, {}, 0, "crit1_ns_A", false}, 1, g, {},
                               [](std::span<const std::int32_t>) { return true; });
        // Extend ns_B from parked cache: parked_len > live_len triggers restore_slot_from_parked + sync_committed.
        std::vector<std::int32_t> p_b_ext = p_b;
        p_b_ext.push_back(10);
        const auto st_restore = c4_ptr->generate(Prompt{p_b_ext, {}, 0, "crit1_ns_B", false}, 1, g, {},
                                                 [](std::span<const std::int32_t>) { return true; });
        const auto committed_b = c4_ptr->live_session().committed_tokens();
        check(st_restore.reused_tokens >= static_cast<int>(p_b.size()),
              "parked-restore setup: ns_B restored from parked cache across namespaces");
        check(committed_b.size() >= p_b_ext.size() &&
                  std::equal(p_b_ext.begin(), p_b_ext.end(), committed_b.begin()),
              "parked-restore sync_committed_from_runner preserves exact ns_B middle tokens");
        check(c4_ptr->live_session().identity().cache_namespace == "crit1_ns_B",
              "5-arg generate(Prompt) preserves cache_namespace on live session");
      }

      // 5) Regression test: parked-slot restore within the SAME namespace must also clear stale
      // live-session checkpoints from the evicted conversation and preserve exact middle tokens.
      {
        const std::vector<std::int32_t> p_same_a = {1, 20, 21, 22};
        // Probe deterministic greedy next token for p_same_a in an isolated namespace so p_same_a is
        // not yet parked in "same_ns_park" when we later save its root checkpoint at len 3.
        (void)c4_ptr->generate(Prompt{p_same_a, {}, 0, "same_ns_park_probe", false}, 1, g, {},
                               [](std::span<const std::int32_t>) { return true; });
        const auto probe_a = c4_ptr->live_session().committed_tokens();
        check(probe_a.size() >= p_same_a.size(), "same-ns parked-restore setup: probe conv A committed");
        const std::int32_t tail_tok = probe_a.back();
        const std::vector<std::int32_t> p_same_b = {1, 30, 31, tail_tok, 32};
        // Park conv B in "same_ns_park".
        (void)c4_ptr->generate(Prompt{p_same_b, {}, 0, "same_ns_park", false}, 1, g, {},
                               [](std::span<const std::int32_t>) { return true; });
        // Run fresh conv A in "same_ns_park" with root_prefix_tokens=3 so a live checkpoint is saved at len 3
        // (live_len=1 on BOS < root_pos=3 -> need_root_ckpt=true) while conv B remains parked.
        (void)c4_ptr->generate(Prompt{p_same_a, {}, 3, "same_ns_park", false}, 1, g, {},
                               [](std::span<const std::int32_t>) { return true; });
        check(c4_ptr->live_session().restorable_prefix_len(3) == 3,
              "same-ns parked-restore setup: conv A checkpoint saved at len 3");
        // Extend conv B from parked cache in the same namespace (live front==1 and live[3]==tail_tok match conv A).
        std::vector<std::int32_t> p_same_b_ext = p_same_b;
        p_same_b_ext.push_back(33);
        const auto st_b = c4_ptr->generate(Prompt{p_same_b_ext, {}, 0, "same_ns_park", false}, 1, g, {},
                                           [](std::span<const std::int32_t>) { return true; });
        const auto committed_b = c4_ptr->live_session().committed_tokens();
        check(st_b.reused_tokens >= static_cast<int>(p_same_b.size()),
              "same-ns parked-restore: conv B restored from parked cache");
        check(committed_b.size() >= p_same_b_ext.size() &&
                  std::equal(p_same_b_ext.begin(), p_same_b_ext.end(), committed_b.begin()),
              "same-ns parked-restore: committed_tokens_ matches exact conv B middle tokens");
        check(c4_ptr->live_session().restorable_prefix_len(3) == 0,
              "same-ns parked-restore: stale conv A checkpoint at len 3 cleared on parked restore");
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool no_gpu_ok = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--no-gpu-ok") no_gpu_ok = true;
  }

  int dev_count = 0;
  const cudaError_t err = cudaGetDeviceCount(&dev_count);
  if (err != cudaSuccess || dev_count <= 0) {
    if (no_gpu_ok) {
      std::cout << "glm5_c4_nvfp4_gpu: SKIPPED (no CUDA device visible)\n";
      return 0;
    }
    std::cerr << "glm5_c4_nvfp4_gpu: no CUDA device available\n";
    return 1;
  }

  const SyntheticCheckpoint sc = build_synthetic_nvfp4_checkpoint();
  test_nvfp4_and_tc_kernels_gpu();
  test_safetensors_runner_parity_and_fp8_dsa(sc);
  test_c4_srpt_batched_decode_and_parking(sc);
  test_thermal_kv_q4_compaction_and_registry(sc);

  std::cout << "glm5_c4_nvfp4_gpu: " << g_checks << " checks, " << g_failures << " failures\n";
  return g_failures == 0 ? 0 : 1;
}
