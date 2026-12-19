// GPU parity + compute-sanitizer CTest for Muse-Glimmer-1.5-30B full CUDA backend:
//   - Synthetic checkpoints in ALL 3 quantized formats: GGUF Q4_K, HF fractional_q4 (gs=256), HF NVFP4 (gs=16)
//   - GPU vs CPU FP32 oracle parity across all 4 HybridKvPolicy modes + sliding-window wrap-around
//   - Batched prefill vs 1-token incremental decode parity
//   - DFlash-2 speculative T=0 greedy generation == plain 1-token greedy generation BIT-FOR-BIT
//   - Hot-loadable LoRA GPU == CPU oracle parity + Plato's Key residual tap callback
//   - Prefix-cache Reuse::Extend parity
#include "backends/muse_glimmer/muse_glimmer_config.h"
#include "backends/muse_glimmer/muse_glimmer_cpu_ops.h"
#include "backends/muse_glimmer/muse_glimmer_cuda_ops.h"
#include "backends/muse_glimmer/muse_glimmer_gpu.h"
#include "backends/muse_glimmer/muse_glimmer_weights.h"
#include "core/gguf.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "%s:%d: FAIL %s\n", __FILE__, __LINE__, #cond);                  \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

namespace {

using namespace ingine::backends::muse_glimmer;

struct StWriter {
  struct Entry {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> data;
  };
  std::vector<Entry> entries;

  void add_f32(std::string name, std::vector<std::int64_t> shape, const std::vector<float>& v) {
    Entry e{std::move(name), "F32", std::move(shape), {}};
    e.data.resize(v.size() * 4u);
    std::memcpy(e.data.data(), v.data(), e.data.size());
    entries.push_back(std::move(e));
  }
  void add_bf16(std::string name, std::vector<std::int64_t> shape, const std::vector<float>& v) {
    Entry e{std::move(name), "BF16", std::move(shape), {}};
    e.data.resize(v.size() * 2u);
    for (std::size_t i = 0; i < v.size(); ++i) {
      const std::uint16_t h = f32_to_bf16_bits(v[i]);
      e.data[2 * i] = static_cast<std::uint8_t>(h & 0xFFu);
      e.data[2 * i + 1] = static_cast<std::uint8_t>(h >> 8);
    }
    entries.push_back(std::move(e));
  }
  void add_raw(std::string name, std::string dtype, std::vector<std::int64_t> shape, std::vector<std::uint8_t> bytes) {
    entries.push_back(Entry{std::move(name), std::move(dtype), std::move(shape), std::move(bytes)});
  }

  void write(const std::filesystem::path& path) const {
    nlohmann::json hdr = nlohmann::json::object();
    std::uint64_t off = 0;
    for (const auto& e : entries) {
      hdr[e.name] = {{"dtype", e.dtype}, {"shape", e.shape}, {"data_offsets", {off, off + e.data.size()}}};
      off += e.data.size();
    }
    std::string hstr = hdr.dump();
    while (hstr.size() % 8 != 0) hstr.push_back(' ');
    const std::uint64_t hlen = hstr.size();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    CHECK(out.good());
    out.write(reinterpret_cast<const char*>(&hlen), 8);
    out.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& e : entries) {
      out.write(reinterpret_cast<const char*>(e.data.data()), static_cast<std::streamsize>(e.data.size()));
    }
  }
};

void add_fractional_q4_matrix(StWriter& st, const std::string& pfx, int rows, int cols, std::mt19937& rng) {
  std::uniform_int_distribution<int> qdist(0, 15);
  std::uniform_real_distribution<float> sdist(0.005f, 0.02f);
  std::uniform_real_distribution<float> odist(-8.0f, -6.0f);
  const int ng = cols / 256;
  std::vector<std::uint8_t> packed(static_cast<std::size_t>(rows) * (cols / 2));
  for (auto& b : packed) b = static_cast<std::uint8_t>(qdist(rng) | (qdist(rng) << 4));
  std::vector<std::uint8_t> sc(static_cast<std::size_t>(rows) * ng * 2);
  std::vector<std::uint8_t> off(static_cast<std::size_t>(rows) * ng * 2);
  for (int i = 0; i < rows * ng; ++i) {
    const std::uint16_t sh = f32_to_f16_bits(sdist(rng));
    const std::uint16_t oh = f32_to_f16_bits(odist(rng));
    sc[2 * i] = sh & 0xFFu; sc[2 * i + 1] = sh >> 8;
    off[2 * i] = oh & 0xFFu; off[2 * i + 1] = oh >> 8;
  }
  st.add_raw(pfx + ".weight_packed", "U8", {rows, cols / 2}, std::move(packed));
  st.add_raw(pfx + ".weight_scale", "F16", {rows, ng}, std::move(sc));
  st.add_raw(pfx + ".weight_offset", "F16", {rows, ng}, std::move(off));
}

void add_nvfp4_matrix(StWriter& st, const std::string& pfx, int rows, int cols, std::mt19937& rng) {
  std::uniform_int_distribution<int> qdist(0, 15);
  const int ng = cols / 16;
  std::vector<std::uint8_t> packed(static_cast<std::size_t>(rows) * (cols / 2));
  for (auto& b : packed) b = static_cast<std::uint8_t>(qdist(rng) | (qdist(rng) << 4));
  std::vector<std::uint8_t> sc(static_cast<std::size_t>(rows) * ng, 0x38u);  // 1.0 in E4M3FN
  st.add_raw(pfx + ".weight", "U8", {rows, cols / 2}, std::move(packed));
  st.add_raw(pfx + ".weight_scale", "F8_E4M3", {rows, ng}, std::move(sc));
  st.add_f32(pfx + ".weight_scale_2", {}, {0.02f});
}

void write_synthetic_hf_checkpoint(const std::filesystem::path& dir, bool use_nvfp4, std::uint32_t seed) {
  std::filesystem::create_directories(dir);
  const int V = 64, H = 256, I = 256, L = 4, n_qh = 4, n_kvh = 2, hd = 64, swa = 4;
  nlohmann::json cfg = {
      {"architectures", {"MuseGlimmerForConditionalGeneration"}},
      {"model_type", "muse_glimmer"},
      {"text_config",
       {{"vocab_size", V},
        {"hidden_size", H},
        {"intermediate_size", I},
        {"num_hidden_layers", L},
        {"num_attention_heads", n_qh},
        {"num_key_value_heads", n_kvh},
        {"head_dim", hd},
        {"sliding_window", swa},
        {"max_position_embeddings", 64},
        {"rms_norm_eps", 1e-5},
        {"post_norm_eps", 1e-8},
        {"qk_scale_factor", 3.87},
        {"output_multiplier", 0.19611613513818404},
        {"final_logit_softcapping", 20.0},
        {"rope_parameters", {{"rope_theta", 500000.0}}},
        {"layer_types", {"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"}},
        {"layer_rope_theta", {500000.0, 500000.0, 500000.0, 0.0}}}}};
  std::ofstream(dir / "config.json") << cfg.dump(2);
  if (use_nvfp4) {
    std::ofstream(dir / "hf_quant_config.json") << R"({"quantization":{"quant_algo":"MIXED_PRECISION"}})";
  } else {
    std::ofstream(dir / "packed_quant_config.json") << R"({"format":"fractional_q4"})";
  }

  std::mt19937 rng(seed);
  StWriter st;
  auto add_mat = [&](const std::string& pfx, int r, int c) {
    if (use_nvfp4) add_nvfp4_matrix(st, pfx, r, c, rng);
    else add_fractional_q4_matrix(st, pfx, r, c, rng);
  };
  add_mat("model.language_model.embed_tokens", V, H);
  add_mat("lm_head", V, H);
  st.add_bf16("model.language_model.norm.weight", {H}, std::vector<float>(H, 1.0f));  // plain RMSNorm (no +1)
  for (int il = 0; il < L; ++il) {
    const std::string p = "model.language_model.layers." + std::to_string(il) + ".";
    st.add_bf16(p + "input_layernorm.weight", {H}, std::vector<float>(H, 0.0f));
    st.add_bf16(p + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 0.0f));
    st.add_bf16(p + "pre_feedforward_layernorm.weight", {H}, std::vector<float>(H, 0.0f));
    st.add_bf16(p + "post_feedforward_layernorm.weight", {H}, std::vector<float>(H, 0.0f));
    add_mat(p + "self_attn.q_proj", n_qh * hd, H);
    add_mat(p + "self_attn.k_proj", n_kvh * hd, H);
    add_mat(p + "self_attn.v_proj", n_kvh * hd, H);
    add_mat(p + "self_attn.gate_proj", n_qh * hd, H);
    add_mat(p + "self_attn.o_proj", H, n_qh * hd);
    add_mat(p + "mlp.gate_proj", I, H);
    add_mat(p + "mlp.up_proj", I, H);
    add_mat(p + "mlp.down_proj", H, I);
  }
  st.write(dir / "model.safetensors");
}

void write_synthetic_dflash2_hf(const std::filesystem::path& dir, std::uint32_t seed) {
  std::filesystem::create_directories(dir);
  const int V = 64, H = 256, I = 256, L = 2, n_qh = 4, n_kvh = 2, hd = 64;
  nlohmann::json cfg = {
      {"architectures", {"DFlash2DraftModel"}},
      {"model_type", "qwen3"},
      {"hidden_size", H},
      {"intermediate_size", I},
      {"num_hidden_layers", L},
      {"num_attention_heads", n_qh},
      {"num_key_value_heads", n_kvh},
      {"head_dim", hd},
      {"vocab_size", V},
      {"sliding_window", 4},
      {"rms_norm_eps", 1e-5},
      {"rope_parameters", {{"rope_theta", 500000.0}}},
      {"dflash_config",
       {{"block_size", 4},
        {"mask_token_id", 63},
        {"target_layer_ids", {1, 3}},
        {"conv_kernel_size", 2},
        {"conv_group_size", 16},
        {"selector_rank", 16},
        {"selector_top_k", 8}}}};
  std::ofstream(dir / "config.json") << cfg.dump(2);

  std::mt19937 rng(seed);
  StWriter st;
  add_fractional_q4_matrix(st, "fc", H, 2 * H, rng);
  st.add_bf16("hidden_norm.weight", {H}, std::vector<float>(H, 1.0f));
  st.add_bf16("norm.weight", {H}, std::vector<float>(H, 1.0f));
  std::normal_distribution<float> nd(0.0f, 0.05f);
  auto rand_v = [&](int n) { std::vector<float> v(n); for (float& x : v) x = nd(rng); return v; };
  st.add_bf16("candidate_selector.hidden_projection.weight", {16, H}, rand_v(16 * H));
  st.add_bf16("candidate_selector.predecessor_codebook", {V, 16}, rand_v(V * 16));
  st.add_bf16("candidate_selector.successor_codebook", {V, 16}, rand_v(V * 16));
  const int proj_dim = 2 * 2 * (H / 16);
  for (int il = 0; il < L; ++il) {
    const std::string p = "layers." + std::to_string(il) + ".";
    st.add_bf16(p + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
    st.add_bf16(p + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
    st.add_bf16(p + "self_attn.q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
    st.add_bf16(p + "self_attn.k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
    st.add_bf16(p + "attention_conv.base_kernel", {2, 2, H}, rand_v(4 * H));
    st.add_bf16(p + "mlp_conv.base_kernel", {2, 2, H}, rand_v(4 * H));
    st.add_bf16(p + "attention_conv.kernel_projection.weight", {proj_dim, H}, rand_v(proj_dim * H));
    st.add_bf16(p + "mlp_conv.kernel_projection.weight", {proj_dim, H}, rand_v(proj_dim * H));
    add_fractional_q4_matrix(st, p + "self_attn.q_proj", n_qh * hd, H, rng);
    add_fractional_q4_matrix(st, p + "self_attn.k_proj", n_kvh * hd, H, rng);
    add_fractional_q4_matrix(st, p + "self_attn.v_proj", n_kvh * hd, H, rng);
    add_fractional_q4_matrix(st, p + "self_attn.o_proj", H, n_qh * hd, rng);
    add_fractional_q4_matrix(st, p + "mlp.gate_proj", I, H, rng);
    add_fractional_q4_matrix(st, p + "mlp.up_proj", I, H, rng);
    add_fractional_q4_matrix(st, p + "mlp.down_proj", H, I, rng);
  }
  st.write(dir / "model.safetensors");
}

int argmax_of(const std::vector<float>& v) {
  int best = 0;
  for (std::size_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[static_cast<std::size_t>(best)]) best = static_cast<int>(i);
  }
  return best;
}

}  // namespace

int main() {
  const auto root = std::filesystem::temp_directory_path() / "ingine_test_muse_gpu";
  std::filesystem::remove_all(root);
  const auto fq4_dir = root / "fq4";
  const auto nvfp4_dir = root / "nvfp4";
  const auto df_dir = root / "dflash2";
  write_synthetic_hf_checkpoint(fq4_dir, /*use_nvfp4=*/false, 42);
  write_synthetic_hf_checkpoint(nvfp4_dir, /*use_nvfp4=*/true, 77);
  write_synthetic_dflash2_hf(df_dir, 99);

  // 0. Direct Q4_K smem<4/8/16> & tile<1> GPU-vs-CPU parity (covers m=1,4,8,13,16 including partial tails)
  {
    std::mt19937 rng(123);
    const int rows = 37;  // non-multiple of 8 to test warp row tail
    const int cols = 512; // 2 Q4_K superblocks
    const int n_blocks = cols / 256;
    std::vector<std::byte> raw(static_cast<std::size_t>(rows) * n_blocks * 144u);
    std::uniform_int_distribution<int> bdist(0, 255);
    for (int r = 0; r < rows; ++r) {
      for (int bi = 0; bi < n_blocks; ++bi) {
        std::uint8_t* blk = reinterpret_cast<std::uint8_t*>(raw.data()) + (static_cast<std::size_t>(r) * n_blocks + bi) * 144u;
        const std::uint16_t d = f32_to_f16_bits(0.015f);
        const std::uint16_t dmin = f32_to_f16_bits(0.008f);
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
        for (int i = 4; i < 144; ++i) blk[i] = static_cast<std::uint8_t>(bdist(rng));
      }
    }
    QuantMatrixView qv;
    qv.encoding = MatrixEncoding::GgufRaw;
    qv.ggml_type = ingine::GgmlType::Q4_K;
    qv.rows = rows;
    qv.cols = cols;
    qv.owned_primary = raw;

    std::vector<float> w_f32(static_cast<std::size_t>(rows) * cols);
    dequant_matrix_rows_f32(qv, 0, rows, w_f32.data());

    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess);
    DeviceMatrix dm = upload_matrix_to_device(qv, stream);
    std::normal_distribution<float> xdist(0.0f, 0.5f);
    for (int m : {1, 4, 8, 13, 16}) {
      std::vector<float> h_x(static_cast<std::size_t>(m) * cols);
      for (float& v : h_x) v = xdist(rng);
      float* d_x = nullptr;
      float* d_y = nullptr;
      CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&d_y, static_cast<std::size_t>(m) * rows * sizeof(float)) == cudaSuccess);
      CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
      launch_muse_matmul_f32(dm, d_x, d_y, m, stream);
      std::vector<float> h_y(static_cast<std::size_t>(m) * rows);
      CHECK(cudaMemcpyAsync(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      float max_diff = 0.0f;
      for (int t = 0; t < m; ++t) {
        for (int r = 0; r < rows; ++r) {
          double acc = 0.0;
          for (int c = 0; c < cols; ++c) {
            acc += double(w_f32[static_cast<std::size_t>(r) * cols + c]) * double(h_x[static_cast<std::size_t>(t) * cols + c]);
          }
          max_diff = std::max(max_diff, std::fabs(float(acc) - h_y[static_cast<std::size_t>(t) * rows + r]));
        }
      }
      CHECK(max_diff < 1e-4f);
      cudaFree(d_x);
      cudaFree(d_y);
    }
    dm.free_device();
    cudaStreamDestroy(stream);
    std::printf("[q4k smem m=1,4,8,13,16] PASS\n");
  }

  // Prompt length 15 > sliding_window (4) and >= 12 to exercise TK=16 smem partial tail + TK=8/4/1!
  const std::vector<std::int32_t> prompt = {1, 5, 11, 2, 17, 9, 4, 13, 6, 21, 3, 15, 8, 19, 7};

  // 1. FractionalQ4 GPU vs CPU oracle across ALL 4 HybridKvPolicy arms + dynamic INT8 act + batched vs 1-by-1
  {
    const auto cpu_w = MuseGlimmerWeights::load(fq4_dir, false);
    for (HybridKvPolicy pol : {HybridKvPolicy::DenseBf16, HybridKvPolicy::GlobalQ4LocalBf16,
                               HybridKvPolicy::LocalQ4GlobalBf16, HybridKvPolicy::GlobalQ4LocalQ4}) {
      MuseGlimmerCpuState cpu_st;
      cpu_st.init(cpu_w.config, 32, pol);
      const auto cpu_logits = muse_glimmer_forward_cpu(cpu_w, cpu_st, prompt);

      MuseGlimmerGpuLoadOptions opts;
      opts.model_path = fq4_dir;
      opts.max_ctx = 32;
      opts.prefill_chunk = 16;
      opts.kv_policy = pol;
      MuseGlimmerGpuEngine eng(opts);

      const auto gpu_batched = eng.forward_logits_gpu(prompt, /*reset_kv=*/true);
      float max_diff = 0.0f;
      for (std::size_t i = 0; i < cpu_logits.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(cpu_logits[i] - gpu_batched[i]));
      }
      std::printf("[fq4 %s] GPU-vs-CPU max_diff=%.6f argmax=%d/%d\n", to_string(pol), max_diff,
                  argmax_of(gpu_batched), argmax_of(cpu_logits));
      CHECK(max_diff < 5e-3f);
      CHECK(argmax_of(gpu_batched) == argmax_of(cpu_logits));

      // Verify 1-by-1 incremental decode == batched prefill (tests SWA ring headroom!)
      std::vector<float> gpu_inc;
      for (std::size_t i = 0; i < prompt.size(); ++i) {
        gpu_inc = eng.forward_logits_gpu(std::span<const std::int32_t>(&prompt[i], 1), /*reset_kv=*/(i == 0));
      }
      float max_inc = 0.0f;
      for (std::size_t i = 0; i < gpu_batched.size(); ++i) {
        max_inc = std::max(max_inc, std::fabs(gpu_batched[i] - gpu_inc[i]));
      }
      CHECK(max_inc < 1e-4f);
    }
  }

  // 2. NVFP4 gs=16 GPU vs CPU oracle parity + LoRA GPU vs CPU parity + Plato's Key residual tap
  {
    const auto cpu_w = MuseGlimmerWeights::load(nvfp4_dir, false);
    MuseGlimmerCpuState cpu_st;
    cpu_st.init(cpu_w.config, 32, HybridKvPolicy::GlobalQ4LocalBf16);
    cpu_st.use_dynamic_int8_act = true;
    MuseGlimmerAdapterHooks hooks;
    hooks.plato_tap_layers = {1, 3};
    hooks.layer_loras.resize(4);
    LoraMatrixDelta delta{4, 256, 256, 1.5f, std::vector<float>(4 * 256, 0.05f), std::vector<float>(256 * 4, 0.05f)};
    hooks.layer_loras[0].q_proj = delta;
    const auto cpu_logits = muse_glimmer_forward_cpu(cpu_w, cpu_st, prompt, &hooks);

    int tap_count = 0;
    hooks.on_residual_tap = [&](const MuseGlimmerResidualTap&) { ++tap_count; };
    MuseGlimmerGpuLoadOptions opts;
    opts.model_path = nvfp4_dir;
    opts.max_ctx = 32;
    opts.kv_policy = HybridKvPolicy::GlobalQ4LocalBf16;
    opts.use_dynamic_int8_act = true;
    opts.adapter_hooks = hooks;
    MuseGlimmerGpuEngine eng(opts);
    const auto gpu_logits = eng.forward_logits_gpu(prompt, true);
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < cpu_logits.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(cpu_logits[i] - gpu_logits[i]));
    }
    std::printf("[nvfp4+int8a+lora] GPU-vs-CPU max_diff=%.6f taps=%d\n", max_diff, tap_count);
    CHECK(max_diff < 5e-3f);
    CHECK(argmax_of(gpu_logits) == argmax_of(cpu_logits));
    CHECK(tap_count == 2);

    // Verify 1-by-1 NVFP4 coalesced decode (`k_gemv_nvfp4_256_f32_1`) == batched `smem<16>` prefill
    std::vector<float> gpu_inc;
    for (std::size_t i = 0; i < prompt.size(); ++i) {
      gpu_inc = eng.forward_logits_gpu(std::span<const std::int32_t>(&prompt[i], 1), /*reset_kv=*/(i == 0));
    }
    float max_inc = 0.0f;
    for (std::size_t i = 0; i < gpu_logits.size(); ++i) {
      max_inc = std::max(max_inc, std::fabs(gpu_logits[i] - gpu_inc[i]));
    }
    CHECK(max_inc < 1e-4f);
  }

  // 3. DFlash-2 lossless T=0 greedy parity: plain 1-token == DFlash-2 speculative BIT-FOR-BIT!
  {
    ingine::model::Sampling greedy;
    greedy.temperature = 0.0f;
    std::vector<std::int32_t> plain_toks, spec_toks, extend_toks;

    MuseGlimmerGpuLoadOptions plain_opts;
    plain_opts.model_path = fq4_dir;
    plain_opts.max_ctx = 32;
    plain_opts.kv_policy = HybridKvPolicy::GlobalQ4LocalBf16;
    MuseGlimmerGpuEngine plain_eng(plain_opts);
    plain_eng.generate(prompt, 10, greedy, {}, [&](std::span<const std::int32_t> t) {
      plain_toks.insert(plain_toks.end(), t.begin(), t.end());
      return true;
    });

    MuseGlimmerGpuLoadOptions spec_opts = plain_opts;
    spec_opts.dflash2_path = df_dir;
    spec_opts.dflash2_block_size = 4;
    MuseGlimmerGpuEngine spec_eng(spec_opts);
    const auto st = spec_eng.generate(prompt, 10, greedy, {}, [&](std::span<const std::int32_t> t) {
      spec_toks.insert(spec_toks.end(), t.begin(), t.end());
      return true;
    });
    std::printf("[dflash2 T=0] plain=%zu spec=%zu rounds=%d accepted=%d\n", plain_toks.size(), spec_toks.size(),
                st.spec_rounds, st.spec_accepted);
    CHECK(st.spec_rounds > 0);
    CHECK(plain_toks == spec_toks);

    // Prefix cache Reuse::Extend check on extended prompt
    std::vector<std::int32_t> ext_prompt = prompt;
    ext_prompt.push_back(plain_toks[0]);
    const auto st_ext = plain_eng.generate(ext_prompt, 5, greedy, {}, [&](std::span<const std::int32_t> t) {
      extend_toks.insert(extend_toks.end(), t.begin(), t.end());
      return true;
    });
    CHECK(st_ext.reuse == ingine::model::Reuse::Extend);
    CHECK(st_ext.reused_tokens == static_cast<int>(prompt.size()));
    for (int i = 0; i < 5; ++i) CHECK(extend_toks[static_cast<std::size_t>(i)] == plain_toks[static_cast<std::size_t>(i + 1)]);
  }

  std::filesystem::remove_all(root);
  std::printf("PASS muse_glimmer_gpu\n");
  return 0;
}
