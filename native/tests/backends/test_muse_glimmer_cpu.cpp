// Pure-CPU unit & oracle tests for Muse-Glimmer-1.5-30B full suite:
//   - ModelFamily::MuseGlimmer detection (GGUF + HF safetensors)
//   - Exact QAT fractional_q4 gs=32, Q4_1 gs=32, dynamic per-token INT8 codecs
//   - 3:1 [Local-RoPE SWA x3, Global-NoPE x1] text forward + all 4 HybridKvPolicy arms
//   - Hot-loadable LoRA delta + Plato's Key residual tap hooks
//   - DFlash-2 CPU draft block + candidate_selector Viterbi + <15% auto-bypass controller
//   - mmproj ViT-G/14 CPU encode + 2x2 channel-outer pixel shuffle + 3-layer projector + AV_LOCK
//   - ChatFormatKind::MuseGlimmer (<|start|>/<|message|>/<atem:function_calls> + reasoning_budget guard)
#include "backends/muse_glimmer/muse_glimmer_config.h"
#include "backends/muse_glimmer/muse_glimmer_cpu_ops.h"
#include "backends/muse_glimmer/muse_glimmer_gpu.h"
#include "backends/muse_glimmer/muse_glimmer_weights.h"
#include "ingine/model_backend.h"
#include "text/chat.h"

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

QuantMatrixView make_f32_mat(int rows, int cols, std::mt19937& rng, float scale = 0.08f) {
  QuantMatrixView m;
  m.encoding = MatrixEncoding::F32;
  m.rows = rows;
  m.cols = cols;
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<float> vals(static_cast<std::size_t>(rows) * cols);
  for (float& v : vals) v = dist(rng);
  m.owned_primary.resize(vals.size() * sizeof(float));
  std::memcpy(m.owned_primary.data(), vals.data(), m.owned_primary.size());
  return m;
}

MuseGlimmerWeights make_synthetic_model(std::uint32_t seed = 1337) {
  std::mt19937 rng(seed);
  MuseGlimmerWeights w;
  auto& c = w.config;
  c.vocab_size = 64;
  c.hidden_size = 64;
  c.intermediate_size = 128;
  c.num_hidden_layers = 4;  // 3 local SWA-RoPE + 1 global NoPE (3:1 pattern!)
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.head_dim = 32;
  c.sliding_window = 4;
  c.max_position_embeddings = 64;
  c.rope_theta = 500000.0f;
  c.qk_scale_factor = 3.87f;
  c.output_multiplier = 0.19611613513818404f;
  c.final_logit_softcapping = 20.0f;
  c.layer_is_global.clear();
  c.layer_rope_theta.clear();
  c.finalize_and_validate();

  w.token_embd = make_f32_mat(c.vocab_size, c.hidden_size, rng, 0.25f);
  w.lm_head = make_f32_mat(c.vocab_size, c.hidden_size, rng, 0.25f);
  w.output_norm.assign(static_cast<std::size_t>(c.hidden_size), 1.0f);
  w.layers.resize(static_cast<std::size_t>(c.num_hidden_layers));
  for (int il = 0; il < c.num_hidden_layers; ++il) {
    auto& L = w.layers[static_cast<std::size_t>(il)];
    L.attn_norm.assign(static_cast<std::size_t>(c.hidden_size), 1.0f);
    L.attn_post_norm.assign(static_cast<std::size_t>(c.hidden_size), 1.0f);
    L.attn_q_norm.assign(static_cast<std::size_t>(c.head_dim), c.qk_scale_factor);
    L.attn_k_norm.assign(static_cast<std::size_t>(c.head_dim), 1.0f);
    L.ffn_norm.assign(static_cast<std::size_t>(c.hidden_size), 1.0f);
    L.ffn_post_norm.assign(static_cast<std::size_t>(c.hidden_size), 1.0f);
    L.wq = make_f32_mat(c.q_dim(), c.hidden_size, rng);
    L.wk = make_f32_mat(c.kv_dim(), c.hidden_size, rng);
    L.wv = make_f32_mat(c.kv_dim(), c.hidden_size, rng);
    L.wgate = make_f32_mat(c.q_dim(), c.hidden_size, rng);
    L.wo = make_f32_mat(c.hidden_size, c.q_dim(), rng);
    L.ffn_gate = make_f32_mat(c.intermediate_size, c.hidden_size, rng);
    L.ffn_up = make_f32_mat(c.intermediate_size, c.hidden_size, rng);
    L.ffn_down = make_f32_mat(c.hidden_size, c.intermediate_size, rng);
  }
  return w;
}

MuseGlimmerDFlash2Weights make_synthetic_dflash2(const MuseGlimmerConfig& tc, std::uint32_t seed = 2026) {
  std::mt19937 rng(seed);
  MuseGlimmerDFlash2Weights dw;
  auto& dc = dw.config;
  dc.num_hidden_layers = 2;
  dc.hidden_size = tc.hidden_size;
  dc.intermediate_size = tc.intermediate_size;
  dc.num_attention_heads = tc.num_attention_heads;
  dc.num_key_value_heads = tc.num_key_value_heads;
  dc.head_dim = tc.head_dim;
  dc.vocab_size = tc.vocab_size;
  dc.sliding_window = tc.sliding_window;
  dc.block_size = 4;
  dc.mask_token_id = 63;
  dc.target_layer_output_ids = {1, 3};
  dc.conv_kernel_size = 2;
  dc.conv_group_size = 16;
  dc.selector_rank = 16;
  dc.selector_top_k = 8;
  dc.logit_scale = tc.output_multiplier;
  dc.final_logit_softcapping = tc.final_logit_softcapping;
  dc.finalize_and_validate();

  dw.fc = make_f32_mat(dc.hidden_size, dc.fc_in_dim(), rng);
  dw.hidden_norm.assign(static_cast<std::size_t>(dc.hidden_size), 1.0f);
  dw.output_norm.assign(static_cast<std::size_t>(dc.hidden_size), 1.0f);
  dw.selector_hidden = make_f32_mat(dc.selector_rank, dc.hidden_size, rng);
  dw.selector_predecessor = make_f32_mat(dc.vocab_size, dc.selector_rank, rng);
  dw.selector_successor = make_f32_mat(dc.vocab_size, dc.selector_rank, rng);
  dw.layers.resize(static_cast<std::size_t>(dc.num_hidden_layers));
  for (int il = 0; il < dc.num_hidden_layers; ++il) {
    auto& L = dw.layers[static_cast<std::size_t>(il)];
    L.attn_norm.assign(static_cast<std::size_t>(dc.hidden_size), 1.0f);
    L.attn_q_norm.assign(static_cast<std::size_t>(dc.head_dim), 1.0f);
    L.attn_k_norm.assign(static_cast<std::size_t>(dc.head_dim), 1.0f);
    L.ffn_norm.assign(static_cast<std::size_t>(dc.hidden_size), 1.0f);
    L.attn_conv_base.assign(static_cast<std::size_t>(2 * dc.conv_kernel_size * dc.hidden_size), 0.1f);
    L.ffn_conv_base.assign(static_cast<std::size_t>(2 * dc.conv_kernel_size * dc.hidden_size), 0.1f);
    L.attn_conv_proj = make_f32_mat(dc.conv_proj_dim(), dc.hidden_size, rng);
    L.ffn_conv_proj = make_f32_mat(dc.conv_proj_dim(), dc.hidden_size, rng);
    L.wq = make_f32_mat(dc.num_attention_heads * dc.head_dim, dc.hidden_size, rng);
    L.wk = make_f32_mat(dc.num_key_value_heads * dc.head_dim, dc.hidden_size, rng);
    L.wv = make_f32_mat(dc.num_key_value_heads * dc.head_dim, dc.hidden_size, rng);
    L.wo = make_f32_mat(dc.hidden_size, dc.num_attention_heads * dc.head_dim, rng);
    L.ffn_gate = make_f32_mat(dc.intermediate_size, dc.hidden_size, rng);
    L.ffn_up = make_f32_mat(dc.intermediate_size, dc.hidden_size, rng);
    L.ffn_down = make_f32_mat(dc.hidden_size, dc.intermediate_size, rng);
  }
  return dw;
}

void test_model_family_detection() {
  using namespace ingine::model;
  CHECK(std::string(to_string(ModelFamily::MuseGlimmer)) == "muse_glimmer");
  CHECK(parse_model_family("muse_glimmer") == ModelFamily::MuseGlimmer);
  CHECK(parse_model_family("muse-glimmer") == ModelFamily::MuseGlimmer);
  CHECK(parse_model_family("muse-glimmer-1.5-30b") == ModelFamily::MuseGlimmer);

  const auto td = std::filesystem::temp_directory_path() / "ingine_test_muse_detect";
  std::filesystem::remove_all(td);
  std::filesystem::create_directories(td / "hf");
  {
    std::ofstream out(td / "hf" / "config.json");
    out << R"({"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer"})";
  }
  {
    std::ofstream out(td / "hf" / "model.safetensors");
    out << "dummy";
  }
  CHECK(detect_model_family(td / "hf") == ModelFamily::MuseGlimmer);

  // Synthetic GGUF with general.architecture = "muse-glimmer"
  std::vector<std::uint8_t> g = {'G', 'G', 'U', 'F'};
  auto u32 = [&](std::uint32_t v) { for (int i = 0; i < 4; ++i) g.push_back(std::uint8_t((v >> (8 * i)) & 0xFF)); };
  auto u64 = [&](std::uint64_t v) { for (int i = 0; i < 8; ++i) g.push_back(std::uint8_t((v >> (8 * i)) & 0xFF)); };
  auto str = [&](std::string_view s) { u64(s.size()); g.insert(g.end(), s.begin(), s.end()); };
  u32(3); u64(0); u64(1);
  str("general.architecture"); u32(8); str("muse-glimmer");
  {
    std::ofstream out(td / "muse.gguf", std::ios::binary);
    out.write(reinterpret_cast<const char*>(g.data()), static_cast<std::streamsize>(g.size()));
  }
  CHECK(detect_model_family(td / "muse.gguf") == ModelFamily::MuseGlimmer);
  std::filesystem::remove_all(td);
}

void test_quant_codecs() {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
  float src[64], rec_fq4[64], rec_q41[64], rec_i8[64];
  for (float& v : src) v = dist(rng);

  FractionalQ4Block32 fq4[2];
  quantize_fractional_q4_32(src, 64, fq4);
  dequantize_fractional_q4_32(fq4, 64, rec_fq4);

  Q41Block32 q41[2];
  quantize_q4_1_32(src, 64, q41);
  dequantize_q4_1_32(q41, 64, rec_q41);

  quant_dequant_int8_per_token(src, 64, rec_i8);

  float max_fq4 = 0.0f, max_q41 = 0.0f, max_i8 = 0.0f;
  for (int i = 0; i < 64; ++i) {
    max_fq4 = std::max(max_fq4, std::fabs(src[i] - rec_fq4[i]));
    max_q41 = std::max(max_q41, std::fabs(src[i] - rec_q41[i]));
    max_i8 = std::max(max_i8, std::fabs(src[i] - rec_i8[i]));
  }
  CHECK(max_fq4 < 0.25f);
  CHECK(max_q41 < 0.25f);
  CHECK(max_i8 < 0.03f);

  // Constant/zero vector edge case (no NaN / div-by-zero!)
  float zeros[32] = {};
  FractionalQ4Block32 zblk[1];
  quantize_fractional_q4_32(zeros, 32, zblk);
  float zout[32];
  dequantize_fractional_q4_32(zblk, 32, zout);
  for (float v : zout) CHECK(std::isfinite(v) && std::fabs(v) < 1e-5f);
}

void test_backbone_hybrid_kv_lora_and_taps() {
  const auto w = make_synthetic_model();
  const std::vector<std::int32_t> prompt = {1, 5, 12, 7, 3, 19, 8};

  // Run all 4 HybridKvPolicy arms and verify memory reduction + finite softcapped logits (|v| <= 20.0)
  std::vector<float> ref_logits;
  std::size_t dense_bytes = 0, q4_global_bytes = 0, q4_local_bytes = 0, all_q4_bytes = 0;
  for (HybridKvPolicy pol : {HybridKvPolicy::DenseBf16, HybridKvPolicy::GlobalQ4LocalBf16,
                             HybridKvPolicy::LocalQ4GlobalBf16, HybridKvPolicy::GlobalQ4LocalQ4}) {
    MuseGlimmerCpuState st;
    st.init(w.config, 16, pol, std::vector<int>{1, 3});
    const auto logits = muse_glimmer_forward_cpu(w, st, prompt);
    CHECK(logits.size() == static_cast<std::size_t>(w.config.vocab_size));
    for (float v : logits) CHECK(std::isfinite(v) && std::fabs(v) <= 20.0001f);
    if (pol == HybridKvPolicy::DenseBf16) {
      ref_logits = logits;
      dense_bytes = st.state_bytes();
    } else if (pol == HybridKvPolicy::GlobalQ4LocalBf16) {
      q4_global_bytes = st.state_bytes();
    } else if (pol == HybridKvPolicy::LocalQ4GlobalBf16) {
      q4_local_bytes = st.state_bytes();
    } else {
      all_q4_bytes = st.state_bytes();
    }
    // Check max diff against DenseBf16 is bounded (4-bit KV quantization noise on random Gaussian weights)
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < logits.size(); ++i) max_diff = std::max(max_diff, std::fabs(logits[i] - ref_logits[i]));
    std::printf("[cpu %s] state_bytes=%zu max_diff_vs_dense=%.6f\n", to_string(pol), st.state_bytes(), max_diff);
    CHECK(max_diff < 1.0f);
  }
  CHECK(q4_global_bytes < dense_bytes);
  CHECK(q4_local_bytes < dense_bytes);
  CHECK(all_q4_bytes < q4_global_bytes && all_q4_bytes < q4_local_bytes);

  const MuseGlimmerGpuLoadOptions defaults;
  CHECK(defaults.adapter_hooks == std::nullopt);
  MuseGlimmerCpuState unadapted;
  unadapted.init(w.config, 16, HybridKvPolicy::DenseBf16, std::vector<int>{1, 3});
  const auto baseline = muse_glimmer_forward_cpu(
      w, unadapted, prompt, defaults.adapter_hooks ? &*defaults.adapter_hooks : nullptr);
  CHECK(baseline.size() == ref_logits.size());
  CHECK(std::memcmp(baseline.data(), ref_logits.data(), baseline.size() * sizeof(float)) == 0);

  // Verify LoRA hook changes logits deterministically AND Plato's Key residual tap fires on {1, 3}
  MuseGlimmerAdapterHooks hooks;
  hooks.adapter_id = "test-lora-v1";
  hooks.plato_tap_layers = {1, 3};
  std::vector<int> tapped_layers;
  hooks.on_residual_tap = [&](const MuseGlimmerResidualTap& tap) {
    CHECK(tap.num_tokens == static_cast<int>(prompt.size()));
    CHECK(tap.hidden_size == w.config.hidden_size);
    tapped_layers.push_back(tap.layer);
  };
  hooks.layer_loras.resize(static_cast<std::size_t>(w.config.num_hidden_layers));
  LoraMatrixDelta delta;
  delta.rank = 4;
  delta.in_dim = w.config.hidden_size;
  delta.out_dim = w.config.q_dim();
  delta.scale = 2.0f;
  delta.a.assign(static_cast<std::size_t>(delta.rank) * delta.in_dim, 0.1f);
  delta.b.assign(static_cast<std::size_t>(delta.out_dim) * delta.rank, 0.1f);
  hooks.layer_loras[0].q_proj = delta;

  MuseGlimmerCpuState st_hook;
  st_hook.init(w.config, 16, HybridKvPolicy::DenseBf16);
  const auto hooked_logits = muse_glimmer_forward_cpu(w, st_hook, prompt, &hooks);
  CHECK((tapped_layers == std::vector<int>{1, 3}));
  float diff_lora = 0.0f;
  for (std::size_t i = 0; i < hooked_logits.size(); ++i) {
    diff_lora = std::max(diff_lora, std::fabs(hooked_logits[i] - ref_logits[i]));
  }
  CHECK(diff_lora > 1e-4f);
}

void test_dflash2_and_bypass_controller() {
  const auto w = make_synthetic_model();
  const auto dw = make_synthetic_dflash2(w.config);
  MuseGlimmerCpuState st;
  st.init(w.config, 16, HybridKvPolicy::GlobalQ4LocalBf16, dw.config.target_layer_output_ids);
  const std::vector<std::int32_t> prompt = {2, 9, 14, 4};
  (void)muse_glimmer_forward_cpu(w, st, prompt);

  // Concatenate captured layer outputs [n_tokens, n_taps * H]
  const int n_tok = static_cast<int>(prompt.size());
  const int H = w.config.hidden_size;
  std::vector<float> concat(static_cast<std::size_t>(n_tok) * dw.config.fc_in_dim(), 0.0f);
  for (int t = 0; t < n_tok; ++t) {
    for (std::size_t ci = 0; ci < st.captured_layer_outputs.size(); ++ci) {
      std::memcpy(concat.data() + static_cast<std::size_t>(t) * dw.config.fc_in_dim() + ci * H,
                  st.captured_layer_outputs[ci].data() + static_cast<std::size_t>(t) * H,
                  static_cast<std::size_t>(H) * sizeof(float));
    }
  }
  DFlash2CpuState ds;
  ds.init(dw.config, 16);
  dflash2_inject_features_cpu(dw, ds, concat, n_tok, 0);
  const auto draft = dflash2_draft_block_cpu(dw, w, ds, /*anchor=*/11, /*anchor_pos=*/n_tok);
  CHECK(draft.size() == static_cast<std::size_t>(dw.config.block_size - 1));
  for (std::int32_t id : draft) CHECK(id >= 0 && id < w.config.vocab_size);

  // Test <15% auto-bypass controller
  DFlash2BypassController ctrl(15.0, 8, 4);
  for (int r = 0; r < 4; ++r) ctrl.record_round(15, 6);  // 40% acceptance
  CHECK(!ctrl.should_bypass());
  CHECK(ctrl.acceptance_pct().has_value() && *ctrl.acceptance_pct() > 39.0);

  for (int r = 0; r < 8; ++r) ctrl.record_round(15, 1);  // 6.67% acceptance -> MUST auto-bypass!
  CHECK(ctrl.should_bypass());
  CHECK(ctrl.bypass_reason().has_value());
}

void test_vision_mmproj_cpu() {
  std::mt19937 rng(99);
  MuseGlimmerVisionWeights vw;
  auto& vc = vw.config;
  vc.num_hidden_layers = 2;
  vc.hidden_size = 16;
  vc.intermediate_size = 32;
  vc.num_attention_heads = 2;
  vc.patch_size = 4;
  vc.spatial_merge_size = 2;
  vc.sparse_factor = 2;
  vc.pos_emb_grid = 2;
  vc.projector_hidden_size = 24;
  vc.projection_dim = 32;
  vc.finalize_and_validate();

  std::normal_distribution<float> pdist(0.0f, 0.1f);
  vw.patch_embd_0.resize(static_cast<std::size_t>(vc.hidden_size * 3 * vc.patch_size * vc.patch_size));
  for (float& v : vw.patch_embd_0) v = pdist(rng);
  vw.patch_embd_1.resize(vw.patch_embd_0.size());
  for (float& v : vw.patch_embd_1) v = pdist(rng);
  vw.pre_ln_w.assign(static_cast<std::size_t>(vc.hidden_size), 1.0f);
  vw.pre_ln_b.assign(static_cast<std::size_t>(vc.hidden_size), 0.0f);
  vw.post_ln_w.assign(static_cast<std::size_t>(vc.hidden_size), 1.0f);
  vw.post_ln_b.assign(static_cast<std::size_t>(vc.hidden_size), 0.0f);
  vw.pos_embd.assign(static_cast<std::size_t>(vc.pos_emb_grid * vc.pos_emb_grid * vc.hidden_size), 0.01f);
  vw.layers.resize(static_cast<std::size_t>(vc.num_hidden_layers));
  for (auto& L : vw.layers) {
    L.ln1_w.assign(static_cast<std::size_t>(vc.hidden_size), 1.0f);
    L.ln1_b.assign(static_cast<std::size_t>(vc.hidden_size), 0.0f);
    L.ln2_w.assign(static_cast<std::size_t>(vc.hidden_size), 1.0f);
    L.ln2_b.assign(static_cast<std::size_t>(vc.hidden_size), 0.0f);
    L.wq = make_f32_mat(vc.hidden_size, vc.hidden_size, rng);
    L.wk = make_f32_mat(vc.hidden_size, vc.hidden_size, rng);
    L.wv = make_f32_mat(vc.hidden_size, vc.hidden_size, rng);
    L.wo = make_f32_mat(vc.hidden_size, vc.hidden_size, rng);
    L.bq.assign(static_cast<std::size_t>(vc.hidden_size), 0.0f);
    L.bk.assign(static_cast<std::size_t>(vc.hidden_size), 0.0f);
    L.bv.assign(static_cast<std::size_t>(vc.hidden_size), 0.0f);
    L.bo.assign(static_cast<std::size_t>(vc.hidden_size), 0.0f);
    L.fc1 = make_f32_mat(vc.intermediate_size, vc.hidden_size, rng);
    L.fc2 = make_f32_mat(vc.hidden_size, vc.intermediate_size, rng);
    L.bfc1.assign(static_cast<std::size_t>(vc.intermediate_size), 0.0f);
    L.bfc2.assign(static_cast<std::size_t>(vc.hidden_size), 0.0f);
  }
  vw.mm0 = make_f32_mat(vc.projector_hidden_size, vc.merged_dim(), rng);
  vw.mm1 = make_f32_mat(vc.projector_hidden_size, vc.projector_hidden_size, rng);
  vw.mm2 = make_f32_mat(vc.projection_dim, vc.projector_hidden_size, rng);

  // 8x8 non-uniform RGB gradient image -> 2x2 patches -> 2x2 merge -> 1 visual token of dim 32
  std::vector<std::uint8_t> rgb(8 * 8 * 3);
  for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<std::uint8_t>((i * 53u + 17u) & 0xFFu);
  const auto out = muse_glimmer_vision_encode_cpu(vw, rgb, 8, 8);
  CHECK(out.num_visual_tokens == 1);
  CHECK(out.projection_dim == 32);
  for (float v : out.embeddings) CHECK(std::isfinite(v));
  const float self_cos = muse_glimmer_av_lock_cosine(out, out.embeddings);
  CHECK(std::fabs(self_cos - 1.0f) < 1e-4f);
}

void test_muse_chat_format_and_reasoning_guard() {
  const auto td = std::filesystem::temp_directory_path() / "ingine_test_muse_chat";
  std::filesystem::remove_all(td);
  std::filesystem::create_directories(td);

  // Minimal valid HuggingFace BPE tokenizer.json with full 256 GPT-2 byte tokens + exact Muse-Glimmer specials
  {
    auto encode_utf8 = [](std::int32_t cp) -> std::string {
      std::string s;
      if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
      } else {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      }
      return s;
    };
    nlohmann::json vocab = nlohmann::json::object();
    std::int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
      const bool vis = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      vocab[encode_utf8(vis ? b : next_cp++)] = b;
    }
    nlohmann::json tok_json = {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens",
         {{{"id", 256}, {"content", "<|begin_of_text|>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}},
          {{"id", 257}, {"content", "<|end_of_text|>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}},
          {{"id", 258}, {"content", "<|start|>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}},
          {{"id", 259}, {"content", "<|message|>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}},
          {{"id", 260}, {"content", "<|eom|>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}},
          {{"id", 261}, {"content", "<|eot|>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}}}},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           {{{"type", "Split"},
             {"pattern",
              {{"Regex",
                "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
                "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
                "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}},
             {"behavior", "Isolated"},
             {"invert", false}},
            {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}}}}}},
        {"post_processor", nullptr},
        {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
        {"model", {{"type", "BPE"}, {"ignore_merges", false}, {"vocab", std::move(vocab)}, {"merges", nlohmann::json::array()}}},
    };
    std::ofstream out(td / "tokenizer.json");
    out << tok_json.dump();
  }
  {
    std::ofstream out(td / "chat_template.jinja");
    out << "{{ bos_token }}<|start|>system<|message|>sys<|eot|>{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor %}<|start|>assistant";
  }

  const auto fmt = ingine::text::ChatFormat::load(td);
  CHECK(fmt.kind() == ingine::text::ChatFormatKind::MuseGlimmer);

  // Build synthetic assistant output: thinking + ATEM tool call + final user answer
  const std::string gen_text =
      " to=self<|message|>think<|eom|>"
      "<|start|>assistant to=calc<|message|><atem:function_calls><atem:invoke name=\"calc\">"
      "<atem:parameter name=\"expr\">2+2</atem:parameter>"
      "<atem:parameter name=\"n\">4</atem:parameter>"
      "</atem:invoke></atem:function_calls><|eom|>"
      "<|start|>assistant to=user<|message|>4<|eot|>";
  const auto ids = fmt.tokenizer().encode(gen_text, /*special=*/true);
  const auto comp = fmt.parse(ids);
  CHECK(comp.reasoning_content == "think");
  CHECK(comp.content == "4");
  CHECK(comp.tool_calls.size() == 1u);
  CHECK(comp.tool_calls[0].name == "calc");
  CHECK(comp.tool_calls[0].arguments.find("\"expr\"") != std::string::npos);
  CHECK(comp.finish_reason == "tool_calls");

  // Reasoning budget guard test: infinite thinking triggers length + empty_content_guard_triggered
  auto parser = fmt.parser({});
  parser.set_reasoning_budget(3);
  const auto long_think = fmt.tokenizer().encode(" to=self<|message|>abcdefghij<|eot|>", /*special=*/true);
  for (std::int32_t tok : long_think) {
    if (parser.finished()) break;
    (void)parser.feed(tok);
  }
  CHECK(parser.finished());
  CHECK(parser.empty_content_guard_triggered());
  CHECK(parser.finish_reason() == "length");
  CHECK(parser.reasoning_tokens_burned() == 4);

  std::filesystem::remove_all(td);
}

void test_telemetry_json_contract() {
  MuseGlimmerTelemetry t;
  t.kv_policy = HybridKvPolicy::GlobalQ4LocalBf16;
  t.kv_mem_saved_pct = compute_hybrid_kv_saved_pct(t.kv_policy, 52, 13, 2048, 8192);
  t.drafter_enabled = true;
  t.drafter_active = true;
  t.drafter_acceptance_pct = 62.5;
  t.vision_loaded = true;
  t.vision_vram_mib = 1587.2;
  t.vision_mm2_erank = 0.467;
  t.format = WeightFormat::Gguf;
  t.gguf_version = 3;
  t.regime = QuantRegime::Qad;
  t.median_eff_kurtosis = 33.86;
  t.p999_over_med = 4.12;
  t.vram_est_mib = 18454.0;
  t.microkernel_routed = {"ipa_lexicon", "verified_ledger"};

  const auto j = t.to_json();
  CHECK(j["schema_version"] == "atlas-muse-glimmer-telemetry/v1");
  CHECK(j["model_family"] == "muse_glimmer");
  CHECK(j["certifies_zero_unknowns"] == false);
  CHECK(j["hybrid_kv"]["pattern"] == "3:1_local_rope_global_nope");
  CHECK(j["hybrid_kv"]["local_quant"] == "bf16");
  CHECK(j["hybrid_kv"]["global_quant"] == "fractional_q4");
  CHECK(j["drafter"]["kind"] == "dflash2");
  CHECK(j["vision_mmproj"]["kind"] == "vit_g14");
  CHECK(j["vision_mmproj"]["advisory_only"] == true);
  CHECK(j["preflight_quant"]["regime"] == "qad");
  CHECK(j["reasoning_guard"]["microkernel_routed"].size() == 2u);
}

}  // namespace

int main() {
  test_model_family_detection();
  test_quant_codecs();
  test_backbone_hybrid_kv_lora_and_taps();
  test_dflash2_and_bypass_controller();
  test_vision_mmproj_cpu();
  test_muse_chat_format_and_reasoning_guard();
  test_telemetry_json_contract();
  std::printf("PASS muse_glimmer_cpu\n");
  return 0;
}
