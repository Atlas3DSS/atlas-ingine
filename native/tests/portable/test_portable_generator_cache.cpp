// Focused unit tests for PortableGenerator prefix-cache namespace isolation, bypass read/write
// enforcement, and global --no-prefix-cache disable (#1051).
#include "core/act.h"
#include "portable/portable_generator.h"
#include "portable/portable_model.h"
#include "portable/portable_ops.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using ingine::DeviceBuffer;
using ingine::model::GenerateStats;
using ingine::model::Prompt;
using ingine::model::Reuse;
using ingine::model::Sampling;
using ingine::portable::PortableConfig;
using ingine::portable::PortableDenseMatrix;
using ingine::portable::PortableEngine;
using ingine::portable::PortableGenerator;
using ingine::portable::PortableKvFormat;
using ingine::portable::PortableLayerWeights;
using ingine::portable::PortableWeights;
namespace detail = ingine::portable::detail;
namespace model = ingine::model;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

PortableDenseMatrix make_zero_fp8_matrix(int rows, int cols) {
  PortableDenseMatrix m;
  m.rows = rows;
  m.cols = cols;
  m.is_fp8 = true;
  m.fp8_weights = DeviceBuffer(static_cast<std::size_t>(rows) * cols);
  m.fp8_scales = DeviceBuffer(static_cast<std::size_t>(rows) * sizeof(float));
  std::memset(m.fp8_weights.p, 0, m.fp8_weights.bytes);
  auto* sc = static_cast<float*>(m.fp8_scales.p);
  for (int r = 0; r < rows; ++r) sc[r] = 0.01f;
  m.fp8_weights.flush_host_writes(m.fp8_weights.bytes);
  m.fp8_scales.flush_host_writes(m.fp8_scales.bytes);
  return m;
}

PortableWeights make_minimal_weights(int vocab, int num_experts) {
  constexpr int H = model::HIDDEN;
  constexpr int I = model::INTER;
  PortableWeights w;
  w.vocab_size = vocab;
  w.unpadded_vocab_size = vocab;
  w.num_experts = num_experts;
  w.embed_is_q4 = false;
  w.embed_act.assign(static_cast<std::size_t>(vocab) * H, detail::float_to_act(0.05f));
  w.embed_norm.assign(H, 1.0f);
  w.message_queries.assign(12 * 4 * H, 0.01f);
  w.final_query.assign(H, 0.01f);
  w.final_norm.assign(H, 1.0f);
  w.layers.reserve(model::LAYERS);
  for (int l = 0; l < model::LAYERS; ++l) {
    PortableLayerWeights lw;
    lw.idx = l;
    lw.full = model::is_full_layer(l);
    lw.loop = model::is_loop_layer(l);
    lw.q_scale.assign(model::HEADS * model::HEAD_DIM, 0.25f);
    lw.r_scale.assign(model::HEADS * model::D_REL, 0.25f);
    lw.rel_proj.assign(model::D_REL * model::REL_EXTENT, 0.01f);
    if (lw.full) {
      lw.k_static.assign(4 * model::KV_DIM, 0.01f);
      lw.v_static.assign(4 * model::KV_DIM, 0.01f);
    } else {
      lw.k_conv.assign(model::KV_DIM * 4, 0.01f);
      lw.v_conv.assign(model::KV_DIM * 4, 0.01f);
    }
    lw.attn_conv.assign(H * 4, 0.01f);
    lw.mlp_conv.assign(H * 4, 0.01f);
    lw.router_act.assign(static_cast<std::size_t>(num_experts) * H, detail::float_to_act(0.01f));
    lw.router_bias.assign(num_experts, 0.0f);
    if (l > 0) lw.attn_query.assign((lw.full ? 3 : 1) * H, 0.01f);
    lw.mlp_query.assign(H, 0.01f);
    if (lw.full) {
      lw.attn_norm3.assign(3 * H, 1.0f);
      lw.attn_norm_mix = lw.attn_norm3;
    } else {
      lw.attn_norm3.assign(3 * H, 1.0f);
      lw.attn_norm_mix.assign(H, 1.0f);
    }
    lw.mlp_norm1.assign(H, 1.0f);
    if (lw.loop) {
      constexpr int Rk = model::GATE_RANK;
      lw.qkv_gate_down.assign(static_cast<std::size_t>(3) * Rk * (2 * H), detail::float_to_act(0.0f));
      lw.qkv_gate_forget16.assign(static_cast<std::size_t>(3) * H * Rk, detail::float_to_act(0.0f));
      lw.qkv_gate_gain16.assign(static_cast<std::size_t>(3) * H * Rk, detail::float_to_act(0.0f));
      lw.mlp_gate_down.assign(static_cast<std::size_t>(Rk) * (2 * H), detail::float_to_act(0.0f));
      lw.mlp_gate_forget16.assign(static_cast<std::size_t>(H) * Rk, detail::float_to_act(0.0f));
      lw.mlp_gate_gain16.assign(static_cast<std::size_t>(H) * Rk, detail::float_to_act(0.0f));
    }
    if (!lw.full && !lw.loop) {
      lw.wproj_all = make_zero_fp8_matrix(model::PROJ_ROWS_SLIDING, H);
    } else {
      if (!lw.full) lw.wproj_all = make_zero_fp8_matrix(model::PROJ_ROWS_SLIDING, H);
      lw.wproj_qgrs = make_zero_fp8_matrix(model::SEG_BEGIN[model::SEG_K], H);
      lw.wproj_k = make_zero_fp8_matrix(model::SEG_ROWS[model::SEG_K], H);
      lw.wproj_v = make_zero_fp8_matrix(model::SEG_ROWS[model::SEG_V], H);
      if (lw.full) {
        lw.wproj_kdyn = make_zero_fp8_matrix(model::SEG_ROWS[model::SEG_K_DYN], H);
        lw.wproj_vdyn = make_zero_fp8_matrix(model::SEG_ROWS[model::SEG_V_DYN], H);
      }
    }
    lw.wo = make_zero_fp8_matrix(H, 3072);
    lw.experts.w13_bits = 2;
    lw.experts.w2_bits = 3;
    lw.experts.w13_codes.assign(static_cast<std::size_t>(num_experts) * ((2 * I) / 16) * (H / 16) * (32 * 2), 0u);
    lw.experts.w2_codes.assign(static_cast<std::size_t>(num_experts) * (H / 16) * (I / 16) * (32 * 3), 0u);
    const std::uint16_t sc16 = ingine::act::host_float_to_fp16_bits(0.01f);
    lw.experts.w13_rin.assign(static_cast<std::size_t>(num_experts) * H, sc16);
    lw.experts.w13_rout.assign(static_cast<std::size_t>(num_experts) * (2 * I), sc16);
    lw.experts.w2_rin.assign(static_cast<std::size_t>(num_experts) * I, sc16);
    lw.experts.w2_rout.assign(static_cast<std::size_t>(num_experts) * H, sc16);
    w.layers.push_back(std::move(lw));
  }
  w.unembed_slabs.push_back(make_zero_fp8_matrix(vocab, H));
  return w;
}

GenerateStats run_one(PortableGenerator& gen, const std::vector<std::int32_t>& ids,
                      const std::string& ns, bool bypass) {
  Prompt p;
  p.ids = ids;
  p.cache_namespace = ns;
  p.bypass_prefix_cache = bypass;
  Sampling s;
  s.temperature = 0.0f;
  return gen.generate(p, /*max_new_tokens=*/1, s, {}, [](std::span<const std::int32_t>) { return true; }, nullptr);
}

}  // namespace

int main() {
  constexpr int V = 32;
  constexpr int NE = 8;
  PortableConfig cfg;
  cfg.max_ctx = 64;
  cfg.kv_last_full = true;
  cfg.kv_format = PortableKvFormat::Fp8;
  cfg.num_threads = 0;  // auto host workers

  const std::vector<std::int32_t> p1 = {1, 2, 3};
  const std::vector<std::int32_t> p2 = {1, 2, 3, 4};

  // 1. Namespace isolation + bypass read/write isolation (prefix_cache_enabled = true)
  {
    auto eng = PortableEngine::create_for_test(make_minimal_weights(V, NE), cfg);
    PortableGenerator gen(std::move(eng), "portable-cache-test", /*prefix_cache_enabled=*/true);

    // Seed tenant-a with p1
    const GenerateStats s1 = run_one(gen, p1, "tenant-a", false);
    CHECK(s1.reused_tokens == 0 && s1.reuse == Reuse::None);
    CHECK(gen.has_cached_state() && gen.cached_namespace() == "tenant-a");

    // Distinct namespace tenant-b with extending prompt p2 MUST NOT reuse tenant-a's KV!
    const GenerateStats s2 = run_one(gen, p2, "tenant-b", false);
    CHECK(s2.reused_tokens == 0 && s2.reuse == Reuse::None);
    CHECK(gen.has_cached_state() && gen.cached_namespace() == "tenant-b");

    // Same namespace tenant-b with exact p2 DOES reuse cached state
    const GenerateStats s3 = run_one(gen, p2, "tenant-b", false);
    CHECK(s3.reused_tokens == 4 && s3.reuse == Reuse::Extend);

    // Bypass turn in tenant-b MUST NOT read cached state AND MUST NOT retain its state afterward!
    const GenerateStats s4 = run_one(gen, p2, "tenant-b", true);
    CHECK(s4.reused_tokens == 0 && s4.reuse == Reuse::None);
    CHECK(!gen.has_cached_state());

    // Normal turn immediately after bypass turn MUST see cold cache (bypassed turn was never retained)
    const GenerateStats s5 = run_one(gen, p2, "tenant-b", false);
    CHECK(s5.reused_tokens == 0 && s5.reuse == Reuse::None);
    CHECK(gen.has_cached_state() && gen.cached_namespace() == "tenant-b");
    std::printf("PASS test_portable_generator_namespace_and_bypass\n");
  }

  // 2. Global --no-prefix-cache (prefix_cache_enabled = false) never retains or reuses state
  {
    auto eng = PortableEngine::create_for_test(make_minimal_weights(V, NE), cfg);
    PortableGenerator gen(std::move(eng), "portable-cache-off-test", /*prefix_cache_enabled=*/false);
    CHECK(!gen.prefix_cache_enabled());

    const GenerateStats s1 = run_one(gen, p1, "tenant-a", false);
    CHECK(s1.reused_tokens == 0 && s1.reuse == Reuse::None && !gen.has_cached_state());

    const GenerateStats s2 = run_one(gen, p2, "tenant-a", false);
    CHECK(s2.reused_tokens == 0 && s2.reuse == Reuse::None && !gen.has_cached_state());
    std::printf("PASS test_portable_generator_cache_off\n");
  }

  std::printf("ALL portable_generator_cache TESTS PASSED\n");
  return 0;
}
