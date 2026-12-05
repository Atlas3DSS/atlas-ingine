#include "backends/qwen4exp/qwen4exp_config.h"

#include <algorithm>
#include <cmath>
#if defined(__linux__)
#include <fcntl.h>
#endif
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace ingine::backends::qwen4exp {

namespace {

std::int64_t checked_mul_pos_i32(int a, int b, const char* what) {
  const std::int64_t prod = static_cast<std::int64_t>(a) * static_cast<std::int64_t>(b);
  if (prod <= 0 || prod > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(std::string("Qwen4ExpConfig: integer overflow in ") + what);
  }
  return prod;
}

}  // namespace

const char* to_string(Qwen4ExpLayerKind kind) noexcept {
  switch (kind) {
    case Qwen4ExpLayerKind::LinearAttention: return "linear_attention";
    case Qwen4ExpLayerKind::FullAttention: return "full_attention";
  }
  return "unknown";
}

const char* to_string(Qwen4ExpLoopZone zone) noexcept {
  switch (zone) {
    case Qwen4ExpLoopZone::Prologue: return "zone1_prologue";
    case Qwen4ExpLoopZone::LoopBody: return "zone2_loop_body";
    case Qwen4ExpLoopZone::Epilogue: return "zone3_epilogue";
  }
  return "unknown";
}

void Qwen4ExpConfig::finalize_and_validate() {
  if (architecture != "qwen4exp") {
    throw std::invalid_argument("Qwen4ExpConfig requires architecture == 'qwen4exp', got '" + architecture + "'");
  }
  if (vocab_size <= 0) throw std::invalid_argument("Qwen4ExpConfig: vocab_size must be positive");
  if (hidden_size <= 0) throw std::invalid_argument("Qwen4ExpConfig: hidden_size must be positive");
  if (num_hidden_layers <= 0) throw std::invalid_argument("Qwen4ExpConfig: num_hidden_layers must be positive");
  if (max_position_embeddings <= 0) {
    throw std::invalid_argument("Qwen4ExpConfig: max_position_embeddings must be positive");
  }
  if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f) {
    throw std::invalid_argument("Qwen4ExpConfig: rms_norm_eps must be finite and positive");
  }
  if (hc_mult <= 0 || hc_low_rank <= 0) {
    throw std::invalid_argument("Qwen4ExpConfig: hyper_connection count and low_rank must be positive");
  }
  const std::int64_t hc_dim_val = checked_mul_pos_i32(hc_mult, hidden_size, "hc_dim");
  if (num_attention_heads <= 0 || num_key_value_heads <= 0 || head_dim <= 0) {
    throw std::invalid_argument("Qwen4ExpConfig: invalid full-attention dimensions");
  }
  const std::int64_t attn_dim = checked_mul_pos_i32(num_attention_heads, head_dim, "num_attention_heads * head_dim");
  if (attn_dim > std::numeric_limits<int>::max() / 2) {
    throw std::invalid_argument("Qwen4ExpConfig: integer overflow in full_q_out_dim");
  }
  (void)checked_mul_pos_i32(num_key_value_heads, head_dim, "full_kv_out_dim");
  if (num_attention_heads % num_key_value_heads != 0) {
    throw std::invalid_argument("Qwen4ExpConfig: num_attention_heads must be divisible by num_key_value_heads");
  }
  if (rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim % 2) != 0) {
    throw std::invalid_argument("Qwen4ExpConfig: rotary_dim must be even and in (0, head_dim]");
  }
  if (!std::isfinite(rope_theta) || rope_theta <= 0.0f) {
    throw std::invalid_argument("Qwen4ExpConfig: rope_theta must be positive");
  }
  if (ssm_conv_kernel < 2 || ssm_state_size <= 0 || ssm_group_count <= 0 || ssm_time_step_rank <= 0) {
    throw std::invalid_argument("Qwen4ExpConfig: invalid Gated DeltaNet SSM dimensions");
  }
  if (ssm_time_step_rank % ssm_group_count != 0) {
    throw std::invalid_argument("Qwen4ExpConfig: ssm_time_step_rank must be divisible by ssm_group_count");
  }
  const std::int64_t gdn_k = checked_mul_pos_i32(ssm_group_count, ssm_state_size, "gdn_key_dim");
  const std::int64_t gdn_v = checked_mul_pos_i32(ssm_time_step_rank, ssm_state_size, "gdn_value_dim");
  if (gdn_k * 2 + gdn_v > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("Qwen4ExpConfig: integer overflow in gdn_conv_dim");
  }
  if (static_cast<std::int64_t>(ssm_inner_size) != gdn_v) {
    throw std::invalid_argument("Qwen4ExpConfig: ssm_inner_size must equal ssm_time_step_rank * ssm_state_size");
  }
  if (expert_count <= 0 || expert_used_count <= 0 || expert_used_count > expert_count || expert_ffn_length <= 0) {
    throw std::invalid_argument("Qwen4ExpConfig: invalid MoE expert parameters");
  }
  if (shared_expert_ffn_length < 0) {
    throw std::invalid_argument("Qwen4ExpConfig: shared_expert_ffn_length cannot be negative");
  }
  if (!std::isfinite(expert_weights_scale) || expert_weights_scale <= 0.0f) {
    throw std::invalid_argument("Qwen4ExpConfig: expert_weights_scale must be finite and positive");
  }
  if (loop_passes < 1 || loop_passes > 16) {
    throw std::invalid_argument("Qwen4ExpConfig: loop_passes must be in [1, 16]");
  }
  if (loop_start_layer < 0 || loop_end_layer < loop_start_layer || loop_end_layer > num_hidden_layers) {
    throw std::invalid_argument("Qwen4ExpConfig: invalid [loop_start_layer, loop_end_layer) bounds");
  }
  if (loop_passes > 1 && loop_start_layer == loop_end_layer) {
    throw std::invalid_argument("Qwen4ExpConfig: loop_passes > 1 requires loop_start_layer < loop_end_layer");
  }

  // Derive hybrid layer schedule if caller did not populate layer_types explicitly.
  if (layer_types.empty()) {
    if (full_attention_interval <= 0) {
      throw std::invalid_argument("Qwen4ExpConfig: full_attention_interval must be positive");
    }
    layer_types.resize(static_cast<std::size_t>(num_hidden_layers));
    for (int i = 0; i < num_hidden_layers; ++i) {
      layer_types[static_cast<std::size_t>(i)] =
          ((i + 1) % full_attention_interval == 0) ? Qwen4ExpLayerKind::FullAttention
                                                   : Qwen4ExpLayerKind::LinearAttention;
    }
  } else if (static_cast<int>(layer_types.size()) != num_hidden_layers) {
    throw std::invalid_argument("Qwen4ExpConfig: layer_types length must equal num_hidden_layers");
  }

  num_linear_layers = 0;
  num_full_layers = 0;
  for (Qwen4ExpLayerKind k : layer_types) {
    if (k == Qwen4ExpLayerKind::LinearAttention) ++num_linear_layers;
    else ++num_full_layers;
  }

  if (compress_ratios.empty()) {
    compress_ratios.assign(static_cast<std::size_t>(num_hidden_layers), 0);
  } else if (static_cast<int>(compress_ratios.size()) != num_hidden_layers) {
    throw std::invalid_argument("Qwen4ExpConfig: compress_ratios length must equal num_hidden_layers");
  }
  for (int i = 0; i < num_hidden_layers; ++i) {
    const int r = compress_ratios[static_cast<std::size_t>(i)];
    if (r < 0) throw std::invalid_argument("Qwen4ExpConfig: compress_ratios cannot be negative");
    if (r > 0) {
      if (layer_types[static_cast<std::size_t>(i)] != Qwen4ExpLayerKind::FullAttention) {
        throw std::invalid_argument("Qwen4ExpConfig: compress_ratio > 0 only valid on full-attention layers");
      }
      if (indexer_head_count <= 0 || indexer_key_length <= 0 || indexer_top_k <= 0 || rotary_dim > indexer_key_length) {
        throw std::invalid_argument("Qwen4ExpConfig: QSA compress_ratio > 0 requires valid indexer dimensions");
      }
      (void)checked_mul_pos_i32(indexer_head_count, indexer_key_length, "indexer_head_count * indexer_key_length");
    }
  }

  is_ple_layer.assign(static_cast<std::size_t>(num_hidden_layers), 0);
  if (!ple_layers.empty()) {
    for (int il : ple_layers) {
      if (il < 0 || il >= num_hidden_layers) {
        throw std::invalid_argument("Qwen4ExpConfig: ple_layers entry out of range");
      }
      is_ple_layer[static_cast<std::size_t>(il)] = 1;
    }
    if (ple_ngram_size < 2 || ple_ngram_size > 8 || ple_heads_per_ngram <= 0 || ple_conv_kernel < 1 ||
        ple_head_dim <= 0) {
      throw std::invalid_argument("Qwen4ExpConfig: invalid PLE hyperparameters");
    }
    const std::int64_t n_heads_64 =
        static_cast<std::int64_t>(ple_ngram_size - 1) * static_cast<std::int64_t>(ple_heads_per_ngram);
    if (n_heads_64 <= 0 || n_heads_64 > 64) {
      throw std::invalid_argument("Qwen4ExpConfig: ple_n_heads out of range [1, 64]");
    }
    const std::int64_t conv_hist_64 =
        (ple_conv_kernel > 1)
            ? static_cast<std::int64_t>(ple_conv_kernel - 1) * static_cast<std::int64_t>(ple_ngram_size)
            : 0;
    if (conv_hist_64 < 0 || conv_hist_64 > std::numeric_limits<int>::max()) {
      throw std::invalid_argument("Qwen4ExpConfig: integer overflow in ple_conv_history_cols");
    }
    if (conv_hist_64 > 0) {
      (void)checked_mul_pos_i32(static_cast<int>(conv_hist_64), static_cast<int>(hc_dim_val),
                                "ple_conv_history_cols * hc_dim");
    }
    const int n_heads = ple_n_heads();
    if (n_heads != static_cast<int>(n_heads_64)) {
      throw std::invalid_argument("Qwen4ExpConfig: ple_n_heads mismatch");
    }
    if (checked_mul_pos_i32(n_heads, ple_head_dim, "ple_n_heads * ple_head_dim") != hidden_size) {
      throw std::invalid_argument("Qwen4ExpConfig: ple_n_heads * ple_head_dim must equal hidden_size");
    }
    if (ple_layer_multipliers.size() < static_cast<std::size_t>(ple_ngram_size)) {
      throw std::invalid_argument("Qwen4ExpConfig: ple_layer_multipliers must have at least ple_ngram_size entries");
    }
    if (ple_head_offsets.size() != static_cast<std::size_t>(n_heads) ||
        ple_head_vocab_sizes.size() != static_cast<std::size_t>(n_heads)) {
      throw std::invalid_argument("Qwen4ExpConfig: ple_head_offsets and ple_head_vocab_sizes must equal ple_n_heads");
    }
    for (int h = 0; h < n_heads; ++h) {
      const std::uint64_t off = ple_head_offsets[static_cast<std::size_t>(h)];
      const std::uint64_t voc = ple_head_vocab_sizes[static_cast<std::size_t>(h)];
      if (voc == 0) {
        throw std::invalid_argument("Qwen4ExpConfig: ple_head_vocab_sizes entry cannot be 0");
      }
      if (off > std::numeric_limits<std::uint64_t>::max() - voc) {
        throw std::invalid_argument("Qwen4ExpConfig: integer overflow in PLE head vocab range");
      }
      const std::uint64_t last_row = off + (voc - 1u);
      if (last_row > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Qwen4ExpConfig: PLE inclusive last row exceeds INT32_MAX");
      }
    }
  } else if (ple_ngram_size != 0 || ple_heads_per_ngram != 0 || ple_conv_kernel != 0 || ple_head_dim != 0 ||
             !ple_layer_multipliers.empty() || !ple_head_offsets.empty() || !ple_head_vocab_sizes.empty()) {
    throw std::invalid_argument("Qwen4ExpConfig: PLE hyperparameters set while ple_layers is empty");
  }
}

std::string Qwen4ExpConfig::canonical_fingerprint() const {
  std::ostringstream os;
  os << "arch=" << architecture << ";V=" << vocab_size << ";H=" << hidden_size << ";L=" << num_hidden_layers
     << ";ctx=" << max_position_embeddings << ";hc=" << hc_mult << "x" << hc_low_rank
     << ";attn=" << num_attention_heads << "/" << num_key_value_heads << "x" << head_dim << ":rot=" << rotary_dim
     << ";idx=" << indexer_head_count << "x" << indexer_key_length << "@" << indexer_top_k
     << ";gdn=" << ssm_group_count << "/" << ssm_time_step_rank << "x" << ssm_state_size << ":k=" << ssm_conv_kernel
     << ";moe=" << expert_count << "x" << expert_used_count << ":" << expert_ffn_length << "+"
     << shared_expert_ffn_length << ";ple=" << ple_layers.size() << ":" << ple_ngram_size << "x" << ple_heads_per_ngram
     << "x" << ple_head_dim;
  if (gdn_repeat_interleave) {
    os << ";gdn_ri=1";
  }
  if (qsa_exact_tail_only) {
    os << ";qsa_tail=1";
  }
  if (has_loop_window() || loop_passes != 1) {
    os << ";loop=" << loop_start_layer << ".." << loop_end_layer << "x" << loop_passes;
  }
  return os.str();
}

Qwen4ExpConfig Qwen4ExpConfig::qwen4_35b_a3b_profile() {
  Qwen4ExpConfig c;
  c.architecture = "qwen4exp";
  c.model_name = "Qwen4-35B-A3B-FP8";
  c.vocab_size = 248320;
  c.hidden_size = 2048;
  c.num_hidden_layers = 40;
  c.max_position_embeddings = 1048576;
  c.rms_norm_eps = 1e-6f;

  c.hc_mult = 4;
  c.hc_low_rank = 256;

  c.full_attention_interval = 4;
  c.num_attention_heads = 16;
  c.num_key_value_heads = 2;
  c.head_dim = 256;
  c.rope_theta = 10000000.0f;
  c.rotary_dim = 64;
  c.rope_sections = {11, 11, 10, 0};

  c.indexer_head_count = 4;
  c.indexer_key_length = 128;
  c.indexer_top_k = 2048;
  c.compress_ratios.assign(40, 0);
  c.layer_types.resize(40, Qwen4ExpLayerKind::LinearAttention);
  for (int i = 0; i < 40; ++i) {
    if ((i + 1) % 4 == 0) {
      c.layer_types[static_cast<std::size_t>(i)] = Qwen4ExpLayerKind::FullAttention;
      c.compress_ratios[static_cast<std::size_t>(i)] = 4;
    }
  }

  c.ssm_conv_kernel = 4;
  c.ssm_state_size = 128;
  c.ssm_group_count = 16;
  c.ssm_time_step_rank = 32;
  c.ssm_inner_size = 4096;
  c.gdn_repeat_interleave = true;
  c.qsa_exact_tail_only = true;

  c.expert_count = 256;
  c.expert_used_count = 8;
  c.expert_ffn_length = 512;
  c.shared_expert_ffn_length = 512;
  c.expert_weights_scale = 1.0f;

  // HF ple_layer_ids=[2] is 1-indexed -> 0-indexed layer 1.
  c.ple_layers = {1};
  c.ple_ngram_size = 3;
  c.ple_heads_per_ngram = 8;
  c.ple_conv_kernel = 4;
  c.ple_head_dim = 128;
  c.ple_eos_token_id = 248044;
  c.ple_image_token_id = 248056;

  // Deterministic splitmix64 multipliers and prime head vocabularies matching Qwen4MoeTextNGramEmbedding.
  auto splitmix64 = [](std::uint64_t v) noexcept -> std::uint64_t {
    v += 0x9E3779B97F4A7C15ull;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31);
  };
  constexpr std::uint64_t kMaxLong = (1ull << 63) - 1ull;
  const std::uint64_t mult_max = kMaxLong / static_cast<std::uint64_t>(c.vocab_size);
  const std::uint64_t half_bound = std::max<std::uint64_t>(1ull, mult_max / 2ull);
  constexpr std::uint64_t kDefaultSeed = 1234ull;
  c.ple_layer_multipliers.resize(static_cast<std::size_t>(c.ple_ngram_size));
  for (int idx = 0; idx < c.ple_ngram_size; ++idx) {
    const std::uint64_t val = kDefaultSeed + 0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(idx + 1);
    c.ple_layer_multipliers[static_cast<std::size_t>(idx)] = 2ull * (splitmix64(val) % half_bound) + 1ull;
  }
  auto is_prime = [](std::uint64_t n) noexcept -> bool {
    if (n < 2ull) return false;
    if ((n & 1ull) == 0ull) return n == 2ull;
    for (std::uint64_t d = 3ull; d * d <= n; d += 2ull) {
      if ((n % d) == 0ull) return false;
    }
    return true;
  };
  const int n_ple_heads = c.ple_n_heads();
  c.ple_head_vocab_sizes.reserve(static_cast<std::size_t>(n_ple_heads));
  c.ple_head_offsets.reserve(static_cast<std::size_t>(n_ple_heads));
  std::uint64_t cur_prime = 10000000ull - 1ull;
  std::uint64_t cur_offset = 0ull;
  for (int h = 0; h < n_ple_heads; ++h) {
    ++cur_prime;
    while (!is_prime(cur_prime)) ++cur_prime;
    c.ple_head_vocab_sizes.push_back(cur_prime);
    c.ple_head_offsets.push_back(cur_offset);
    cur_offset += cur_prime;
  }

  c.finalize_and_validate();
  return c;
}

std::vector<Qwen4ExpVisitStep> Qwen4ExpConfig::visit_schedule() const {
  std::vector<Qwen4ExpVisitStep> out;
  if (num_hidden_layers <= 0) return out;
  out.reserve(static_cast<std::size_t>(total_visits()));
  int v = 0;
  if (!has_loop_window()) {
    for (int il = 0; il < num_hidden_layers; ++il) {
      out.push_back(Qwen4ExpVisitStep{v++, il, 0, Qwen4ExpLoopZone::Prologue});
    }
    return out;
  }
  for (int il = 0; il < loop_start_layer; ++il) {
    out.push_back(Qwen4ExpVisitStep{v++, il, 0, Qwen4ExpLoopZone::Prologue});
  }
  for (int pass = 0; pass < loop_passes; ++pass) {
    for (int il = loop_start_layer; il < loop_end_layer; ++il) {
      out.push_back(Qwen4ExpVisitStep{v++, il, pass, Qwen4ExpLoopZone::LoopBody});
    }
  }
  for (int il = loop_end_layer; il < num_hidden_layers; ++il) {
    out.push_back(Qwen4ExpVisitStep{v++, il, 0, Qwen4ExpLoopZone::Epilogue});
  }
  return out;
}

std::uint64_t qwen4exp_visit_kv_state_bytes(const Qwen4ExpConfig& c, const Qwen4ExpVisitStep& vs, int max_ctx,
                                            bool kv_bf16, bool kv_q4, bool use_qsa_pooled_cache) noexcept {
  const int il = vs.layer;
  std::uint64_t bytes = 0;
  if (vs.pass == 0 && c.is_ple(il)) {
    bytes += static_cast<std::uint64_t>(c.ple_conv_history_cols()) * static_cast<std::uint64_t>(c.hc_dim()) *
             sizeof(float);
  }
  if (c.is_linear(il)) {
    bytes += static_cast<std::uint64_t>(c.ssm_conv_kernel) * static_cast<std::uint64_t>(c.gdn_conv_dim()) *
             sizeof(float);
    bytes += static_cast<std::uint64_t>(c.ssm_time_step_rank) * static_cast<std::uint64_t>(c.ssm_state_size) *
             static_cast<std::uint64_t>(c.ssm_state_size) * sizeof(float);
  } else {
    const std::uint64_t elem_b = kv_bf16 ? 2ull : 4ull;
    const bool kv_q4_eff = kv_q4 && (c.head_dim == 256);
    const std::uint64_t kv_row_b =
        kv_q4_eff ? (static_cast<std::uint64_t>(c.num_key_value_heads) *
                     (static_cast<std::uint64_t>(c.head_dim) / 32ull) * 18ull)
                  : (static_cast<std::uint64_t>(c.full_kv_out_dim()) * elem_b);
    const std::uint64_t kvb = static_cast<std::uint64_t>(max_ctx) * kv_row_b;
    bytes += 2ull * kvb;
    if (c.has_qsa(il)) {
      bytes += static_cast<std::uint64_t>(max_ctx) * static_cast<std::uint64_t>(c.indexer_key_length) * elem_b;
      if (use_qsa_pooled_cache && static_cast<std::size_t>(il) < c.compress_ratios.size()) {
        const int cr = c.compress_ratios[static_cast<std::size_t>(il)];
        if (cr > 0) {
          const std::uint64_t max_blks = static_cast<std::uint64_t>(std::max(1, max_ctx / cr));
          bytes += max_blks * static_cast<std::uint64_t>(c.indexer_key_length) * sizeof(float);
        }
      }
    }
  }
  return bytes;
}

std::uint64_t qwen4exp_layer_kv_state_bytes(const Qwen4ExpConfig& c, int il, int max_ctx, bool kv_bf16, bool kv_q4,
                                            bool use_qsa_pooled_cache) noexcept {
  return qwen4exp_visit_kv_state_bytes(c, Qwen4ExpVisitStep{il, il, 0, Qwen4ExpLoopZone::Prologue}, max_ctx, kv_bf16,
                                       kv_q4, use_qsa_pooled_cache);
}

Qwen4ExpPpStagePlan plan_qwen4exp_pp_stages(std::span<const std::uint64_t> layer_cost, std::uint64_t embed_cost,
                                            std::uint64_t head_cost, std::uint64_t fixed_stage_overhead,
                                            std::span<const std::uint64_t> stage_free_bytes,
                                            int explicit_split_layer) {
  const int n_layers = static_cast<int>(layer_cost.size());
  const int n_stages = static_cast<int>(stage_free_bytes.size());
  if (n_layers <= 0) {
    throw std::invalid_argument("plan_qwen4exp_pp_stages: layer_cost must be non-empty");
  }
  if (n_stages <= 0 || n_stages > n_layers) {
    throw std::invalid_argument("plan_qwen4exp_pp_stages: n_stages (" + std::to_string(n_stages) +
                                ") must be in [1, n_layers=" + std::to_string(n_layers) + "]");
  }

  std::vector<std::uint64_t> pref(static_cast<std::size_t>(n_layers) + 1u, 0ull);
  for (int i = 0; i < n_layers; ++i) {
    pref[static_cast<std::size_t>(i + 1)] = pref[static_cast<std::size_t>(i)] + layer_cost[static_cast<std::size_t>(i)];
  }

  auto stage_used = [&](int st, int a, int b) noexcept -> std::uint64_t {
    std::uint64_t u = (pref[static_cast<std::size_t>(b)] - pref[static_cast<std::size_t>(a)]) + fixed_stage_overhead;
    if (st == 0) u += embed_cost;
    if (st == n_stages - 1) u += head_cost;
    return u;
  };
  auto stage_hr = [&](int st, int a, int b) noexcept -> std::int64_t {
    const std::uint64_t free_b = stage_free_bytes[static_cast<std::size_t>(st)];
    const std::uint64_t used_b = stage_used(st, a, b);
    return (free_b >= used_b) ? static_cast<std::int64_t>(free_b - used_b)
                              : -static_cast<std::int64_t>(used_b - free_b);
  };

  std::vector<int> bounds(static_cast<std::size_t>(n_stages) + 1u, 0);
  bounds[0] = 0;
  bounds[static_cast<std::size_t>(n_stages)] = n_layers;

  if (n_stages == 1) {
    // Single stage covers [0, n_layers).
  } else if (n_stages == 2 && explicit_split_layer > 0) {
    if (explicit_split_layer >= n_layers) {
      throw std::invalid_argument("plan_qwen4exp_pp_stages: split_layer=" + std::to_string(explicit_split_layer) +
                                  " must be in [1, " + std::to_string(n_layers - 1) + "]");
    }
    bounds[1] = explicit_split_layer;
  } else {
    // Exact minimax-headroom DP over contiguous non-empty partitions (every stage gets >= 1 layer).
    // Tie-breaker: prefer higher secondary worst headroom / tighter balance across stages.
    constexpr std::int64_t kNegInf = std::numeric_limits<std::int64_t>::min() / 4;
    const std::size_t stride = static_cast<std::size_t>(n_layers + 1);
    std::vector<std::int64_t> dp_min(static_cast<std::size_t>(n_stages) * stride, kNegInf);
    std::vector<double> dp_tie(static_cast<std::size_t>(n_stages) * stride, -std::numeric_limits<double>::infinity());
    std::vector<int> parent(static_cast<std::size_t>(n_stages) * stride, -1);

    auto idx = [&](int st, int end) noexcept -> std::size_t {
      return static_cast<std::size_t>(st) * stride + static_cast<std::size_t>(end);
    };

    const int max_end_0 = n_layers - (n_stages - 1);
    for (int end = 1; end <= max_end_0; ++end) {
      const std::int64_t h = stage_hr(0, 0, end);
      const double h_gb = static_cast<double>(h) * 1e-9;
      dp_min[idx(0, end)] = h;
      dp_tie[idx(0, end)] = -(h_gb * h_gb);
      parent[idx(0, end)] = 0;
    }

    for (int st = 1; st < n_stages; ++st) {
      const int end_lo = (st == n_stages - 1) ? n_layers : (st + 1);
      const int end_hi = n_layers - (n_stages - 1 - st);
      for (int end = end_lo; end <= end_hi; ++end) {
        std::int64_t best_min = kNegInf;
        double best_tie = -std::numeric_limits<double>::infinity();
        int best_mid = -1;
        for (int mid = st; mid < end; ++mid) {
          const std::int64_t prev_min = dp_min[idx(st - 1, mid)];
          if (prev_min == kNegInf) continue;
          const std::int64_t h = stage_hr(st, mid, end);
          const double h_gb = static_cast<double>(h) * 1e-9;
          const std::int64_t cand_min = (prev_min < h) ? prev_min : h;
          const double cand_tie = dp_tie[idx(st - 1, mid)] - (h_gb * h_gb);
          if (cand_min > best_min || (cand_min == best_min && cand_tie > best_tie)) {
            best_min = cand_min;
            best_tie = cand_tie;
            best_mid = mid;
          }
        }
        dp_min[idx(st, end)] = best_min;
        dp_tie[idx(st, end)] = best_tie;
        parent[idx(st, end)] = best_mid;
      }
    }

    int cur_end = n_layers;
    for (int st = n_stages - 1; st >= 1; --st) {
      const int cut = parent[idx(st, cur_end)];
      if (cut <= 0 || cut >= cur_end) {
        throw std::logic_error("plan_qwen4exp_pp_stages: failed to reconstruct valid DP partition");
      }
      bounds[static_cast<std::size_t>(st)] = cut;
      cur_end = cut;
    }
  }

  Qwen4ExpPpStagePlan plan;
  plan.layer_stage.assign(static_cast<std::size_t>(n_layers), 0);
  plan.stage_layer_counts.assign(static_cast<std::size_t>(n_stages), 0);
  plan.stage_bytes.assign(static_cast<std::size_t>(n_stages), 0ull);
  plan.stage_headroom.assign(static_cast<std::size_t>(n_stages), 0);
  plan.min_headroom_bytes = std::numeric_limits<std::int64_t>::max();
  for (int st = 0; st < n_stages; ++st) {
    const int a = bounds[static_cast<std::size_t>(st)];
    const int b = bounds[static_cast<std::size_t>(st + 1)];
    for (int il = a; il < b; ++il) {
      plan.layer_stage[static_cast<std::size_t>(il)] = st;
    }
    plan.stage_layer_counts[static_cast<std::size_t>(st)] = b - a;
    plan.stage_bytes[static_cast<std::size_t>(st)] = stage_used(st, a, b);
    const std::int64_t hr = stage_hr(st, a, b);
    plan.stage_headroom[static_cast<std::size_t>(st)] = hr;
    if (hr < plan.min_headroom_bytes) plan.min_headroom_bytes = hr;
  }
  plan.split_layer = (n_stages >= 2) ? bounds[1] : 0;
  return plan;
}

std::vector<int> parse_pp_vram_caps_mb_csv(const std::string& csv, const char* flag_name) {
  const std::string tag = flag_name ? std::string(flag_name) : std::string("--pp-vram-cap-mb");
  if (csv.empty()) {
    throw std::invalid_argument(tag + " must not be empty");
  }
  std::vector<int> out;
  std::size_t pos = 0;
  while (true) {
    const std::size_t comma = csv.find(',', pos);
    const std::string tok = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
    if (tok.empty()) {
      throw std::invalid_argument(tag + " contains an empty entry in '" + csv + "'");
    }
    std::size_t idx = 0;
    long long v = 0;
    try {
      v = std::stoll(tok, &idx, 10);
    } catch (...) {
      throw std::invalid_argument(tag + " invalid integer entry '" + tok + "'");
    }
    if (idx != tok.size() || v <= 0 || v > std::numeric_limits<int>::max()) {
      throw std::invalid_argument(tag + " entry '" + tok + "' must be a positive MiB integer");
    }
    out.push_back(static_cast<int>(v));
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return out;
}

std::size_t qwen4exp_prefetch_extents(std::span<const Qwen4ExpPrefetchExtent> extents) noexcept {
#if defined(__linux__)
  if (extents.empty()) return 0;
  try {
  std::vector<Qwen4ExpPrefetchExtent> sorted;
  sorted.reserve(extents.size());
  for (const auto& e : extents) {
    if (e.fd >= 0 && e.length > 0) sorted.push_back(e);
  }
  if (sorted.empty()) return 0;
  std::sort(sorted.begin(), sorted.end(), [](const Qwen4ExpPrefetchExtent& a, const Qwen4ExpPrefetchExtent& b) {
    if (a.fd != b.fd) return a.fd < b.fd;
    return a.offset < b.offset;
  });

  constexpr std::uint64_t kPageMask = 4096ull - 1ull;
  std::size_t issued = 0;
  int cur_fd = -1;
  std::uint64_t cur_begin = 0;
  std::uint64_t cur_end = 0;

  auto flush = [&]() noexcept {
    constexpr std::uint64_t kMaxOffT = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
    if (cur_fd >= 0 && cur_end > cur_begin && cur_begin <= kMaxOffT && (cur_end - cur_begin) <= kMaxOffT) {
      (void)::posix_fadvise(cur_fd, static_cast<off_t>(cur_begin), static_cast<off_t>(cur_end - cur_begin),
                            POSIX_FADV_WILLNEED);
      ++issued;
    }
    cur_fd = -1;
    cur_begin = 0;
    cur_end = 0;
  };

  for (const auto& e : sorted) {
    const std::uint64_t p_begin = e.offset & ~kPageMask;
    const std::uint64_t raw_end =
        (e.offset <= std::numeric_limits<std::uint64_t>::max() - e.length)
            ? (e.offset + e.length)
            : std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t p_end =
        (raw_end <= std::numeric_limits<std::uint64_t>::max() - kPageMask)
            ? ((raw_end + kPageMask) & ~kPageMask)
            : raw_end;
    if (e.fd == cur_fd && p_begin <= cur_end) {
      cur_end = std::max(cur_end, p_end);
    } else {
      flush();
      cur_fd = e.fd;
      cur_begin = p_begin;
      cur_end = p_end;
    }
  }
  flush();
  return issued;
  } catch (...) {
    return 0;
  }
#else
  (void)extents;
  return 0;
#endif
}

Qwen4ExpPleCacheGeometry compute_ple_cache_geometry(int ple_head_dim, std::uint64_t requested_bytes) noexcept {
  Qwen4ExpPleCacheGeometry g;
  if (ple_head_dim <= 0) return g;
  constexpr std::size_t kWays = 4u;
  constexpr std::size_t kDefaultSets = std::size_t(1) << 17;  // 524,288 slots (~320 MiB at ple_head_dim=160)
  const std::uint64_t row_data_bytes = static_cast<std::uint64_t>(ple_head_dim) * sizeof(float);
  const std::uint64_t bytes_per_set =
      static_cast<std::uint64_t>(kWays) * (row_data_bytes + sizeof(std::uint64_t)) + sizeof(std::uint8_t);
  std::size_t sets = kDefaultSets;
  if (requested_bytes > 0) {
    const std::uint64_t fit = requested_bytes / bytes_per_set;
    const std::uint64_t capped = std::max<std::uint64_t>(
        1ull, std::min<std::uint64_t>(fit, static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / kWays)));
    sets = static_cast<std::size_t>(capped);
  }
  g.ways = kWays;
  g.num_sets = sets;
  g.num_slots = sets * kWays;
  g.alloc_bytes = static_cast<std::uint64_t>(sets) * bytes_per_set;
  return g;
}

std::size_t qwen4exp_ple_cache_set(std::uint64_t row_idx, std::size_t num_sets) noexcept {
  if (num_sets <= 1u) return 0u;
  std::uint64_t x = row_idx;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  if ((num_sets & (num_sets - 1u)) == 0u) {
    return static_cast<std::size_t>(x) & (num_sets - 1u);
  }
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
#if defined(__SIZEOF_INT128__)
  __extension__ using u128 = unsigned __int128;
  return static_cast<std::size_t>((static_cast<u128>(x) * static_cast<u128>(num_sets)) >> 64);
#else
  const std::uint64_t a_lo = x & 0xffffffffull;
  const std::uint64_t a_hi = x >> 32;
  const std::uint64_t b_lo = static_cast<std::uint64_t>(num_sets) & 0xffffffffull;
  const std::uint64_t b_hi = static_cast<std::uint64_t>(num_sets) >> 32;
  const std::uint64_t p0 = a_lo * b_lo;
  const std::uint64_t p1 = a_lo * b_hi;
  const std::uint64_t p2 = a_hi * b_lo;
  const std::uint64_t p3 = a_hi * b_hi;
  const std::uint64_t carry = ((p0 >> 32) + (p1 & 0xffffffffull) + (p2 & 0xffffffffull)) >> 32;
  return static_cast<std::size_t>(p3 + (p1 >> 32) + (p2 >> 32) + carry);
#endif
}

}  // namespace ingine::backends::qwen4exp
