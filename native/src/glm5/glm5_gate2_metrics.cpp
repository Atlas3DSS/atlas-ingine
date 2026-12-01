#include "glm5/glm5_gate2_metrics.h"

#include "glm5/glm5_expert_profile.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace ingine::glm5 {
namespace {

constexpr std::uint64_t kAlignBytes = 256;

std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t a) noexcept {
  return ((v + a - 1) / a) * a;
}

bool is_lower_64_hex(std::string_view s) noexcept {
  if (s.size() != 64) return false;
  for (unsigned char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

std::filesystem::path resolve_safe_rel_path(const std::filesystem::path& base_dir, std::string_view rel_str) {
  if (rel_str.empty()) {
    throw std::invalid_argument("Phase 2 reference manifest contains empty file path");
  }
  const std::filesystem::path rel(rel_str);
  if (rel.is_absolute()) {
    throw std::invalid_argument("Phase 2 reference manifest forbids absolute path: " + std::string(rel_str));
  }
  for (const auto& part : rel) {
    if (part == "..") {
      throw std::invalid_argument("Phase 2 reference manifest forbids '..' traversal: " + std::string(rel_str));
    }
  }
  const std::filesystem::path full = base_dir / rel;
  if (!std::filesystem::is_regular_file(full)) {
    throw std::runtime_error("missing Phase 2 reference artifact: " + full.string());
  }
  return full;
}

std::size_t elem_bytes_for_kv(Glm5KvFormat fmt) {
  switch (fmt) {
    case Glm5KvFormat::BF16:
    case Glm5KvFormat::FP16: return 2;
    case Glm5KvFormat::FP8_E4M3: return 1;
    default: throw std::invalid_argument("unsupported Glm5KvFormat in VRAM preflight");
  }
}

std::size_t elem_bytes_for_idx(Glm5IndexerFormat fmt) {
  switch (fmt) {
    case Glm5IndexerFormat::BF16:
    case Glm5IndexerFormat::FP16: return 2;
    case Glm5IndexerFormat::FP8_E4M3: return 1;
    case Glm5IndexerFormat::FP32: return 4;
    default: throw std::invalid_argument("unsupported Glm5IndexerFormat in VRAM preflight");
  }
}

}  // namespace

std::map<std::string, std::array<std::uint8_t, 32>> Glm5Phase2PinProfile::digest_map() const {
  std::map<std::string, std::array<std::uint8_t, 32>> out;
  for (const auto& s : shards) {
    if (!out.emplace(s.filename, s.sha256).second) {
      throw std::invalid_argument("Glm5Phase2PinProfile: duplicate filename " + s.filename);
    }
  }
  return out;
}

std::array<std::uint8_t, 32> Glm5Phase2PinProfile::expected_manifest_sha256() const {
  if (shards.empty()) {
    throw std::invalid_argument("Glm5Phase2PinProfile::expected_manifest_sha256: shards cannot be empty");
  }
  std::vector<std::uint8_t> buf;
  auto push_u64_le = [&](std::uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
  };
  static constexpr std::string_view kDomain = "INGINE_GLM5_GGUF_MANIFEST_V1\n";
  buf.insert(buf.end(), kDomain.begin(), kDomain.end());
  push_u64_le(static_cast<std::uint64_t>(shards.size()));
  for (std::size_t i = 0; i < shards.size(); ++i) {
    push_u64_le(static_cast<std::uint64_t>(i));
    push_u64_le(static_cast<std::uint64_t>(shards[i].filename.size()));
    buf.insert(buf.end(), shards[i].filename.begin(), shards[i].filename.end());
    push_u64_le(shards[i].byte_size);
    buf.insert(buf.end(), shards[i].sha256.begin(), shards[i].sha256.end());
  }
  return sha256_bytes(buf.data(), buf.size());
}

std::array<std::uint8_t, 32> Glm5Phase2PinProfile::verify_gguf_set(const Glm5GgufSet& set) const {
  if (set.shards().size() != shards.size()) {
    throw std::invalid_argument("Glm5Phase2PinProfile: shard count mismatch against pin '" + profile_name + "'");
  }
  std::map<std::string, std::uint64_t> expected_sizes;
  for (const auto& s : shards) expected_sizes.emplace(s.filename, s.byte_size);
  for (const Glm5GgufFile& f : set.shards()) {
    const std::string fname = f.path().filename().string();
    const auto it = expected_sizes.find(fname);
    if (it == expected_sizes.end()) {
      throw std::invalid_argument("Glm5Phase2PinProfile: unexpected shard filename '" + fname + "'");
    }
    if (f.file_size() != it->second) {
      throw std::invalid_argument("Glm5Phase2PinProfile: file size mismatch on '" + fname + "'");
    }
  }
  return set.verify_digests(digest_map());
}

Glm5QuantParityRecord compute_quant_parity_record(std::uint32_t type_id, std::span<const float> got,
                                                  std::span<const float> want) {
  if (got.size() != want.size()) {
    throw std::invalid_argument("compute_quant_parity_record: span size mismatch");
  }
  Glm5QuantParityRecord rec;
  rec.type_id = type_id;
  rec.type_name = ggml_type_name(type_id);
  rec.num_elems = static_cast<std::uint64_t>(got.size());
  rec.bit_exact = true;
  double sum_sq = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float g = got[i];
    const float w = want[i];
    if (!std::isfinite(g) || !std::isfinite(w)) {
      ++rec.non_finite_count;
      rec.bit_exact = false;
      continue;
    }
    std::uint32_t bg = 0;
    std::uint32_t bw = 0;
    std::memcpy(&bg, &g, 4);
    std::memcpy(&bw, &w, 4);
    if (bg != bw) rec.bit_exact = false;
    const double d = std::fabs(static_cast<double>(g) - static_cast<double>(w));
    if (d > rec.max_abs_diff) rec.max_abs_diff = d;
    sum_sq += d * d;
  }
  if (!got.empty()) {
    rec.rmse = std::sqrt(sum_sq / static_cast<double>(got.size()));
  }
  return rec;
}

void compute_teacher_forced_nll_and_perplexity(std::span<const float> logits_rows,
                                               std::span<const std::int32_t> target_ids, int vocab_size,
                                               double& out_nll, double& out_ppl, std::size_t& out_non_finite) {
  if (vocab_size <= 0) {
    throw std::invalid_argument("compute_teacher_forced_nll_and_perplexity: vocab_size must be positive");
  }
  const std::size_t n_rows = target_ids.size();
  if (logits_rows.size() != n_rows * static_cast<std::size_t>(vocab_size)) {
    throw std::invalid_argument("compute_teacher_forced_nll_and_perplexity: logit buffer size mismatch");
  }
  out_nll = 0.0;
  out_ppl = std::numeric_limits<double>::infinity();
  out_non_finite = 0;
  if (n_rows == 0) return;

  double total_nll = 0.0;
  for (std::size_t r = 0; r < n_rows; ++r) {
    const std::int32_t tgt = target_ids[r];
    if (tgt < 0 || tgt >= vocab_size) {
      throw std::out_of_range("compute_teacher_forced_nll_and_perplexity: target id out of vocab");
    }
    const float* row = logits_rows.data() + r * static_cast<std::size_t>(vocab_size);
    double max_v = -std::numeric_limits<double>::infinity();
    bool row_bad = false;
    for (int v = 0; v < vocab_size; ++v) {
      if (!std::isfinite(row[v])) {
        ++out_non_finite;
        row_bad = true;
      } else if (static_cast<double>(row[v]) > max_v) {
        max_v = static_cast<double>(row[v]);
      }
    }
    if (row_bad || !std::isfinite(max_v)) continue;
    double sum_exp = 0.0;
    for (int v = 0; v < vocab_size; ++v) {
      sum_exp += std::exp(static_cast<double>(row[v]) - max_v);
    }
    const double log_z = max_v + std::log(sum_exp);
    total_nll += (log_z - static_cast<double>(row[tgt]));
  }
  if (out_non_finite == 0) {
    out_nll = total_nll / static_cast<double>(n_rows);
    out_ppl = std::exp(out_nll);
  }
}

double compute_min_logit_row_std(std::span<const float> logits_rows, int n_rows, int vocab_size) {
  if (n_rows <= 0 || vocab_size <= 0) {
    return 0.0;
  }
  if (logits_rows.size() != static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(vocab_size)) {
    throw std::invalid_argument("compute_min_logit_row_std: buffer size mismatch");
  }
  double min_std = std::numeric_limits<double>::infinity();
  for (int r = 0; r < n_rows; ++r) {
    const float* row = logits_rows.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(vocab_size);
    double sum = 0.0;
    for (int v = 0; v < vocab_size; ++v) {
      if (!std::isfinite(row[v])) {
        return 0.0;
      }
      sum += static_cast<double>(row[v]);
    }
    const double mean = sum / static_cast<double>(vocab_size);
    double var_sum = 0.0;
    for (int v = 0; v < vocab_size; ++v) {
      const double d = static_cast<double>(row[v]) - mean;
      var_sum += d * d;
    }
    const double row_std = std::sqrt(var_sum / static_cast<double>(vocab_size));
    if (row_std < min_std) min_std = row_std;
  }
  return std::isfinite(min_std) ? min_std : 0.0;
}

void compute_reference_logit_parity(std::span<const float> got, std::span<const float> ref, int n_rows, int vocab_size,
                                    double& out_median_abs_diff, double& out_min_cosine, double& out_kl_p99,
                                    double& out_top1_agreement) {
  if (n_rows <= 0 || vocab_size <= 0) {
    throw std::invalid_argument("compute_reference_logit_parity: n_rows and vocab_size must be positive");
  }
  const std::size_t total = static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(vocab_size);
  if (got.size() != total || ref.size() != total) {
    throw std::invalid_argument("compute_reference_logit_parity: span size mismatch");
  }
  const Glm5LogitParityMetrics m = compute_logit_parity(got, ref, n_rows, vocab_size);
  out_min_cosine = m.min_cosine;
  out_kl_p99 = m.kl_p99;
  out_top1_agreement = m.top1_agreement;
  if (m.non_finite_count > 0) {
    out_median_abs_diff = std::numeric_limits<double>::quiet_NaN();
    return;
  }
  std::vector<double> diffs(total);
  for (std::size_t i = 0; i < total; ++i) {
    diffs[i] = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
  }
  const std::size_t mid = total / 2;
  std::nth_element(diffs.begin(), diffs.begin() + static_cast<std::ptrdiff_t>(mid), diffs.end());
  if ((total % 2) == 1) {
    out_median_abs_diff = diffs[mid];
  } else {
    const double upper = diffs[mid];
    const double lower = *std::max_element(diffs.begin(), diffs.begin() + static_cast<std::ptrdiff_t>(mid));
    out_median_abs_diff = 0.5 * (lower + upper);
  }
}

Glm5Phase2PinProfile load_phase2_pin_profile(const std::filesystem::path& pin_json_path,
                                             std::string_view profile_name) {
  std::ifstream in(pin_json_path);
  if (!in) {
    throw std::runtime_error("cannot open Phase 2 pin JSON: " + pin_json_path.string());
  }
  nlohmann::json root;
  in >> root;
  if (!root.is_object() || !root.contains("profiles") || !root["profiles"].is_object()) {
    throw std::invalid_argument("malformed Phase 2 pin JSON (missing 'profiles' object)");
  }
  const auto& profiles = root["profiles"];
  const std::string key(profile_name);
  if (!profiles.contains(key) || !profiles[key].is_object()) {
    throw std::invalid_argument("Phase 2 pin JSON missing profile '" + key + "'");
  }
  const auto& pj = profiles[key];
  Glm5Phase2PinProfile prof;
  prof.profile_name = key;
  prof.hf_repo = pj.value("hf_repo", std::string{});
  prof.revision = pj.value("revision", std::string{});
  auto is_40_lower_hex = [](std::string_view s) {
    if (s.size() != 40) return false;
    for (unsigned char c : s) {
      if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
  };
  if (!is_40_lower_hex(prof.revision)) {
    throw std::invalid_argument("Phase 2 pin profile '" + key +
                                "' revision must be an immutable 40-char lowercase hex commit SHA");
  }
  if (!pj.contains("shards") || !pj["shards"].is_array() || pj["shards"].empty()) {
    throw std::invalid_argument("Phase 2 pin profile '" + key + "' lacks non-empty shards array");
  }
  for (const auto& sj : pj["shards"]) {
    Glm5Phase2PinShard sh;
    sh.filename = sj.at("filename").get<std::string>();
    sh.byte_size = sj.at("byte_size").get<std::uint64_t>();
    sh.sha256_hex = sj.at("sha256").get<std::string>();
    sh.sha256 = sha256_from_hex(sh.sha256_hex);
    if (!is_nonzero_sha256(sh.sha256) || sh.byte_size == 0 || sh.filename.empty()) {
      throw std::invalid_argument("Phase 2 pin profile '" + key + "' contains invalid shard entry");
    }
    prof.shards.push_back(std::move(sh));
  }
  return prof;
}

std::uint64_t compute_glm5_scratch_bytes(const Glm5Config& cfg, int T_cap, int pool_cap, int logits_rows_cap) {
  cfg.validate();
  if (T_cap <= 0 || pool_cap <= 0 || logits_rows_cap <= 0) {
    throw std::invalid_argument("compute_glm5_scratch_bytes: T_cap, pool_cap, and logits_rows_cap must be positive");
  }
  int max_ff_exp = 1;
  for (int il = 0; il < cfg.n_layers; ++il) max_ff_exp = std::max(max_ff_exp, cfg.n_ff_exp_of(il));
  const std::uint64_t t_sz = static_cast<std::uint64_t>(T_cap);
  const std::uint64_t pools_sz = static_cast<std::uint64_t>(pool_cap);
  const std::uint64_t logits_sz = static_cast<std::uint64_t>(logits_rows_cap);
  const std::uint64_t H = static_cast<std::uint64_t>(cfg.n_embd);
  const std::uint64_t hc = static_cast<std::uint64_t>(cfg.hc_mult);
  const std::uint64_t d_inner = static_cast<std::uint64_t>(cfg.kda_inner_dim());
  const std::uint64_t max_cells = static_cast<std::uint64_t>((cfg.idx_top_k / cfg.idx_kpool) * cfg.idx_kpool + cfg.idx_kpool);
  const std::uint64_t ff_sh = static_cast<std::uint64_t>(max_ff_exp) * static_cast<std::uint64_t>(std::max(1, cfg.n_expert_shared));
  const std::uint64_t dense_or_sh = std::max<std::uint64_t>(static_cast<std::uint64_t>(cfg.n_ff), ff_sh);
  std::uint64_t scratch = 0;
  scratch += t_sz * sizeof(std::int32_t);
  scratch += t_sz * (3 * hc * H + static_cast<std::uint64_t>(cfg.hc_mix_dim()) + 2 * hc + hc * hc + 3 * H) * sizeof(float);
  // Matches Glm5CudaRunner::ensure_scratch KDA scratch: 10 d_inner buffers (q/k/v proj+conv, g1, kda_o, g2, kda_normed).
  scratch += t_sz * (10 * d_inner + 2 * static_cast<std::uint64_t>(cfg.kda_head_dim) + static_cast<std::uint64_t>(cfg.kda_num_heads)) * sizeof(float);
  scratch += t_sz * (2 * static_cast<std::uint64_t>(cfg.q_lora_rank) +
                     static_cast<std::uint64_t>(cfg.n_head) * cfg.qk_nope_head_dim +
                     2 * static_cast<std::uint64_t>(cfg.kv_lora_rank) +
                     static_cast<std::uint64_t>(cfg.n_head) * cfg.kv_lora_rank +
                     static_cast<std::uint64_t>(cfg.idx_n_head) * cfg.idx_key_dim +
                     3 * static_cast<std::uint64_t>(cfg.idx_key_dim) +
                     static_cast<std::uint64_t>(cfg.idx_n_head) + pools_sz +
                     static_cast<std::uint64_t>(cfg.n_head) * max_cells +
                     static_cast<std::uint64_t>(cfg.n_head) * cfg.v_head_dim) * sizeof(float);
  scratch += t_sz * pools_sz;  // d_pool_used_
  scratch += t_sz * (1 + max_cells) * sizeof(std::int32_t);
  scratch += t_sz * (3 * dense_or_sh + 3 * static_cast<std::uint64_t>(cfg.n_expert) +
                     static_cast<std::uint64_t>(cfg.n_expert_used) * (1 + static_cast<std::uint64_t>(max_ff_exp)) + 2 * H) * sizeof(float);
  scratch += t_sz * static_cast<std::uint64_t>(cfg.n_expert_used) * sizeof(std::int32_t);
  scratch += logits_sz * static_cast<std::uint64_t>(cfg.vocab_size) * sizeof(float);  // d_logits_
  return scratch;
}

Glm5VramPreflightPlan compute_glm5_vram_preflight(
    const Glm5Config& cfg, const Glm5GgufSet& gguf, int max_ctx, int prefill_chunk, Glm5KvFormat kv_fmt,
    Glm5IndexerFormat idx_fmt, std::uint64_t vram_budget_limit_bytes, std::uint64_t warm_ram_budget_bytes,
    std::uint64_t lru_vram_budget_bytes, int min_lru_slots, const std::filesystem::path& expert_profile_path) {
  cfg.validate();
  if (max_ctx <= 0 || max_ctx > cfg.max_position_embeddings) {
    throw std::invalid_argument("compute_glm5_vram_preflight: max_ctx out of bounds");
  }
  if (prefill_chunk <= 0 || prefill_chunk > max_ctx) {
    throw std::invalid_argument("compute_glm5_vram_preflight: prefill_chunk out of bounds");
  }

  Glm5VramPreflightPlan plan;
  plan.vram_budget_limit_bytes = vram_budget_limit_bytes;

  auto f32_bytes = [&](std::string_view name) -> std::uint64_t {
    return gguf.at_tensor(name).numel() * sizeof(float);
  };
  auto weight_bytes = [&](std::string_view name) -> std::uint64_t {
    const Glm5GgufTensor& t = gguf.at_tensor(name);
    if (t.byte_size == 0) {
      throw std::invalid_argument("compute_glm5_vram_preflight: unknown GGML geometry for " + std::string(name));
    }
    return t.byte_size;
  };

  std::uint64_t fixed = weight_bytes("token_embd.weight") + f32_bytes("output_norm.weight") + weight_bytes("output.weight");
  for (int il = 0; il < cfg.n_layers; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    fixed += weight_bytes(p + "hc_attn_fn.weight") + f32_bytes(p + "hc_attn_base.weight") +
             f32_bytes(p + "hc_attn_scale.weight") + f32_bytes(p + "attn_norm.weight");
    if (cfg.is_kda_layer(il)) {
      fixed += weight_bytes(p + "attn_q.weight") + weight_bytes(p + "attn_k.weight") + weight_bytes(p + "attn_v.weight") +
               f32_bytes(p + "ssm_conv1d_q.weight") + f32_bytes(p + "ssm_conv1d_k.weight") +
               f32_bytes(p + "ssm_conv1d_v.weight") + weight_bytes(p + "ssm_f_a.weight") +
               weight_bytes(p + "ssm_f_b.weight") + f32_bytes(p + "ssm_dt.bias") + f32_bytes(p + "ssm_a") +
               weight_bytes(p + "ssm_beta.weight") + weight_bytes(p + "ssm_g_a.weight") +
               weight_bytes(p + "ssm_g_b.weight") + f32_bytes(p + "ssm_norm.weight");
    } else {
      fixed += weight_bytes(p + "attn_q_a.weight") + f32_bytes(p + "attn_q_a_norm.weight") +
               weight_bytes(p + "attn_q_b.weight") + weight_bytes(p + "attn_kv_a_mqa.weight") +
               f32_bytes(p + "attn_kv_a_norm.weight") + weight_bytes(p + "attn_k_b.weight") +
               weight_bytes(p + "attn_v_b.weight") + weight_bytes(p + "indexer.attn_q_b.weight") +
               weight_bytes(p + "indexer.attn_k.weight") + f32_bytes(p + "indexer.k_norm.weight") +
               f32_bytes(p + "indexer.k_norm.bias") + weight_bytes(p + "indexer_compressor_gate.weight") +
               f32_bytes(p + "indexer_compressor_ape.weight") + weight_bytes(p + "indexer.proj.weight");
    }
    fixed += weight_bytes(p + "attn_output.weight") + weight_bytes(p + "hc_ffn_fn.weight") +
             f32_bytes(p + "hc_ffn_base.weight") + f32_bytes(p + "hc_ffn_scale.weight") +
             f32_bytes(p + "ffn_norm.weight");
    if (cfg.is_dense_ffn_layer(il)) {
      fixed += weight_bytes(p + "ffn_gate.weight") + weight_bytes(p + "ffn_up.weight") + weight_bytes(p + "ffn_down.weight");
    } else {
      fixed += weight_bytes(p + "ffn_gate_inp.weight") + f32_bytes(p + "exp_probs_b.bias") +
               weight_bytes(p + "ffn_gate_shexp.weight") + weight_bytes(p + "ffn_up_shexp.weight") +
               weight_bytes(p + "ffn_down_shexp.weight");
    }
  }
  plan.fixed_non_expert_bytes = fixed;

  const std::size_t kv_elem = elem_bytes_for_kv(kv_fmt);
  const std::size_t idx_elem = elem_bytes_for_idx(idx_fmt);
  const std::size_t kda_s = static_cast<std::size_t>(cfg.kda_num_heads) * cfg.kda_head_dim * cfg.kda_head_dim * sizeof(float);
  const std::size_t kda_conv = static_cast<std::size_t>(cfg.ssm_d_conv - 1) * cfg.kda_inner_dim() * sizeof(float);
  const std::size_t dsa_ckv = static_cast<std::size_t>(max_ctx) * cfg.kv_lora_rank * kv_elem;
  const std::size_t dsa_idx = static_cast<std::size_t>(max_ctx) * cfg.idx_key_dim * idx_elem;
  const std::size_t n_pools_cap = std::max<std::size_t>(1, static_cast<std::size_t>(max_ctx / cfg.idx_kpool));
  const std::size_t dsa_pool = n_pools_cap * cfg.idx_key_dim * idx_elem;
  plan.session_state_bytes =
      static_cast<std::uint64_t>(cfg.num_kda_layers()) * (kda_s + 3 * kda_conv) +
      static_cast<std::uint64_t>(cfg.num_dsa_layers()) * (dsa_ckv + 2 * dsa_idx + dsa_pool);

  const int pools_cap = std::max(1, max_ctx / cfg.idx_kpool);
  const std::uint64_t t_sz = static_cast<std::uint64_t>(prefill_chunk);
  plan.peak_scratch_bytes = compute_glm5_scratch_bytes(cfg, prefill_chunk, pools_cap, prefill_chunk);

  std::vector<std::uint64_t> layer_bundles(static_cast<std::size_t>(cfg.n_layers), 0);
  std::uint64_t total_routed_experts = 0;
  for (int il = 0; il < cfg.n_layers; ++il) {
    if (cfg.is_dense_ffn_layer(il)) continue;
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t gb = weight_bytes(p + "ffn_gate_exps.weight") / static_cast<std::uint64_t>(cfg.n_expert);
    const std::uint64_t ub = weight_bytes(p + "ffn_up_exps.weight") / static_cast<std::uint64_t>(cfg.n_expert);
    const std::uint64_t db = weight_bytes(p + "ffn_down_exps.weight") / static_cast<std::uint64_t>(cfg.n_expert);
    const std::uint64_t b = align_up_u64(gb, kAlignBytes) + align_up_u64(ub, kAlignBytes) + align_up_u64(db, kAlignBytes);
    layer_bundles[static_cast<std::size_t>(il)] = b;
    plan.max_expert_bundle_bytes = std::max(plan.max_expert_bundle_bytes, b);
    plan.total_routed_expert_bytes += b * static_cast<std::uint64_t>(cfg.n_expert);
    total_routed_experts += static_cast<std::uint64_t>(cfg.n_expert);
  }

  const std::uint64_t per_layer_hot_ptrs = 3ull * static_cast<std::uint64_t>(cfg.n_expert) * sizeof(void*);
  plan.all_hot_ptr_tables_bytes = static_cast<std::uint64_t>(cfg.num_moe_layers()) * per_layer_hot_ptrs;
  plan.slice_ptr_bytes = 3ull * t_sz * static_cast<std::uint64_t>(cfg.n_expert_used) * sizeof(void*);
  const std::uint64_t aligned_slot = align_up_u64(plan.max_expert_bundle_bytes, kAlignBytes);
  const int min_slots = std::max(cfg.n_expert_used, min_lru_slots);
  plan.min_lru_vram_bytes =
      (total_routed_experts > 0) ? (static_cast<std::uint64_t>(min_slots) * aligned_slot + plan.slice_ptr_bytes) : 0;

  const std::uint64_t base_vram = plan.fixed_non_expert_bytes + plan.session_state_bytes + plan.peak_scratch_bytes;
  if (total_routed_experts == 0) {
    plan.planned_total_vram_bytes = base_vram;
    plan.fits_within_budget = (vram_budget_limit_bytes == 0 || base_vram <= vram_budget_limit_bytes);
    plan.failure_reason = plan.fits_within_budget ? "ok_no_moe" : "vram_budget_below_fixed_plus_state_plus_scratch";
    return plan;
  }

  const std::uint64_t all_hot_total = base_vram + plan.total_routed_expert_bytes + plan.all_hot_ptr_tables_bytes;
  if (vram_budget_limit_bytes == 0 || all_hot_total <= vram_budget_limit_bytes) {
    plan.planned_lru_slots = 0;
    plan.planned_lru_vram_bytes = 0;
    plan.planned_hot_vram_bytes = plan.total_routed_expert_bytes;
    plan.planned_hot_experts = total_routed_experts;
    plan.planned_total_vram_bytes = all_hot_total;
    plan.fits_within_budget = true;
    plan.failure_reason = "ok_all_hot";
    return plan;
  }

  // Constrained 3-tier path: must at least fit base_vram + all_hot_ptr_tables worst-case margin? Wait: use exact pointer reservation.
  const std::uint64_t min_constrained_total = base_vram + plan.min_lru_vram_bytes;
  if (min_constrained_total > vram_budget_limit_bytes) {
    plan.planned_total_vram_bytes = min_constrained_total;
    plan.fits_within_budget = false;
    plan.failure_reason = "vram_budget_below_fixed_plus_state_plus_scratch_plus_min_lru";
    return plan;
  }

  const std::uint64_t avail_after_base_and_slice = vram_budget_limit_bytes - base_vram - plan.slice_ptr_bytes;
  const int by_lru_budget =
      (aligned_slot > 0) ? static_cast<int>(std::max<std::uint64_t>(min_slots, lru_vram_budget_bytes / aligned_slot)) : min_slots;
  const int max_lru_fitting =
      (aligned_slot > 0) ? static_cast<int>(avail_after_base_and_slice / aligned_slot) : min_slots;
  const std::uint64_t max_non_hot_cap = std::min<std::uint64_t>(total_routed_experts, 1000000ull);
  plan.planned_lru_slots =
      std::max(min_slots, std::min({by_lru_budget, max_lru_fitting, static_cast<int>(max_non_hot_cap)}));
  plan.planned_lru_vram_bytes = static_cast<std::uint64_t>(plan.planned_lru_slots) * aligned_slot;

  const std::uint64_t hot_raw = avail_after_base_and_slice - plan.planned_lru_vram_bytes;
  // Reserve worst-case per-layer all-HOT pointer tables up front so total never exceeds vram_budget_limit_bytes.
  const std::uint64_t hot_budget =
      (hot_raw > plan.all_hot_ptr_tables_bytes) ? (hot_raw - plan.all_hot_ptr_tables_bytes) : 0;

  std::vector<std::pair<int, int>> order;
  order.reserve(static_cast<std::size_t>(total_routed_experts));
  std::vector<std::uint8_t> seen(static_cast<std::size_t>(cfg.n_layers) * cfg.n_expert, 0);
  auto push_pair = [&](int il, int e) {
    if (il < 0 || il >= cfg.n_layers || cfg.is_dense_ffn_layer(il) || e < 0 || e >= cfg.n_expert) return;
    const std::size_t idx = static_cast<std::size_t>(il) * cfg.n_expert + e;
    if (seen[idx] != 0) return;
    seen[idx] = 1;
    order.emplace_back(il, e);
  };
  if (!expert_profile_path.empty()) {
    const Glm5ExpertProfile prof = read_strp_expert_profile(expert_profile_path, cfg.n_layers, cfg.n_expert);
    for (const auto& [il, e] : prof.ranked_pairs) push_pair(il, e);
  }
  for (int il = 0; il < cfg.n_layers; ++il) {
    if (!cfg.is_dense_ffn_layer(il)) {
      for (int e = 0; e < cfg.n_expert; ++e) push_pair(il, e);
    }
  }

  std::uint64_t hot_used = 0;
  std::uint64_t warm_used = 0;
  std::vector<int> hot_per_layer(static_cast<std::size_t>(cfg.n_layers), 0);
  for (const auto& [il, e] : order) {
    (void)e;
    const std::uint64_t b = layer_bundles[static_cast<std::size_t>(il)];
    if (b <= hot_budget && hot_used <= hot_budget - b) {
      hot_used += b;
      ++plan.planned_hot_experts;
      ++hot_per_layer[static_cast<std::size_t>(il)];
    } else if (b <= warm_ram_budget_bytes && warm_used <= warm_ram_budget_bytes - b) {
      warm_used += b;
      ++plan.planned_warm_experts;
    } else {
      ++plan.planned_cold_experts;
    }
  }
  std::uint64_t actual_all_hot_ptrs = 0;
  for (int il = 0; il < cfg.n_layers; ++il) {
    if (!cfg.is_dense_ffn_layer(il) && hot_per_layer[static_cast<std::size_t>(il)] == cfg.n_expert) {
      actual_all_hot_ptrs += per_layer_hot_ptrs;
    }
  }
  plan.planned_hot_vram_bytes = hot_used;
  const std::uint64_t slice_ptrs_needed =
      (plan.planned_warm_experts + plan.planned_cold_experts > 0) ? plan.slice_ptr_bytes : 0;
  plan.planned_total_vram_bytes =
      base_vram + plan.planned_hot_vram_bytes + plan.planned_lru_vram_bytes + actual_all_hot_ptrs + slice_ptrs_needed;
  plan.fits_within_budget = (plan.planned_total_vram_bytes <= vram_budget_limit_bytes);
  plan.failure_reason = plan.fits_within_budget ? "ok_constrained_3tier" : "planned_total_exceeds_vram_budget";
  return plan;
}

Glm5Phase2ReferenceBundle load_and_verify_phase2_reference_bundle(
    const std::filesystem::path& manifest_path, std::string_view expected_checkpoint_manifest_sha256) {
  std::ifstream in(manifest_path);
  if (!in) {
    throw std::runtime_error("cannot open Phase 2 reference manifest: " + manifest_path.string());
  }
  nlohmann::json j;
  in >> j;
  if (!j.is_object()) {
    throw std::invalid_argument("Phase 2 reference manifest must be a JSON object");
  }
  auto is_40_lower_hex = [](std::string_view s) {
    if (s.size() != 40) return false;
    for (unsigned char c : s) {
      if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
  };
  Glm5Phase2ReferenceBundle b;
  b.runtime_id = j.at("runtime_id").get<std::string>();
  b.oracle_repo = j.value("oracle_repo", std::string{});
  b.oracle_revision = j.value("oracle_revision", std::string{});
  b.checkpoint_manifest_sha256 = j.at("checkpoint_manifest_sha256").get<std::string>();
  b.tokenizer_sha256 = j.value("tokenizer_sha256", std::string{});
  b.chat_template_sha256 = j.value("chat_template_sha256", std::string{});
  b.nl_prompt_text_sha256 = j.value("nl_prompt_text_sha256", std::string{});
  b.prompt_ids_sha256 = j.at("prompt_ids_sha256").get<std::string>();
  b.positions_checked = j.at("positions_checked").get<int>();
  b.reference_logits_sha256 = j.at("reference_logits_sha256").get<std::string>();
  b.reference_routing_sha256 = j.at("reference_routing_sha256").get<std::string>();
  b.moe_routing_probes_checked = j.at("moe_routing_probes_checked").get<int>();
  b.routing_tie_rule = j.value("routing_tie_rule", std::string{});
  b.routing_tie_epsilon = j.value("routing_tie_epsilon", 1e-6);
  b.routing_tie_margin_max = j.value("routing_tie_margin_max", 1e-4);
  b.reference_greedy_tokens_sha256 = j.at("reference_greedy_tokens_sha256").get<std::string>();
  b.greedy_prefix_tokens = j.value("greedy_prefix_tokens", 65);

  if (b.runtime_id.empty()) {
    throw std::invalid_argument("Phase 2 reference manifest requires non-empty runtime_id");
  }
  if (!b.oracle_revision.empty() && !is_40_lower_hex(b.oracle_revision)) {
    throw std::invalid_argument("Phase 2 reference manifest oracle_revision must be 40-char lowercase hex");
  }
  if (!b.tokenizer_sha256.empty() && !is_lower_64_hex(b.tokenizer_sha256)) {
    throw std::invalid_argument("Phase 2 reference manifest tokenizer_sha256 must be 64-char lowercase hex");
  }
  if (!b.chat_template_sha256.empty() && !is_lower_64_hex(b.chat_template_sha256)) {
    throw std::invalid_argument("Phase 2 reference manifest chat_template_sha256 must be 64-char lowercase hex");
  }
  if (!is_lower_64_hex(b.checkpoint_manifest_sha256) ||
      (!expected_checkpoint_manifest_sha256.empty() && b.checkpoint_manifest_sha256 != expected_checkpoint_manifest_sha256)) {
    throw std::invalid_argument("Phase 2 reference manifest checkpoint_manifest_sha256 mismatch");
  }
  if (!is_lower_64_hex(b.prompt_ids_sha256) || !is_lower_64_hex(b.reference_logits_sha256) ||
      !is_lower_64_hex(b.reference_routing_sha256) || !is_lower_64_hex(b.reference_greedy_tokens_sha256)) {
    throw std::invalid_argument("Phase 2 reference manifest contains invalid 64-hex digest");
  }
  if (b.positions_checked <= 0 || b.moe_routing_probes_checked <= 0) {
    throw std::invalid_argument("Phase 2 reference manifest positions_checked and moe_routing_probes_checked must be > 0");
  }
  if (!std::isfinite(b.routing_tie_epsilon) || b.routing_tie_epsilon < 0.0 ||
      !std::isfinite(b.routing_tie_margin_max) || b.routing_tie_margin_max < 0.0) {
    throw std::invalid_argument("Phase 2 reference manifest routing_tie tolerances must be finite and non-negative");
  }

  const std::filesystem::path base_dir = manifest_path.parent_path();
  const auto p_prompt = resolve_safe_rel_path(base_dir, j.at("prompt_ids_file").get<std::string>());
  if (sha256_to_hex(sha256_file(p_prompt)) != b.prompt_ids_sha256) {
    throw std::invalid_argument("Phase 2 reference prompt_ids SHA-256 mismatch");
  }
  b.prompt_ids = read_i32_file_strict(p_prompt);
  if (static_cast<int>(b.prompt_ids.size()) != b.positions_checked + 1) {
    throw std::invalid_argument("Phase 2 reference prompt_ids length must equal positions_checked + 1");
  }

  b.reference_logits_path = resolve_safe_rel_path(base_dir, j.at("reference_logits_file").get<std::string>());
  if (sha256_to_hex(sha256_file(b.reference_logits_path)) != b.reference_logits_sha256) {
    throw std::invalid_argument("Phase 2 reference_logits SHA-256 mismatch");
  }

  b.reference_routing_path = resolve_safe_rel_path(base_dir, j.at("reference_routing_file").get<std::string>());
  if (sha256_to_hex(sha256_file(b.reference_routing_path)) != b.reference_routing_sha256) {
    throw std::invalid_argument("Phase 2 reference_routing SHA-256 mismatch");
  }

  if (j.contains("reference_routing_scores_file") || j.contains("reference_routing_scores_sha256")) {
    b.reference_routing_scores_sha256 = j.at("reference_routing_scores_sha256").get<std::string>();
    if (!is_lower_64_hex(b.reference_routing_scores_sha256)) {
      throw std::invalid_argument("Phase 2 reference_routing_scores_sha256 invalid 64-hex digest");
    }
    b.reference_routing_scores_path =
        resolve_safe_rel_path(base_dir, j.at("reference_routing_scores_file").get<std::string>());
    if (sha256_to_hex(sha256_file(b.reference_routing_scores_path)) != b.reference_routing_scores_sha256) {
      throw std::invalid_argument("Phase 2 reference_routing_scores SHA-256 mismatch");
    }
    b.has_routing_scores = true;
  }

  const auto p_greedy = resolve_safe_rel_path(base_dir, j.at("reference_greedy_tokens_file").get<std::string>());
  if (sha256_to_hex(sha256_file(p_greedy)) != b.reference_greedy_tokens_sha256) {
    throw std::invalid_argument("Phase 2 reference_greedy_tokens SHA-256 mismatch");
  }
  b.reference_greedy_tokens = read_i32_file_strict(p_greedy);
  if (b.reference_greedy_tokens.size() < 64) {
    throw std::invalid_argument("Phase 2 reference_greedy_tokens must contain >= 64 tokens");
  }

  const bool any_tt_field =
      j.contains("tool_thinking_prompt_ids_file") || j.contains("tool_thinking_logits_file") ||
      j.contains("tool_thinking_tokens_file");
  if (any_tt_field) {
    b.tool_thinking_prompt_text_sha256 = j.value("tool_thinking_prompt_text_sha256", std::string{});
    b.tool_thinking_prompt_ids_sha256 = j.at("tool_thinking_prompt_ids_sha256").get<std::string>();
    b.tool_thinking_logits_sha256 = j.at("tool_thinking_logits_sha256").get<std::string>();
    b.tool_thinking_tokens_sha256 = j.at("tool_thinking_tokens_sha256").get<std::string>();
    if (!is_lower_64_hex(b.tool_thinking_prompt_ids_sha256) || !is_lower_64_hex(b.tool_thinking_logits_sha256) ||
        !is_lower_64_hex(b.tool_thinking_tokens_sha256)) {
      throw std::invalid_argument("Phase 2 reference manifest contains invalid tool_thinking 64-hex digest");
    }
    const auto p_tt_prompt = resolve_safe_rel_path(base_dir, j.at("tool_thinking_prompt_ids_file").get<std::string>());
    if (sha256_to_hex(sha256_file(p_tt_prompt)) != b.tool_thinking_prompt_ids_sha256) {
      throw std::invalid_argument("Phase 2 tool_thinking_prompt_ids SHA-256 mismatch");
    }
    b.tool_thinking_prompt_ids = read_i32_file_strict(p_tt_prompt);
    if (b.tool_thinking_prompt_ids.size() < 2) {
      throw std::invalid_argument("Phase 2 tool_thinking_prompt_ids must contain >= 2 tokens");
    }
    if (j.contains("tool_thinking_prefill_ids")) {
      b.tool_thinking_prefill_ids = j.at("tool_thinking_prefill_ids").get<std::vector<std::int32_t>>();
    }
    if (j.contains("tool_thinking_stop_ids")) {
      b.tool_thinking_stop_ids = j.at("tool_thinking_stop_ids").get<std::vector<std::int32_t>>();
    }
    b.tool_thinking_decode_max_tokens = j.value("tool_thinking_decode_max_tokens", 128);
    if (b.tool_thinking_decode_max_tokens <= 0) {
      throw std::invalid_argument("Phase 2 tool_thinking_decode_max_tokens must be positive");
    }
    b.tool_thinking_logits_path = resolve_safe_rel_path(base_dir, j.at("tool_thinking_logits_file").get<std::string>());
    if (sha256_to_hex(sha256_file(b.tool_thinking_logits_path)) != b.tool_thinking_logits_sha256) {
      throw std::invalid_argument("Phase 2 tool_thinking_logits SHA-256 mismatch");
    }
    const auto p_tt_tokens = resolve_safe_rel_path(base_dir, j.at("tool_thinking_tokens_file").get<std::string>());
    if (sha256_to_hex(sha256_file(p_tt_tokens)) != b.tool_thinking_tokens_sha256) {
      throw std::invalid_argument("Phase 2 tool_thinking_tokens SHA-256 mismatch");
    }
    b.tool_thinking_tokens = read_i32_file_strict(p_tt_tokens);
    if (b.tool_thinking_tokens.empty()) {
      throw std::invalid_argument("Phase 2 tool_thinking_tokens cannot be empty");
    }
    b.has_tool_thinking_live = true;
  }
  return b;
}

Glm5MoeRoutingAuditSummary evaluate_moe_routing_with_ties(
    std::span<const std::int32_t> got_topk, std::span<const std::int32_t> ref_topk,
    std::span<const float> got_biased_scores_opt, std::span<const float> ref_biased_scores_opt,
    int probes, int n_moe_layers, int n_expert, int k_used,
    double exact_tie_epsilon, double boundary_margin_max, int dense_lead_layers) {
  if (probes <= 0 || n_moe_layers <= 0 || n_expert <= 0 || k_used <= 0 || k_used > n_expert) {
    throw std::invalid_argument("evaluate_moe_routing_with_ties: invalid dimensions");
  }
  if (!std::isfinite(exact_tie_epsilon) || exact_tie_epsilon < 0.0 ||
      !std::isfinite(boundary_margin_max) || boundary_margin_max < exact_tie_epsilon) {
    throw std::invalid_argument("evaluate_moe_routing_with_ties: invalid tie/margin bounds");
  }
  const std::size_t total_rows_sz = static_cast<std::size_t>(probes) * static_cast<std::size_t>(n_moe_layers);
  const std::size_t expected_topk = total_rows_sz * static_cast<std::size_t>(k_used);
  if (got_topk.size() != expected_topk || ref_topk.size() != expected_topk) {
    throw std::invalid_argument("evaluate_moe_routing_with_ties: topk span size mismatch");
  }
  const bool has_scores = !got_biased_scores_opt.empty() || !ref_biased_scores_opt.empty();
  const std::size_t expected_scores = total_rows_sz * static_cast<std::size_t>(n_expert);
  if (has_scores && (got_biased_scores_opt.size() != expected_scores || ref_biased_scores_opt.size() != expected_scores)) {
    throw std::invalid_argument("evaluate_moe_routing_with_ties: biased_scores span size mismatch");
  }

  Glm5MoeRoutingAuditSummary out;
  out.total_rows = static_cast<int>(total_rows_sz);
  out.first_layer_total_rows = probes;
  out.scores_verified = has_scores;
  out.per_layer_summary.resize(static_cast<std::size_t>(n_moe_layers));
  for (int m = 0; m < n_moe_layers; ++m) {
    auto& ls = out.per_layer_summary[static_cast<std::size_t>(m)];
    ls.moe_layer_idx = m;
    ls.layer_id = dense_lead_layers + m;
    ls.total_rows = probes;
  }
  std::vector<double> layer_score_abs_sum(static_cast<std::size_t>(n_moe_layers), 0.0);
  std::vector<std::uint64_t> layer_score_abs_cnt(static_cast<std::size_t>(n_moe_layers), 0);

  auto maybe_update_by_layer = [](Glm5RoutingFlipDetail& slot, const Glm5RoutingFlipDetail& cand) {
    if (!cand.present) return;
    if (!slot.present || cand.moe_layer_idx < slot.moe_layer_idx ||
        (cand.moe_layer_idx == slot.moe_layer_idx && cand.position < slot.position)) {
      slot = cand;
    }
  };
  auto maybe_update_by_pos = [](Glm5RoutingFlipDetail& slot, const Glm5RoutingFlipDetail& cand) {
    if (!cand.present) return;
    if (!slot.present || cand.position < slot.position ||
        (cand.position == slot.position && cand.moe_layer_idx < slot.moe_layer_idx)) {
      slot = cand;
    }
  };

  for (int p = 0; p < probes; ++p) {
    for (int m = 0; m < n_moe_layers; ++m) {
      const std::size_t row_idx = static_cast<std::size_t>(p) * static_cast<std::size_t>(n_moe_layers) + m;
      const auto g_row = got_topk.subspan(row_idx * static_cast<std::size_t>(k_used), static_cast<std::size_t>(k_used));
      const auto r_row = ref_topk.subspan(row_idx * static_cast<std::size_t>(k_used), static_cast<std::size_t>(k_used));
      auto& lsum = out.per_layer_summary[static_cast<std::size_t>(m)];

      bool sets_equal = false;
      bool ids_valid = true;
      try {
        sets_equal = moe_expert_sets_equal(g_row, r_row, n_expert, k_used);
      } catch (const std::exception&) {
        ids_valid = false;
      }

      bool scores_valid = true;
      std::span<const float> g_sc;
      std::span<const float> r_sc;
      double row_max_diff = 0.0;
      double row_mean_diff = 0.0;
      int row_max_diff_eid = -1;
      float row_max_diff_got = 0.0f;
      float row_max_diff_ref = 0.0f;
      if (has_scores) {
        g_sc = got_biased_scores_opt.subspan(row_idx * static_cast<std::size_t>(n_expert), static_cast<std::size_t>(n_expert));
        r_sc = ref_biased_scores_opt.subspan(row_idx * static_cast<std::size_t>(n_expert), static_cast<std::size_t>(n_expert));
        scores_valid = ids_valid && moe_topk_valid_for_scores(g_row, g_sc, n_expert, k_used) &&
                       moe_topk_valid_for_scores(r_row, r_sc, n_expert, k_used);
        double row_sum = 0.0;
        std::uint64_t row_cnt = 0;
        for (int e = 0; e < n_expert; ++e) {
          const float gs = g_sc[static_cast<std::size_t>(e)];
          const float rs = r_sc[static_cast<std::size_t>(e)];
          if (std::isfinite(gs) && std::isfinite(rs)) {
            const double d = std::fabs(static_cast<double>(gs) - static_cast<double>(rs));
            row_sum += d;
            ++row_cnt;
            if (d > row_max_diff || row_max_diff_eid < 0) {
              row_max_diff = d;
              row_max_diff_eid = e;
              row_max_diff_got = gs;
              row_max_diff_ref = rs;
            }
          }
        }
        if (row_cnt > 0) {
          row_mean_diff = row_sum / static_cast<double>(row_cnt);
          layer_score_abs_sum[static_cast<std::size_t>(m)] += row_sum;
          layer_score_abs_cnt[static_cast<std::size_t>(m)] += row_cnt;
          lsum.max_score_abs_diff = std::max(lsum.max_score_abs_diff, row_max_diff);
        }
      }

      if (ids_valid && scores_valid && sets_equal) {
        ++out.exact_matched_rows;
        ++lsum.exact_rows;
        if (m == 0) {
          ++out.first_layer_exact_rows;
          ++out.first_layer_tie_resolved_rows;
        }
        continue;
      }

      auto make_expert_score = [&](std::int32_t eid) -> Glm5RouterExpertScore {
        Glm5RouterExpertScore es;
        es.expert_id = eid;
        if (has_scores && eid >= 0 && eid < n_expert) {
          es.got_score = g_sc[static_cast<std::size_t>(eid)];
          es.ref_score = r_sc[static_cast<std::size_t>(eid)];
          es.abs_diff = std::fabs(static_cast<double>(es.got_score) - static_cast<double>(es.ref_score));
        }
        return es;
      };

      auto build_flip_detail = [&](std::string cls, const std::vector<std::int32_t>& leaving,
                                   const std::vector<std::int32_t>& entering, double ref_gap, double gpu_gap,
                                   double ex_gap) -> Glm5RoutingFlipDetail {
        Glm5RoutingFlipDetail d;
        d.present = true;
        d.position = p;
        d.moe_layer_idx = m;
        d.layer_id = dense_lead_layers + m;
        d.classification = std::move(cls);
        d.got_topk_ids.assign(g_row.begin(), g_row.end());
        d.ref_topk_ids.assign(r_row.begin(), r_row.end());
        d.ref_boundary_gap = std::isfinite(ref_gap) ? ref_gap : 0.0;
        d.got_boundary_gap = std::isfinite(gpu_gap) ? gpu_gap : 0.0;
        d.exchange_gap = std::isfinite(ex_gap) ? ex_gap : 0.0;
        d.row_max_score_abs_diff = row_max_diff;
        d.row_mean_score_abs_diff = row_mean_diff;
        d.row_max_diff_expert_id = row_max_diff_eid;
        d.row_max_diff_got_score = row_max_diff_got;
        d.row_max_diff_ref_score = row_max_diff_ref;
        for (std::int32_t eid : g_row) d.got_topk_scores.push_back(make_expert_score(eid));
        for (std::int32_t eid : r_row) d.ref_topk_scores.push_back(make_expert_score(eid));
        std::sort(d.got_topk_scores.begin(), d.got_topk_scores.end(),
                  [](const auto& a, const auto& b) { return a.got_score > b.got_score; });
        std::sort(d.ref_topk_scores.begin(), d.ref_topk_scores.end(),
                  [](const auto& a, const auto& b) { return a.ref_score > b.ref_score; });
        for (std::int32_t eid : leaving) d.leaving_ref_experts.push_back(make_expert_score(eid));
        for (std::int32_t eid : entering) d.entering_got_experts.push_back(make_expert_score(eid));
        std::sort(d.leaving_ref_experts.begin(), d.leaving_ref_experts.end(),
                  [](const auto& a, const auto& b) { return a.ref_score > b.ref_score; });
        std::sort(d.entering_got_experts.begin(), d.entering_got_experts.end(),
                  [](const auto& a, const auto& b) { return a.got_score > b.got_score; });
        return d;
      };

      std::vector<std::int32_t> leaving;
      std::vector<std::int32_t> entering;
      if (ids_valid) {
        std::vector<std::int32_t> rs(r_row.begin(), r_row.end());
        std::vector<std::int32_t> gs(g_row.begin(), g_row.end());
        std::sort(rs.begin(), rs.end());
        std::sort(gs.begin(), gs.end());
        std::set_difference(rs.begin(), rs.end(), gs.begin(), gs.end(), std::back_inserter(leaving));
        std::set_difference(gs.begin(), gs.end(), rs.begin(), rs.end(), std::back_inserter(entering));
      }

      double exchange_gap = std::numeric_limits<double>::quiet_NaN();
      double ref_gap = std::numeric_limits<double>::quiet_NaN();
      double gpu_gap = std::numeric_limits<double>::quiet_NaN();
      if (has_scores && ids_valid && scores_valid) {
        if (!leaving.empty() && leaving.size() == entering.size()) {
          double max_leave = -std::numeric_limits<double>::infinity();
          double min_enter = std::numeric_limits<double>::infinity();
          for (std::int32_t id : leaving) max_leave = std::max(max_leave, static_cast<double>(r_sc[static_cast<std::size_t>(id)]));
          for (std::int32_t id : entering) min_enter = std::min(min_enter, static_cast<double>(r_sc[static_cast<std::size_t>(id)]));
          exchange_gap = max_leave - min_enter;
          ref_gap = min_router_boundary_gap(r_sc, n_expert, k_used);
          gpu_gap = min_router_boundary_gap(g_sc, n_expert, k_used);
          if (std::isfinite(exchange_gap) && exchange_gap >= -1e-9 &&
              exchange_gap <= exact_tie_epsilon && std::min(ref_gap, gpu_gap) <= exact_tie_epsilon) {
            ++out.exact_tie_rows;
            ++lsum.exact_tie_rows;
            if (m == 0) ++out.first_layer_tie_resolved_rows;
            maybe_update_by_layer(out.first_any_flip_by_layer,
                                  build_flip_detail("exact_tie", leaving, entering, ref_gap, gpu_gap, exchange_gap));
            continue;
          }
          if (std::isfinite(exchange_gap) && exchange_gap >= -1e-9 &&
              exchange_gap <= boundary_margin_max && std::min(ref_gap, gpu_gap) <= boundary_margin_max) {
            ++out.boundary_flip_rows;
            ++lsum.boundary_flip_rows;
            if (m == 0) ++out.first_layer_tie_resolved_rows;
            maybe_update_by_layer(out.first_any_flip_by_layer,
                                  build_flip_detail("boundary_flip", leaving, entering, ref_gap, gpu_gap, exchange_gap));
            continue;
          }
          if (std::isfinite(exchange_gap)) {
            out.max_unexplained_exchange_gap = std::max(out.max_unexplained_exchange_gap, exchange_gap);
            lsum.max_unexplained_exchange_gap = std::max(lsum.max_unexplained_exchange_gap, exchange_gap);
          }
        }
      }
      ++out.unexplained_flip_rows;
      ++lsum.unexplained_flip_rows;
      const Glm5RoutingFlipDetail fd = build_flip_detail(
          (ids_valid && scores_valid) ? "unexplained_flip" : "invalid_ids_or_scores",
          leaving, entering, ref_gap, gpu_gap, exchange_gap);
      maybe_update_by_layer(out.first_any_flip_by_layer, fd);
      maybe_update_by_layer(out.first_unexplained_flip_by_layer, fd);
      maybe_update_by_pos(out.first_unexplained_flip_by_pos, fd);
    }
  }

  for (int m = 0; m < n_moe_layers; ++m) {
    if (layer_score_abs_cnt[static_cast<std::size_t>(m)] > 0) {
      out.per_layer_summary[static_cast<std::size_t>(m)].mean_score_abs_diff =
          layer_score_abs_sum[static_cast<std::size_t>(m)] /
          static_cast<double>(layer_score_abs_cnt[static_cast<std::size_t>(m)]);
    }
  }

  const double denom = static_cast<double>(out.total_rows);
  out.exact_match_rate = static_cast<double>(out.exact_matched_rows) / denom;
  out.tie_resolved_match_rate =
      static_cast<double>(out.exact_matched_rows + out.exact_tie_rows + out.boundary_flip_rows) / denom;
  out.first_layer_exact_match_rate =
      static_cast<double>(out.first_layer_exact_rows) / static_cast<double>(out.first_layer_total_rows);
  out.first_layer_tie_resolved_match_rate =
      static_cast<double>(out.first_layer_tie_resolved_rows) / static_cast<double>(out.first_layer_total_rows);
  return out;
}

bool evaluate_non_monotonic_logit_drift(std::span<const float> got, std::span<const float> ref,
                                        int n_rows, int vocab_size,
                                        double& out_first_half_mean_abs, double& out_second_half_mean_abs,
                                        double max_ratio) {
  out_first_half_mean_abs = 0.0;
  out_second_half_mean_abs = 0.0;
  if (n_rows < 2 || vocab_size <= 0 || !std::isfinite(max_ratio) || max_ratio <= 0.0) return false;
  const std::size_t total = static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(vocab_size);
  if (got.size() != total || ref.size() != total) return false;

  const int split = n_rows / 2;
  double sum_first = 0.0;
  double sum_second = 0.0;
  for (int r = 0; r < n_rows; ++r) {
    double row_abs = 0.0;
    const std::size_t off = static_cast<std::size_t>(r) * static_cast<std::size_t>(vocab_size);
    for (int v = 0; v < vocab_size; ++v) {
      const float g = got[off + v];
      const float rf = ref[off + v];
      if (!std::isfinite(g) || !std::isfinite(rf)) return false;
      row_abs += std::fabs(static_cast<double>(g) - static_cast<double>(rf));
    }
    const double mean_r = row_abs / static_cast<double>(vocab_size);
    if (r < split) {
      sum_first += mean_r;
    } else {
      sum_second += mean_r;
    }
  }
  out_first_half_mean_abs = sum_first / static_cast<double>(split);
  out_second_half_mean_abs = sum_second / static_cast<double>(n_rows - split);
  return std::isfinite(out_first_half_mean_abs) && std::isfinite(out_second_half_mean_abs) &&
         out_second_half_mean_abs <= std::max(out_first_half_mean_abs * max_ratio, 0.5);
}

bool evaluate_phase2_qualification(Glm5Phase2Report& report, bool require_suite3, double max_quant_abs_diff,
                                   double max_quant_rmse) noexcept {
  report.qualified = false;
  report.diagnostic_passed = false;
  report.missing_qualification_evidence.clear();

  if (!report.gpu_present) {
    report.qualification_reason = "no_gpu";
    return false;
  }
  if (report.stop_signal != 0) {
    report.qualification_reason = "interrupted_by_signal";
    return false;
  }
  if (report.total_failures > 0) {
    report.qualification_reason = "unit_or_suite_check_failures";
    return false;
  }
  if (!report.suite1_quant_parity.ran || report.suite1_quant_parity.skipped || !report.suite1_quant_parity.passed) {
    report.qualification_reason = "suite1_quant_parity_failed_or_incomplete";
    return false;
  }
  if (report.quant_parity.size() != 24) {
    report.qualification_reason = "incomplete_quant_parity_records_expected_24";
    return false;
  }
  constexpr std::array<std::uint32_t, 24> kExpectedTypes = {
      0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 42,
  };
  std::unordered_set<std::uint32_t> seen_types;
  seen_types.reserve(24);
  for (const auto& q : report.quant_parity) {
    if (std::find(kExpectedTypes.begin(), kExpectedTypes.end(), q.type_id) == kExpectedTypes.end() ||
        !seen_types.insert(q.type_id).second) {
      report.qualification_reason = "invalid_or_duplicate_quant_parity_type_id";
      return false;
    }
    if (q.non_finite_count > 0 || !std::isfinite(q.max_abs_diff) || !std::isfinite(q.rmse) ||
        q.max_abs_diff > max_quant_abs_diff || q.rmse > max_quant_rmse) {
      report.qualification_reason = "quant_parity_threshold_exceeded";
      return false;
    }
  }
  if (seen_types.size() != 24) {
    report.qualification_reason = "missing_expected_quant_parity_type_id";
    return false;
  }
  if (!report.suite2_tier_and_park.ran || report.suite2_tier_and_park.skipped || !report.suite2_tier_and_park.passed) {
    report.qualification_reason = "suite2_tier_and_park_failed_or_incomplete";
    return false;
  }
  if (report.budget.forced_multislice_evictions == 0 || report.budget.forced_multislice_reader_waits == 0 ||
      !report.budget.forced_multislice_all_hot_bitwise_equal) {
    report.qualification_reason = "forced_multislice_eviction_ordering_or_parity_failed";
    return false;
  }
  if (report.causal_replay_only) {
    if (!report.reference.tool_thinking_contract_checked || !report.reference.tool_thinking_contract_passed) {
      report.qualification_reason = "tool_thinking_contract_failed";
      return false;
    }
    if (!report.diagnostic_smoke) {
      report.qualification_reason = "causal_replay_only_refuses_release_qualification";
      return false;
    }
    if (!report.suite3_real_model.ran || report.suite3_real_model.skipped || !report.suite3_real_model.passed) {
      report.qualification_reason = "suite3_real_model_failed_or_incomplete";
      return false;
    }
    if (!report.checkpoint_pin_verified || !is_lower_64_hex(report.manifest_sha256)) {
      report.qualification_reason = "unverified_checkpoint_pin";
      return false;
    }
    if (!report.causal_replay_executed) {
      report.qualification_reason = "causal_replay_not_executed";
      return false;
    }
    if (report.skipped_legacy_suite3_checks.empty()) {
      report.qualification_reason = "causal_replay_only_missing_skipped_legacy_suite3_checks";
      return false;
    }
    if (report.budget.constrained_tier_expected) {
      report.qualification_reason = "causal_replay_only_forbids_constrained_tier";
      return false;
    }
    if (report.budget.post_park_freed_bytes != 0 || report.budget.post_park_bitwise_equal ||
        report.budget.post_evict_bitwise_equal || report.budget.post_ckpt_restore_bitwise_equal ||
        report.budget.ckpt_restored_bytes != 0 || report.budget.cache_on_off_greedy_equal ||
        report.budget.cache_on_off_full_logits_bitwise_equal) {
      report.qualification_reason = "causal_replay_only_unexpected_legacy_suite3_state";
      return false;
    }
    if (!report.budget.vram_budget_enforced || !report.budget.vram_preflight_fits ||
        report.budget.vram_budget_limit_bytes == 0 || report.budget.vram_peak_bytes == 0 ||
        report.budget.vram_peak_bytes > report.budget.vram_budget_limit_bytes) {
      report.qualification_reason = "vram_budget_preflight_or_peak_limit_exceeded";
      return false;
    }
    report.missing_qualification_evidence.push_back("causal_replay_only_skipped_legacy_suite3_checks");
    report.missing_qualification_evidence.push_back("external_reference_bundle_and_logits");
    report.missing_qualification_evidence.push_back("matched_top8_moe_routing");
    report.missing_qualification_evidence.push_back("reference_64tok_greedy_divergence");
    report.missing_qualification_evidence.push_back("live_model_tool_thinking_reference_parity");
    report.diagnostic_passed = true;
    report.qualified = false;
    report.qualification_reason = "causal_replay_only_diagnostic_not_for_qualification";
    return false;
  }
  if (!report.budget.post_park_bitwise_equal || !report.budget.post_evict_bitwise_equal ||
      !report.budget.post_ckpt_restore_bitwise_equal || report.budget.ckpt_restored_bytes == 0) {
    report.qualification_reason = "post_park_evict_or_checkpoint_restore_invalid";
    return false;
  }
  if (!report.reference.tool_thinking_contract_checked || !report.reference.tool_thinking_contract_passed) {
    report.qualification_reason = "tool_thinking_contract_failed";
    return false;
  }

  const bool real_suite_active = (require_suite3 || report.suite3_real_model.ran);
  if (real_suite_active) {
    if (!report.suite3_real_model.ran || report.suite3_real_model.skipped || !report.suite3_real_model.passed) {
      report.qualification_reason = "suite3_real_model_failed_or_incomplete";
      return false;
    }
    if (!report.checkpoint_pin_verified || !is_lower_64_hex(report.manifest_sha256)) {
      report.qualification_reason = "unverified_checkpoint_pin";
      return false;
    }
    if (report.throughput.non_finite_count > 0 || !std::isfinite(report.throughput.teacher_forced_perplexity) ||
        report.throughput.teacher_forced_perplexity <= 0.0) {
      report.qualification_reason = "invalid_suite3_perplexity_or_non_finite_logits";
      return false;
    }
    if (report.throughput.generated_tokens < 64 || report.outputs.cold_greedy_tokens.size() < 64) {
      report.qualification_reason = "generated_tokens_below_64_minimum";
      return false;
    }
    if (!std::isfinite(report.throughput.logit_std_min) || report.throughput.logit_std_min <= 0.1) {
      report.qualification_reason = "degenerate_or_constant_suite3_logits";
      return false;
    }
    if (!report.budget.cache_on_off_full_logits_bitwise_equal || !report.budget.cache_on_off_greedy_equal) {
      report.qualification_reason = "cache_on_off_full_logits_or_greedy_mismatch";
      return false;
    }
    if (!is_lower_64_hex(report.outputs.eval_logits_sha256) || !is_lower_64_hex(report.outputs.final_logit_row_sha256) ||
        !is_lower_64_hex(report.outputs.cold_greedy_tokens_sha256)) {
      report.qualification_reason = "missing_suite3_output_digests";
      return false;
    }
    if (!report.budget.vram_budget_enforced || !report.budget.vram_preflight_fits ||
        report.budget.vram_budget_limit_bytes == 0 || report.budget.vram_peak_bytes == 0 ||
        report.budget.vram_peak_bytes > report.budget.vram_budget_limit_bytes) {
      report.qualification_reason = "vram_budget_preflight_or_peak_limit_exceeded";
      return false;
    }
    if (report.budget.constrained_tier_expected) {
      const bool base_activity_ok =
          report.budget.constrained_tier_verified && report.budget.hot_experts > 0 &&
          report.budget.warm_experts > 0 && report.budget.cold_experts > 0 &&
          report.budget.hot_hits > 0 && report.budget.warm_hits > 0 && report.budget.cold_hits > 0 &&
          report.budget.h2d_bytes > 0 && report.budget.willneed_calls > 0 && report.budget.evictions > 0;
      if (!base_activity_ok) {
        report.qualification_reason = "constrained_tier_activity_missing";
        return false;
      }
      if (report.budget.reader_wait_events == 0) {
        report.qualification_reason = "constrained_tier_reader_waits_missing";
        return false;
      }
      if (!report.outputs.cross_arm_compared || !report.outputs.cross_arm_logits_match ||
          !report.outputs.cross_arm_greedy_match) {
        report.qualification_reason = "constrained_arm_missing_or_mismatched_all_hot_comparison";
        return false;
      }
    }
    if (report.outputs.cross_arm_compared) {
      if (!report.outputs.cross_arm_logits_match || !report.outputs.cross_arm_greedy_match) {
        report.qualification_reason = "cross_arm_output_digest_mismatch";
        return false;
      }
    }
    if (report.throughput.reference_parity_checked) {
      if (!std::isfinite(report.throughput.ref_median_abs_diff) || report.throughput.ref_median_abs_diff >= 1.5 ||
          !std::isfinite(report.throughput.ref_min_cosine) || report.throughput.ref_min_cosine <= 0.65 ||
          !std::isfinite(report.throughput.greedy_top1_agreement)) {
        report.qualification_reason = "reference_logit_parity_failed";
        return false;
      }
    }

    const bool has_ext_ref =
        report.reference.bundle_bound && !report.reference.runtime_id.empty() && report.throughput.reference_parity_checked &&
        report.reference.positions_checked > 0 && is_lower_64_hex(report.reference.reference_logits_sha256) &&
        is_lower_64_hex(report.reference.got_logits_sha256) && std::isfinite(report.throughput.ref_median_abs_diff) &&
        report.throughput.ref_median_abs_diff < 1.5 && std::isfinite(report.throughput.ref_min_cosine) &&
        report.throughput.ref_min_cosine > 0.65;
    if (!has_ext_ref) {
      report.missing_qualification_evidence.push_back("external_reference_bundle_and_logits");
    }

    bool has_routing = false;
    if (report.reference.routing_scores_bound) {
      has_routing =
          report.reference.moe_routing_checked && report.reference.moe_routing_probes_checked > 0 &&
          report.reference.moe_routing_unexplained_flips_count == 0 &&
          report.reference.moe_routing_tie_resolved_match_rate == 1.0 &&
          report.reference.moe_routing_exact_match_rate >= 0.99 &&
          report.reference.moe_routing_first_layer_tie_resolved_match_rate == 1.0 &&
          is_lower_64_hex(report.reference.reference_routing_sha256) &&
          is_lower_64_hex(report.reference.got_routing_sha256) &&
          is_lower_64_hex(report.reference.reference_routing_scores_sha256);
    } else {
      has_routing =
          report.reference.moe_routing_checked && report.reference.moe_routing_probes_checked > 0 &&
          report.reference.moe_routing_exact_match_rate == 1.0 &&
          report.reference.moe_routing_unexplained_flips_count == 0 &&
          is_lower_64_hex(report.reference.reference_routing_sha256) &&
          is_lower_64_hex(report.reference.got_routing_sha256);
    }
    if (!has_routing) {
      report.missing_qualification_evidence.push_back("matched_top8_moe_routing");
    }

    if (!report.reference.greedy_64tok_ref_checked || !report.reference.greedy_non_monotonic_divergence_ok) {
      report.missing_qualification_evidence.push_back("reference_64tok_greedy_divergence");
    }

    bool live_tt_ok = report.reference.tool_thinking_live_parity_passed;
    if (report.reference.tool_thinking_live_checked) {
      const bool tt_logits_ok =
          std::isfinite(report.reference.tool_thinking_ref_median_abs_diff) &&
          report.reference.tool_thinking_ref_median_abs_diff < 1.5 &&
          std::isfinite(report.reference.tool_thinking_ref_min_cosine) &&
          report.reference.tool_thinking_ref_min_cosine > 0.65 &&
          is_lower_64_hex(report.reference.tool_thinking_got_logits_sha256) &&
          is_lower_64_hex(report.reference.tool_thinking_got_tokens_sha256) &&
          report.reference.tool_thinking_got_tokens_count > 0;
      const bool tt_cross_ok = !report.budget.constrained_tier_expected ||
                               (report.reference.tool_thinking_cross_arm_logits_match &&
                                report.reference.tool_thinking_cross_arm_tokens_match);
      live_tt_ok = live_tt_ok && tt_logits_ok && tt_cross_ok;
    }
    if (!live_tt_ok) {
      report.missing_qualification_evidence.push_back("live_model_tool_thinking_reference_parity");
    }
  } else {
    report.missing_qualification_evidence.push_back("real_model_suite3_and_external_reference");
  }

  report.diagnostic_passed = true;
  if (report.diagnostic_smoke) {
    report.qualified = false;
    report.qualification_reason = report.missing_qualification_evidence.empty()
                                      ? "diagnostic_smoke_only_not_for_qualification"
                                      : "diagnostic_smoke_only_missing_external_phase2_contract";
    return false;
  }
  if (!real_suite_active) {
    report.qualified = false;
    report.qualification_reason = "synthetic_suites_only_not_real_model_qualification";
    return false;
  }
  if (!report.missing_qualification_evidence.empty()) {
    report.qualified = false;
    report.qualification_reason = "missing_full_phase2_contract_evidence";
    return false;
  }

  report.qualified = true;
  report.qualification_reason = "qualified_phase2_full";
  return true;
}

bool decoded_tool_names_match(const std::vector<Glm5DecodedToolCall>& got,
                              const std::vector<Glm5DecodedToolCall>& ref) noexcept {
  if (got.size() != ref.size()) return false;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i].name != ref[i].name) return false;
  }
  return true;
}

bool decoded_tool_calls_exact_match(const std::vector<Glm5DecodedToolCall>& got,
                                    const std::vector<Glm5DecodedToolCall>& ref) noexcept {
  if (got.size() != ref.size()) return false;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i].name != ref[i].name || got[i].arguments != ref[i].arguments) return false;
  }
  return true;
}

nlohmann::ordered_json routing_flip_detail_to_json(const Glm5RoutingFlipDetail& d) {
  auto scores_arr = [](const std::vector<Glm5RouterExpertScore>& v) {
    nlohmann::ordered_json arr = nlohmann::ordered_json::array();
    for (const auto& s : v) {
      arr.push_back({
          {"expert_id", s.expert_id},
          {"got_score", s.got_score},
          {"ref_score", s.ref_score},
          {"abs_diff", s.abs_diff},
      });
    }
    return arr;
  };
  return nlohmann::ordered_json{
      {"present", d.present},
      {"position", d.position},
      {"moe_layer_idx", d.moe_layer_idx},
      {"layer_id", d.layer_id},
      {"classification", d.classification},
      {"got_topk_ids", d.got_topk_ids},
      {"ref_topk_ids", d.ref_topk_ids},
      {"got_topk_scores", scores_arr(d.got_topk_scores)},
      {"ref_topk_scores", scores_arr(d.ref_topk_scores)},
      {"leaving_ref_experts", scores_arr(d.leaving_ref_experts)},
      {"entering_got_experts", scores_arr(d.entering_got_experts)},
      {"ref_boundary_gap", d.ref_boundary_gap},
      {"got_boundary_gap", d.got_boundary_gap},
      {"exchange_gap", d.exchange_gap},
      {"row_max_score_abs_diff", d.row_max_score_abs_diff},
      {"row_mean_score_abs_diff", d.row_mean_score_abs_diff},
      {"row_max_diff_expert_id", d.row_max_diff_expert_id},
      {"row_max_diff_got_score", d.row_max_diff_got_score},
      {"row_max_diff_ref_score", d.row_max_diff_ref_score},
  };
}

nlohmann::ordered_json moe_layer_routing_summary_to_json(const Glm5MoeLayerRoutingSummary& s) {
  return nlohmann::ordered_json{
      {"moe_layer_idx", s.moe_layer_idx},
      {"layer_id", s.layer_id},
      {"total_rows", s.total_rows},
      {"exact_rows", s.exact_rows},
      {"exact_tie_rows", s.exact_tie_rows},
      {"boundary_flip_rows", s.boundary_flip_rows},
      {"unexplained_flip_rows", s.unexplained_flip_rows},
      {"max_score_abs_diff", s.max_score_abs_diff},
      {"mean_score_abs_diff", s.mean_score_abs_diff},
      {"max_unexplained_exchange_gap", s.max_unexplained_exchange_gap},
  };
}

nlohmann::ordered_json decoded_tool_calls_to_json(const std::vector<Glm5DecodedToolCall>& tools) {
  nlohmann::ordered_json arr = nlohmann::ordered_json::array();
  for (const auto& tc : tools) {
    arr.push_back({
        {"id", tc.id},
        {"name", tc.name},
        {"arguments", tc.arguments},
    });
  }
  return arr;
}

namespace {
nlohmann::ordered_json reference_evidence_to_json(const Glm5Phase2ReferenceEvidence& ref) {
  nlohmann::ordered_json per_layer_arr = nlohmann::ordered_json::array();
  for (const auto& ls : ref.moe_routing_per_layer) {
    per_layer_arr.push_back(moe_layer_routing_summary_to_json(ls));
  }
  return nlohmann::ordered_json{
      {"bundle_bound", ref.bundle_bound},
      {"runtime_id", ref.runtime_id},
      {"oracle_revision", ref.oracle_revision},
      {"tokenizer_sha256", ref.tokenizer_sha256},
      {"prompt_ids_sha256", ref.prompt_ids_sha256},
      {"positions_checked", ref.positions_checked},
      {"reference_logits_sha256", ref.reference_logits_sha256},
      {"got_logits_sha256", ref.got_logits_sha256},
      {"moe_routing_checked", ref.moe_routing_checked},
      {"moe_routing_probes_checked", ref.moe_routing_probes_checked},
      {"moe_routing_exact_match_rate", ref.moe_routing_exact_match_rate},
      {"routing_scores_bound", ref.routing_scores_bound},
      {"routing_tie_rule", ref.routing_tie_rule},
      {"routing_tie_epsilon", ref.routing_tie_epsilon},
      {"routing_tie_margin_max", ref.routing_tie_margin_max},
      {"reference_routing_scores_sha256", ref.reference_routing_scores_sha256},
      {"moe_routing_tie_resolved_match_rate", ref.moe_routing_tie_resolved_match_rate},
      {"moe_routing_first_layer_exact_match_rate", ref.moe_routing_first_layer_exact_match_rate},
      {"moe_routing_first_layer_tie_resolved_match_rate", ref.moe_routing_first_layer_tie_resolved_match_rate},
      {"moe_routing_exact_ties_count", ref.moe_routing_exact_ties_count},
      {"moe_routing_boundary_flips_count", ref.moe_routing_boundary_flips_count},
      {"moe_routing_unexplained_flips_count", ref.moe_routing_unexplained_flips_count},
      {"moe_routing_max_unexplained_exchange_gap", ref.moe_routing_max_unexplained_exchange_gap},
      {"reference_routing_sha256", ref.reference_routing_sha256},
      {"got_routing_sha256", ref.got_routing_sha256},
      {"moe_routing_first_any_flip_by_layer", routing_flip_detail_to_json(ref.moe_routing_first_any_flip_by_layer)},
      {"moe_routing_first_unexplained_flip_by_layer", routing_flip_detail_to_json(ref.moe_routing_first_unexplained_flip_by_layer)},
      {"moe_routing_first_unexplained_flip_by_pos", routing_flip_detail_to_json(ref.moe_routing_first_unexplained_flip_by_pos)},
      {"moe_routing_per_layer", per_layer_arr},
      {"greedy_64tok_ref_checked", ref.greedy_64tok_ref_checked},
      {"greedy_non_monotonic_divergence_ok", ref.greedy_non_monotonic_divergence_ok},
      {"greedy_ref_prefix_match", ref.greedy_ref_prefix_match},
      {"greedy_ref_exact_match_rate", ref.greedy_ref_exact_match_rate},
      {"greedy_first_divergent_index", ref.greedy_first_divergent_index},
      {"greedy_got_token_at_divergence", ref.greedy_got_token_at_divergence},
      {"greedy_ref_token_at_divergence", ref.greedy_ref_token_at_divergence},
      {"greedy_ref_tokens", ref.greedy_ref_tokens},
      {"nl_first_half_mean_abs_diff", ref.nl_first_half_mean_abs_diff},
      {"nl_second_half_mean_abs_diff", ref.nl_second_half_mean_abs_diff},
      {"tool_thinking_contract_checked", ref.tool_thinking_contract_checked},
      {"tool_thinking_contract_passed", ref.tool_thinking_contract_passed},
      {"tool_thinking_cases_passed", ref.tool_thinking_cases_passed},
      {"tool_thinking_fixture_sha256", ref.tool_thinking_fixture_sha256},
      {"tool_thinking_live_checked", ref.tool_thinking_live_checked},
      {"tool_thinking_live_parity_passed", ref.tool_thinking_live_parity_passed},
      {"tool_thinking_prompt_ids_sha256", ref.tool_thinking_prompt_ids_sha256},
      {"tool_thinking_ref_logits_sha256", ref.tool_thinking_ref_logits_sha256},
      {"tool_thinking_got_logits_sha256", ref.tool_thinking_got_logits_sha256},
      {"tool_thinking_ref_tokens_sha256", ref.tool_thinking_ref_tokens_sha256},
      {"tool_thinking_got_tokens_sha256", ref.tool_thinking_got_tokens_sha256},
      {"tool_thinking_ref_median_abs_diff", ref.tool_thinking_ref_median_abs_diff},
      {"tool_thinking_ref_min_cosine", ref.tool_thinking_ref_min_cosine},
      {"tool_thinking_ref_kl_p99", ref.tool_thinking_ref_kl_p99},
      {"tool_thinking_top1_agreement", ref.tool_thinking_top1_agreement},
      {"tool_thinking_got_tokens_count", ref.tool_thinking_got_tokens_count},
      {"tool_thinking_ref_tokens_count", ref.tool_thinking_ref_tokens_count},
      {"tool_thinking_got_tokens", ref.tool_thinking_got_tokens},
      {"tool_thinking_ref_tokens", ref.tool_thinking_ref_tokens},
      {"tool_thinking_got_tool_calls", ref.tool_thinking_got_tool_calls},
      {"tool_thinking_ref_tool_calls", ref.tool_thinking_ref_tool_calls},
      {"tool_thinking_got_decoded_tools", decoded_tool_calls_to_json(ref.tool_thinking_got_decoded_tools)},
      {"tool_thinking_ref_decoded_tools", decoded_tool_calls_to_json(ref.tool_thinking_ref_decoded_tools)},
      {"tool_thinking_got_reasoning_text", ref.tool_thinking_got_reasoning_text},
      {"tool_thinking_ref_reasoning_text", ref.tool_thinking_ref_reasoning_text},
      {"tool_thinking_got_content_text", ref.tool_thinking_got_content_text},
      {"tool_thinking_ref_content_text", ref.tool_thinking_ref_content_text},
      {"tool_thinking_tool_names_match", ref.tool_thinking_tool_names_match},
      {"tool_thinking_tool_calls_exact_match", ref.tool_thinking_tool_calls_exact_match},
      {"tool_thinking_got_reasoning_chars", ref.tool_thinking_got_reasoning_chars},
      {"tool_thinking_ref_reasoning_chars", ref.tool_thinking_ref_reasoning_chars},
      {"tool_thinking_got_finish_reason", ref.tool_thinking_got_finish_reason},
      {"tool_thinking_ref_finish_reason", ref.tool_thinking_ref_finish_reason},
      {"tool_thinking_cross_arm_logits_match", ref.tool_thinking_cross_arm_logits_match},
      {"tool_thinking_cross_arm_tokens_match", ref.tool_thinking_cross_arm_tokens_match},
  };
}
}  // namespace

nlohmann::ordered_json paired_diag_comparison_to_json(const Glm5PairedDiagComparison& cmp) {
  return nlohmann::ordered_json{
      {"schema_version", 1},
      {"diagnostic_comparison_only", true},
      {"primary_qualification_record", false},
      {"arm_label", cmp.arm_label},
      {"manifest_sha256", cmp.manifest_sha256},
      {"nl_logits",
       {
           {"ref_median_abs_diff", cmp.nl_ref_median_abs_diff},
           {"ref_min_cosine", cmp.nl_ref_min_cosine},
           {"ref_kl_p99", cmp.nl_ref_kl_p99},
           {"greedy_top1_agreement", cmp.nl_greedy_top1_agreement},
       }},
      {"frozen_gate_eval",
       {
           {"would_pass_nl_logit_gate", cmp.would_pass_nl_logit_gate},
           {"would_pass_routing_gate", cmp.would_pass_routing_gate},
           {"would_pass_greedy_gate", cmp.would_pass_greedy_gate},
           {"would_pass_tt_gate", cmp.would_pass_tt_gate},
           {"would_pass_all_reference_gates", cmp.would_pass_all_reference_gates},
       }},
      {"reference", reference_evidence_to_json(cmp.reference)},
  };
}

nlohmann::ordered_json phase2_report_to_json(const Glm5Phase2Report& report) {
  nlohmann::ordered_json q_arr = nlohmann::ordered_json::array();
  for (const auto& q : report.quant_parity) {
    q_arr.push_back({
        {"type_id", q.type_id},
        {"type_name", q.type_name},
        {"num_elems", q.num_elems},
        {"non_finite_count", q.non_finite_count},
        {"max_abs_diff", q.max_abs_diff},
        {"rmse", q.rmse},
        {"bit_exact", q.bit_exact},
    });
  }

  auto suite_json = [](const Glm5SuiteRunState& s) {
    return nlohmann::ordered_json{{"ran", s.ran}, {"skipped", s.skipped}, {"passed", s.passed}};
  };

  return nlohmann::ordered_json{
      {"gate", "glm5_phase2_gate2"},
      {"mode", report.mode},
      {"diagnostic_smoke", report.diagnostic_smoke},
      {"causal_replay_only", report.causal_replay_only},
      {"causal_replay_executed", report.causal_replay_executed},
      {"diagnostic_passed", report.diagnostic_passed},
      {"gpu_present", report.gpu_present},
      {"gpu_name", report.gpu_name},
      {"checkpoint_pin_verified", report.checkpoint_pin_verified},
      {"manifest_sha256", report.manifest_sha256},
      {"qualified", report.qualified},
      {"qualification_reason", report.qualification_reason},
      {"skipped_legacy_suite3_checks", report.skipped_legacy_suite3_checks},
      {"missing_qualification_evidence", report.missing_qualification_evidence},
      {"total_failures", report.total_failures},
      {"stop_signal", report.stop_signal},
      {"suites",
       {
           {"suite1_quant_parity", suite_json(report.suite1_quant_parity)},
           {"suite2_tier_and_park", suite_json(report.suite2_tier_and_park)},
           {"suite3_real_model", suite_json(report.suite3_real_model)},
       }},
      {"quant_parity", q_arr},
      {"budget",
       {
           {"total_routed_experts", report.budget.total_routed_experts},
           {"hot_experts", report.budget.hot_experts},
           {"warm_experts", report.budget.warm_experts},
           {"cold_experts", report.budget.cold_experts},
           {"lru_slots", report.budget.lru_slots},
           {"hot_hits", report.budget.hot_hits},
           {"lru_hits", report.budget.lru_hits},
           {"warm_hits", report.budget.warm_hits},
           {"cold_hits", report.budget.cold_hits},
           {"evictions", report.budget.evictions},
           {"h2d_bytes", report.budget.h2d_bytes},
           {"willneed_calls", report.budget.willneed_calls},
           {"willneed_bytes", report.budget.willneed_bytes},
           {"vram_device_bytes", report.budget.vram_device_bytes},
           {"vram_weights_bytes", report.budget.vram_weights_bytes},
           {"vram_state_bytes", report.budget.vram_state_bytes},
           {"vram_cache_bytes", report.budget.vram_cache_bytes},
           {"host_ram_bytes", report.budget.host_ram_bytes},
           {"mmap_bytes", report.budget.mmap_bytes},
           {"process_rss_bytes", report.budget.process_rss_bytes},
           {"post_park_freed_bytes", report.budget.post_park_freed_bytes},
           {"post_park_bitwise_equal", report.budget.post_park_bitwise_equal},
           {"post_evict_bitwise_equal", report.budget.post_evict_bitwise_equal},
           {"post_ckpt_restore_bitwise_equal", report.budget.post_ckpt_restore_bitwise_equal},
           {"ckpt_restored_bytes", report.budget.ckpt_restored_bytes},
           {"cache_on_off_greedy_equal", report.budget.cache_on_off_greedy_equal},
           {"cache_on_off_full_logits_bitwise_equal", report.budget.cache_on_off_full_logits_bitwise_equal},
           {"vram_budget_limit_bytes", report.budget.vram_budget_limit_bytes},
           {"vram_preflight_fixed_bytes", report.budget.vram_preflight_fixed_bytes},
           {"vram_preflight_state_bytes", report.budget.vram_preflight_state_bytes},
           {"vram_preflight_scratch_bytes", report.budget.vram_preflight_scratch_bytes},
           {"vram_preflight_min_lru_bytes", report.budget.vram_preflight_min_lru_bytes},
           {"vram_preflight_planned_total_bytes", report.budget.vram_preflight_planned_total_bytes},
           {"vram_preflight_fits", report.budget.vram_preflight_fits},
           {"vram_peak_bytes", report.budget.vram_peak_bytes},
           {"vram_budget_enforced", report.budget.vram_budget_enforced},
           {"constrained_tier_expected", report.budget.constrained_tier_expected},
           {"constrained_tier_verified", report.budget.constrained_tier_verified},
           {"reader_wait_events", report.budget.reader_wait_events},
           {"forced_multislice_evictions", report.budget.forced_multislice_evictions},
           {"forced_multislice_reader_waits", report.budget.forced_multislice_reader_waits},
           {"forced_multislice_all_hot_bitwise_equal", report.budget.forced_multislice_all_hot_bitwise_equal},
       }},
      {"throughput",
       {
           {"model_id", report.throughput.model_id},
           {"source_format", report.throughput.source_format},
           {"shard_count", report.throughput.shard_count},
           {"kv_cache_mode", report.throughput.kv_cache_mode},
           {"prompt_tokens", report.throughput.prompt_tokens},
           {"generated_tokens", report.throughput.generated_tokens},
           {"prefill_seconds", report.throughput.prefill_seconds},
           {"decode_seconds", report.throughput.decode_seconds},
           {"prefill_tok_s", report.throughput.prefill_tok_s},
           {"decode_tok_s", report.throughput.decode_tok_s},
           {"ttft_ms", report.throughput.ttft_ms},
           {"teacher_forced_nll", report.throughput.teacher_forced_nll},
           {"teacher_forced_perplexity", report.throughput.teacher_forced_perplexity},
           {"greedy_top1_agreement", report.throughput.greedy_top1_agreement},
           {"logit_std_min", report.throughput.logit_std_min},
           {"reference_parity_checked", report.throughput.reference_parity_checked},
           {"ref_median_abs_diff", report.throughput.ref_median_abs_diff},
           {"ref_min_cosine", report.throughput.ref_min_cosine},
           {"ref_kl_p99", report.throughput.ref_kl_p99},
           {"non_finite_count", report.throughput.non_finite_count},
       }},
      {"reference", reference_evidence_to_json(report.reference)},
      {"outputs",
       {
           {"eval_logits_sha256", report.outputs.eval_logits_sha256},
           {"final_logit_row_sha256", report.outputs.final_logit_row_sha256},
           {"cold_greedy_tokens", report.outputs.cold_greedy_tokens},
           {"cold_greedy_tokens_sha256", report.outputs.cold_greedy_tokens_sha256},
           {"cached_greedy_tokens_sha256", report.outputs.cached_greedy_tokens_sha256},
           {"cache_on_off_full_logits_sha256", report.outputs.cache_on_off_full_logits_sha256},
           {"cross_arm_compared", report.outputs.cross_arm_compared},
           {"cross_arm_source_report", report.outputs.cross_arm_source_report},
           {"cross_arm_logits_match", report.outputs.cross_arm_logits_match},
           {"cross_arm_greedy_match", report.outputs.cross_arm_greedy_match},
       }},
  };
}

namespace {

bool bitwise_equal_f32_elem(float a, float b) noexcept {
  std::uint32_t ua = 0;
  std::uint32_t ub = 0;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

void compute_set_diffs_i32(std::span<const std::int32_t> got_row, std::span<const std::int32_t> ref_row,
                           std::vector<std::int32_t>& out_got_only, std::vector<std::int32_t>& out_ref_only) {
  std::vector<std::int32_t> gs(got_row.begin(), got_row.end());
  std::vector<std::int32_t> rs(ref_row.begin(), ref_row.end());
  std::sort(gs.begin(), gs.end());
  std::sort(rs.begin(), rs.end());
  out_got_only.clear();
  out_ref_only.clear();
  std::set_difference(gs.begin(), gs.end(), rs.begin(), rs.end(), std::back_inserter(out_got_only));
  std::set_difference(rs.begin(), rs.end(), gs.begin(), gs.end(), std::back_inserter(out_ref_only));
}

std::string classify_single_routing_row(
    std::span<const std::int32_t> got_row, std::span<const std::int32_t> ref_row,
    std::span<const float> got_sc, std::span<const float> ref_sc,
    int n_expert, int k_used, double exact_tie_epsilon, double boundary_margin_max) {
  const auto sum = evaluate_moe_routing_with_ties(
      got_row, ref_row, got_sc, ref_sc, 1, 1, n_expert, k_used, exact_tie_epsilon, boundary_margin_max, 0);
  if (sum.exact_matched_rows == 1) return "exact";
  if (sum.exact_tie_rows == 1) return "exact_tie";
  if (sum.boundary_flip_rows == 1) return "boundary_flip";
  return "unexplained_flip";
}

}  // namespace

Glm5RouterResidualStats compute_router_residual_stats(std::span<const float> got, std::span<const float> ref) {
  if (got.size() != ref.size()) {
    throw std::invalid_argument("compute_router_residual_stats: span size mismatch");
  }
  Glm5RouterResidualStats out;
  out.count = got.size();
  if (got.empty()) return out;

  std::vector<double> diffs;
  diffs.reserve(got.size());
  double sum = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
      ++out.non_finite_count;
      continue;
    }
    const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
    diffs.push_back(d);
    sum += d;
    if (d > out.max_abs) out.max_abs = d;
  }
  if (!diffs.empty()) {
    out.mean_abs = sum / static_cast<double>(diffs.size());
    std::sort(diffs.begin(), diffs.end());
    const std::size_t n = diffs.size();
    out.median_abs = (n % 2 == 1) ? diffs[n / 2] : 0.5 * (diffs[n / 2 - 1] + diffs[n / 2]);
    const std::size_t idx99 = std::min(n - 1, static_cast<std::size_t>(std::ceil(0.99 * static_cast<double>(n))) - 1);
    out.p99_abs = diffs[idx99];
  }
  return out;
}

Glm5ExpertAlignedWeightResidualStats compute_expert_id_aligned_weight_residual(
    std::span<const std::int32_t> got_topk, std::span<const std::int32_t> ref_topk,
    std::span<const float> got_weights, std::span<const float> ref_weights,
    int rows, int k_used) {
  if (rows < 0 || k_used <= 0) {
    throw std::invalid_argument("compute_expert_id_aligned_weight_residual: invalid rows/k_used");
  }
  const std::size_t expected = static_cast<std::size_t>(rows) * static_cast<std::size_t>(k_used);
  if (got_topk.size() != expected || ref_topk.size() != expected || got_weights.size() != expected ||
      ref_weights.size() != expected) {
    throw std::invalid_argument("compute_expert_id_aligned_weight_residual: span size mismatch");
  }
  Glm5ExpertAlignedWeightResidualStats out;
  out.total_rows = static_cast<std::size_t>(rows);
  out.total_slots = expected;
  if (expected == 0) return out;

  std::vector<float> all_got;
  std::vector<float> all_ref;
  std::vector<float> exact_got;
  std::vector<float> exact_ref;
  all_got.reserve(expected);
  all_ref.reserve(expected);
  exact_got.reserve(expected);
  exact_ref.reserve(expected);

  std::vector<float> row_got;
  std::vector<float> row_ref;
  row_got.reserve(static_cast<std::size_t>(k_used));
  row_ref.reserve(static_cast<std::size_t>(k_used));

  for (int r = 0; r < rows; ++r) {
    const std::size_t off = static_cast<std::size_t>(r) * static_cast<std::size_t>(k_used);
    for (int i = 0; i < k_used; ++i) {
      for (int j = i + 1; j < k_used; ++j) {
        if (got_topk[off + i] == got_topk[off + j] || ref_topk[off + i] == ref_topk[off + j]) {
          throw std::invalid_argument("compute_expert_id_aligned_weight_residual: duplicate expert id in top-k row");
        }
      }
    }
    row_got.clear();
    row_ref.clear();
    bool same_rank_order = true;
    int matched = 0;
    for (int i = 0; i < k_used; ++i) {
      const std::int32_t gid = got_topk[off + i];
      if (gid != ref_topk[off + i]) same_rank_order = false;
      int match_j = -1;
      for (int j = 0; j < k_used; ++j) {
        if (ref_topk[off + j] == gid) {
          match_j = j;
          break;
        }
      }
      if (match_j >= 0) {
        ++matched;
        row_got.push_back(got_weights[off + i]);
        row_ref.push_back(ref_weights[off + match_j]);
        all_got.push_back(got_weights[off + i]);
        all_ref.push_back(ref_weights[off + match_j]);
      } else {
        ++out.unmatched_expert_slots_count;
      }
    }
    if (matched == k_used) {
      ++out.exact_set_rows;
      if (!same_rank_order) ++out.internal_rank_swap_rows;
      exact_got.insert(exact_got.end(), row_got.begin(), row_got.end());
      exact_ref.insert(exact_ref.end(), row_ref.begin(), row_ref.end());
    } else {
      ++out.mismatched_set_rows;
    }
  }
  out.matched_expert_pairs_count = all_got.size();
  out.all_matched_pairs_residual = compute_router_residual_stats(all_got, all_ref);
  out.exact_set_rows_residual = compute_router_residual_stats(exact_got, exact_ref);
  return out;
}

Glm5SharedRouterAuditReport audit_shared_router_inputs(
    std::string_view implementation_label, std::string_view reference_label,
    std::span<const std::int32_t> got_topk, std::span<const std::int32_t> ref_topk,
    std::span<const float> got_biased_scores, std::span<const float> ref_biased_scores,
    std::span<const float> got_logits_opt, std::span<const float> ref_logits_opt,
    std::span<const float> got_weights_opt, std::span<const float> ref_weights_opt,
    int probes, int n_moe_layers, int n_expert, int k_used,
    double exact_tie_epsilon, double boundary_margin_max, int dense_lead_layers) {
  Glm5SharedRouterAuditReport rep;
  rep.implementation_label = std::string(implementation_label);
  rep.reference_label = std::string(reference_label);
  rep.exact_tie_epsilon = exact_tie_epsilon;
  rep.boundary_margin_max = boundary_margin_max;
  rep.routing_audit = evaluate_moe_routing_with_ties(
      got_topk, ref_topk, got_biased_scores, ref_biased_scores, probes, n_moe_layers, n_expert, k_used,
      exact_tie_epsilon, boundary_margin_max, dense_lead_layers);
  rep.overall_biased_score_residual = compute_router_residual_stats(got_biased_scores, ref_biased_scores);
  const bool has_logits = !got_logits_opt.empty() && !ref_logits_opt.empty();
  const bool has_weights = !got_weights_opt.empty() && !ref_weights_opt.empty();
  if (has_logits) {
    rep.overall_logit_residual = compute_router_residual_stats(got_logits_opt, ref_logits_opt);
  }
  if (has_weights) {
    rep.overall_rank_slot_weight_residual = compute_router_residual_stats(got_weights_opt, ref_weights_opt);
    rep.overall_expert_id_aligned_weight_residual = compute_expert_id_aligned_weight_residual(
        got_topk, ref_topk, got_weights_opt, ref_weights_opt, probes * n_moe_layers, k_used);
  }

  rep.per_layer.resize(static_cast<std::size_t>(n_moe_layers));
  for (int m = 0; m < n_moe_layers; ++m) {
    auto& la = rep.per_layer[static_cast<std::size_t>(m)];
    const auto& ls = rep.routing_audit.per_layer_summary[static_cast<std::size_t>(m)];
    la.moe_layer_idx = m;
    la.layer_id = ls.layer_id;
    la.is_first_moe_layer_diagnostic = (m == 0);
    la.total_rows = ls.total_rows;
    la.exact_rows = ls.exact_rows;
    la.exact_tie_rows = ls.exact_tie_rows;
    la.boundary_flip_rows = ls.boundary_flip_rows;
    la.unexplained_flip_rows = ls.unexplained_flip_rows;

    std::vector<float> gb;
    std::vector<float> rb;
    std::vector<float> gl;
    std::vector<float> rl;
    std::vector<std::int32_t> gtk;
    std::vector<std::int32_t> rtk;
    std::vector<float> gw;
    std::vector<float> rw;
    gb.reserve(static_cast<std::size_t>(probes) * n_expert);
    rb.reserve(static_cast<std::size_t>(probes) * n_expert);
    if (has_logits) {
      gl.reserve(static_cast<std::size_t>(probes) * n_expert);
      rl.reserve(static_cast<std::size_t>(probes) * n_expert);
    }
    if (has_weights) {
      gtk.reserve(static_cast<std::size_t>(probes) * k_used);
      rtk.reserve(static_cast<std::size_t>(probes) * k_used);
      gw.reserve(static_cast<std::size_t>(probes) * k_used);
      rw.reserve(static_cast<std::size_t>(probes) * k_used);
    }
    for (int p = 0; p < probes; ++p) {
      const std::size_t sc_off = (static_cast<std::size_t>(p) * n_moe_layers + m) * n_expert;
      gb.insert(gb.end(), got_biased_scores.begin() + static_cast<std::ptrdiff_t>(sc_off),
                got_biased_scores.begin() + static_cast<std::ptrdiff_t>(sc_off + n_expert));
      rb.insert(rb.end(), ref_biased_scores.begin() + static_cast<std::ptrdiff_t>(sc_off),
                ref_biased_scores.begin() + static_cast<std::ptrdiff_t>(sc_off + n_expert));
      if (has_logits) {
        gl.insert(gl.end(), got_logits_opt.begin() + static_cast<std::ptrdiff_t>(sc_off),
                  got_logits_opt.begin() + static_cast<std::ptrdiff_t>(sc_off + n_expert));
        rl.insert(rl.end(), ref_logits_opt.begin() + static_cast<std::ptrdiff_t>(sc_off),
                  ref_logits_opt.begin() + static_cast<std::ptrdiff_t>(sc_off + n_expert));
      }
      if (has_weights) {
        const std::size_t wt_off = (static_cast<std::size_t>(p) * n_moe_layers + m) * k_used;
        gtk.insert(gtk.end(), got_topk.begin() + static_cast<std::ptrdiff_t>(wt_off),
                   got_topk.begin() + static_cast<std::ptrdiff_t>(wt_off + k_used));
        rtk.insert(rtk.end(), ref_topk.begin() + static_cast<std::ptrdiff_t>(wt_off),
                   ref_topk.begin() + static_cast<std::ptrdiff_t>(wt_off + k_used));
        gw.insert(gw.end(), got_weights_opt.begin() + static_cast<std::ptrdiff_t>(wt_off),
                  got_weights_opt.begin() + static_cast<std::ptrdiff_t>(wt_off + k_used));
        rw.insert(rw.end(), ref_weights_opt.begin() + static_cast<std::ptrdiff_t>(wt_off),
                  ref_weights_opt.begin() + static_cast<std::ptrdiff_t>(wt_off + k_used));
      }
    }
    la.biased_score_residual = compute_router_residual_stats(gb, rb);
    if (has_logits) la.logit_residual = compute_router_residual_stats(gl, rl);
    if (has_weights) {
      la.rank_slot_weight_residual = compute_router_residual_stats(gw, rw);
      la.expert_id_aligned_weight_residual =
          compute_expert_id_aligned_weight_residual(gtk, rtk, gw, rw, probes, k_used);
    }
  }
  return rep;
}

Glm5CausalArmAuditReport audit_causal_intervention_arm(
    std::string_view arm_id, std::string_view intervention_family, std::string_view reference_label,
    std::span<const std::int32_t> arm_topk, std::span<const float> arm_biased_scores,
    std::span<const std::int32_t> control_topk, std::span<const float> control_biased_scores,
    std::span<const std::int32_t> ref_topk, std::span<const float> ref_biased_scores,
    int probes, int n_moe_layers, int n_expert, int k_used,
    std::span<const std::pair<int, int>> imposed_sites,
    int max_invariant_pos, int neg_ctrl_layer_id, int neg_ctrl_pos,
    std::span<const std::int32_t> expected_neg_ctrl_native_only_ids,
    std::span<const std::int32_t> expected_neg_ctrl_oracle_only_ids,
    double exact_tie_epsilon, double boundary_margin_max, int dense_lead_layers,
    std::string_view control_arm_id, int max_invariant_layer_id, int same_layer_invariant_layer_id) {
  const std::size_t total_rows_sz = static_cast<std::size_t>(probes) * static_cast<std::size_t>(n_moe_layers);
  const std::size_t exp_topk = total_rows_sz * static_cast<std::size_t>(k_used);
  const std::size_t exp_scores = total_rows_sz * static_cast<std::size_t>(n_expert);
  if (arm_topk.size() != exp_topk || control_topk.size() != exp_topk || ref_topk.size() != exp_topk ||
      arm_biased_scores.size() != exp_scores || control_biased_scores.size() != exp_scores ||
      ref_biased_scores.size() != exp_scores) {
    throw std::invalid_argument("audit_causal_intervention_arm: tensor span size mismatch");
  }

  Glm5CausalArmAuditReport rep;
  rep.arm_id = std::string(arm_id);
  rep.intervention_family = std::string(intervention_family);
  rep.reference_label = std::string(reference_label);
  rep.control_arm_id = std::string(control_arm_id);
  rep.total_rows = static_cast<int>(total_rows_sz);
  rep.imposed_sites.assign(imposed_sites.begin(), imposed_sites.end());
  rep.overall_biased_score_residual = compute_router_residual_stats(arm_biased_scores, ref_biased_scores);

  auto is_imposed = [&](int layer_id, int pos) -> bool {
    for (const auto& sp : imposed_sites) {
      if (sp.first == layer_id && sp.second == pos) return true;
    }
    return false;
  };

  rep.per_layer.resize(static_cast<std::size_t>(n_moe_layers));
  std::vector<double> layer_abs_sum(static_cast<std::size_t>(n_moe_layers), 0.0);
  std::vector<std::uint64_t> layer_abs_cnt(static_cast<std::size_t>(n_moe_layers), 0);
  for (int m = 0; m < n_moe_layers; ++m) {
    auto& ls = rep.per_layer[static_cast<std::size_t>(m)];
    ls.moe_layer_idx = m;
    ls.layer_id = dense_lead_layers + m;
    ls.total_rows = probes;
  }

  rep.per_position.resize(static_cast<std::size_t>(probes));
  for (int p = 0; p < probes; ++p) {
    auto& ps = rep.per_position[static_cast<std::size_t>(p)];
    ps.position = p;
    ps.total_layers = n_moe_layers;
    std::vector<float> p_arm_sc;
    std::vector<float> p_ref_sc;
    p_arm_sc.reserve(static_cast<std::size_t>(n_moe_layers) * n_expert);
    p_ref_sc.reserve(static_cast<std::size_t>(n_moe_layers) * n_expert);

    for (int m = 0; m < n_moe_layers; ++m) {
      const int layer_id = dense_lead_layers + m;
      const std::size_t row_idx = static_cast<std::size_t>(p) * n_moe_layers + m;
      const auto a_tk = arm_topk.subspan(row_idx * k_used, k_used);
      const auto c_tk = control_topk.subspan(row_idx * k_used, k_used);
      const auto r_tk = ref_topk.subspan(row_idx * k_used, k_used);
      const auto a_sc = arm_biased_scores.subspan(row_idx * n_expert, n_expert);
      const auto c_sc = control_biased_scores.subspan(row_idx * n_expert, n_expert);
      const auto r_sc = ref_biased_scores.subspan(row_idx * n_expert, n_expert);

      p_arm_sc.insert(p_arm_sc.end(), a_sc.begin(), a_sc.end());
      p_ref_sc.insert(p_ref_sc.end(), r_sc.begin(), r_sc.end());

      auto& ls = rep.per_layer[static_cast<std::size_t>(m)];
      double row_max = 0.0;
      for (int e = 0; e < n_expert; ++e) {
        const double d = std::fabs(static_cast<double>(a_sc[e]) - static_cast<double>(r_sc[e]));
        if (d > row_max) row_max = d;
        layer_abs_sum[static_cast<std::size_t>(m)] += d;
        ++layer_abs_cnt[static_cast<std::size_t>(m)];
      }
      ls.max_score_abs_diff = std::max(ls.max_score_abs_diff, row_max);

      const std::string ctrl_cls = classify_single_routing_row(
          c_tk, r_tk, c_sc, r_sc, n_expert, k_used, exact_tie_epsilon, boundary_margin_max);

      if (is_imposed(layer_id, p)) {
        ++rep.imposed_sites_count;
        std::vector<std::int32_t> go, ro;
        compute_set_diffs_i32(a_tk, r_tk, go, ro);
        if (!go.empty() || !ro.empty()) {
          rep.all_imposed_sites_matched_ref = false;
        }
        continue;
      }

      ++rep.free_rows_total;
      const std::string arm_cls = classify_single_routing_row(
          a_tk, r_tk, a_sc, r_sc, n_expert, k_used, exact_tie_epsilon, boundary_margin_max);
      if (arm_cls == "exact") {
        ++rep.free_exact_rows;
        ++ls.exact_rows;
        ++ps.exact_layers;
      } else if (arm_cls == "exact_tie") {
        ++rep.free_exact_tie_rows;
        ++ls.exact_tie_rows;
        ++ps.exact_tie_layers;
      } else if (arm_cls == "boundary_flip") {
        ++rep.free_boundary_flip_rows;
        ++ls.boundary_flip_rows;
        ++ps.boundary_flip_layers;
      } else {
        ++rep.free_unexplained_flip_rows;
        ++ls.unexplained_flip_rows;
        ++ps.unexplained_flip_layers;
      }

      const bool ctrl_exact = (ctrl_cls == "exact");
      const bool arm_exact = (arm_cls == "exact");
      std::vector<std::int32_t> nat_only, ora_only;
      compute_set_diffs_i32(a_tk, r_tk, nat_only, ora_only);

      Glm5CausalRowDelta delta;
      delta.position = p;
      delta.moe_layer_idx = m;
      delta.layer_id = layer_id;
      delta.control_status = ctrl_cls;
      delta.arm_status = arm_cls;
      delta.native_only_ids = std::move(nat_only);
      delta.oracle_only_ids = std::move(ora_only);
      delta.row_max_score_abs_diff = row_max;

      if (ctrl_exact && arm_exact) {
        ++rep.still_matched_count;
      } else if (!ctrl_exact && arm_exact) {
        ++rep.recovered_from_control_mismatch_count;
        ++ps.recovered_from_control_mismatch;
        rep.recovered_rows.push_back(std::move(delta));
      } else if (!ctrl_exact && !arm_exact) {
        ++rep.still_mismatched_count;
        ++ps.still_mismatched;
        rep.still_mismatched_rows.push_back(std::move(delta));
      } else {
        ++rep.newly_introduced_mismatch_count;
        ++ps.newly_introduced_mismatch;
        rep.newly_introduced_rows.push_back(std::move(delta));
      }
    }
    ps.biased_score_residual = compute_router_residual_stats(p_arm_sc, p_ref_sc);
  }
  for (int m = 0; m < n_moe_layers; ++m) {
    if (layer_abs_cnt[static_cast<std::size_t>(m)] > 0) {
      rep.per_layer[static_cast<std::size_t>(m)].mean_score_abs_diff =
          layer_abs_sum[static_cast<std::size_t>(m)] / static_cast<double>(layer_abs_cnt[static_cast<std::size_t>(m)]);
    }
  }

  // Causal prefix bitwise invariance (positions + optional causal-cone upstream layers) + specific negative-control site (e.g. L42/pos3)
  auto& nc = rep.negative_control;
  nc.control_arm_id = std::string(control_arm_id);
  nc.max_invariant_pos = std::min(max_invariant_pos, probes - 1);
  nc.prefix_topk_diff_rows = 0;
  nc.prefix_score_diff_elements = 0;
  for (int p = 0; p <= nc.max_invariant_pos; ++p) {
    for (int m = 0; m < n_moe_layers; ++m) {
      const std::size_t row_idx = static_cast<std::size_t>(p) * n_moe_layers + m;
      const auto a_tk = arm_topk.subspan(row_idx * k_used, k_used);
      const auto c_tk = control_topk.subspan(row_idx * k_used, k_used);
      if (!std::equal(a_tk.begin(), a_tk.end(), c_tk.begin())) {
        ++nc.prefix_topk_diff_rows;
      }
      const auto a_sc = arm_biased_scores.subspan(row_idx * n_expert, n_expert);
      const auto c_sc = control_biased_scores.subspan(row_idx * n_expert, n_expert);
      for (int e = 0; e < n_expert; ++e) {
        if (!bitwise_equal_f32_elem(a_sc[e], c_sc[e])) {
          ++nc.prefix_score_diff_elements;
        }
      }
    }
  }
  nc.all_prefix_positions_bitwise_equal =
      (nc.max_invariant_pos < 0) || (nc.prefix_topk_diff_rows == 0 && nc.prefix_score_diff_elements == 0);

  nc.max_invariant_layer_id = max_invariant_layer_id;
  nc.prefix_layer_topk_diff_rows = 0;
  nc.prefix_layer_score_diff_elements = 0;
  if (nc.max_invariant_layer_id >= dense_lead_layers) {
    for (int p = 0; p < probes; ++p) {
      for (int m = 0; m < n_moe_layers; ++m) {
        const int lid = dense_lead_layers + m;
        if (lid > nc.max_invariant_layer_id) continue;
        const std::size_t row_idx = static_cast<std::size_t>(p) * n_moe_layers + m;
        const auto a_tk = arm_topk.subspan(row_idx * k_used, k_used);
        const auto c_tk = control_topk.subspan(row_idx * k_used, k_used);
        if (!std::equal(a_tk.begin(), a_tk.end(), c_tk.begin())) {
          ++nc.prefix_layer_topk_diff_rows;
        }
        const auto a_sc = arm_biased_scores.subspan(row_idx * n_expert, n_expert);
        const auto c_sc = control_biased_scores.subspan(row_idx * n_expert, n_expert);
        for (int e = 0; e < n_expert; ++e) {
          if (!bitwise_equal_f32_elem(a_sc[e], c_sc[e])) {
            ++nc.prefix_layer_score_diff_elements;
          }
        }
      }
    }
  }
  nc.all_prefix_layers_bitwise_equal =
      (nc.max_invariant_layer_id < dense_lead_layers) ||
      (nc.prefix_layer_topk_diff_rows == 0 && nc.prefix_layer_score_diff_elements == 0);

  nc.same_layer_invariant_layer_id = same_layer_invariant_layer_id;
  nc.same_layer_free_topk_diff_rows = 0;
  nc.same_layer_free_score_diff_elements = 0;
  const int same_m = same_layer_invariant_layer_id - dense_lead_layers;
  if (same_m >= 0 && same_m < n_moe_layers) {
    for (int p = 0; p < probes; ++p) {
      if (is_imposed(same_layer_invariant_layer_id, p)) continue;
      const std::size_t row_idx = static_cast<std::size_t>(p) * n_moe_layers + same_m;
      const auto a_tk = arm_topk.subspan(row_idx * k_used, k_used);
      const auto c_tk = control_topk.subspan(row_idx * k_used, k_used);
      if (!std::equal(a_tk.begin(), a_tk.end(), c_tk.begin())) {
        ++nc.same_layer_free_topk_diff_rows;
      }
      const auto a_sc = arm_biased_scores.subspan(row_idx * n_expert, n_expert);
      const auto c_sc = control_biased_scores.subspan(row_idx * n_expert, n_expert);
      for (int e = 0; e < n_expert; ++e) {
        if (!bitwise_equal_f32_elem(a_sc[e], c_sc[e])) {
          ++nc.same_layer_free_score_diff_elements;
        }
      }
    }
  }
  nc.same_layer_free_positions_bitwise_equal =
      (same_m < 0 || same_m >= n_moe_layers) ||
      (nc.same_layer_free_topk_diff_rows == 0 && nc.same_layer_free_score_diff_elements == 0);

  const int nc_m = neg_ctrl_layer_id - dense_lead_layers;
  if (neg_ctrl_pos >= 0 && neg_ctrl_pos < probes && nc_m >= 0 && nc_m < n_moe_layers) {
    nc.target_checked = true;
    nc.target_layer_id = neg_ctrl_layer_id;
    nc.target_position = neg_ctrl_pos;
    const std::size_t row_idx = static_cast<std::size_t>(neg_ctrl_pos) * n_moe_layers + nc_m;
    const auto a_tk = arm_topk.subspan(row_idx * k_used, k_used);
    const auto c_tk = control_topk.subspan(row_idx * k_used, k_used);
    const auto r_tk = ref_topk.subspan(row_idx * k_used, k_used);
    const auto a_sc = arm_biased_scores.subspan(row_idx * n_expert, n_expert);
    const auto c_sc = control_biased_scores.subspan(row_idx * n_expert, n_expert);
    nc.target_topk_bitwise_equal_vs_control = std::equal(a_tk.begin(), a_tk.end(), c_tk.begin());
    nc.target_scores_bitwise_equal_vs_control = true;
    nc.target_max_abs_diff_vs_control = 0.0;
    for (int e = 0; e < n_expert; ++e) {
      if (!bitwise_equal_f32_elem(a_sc[e], c_sc[e])) {
        nc.target_scores_bitwise_equal_vs_control = false;
      }
      const double d = std::fabs(static_cast<double>(a_sc[e]) - static_cast<double>(c_sc[e]));
      if (d > nc.target_max_abs_diff_vs_control) nc.target_max_abs_diff_vs_control = d;
    }
    compute_set_diffs_i32(a_tk, r_tk, nc.target_native_only_ids, nc.target_oracle_only_ids);
    if (!expected_neg_ctrl_native_only_ids.empty() || !expected_neg_ctrl_oracle_only_ids.empty()) {
      std::vector<std::int32_t> en(expected_neg_ctrl_native_only_ids.begin(), expected_neg_ctrl_native_only_ids.end());
      std::vector<std::int32_t> eo(expected_neg_ctrl_oracle_only_ids.begin(), expected_neg_ctrl_oracle_only_ids.end());
      std::sort(en.begin(), en.end());
      std::sort(eo.begin(), eo.end());
      nc.target_expected_id_diff_matched = (nc.target_native_only_ids == en && nc.target_oracle_only_ids == eo);
    } else {
      nc.target_expected_id_diff_matched = true;
    }
  }
  return rep;
}

Glm5C5L41Pos5WarrantDecision evaluate_c5_l41_pos5_warrant(
    const Glm5CausalArmAuditReport& aud_c4_vs_c0,
    const Glm5CausalArmAuditReport& aud_c4_vs_c3,
    int max_pos8_to_15_unexplained,
    int max_total_unexplained) {
  Glm5C5L41Pos5WarrantDecision d;
  d.c4_free_unexplained_total = aud_c4_vs_c0.free_unexplained_flip_rows;
  d.c4_newly_introduced_vs_c0 = aud_c4_vs_c0.newly_introduced_mismatch_count;
  d.c4_newly_introduced_vs_c3 = aud_c4_vs_c3.newly_introduced_mismatch_count;
  d.c4_recovered_vs_c3 = aud_c4_vs_c3.recovered_from_control_mismatch_count;

  const auto& nc3 = aud_c4_vs_c3.negative_control;
  const auto& nc0 = aud_c4_vs_c0.negative_control;
  d.c4_negative_controls_passed =
      aud_c4_vs_c3.all_imposed_sites_matched_ref &&
      aud_c4_vs_c0.all_imposed_sites_matched_ref &&
      nc3.all_prefix_positions_bitwise_equal &&
      nc3.all_prefix_layers_bitwise_equal &&
      nc3.same_layer_free_positions_bitwise_equal &&
      nc3.target_topk_bitwise_equal_vs_control &&
      nc3.target_scores_bitwise_equal_vs_control &&
      nc3.target_expected_id_diff_matched &&
      nc0.all_prefix_positions_bitwise_equal &&
      nc0.target_topk_bitwise_equal_vs_control &&
      nc0.target_scores_bitwise_equal_vs_control &&
      nc0.target_expected_id_diff_matched;

  for (const auto& ps : aud_c4_vs_c0.per_position) {
    if (ps.position >= 8 && ps.position <= 15) {
      d.c4_pos8_to_15_free_unexplained += ps.unexplained_flip_layers;
    }
  }
  d.c4_pos8_to_15_cascade_resolved =
      (d.c4_pos8_to_15_free_unexplained <= max_pos8_to_15_unexplained) &&
      (d.c4_free_unexplained_total <= max_total_unexplained);
  d.c4_newly_introduced_zero_vs_c0 = (d.c4_newly_introduced_vs_c0 == 0);
  d.c4_newly_introduced_zero_vs_c3 = (d.c4_newly_introduced_vs_c3 == 0);

  auto check_rows = [&](const std::vector<Glm5CausalRowDelta>& rows) {
    for (const auto& r : rows) {
      if (r.layer_id == 41 && r.position == 5 &&
          r.native_only_ids == std::vector<std::int32_t>{150} &&
          r.oracle_only_ids == std::vector<std::int32_t>{50}) {
        d.c4_l41_pos5_present_with_expected_ids = true;
      }
      if ((r.layer_id == 44 && r.position == 5) || (r.layer_id == 42 && r.position == 6)) {
        const std::string tag = "L" + std::to_string(r.layer_id) + "/pos" + std::to_string(r.position);
        if (std::find(d.downstream_pos5_6_sites_present.begin(), d.downstream_pos5_6_sites_present.end(), tag) ==
            d.downstream_pos5_6_sites_present.end()) {
          d.downstream_pos5_6_sites_present.push_back(tag);
        }
      }
    }
  };
  check_rows(aud_c4_vs_c0.still_mismatched_rows);
  check_rows(aud_c4_vs_c0.newly_introduced_rows);
  d.c4_downstream_pos5_6_mismatch_present = !d.downstream_pos5_6_sites_present.empty();

  d.warranted = d.c4_negative_controls_passed && d.c4_pos8_to_15_cascade_resolved &&
                d.c4_newly_introduced_zero_vs_c0 && d.c4_newly_introduced_zero_vs_c3 &&
                d.c4_l41_pos5_present_with_expected_ids && d.c4_downstream_pos5_6_mismatch_present;
  if (d.warranted) {
    d.decision_reason =
        "warranted: C4 passed all paired-control checks, collapsed pos8..15 unexplained flips to " +
        std::to_string(d.c4_pos8_to_15_free_unexplained) + " (total " + std::to_string(d.c4_free_unexplained_total) +
        ", 0 newly introduced), and retains L41/pos5 (E150->E50) plus downstream pos5..6 residual mismatch(es)";
  } else {
    std::string reasons;
    auto add_r = [&](const std::string& s) {
      if (!reasons.empty()) reasons += "; ";
      reasons += s;
    };
    if (!d.c4_negative_controls_passed) add_r("c4_negative_controls_failed");
    if (!d.c4_pos8_to_15_cascade_resolved) {
      add_r("pos8_to_15_cascade_unresolved(pos8_15_unexp=" + std::to_string(d.c4_pos8_to_15_free_unexplained) +
            ",total_unexp=" + std::to_string(d.c4_free_unexplained_total) + ")");
    }
    if (!d.c4_newly_introduced_zero_vs_c0) {
      add_r("c4_newly_introduced_vs_c0=" + std::to_string(d.c4_newly_introduced_vs_c0));
    }
    if (!d.c4_newly_introduced_zero_vs_c3) {
      add_r("c4_newly_introduced_vs_c3=" + std::to_string(d.c4_newly_introduced_vs_c3));
    }
    if (!d.c4_l41_pos5_present_with_expected_ids) add_r("l41_pos5_E150_to_E50_absent");
    if (!d.c4_downstream_pos5_6_mismatch_present) add_r("no_downstream_pos5_6_residual_mismatch");
    d.decision_reason = "not_warranted: " + reasons;
  }
  return d;
}

std::string compute_causal_mismatch_signature_sha256(const Glm5CausalArmAuditReport& rep) {
  struct SigRow {
    int layer_id = 0;
    int position = 0;
    std::vector<std::int32_t> native_only;
    std::vector<std::int32_t> oracle_only;
    bool operator<(const SigRow& o) const {
      if (layer_id != o.layer_id) return layer_id < o.layer_id;
      if (position != o.position) return position < o.position;
      if (native_only != o.native_only) return native_only < o.native_only;
      return oracle_only < o.oracle_only;
    }
  };
  std::vector<SigRow> rows;
  rows.reserve(rep.still_mismatched_rows.size() + rep.newly_introduced_rows.size());
  auto append_rows = [&](const std::vector<Glm5CausalRowDelta>& src) {
    for (const auto& r : src) {
      SigRow s;
      s.layer_id = r.layer_id;
      s.position = r.position;
      s.native_only = r.native_only_ids;
      s.oracle_only = r.oracle_only_ids;
      std::sort(s.native_only.begin(), s.native_only.end());
      std::sort(s.oracle_only.begin(), s.oracle_only.end());
      rows.push_back(std::move(s));
    }
  };
  append_rows(rep.still_mismatched_rows);
  append_rows(rep.newly_introduced_rows);
  std::sort(rows.begin(), rows.end());

  nlohmann::json arr = nlohmann::json::array();
  for (const auto& r : rows) {
    arr.push_back(nlohmann::json::array({r.layer_id, r.position, r.native_only, r.oracle_only}));
  }
  const std::string payload = arr.dump(-1);
  return sha256_to_hex(sha256_bytes(payload.data(), payload.size()));
}

nlohmann::ordered_json router_residual_stats_to_json(const Glm5RouterResidualStats& s) {
  return nlohmann::ordered_json{
      {"count", s.count},
      {"non_finite_count", s.non_finite_count},
      {"max_abs", s.max_abs},
      {"mean_abs", s.mean_abs},
      {"median_abs", s.median_abs},
      {"p99_abs", s.p99_abs},
  };
}

nlohmann::ordered_json expert_aligned_weight_residual_to_json(const Glm5ExpertAlignedWeightResidualStats& s) {
  return nlohmann::ordered_json{
      {"alignment_mode", "matched_expert_id"},
      {"total_rows", s.total_rows},
      {"exact_set_rows", s.exact_set_rows},
      {"internal_rank_swap_rows", s.internal_rank_swap_rows},
      {"mismatched_set_rows", s.mismatched_set_rows},
      {"total_slots", s.total_slots},
      {"matched_expert_pairs_count", s.matched_expert_pairs_count},
      {"unmatched_expert_slots_count", s.unmatched_expert_slots_count},
      {"all_matched_pairs_residual", router_residual_stats_to_json(s.all_matched_pairs_residual)},
      {"exact_set_rows_residual", router_residual_stats_to_json(s.exact_set_rows_residual)},
  };
}

nlohmann::ordered_json shared_router_audit_to_json(const Glm5SharedRouterAuditReport& rep) {
  nlohmann::ordered_json layers = nlohmann::ordered_json::array();
  for (const auto& l : rep.per_layer) {
    layers.push_back({
        {"moe_layer_idx", l.moe_layer_idx},
        {"layer_id", l.layer_id},
        {"is_first_moe_layer_diagnostic", l.is_first_moe_layer_diagnostic},
        {"total_rows", l.total_rows},
        {"exact_rows", l.exact_rows},
        {"exact_tie_rows", l.exact_tie_rows},
        {"boundary_flip_rows", l.boundary_flip_rows},
        {"unexplained_flip_rows", l.unexplained_flip_rows},
        {"biased_score_residual", router_residual_stats_to_json(l.biased_score_residual)},
        {"logit_residual", router_residual_stats_to_json(l.logit_residual)},
        {"rank_slot_weight_residual", router_residual_stats_to_json(l.rank_slot_weight_residual)},
        {"expert_id_aligned_weight_residual",
         expert_aligned_weight_residual_to_json(l.expert_id_aligned_weight_residual)},
    });
  }
  return nlohmann::ordered_json{
      {"implementation_label", rep.implementation_label},
      {"reference_label", rep.reference_label},
      {"routing_tie_rule", rep.routing_tie_rule},
      {"exact_tie_epsilon", rep.exact_tie_epsilon},
      {"boundary_margin_max", rep.boundary_margin_max},
      {"weight_error_metrics_declared_separately", true},
      {"rank_slot_weight_error_definition",
       "elementwise |got_w[slot] - ref_w[slot]| over top-k rank slots 0..k-1 (sensitive to internal rank swaps and boundary replacements)"},
      {"expert_id_aligned_weight_error_definition",
       "paired by exact expert_id intersection per row, reporting both all_matched_pairs_residual and exact_set_rows_residual alongside internal_rank_swap_rows and unmatched_expert_slots_count"},
      {"total_rows", rep.routing_audit.total_rows},
      {"exact_matched_rows", rep.routing_audit.exact_matched_rows},
      {"exact_match_rate", rep.routing_audit.exact_match_rate},
      {"exact_tie_rows", rep.routing_audit.exact_tie_rows},
      {"boundary_flip_rows", rep.routing_audit.boundary_flip_rows},
      {"unexplained_flip_rows", rep.routing_audit.unexplained_flip_rows},
      {"tie_resolved_match_rate", rep.routing_audit.tie_resolved_match_rate},
      {"first_moe_layer_diagnostic_exact_rate", rep.routing_audit.first_layer_exact_match_rate},
      {"first_moe_layer_diagnostic_tie_resolved_rate", rep.routing_audit.first_layer_tie_resolved_match_rate},
      {"overall_biased_score_residual", router_residual_stats_to_json(rep.overall_biased_score_residual)},
      {"overall_logit_residual", router_residual_stats_to_json(rep.overall_logit_residual)},
      {"overall_rank_slot_weight_residual", router_residual_stats_to_json(rep.overall_rank_slot_weight_residual)},
      {"overall_expert_id_aligned_weight_residual",
       expert_aligned_weight_residual_to_json(rep.overall_expert_id_aligned_weight_residual)},
      {"per_layer", layers},
  };
}

nlohmann::ordered_json causal_arm_audit_to_json(const Glm5CausalArmAuditReport& rep) {
  auto deltas_to_json = [](const std::vector<Glm5CausalRowDelta>& rows) {
    nlohmann::ordered_json arr = nlohmann::ordered_json::array();
    for (const auto& r : rows) {
      arr.push_back({
          {"layer_id", r.layer_id},
          {"moe_layer_idx", r.moe_layer_idx},
          {"position", r.position},
          {"control_status", r.control_status},
          {"arm_status", r.arm_status},
          {"native_only_ids", r.native_only_ids},
          {"oracle_only_ids", r.oracle_only_ids},
          {"row_max_score_abs_diff", r.row_max_score_abs_diff},
      });
    }
    return arr;
  };
  nlohmann::ordered_json sites = nlohmann::ordered_json::array();
  for (const auto& sp : rep.imposed_sites) {
    sites.push_back({{"layer_id", sp.first}, {"position", sp.second}});
  }
  nlohmann::ordered_json layers = nlohmann::ordered_json::array();
  for (const auto& ls : rep.per_layer) layers.push_back(moe_layer_routing_summary_to_json(ls));
  nlohmann::ordered_json positions = nlohmann::ordered_json::array();
  for (const auto& ps : rep.per_position) {
    positions.push_back({
        {"position", ps.position},
        {"total_layers", ps.total_layers},
        {"exact_layers", ps.exact_layers},
        {"exact_tie_layers", ps.exact_tie_layers},
        {"boundary_flip_layers", ps.boundary_flip_layers},
        {"unexplained_flip_layers", ps.unexplained_flip_layers},
        {"recovered_from_control_mismatch", ps.recovered_from_control_mismatch},
        {"still_mismatched", ps.still_mismatched},
        {"newly_introduced_mismatch", ps.newly_introduced_mismatch},
        {"biased_score_residual", router_residual_stats_to_json(ps.biased_score_residual)},
    });
  }
  return nlohmann::ordered_json{
      {"arm_id", rep.arm_id},
      {"intervention_family", rep.intervention_family},
      {"reference_label", rep.reference_label},
      {"control_arm_id", rep.control_arm_id},
      {"total_rows", rep.total_rows},
      {"imposed_sites_count", rep.imposed_sites_count},
      {"imposed_sites", sites},
      {"all_imposed_sites_matched_ref", rep.all_imposed_sites_matched_ref},
      {"free_rows_total", rep.free_rows_total},
      {"free_exact_rows", rep.free_exact_rows},
      {"free_exact_tie_rows", rep.free_exact_tie_rows},
      {"free_boundary_flip_rows", rep.free_boundary_flip_rows},
      {"free_unexplained_flip_rows", rep.free_unexplained_flip_rows},
      {"overall_biased_score_residual", router_residual_stats_to_json(rep.overall_biased_score_residual)},
      {"intervention_effect_vs_control",
       {
           {"control_arm_id", rep.control_arm_id},
           {"still_matched", rep.still_matched_count},
           {"recovered_from_control_mismatch", rep.recovered_from_control_mismatch_count},
           {"still_mismatched", rep.still_mismatched_count},
           {"newly_introduced_mismatch", rep.newly_introduced_mismatch_count},
           {"recovered_rows", deltas_to_json(rep.recovered_rows)},
           {"still_mismatched_rows", deltas_to_json(rep.still_mismatched_rows)},
           {"newly_introduced_rows", deltas_to_json(rep.newly_introduced_rows)},
       }},
      {"negative_control",
       {
           {"control_arm_id", rep.negative_control.control_arm_id},
           {"max_invariant_pos", rep.negative_control.max_invariant_pos},
           {"all_prefix_positions_bitwise_equal", rep.negative_control.all_prefix_positions_bitwise_equal},
           {"prefix_topk_diff_rows", rep.negative_control.prefix_topk_diff_rows},
           {"prefix_score_diff_elements", rep.negative_control.prefix_score_diff_elements},
           {"max_invariant_layer_id", rep.negative_control.max_invariant_layer_id},
           {"all_prefix_layers_bitwise_equal", rep.negative_control.all_prefix_layers_bitwise_equal},
           {"prefix_layer_topk_diff_rows", rep.negative_control.prefix_layer_topk_diff_rows},
           {"prefix_layer_score_diff_elements", rep.negative_control.prefix_layer_score_diff_elements},
           {"same_layer_invariant_layer_id", rep.negative_control.same_layer_invariant_layer_id},
           {"same_layer_free_positions_bitwise_equal",
            rep.negative_control.same_layer_free_positions_bitwise_equal},
           {"same_layer_free_topk_diff_rows", rep.negative_control.same_layer_free_topk_diff_rows},
           {"same_layer_free_score_diff_elements", rep.negative_control.same_layer_free_score_diff_elements},
           {"target_checked", rep.negative_control.target_checked},
           {"target_layer_id", rep.negative_control.target_layer_id},
           {"target_position", rep.negative_control.target_position},
           {"target_topk_bitwise_equal_vs_control", rep.negative_control.target_topk_bitwise_equal_vs_control},
           {"target_scores_bitwise_equal_vs_control", rep.negative_control.target_scores_bitwise_equal_vs_control},
           {"target_max_abs_diff_vs_control", rep.negative_control.target_max_abs_diff_vs_control},
           {"target_native_only_ids", rep.negative_control.target_native_only_ids},
           {"target_oracle_only_ids", rep.negative_control.target_oracle_only_ids},
           {"target_expected_id_diff_matched", rep.negative_control.target_expected_id_diff_matched},
       }},
      {"per_layer", layers},
      {"per_position", positions},
  };
}

nlohmann::ordered_json c5_l41_pos5_warrant_to_json(const Glm5C5L41Pos5WarrantDecision& d) {
  return nlohmann::ordered_json{
      {"warranted", d.warranted},
      {"c4_negative_controls_passed", d.c4_negative_controls_passed},
      {"c4_pos8_to_15_cascade_resolved", d.c4_pos8_to_15_cascade_resolved},
      {"c4_newly_introduced_zero_vs_c0", d.c4_newly_introduced_zero_vs_c0},
      {"c4_newly_introduced_zero_vs_c3", d.c4_newly_introduced_zero_vs_c3},
      {"c4_l41_pos5_present_with_expected_ids", d.c4_l41_pos5_present_with_expected_ids},
      {"c4_downstream_pos5_6_mismatch_present", d.c4_downstream_pos5_6_mismatch_present},
      {"c4_free_unexplained_total", d.c4_free_unexplained_total},
      {"c4_pos8_to_15_free_unexplained", d.c4_pos8_to_15_free_unexplained},
      {"c4_newly_introduced_vs_c0", d.c4_newly_introduced_vs_c0},
      {"c4_newly_introduced_vs_c3", d.c4_newly_introduced_vs_c3},
      {"c4_recovered_vs_c3", d.c4_recovered_vs_c3},
      {"downstream_pos5_6_sites_present", d.downstream_pos5_6_sites_present},
      {"decision_reason", d.decision_reason},
  };
}

}  // namespace ingine::glm5
