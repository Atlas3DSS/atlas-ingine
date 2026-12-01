// Standalone external-reference bundle exporter for GLM-5.3-Flash Phase 2 Stage 2B (#834).
// Links against pinned realugbun/llama.cpp@2eb2530ec4da95453e8ea7d68f937da174dfe799 and ingine_glm5_cpu.
// Produces SHA-256-bound reference_manifest.json + teacher-forced logits, MoE top-k routing + biased scores,
// 64-token greedy decode, and live tool/thinking teacher-forced logits + greedy decode.

#include "glm5/glm5_config.h"
#include "glm5/glm5_gate1_metrics.h"
#include "glm5/glm5_gate2_metrics.h"
#include "glm5/glm5_gguf.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

using namespace ingine::glm5;

std::string read_text_file(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open text file: " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

template <typename T>
void write_binary_atomic(const std::filesystem::path& path, const std::vector<T>& data) {
  std::filesystem::create_directories(path.parent_path());
  const auto tmp = path.string() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open output file: " + tmp);
    if (!data.empty()) {
      out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
    }
    out.flush();
    if (!out) throw std::runtime_error("write failed for: " + tmp);
  }
  std::filesystem::rename(tmp, path);
}

void write_json_atomic(const std::filesystem::path& path, const nlohmann::ordered_json& j) {
  std::filesystem::create_directories(path.parent_path());
  const auto tmp = path.string() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open json output: " + tmp);
    out << j.dump(2) << "\n";
    out.flush();
    if (!out) throw std::runtime_error("write failed for json: " + tmp);
  }
  std::filesystem::rename(tmp, path);
}

std::vector<std::int32_t> parse_csv_i32(std::string_view csv) {
  std::vector<std::int32_t> out;
  std::size_t start = 0;
  while (start < csv.size()) {
    const std::size_t comma = csv.find(',', start);
    const std::string tok(csv.substr(start, comma == std::string_view::npos ? csv.size() - start : comma - start));
    if (tok.empty()) throw std::invalid_argument("empty token in csv");
    out.push_back(static_cast<std::int32_t>(std::stoi(tok)));
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  return out;
}

bool is_lower_64_hex(std::string_view s) {
  if (s.size() != 64) return false;
  for (char c : s) {
    const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!ok) return false;
  }
  return true;
}

std::vector<std::int32_t> llama_tokenize_exact(const llama_vocab* vocab, const std::string& text) {
  const int n = -llama_tokenize(vocab, text.c_str(), static_cast<int>(text.size()), nullptr, 0, false, true);
  if (n < 0) throw std::runtime_error("llama_tokenize sizing failed");
  std::vector<llama_token> out(static_cast<std::size_t>(n));
  const int got = llama_tokenize(vocab, text.c_str(), static_cast<int>(text.size()), out.data(), n, false, true);
  if (got < 0) throw std::runtime_error("llama_tokenize failed");
  out.resize(static_cast<std::size_t>(got));
  return out;
}

struct MoeCaptureState {
  bool active = false;
  bool capture_ffn_norm = false;
  int n_layers = 0;
  int n_dense_lead = 0;
  int n_moe = 0;
  int n_embd = 0;
  int n_expert = 0;
  int k_used = 0;
  int probes = 0;
  int chunk_pos0 = 0;
  int chunk_len = 0;

  std::vector<std::int32_t> topk_out;    // [probes, n_moe, k_used]
  std::vector<float> biased_scores_out;  // [probes, n_moe, n_expert]
  std::vector<float> ffn_norm_out;       // [probes, n_moe, n_embd] (opt-in --export-ffn-norm)
  std::vector<float> logits_out;         // [probes, n_moe, n_expert] (opt-in --export-ffn-norm)
  std::vector<float> weights_out;        // [probes, n_moe, k_used] (opt-in --export-ffn-norm, final scaled/normed weights)
  std::vector<std::uint8_t> topk_seen;   // [probes * n_moe]
  std::vector<std::uint8_t> score_seen;  // [probes * n_moe]
  std::vector<std::uint8_t> ffn_norm_seen;
  std::vector<std::uint8_t> logits_seen;
  std::vector<std::uint8_t> weights_seen;
  std::vector<std::uint8_t> weights_rank;  // 1=raw, 2=norm, 3=scaled (highest wins)
  std::vector<std::uint8_t> scratch;
  std::string error;

  void init(int nl, int nd, int h, int ne, int ku, int pr, bool export_ffn_norm) {
    capture_ffn_norm = export_ffn_norm;
    n_layers = nl;
    n_dense_lead = nd;
    n_moe = nl - nd;
    n_embd = h;
    n_expert = ne;
    k_used = ku;
    probes = pr;
    topk_out.assign(static_cast<std::size_t>(pr) * n_moe * ku, -1);
    biased_scores_out.assign(static_cast<std::size_t>(pr) * n_moe * ne, std::numeric_limits<float>::quiet_NaN());
    topk_seen.assign(static_cast<std::size_t>(pr) * n_moe, 0);
    score_seen.assign(static_cast<std::size_t>(pr) * n_moe, 0);
    if (capture_ffn_norm) {
      ffn_norm_out.assign(static_cast<std::size_t>(pr) * n_moe * h, std::numeric_limits<float>::quiet_NaN());
      logits_out.assign(static_cast<std::size_t>(pr) * n_moe * ne, std::numeric_limits<float>::quiet_NaN());
      weights_out.assign(static_cast<std::size_t>(pr) * n_moe * ku, std::numeric_limits<float>::quiet_NaN());
      ffn_norm_seen.assign(static_cast<std::size_t>(pr) * n_moe, 0);
      logits_seen.assign(static_cast<std::size_t>(pr) * n_moe, 0);
      weights_seen.assign(static_cast<std::size_t>(pr) * n_moe, 0);
      weights_rank.assign(static_cast<std::size_t>(pr) * n_moe, 0);
    }
  }
};

bool parse_layer_suffix(const char* name, std::string_view prefix, int& out_layer) {
  const std::string_view sv(name ? name : "");
  if (sv.size() <= prefix.size() || sv.compare(0, prefix.size(), prefix) != 0) return false;
  const std::string_view tail = sv.substr(prefix.size());
  int val = 0;
  for (char c : tail) {
    if (c < '0' || c > '9') return false;
    val = val * 10 + (c - '0');
  }
  out_layer = val;
  return true;
}

bool moe_cb_eval(struct ggml_tensor* t, bool ask, void* user_data) {
  auto* st = static_cast<MoeCaptureState*>(user_data);
  if (!st || !st->active) return ask ? false : true;
  if (st->chunk_pos0 >= st->probes) return ask ? false : true;

  int layer = -1;
  bool is_topk = parse_layer_suffix(t->name, "ffn_moe_topk-", layer);
  bool is_scores = !is_topk && parse_layer_suffix(t->name, "ffn_moe_probs_biased-", layer);
  bool is_ffn_norm = st->capture_ffn_norm && !is_topk && !is_scores && parse_layer_suffix(t->name, "ffn_norm-", layer);
  bool is_logits = st->capture_ffn_norm && !is_topk && !is_scores && !is_ffn_norm &&
                   parse_layer_suffix(t->name, "ffn_moe_logits-", layer);
  std::uint8_t wt_rank = 0;
  if (st->capture_ffn_norm && !is_topk && !is_scores && !is_ffn_norm && !is_logits) {
    if (parse_layer_suffix(t->name, "ffn_moe_weights_scaled-", layer)) {
      wt_rank = 3;
    } else if (parse_layer_suffix(t->name, "ffn_moe_weights_norm-", layer)) {
      wt_rank = 2;
    } else if (parse_layer_suffix(t->name, "ffn_moe_weights-", layer)) {
      wt_rank = 1;
    }
  }
  if (!is_topk && !is_scores && !is_ffn_norm && !is_logits && wt_rank == 0) return ask ? false : true;
  if (layer < st->n_dense_lead || layer >= st->n_layers) return ask ? false : true;
  if (ask) return true;

  const int moe_idx = layer - st->n_dense_lead;
  const bool is_host = ggml_backend_buffer_is_host(t->buffer);
  const std::size_t nbytes = ggml_nbytes(t);
  const std::uint8_t* raw = nullptr;
  if (is_host) {
    raw = static_cast<const std::uint8_t*>(t->data);
  } else {
    st->scratch.resize(nbytes);
    ggml_backend_tensor_get(t, st->scratch.data(), 0, nbytes);
    raw = st->scratch.data();
  }

  const int rows_in_chunk =
      (wt_rank != 0 && t->ne[0] == 1 && t->ne[1] == st->k_used) ? static_cast<int>(t->ne[2]) : static_cast<int>(t->ne[1]);
  const int take = std::min(rows_in_chunk, st->probes - st->chunk_pos0);
  if (is_topk) {
    if (t->type != GGML_TYPE_I32 || t->ne[0] != st->k_used) {
      st->error = "unexpected ffn_moe_topk shape/type on layer " + std::to_string(layer);
      return false;
    }
    for (int r = 0; r < take; ++r) {
      const int pos = st->chunk_pos0 + r;
      const std::size_t dst_off =
          (static_cast<std::size_t>(pos) * st->n_moe + static_cast<std::size_t>(moe_idx)) * st->k_used;
      const std::uint8_t* row_ptr = raw + static_cast<std::size_t>(r) * t->nb[1];
      for (int k = 0; k < st->k_used; ++k) {
        std::int32_t v = -1;
        std::memcpy(&v, row_ptr + static_cast<std::size_t>(k) * t->nb[0], sizeof(v));
        st->topk_out[dst_off + k] = v;
      }
      st->topk_seen[static_cast<std::size_t>(pos) * st->n_moe + static_cast<std::size_t>(moe_idx)] = 1;
    }
  } else if (is_scores) {
    if (t->type != GGML_TYPE_F32 || t->ne[0] != st->n_expert) {
      st->error = "unexpected ffn_moe_probs_biased shape/type on layer " + std::to_string(layer);
      return false;
    }
    for (int r = 0; r < take; ++r) {
      const int pos = st->chunk_pos0 + r;
      const std::size_t dst_off =
          (static_cast<std::size_t>(pos) * st->n_moe + static_cast<std::size_t>(moe_idx)) * st->n_expert;
      const std::uint8_t* row_ptr = raw + static_cast<std::size_t>(r) * t->nb[1];
      for (int e = 0; e < st->n_expert; ++e) {
        float v = 0.0f;
        std::memcpy(&v, row_ptr + static_cast<std::size_t>(e) * t->nb[0], sizeof(v));
        st->biased_scores_out[dst_off + e] = v;
      }
      st->score_seen[static_cast<std::size_t>(pos) * st->n_moe + static_cast<std::size_t>(moe_idx)] = 1;
    }
  } else if (is_ffn_norm) {
    if (t->type != GGML_TYPE_F32 || t->ne[0] != st->n_embd) {
      st->error = "unexpected ffn_norm shape/type on layer " + std::to_string(layer);
      return false;
    }
    for (int r = 0; r < take; ++r) {
      const int pos = st->chunk_pos0 + r;
      const std::size_t dst_off =
          (static_cast<std::size_t>(pos) * st->n_moe + static_cast<std::size_t>(moe_idx)) * st->n_embd;
      const std::uint8_t* row_ptr = raw + static_cast<std::size_t>(r) * t->nb[1];
      for (int d = 0; d < st->n_embd; ++d) {
        float v = 0.0f;
        std::memcpy(&v, row_ptr + static_cast<std::size_t>(d) * t->nb[0], sizeof(v));
        st->ffn_norm_out[dst_off + d] = v;
      }
      st->ffn_norm_seen[static_cast<std::size_t>(pos) * st->n_moe + static_cast<std::size_t>(moe_idx)] = 1;
    }
  } else if (is_logits) {
    if (t->type != GGML_TYPE_F32 || t->ne[0] != st->n_expert) {
      st->error = "unexpected ffn_moe_logits shape/type on layer " + std::to_string(layer);
      return false;
    }
    for (int r = 0; r < take; ++r) {
      const int pos = st->chunk_pos0 + r;
      const std::size_t dst_off =
          (static_cast<std::size_t>(pos) * st->n_moe + static_cast<std::size_t>(moe_idx)) * st->n_expert;
      const std::uint8_t* row_ptr = raw + static_cast<std::size_t>(r) * t->nb[1];
      for (int e = 0; e < st->n_expert; ++e) {
        float v = 0.0f;
        std::memcpy(&v, row_ptr + static_cast<std::size_t>(e) * t->nb[0], sizeof(v));
        st->logits_out[dst_off + e] = v;
      }
      st->logits_seen[static_cast<std::size_t>(pos) * st->n_moe + static_cast<std::size_t>(moe_idx)] = 1;
    }
  } else {
    const bool is_3d = (t->ne[0] == 1 && t->ne[1] == st->k_used);
    const bool is_2d = (t->ne[0] == st->k_used);
    if (t->type != GGML_TYPE_F32 || (!is_3d && !is_2d)) {
      st->error = "unexpected ffn_moe_weights shape/type on layer " + std::to_string(layer);
      return false;
    }
    for (int r = 0; r < take; ++r) {
      const int pos = st->chunk_pos0 + r;
      const std::size_t flat_idx = static_cast<std::size_t>(pos) * st->n_moe + static_cast<std::size_t>(moe_idx);
      if (wt_rank < st->weights_rank[flat_idx]) continue;
      const std::size_t dst_off = flat_idx * st->k_used;
      const std::uint8_t* row_ptr = raw + static_cast<std::size_t>(r) * (is_3d ? t->nb[2] : t->nb[1]);
      const std::size_t k_stride = is_3d ? t->nb[1] : t->nb[0];
      for (int k = 0; k < st->k_used; ++k) {
        float v = 0.0f;
        std::memcpy(&v, row_ptr + static_cast<std::size_t>(k) * k_stride, sizeof(v));
        st->weights_out[dst_off + k] = v;
      }
      st->weights_seen[flat_idx] = 1;
      st->weights_rank[flat_idx] = wt_rank;
    }
  }
  return true;
}

std::int32_t greedy_argmax(const float* logits, int vocab_size) {
  std::int32_t best_id = 0;
  float best_v = -std::numeric_limits<float>::infinity();
  for (int v = 0; v < vocab_size; ++v) {
    const float x = logits[v];
    if (!std::isfinite(x)) {
      throw std::runtime_error("non-finite logit encountered during oracle greedy decode at token " + std::to_string(v));
    }
    if (v == 0 || x > best_v) {
      best_v = x;
      best_id = v;
    }
  }
  return best_id;
}

void run_teacher_forced(llama_context* ctx, const std::vector<std::int32_t>& tokens, int n_batch, int vocab_size,
                        MoeCaptureState* cap, std::vector<float>& out_logits_prev) {
  llama_memory_clear(llama_get_memory(ctx), true);
  const int n_tok = static_cast<int>(tokens.size());
  const int n_prev = n_tok - 1;
  out_logits_prev.assign(static_cast<std::size_t>(n_prev) * static_cast<std::size_t>(vocab_size), 0.0f);

  llama_batch batch = llama_batch_init(n_batch, 0, 1);
  int done = 0;
  while (done < n_tok) {
    const int chunk = std::min(n_batch, n_tok - done);
    batch.n_tokens = chunk;
    for (int i = 0; i < chunk; ++i) {
      batch.token[i] = tokens[static_cast<std::size_t>(done + i)];
      batch.pos[i] = done + i;
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = 1;
    }
    if (cap != nullptr) {
      cap->active = (done < cap->probes);
      cap->chunk_pos0 = done;
      cap->chunk_len = chunk;
    }
    const int rc = llama_decode(ctx, batch);
    if (cap != nullptr) {
      cap->active = false;
      if (!cap->error.empty()) {
        llama_batch_free(batch);
        throw std::runtime_error("cb_eval error: " + cap->error);
      }
    }
    if (rc != 0) {
      llama_batch_free(batch);
      throw std::runtime_error("llama_decode failed during teacher_forced rc=" + std::to_string(rc));
    }
    for (int i = 0; i < chunk; ++i) {
      const int pos = done + i;
      if (pos < n_prev) {
        const float* row = llama_get_logits_ith(ctx, i);
        if (!row) {
          llama_batch_free(batch);
          throw std::runtime_error("llama_get_logits_ith returned null at pos " + std::to_string(pos));
        }
        std::memcpy(out_logits_prev.data() + static_cast<std::size_t>(pos) * vocab_size, row,
                    static_cast<std::size_t>(vocab_size) * sizeof(float));
      }
    }
    done += chunk;
  }
  llama_batch_free(batch);
}

std::vector<std::int32_t> run_greedy_decode(llama_context* ctx, const std::vector<std::int32_t>& prompt, int n_batch,
                                            int vocab_size, int max_new_tokens,
                                            const std::unordered_set<std::int32_t>& stop_ids, bool stop_on_eos,
                                            int capture_logits_steps = 0,
                                            std::vector<float>* out_step_logits = nullptr,
                                            std::vector<int>* out_prefill_chunks = nullptr) {
  llama_memory_clear(llama_get_memory(ctx), true);
  const int n_prompt = static_cast<int>(prompt.size());
  llama_batch batch = llama_batch_init(n_batch, 0, 1);

  if (out_prefill_chunks != nullptr) {
    out_prefill_chunks->clear();
  }
  int done = 0;
  while (done < n_prompt) {
    const int chunk = std::min(n_batch, n_prompt - done);
    if (out_prefill_chunks != nullptr) {
      out_prefill_chunks->push_back(chunk);
    }
    batch.n_tokens = chunk;
    for (int i = 0; i < chunk; ++i) {
      batch.token[i] = prompt[static_cast<std::size_t>(done + i)];
      batch.pos[i] = done + i;
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = (done + i == n_prompt - 1) ? 1 : 0;
    }
    if (llama_decode(ctx, batch) != 0) {
      llama_batch_free(batch);
      throw std::runtime_error("llama_decode failed during greedy prefill");
    }
    done += chunk;
  }

  std::vector<std::int32_t> generated;
  generated.reserve(static_cast<std::size_t>(max_new_tokens));
  if (out_step_logits != nullptr && capture_logits_steps > 0) {
    out_step_logits->assign(static_cast<std::size_t>(capture_logits_steps) * static_cast<std::size_t>(vocab_size),
                            std::numeric_limits<float>::quiet_NaN());
  }
  int cur_pos = n_prompt;
  const float* cur_logits = llama_get_logits_ith(ctx, (n_prompt - 1) % n_batch);
  // Note: llama_get_logits_ith(ctx, -1) gets the last token's logits reliably across chunks.
  cur_logits = llama_get_logits_ith(ctx, -1);
  if (!cur_logits) {
    llama_batch_free(batch);
    throw std::runtime_error("llama_get_logits_ith(-1) null after greedy prefill");
  }

  for (int step = 0; step < max_new_tokens; ++step) {
    const std::int32_t next_tok = greedy_argmax(cur_logits, vocab_size);
    if (out_step_logits != nullptr && step < capture_logits_steps) {
      float* dst = out_step_logits->data() + static_cast<std::size_t>(step) * static_cast<std::size_t>(vocab_size);
      std::memcpy(dst, cur_logits, static_cast<std::size_t>(vocab_size) * sizeof(float));
      if (greedy_argmax(dst, vocab_size) != next_tok) {
        llama_batch_free(batch);
        throw std::runtime_error("captured greedy decode logit row argmax mismatch at step " + std::to_string(step));
      }
    }
    generated.push_back(next_tok);
    if (stop_on_eos && stop_ids.count(next_tok) > 0) {
      break;
    }
    if (step + 1 == max_new_tokens) break;
    batch.n_tokens = 1;
    batch.token[0] = next_tok;
    batch.pos[0] = cur_pos++;
    batch.n_seq_id[0] = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0] = 1;
    if (llama_decode(ctx, batch) != 0) {
      llama_batch_free(batch);
      throw std::runtime_error("llama_decode failed during greedy step " + std::to_string(step));
    }
    cur_logits = llama_get_logits_ith(ctx, -1);
    if (!cur_logits) {
      llama_batch_free(batch);
      throw std::runtime_error("llama_get_logits_ith(-1) null at step " + std::to_string(step));
    }
  }
  llama_batch_free(batch);
  return generated;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::filesystem::path contract_pin_path;
    std::filesystem::path model_path;
    std::filesystem::path output_dir;
    std::filesystem::path synthetic_gguf_path;
    int n_gpu_layers = 999;
    int n_threads = 8;
    int override_n_ctx = 0;
    int override_n_batch = 0;
    int override_probes = 0;
    int override_greedy_prefix = 0;
    int override_greedy_decode = 0;
    int override_tt_decode = 0;
    std::string synthetic_nl_csv;
    std::string synthetic_tt_csv;
    std::string runtime_id_override;
    std::string oracle_rev_override;
    bool export_ffn_norm = false;
    bool nl_only = false;
    bool skip_tool_thinking = false;
    bool no_mmap = false;
    std::filesystem::path export_greedy_decode_logits_path;
    int greedy_decode_logits_steps = 15;
    std::vector<std::int32_t> expect_greedy_prefix_tokens;
    std::string expect_greedy_common_seq_sha256;
    std::string expect_greedy_64tok_sha256;

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--contract-pin" && i + 1 < argc) {
        contract_pin_path = argv[++i];
      } else if (arg == "--model" && i + 1 < argc) {
        model_path = argv[++i];
      } else if (arg == "--output-dir" && i + 1 < argc) {
        output_dir = argv[++i];
      } else if (arg == "--synthetic-gguf" && i + 1 < argc) {
        synthetic_gguf_path = argv[++i];
      } else if (arg == "--n-gpu-layers" && i + 1 < argc) {
        n_gpu_layers = std::stoi(argv[++i]);
      } else if (arg == "--threads" && i + 1 < argc) {
        n_threads = std::stoi(argv[++i]);
      } else if (arg == "--n-ctx" && i + 1 < argc) {
        override_n_ctx = std::stoi(argv[++i]);
      } else if (arg == "--n-batch" && i + 1 < argc) {
        override_n_batch = std::stoi(argv[++i]);
      } else if (arg == "--routing-probes" && i + 1 < argc) {
        override_probes = std::stoi(argv[++i]);
      } else if (arg == "--greedy-prefix-tokens" && i + 1 < argc) {
        override_greedy_prefix = std::stoi(argv[++i]);
      } else if (arg == "--greedy-decode-tokens" && i + 1 < argc) {
        override_greedy_decode = std::stoi(argv[++i]);
      } else if (arg == "--tt-decode-tokens" && i + 1 < argc) {
        override_tt_decode = std::stoi(argv[++i]);
      } else if (arg == "--synthetic-nl-ids" && i + 1 < argc) {
        synthetic_nl_csv = argv[++i];
      } else if (arg == "--synthetic-tt-ids" && i + 1 < argc) {
        synthetic_tt_csv = argv[++i];
      } else if (arg == "--runtime-id" && i + 1 < argc) {
        runtime_id_override = argv[++i];
      } else if (arg == "--oracle-revision" && i + 1 < argc) {
        oracle_rev_override = argv[++i];
      } else if (arg == "--export-ffn-norm") {
        export_ffn_norm = true;
      } else if (arg == "--nl-only") {
        nl_only = true;
      } else if (arg == "--skip-tool-thinking") {
        skip_tool_thinking = true;
      } else if (arg == "--no-mmap") {
        no_mmap = true;
      } else if (arg == "--export-greedy-decode-logits" && i + 1 < argc) {
        export_greedy_decode_logits_path = argv[++i];
      } else if (arg == "--greedy-decode-logits-steps" && i + 1 < argc) {
        greedy_decode_logits_steps = std::stoi(argv[++i]);
      } else if (arg == "--expect-greedy-prefix-tokens" && i + 1 < argc) {
        expect_greedy_prefix_tokens = parse_csv_i32(argv[++i]);
      } else if (arg == "--expect-greedy-common-seq-sha256" && i + 1 < argc) {
        expect_greedy_common_seq_sha256 = argv[++i];
      } else if (arg == "--expect-greedy-64tok-sha256" && i + 1 < argc) {
        expect_greedy_64tok_sha256 = argv[++i];
      } else {
        std::cerr << "Unknown argument: " << arg << "\n";
        return 2;
      }
    }

    if (output_dir.empty()) {
      std::cerr << "--output-dir is required\n";
      return 2;
    }
    const bool is_synthetic = !synthetic_gguf_path.empty();
    if (!is_synthetic && (contract_pin_path.empty() || model_path.empty())) {
      std::cerr << "Either --synthetic-gguf OR (--contract-pin AND --model) is required\n";
      return 2;
    }
    if (!export_greedy_decode_logits_path.empty() && nl_only) {
      std::cerr << "--export-greedy-decode-logits cannot be combined with --nl-only\n";
      return 2;
    }
    if (greedy_decode_logits_steps <= 0) {
      std::cerr << "--greedy-decode-logits-steps must be positive\n";
      return 2;
    }
    if (!expect_greedy_common_seq_sha256.empty() && !is_lower_64_hex(expect_greedy_common_seq_sha256)) {
      std::cerr << "Invalid --expect-greedy-common-seq-sha256 (expected 64-char lowercase hex)\n";
      return 2;
    }
    if (!expect_greedy_64tok_sha256.empty() && !is_lower_64_hex(expect_greedy_64tok_sha256)) {
      std::cerr << "Invalid --expect-greedy-64tok-sha256 (expected 64-char lowercase hex)\n";
      return 2;
    }

    std::filesystem::create_directories(output_dir);

    std::string runtime_id = "realugbun/llama.cpp@2eb2530ec4da95453e8ea7d68f937da174dfe799";
    std::string oracle_repo = "https://github.com/realugbun/llama.cpp.git";
    std::string oracle_revision = "2eb2530ec4da95453e8ea7d68f937da174dfe799";
    std::string tokenizer_sha256;
    std::string chat_template_sha256;
    std::string nl_prompt_text_sha256;
    std::string tt_prompt_text_sha256;
    std::string routing_tie_rule = "unordered_topk_set_with_verified_tie_audit_v1";
    double routing_tie_epsilon = 1e-6;
    double routing_tie_margin_max = 1e-4;

    int n_ctx = 512;
    int n_batch = 64;
    int probes = 16;
    int greedy_prefix_tokens = 65;
    int greedy_decode_tokens = 64;
    int tt_decode_max = 128;

    std::vector<std::int32_t> nl_ids;
    std::string nl_text;
    std::vector<std::int32_t> tt_ids;
    std::string tt_text;
    std::vector<std::int32_t> tt_prefill_ids;
    std::vector<std::int32_t> tt_stop_ids;
    std::filesystem::path llama_entry_gguf;
    std::string checkpoint_manifest_sha256;
    Glm5Config cfg;

    if (!is_synthetic) {
      const nlohmann::json pin = nlohmann::json::parse(read_text_file(contract_pin_path));
      const std::filesystem::path fix_base = contract_pin_path.parent_path();

      const auto& mj = pin.at("model");
      Glm5Phase2PinProfile prof;
      prof.profile_name = mj.at("profile_key").get<std::string>();
      prof.hf_repo = mj.at("hf_repo").get<std::string>();
      prof.revision = mj.at("revision").get<std::string>();
      for (const auto& sj : mj.at("shards")) {
        Glm5Phase2PinShard sh;
        sh.filename = sj.at("filename").get<std::string>();
        sh.byte_size = sj.at("byte_size").get<std::uint64_t>();
        sh.sha256_hex = sj.at("sha256").get<std::string>();
        sh.sha256 = sha256_from_hex(sh.sha256_hex);
        prof.shards.push_back(std::move(sh));
      }

      Glm5GgufSet gguf_set(model_path);
      const auto verified_msha = prof.verify_gguf_set(gguf_set);
      checkpoint_manifest_sha256 = sha256_to_hex(verified_msha);
      const std::string exp_msha = mj.at("expected_manifest_sha256").get<std::string>();
      if (checkpoint_manifest_sha256 != exp_msha) {
        throw std::runtime_error("Model manifest SHA-256 mismatch: got=" + checkpoint_manifest_sha256 +
                                 " expected=" + exp_msha);
      }
      cfg = Glm5Config::from_gguf_metadata(gguf_set.metadata());
      llama_entry_gguf = gguf_set.shards().front().path();

      const auto& tj = pin.at("tokenizer");
      tokenizer_sha256 = tj.at("tokenizer_json_sha256").get<std::string>();
      chat_template_sha256 = tj.at("chat_template_sha256").get<std::string>();

      const auto& oj = pin.at("oracle");
      oracle_repo = oj.at("repo").get<std::string>();
      oracle_revision = oj.at("revision").get<std::string>();
      runtime_id = oj.at("runtime_id").get<std::string>();
      const auto& ep = oj.at("eval_params");
      n_ctx = ep.at("n_ctx").get<int>();
      n_batch = ep.at("n_batch").get<int>();

      const auto& rt = pin.at("routing_tie_rules");
      routing_tie_rule = rt.at("rule_id").get<std::string>();
      routing_tie_epsilon = rt.at("exact_tie_epsilon").get<double>();
      routing_tie_margin_max = rt.at("boundary_margin_max").get<double>();
      probes = rt.at("moe_routing_probes_checked").get<int>();

      const auto& nlc = pin.at("nl_case");
      const auto nl_txt_p = fix_base / nlc.at("prompt_text_file").get<std::string>();
      const auto nl_ids_p = fix_base / nlc.at("prompt_ids_file").get<std::string>();
      nl_prompt_text_sha256 = sha256_to_hex(sha256_file(nl_txt_p));
      if (nl_prompt_text_sha256 != nlc.at("prompt_text_sha256").get<std::string>()) {
        throw std::runtime_error("NL prompt text SHA-256 mismatch against contract pin");
      }
      if (sha256_to_hex(sha256_file(nl_ids_p)) != nlc.at("prompt_ids_sha256").get<std::string>()) {
        throw std::runtime_error("NL prompt_ids SHA-256 mismatch against contract pin");
      }
      nl_text = read_text_file(nl_txt_p);
      nl_ids = read_i32_file_strict(nl_ids_p, nlc.at("prompt_ids_count").get<std::size_t>());
      greedy_prefix_tokens = nlc.at("greedy_prefix_tokens").get<int>();
      greedy_decode_tokens = nlc.at("greedy_decode_tokens").get<int>();

      const auto& ttc = pin.at("tool_thinking_case");
      const auto tt_txt_p = fix_base / ttc.at("prompt_text_file").get<std::string>();
      const auto tt_ids_p = fix_base / ttc.at("prompt_ids_file").get<std::string>();
      tt_prompt_text_sha256 = sha256_to_hex(sha256_file(tt_txt_p));
      if (tt_prompt_text_sha256 != ttc.at("prompt_text_sha256").get<std::string>()) {
        throw std::runtime_error("Tool/thinking prompt text SHA-256 mismatch against contract pin");
      }
      if (sha256_to_hex(sha256_file(tt_ids_p)) != ttc.at("prompt_ids_sha256").get<std::string>()) {
        throw std::runtime_error("Tool/thinking prompt_ids SHA-256 mismatch against contract pin");
      }
      tt_text = read_text_file(tt_txt_p);
      tt_ids = read_i32_file_strict(tt_ids_p, ttc.at("prompt_ids_count").get<std::size_t>());
      tt_prefill_ids = ttc.at("prefill_ids").get<std::vector<std::int32_t>>();
      tt_stop_ids = ttc.at("stop_ids").get<std::vector<std::int32_t>>();
      tt_decode_max = ttc.at("decode_max_tokens").get<int>();
    } else {
      Glm5GgufSet gguf_set(synthetic_gguf_path);
      const auto digests = gguf_set.compute_shard_digests();
      std::map<std::string, std::array<std::uint8_t, 32>> dmap;
      for (const auto& d : digests) dmap.emplace(d.filename, d.sha256);
      checkpoint_manifest_sha256 = sha256_to_hex(gguf_set.verify_digests(dmap));
      cfg = Glm5Config::from_gguf_metadata(gguf_set.metadata());
      llama_entry_gguf = gguf_set.shards().front().path();
      n_ctx = 256;
      n_batch = 32;
      probes = 4;
      greedy_prefix_tokens = 8;
      greedy_decode_tokens = 64;
      tt_decode_max = 16;
      nl_ids = synthetic_nl_csv.empty() ? std::vector<std::int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
                                        : parse_csv_i32(synthetic_nl_csv);
      tt_ids = synthetic_tt_csv.empty() ? std::vector<std::int32_t>{2, 4, 6, 8, 10, 12, 14, 16}
                                        : parse_csv_i32(synthetic_tt_csv);
      tt_prefill_ids = {};
      tt_stop_ids = {};
      tokenizer_sha256 = std::string(64, '0');
      chat_template_sha256 = std::string(64, '0');
    }

    if (override_n_ctx > 0) n_ctx = override_n_ctx;
    if (override_n_batch > 0) n_batch = override_n_batch;
    if (override_probes > 0) probes = override_probes;
    if (override_greedy_prefix > 0) greedy_prefix_tokens = override_greedy_prefix;
    if (override_greedy_decode > 0) greedy_decode_tokens = override_greedy_decode;
    if (override_tt_decode > 0) tt_decode_max = override_tt_decode;
    if (!runtime_id_override.empty()) runtime_id = runtime_id_override;
    if (!oracle_rev_override.empty()) oracle_revision = oracle_rev_override;

    if (!export_greedy_decode_logits_path.empty()) {
      if (greedy_decode_logits_steps > greedy_decode_tokens) {
        throw std::invalid_argument("--greedy-decode-logits-steps (" + std::to_string(greedy_decode_logits_steps) +
                                    ") exceeds greedy_decode_tokens (" + std::to_string(greedy_decode_tokens) + ")");
      }
      if (static_cast<int>(expect_greedy_prefix_tokens.size()) > greedy_decode_tokens) {
        throw std::invalid_argument("--expect-greedy-prefix-tokens length exceeds greedy_decode_tokens");
      }
      if (!expect_greedy_prefix_tokens.empty() && !expect_greedy_common_seq_sha256.empty()) {
        std::vector<std::int32_t> pre_seq(nl_ids.begin(), nl_ids.begin() + greedy_prefix_tokens);
        pre_seq.insert(pre_seq.end(), expect_greedy_prefix_tokens.begin(), expect_greedy_prefix_tokens.end());
        const std::string pre_sha = sha256_to_hex(sha256_bytes(pre_seq.data(), pre_seq.size() * sizeof(std::int32_t)));
        if (pre_sha != expect_greedy_common_seq_sha256) {
          throw std::invalid_argument("Upfront --expect-greedy-common-seq-sha256 mismatch: computed=" + pre_sha +
                                      " expected=" + expect_greedy_common_seq_sha256);
        }
      }
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.load_mtp = false;
    if (no_mmap) {
      mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    }
    llama_model_kv_override synth_kv_overrides[2]{};
    if (is_synthetic) {
      synth_kv_overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
      std::strncpy(synth_kv_overrides[0].key, "glm5-next.context_length", sizeof(synth_kv_overrides[0].key) - 1);
      synth_kv_overrides[0].val_i64 = static_cast<int64_t>(n_ctx);
      synth_kv_overrides[1].key[0] = '\0';
      mparams.kv_overrides = synth_kv_overrides;
    }
    llama_model* model = llama_model_load_from_file(llama_entry_gguf.c_str(), mparams);
    if (!model) {
      llama_backend_free();
      throw std::runtime_error("llama_model_load_from_file failed for: " + llama_entry_gguf.string());
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int llama_vocab_n = llama_vocab_n_tokens(vocab);
    if (llama_vocab_n != cfg.vocab_size) {
      std::cerr << "NOTE: llama_vocab_n_tokens=" << llama_vocab_n << " cfg.vocab_size=" << cfg.vocab_size << "\n";
    }

    if (!is_synthetic) {
      const auto got_nl = llama_tokenize_exact(vocab, nl_text);
      if (got_nl != nl_ids) {
        llama_model_free(model);
        llama_backend_free();
        throw std::runtime_error("Loaded GGUF vocab tokenization of NL prompt does not match frozen nl_prompt_ids.i32");
      }
      const auto got_tt = llama_tokenize_exact(vocab, tt_text);
      if (got_tt != tt_ids) {
        llama_model_free(model);
        llama_backend_free();
        throw std::runtime_error("Loaded GGUF vocab tokenization of tool/thinking prompt does not match frozen tool_thinking_prompt_ids.i32");
      }
      std::cout << "glm5_stage2b_ref_export: GGUF vocab verified 100% token-exact on NL (" << nl_ids.size()
                << " tok) and tool/thinking (" << tt_ids.size() << " tok)\n";
    }

    MoeCaptureState cap;
    cap.init(cfg.n_layers, cfg.n_layer_dense_lead, cfg.n_embd, cfg.n_expert, cfg.n_expert_used, probes, export_ffn_norm);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(n_batch);
    cparams.n_seq_max = 1;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = is_synthetic ? GGML_TYPE_F32 : GGML_TYPE_BF16;
    cparams.type_v = is_synthetic ? GGML_TYPE_F32 : GGML_TYPE_BF16;
    cparams.offload_kqv = (n_gpu_layers > 0);
    cparams.cb_eval = moe_cb_eval;
    cparams.cb_eval_user_data = &cap;

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
      llama_model_free(model);
      llama_backend_free();
      throw std::runtime_error("llama_init_from_model failed");
    }

    // Pass 1: NL teacher-forced logits + MoE top-k routing + biased router scores (+ opt-in ffn_norm/logits/weights)
    std::vector<float> nl_logits_prev;
    run_teacher_forced(ctx, nl_ids, n_batch, cfg.vocab_size, &cap, nl_logits_prev);

    // Verify every single probed (pos, moe_layer) was captured cleanly by cb_eval!
    for (std::size_t idx = 0; idx < cap.topk_seen.size(); ++idx) {
      if (cap.topk_seen[idx] == 0 || cap.score_seen[idx] == 0) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        throw std::runtime_error("Incomplete MoE cb_eval capture at flat index " + std::to_string(idx));
      }
      if (export_ffn_norm && (cap.ffn_norm_seen[idx] == 0 || cap.logits_seen[idx] == 0 || cap.weights_seen[idx] == 0)) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        throw std::runtime_error("Incomplete --export-ffn-norm cb_eval capture at flat index " + std::to_string(idx));
      }
    }

    std::vector<std::int32_t> nl_greedy;
    std::vector<float> nl_greedy_step_logits;
    std::vector<int> nl_greedy_prefill_chunks;
    std::vector<float> tt_logits_prev;
    std::vector<std::int32_t> tt_greedy;
    const int capture_decode_steps =
        (!nl_only && !export_greedy_decode_logits_path.empty()) ? greedy_decode_logits_steps : 0;
    if (!nl_only) {
      // Pass 2: NL 64-token greedy decode from first greedy_prefix_tokens tokens
      const std::vector<std::int32_t> nl_prefix(nl_ids.begin(), nl_ids.begin() + greedy_prefix_tokens);
      nl_greedy = run_greedy_decode(ctx, nl_prefix, n_batch, cfg.vocab_size, greedy_decode_tokens, {}, false,
                                    capture_decode_steps,
                                    capture_decode_steps > 0 ? &nl_greedy_step_logits : nullptr,
                                    &nl_greedy_prefill_chunks);

      if (!skip_tool_thinking) {
        // Pass 3: Live tool/thinking teacher-forced logits + greedy decode (with stop tokens)
        run_teacher_forced(ctx, tt_ids, n_batch, cfg.vocab_size, nullptr, tt_logits_prev);
        std::unordered_set<std::int32_t> stop_set(tt_stop_ids.begin(), tt_stop_ids.end());
        tt_greedy = run_greedy_decode(ctx, tt_ids, n_batch, cfg.vocab_size, tt_decode_max, stop_set, !stop_set.empty());
      }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    // Write binary reference artifacts atomically
    const auto f_prompt = output_dir / "prompt_ids.i32";
    const auto f_logits = output_dir / "reference_logits.f32";
    const auto f_routing = output_dir / "reference_routing.i32";
    const auto f_rscores = output_dir / "reference_routing_scores.f32";
    write_binary_atomic(f_prompt, nl_ids);
    write_binary_atomic(f_logits, nl_logits_prev);
    write_binary_atomic(f_routing, cap.topk_out);
    write_binary_atomic(f_rscores, cap.biased_scores_out);

    nlohmann::ordered_json manifest = {
        {"schema_version", 2},
        {"runtime_id", runtime_id},
        {"oracle_repo", oracle_repo},
        {"oracle_revision", oracle_revision},
        {"checkpoint_manifest_sha256", checkpoint_manifest_sha256},
        {"tokenizer_sha256", tokenizer_sha256},
        {"chat_template_sha256", chat_template_sha256},
        {"nl_prompt_text_sha256", nl_prompt_text_sha256},
        {"prompt_ids_file", f_prompt.filename().string()},
        {"prompt_ids_sha256", sha256_to_hex(sha256_file(f_prompt))},
        {"positions_checked", static_cast<int>(nl_ids.size() - 1)},
        {"reference_logits_file", f_logits.filename().string()},
        {"reference_logits_sha256", sha256_to_hex(sha256_file(f_logits))},
        {"reference_routing_file", f_routing.filename().string()},
        {"reference_routing_sha256", sha256_to_hex(sha256_file(f_routing))},
        {"reference_routing_scores_file", f_rscores.filename().string()},
        {"reference_routing_scores_sha256", sha256_to_hex(sha256_file(f_rscores))},
        {"moe_routing_probes_checked", probes},
        {"routing_tie_rule", routing_tie_rule},
        {"routing_tie_epsilon", routing_tie_epsilon},
        {"routing_tie_margin_max", routing_tie_margin_max},
    };
    if (export_ffn_norm) {
      const auto f_ffn_norm = output_dir / "reference_ffn_norm.f32";
      const auto f_rlogits = output_dir / "reference_routing_logits.f32";
      const auto f_rweights = output_dir / "reference_routing_weights.f32";
      write_binary_atomic(f_ffn_norm, cap.ffn_norm_out);
      write_binary_atomic(f_rlogits, cap.logits_out);
      write_binary_atomic(f_rweights, cap.weights_out);
      manifest["reference_ffn_norm_file"] = f_ffn_norm.filename().string();
      manifest["reference_ffn_norm_sha256"] = sha256_to_hex(sha256_file(f_ffn_norm));
      manifest["reference_ffn_norm_shape"] = nlohmann::ordered_json::array({probes, cap.n_moe, cfg.n_embd});
      manifest["reference_routing_logits_file"] = f_rlogits.filename().string();
      manifest["reference_routing_logits_sha256"] = sha256_to_hex(sha256_file(f_rlogits));
      manifest["reference_routing_weights_file"] = f_rweights.filename().string();
      manifest["reference_routing_weights_sha256"] = sha256_to_hex(sha256_file(f_rweights));
      manifest["reference_routing_weights_paired_with_reference_routing"] = true;
    }
    if (!nl_only) {
      const auto f_greedy = output_dir / "reference_greedy_tokens.i32";
      write_binary_atomic(f_greedy, nl_greedy);
      const std::string greedy_64_sha = sha256_to_hex(sha256_file(f_greedy));
      if (!expect_greedy_64tok_sha256.empty() && greedy_64_sha != expect_greedy_64tok_sha256) {
        throw std::runtime_error("Full greedy control SHA-256 mismatch: got=" + greedy_64_sha +
                                 " expected=" + expect_greedy_64tok_sha256);
      }
      if (!expect_greedy_prefix_tokens.empty()) {
        if (nl_greedy.size() < expect_greedy_prefix_tokens.size()) {
          throw std::runtime_error("Generated greedy length shorter than --expect-greedy-prefix-tokens");
        }
        for (std::size_t idx = 0; idx < expect_greedy_prefix_tokens.size(); ++idx) {
          if (nl_greedy[idx] != expect_greedy_prefix_tokens[idx]) {
            throw std::runtime_error("Greedy prefix argmax mismatch at step " + std::to_string(idx) +
                                     ": got=" + std::to_string(nl_greedy[idx]) +
                                     " expected=" + std::to_string(expect_greedy_prefix_tokens[idx]));
          }
        }
      }
      manifest["reference_greedy_tokens_file"] = f_greedy.filename().string();
      manifest["reference_greedy_tokens_sha256"] = greedy_64_sha;
      manifest["greedy_prefix_tokens"] = greedy_prefix_tokens;
      manifest["greedy_decode_tokens"] = static_cast<int>(nl_greedy.size());
      if (capture_decode_steps > 0) {
        const std::size_t expected_elems =
            static_cast<std::size_t>(capture_decode_steps) * static_cast<std::size_t>(cfg.vocab_size);
        if (nl_greedy_step_logits.size() != expected_elems) {
          throw std::runtime_error("Captured greedy decode logits element count mismatch");
        }
        for (float v : nl_greedy_step_logits) {
          if (!std::isfinite(v)) {
            throw std::runtime_error("Non-finite float in captured greedy decode logits");
          }
        }
        for (int s = 0; s < capture_decode_steps; ++s) {
          const float* row =
              nl_greedy_step_logits.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(cfg.vocab_size);
          const std::int32_t am = greedy_argmax(row, cfg.vocab_size);
          if (am != nl_greedy[static_cast<std::size_t>(s)]) {
            throw std::runtime_error("Post-capture argmax verification failed at step " + std::to_string(s));
          }
        }
        const std::vector<std::int32_t> prompt_pfx(nl_ids.begin(), nl_ids.begin() + greedy_prefix_tokens);
        const std::size_t gen_pfx_count = !expect_greedy_prefix_tokens.empty()
                                              ? expect_greedy_prefix_tokens.size()
                                              : static_cast<std::size_t>(std::max(0, capture_decode_steps - 1));
        const std::vector<std::int32_t> gen_pfx(nl_greedy.begin(),
                                                nl_greedy.begin() + static_cast<std::ptrdiff_t>(gen_pfx_count));
        std::vector<std::int32_t> common_seq = prompt_pfx;
        common_seq.insert(common_seq.end(), gen_pfx.begin(), gen_pfx.end());
        const std::string prompt_pfx_sha =
            sha256_to_hex(sha256_bytes(prompt_pfx.data(), prompt_pfx.size() * sizeof(std::int32_t)));
        const std::string gen_pfx_sha =
            sha256_to_hex(sha256_bytes(gen_pfx.data(), gen_pfx.size() * sizeof(std::int32_t)));
        const std::string common_seq_sha =
            sha256_to_hex(sha256_bytes(common_seq.data(), common_seq.size() * sizeof(std::int32_t)));
        if (!expect_greedy_common_seq_sha256.empty() && common_seq_sha != expect_greedy_common_seq_sha256) {
          throw std::runtime_error("Greedy common sequence SHA-256 mismatch: got=" + common_seq_sha +
                                   " expected=" + expect_greedy_common_seq_sha256);
        }
        write_binary_atomic(export_greedy_decode_logits_path, nl_greedy_step_logits);
        const std::string dlog_sha = sha256_to_hex(sha256_file(export_greedy_decode_logits_path));
        const auto rel_dlog = export_greedy_decode_logits_path.lexically_relative(output_dir);
        const std::string dlog_label =
            (!rel_dlog.empty() && rel_dlog.string().rfind("..", 0) != 0)
                ? rel_dlog.string()
                : export_greedy_decode_logits_path.string();
        manifest["greedy_decode_logits_file"] = dlog_label;
        manifest["greedy_decode_logits_path"] = export_greedy_decode_logits_path.string();
        manifest["greedy_decode_logits_sha256"] = dlog_sha;
        manifest["greedy_decode_logits_steps"] = capture_decode_steps;
        manifest["greedy_decode_logits_vocab_size"] = cfg.vocab_size;
        manifest["greedy_decode_prefill_chunk_schedule"] = nl_greedy_prefill_chunks;
        manifest["greedy_decode_cached_single_token_advances"] = std::max(0, capture_decode_steps - 1);
        manifest["greedy_decode_prompt_prefix_sha256"] = prompt_pfx_sha;
        manifest["greedy_decode_prefix_tokens_count"] = static_cast<int>(gen_pfx_count);
        manifest["greedy_decode_prefix_tokens_sha256"] = gen_pfx_sha;
        manifest["greedy_decode_common_seq_tokens_count"] = static_cast<int>(common_seq.size());
        manifest["greedy_decode_common_seq_sha256"] = common_seq_sha;
        manifest["greedy_decode_step_argmax_verified"] = true;
        manifest["greedy_decode_all_finite"] = true;
        manifest["greedy_decode_distinct_from_nl_teacher_forced_logits"] = true;
      }
      if (!skip_tool_thinking) {
        const auto f_tt_prompt = output_dir / "tool_thinking_prompt_ids.i32";
        const auto f_tt_logits = output_dir / "reference_tool_thinking_logits.f32";
        const auto f_tt_tokens = output_dir / "reference_tool_thinking_tokens.i32";
        write_binary_atomic(f_tt_prompt, tt_ids);
        write_binary_atomic(f_tt_logits, tt_logits_prev);
        write_binary_atomic(f_tt_tokens, tt_greedy);
        manifest["tool_thinking_prompt_text_sha256"] = tt_prompt_text_sha256;
        manifest["tool_thinking_prompt_ids_file"] = f_tt_prompt.filename().string();
        manifest["tool_thinking_prompt_ids_sha256"] = sha256_to_hex(sha256_file(f_tt_prompt));
        manifest["tool_thinking_prefill_ids"] = tt_prefill_ids;
        manifest["tool_thinking_stop_ids"] = tt_stop_ids;
        manifest["tool_thinking_decode_max_tokens"] = tt_decode_max;
        manifest["tool_thinking_logits_file"] = f_tt_logits.filename().string();
        manifest["tool_thinking_logits_sha256"] = sha256_to_hex(sha256_file(f_tt_logits));
        manifest["tool_thinking_tokens_file"] = f_tt_tokens.filename().string();
        manifest["tool_thinking_tokens_sha256"] = sha256_to_hex(sha256_file(f_tt_tokens));
        manifest["tool_thinking_tokens_generated"] = static_cast<int>(tt_greedy.size());
      } else {
        manifest["tool_thinking_skipped_diagnostic_capture"] = true;
      }
    } else {
      manifest["nl_only_diagnostic_capture"] = true;
    }
    const auto manifest_path = output_dir / "reference_manifest.json";
    if (!ingine::glm5::write_json_atomic(manifest_path, manifest)) {
      throw std::runtime_error("failed writing manifest: " + manifest_path.string());
    }

    std::cout << "glm5_stage2b_ref_export: OK manifest=" << manifest_path.string()
              << " runtime_id=" << runtime_id
              << " nl_positions=" << (nl_ids.size() - 1)
              << " moe_probes=" << probes << "x" << cap.n_moe
              << " nl_greedy=" << nl_greedy.size()
              << " tt_prompt=" << tt_ids.size()
              << " tt_greedy=" << tt_greedy.size() << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "glm5_stage2b_ref_export FAIL: " << ex.what() << "\n";
    return 1;
  }
}
