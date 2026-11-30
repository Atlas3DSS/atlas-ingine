// DSpark drafter for Inkling-2-Mini (mtp.safetensors): C++ port of engine/ingine/dspark.py Drafter. Any draft
// distribution is valid for the speculative loop (greedy drafts are checked by equality, sampled ones accepted
// against the q they were drawn from), so the drafter's own weights and arithmetic are approximated where it
// buys time; only acceptance and draft time matter.
//
// * Target taps per processed row (bf16 [n, 4, H]: the partial block entering visits 5, 23, 41 and the final
//   normed hidden) become draft context through commit(): per draft layer l, c = mix_rmsnorm(feats,
//   alpha[l]), k = rope(rmsnorm_128(c Wk_ctx)), v = c Wv_ctx. Layers 0 and 2 keep the last WINDOW = 1024
//   positions in a BF16 ring (plus 8 rows for the block being drafted); layer 1 a ring of ctx = min(max_ctx,
//   DRAFT_CTX) slots (slot = position % ctx) with E4M3 keys and values: over a long context its bytes bound
//   the draft.
// * draft() runs the 8-row block (anchor embedding + 7 mask rows) through 3 bidirectional layers with
//   FP8-row projections (q/k/v, o, gate/up, down: the dense GEMV kernels) and tensor-core block attention
//   (kernels/draft/attention.cu), then the
//   Markov head over each step's top-1024 base-logit candidates. The base logits are scored over a shortlist
//   head instead of the whole unembedding: the SHORTLIST_ROWS most frequent tokens (kernels/draft/shortlist.h),
//   the special tokens, and up to CONTEXT_ROWS tokens of the current context (note_tokens), so drafts can only
//   propose those (measured on captured agent traces: +7% tok/s, tokens/verify not lower).
// * CUDA graphs: one draft graph per context bucket (1K, 2K, ... < ctx, then ctx; the global layer attends
//   to the first `bucket` slots) and one commit graph per row count 1..8.
#pragma once

#include "kernels/dense/dense.h"
#include "kernels/draft/draft.h"
#include "kernels/draft/gemm.h"
#include "model/model_data.h"

#include "core/act.h"
#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <vector>

namespace ingine::model {

class Drafter {
 public:
  static constexpr int BLOCK = kernels::draft::BLOCK;  // 8 rows per drafted block
  static constexpr int GAMMA = kernels::draft::GAMMA;  // 7 drafts per round
  static constexpr int DRAFT_CTX = 65536;              // global-layer ring slots (at most)
  static constexpr int SHORTLIST_ROWS = 32768;         // ranked tokens in the shortlist head
  static constexpr int CONTEXT_ROWS = 16384;           // context tokens added to it (until reset())

  // Loads mtp.safetensors or dspark.gguf from model_dir (DSpark), or when dflash2_dir is non-empty loads a
  // native DFlash2DraftModel (config.json + model.safetensors) from dflash2_dir. `w` supplies the embedding,
  // its norm and (when head_shards is empty) the unembedding. When head_shards.n_shards > 0, the sharded/blocked
  // target head is read directly (over peer access for remote shards). `w` and any shards must outlive the drafter.
  // shortlist_rows: ranked rows of the shortlist head (tests use fewer to leave tokens of a small vocabulary out).
  Drafter(const std::filesystem::path& model_dir, const Weights& w, int max_ctx, cudaStream_t stream,
          int shortlist_rows = SHORTLIST_ROWS, const std::filesystem::path& dflash2_dir = {},
          int thermal_budget = 0, const float* thermal_heat = nullptr, int thermal_max_pages = 0,
          const std::string& thermal_rope_mode = "post", const kernels::draft::HeadShards& head_shards = {});
  ~Drafter();
  Drafter(const Drafter&) = delete;
  Drafter& operator=(const Drafter&) = delete;

  // Captures the draft graphs (per bucket) and the small-commit graph, then reset()s.
  void capture();
  // Empty context (local rings invalidated, length 0, no context tokens in the shortlist). Stream-ordered.
  void reset();
  // Positions committed so far (start + n of the last commit).
  int length() const { return length_; }
  int ctx() const { return ctx_; }

  // Committed target rows (feats bf16 [n, 4, H] on the device, positions start..start+n-1) become draft
  // context. n of 1..8 replays the small-commit graph (feats must stay valid until it ran); larger n
  // (prefill chunks) runs eagerly in pieces of <= 1024.
  void commit(const Tensor& feats, int start);
  void commit(const ActT* feats, int n, int start);

  // Drafts for positions P+1..P+7 after the anchor token at P. Greedy at temperature <= 0, otherwise
  // Gumbel-max at the temperature. Outputs are fixed device buffers, overwritten by the next draft.
  struct Draft {
    const std::int32_t* tokens;  // int32 [7]
    const float* logits;         // fp32 [7, V]: softcapped corrected logits, -inf outside the candidates
    const float* conf;           // fp32 [7]: max softmax probability per row (softmax(logits).amax(-1))
    const float* qstats;         // fp32 [7, 2]: sampled drafts' q statistics (kernels::draft::markov_finish)
  };
  Draft draft(int anchor, int P, float temperature);

  // Seed of the Gumbel noise of sampled drafts (resets the draw counter). Stream-ordered.
  void set_seed(std::uint64_t seed);

  // Tokens of the context (prompt and generated): those outside the shortlist join it (up to CONTEXT_ROWS
  // until reset()), so the drafter can propose them. Stream-ordered; returns exact H2D bytes copied via cudaMemcpyAsync.
  std::size_t note_tokens(std::span<const std::int32_t> ids);

  // A speculative round's transition, entirely from device values (no host synchronisation), for a verify
  // call at the last draft's position `start`: commits the accepted rows (n = *in.accepted + 1 rows of the
  // taps of width *in.m) and drafts for the next anchor at start + n (kernels::draft::round_begin).
  // bind_round() fixes the inputs and captures one graph per context bucket (after capture()); advance()
  // replays the one for `start`. length() is unknown until advanced(n) reports n.
  void bind_round(const kernels::draft::RoundInputs& in);
  Draft advance(int start);
  void advanced(int n) { length_ = pending_start_ + n; }

  // Prefix-reuse checkpoints of the draft context at the current length L (DecodeLoop's prompt checkpoints):
  // the local rings and their positions, f_rnn, L, and the global-ring slots [0, min(L, ctx)) (the global
  // ring has no position tags: a draft at P reads slots below min(P + 8, ctx) as positions == slot mod ctx).
  // checkpoint_bytes() is the fixed size of any checkpoint (allocate once); save_checkpoint copies what L
  // needs (stream-ordered, after the last commit). restore_checkpoint(src) of the last save into src brings
  // the drafter back to exactly that state (draft()/commit() bit-identical, length() == L, the same context
  // tokens in the shortlist); the global slots are copied back only if a commit or draft since the save wrote
  // one of them.
  std::size_t checkpoint_bytes() const;
  // Saves the current drafter checkpoint and returns the exact number of bytes copied via cudaMemcpyAsync.
  std::size_t save_checkpoint(void* dst);
  // Restores the saved checkpoint and returns the exact number of bytes copied via cudaMemcpyAsync.
  std::size_t restore_checkpoint(const void* src);

  // Conversation parking: the bytes of a checkpoint of length L that hold data, as {offset, bytes} regions of
  // its checkpoint_bytes() (the rest is unused), and the context tokens of the last save (shortlist rows, in
  // row order). adopt_checkpoint(src, L, context) declares that `src` holds a checkpoint of length L with
  // these context tokens, put there by the caller (its regions copied back from a parked copy of an earlier
  // save), so the next restore_checkpoint(src) restores all of it, context rows in the same order.
  struct Region {
    std::size_t offset, bytes;
  };
  std::array<Region, 3> checkpoint_regions(int length) const;
  const std::vector<std::int32_t>& checkpoint_context() const { return checkpoint_extra_; }
  void adopt_checkpoint(const void* src, int length, std::span<const std::int32_t> context);

  int vocab() const { return V_; }
  bool is_dflash2() const { return dflash2_; }

  // Device scratch of the acceptance step (engine._accept), owned here so it is allocated once.
  struct AcceptScratch {
    std::int32_t* target;                    // int32 [8]: argmax of the verify rows
    float* probs;                            // fp32 [8, V]: engine._probs of the verify rows
    float* resid;                            // fp32 [V]
    float* uniforms;                         // fp32 [7]
    float* ws;                               // fp32 [sampled_accept_workspace_floats(V)]
    kernels::draft::AcceptResult* result;    // device
  };
  const AcceptScratch& accept_scratch() const { return accept_; }
  cudaStream_t stream() const { return stream_; }

 private:
  struct DraftLayer {
    const ActT *in_norm, *post_norm, *ctx_norm, *q_norm, *k_norm, *k_norm_ctx;
    kernels::dense::Matrix qkv, gate_up;  // FP8 rows + scales
    kernels::dense::Matrix wo, w_down;    // FP8 rows + scales: [H, 3072], [H, inter]
    const ActT* wkv_ctx;         // BF16 [2048, H]: k_proj_ctx | v_proj_ctx (large commits)
    void *k_ctx, *v_ctx;                  // [slots, 8, 128]: BF16 (local rings), BF16 or E4M3 (the global ring)
    std::int32_t* ctx_pos;                // local layers: int32 [WINDOW]; null for the global layer
  };

  struct DFlash2Layer {
    const ActT *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const ActT *attn_conv_base = nullptr, *mlp_conv_base = nullptr;  // [2, 2, H]
    kernels::dense::Matrix attn_conv_proj{}, mlp_conv_proj{};        // FP8 [576, H]
    kernels::dense::Matrix qkv{}, wo{}, gate_up{}, w_down{};         // FP8 [6144,H], [H,4096], [13824,H], [H,6912]
    const ActT* wkv_ctx = nullptr;                                   // ActT [2048, H] for large commits
    ActT *k_ctx = nullptr, *v_ctx = nullptr;                         // [DF2_LOCAL_SLOTS, 8, 128]
    std::int32_t* ctx_pos = nullptr;                                 // [DF2_WINDOW]
    void *k_global_fp8 = nullptr, *v_global_fp8 = nullptr;           // optional [ctx_, 8, 128] E4M3 archive (#1034)
  };

  void* alloc(std::size_t bytes);
  void load(const std::filesystem::path& model_dir);
  void load_dflash2(const std::filesystem::path& dflash2_dir);
  void load_safetensors(const std::filesystem::path& path);
  void load_gguf(const std::filesystem::path& path);
  void run_draft(int bucket);
  void run_layers(int bucket);                                                  // a draft after its input rows
  void run_layers_dflash2();
  void run_commit(const ActT* feats, int n, int row0, bool last_piece);  // large commits
  void run_commit_dflash2(const ActT* feats, int n, int row0);
  void run_small_commit();                                                      // from params_
  void run_small_commit_dflash2();
  void run_advance(int bucket);                                                 // round transition
  int bucket_for(int P) const;

  const Weights& w_;
  cudaStream_t stream_;
  bool dflash2_ = false;
  int ctx_ = 0;
  int thermal_budget_pages_ = 0;
  int thermal_sink_pages_ = 0;
  int thermal_recent_pages_ = 0;
  const float* thermal_heat_ = nullptr;
  int thermal_max_pages_ = 0;
  bool df2_thermal_compact_ = false;
  bool df2_thermal_window_only_ = false;
  std::int32_t* active_pages_ = nullptr;  // device int32 [thermal_budget_pages_]
  int V_ = 0;
  int inter_ = 0;
  int length_ = 0;
  int pending_start_ = 0;  // start of the last advance()
  // the last checkpoint: where, its length, and whether the global slots it holds were overwritten since
  const void* checkpoint_ = nullptr;
  int checkpoint_length_ = 0;
  bool checkpoint_clobbered_ = false;
  void global_written(int begin, int end);  // positions [begin, end) written into the global ring
  std::vector<DeviceBuffer> storage_;
  kernels::draft::Bf16Gemm gemm_;

  std::array<DraftLayer, 3> layers_{};
  std::array<DFlash2Layer, kernels::draft::DF2_LAYERS> df2_layers_{};
  kernels::draft::DFlash2CtxLayers df2_ctx_layers_{};
  const ActT *df2_fc_bf16_ = nullptr, *df2_hidden_norm_ = nullptr;
  const ActT *df2_pred_cb_ = nullptr, *df2_succ_cb_ = nullptr;
  kernels::dense::Matrix df2_fc_{}, df2_wkv_all_{}, df2_sel_proj_{};
  float df2_rope_theta_ = kernels::draft::DF2_ROPE_THETA;
  float df2_softcap_ = kernels::draft::DF2_SOFTCAP;
  bool df2_softcap_after_correction_ = true;
  int df2_mask_token_id_ = 200056;
  ActT *df2_q_ = nullptr, *df2_attn_o_ = nullptr, *df2_conv_in_ = nullptr;
  ActT *df2_commit_taps_ = nullptr, *df2_fc_out_act_ = nullptr, *df2_c_small_ = nullptr;
  float *df2_qkv_out_ = nullptr, *df2_conv_dyn_ = nullptr, *df2_commit_kv_ = nullptr, *df2_g_out_ = nullptr;
  int *df2_seg_qkv_ = nullptr, *df2_seg_conv_ = nullptr, *df2_seg_kv_ = nullptr, *df2_seg_sel_ = nullptr;
  const ActT* alpha_ = nullptr;  // bf16 [4, 4] softmax(fuse_weight)
  const ActT *final_norm_ = nullptr, *mask_embed_ = nullptr, *f_norm_ = nullptr;
  const ActT *w1_ = nullptr, *rnn_w_ = nullptr, *rnn_b_ = nullptr;
  ActT *fold_w_ = nullptr, *fold_b_ = nullptr;
  kernels::draft::HeadShards head_shards_{};
  kernels::dense::Matrix head_{};         // the unembedding (shard 0 metadata view)
  // the shortlist head: rows [0, short_K_) = ranked tokens and specials (ascending ids), then context tokens
  kernels::dense::Matrix short_head_{};   // [short_K_ + CONTEXT_ROWS (padded to 16), H] like head_
  std::int64_t* short_blk_off_ = nullptr;
  std::int32_t* short_blk_soff_ = nullptr;
  std::uint16_t* short_q6_scales_ = nullptr;
  std::int32_t* short_map_ = nullptr;     // row -> token id
  std::int32_t* short_ids_ = nullptr;     // staging of ids to gather
  int short_K_ = 0, short_E_ = 0;         // ranked rows, context rows in use
  std::vector<std::uint8_t> short_in_;    // host: token has a row
  std::vector<std::int32_t> short_extra_; // host: the context tokens, in row order
  std::vector<std::int32_t> checkpoint_extra_;  // the context tokens of the checkpoint
  std::size_t set_context_rows(int rows);        // drops context rows past `rows` (stream-ordered)
  kernels::dense::Matrix wkv_all_{};      // FP8 rows [3 * 2048, H]: the three layers' k/v context projections
  kernels::draft::CtxLayers ctx_layers_{};

  // per-call state and scratch
  kernels::draft::DraftParams* params_ = nullptr;
  ActT *res_ = nullptr, *xn_ = nullptr, *q_ = nullptr, *attn_o_ = nullptr, *act_ = nullptr,
                *f_rnn_ = nullptr, *state_ = nullptr, *latent_ = nullptr;
  float *qkv_out_ = nullptr, *gu_out_ = nullptr, *delta_ = nullptr, *base_ = nullptr, *attn_ws_ = nullptr;
  float *cand_val_ = nullptr, *cand_logits_ = nullptr, *part_ = nullptr;
  void* topk_ws_ = nullptr;
  std::int32_t *cand_idx_ = nullptr, *prev_cand_ = nullptr;
  unsigned long long* picks_ = nullptr;
  float *draft_logits_ = nullptr, *conf_ = nullptr, *qstats_ = nullptr;
  std::int32_t* tokens_ = nullptr;
  int *seg_qkv_ = nullptr, *seg_gate_up_ = nullptr, *seg_short_ = nullptr, *seg_kv_ = nullptr;
  // commit scratch: large commits (cuBLASLt) and the small commit (dense proj over the three layers)
  ActT *warm_feats_ = nullptr, *ctx_c_ = nullptr, *ctx_kv_ = nullptr, *commit_xin_ = nullptr;
  float* commit_kv_ = nullptr;

  AcceptScratch accept_{};

  std::map<int, cudaGraphExec_t> draft_graphs_;    // bucket -> graph, ascending
  cudaGraphExec_t commit_graph_ = nullptr;         // the small commit (1..8 rows, from params_)
  kernels::draft::RoundInputs round_{};            // bind_round()
  bool round_bound_ = false;
  std::map<int, cudaGraphExec_t> advance_graphs_;  // bucket -> round transition graph
};

}  // namespace ingine::model
