// DSpark drafter kernels (engine/ingine/dspark.py) and the speculative acceptance helpers of
// engine.Engine._accept. Raw-pointer launchers on `stream`; they never allocate or synchronise and read
// every per-call value (anchor, position, temperature, commit rows, RNG draw) from device memory, so all
// of them are CUDA-graph capturable. Shapes are row-major (Python order). Rounding points follow dspark.py
// (each `bf(...)` there is a BF16 rounding here).
//
// The kernels of the commit and draft chains are launched as programmatic dependents (PDL, see
// kernels/common/pdl.cuh): each triggers its dependents first and waits for its predecessor before it reads
// anything a kernel wrote, so launch latency overlaps the predecessor's tail. The set_* parameter kernels
// are ordinary launches.
#pragma once

#include "core/act.h"
#include "kernels/dense/dense.h"
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ingine::kernels::draft {

inline constexpr int H = 2304;
inline constexpr int HEADS = 24, KV_HEADS = 8, HEAD_DIM = 128;
inline constexpr int Q_DIM = HEADS * HEAD_DIM;     // 3072
inline constexpr int KV_DIM = KV_HEADS * HEAD_DIM; // 1024
inline constexpr int QKV_ROWS = Q_DIM + 2 * KV_DIM; // 5120
inline constexpr int BLOCK = 8;                     // drafted block: anchor + 7 masks
inline constexpr int GAMMA = BLOCK - 1;             // drafts per round
inline constexpr int RANK = 256;                    // Markov head state width
inline constexpr int RNN_IN = 2 * RANK + 2 * H;     // 5120: [state, W1[prev], h_i, f_rnn]
inline constexpr int RNN_OUT = 3 * RANK;            // 768: gate | cell | latent
inline constexpr int WINDOW = 1024;                 // local layers' context ring
inline constexpr int CANDIDATES = 1024;             // Markov-head vocabulary per step
inline constexpr float ROPE_THETA = 1e6f;
inline constexpr float EPS = 1e-6f;

// DFlash2 block-diffusion drafter constants (incoai/Inkling-2-Mini-DFlash2, rev 4f9088ea, Apache-2.0).
inline constexpr int DF2_LAYERS = 5;
inline constexpr int DF2_HEADS = 32;
inline constexpr int DF2_Q_DIM = DF2_HEADS * HEAD_DIM;            // 4096
inline constexpr int DF2_QKV_ROWS = DF2_Q_DIM + 2 * KV_DIM;       // 6144
inline constexpr int DF2_INTER = 6912;
inline constexpr int DF2_WINDOW = 2048;
inline constexpr int DF2_LOCAL_SLOTS = DF2_WINDOW + BLOCK;        // 2056
inline constexpr int DF2_CONV_K = 2;
inline constexpr int DF2_CONV_GROUP = 16;
inline constexpr int DF2_CONV_GROUPS = H / DF2_CONV_GROUP;        // 144
inline constexpr int DF2_CONV_PROJ_ROWS = 2 * DF2_CONV_K * DF2_CONV_GROUPS;  // 576
inline constexpr int DF2_RANK = 256;
inline constexpr int DF2_TOPK = 16;
inline constexpr float DF2_ROPE_THETA = 10000.f;
inline constexpr float DF2_SOFTCAP = 30.f;

// Thermal-Sparse Speculative Drafting (#1034): 16-token thermal page == ATT_TILE == DF2_ATT_TILE.
inline constexpr int THERMAL_PAGE = 16;
inline constexpr int THERMAL_MAX_BUDGET_PAGES = 256;  // up to 4096 tokens budget

// Per-call scalars, device resident (the graphs read them).
struct DraftParams {
  std::int32_t anchor = 0;      // token at position P (sampled, not yet processed)
  std::int32_t P = 0;           // position of the anchor
  float temperature = 0.f;      // <= 0: greedy drafts, else Gumbel-max at this temperature
  std::int32_t start = 0;       // first position of the rows being committed
  std::uint64_t seed = 0;       // Gumbel noise: gumbel(seed, draws, step, candidate) (rng.h)
  std::uint64_t draws = 0;      // drafts so far (advanced by markov_finish)
  std::int32_t ncommit = 0;     // rows of the small commit (1..BLOCK)
  std::int32_t round_start = 0; // P of the last draft (set_draft_inputs, markov_finish): where a round commits
  const ActT* commit_feats = nullptr;  // their taps, bf16 [ncommit, 4, H]
};
void set_draft_inputs(DraftParams* p, int anchor, int P, float temperature, cudaStream_t stream);
void set_commit_start(DraftParams* p, int start, cudaStream_t stream);
void set_seed(DraftParams* p, std::uint64_t seed, cudaStream_t stream);  // also resets draws
// A small commit of n (1..BLOCK) rows from feats at positions start..start+n-1.
void set_commit(DraftParams* p, const ActT* feats, int n, int start, cudaStream_t stream);

// The device-side transition of a speculative round (engine._generate_spec after the acceptance), for a
// verify call at the last draft's position: start = p->round_start. The call (width *m, rows
// start..start+*m-1) accepted *accepted drafts; its first n = *accepted + 1 rows (taps[i] for m == widths[i],
// bf16 [m, 4, H]) are committed at start, and the next draft is at P = start + n from the anchor
// *next_greedy (p->temperature <= 0) or *next_sampled. The temperature stays. See round_begin.
struct RoundInputs {
  const ActT* taps[3] = {};
  int widths[3] = {};
  int nwidths = 0;
  const std::int32_t* m = nullptr;
  const std::int32_t* accepted = nullptr;
  const std::int32_t* next_greedy = nullptr;
  const std::int32_t* next_sampled = nullptr;
};

// ---- context (commit) --------------------------------------------------------------------------------

// mix_rmsnorm: out[r] = bf16(rms(sum_j float(feats[r, j]) * float(alpha[j])) * w), feats bf16 [n, 4, H],
// alpha bf16 [4], w bf16 [H], out bf16 [n, H].
void mix_rmsnorm(const ActT* feats, int n, const ActT* alpha, const ActT* w,
                 ActT* out, cudaStream_t stream);

// Cache rows (k_cache / v_cache, [slots, 8, 128]) are BF16, or float8_e4m3fn without a scale (`fp8`: the
// BF16 value rounded to nearest even, saturated at +-448; keys are RMS-normed and values a normed input's
// projection, both well inside the range). The local rings are BF16; the global ring may be either.

// Commit of context keys/values: kv bf16 [n, 2048] = (c Wk_ctx^T | c Wv_ctx^T). Row r is at position
// p->start + row0 + r; rows r >= keep_from are stored at slot position % size:
// k = bf16(rope(bf16(rms(k_r per head) * k_norm))), v as is. ctx_pos (local rings, int32 [size]) gets the
// position, or is null (global ring).
void ctx_kv_store(const ActT* kv, int n, const DraftParams* p, int row0, int keep_from,
                  const ActT* k_norm, void* k_cache, void* v_cache, bool fp8, int size,
                  std::int32_t* ctx_pos, cudaStream_t stream);

// The three draft layers' context state, for the small (device-driven) commit.
struct CtxLayers {
  const ActT* ctx_norm[3] = {};    // bf16 [H]
  const ActT* k_norm_ctx[3] = {};  // bf16 [128]
  void* k_cache[3] = {};                    // [size, 8, 128], BF16 or E4M3 (fp8)
  void* v_cache[3] = {};
  bool fp8[3] = {};
  std::int32_t* ctx_pos[3] = {};            // int32 [size] (local rings) or null (global ring)
  int size[3] = {};                         // ring slots (>= BLOCK)
};

// Small commit, part 1 (n = p->ncommit rows of p->commit_feats): xin[l, r] = mix_rmsnorm(feats[r],
// alpha[l], ctx_norm[l]) for r < n (zero rows above), xin bf16 [3, BLOCK, H] (the dense proj input of the
// three layers' k/v projections); f_rnn = mix_rmsnorm(feats[n - 1], alpha[3], f_norm). alpha bf16 [4, 4].
void commit_mix(const DraftParams* p, const ActT* alpha, const CtxLayers& L, const ActT* f_norm,
                ActT* xin, ActT* f_rnn, cudaStream_t stream);
// Small commit, part 2: kv fp32 [BLOCK, 3 * 2048] (BF16 values; layer l at columns l * 2048: k | v) of
// rows r < n stored as ctx_kv_store does, at positions p->start + r.
void commit_store(const float* kv, const DraftParams* p, const CtxLayers& L, cudaStream_t stream);

// ---- draft block ---------------------------------------------------------------------------------------

// Block input: res[0] = bf16(rms(float(embed[anchor])) * embed_norm), res[1..7] = mask_embed;
// xn = bf16(rms(res) * in_norm). Also clears the per-step picks (uint64 [GAMMA]).
void embed_block(const ActT* embed, const float* embed_norm, const ActT* mask_embed,
                 const ActT* in_norm, const DraftParams* p, ActT* res, ActT* xn,
                 unsigned long long* picks, cudaStream_t stream, bool embed_q4 = false, bool embed_q8 = false);

// A round's transition in one launch: sets p (commit_feats, ncommit, start, anchor, P) from the round inputs,
// and does commit_mix and embed_block for those values (the same arithmetic as the two launches).
void round_begin(DraftParams* p, const RoundInputs& in, const ActT* alpha, const CtxLayers& L,
                 const ActT* f_norm, const ActT* embed, const float* embed_norm,
                 const ActT* mask_embed, const ActT* in_norm, ActT* xin,
                 ActT* f_rnn, ActT* res, ActT* xn, unsigned long long* picks,
                 cudaStream_t stream, bool embed_q4 = false, bool embed_q8 = false);

// q/k/v of the block rows: qkv fp32 [8, 5120] (BF16 values). q, k: bf16(rope(bf16(rms_head * norm))) at
// positions P + i; v as is. q -> q_out bf16 [8, 24, 128]. Keys/values go to the cache (BF16 or E4M3 rows):
// local layers at rows WINDOW + i (after the ring), the global layer at slot (P + i) % ctx.
void qkv_rope(const float* qkv, const ActT* q_norm, const ActT* k_norm, const DraftParams* p,
              ActT* q_out, void* k_cache, void* v_cache, bool fp8, bool local, int ctx,
              cudaStream_t stream);

// Bidirectional block attention (scale 1/sqrt(128), GQA head h -> kv head h / 3), out bf16 [8, 3072].
// Local (ctx_pos != null): keys = ring rows [0, WINDOW) valid when P - WINDOW <= ctx_pos < P, plus the 8
// block rows [WINDOW, WINDOW + 8); nkeys must be WINDOW + 8, BF16 rows. Global (ctx_pos null): keys
// [0, nkeys) valid below P + 8, BF16 or E4M3 rows (fp8). Tensor cores: the softmax probabilities are rounded
// to BF16 before they weigh the values. ws: attention_workspace_floats(nkeys) floats.
std::size_t attention_workspace_floats(int nkeys);
void block_attention(const ActT* q, const void* k_cache, const void* v_cache, int nkeys,
                     const std::int32_t* ctx_pos, bool fp8, const DraftParams* p, float* ws, ActT* out,
                     cudaStream_t stream);

// Causal thermal page decay, deterministic top-K page selection, and sparse indexed DSpark global attention (#1034).
void thermal_decay_f32(float* heat, int max_pages, const std::int64_t* pos_dev, float decay, cudaStream_t stream);
void thermal_select_pages(const float* heat, int max_pages, const DraftParams* p, int ctx, int budget_pages,
                          int sink_pages, int recent_pages, int window_limit, bool include_block_pages,
                          std::int32_t* active_pages, cudaStream_t stream);
void block_attention_sparse(const ActT* q, const void* k_cache, const void* v_cache,
                            const std::int32_t* active_pages, int budget_pages, int ctx, bool fp8,
                            const DraftParams* p, float* ws, ActT* out, cudaStream_t stream);

// res = bf16(res + delta); xn = bf16(rms(res) * w). res, xn bf16 [rows, H], delta fp32 [rows, H] (BF16 values),
// w bf16 [H].
void add_rmsnorm(ActT* res, const float* delta, const ActT* w, ActT* xn, int rows,
                 cudaStream_t stream);

// out = bf16(silu(gate) * up), gu fp32 [rows, 2I] (gate | up), out bf16 [rows, I].
void silu_mul(const float* gu, int rows, int inter, ActT* out, cudaStream_t stream);

// ---- Markov head ---------------------------------------------------------------------------------------

// Top-CANDIDATES per row of base fp32 [rows, V] (values representable in ActT): the elements above the 1024th
// value and, of those equal to it, the ones with the lowest indices. Order (fixed, not sorted): the elements
// above it by ascending index, then the ties by ascending index. cand_val fp32 [rows, 1024]; cand_idx int32
// [rows, 1024] = the element's index, or map[index] (a shortlist head's row -> token id) if map is not null.
// A radix select over many CTAs per row; ws: topk_workspace_bytes(rows, V) bytes, zeroed before the first
// call (every call leaves its histograms zeroed).
std::size_t topk_workspace_bytes(int rows, int V);
void topk_candidates(const float* base, int rows, int V, const std::int32_t* map, float* cand_val,
                     std::int32_t* cand_idx, void* ws, cudaStream_t stream);

// Row-sharded target unembedding reachable from rank 0 (single shard for TP1, peer-accessible shards for TP>1).
struct HeadShards {
  static constexpr int MAX_SHARDS = 4;
  kernels::dense::Matrix shard[MAX_SHARDS]{};
  int n_shards = 0;
  int rows_per_shard = 0;
  int total_rows = 0;
  bool blocked() const noexcept { return n_shards > 0 && shard[0].blk_off != nullptr; }
};

// Copies head rows ids[0..n) of src [V, row_bytes] (+ the FP32 row scales of FP8 rows if src_scale) to dst
// rows 0..n (+ dst_scale) and sets map[i] = ids[i]. row_bytes: a multiple of 16.
void gather_head_rows(const void* src, const float* src_scale, std::size_t row_bytes, const std::int32_t* ids, int n,
                      void* dst, float* dst_scale, std::int32_t* map, cudaStream_t stream);
// Sharded / blocked-Q6_K variant: copies rows ids[0..n) from hs into dst starting at row dst_row0.
// When hs.blocked(), dst_w receives int8 codes [*, H] and dst_q6_scales receives FP32 scales [*, H/16] (stored
// in a uint16_t buffer as two uint16s per float, matching gemv_blk_v70_kernel FMT 2).
void gather_head_rows_shards(const HeadShards& hs, std::size_t row_bytes, const std::int32_t* ids, int n,
                             int dst_row0, void* dst_w, float* dst_scale, std::uint16_t* dst_q6_scales,
                             std::int32_t* map, cudaStream_t stream);

// part[i, r] = sum_{c >= 512} rnn_w[r, c] z_i[c] in fp32, z_i[512:] = (h[i], f_rnn): the step-independent
// part of the rnn projection. rnn_w bf16 [768, 5120], h bf16 [GAMMA, H], f_rnn bf16 [H], part fp32 [7, 768].
void markov_pre(const ActT* rnn_w, const ActT* h, const ActT* f_rnn, float* part,
                cudaStream_t stream);

// Step i's cell: prev = anchor (i = 0) or cand_idx[i-1, argmax pick of step i-1];
// raw = bf16(bf16(rnn_w [state_i, W1[prev]] + part[i]) + rnn_b); gate = bf16(sigmoid), cell = bf16(tanh),
// state_{i+1} = bf16(bf16(gate state) + bf16(bf16(1 - gate) cell)), latent = bf16(tanh(raw[512:])).
// state bf16 [GAMMA + 1, 256] (row 0 must be zero), latent bf16 [256].
void markov_step(int i, const ActT* rnn_w, const ActT* rnn_b, const ActT* w1,
                 const float* part, const unsigned long long* picks, const std::int32_t* cand_idx,
                 const DraftParams* p, ActT* state, ActT* latent, cudaStream_t stream);

// Step i's candidate logits: bias = bf16(fold_b[c] + bf16(fold_w[c] . latent)),
// logit = bf16(30 tanh(bf16(cand_val + bias) / 30)) -> cand_logits fp32 [7, 1024]; picks[i] = argmax of the
// logits (greedy) or of logits / max(T, 1e-6) - log(-log(u)) (Gumbel-max), packed (pack_argmax).
void markov_logits(int i, const ActT* fold_w, const ActT* fold_b, const float* cand_val,
                   const std::int32_t* cand_idx, const ActT* latent, const DraftParams* p,
                   float* cand_logits, unsigned long long* picks, cudaStream_t stream);

// Outputs: tokens int32 [7] = picked candidates; draft_logits fp32 [7, V] = -inf except the step's
// candidates (the entries of the previous draft, prev_cand int32 [7, 1024], are reset first; the buffer
// must start all -inf); conf fp32 [7] = max softmax probability of each row; with p->temperature T > 0,
// qstats fp32 [7, 2] = (max_x l_x / T, sum_x exp(l_x / T - max)) of each row, the statistics of the draft
// distribution q = softmax(draft_logits / T) the acceptance needs; prev_cand <- cand_idx; p->draws += 1.
void markov_finish(const std::int32_t* cand_idx, const float* cand_logits, const unsigned long long* picks,
                   std::int32_t* prev_cand, float* draft_logits, int V, std::int32_t* tokens, float* conf,
                   float* qstats, DraftParams* p, cudaStream_t stream);

// ---- load time -----------------------------------------------------------------------------------------

// fold_w = bf16(U hw), fold_b = bf16(U hb) in FP64, U = the unembedding as weights.dequant gives it
// (u_scale != null: bf16(float(fp8) * scale) per row, else BF16 rows) [rows, H]; hw bf16 [H, 256],
// hb bf16 [H]; fold_w bf16 [rows, 256], fold_b bf16 [rows]. FP64 results round to FP32, then BF16 (torch's
// double -> bfloat16 conversion).
void fold_head(const void* u, const float* u_scale, int rows, const ActT* hw, const ActT* hb,
               ActT* fold_w, ActT* fold_b, cudaStream_t stream);
// Sharded / blocked-Q6_K variant of fold_head (reads remote shards over CUDA peer access when n_shards > 1).
void fold_head_shards(const HeadShards& hs, const ActT* hw, const ActT* hb,
                      ActT* fold_w, ActT* fold_b, cudaStream_t stream);

// Fills n floats with `value`.
void fill(float* x, std::size_t n, float value, cudaStream_t stream);

// ---- acceptance (engine.Engine._accept) ----------------------------------------------------------------

struct AcceptResult {
  std::int32_t accepted = 0;  // accepted draft count
  std::int32_t next = 0;      // the token after them (correction or bonus)
};

// Greedy: target int32 [n + 1] = argmax of each verify row; accepted = longest prefix with
// drafts[i] == target[i] (i < n), next = target[accepted].
void greedy_accept(const std::int32_t* target, const std::int32_t* drafts, int n, AcceptResult* out,
                   cudaStream_t stream);

// Sampled: p fp32 [n + 1, V] (engine._probs of the verify rows), draft_logits fp32 [n, V] with their q
// statistics qstats fp32 [n, 2] (markov_finish), u fp32 [n] uniforms. q_r = softmax(draft_logits[r] / T);
// accepted = number of leading r with u_r q_r(d_r) < p_r(d_r). resid fp32 [V] = max(p_a - q_a, 0)
// (a = accepted < n) or p_n (a = n); when its sum is 0 it is replaced by p_a. The next token is then a
// multinomial draw from resid (unnormalised), which the caller writes to out->next.
// ws: sampled_accept_workspace_floats(V) floats. n in 1..GAMMA.
std::size_t sampled_accept_workspace_floats(int V);
void sampled_accept(const float* p, const float* draft_logits, int V, const std::int32_t* drafts, int n,
                    float temperature, const float* qstats, const float* u, float* ws, float* resid,
                    AcceptResult* out, cudaStream_t stream);

// ---- DFlash2 block-diffusion drafter (incoai/Inkling-2-Mini-DFlash2) -----------------------------------

struct DFlash2CtxLayers {
  const ActT* k_norm[DF2_LAYERS] = {};    // [128]
  ActT* k_cache[DF2_LAYERS] = {};         // [DF2_LOCAL_SLOTS, 8, 128]
  ActT* v_cache[DF2_LAYERS] = {};         // [DF2_LOCAL_SLOTS, 8, 128]
  std::int32_t* ctx_pos[DF2_LAYERS] = {}; // [DF2_WINDOW]
  void* k_global_fp8[DF2_LAYERS] = {};    // optional [ctx, 8, 128] E4M3 thermal archive (#1034 Hook B)
  void* v_global_fp8[DF2_LAYERS] = {};
  int global_ctx = 0;
  bool pre_rope_global = false;           // true for compact_rope mode (stores post-k_norm pre-RoPE K)
};

// Precomputes one normalized target embedding row (e.g. mask_token_id = 200056) into `out` [H].
void dflash2_embed_token(const ActT* embed, const float* embed_norm, int token_id, ActT* out,
                         cudaStream_t stream, bool embed_q4 = false);

// Plain RMSNorm over width H: out[r] = ActT(rms(in[r]) * w).
void dflash2_rmsnorm(const ActT* in, int rows, const ActT* w, ActT* out, cudaStream_t stream);
void dflash2_rmsnorm_f32(const float* in, int rows, const ActT* w, ActT* out, cudaStream_t stream);

// Copies the n = p->ncommit tap rows [n, 4*H] from p->commit_feats into fixed-address taps_out [BLOCK, 4*H]
// (zero-padding rows >= n) so the small-commit fc GEMV runs at a fixed graph-captured address.
void dflash2_commit_prep(const DraftParams* p, ActT* taps_out, cudaStream_t stream);

// Large commit store for one DFlash2 local layer (ring size DF2_WINDOW, RoPE theta = rope_theta).
// When k_global_fp8/v_global_fp8 are non-null, also writes the E4M3 thermal archive at (pos % global_ctx).
void dflash2_ctx_kv_store(const ActT* kv, int n, const DraftParams* p, int row0, int keep_from,
                          const ActT* k_norm, ActT* k_cache, ActT* v_cache, int size,
                          std::int32_t* ctx_pos, float rope_theta, cudaStream_t stream,
                          void* k_global_fp8 = nullptr, void* v_global_fp8 = nullptr, int global_ctx = 0,
                          bool pre_rope_global = false);

// Small commit store across all 5 DFlash2 layers from stacked kv fp32 [BLOCK, 5 * 2048].
void dflash2_commit_store(const float* kv, const DraftParams* p, const DFlash2CtxLayers& L,
                          float rope_theta, cudaStream_t stream);

// Round transition in one launch: updates *p from `in`, copies commit_feats[0..n-1] to taps_out [BLOCK, 4*H]
// (zero-padding >= n), embeds res[0] = anchor & res[1..7] = mask_embed, and computes xn = rms(res) * in_norm.
void dflash2_round_begin(DraftParams* p, const RoundInputs& in, const ActT* embed, const float* embed_norm,
                         const ActT* mask_embed, const ActT* in_norm, ActT* taps_out, ActT* res, ActT* xn,
                         cudaStream_t stream, bool embed_q4 = false);

// Dynamic grouped causal 2-tap conv, input side (side = 0).
// base_kernel: [2 sides, 2 taps, H]; dyn: [rows, 2 sides * 2 taps * 144 groups] (output of kernel_projection).
void dflash2_conv_prepare(const ActT* x, const ActT* base_kernel, const float* dyn, ActT* out, int rows,
                          cudaStream_t stream);

// Fused output-side (side = 1) dynamic grouped causal 2-tap conv + residual add + RMSNorm.
void dflash2_conv_finish_add_rmsnorm(ActT* res, const float* delta, const ActT* base_kernel, const float* dyn,
                                     const ActT* norm_w, ActT* xn, int rows, cudaStream_t stream);

// DFlash2 block QKV head-RMSNorm + RoPE (32 Q + 8 K + 8 V heads, local slots DF2_WINDOW + 0..7).
// When compact_budget_tokens > 0 and P > compact_budget_tokens, uses compacted virtual RoPE position
// (compact_budget_tokens - 16) + ((P - 1) & 15) + 1 + r so the hot thermal archive + block fit inside
// DFlash2's trained sliding-window RoPE span (#1034 Hook B compact mode).
void dflash2_qkv_rope(const float* qkv, const ActT* q_norm, const ActT* k_norm, const DraftParams* p,
                      ActT* q_out, ActT* k_cache, ActT* v_cache, float rope_theta, cudaStream_t stream,
                      int compact_budget_tokens = 0);

// DFlash2 bidirectional local sliding-window block attention (QH = 4, exact per-query |p_key - p_query| < 2048).
std::size_t dflash2_attention_workspace_floats();
void dflash2_block_attention(const ActT* q, const ActT* k_cache, const ActT* v_cache,
                             const std::int32_t* ctx_pos, const DraftParams* p, float* ws, ActT* out,
                             cudaStream_t stream);

// Thermal-sparse DFlash2 block attention (#1034 Hook B): attends over budget_pages x 16 FP8 thermal context
// pages (indexed by active_pages) plus the 8 live BF16 block rows at k_block/v_block[DF2_WINDOW..DF2_WINDOW+7].
std::size_t dflash2_thermal_attention_workspace_floats(int budget_pages);
void dflash2_block_attention_thermal(const ActT* q, const void* k_global_fp8, const void* v_global_fp8,
                                     const ActT* k_block, const ActT* v_block, const std::int32_t* active_pages,
                                     int budget_pages, int global_ctx, float rope_theta, bool compact_rope,
                                     const DraftParams* p, float* ws, ActT* out, cudaStream_t stream);

// Exact per-row top-16 selection over base [rows, V] (ties broken by lowest index; remapped via map if non-null).
std::size_t dflash2_topk16_workspace_bytes(int rows);
void dflash2_topk16(const float* base, int rows, int V, const std::int32_t* map, float* cand_val,
                    std::int32_t* cand_idx, void* ws, cudaStream_t stream);

// Single-CTA left-to-right conditional candidate selector over GAMMA=7 steps, top-16 candidates, rank 256.
// Writes sparse draft_logits [7, V] (clearing prev_cand first), tokens [7], conf [7], qstats [7, 2],
// updates prev_cand [7, 16], and advances p->draws / p->round_start.
void dflash2_select_path(const float* cand_val, const std::int32_t* cand_idx, const float* g_proj,
                         const ActT* pred_cb, const ActT* succ_cb, std::int32_t* prev_cand,
                         float* draft_logits, int V, float softcap, bool softcap_after_correction,
                         std::int32_t* tokens, float* conf, float* qstats, DraftParams* p,
                         cudaStream_t stream);

// ---- Batched multi-slot DSpark helpers (S <= 4 active slots, shared weights, per-slot contexts) ---------

// Descriptor of up to kMaxBatchSlots active slots in a batched commit+draft step.
// Passed via a device pointer `const BatchSlotDesc* slots` so captured CUDA graphs for a given active slot
// count `S` work for any subset/permutation of physical slots without re-capture.
inline constexpr int kMaxBatchSlots = 4;

struct BatchSlotDesc {
  DraftParams* params[kMaxBatchSlots] = {};
  CtxLayers ctx[kMaxBatchSlots]{};
  ActT* f_rnn[kMaxBatchSlots] = {};
  ActT* state[kMaxBatchSlots] = {};
  ActT* latent[kMaxBatchSlots] = {};
  unsigned long long* picks[kMaxBatchSlots] = {};
  std::int32_t* tokens[kMaxBatchSlots] = {};
  float* conf[kMaxBatchSlots] = {};
  float* qstats[kMaxBatchSlots] = {};
  int count = 0;  // S in 1..kMaxBatchSlots
};

// Batched embed_block across S slots: writes res [S * BLOCK, H], xn [S * BLOCK, H], zeroes picks[s][0..6].
void embed_block_batch(const ActT* embed, const float* embed_norm, const ActT* mask_embed,
                       const ActT* in_norm, const BatchSlotDesc* slots, int S, ActT* res, ActT* xn,
                       cudaStream_t stream, bool embed_q4 = false, bool embed_q8 = false);

// Batched small commit across S slots (each slot commits up to max_commit <= BLOCK rows; total M = S * max_commit):
// xin is [3, S * max_commit, H], kv is [S * max_commit, 3 * 2 * KV_DIM].
void commit_mix_batch(const BatchSlotDesc* slots, int S, int max_commit, const ActT* alpha, const ActT* f_norm,
                      ActT* xin, cudaStream_t stream);
void commit_store_batch(const float* kv, const BatchSlotDesc* slots, int S, int max_commit, cudaStream_t stream);

// Single-slot chunked prefill commit using FP8 wkv_all_ (no BF16 wkv_ctx / cuBLASLt needed):
// `n` rows (1..chunk_stride, e.g. chunk_stride = 32) from `feats` [n, 4, H] at positions `start..start+n-1`.
void prefill_commit_mix(const ActT* feats, int n, int chunk_stride, bool last_piece, const ActT* alpha,
                        const CtxLayers& L, const ActT* f_norm, ActT* xin, ActT* f_rnn, cudaStream_t stream);
void prefill_commit_store(const float* kv, int n, int start, int keep_from_local, const CtxLayers& L,
                          cudaStream_t stream);

// Batched qkv_rope across S slots for layer `layer` (0..2): qkv is [S * BLOCK, QKV_ROWS], q_out is [S * BLOCK, Q_DIM].
void qkv_rope_batch(const float* qkv, const ActT* q_norm, const ActT* k_norm, const BatchSlotDesc* slots, int S,
                    int layer, ActT* q_out, bool local, int ctx, cudaStream_t stream);

// Graph-capturable single-slot block_attention that reads k_cache/v_cache/ctx_pos/params from device `slots[slot_idx]`.
void block_attention_slot(const ActT* q_slot, const BatchSlotDesc* slots, int slot_idx, int layer, int nkeys,
                          bool local, bool fp8, float* ws, ActT* out_slot, cudaStream_t stream);

// Compacts rows 1..draft_len of each slot's 8-row block from xn [S * BLOCK, H] into h [S * draft_len, H].
void gather_draft_h(const ActT* xn, int S, int draft_len, ActT* h, cudaStream_t stream);

// Batched Markov head across S slots (greedy-only: no [7, V] draft_logits scatter):
// draft_len in 1..GAMMA; h is [S * draft_len, H], part is [S * draft_len, RNN_OUT],
// cand_val/cand_idx/cand_logits are [S * draft_len, CANDIDATES].
void markov_pre_batch(const ActT* rnn_w, const ActT* h, const BatchSlotDesc* slots, int S, int draft_len, float* part,
                      cudaStream_t stream);
void markov_step_batch(int i, const ActT* rnn_w, const ActT* rnn_b, const ActT* w1, const float* part,
                       const std::int32_t* cand_idx, const BatchSlotDesc* slots, int S, int draft_len,
                       cudaStream_t stream);
void markov_logits_batch(int i, const ActT* fold_w, const ActT* fold_b, const float* cand_val,
                         const std::int32_t* cand_idx, const BatchSlotDesc* slots, int S, int draft_len,
                         float* cand_logits, cudaStream_t stream);
void markov_finish_batch(const std::int32_t* cand_idx, const float* cand_logits, const BatchSlotDesc* slots, int S,
                         int draft_len, cudaStream_t stream);

// Batched greedy acceptance across S slots (1 launch):
// For each active slot i in [0, S): checks target_argmax[slot_row0[i] + j] == slots->tokens[i][j] for j < slot_m[i]-1,
// writes out_accepted[i] = acc, out_commit[i] = acc + 1, out_next[i] = target_argmax[slot_row0[i] + acc],
// and updates slots->params[i] for the subsequent batched commit + draft:
//   commit_feats = taps + slot_row0[i] * 4 * H, ncommit = acc + 1, start = slot_pos[active_slots[i]],
//   anchor = out_next[i], P = start + acc + 1.
void batch_greedy_accept(const std::int32_t* target_argmax, const std::int32_t* active_slots,
                         const std::int32_t* slot_row0, const std::int32_t* slot_m,
                         const std::int64_t* slot_pos, const ActT* taps, const BatchSlotDesc* slots, int S,
                         std::int32_t* out_accepted, std::int32_t* out_commit, std::int32_t* out_next,
                         cudaStream_t stream);

}  // namespace ingine::kernels::draft
