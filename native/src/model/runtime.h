// The model runtime shared by the Generator, the Prefiller and the speculative loop: one CUDA stream, the
// weights and ablation, the request state, and the fused decode step (fast.FastDecoder.decode) per call
// width M in {1, 2, 4, 8} replayed as CUDA graphs (engine.Engine.steps / graphs), with the state
// accessors engine.Engine._snapshot/_restore/_rollback need.
//
// Decode inputs live in device buffers the graphs read: buffers(m).token (int64 [m], one int64 [8] buffer
// shared by every width) and pos() (int64 [1], the first row's position; row i is at pos + i). Outputs:
// buffers(m).logits (fp32 [m, UNPADDED_VOCAB], softcapped), buffers(m).taps (bf16 [m, 4, H]) and, for widths
// captured with history, buffers(m).hist_*. Width 1 runs without history; widths 2, 4 and 8 (created when
// spec is on) with history (engine.py).
//
// Pipelined width-1 decoding (chain_*): a step's input token is the previous step's sampled token, moved on
// the device, so the host launches step N+1 before it reads token N; a step launched past the end of the
// generation (stop token, cancel) is undone. Device-selected verify widths (capture_switch, record_*): the
// speculative loop picks the verify width on the device, so the verify call is launched before the draft
// it depends on has finished.
#pragma once

#include "kernels/common/persona_abi.h"
#include "model/expert_cache.h"
#include "model/paged_expert_cache.h"
#include "model/model_data.h"
#include "model/model_kernels.h"
#include "model/paged_kv.h"
#include "model/persona_runtime.h"

#include "core/host_memory.h"

#include "ingine/generator.h"

#include "core/gpu_compat.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <span>
#include <vector>

namespace ingine::model {

struct SpecExecutionCounters {
  std::uint64_t switch_verify_launches = 0;
  std::uint64_t switch_accept_launches = 0;
  std::uint64_t eager_verify_launches = 0;
  std::uint64_t eager_accept_launches = 0;
  std::uint64_t switch_capture_fallbacks = 0;
};

// Returns true when `err` represents an unsupported driver/runtime/conditional-SWITCH error suitable for
// controlled eager fallback rather than aborting.
bool is_conditional_switch_unsupported_error(cudaError_t err) noexcept;

// Test/fault-injection hook: forces the next Runtime::try_capture_switch construction after the HAL probe to
// behave as if CUDA returned `err` (automatically resets to cudaSuccess once consumed).
void fail_next_switch_capture(cudaError_t err) noexcept;

SpecExecutionCounters spec_execution_counters() noexcept;
void reset_spec_execution_counters() noexcept;
void record_spec_execution(bool is_verify, bool used_switch) noexcept;

// ---- loading (weights.load + FastDecoder._concat_projections/_stack_layer_params/_fp8_dense,
// model.Ablation.load/none, model.State)
Weights load_weights(const std::filesystem::path& model_dir, bool dense_fp8, cudaStream_t stream,
                     const OffloadConfig& offload = {});
Weights load_weights_sharded(const std::filesystem::path& model_dir, bool dense_fp8, cudaStream_t stream,
                             int tp_rank, int tp_size, bool keep_full_unembed = false);
// One layer as weights.load_layer (+ the decoder's derived tensors), for kernel tests; owns its memory.
Layer load_layer(const std::filesystem::path& model_dir, int l, bool dense_fp8, cudaStream_t stream,
                 std::vector<DeviceBuffer>& storage);
Ablation load_ablation(const std::filesystem::path& path);  // empty path: Ablation.none()
State make_state(int max_ctx, bool kv_fp8, bool kv_q4 = false, const PagedKvConfig& paged_kv = {},
                 bool kv_last_full = false, int loop_passes = PASSES);
Buffers make_buffers(int m, int loop_passes = PASSES, LoopCdMode loopcd_mode = LoopCdMode::Off);

// model.State.reset: ring_pos = -1, conv states = 0, length = 0 (caches keep their contents).
void reset_state(State& state, cudaStream_t stream);

// ---- fast.FastDecoder
class Decoder {
 public:
  Decoder(const Weights& w, const Ablation& abl, State& st, bool pdl = true,
          LoopCdMode loopcd_mode = LoopCdMode::Off, float loopcd_omega = 0.0f);
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  // fast.FastDecoder.decode: runs b.m consecutive tokens b.token at positions *pos, *pos + 1, ...;
  // logits in b.logits, taps in b.taps, conv inputs in b.hist_* when `history`. Graph capturable once it
  // ran eagerly for `b` (pointer tables are built on first use).
  // Optional `full_active_offset` (> 0 for compacted full-layer KV): logical_pos = *pos, active physical
  // full-layer length = *pos - full_active_offset (0 => stock uncompacted behavior).
  void decode(Buffers& b, const std::int64_t* pos, bool history, cudaStream_t stream,
              const kernels::persona::PersonaDeviceTable* hooks = nullptr,
              std::int64_t full_active_offset = 0);

  // Opt-in FP64 evaluation of the full-attention log-scaling tau(pos) (kernels/common/log_scale_tau.h).
  // Off by default so existing outputs are unchanged; set before the first decode() (a captured CUDA graph
  // keeps the value it was captured with). The two forms differ by at most 1 ulp of tau; the switch is for
  // reproducing outputs computed with the FP64 form bit for bit.
  void set_log_scale_tau_fp64(bool on) noexcept { tau_fp64_ = on; }
  bool log_scale_tau_fp64() const noexcept { return tau_fp64_; }

 private:
  const std::int64_t* block_table(const std::vector<const float*>& blocks);

  const Weights& w_;
  const Ablation& abl_;
  State& st_;
  bool pdl_;
  LoopCdMode loopcd_mode_ = LoopCdMode::Off;
  float loopcd_omega_ = 0.0f;
  bool tau_fp64_ = false;
  DeviceBuffer attn_ws_;  // attn workspace for up to 8 rows (zeroed once)
  DeviceBuffer gates_ws_;  // message_gates non-cluster fallback workspace (zeroed once)
  DeviceBuffer router_ws_;  // router / router_hooked non-cluster fallback workspace (zeroed once)
  DeviceBuffer moe_down_ws_;  // Per-decoder MoE workspace: EXL3 moe_down (288 KiB) & pre-SM80 NVFP4 dp4a M>1 scratch (90 KiB)
  std::map<std::vector<const float*>, DeviceBuffer> tables_;  // device pointer tables for mix
  std::array<DeviceBuffer, 2> segments_;  // proj segment tables: [single-input sliding, three-input]
  DeviceBuffer full_segments_;
};

// An instantiated CUDA graph (move-only).
class GraphExec {
 public:
  GraphExec() = default;
  explicit GraphExec(cudaGraphExec_t exec) : exec_(exec) {}
  ~GraphExec();
  GraphExec(GraphExec&& o) noexcept : exec_(o.exec_) { o.exec_ = nullptr; }
  GraphExec& operator=(GraphExec&& o) noexcept;
  GraphExec(const GraphExec&) = delete;
  GraphExec& operator=(const GraphExec&) = delete;

  void launch(cudaStream_t stream) const;
  explicit operator bool() const { return exec_ != nullptr; }

 private:
  cudaGraphExec_t exec_ = nullptr;
};

// ---- Runtime
class Runtime {
 public:
  // Loads the weights (options.model_dir, dense_fp8) and ablation (options.ablation).
  explicit Runtime(const RuntimeOptions& options);
  // Uses the given weights and ablation (tests, tools); options.model_dir and ablation are not read.
  Runtime(const RuntimeOptions& options, Weights weights, Ablation ablation);
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  const RuntimeOptions& options() const { return options_; }
  cudaStream_t stream() const { return stream_; }
  const Weights& weights() const { return weights_; }
  const Ablation& ablation() const { return ablation_; }
  State& state() { return state_; }
  const State& state() const { return state_; }

  // Call widths available: {1}, or {1, 2, 4, 8} with options.spec.
  bool has_width(int m) const;
  std::span<const int> verify_widths() const;  // {2, 4, 8} with spec, else empty
  bool needs_eager_step() const noexcept;           // true when host dispatch or streamed paged KV is active
  bool supports_conditional_graphs() const noexcept; // false if runtime/env disables conditional graph nodes
  bool has_verify_graph() const noexcept;           // false when conditional graphs are disabled or host dispatch is needed
  Buffers& buffers(int m);
  std::int64_t* pos() { return static_cast<std::int64_t*>(pos_.p); }

  // Stream-ordered step inputs: buffers(tokens.size()).token = tokens, pos = position (a kernel; no copy).
  void set_inputs(std::span<const std::int32_t> tokens, int position);
  // Replays width m's graph; returns buffers(m).logits (device). Stream-ordered, no host sync.
  const float* run_step(int m);
  // set_inputs + run_step for one token (engine._decode_logits).
  const float* decode_logits(std::int32_t token, int position);
  // The same step without graphs (validation, tests, and compacted elastic KV decode with full_active_offset > 0).
  const float* run_step_eager(int m, std::int64_t full_active_offset = 0);

  // ---- pipelined width-1 decoding
  // After a sampler wrote the token of `position` to `sampled` (device int32 [1]): the width-1 inputs become
  // (*sampled, position), the token is published to the host, and what the step at `position` will overwrite
  // is recorded (StepUndo, by position parity). Stream-ordered; chain_token(position) waits for it.
  void chain_advance(const std::int32_t* sampled, int position);
  // Waits for chain_advance(position) and returns its token.
  std::int32_t chain_token(int position);
  // Undoes the width-1 step at `position`: it must be the last decode step run, launched after
  // chain_advance(position) and before any later chain_advance. Stream-ordered.
  void chain_undo(int position);

  // engine._snapshot/_restore over ring_pos + conv states (device copies, stream-ordered).
  struct Snapshot {
    std::vector<DeviceBuffer> tensors;
  };
  Snapshot snapshot();
  void restore(const Snapshot& snap);

  // Prompt checkpoints: everything a decode step or prefill at later positions overwrites (the sliding rings
  // with their positions and the conv states; the full-attention caches are position-addressed and need
  // only the length). save_checkpoint copies it to `dst` (device or pinned host memory, checkpoint_bytes()
  // long); restore_checkpoint puts it back, so the state equals the one at the save up to rows past its
  // length, which nothing reads before overwriting. Stream-ordered.
  std::size_t checkpoint_bytes() const;
  std::size_t save_checkpoint(void* dst);
  std::size_t restore_checkpoint(const void* src);

  // Conversation parking: a checkpoint holds everything but the full-attention caches; save_full_rows copies
  // their rows [0, n) (k and v of every full visit, positions 0..n-1) to `dst` (device or pinned host memory,
  // full_rows_bytes(n) long, packed), restore_full_rows puts them back. A checkpoint taken at length n plus
  // its full rows [0, n) restore the state exactly, whatever ran in between. Stream-ordered.
  std::size_t full_rows_bytes(int n) const;
  std::size_t save_full_rows(void* dst, int n);
  std::size_t restore_full_rows(const void* src, int n);

  // Speculative rollback (engine._generate_spec / _rollback). save_verify before a verify call of m rows at
  // P..P+m-1 saves the conv states and the ring slots (P + i) % WINDOW the call will overwrite;
  // rollback(P, commit, m) after it leaves the state as after its first `commit` rows (no-op if
  // commit == m). Uses buffers(m).hist_* (the call must run with history). Stream-ordered kernels.
  void save_verify(int P, int m);
  void rollback(int P, int commit, int m);

  // ---- device-selected verify widths (graph building; `stream` is a capturing stream)
  // A graph of `head` (captured; it must set the switch condition to an index into verify_widths()) followed
  // by a switch node whose branch i is `branch(verify_widths()[i])` (captured).
  // try_capture_switch returns an empty GraphExec and disables conditional graphs on controlled unsupported
  // driver/runtime/SWITCH failures; capture_switch throws if conditional SWITCH graphs are unavailable.
  GraphExec try_capture_switch(const std::function<cudaError_t(cudaStream_t, cudaGraphConditionalHandle)>& head,
                               const std::function<void(cudaStream_t, int)>& branch);
  GraphExec capture_switch(const std::function<cudaError_t(cudaStream_t, cudaGraphConditionalHandle)>& head,
                           const std::function<void(cudaStream_t, int)>& branch);
  // Mech-interp / persona runtime hooks: fixed-address device table + dual unhooked/hooked CUDA graphs.
  PersonaRuntime& persona_runtime() { return *persona_rt_; }
  const PersonaRuntime& persona_runtime() const { return *persona_rt_; }
  bool hooked_active() const { return persona_rt_ && persona_rt_->active(); }
  const kernels::persona::PersonaDeviceTable* active_hooks() const {
    return hooked_active() ? persona_rt_->device_table() : nullptr;
  }
  void set_persona(const persona::PersonaProfile* profile, const PersonaTapConfig& taps = {});
  void ensure_hooked_graphs();

  // Records width m's decode step, save_verify(*pos(), m) and rollback(*pos(), *accepted + 1, m) on `stream`
  // (positions and the accepted count read on the device).
  void record_step(int m, cudaStream_t stream, bool hooked = false);
  void record_save_verify(int m, cudaStream_t stream);
  void record_rollback(int m, const std::int32_t* accepted, cudaStream_t stream);
  std::int64_t* tokens() { return static_cast<std::int64_t*>(token_.p); }  // the shared int64 [8] input tokens

 private:
  void init();
  void capture(int m, bool history);
  void capture_hooked(int m, bool history);
  StatePtrs state_ptrs() const;

  RuntimeOptions options_;
  cudaStream_t stream_ = nullptr;
  Weights weights_;
  Ablation ablation_;
  State state_;
  std::unique_ptr<Decoder> decoder_;
  std::unique_ptr<PersonaRuntime> persona_rt_;
  DeviceBuffer pos_, token_;
  DeviceBuffer thermal_heat_;  // optional [max_pages] FP32 causal thermal page heat (#1034)
  std::map<int, Buffers> buffers_;
  std::map<int, bool> history_;
  std::map<int, cudaGraphExec_t> graphs_;
  std::map<int, cudaGraphExec_t> hooked_graphs_;
  std::vector<int> verify_widths_;
  bool supports_conditional_graphs_ = false;
  // rollback scratch (VerifyBackup) and the width-1 undo records (StepUndo by position parity)
  DeviceBuffer backup_storage_;
  VerifyBackup backup_{};
  std::array<DeviceBuffer, 2> undo_storage_;
  std::array<StepUndo, 2> undo_{};
  MappedHostBuffer chain_host_;  // int32 [2]: tokens published by chain_advance, by position parity
  std::array<cudaEvent_t, 2> chain_done_{};
  cudaStream_t capture_stream_ = nullptr;
};

// The Generator (make_generator) over given weights and ablation, for tests: plain decoding only
// (options.spec needs the drafter's files in model_dir).
std::unique_ptr<Generator> make_generator(const RuntimeOptions& options, Weights weights, Ablation ablation);

}  // namespace ingine::model
