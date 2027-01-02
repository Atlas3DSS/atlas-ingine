// Native CUDA Generator & ModelBackend for Muse-Glimmer-1.5-30B (GGUF Q4_K, HF exact QAD fractional_q4 gs=256,
// HF ModelOpt NVFP4 gs=16, HF BF16, INGPACK1) with 3:1 Hybrid KV Cache, DFlash-2 speculative drafter (<15% auto-bypass),
// ViT-G/14 mmproj vision adapter, hot-loadable LoRA, and Plato's Key residual taps.
// Strictly CUDA-free header.
#pragma once

#include "backends/muse_glimmer/muse_glimmer_config.h"
#include "backends/muse_glimmer/muse_glimmer_cpu_ops.h"
#include "backends/muse_glimmer/muse_glimmer_weights.h"
#include "ingine/generator.h"
#include "ingine/model_backend.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ingine::backends::muse_glimmer {

struct MuseGlimmerGpuLoadOptions {
  std::filesystem::path model_path;
  std::filesystem::path dflash2_path;       // optional DFlash-2 GGUF or HF directory
  std::filesystem::path mmproj_path;        // optional mmproj GGUF or HF directory
  int max_ctx = 8192;
  int prefill_chunk = 64;
  int device_id = 0;
  HybridKvPolicy kv_policy = HybridKvPolicy::GlobalQ4LocalBf16;
  bool use_dynamic_int8_act = false;        // QAT dynamic per-token INT8 activation mode
  double dflash2_bypass_threshold_pct = 15.0;
  int dflash2_block_size = 16;
  int reasoning_budget_tokens = 2048;
  bool prefix_cache = true;
  bool run_kurtosis_preflight = true;
  std::optional<MuseGlimmerAdapterHooks> adapter_hooks = std::nullopt;
};

struct MuseGlimmerGpuLoadStats {
  double load_ms = 0.0;
  std::uint64_t backbone_vram_bytes = 0;
  std::uint64_t drafter_vram_bytes = 0;
  std::uint64_t kv_vram_bytes = 0;
  std::uint64_t scratch_vram_bytes = 0;
  std::string device_arch;
};

class MuseGlimmerGpuEngine final : public ingine::model::ModelBackend {
 public:
  using ingine::model::Generator::generate;
  explicit MuseGlimmerGpuEngine(const MuseGlimmerGpuLoadOptions& opts);
  ~MuseGlimmerGpuEngine() override;

  MuseGlimmerGpuEngine(const MuseGlimmerGpuEngine&) = delete;
  MuseGlimmerGpuEngine& operator=(const MuseGlimmerGpuEngine&) = delete;

  // ingine::model::ModelBackend interface
  const ingine::model::BackendCapabilities& capabilities() const override;
  const ingine::model::WorkerProfile& worker_profile() const override;
  const ingine::model::BackendStateIdentity& state_identity() const override;
  void reset_session() override;

  // ingine::model::Generator interface
  std::string model_id() const override;
  int max_model_len() const override;
  bool supports_images() const override;
  bool supports_kv_rollback() const override { return true; }
  std::string model_family() const override { return "muse_glimmer"; }
  std::string backend_name() const override { return "muse_glimmer-cuda"; }
  std::string device_arch() const override;

  ingine::model::GenerateStats generate(std::span<const std::int32_t> prompt, int max_new_tokens,
                                        const ingine::model::Sampling& sampling,
                                        std::span<const std::int32_t> stop_ids,
                                        const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override;

  ingine::model::GenerateStats generate(const ingine::model::Prompt& prompt, int max_new_tokens,
                                        const ingine::model::Sampling& sampling,
                                        std::span<const std::int32_t> stop_ids,
                                        const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override;

  // Direct low-level forward pass on GPU (used by GPU-vs-CPU parity tests & PVF-T harnesses).
  // Resets session KV if `reset_kv == true`, runs `tokens` from current seq_len, returns FP32 logits for last token
  // (or all tokens when `all_logits == true`).
  std::vector<float> forward_logits_gpu(std::span<const std::int32_t> tokens, bool reset_kv = false,
                                        bool all_logits = false);

  // Hot-swap or clear LoRA / Plato's Key residual tap hooks at runtime.
  void set_adapter_hooks(std::optional<MuseGlimmerAdapterHooks> hooks);

  // Encode RGB image through loaded mmproj vision adapter (throws if mmproj not loaded).
  VisionEncodeOutput encode_image(std::span<const std::uint8_t> rgb, int width, int height);

  [[nodiscard]] const MuseGlimmerConfig& config() const noexcept;
  [[nodiscard]] const MuseGlimmerGpuLoadStats& load_stats() const noexcept;
  [[nodiscard]] MuseGlimmerTelemetry telemetry() const;
  [[nodiscard]] std::string telemetry_json() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Registers ModelFamily::MuseGlimmer in ingine::model::BackendRegistry.
void register_muse_glimmer_cuda_backend();

}  // namespace ingine::backends::muse_glimmer
