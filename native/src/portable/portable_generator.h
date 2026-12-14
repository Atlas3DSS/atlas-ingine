// model::Generator adapter over PortableEngine (CUDA-free Vulkan/CPU backend) with strict
// per-namespace prefix-cache isolation, bypass-read/write enforcement, and global --no-prefix-cache support.
#pragma once

#include "ingine/generator.h"
#include "portable/portable_model.h"

#include <memory>
#include <string>

namespace ingine::portable {

class PortableGenerator final : public model::Generator {
 public:
  PortableGenerator(std::unique_ptr<PortableEngine> engine,
                    std::string model_id,
                    bool prefix_cache_enabled = true);

  std::string model_id() const override { return model_id_; }
  int max_model_len() const override { return engine_->config().max_ctx; }
  bool supports_logit_masker() const override { return false; }
  bool supports_kv_rollback() const override { return false; }
  bool handles_loop_guard_internally() const override { return true; }
  model::KvCacheMode kv_cache_mode() const override;

  model::GenerateStats generate(
      std::span<const std::int32_t> prompt,
      int max_new_tokens,
      const model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override;

  model::GenerateStats generate(
      const model::Prompt& prompt,
      int max_new_tokens,
      const model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
      const model::PrefillCallback& on_prefill) override;

  bool prefix_cache_enabled() const noexcept { return prefix_cache_enabled_; }
  bool has_cached_state() const noexcept { return state_cacheable_ && st_.length > 0; }
  const std::string& cached_namespace() const noexcept { return state_namespace_; }

 private:
  void clear_cached_state() noexcept;

  std::unique_ptr<PortableEngine> engine_;
  std::string model_id_;
  bool prefix_cache_enabled_ = true;
  bool state_cacheable_ = false;
  std::string state_namespace_;
  PortableState st_;
};

}  // namespace ingine::portable
