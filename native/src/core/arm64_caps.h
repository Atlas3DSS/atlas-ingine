// Runtime ARM64 CPU capability detection (HWCAPs + KleidiAI compile availability).
#pragma once

namespace ingine::hal {

struct Arm64Caps {
  bool asimd = false;
  bool fp16 = false;
  bool dotprod = false;
  bool i8mm = false;
  bool bf16 = false;
  bool sve = false;
  bool sve2 = false;
  bool kleidiai_compiled = false;
};

Arm64Caps query_arm64_caps() noexcept;

}  // namespace ingine::hal
