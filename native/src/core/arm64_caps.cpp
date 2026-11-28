#include "core/arm64_caps.h"

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace ingine::hal {

Arm64Caps query_arm64_caps() noexcept {
  Arm64Caps caps{};
#ifdef INGINE_HAVE_KLEIDIAI
  caps.kleidiai_compiled = (INGINE_HAVE_KLEIDIAI != 0);
#endif

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
  const unsigned long hwcap = ::getauxval(AT_HWCAP);
  const unsigned long hwcap2 = ::getauxval(AT_HWCAP2);

#ifdef HWCAP_ASIMD
  constexpr unsigned long kHwcapAsimd = HWCAP_ASIMD;
#else
  constexpr unsigned long kHwcapAsimd = (1ul << 1);
#endif
#ifdef HWCAP_FPHP
  constexpr unsigned long kHwcapFphp = HWCAP_FPHP;
#else
  constexpr unsigned long kHwcapFphp = (1ul << 9);
#endif
#ifdef HWCAP_ASIMDHP
  constexpr unsigned long kHwcapAsimdhp = HWCAP_ASIMDHP;
#else
  constexpr unsigned long kHwcapAsimdhp = (1ul << 10);
#endif
#ifdef HWCAP_ASIMDDP
  constexpr unsigned long kHwcapAsimddp = HWCAP_ASIMDDP;
#else
  constexpr unsigned long kHwcapAsimddp = (1ul << 20);
#endif
#ifdef HWCAP_SVE
  constexpr unsigned long kHwcapSve = HWCAP_SVE;
#else
  constexpr unsigned long kHwcapSve = (1ul << 22);
#endif
#ifdef HWCAP2_SVE2
  constexpr unsigned long kHwcap2Sve2 = HWCAP2_SVE2;
#else
  constexpr unsigned long kHwcap2Sve2 = (1ul << 1);
#endif
#ifdef HWCAP2_I8MM
  constexpr unsigned long kHwcap2I8mm = HWCAP2_I8MM;
#else
  constexpr unsigned long kHwcap2I8mm = (1ul << 13);
#endif
#ifdef HWCAP2_BF16
  constexpr unsigned long kHwcap2Bf16 = HWCAP2_BF16;
#else
  constexpr unsigned long kHwcap2Bf16 = (1ul << 14);
#endif

  caps.asimd = (hwcap & kHwcapAsimd) != 0;
  caps.fp16 = (hwcap & (kHwcapFphp | kHwcapAsimdhp)) == (kHwcapFphp | kHwcapAsimdhp);
  caps.dotprod = (hwcap & kHwcapAsimddp) != 0;
  caps.sve = (hwcap & kHwcapSve) != 0;
  caps.sve2 = (hwcap2 & kHwcap2Sve2) != 0;
  caps.i8mm = (hwcap2 & kHwcap2I8mm) != 0;
  caps.bf16 = (hwcap2 & kHwcap2Bf16) != 0;
#endif

  return caps;
}

}  // namespace ingine::hal
