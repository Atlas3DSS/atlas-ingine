// Pure CUDA-free and ROCm-SDK-free C++20 AMDGPU user-space HCQ packet encoders (PM4 Type-3, SDMA6/4,
// 64-byte HSA AQL) plus KFD CWSR queue sizing and zero-HIP-runtime in-place decode-step patch tables.
//
// Register addresses, packet opcodes, and CWSR sizing formulas follow AMD public ISA/KFD documentation
// and patterns studied from tinygrad (github.com/tinygrad/tinygrad @ d374ba7, MIT; see NOTICE).
// Host-unit-testable on any OS with zero ROCm/HIP/CUDA headers required.
#pragma once

#include "core/vendor_policy.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ingine::vendor::hip::hcq {

enum class ArchGeneration : std::uint8_t {
  Gfx9Cdna = 9,
  Gfx11Rdna3 = 11,
  Gfx12Rdna4 = 12,
};

constexpr ArchGeneration arch_generation_for(ArchFamily family) noexcept {
  switch (family) {
    case ArchFamily::Cdna1:
    case ArchFamily::Cdna2:
    case ArchFamily::Cdna3:
    case ArchFamily::Cdna4:
      return ArchGeneration::Gfx9Cdna;
    case ArchFamily::Rdna4:
      return ArchGeneration::Gfx12Rdna4;
    case ArchFamily::Rdna3:
    case ArchFamily::Rdna35:
    default:
      return ArchGeneration::Gfx11Rdna3;
  }
}

constexpr std::uint32_t lo32(std::uint64_t v) noexcept { return static_cast<std::uint32_t>(v & 0xffffffffull); }
constexpr std::uint32_t hi32(std::uint64_t v) noexcept { return static_cast<std::uint32_t>(v >> 32); }

constexpr std::size_t align_up(std::size_t value, std::size_t align) noexcept {
  if (align <= 1u || value == 0u) return value;
  const std::size_t rem = value % align;
  return rem == 0u ? value : (value + (align - rem));
}

constexpr std::uint32_t ceil_div_u32(std::uint32_t a, std::uint32_t b) noexcept {
  return b == 0u ? 0u : ((a + b - 1u) / b);
}

// ---------------------------------------------------------------------------
// PM4 Type-3 Opcodes & Constants (pm4_nv / pm4_soc15)
// ---------------------------------------------------------------------------
inline constexpr std::uint32_t kPm4PacketType3 = 3u;

inline constexpr std::uint32_t kPm4OpNop = 0x10u;
inline constexpr std::uint32_t kPm4OpDispatchDirect = 0x15u;
inline constexpr std::uint32_t kPm4OpPredExec = 0x23u;
inline constexpr std::uint32_t kPm4OpWaitRegMem = 0x3cu;
inline constexpr std::uint32_t kPm4OpIndirectBuffer = 0x3fu;
inline constexpr std::uint32_t kPm4OpCopyData = 0x40u;
inline constexpr std::uint32_t kPm4OpEventWrite = 0x46u;
inline constexpr std::uint32_t kPm4OpReleaseMem = 0x49u;
inline constexpr std::uint32_t kPm4OpAcquireMem = 0x58u;
inline constexpr std::uint32_t kPm4OpSetShReg = 0x76u;

inline constexpr std::uint32_t kPm4SetShRegStart = 0x2c00u;
inline constexpr std::uint32_t kPm4SetShRegEnd = 0x3000u;
inline constexpr std::uint32_t kPm4IndirectBufferValid = 0x00800000u;

inline constexpr std::uint32_t kPm4CsPartialFlushEventType = 0x7u;
inline constexpr std::uint32_t kPm4EventIndexPartialFlush = 0x4u;
inline constexpr std::uint32_t kPm4CacheFlushAndInvTsEvent = 0x14u;
inline constexpr std::uint32_t kPm4ReleaseMemEventIndexEop = 0x5u;
inline constexpr std::uint32_t kPm4ReleaseMemDataSel32Low = 0x1u;
inline constexpr std::uint32_t kPm4ReleaseMemDataSelGpuClock = 0x3u;
inline constexpr std::uint32_t kPm4ReleaseMemIntSelNone = 0x0u;
inline constexpr std::uint32_t kPm4ReleaseMemIntSelInterruptAfterWriteConfirm = 0x2u;

inline constexpr std::uint32_t kWaitRegMemFuncEq = 3u;
inline constexpr std::uint32_t kWaitRegMemFuncNeq = 4u;
inline constexpr std::uint32_t kWaitRegMemFuncGeq = 5u;
inline constexpr std::uint32_t kWaitRegMemSpaceMemory = 0x10u;
inline constexpr std::uint32_t kWaitRegMemOpRegDone = 0x40u;

// GC SH compute register offsets (identical across gc_11_0_0 / gc_12_0_1 / gc_9_4_3 except RSRC3).
inline constexpr std::uint32_t kRegComputeDispatchInitiator = 0x2e00u;
inline constexpr std::uint32_t kRegComputeStartX = 0x2e04u;
inline constexpr std::uint32_t kRegComputePgmLo = 0x2e0cu;
inline constexpr std::uint32_t kRegComputeDispatchScratchBaseLo = 0x2e10u;
inline constexpr std::uint32_t kRegComputePgmRsrc1 = 0x2e12u;
inline constexpr std::uint32_t kRegComputePgmRsrc2 = 0x2e13u;
inline constexpr std::uint32_t kRegComputeResourceLimits = 0x2e15u;
inline constexpr std::uint32_t kRegComputeTmpringSize = 0x2e18u;
inline constexpr std::uint32_t kRegComputeRestartX = 0x2e1bu;
inline constexpr std::uint32_t kRegComputePgmRsrc3Gfx11Plus = 0x2e28u;
inline constexpr std::uint32_t kRegComputePgmRsrc3Gfx9 = 0x2e2du;
inline constexpr std::uint32_t kRegComputeUserData0 = 0x2e40u;

// NV (gfx11/gfx12) ACQUIRE_MEM GCR_CNTL bitmasks.
inline constexpr std::uint32_t kNvAcquireGliInv = 0x0001u;
inline constexpr std::uint32_t kNvAcquireGlmWb = 0x0010u;
inline constexpr std::uint32_t kNvAcquireGlmInv = 0x0020u;
inline constexpr std::uint32_t kNvAcquireGlkWb = 0x0040u;
inline constexpr std::uint32_t kNvAcquireGlkInv = 0x0080u;
inline constexpr std::uint32_t kNvAcquireGlvInv = 0x0100u;
inline constexpr std::uint32_t kNvAcquireGl1Inv = 0x0200u;
inline constexpr std::uint32_t kNvAcquireGl2Inv = 0x4000u;
inline constexpr std::uint32_t kNvAcquireGl2Wb = 0x8000u;

// SOC15 (gfx9) ACQUIRE_MEM CP_COHER_CNTL bitmasks.
inline constexpr std::uint32_t kGfx9AcquireTcWb = 0x00040000u;
inline constexpr std::uint32_t kGfx9AcquireTcl1 = 0x00400000u;
inline constexpr std::uint32_t kGfx9AcquireTc = 0x00800000u;
inline constexpr std::uint32_t kGfx9AcquireShKcache = 0x08000000u;
inline constexpr std::uint32_t kGfx9AcquireShIcache = 0x20000000u;
inline constexpr std::uint32_t kGfx9AcquirePollInterval = 0x0000000au;

// RELEASE_MEM cache flush masks.
inline constexpr std::uint32_t kNvReleaseCacheFlush =
    0x00001000u | 0x00002000u | 0x00004000u | 0x00008000u | 0x00100000u | 0x00200000u | 0x00400000u;
inline constexpr std::uint32_t kGfx9ReleaseCacheFlush = 0x00008000u | 0x00080000u;

constexpr std::uint32_t pm4_packet3(std::uint32_t opcode, std::uint32_t payload_dwords_minus_1) noexcept {
  return (kPm4PacketType3 << 30) | ((opcode & 0xffu) << 8) | ((payload_dwords_minus_1 & 0x3fffu) << 16);
}

constexpr std::uint32_t encode_dispatch_initiator(ArchGeneration gen, bool wave32) noexcept {
  // force_start_at_000=1 (bit 2) | compute_shader_en=1 (bit 0); cs_w32_en (bit 15) on gfx11+.
  std::uint32_t v = 0x5u;
  if (gen != ArchGeneration::Gfx9Cdna && wave32) v |= 0x8000u;
  return v;
}

constexpr std::uint32_t tmpring_wavesize_mask(ArchGeneration gen) noexcept {
  switch (gen) {
    case ArchGeneration::Gfx9Cdna:
      return 0x1fffu;   // GC 9.4.3 bits 12:24 (13 bits)
    case ArchGeneration::Gfx11Rdna3:
      return 0x7fffu;   // GC 11.0.0 / gfx1151 bits 12:26 (15 bits)
    case ArchGeneration::Gfx12Rdna4:
      return 0x3ffffu;  // GC 12.0.1 bits 12:29 (18 bits)
  }
  return 0x1fffu;
}

constexpr std::uint32_t encode_tmpring_size(ArchGeneration gen, std::uint32_t waves, std::uint32_t wavesize) noexcept {
  return (waves & 0xfffu) | ((wavesize & tmpring_wavesize_mask(gen)) << 12);
}

constexpr std::uint64_t compute_scratch_wavesize(ArchGeneration gen, std::uint32_t private_segment_size) noexcept {
  const std::uint64_t p = private_segment_size > 128u ? static_cast<std::uint64_t>(private_segment_size) : 128ull;
  const std::uint64_t align = (gen == ArchGeneration::Gfx9Cdna) ? 1024ull : 256ull;
  return (p * 64ull + align - 1ull) / align;
}

// Kernel metadata parsed from AMDHSA kernel descriptor (.rodata) for direct PM4/AQL dispatch.
struct KernelDispatchDesc {
  std::uint64_t entry_va = 0;         // program base + entry_point_offset (256B aligned)
  std::uint64_t kernel_object_va = 0; // program base + desc_offset (used by HSA AQL)
  std::uint32_t rsrc1 = 0;
  std::uint32_t rsrc2 = 0;
  std::uint32_t rsrc3 = 0;
  std::uint32_t private_segment_size = 0;
  std::uint32_t group_segment_size = 0;
  std::uint32_t kernargs_segment_size = 0;
  bool wave32 = true;
  bool enable_dispatch_ptr = false;
  bool enable_private_segment_sgpr = false;
};

// Dword offsets inside a recorded Pm4CommandBuilder allowing O(1) decode-step in-place patching
// of kernarg pointer (plus derived dispatch_ptr when enabled) and launch grid without hipGraphExecUpdate.
struct DispatchPatchHandle {
  std::size_t kernarg_lo_dw = 0;
  std::size_t kernarg_hi_dw = 0;
  std::size_t dispatch_ptr_lo_dw = 0;
  std::size_t dispatch_ptr_hi_dw = 0;
  std::uint32_t kernargs_segment_size = 0;
  std::size_t grid_x_dw = 0;
  std::size_t grid_y_dw = 0;
  std::size_t grid_z_dw = 0;
  bool has_dispatch_ptr = false;
  bool valid = false;
};

struct PredExecScope {
  std::size_t pred_word_dw = 0;
  std::size_t body_start_dw = 0;
  bool active = false;
};

class Pm4CommandBuilder {
 public:
  explicit Pm4CommandBuilder(ArchGeneration gen, std::uint32_t xcc_count = 1u)
      : gen_(gen), xcc_count_(xcc_count == 0u ? 1u : xcc_count) {}

  [[nodiscard]] ArchGeneration generation() const noexcept { return gen_; }
  [[nodiscard]] std::uint32_t xcc_count() const noexcept { return xcc_count_; }
  [[nodiscard]] const std::vector<std::uint32_t>& words() const noexcept { return words_; }
  [[nodiscard]] std::size_t size_dwords() const noexcept { return words_.size(); }
  [[nodiscard]] std::size_t size_bytes() const noexcept { return words_.size() * sizeof(std::uint32_t); }
  void clear() noexcept { words_.clear(); }

  void emit_pkt3(std::uint32_t opcode, std::initializer_list<std::uint32_t> payload) {
    if (payload.size() == 0u) throw std::invalid_argument("PM4 PACKET3 requires >= 1 payload dword");
    words_.push_back(pm4_packet3(opcode, static_cast<std::uint32_t>(payload.size() - 1u)));
    words_.insert(words_.end(), payload.begin(), payload.end());
  }

  void set_sh_reg_words(std::uint32_t reg_addr, const std::uint32_t* vals, std::size_t count) {
    if (reg_addr < kPm4SetShRegStart || reg_addr >= kPm4SetShRegEnd) {
      throw std::invalid_argument("PM4 SET_SH_REG address outside [0x2c00, 0x3000)");
    }
    if (count == 0u) throw std::invalid_argument("PM4 SET_SH_REG requires >= 1 value");
    words_.push_back(pm4_packet3(kPm4OpSetShReg, static_cast<std::uint32_t>(count)));
    words_.push_back(reg_addr - kPm4SetShRegStart);
    words_.insert(words_.end(), vals, vals + count);
  }

  void set_sh_reg(std::uint32_t reg_addr, std::initializer_list<std::uint32_t> vals) {
    set_sh_reg_words(reg_addr, vals.begin(), vals.size());
  }

  void set_sh_reg64(std::uint32_t reg_addr, std::uint64_t val) {
    const std::uint32_t pair[2] = {lo32(val), hi32(val)};
    set_sh_reg_words(reg_addr, pair, 2u);
  }

  [[nodiscard]] PredExecScope pred_exec_begin(std::uint32_t xcc_mask) {
    PredExecScope scope;
    if (xcc_count_ <= 1u) return scope;
    words_.push_back(pm4_packet3(kPm4OpPredExec, 0u));
    scope.pred_word_dw = words_.size();
    words_.push_back((xcc_mask & 0xffu) << 24);
    scope.body_start_dw = words_.size();
    scope.active = true;
    return scope;
  }

  void pred_exec_end(PredExecScope& scope) {
    if (!scope.active) return;
    const std::size_t body_dwords = words_.size() - scope.body_start_dw;
    if (body_dwords > 0x00ffffffu) throw std::overflow_error("PM4 PRED_EXEC body exceeds 24-bit dword count");
    words_[scope.pred_word_dw] |= static_cast<std::uint32_t>(body_dwords);
    scope.active = false;
  }

  void cs_partial_flush() {
    const std::uint32_t ev = kPm4CsPartialFlushEventType | (kPm4EventIndexPartialFlush << 8);
    emit_pkt3(kPm4OpEventWrite, {ev});
  }

  void acquire_mem(std::uint64_t addr = 0ull, std::uint64_t size = ~0ull, bool gli = true, bool glm = true,
                   bool glk = true, bool glv = true, bool gl1 = true, bool gl2 = true) {
    if (gen_ != ArchGeneration::Gfx9Cdna) {
      std::uint32_t gcr = 0u;
      if (gli) gcr |= kNvAcquireGliInv;
      if (glm) gcr |= kNvAcquireGlmInv | kNvAcquireGlmWb;
      if (glk) gcr |= kNvAcquireGlkInv | kNvAcquireGlkWb;
      if (glv) gcr |= kNvAcquireGlvInv;
      if (gl1) gcr |= kNvAcquireGl1Inv;
      if (gl2) gcr |= kNvAcquireGl2Inv | kNvAcquireGl2Wb;
      emit_pkt3(kPm4OpAcquireMem, {0u, lo32(size), hi32(size), lo32(addr), hi32(addr), 0u, gcr});
      return;
    }
    std::uint32_t coher = 0u;
    if (gli) coher |= kGfx9AcquireShIcache;
    if (glk) coher |= kGfx9AcquireShKcache;
    if (gl2) coher |= kGfx9AcquireTc | kGfx9AcquireTcWb;
    if (gl1) coher |= kGfx9AcquireTcl1;
    emit_pkt3(kPm4OpAcquireMem,
              {coher, lo32(size), hi32(size), lo32(addr), hi32(addr), kGfx9AcquirePollInterval});
  }

  void release_mem(std::uint64_t addr, std::uint64_t value, std::uint32_t data_sel, std::uint32_t int_sel,
                   std::uint32_t ctxid = 0u, bool cache_flush = false) {
    const std::uint32_t event_dw =
        kPm4CacheFlushAndInvTsEvent | (kPm4ReleaseMemEventIndexEop << 8);
    const std::uint32_t flush_dw =
        cache_flush ? (gen_ == ArchGeneration::Gfx9Cdna ? kGfx9ReleaseCacheFlush : kNvReleaseCacheFlush) : 0u;
    const std::uint32_t memsel_dw = ((data_sel & 0x7u) << 29) | ((int_sel & 0x3u) << 24);
    const std::uint32_t eff_ctx = (gen_ == ArchGeneration::Gfx9Cdna) ? 0u : ctxid;
    emit_pkt3(kPm4OpReleaseMem,
              {event_dw | flush_dw, memsel_dw, lo32(addr), hi32(addr), lo32(value), hi32(value), eff_ctx});
  }

  void signal(std::uint64_t signal_va, std::uint64_t value) {
    auto scope = pred_exec_begin(0x1u);
    release_mem(signal_va, value, kPm4ReleaseMemDataSel32Low, kPm4ReleaseMemIntSelInterruptAfterWriteConfirm, 0u,
                true);
    pred_exec_end(scope);
  }

  void timestamp(std::uint64_t signal_va) {
    auto scope = pred_exec_begin(0x1u);
    release_mem(signal_va + 8ull, 0ull, kPm4ReleaseMemDataSelGpuClock, kPm4ReleaseMemIntSelNone, 0u, false);
    pred_exec_end(scope);
  }

  void wait_reg_mem_memory(std::uint64_t signal_va, std::uint32_t value, std::uint32_t mask = 0xffffffffu,
                           std::uint32_t op = kWaitRegMemFuncGeq) {
    const std::uint32_t info = kWaitRegMemSpaceMemory | (op & 0x7u);
    emit_pkt3(kPm4OpWaitRegMem, {info, lo32(signal_va), hi32(signal_va), value, mask, 4u});
  }

  [[nodiscard]] DispatchPatchHandle dispatch_kernel(const KernelDispatchDesc& desc,
                                                    std::array<std::uint32_t, 3> global_xyz,
                                                    std::array<std::uint32_t, 3> local_xyz, std::uint64_t kernarg_va,
                                                    std::uint64_t scratch_va, std::uint32_t scratch_waves,
                                                    std::uint32_t waves_per_sh = 0u) {
    // Validate scratch/TMPRING requirements in wide arithmetic BEFORE appending any packets (strong exception safety).
    const std::uint64_t wavesize_u64 = compute_scratch_wavesize(gen_, desc.private_segment_size);
    if (wavesize_u64 > static_cast<std::uint64_t>(tmpring_wavesize_mask(gen_)) || scratch_waves > 0xfffu) {
      throw std::overflow_error("PM4 COMPUTE_TMPRING_SIZE waves or wavesize exceeds hardware bitfield");
    }
    const auto wavesize = static_cast<std::uint32_t>(wavesize_u64);

    if (desc.private_segment_size > 0u) cs_partial_flush();
    acquire_mem(0ull, ~0ull, false, true, true, true, true, false);

    set_sh_reg64(kRegComputePgmLo, desc.entry_va >> 8);
    const std::uint32_t rsrc1_eff =
        desc.rsrc1 | (gen_ == ArchGeneration::Gfx11Rdna3 ? (1u << 20) : 0u);  // priv=1 for gfx11 CWSR
    set_sh_reg(kRegComputePgmRsrc1, {rsrc1_eff, desc.rsrc2});
    const std::uint32_t rsrc3_reg =
        (gen_ == ArchGeneration::Gfx9Cdna) ? kRegComputePgmRsrc3Gfx9 : kRegComputePgmRsrc3Gfx11Plus;
    set_sh_reg(rsrc3_reg, {desc.rsrc3});

    set_sh_reg(kRegComputeTmpringSize, {encode_tmpring_size(gen_, scratch_waves, wavesize)});

    for (std::uint32_t xcc = 0u; xcc < xcc_count_; ++xcc) {
      auto scope = pred_exec_begin(1u << xcc);
      const std::uint64_t xcc_scratch =
          scratch_va + static_cast<std::uint64_t>(desc.private_segment_size / xcc_count_) * xcc;
      set_sh_reg64(kRegComputeDispatchScratchBaseLo, xcc_scratch >> 8);
      pred_exec_end(scope);
    }

    set_sh_reg(kRegComputeRestartX, {0u, 0u, 0u});

    // User SGPR layout matches AMDComputeQueue.exec: [private_seg_buf (4 dw)] [dispatch_ptr (2 dw)] [kernarg_ptr (2 dw)].
    std::vector<std::uint32_t> user_regs;
    user_regs.reserve(8u);
    if (desc.enable_private_segment_sgpr) {
      const std::uint64_t priv_desc = scratch_va | (1ull << 63);
      user_regs.push_back(lo32(priv_desc));
      user_regs.push_back(hi32(priv_desc));
      user_regs.push_back(0xffffffffu);
      user_regs.push_back(0x20c14000u);
    }
    std::size_t dispatch_ptr_rel_dw = 0u;
    if (desc.enable_dispatch_ptr) {
      dispatch_ptr_rel_dw = user_regs.size();
      const std::uint64_t disp_ptr = kernarg_va + desc.kernargs_segment_size;
      user_regs.push_back(lo32(disp_ptr));
      user_regs.push_back(hi32(disp_ptr));
    }
    const std::size_t kernarg_rel_dw = user_regs.size();
    user_regs.push_back(lo32(kernarg_va));
    user_regs.push_back(hi32(kernarg_va));

    const std::size_t user_data_payload_start = words_.size() + 2u;  // skip pkt3 hdr + sh_reg offset
    set_sh_reg_words(kRegComputeUserData0, user_regs.data(), user_regs.size());

    set_sh_reg(kRegComputeResourceLimits, {waves_per_sh & 0x3ffu});
    set_sh_reg(kRegComputeStartX, {0u, 0u, 0u, local_xyz[0], local_xyz[1], local_xyz[2], 0u, 0u});

    const std::size_t dispatch_payload_start = words_.size() + 1u;  // skip pkt3 hdr
    const std::uint32_t init = encode_dispatch_initiator(gen_, desc.wave32);
    emit_pkt3(kPm4OpDispatchDirect, {global_xyz[0], global_xyz[1], global_xyz[2], init});

    DispatchPatchHandle handle;
    handle.kernarg_lo_dw = user_data_payload_start + kernarg_rel_dw;
    handle.kernarg_hi_dw = handle.kernarg_lo_dw + 1u;
    handle.has_dispatch_ptr = desc.enable_dispatch_ptr;
    handle.kernargs_segment_size = desc.kernargs_segment_size;
    if (desc.enable_dispatch_ptr) {
      handle.dispatch_ptr_lo_dw = user_data_payload_start + dispatch_ptr_rel_dw;
      handle.dispatch_ptr_hi_dw = handle.dispatch_ptr_lo_dw + 1u;
    }
    handle.grid_x_dw = dispatch_payload_start + 0u;
    handle.grid_y_dw = dispatch_payload_start + 1u;
    handle.grid_z_dw = dispatch_payload_start + 2u;
    handle.valid = true;
    return handle;
  }

  void patch_dispatch_kernarg(const DispatchPatchHandle& h, std::uint64_t new_kernarg_va) {
    if (!h.valid || h.kernarg_hi_dw >= words_.size() ||
        (h.has_dispatch_ptr && h.dispatch_ptr_hi_dw >= words_.size())) {
      throw std::out_of_range("PM4 patch_dispatch_kernarg: invalid patch handle");
    }
    if (h.has_dispatch_ptr) {
      const std::uint64_t new_disp_ptr = new_kernarg_va + static_cast<std::uint64_t>(h.kernargs_segment_size);
      words_[h.dispatch_ptr_lo_dw] = lo32(new_disp_ptr);
      words_[h.dispatch_ptr_hi_dw] = hi32(new_disp_ptr);
    }
    words_[h.kernarg_lo_dw] = lo32(new_kernarg_va);
    words_[h.kernarg_hi_dw] = hi32(new_kernarg_va);
  }

  void patch_dispatch_grid(const DispatchPatchHandle& h, std::array<std::uint32_t, 3> new_global_xyz) {
    if (!h.valid || h.grid_z_dw >= words_.size()) {
      throw std::out_of_range("PM4 patch_dispatch_grid: invalid patch handle");
    }
    words_[h.grid_x_dw] = new_global_xyz[0];
    words_[h.grid_y_dw] = new_global_xyz[1];
    words_[h.grid_z_dw] = new_global_xyz[2];
  }

 private:
  ArchGeneration gen_;
  std::uint32_t xcc_count_;
  std::vector<std::uint32_t> words_;
};

// Exact 4-dword PACKET3_INDIRECT_BUFFER ring submission packet.
constexpr std::array<std::uint32_t, 4> make_indirect_buffer_packet(std::uint64_t cmdbuf_va,
                                                                   std::uint32_t cmdbuf_dwords) noexcept {
  return {
      pm4_packet3(kPm4OpIndirectBuffer, 2u),
      lo32(cmdbuf_va),
      hi32(cmdbuf_va),
      (cmdbuf_dwords & 0x000fffffu) | kPm4IndirectBufferValid,
  };
}

// ---------------------------------------------------------------------------
// SDMA6 / SDMA4 Linear DMA Queue Packet Builder
// ---------------------------------------------------------------------------
inline constexpr std::uint32_t kSdmaOpCopy = 0x1u;
inline constexpr std::uint32_t kSdmaSubopCopyLinear = 0x0u;
inline constexpr std::uint32_t kSdmaOpWrite = 0x2u;
inline constexpr std::uint32_t kSdmaSubopWriteLinear = 0x0u;
inline constexpr std::uint32_t kSdmaOpFence = 0x5u;
inline constexpr std::uint32_t kSdmaFenceMtype3 = 3u << 16;
inline constexpr std::uint32_t kSdmaOpTrap = 0x6u;
inline constexpr std::uint32_t kSdmaOpPollRegmem = 0x8u;
inline constexpr std::uint32_t kSdmaPollMemBit = 0x80000000u;
inline constexpr std::uint32_t kSdmaPollHdpFlushBit = 0x04000000u;
inline constexpr std::uint32_t kSdmaOpTimestamp = 0xdu;
inline constexpr std::uint32_t kSdmaSubopTimestampGetGlobal = 0x2u;
inline constexpr std::uint64_t kSdma4MaxCopyBytes = 1ull << 22;  // sdma_4_0_0 COUNT mask 0x003fffff (4 MiB)
inline constexpr std::uint64_t kSdma6MaxCopyBytes = 1ull << 30;  // sdma_6_0_0 COUNT mask 0x3fffffff (1 GiB)

constexpr std::uint64_t sdma_max_copy_bytes(ArchGeneration gen) noexcept {
  return (gen == ArchGeneration::Gfx9Cdna) ? kSdma4MaxCopyBytes : kSdma6MaxCopyBytes;
}

class SdmaCommandBuilder {
 public:
  explicit SdmaCommandBuilder(ArchGeneration gen) : gen_(gen) {}

  [[nodiscard]] const std::vector<std::uint32_t>& words() const noexcept { return words_; }
  [[nodiscard]] std::size_t size_dwords() const noexcept { return words_.size(); }
  [[nodiscard]] std::size_t size_bytes() const noexcept { return words_.size() * sizeof(std::uint32_t); }
  void clear() noexcept { words_.clear(); }

  void copy_linear(std::uint64_t dst_va, std::uint64_t src_va, std::uint64_t bytes) {
    if (bytes == 0u) return;
    const std::uint64_t max_chunk = sdma_max_copy_bytes(gen_);
    const std::uint32_t hdr = kSdmaOpCopy | (kSdmaSubopCopyLinear << 8);
    for (std::uint64_t off = 0; off < bytes; off += max_chunk) {
      const std::uint64_t chunk = std::min<std::uint64_t>(bytes - off, max_chunk);
      words_.push_back(hdr);
      words_.push_back(static_cast<std::uint32_t>(chunk - 1ull));
      words_.push_back(0u);
      words_.push_back(lo32(src_va + off));
      words_.push_back(hi32(src_va + off));
      words_.push_back(lo32(dst_va + off));
      words_.push_back(hi32(dst_va + off));
    }
  }

  void fence_and_trap(std::uint64_t signal_va, std::uint32_t value) {
    const std::uint32_t op = kSdmaOpFence | (gen_ != ArchGeneration::Gfx9Cdna ? kSdmaFenceMtype3 : 0u);
    words_.push_back(op);
    words_.push_back(lo32(signal_va));
    words_.push_back(hi32(signal_va));
    words_.push_back(value);
    words_.push_back(kSdmaOpTrap);
    words_.push_back(0u);
  }

  void wait_mem(std::uint64_t signal_va, std::uint32_t value, std::uint32_t mask = 0xffffffffu, bool eq = false) {
    const std::uint32_t func = eq ? kWaitRegMemFuncEq : kWaitRegMemFuncGeq;
    const std::uint32_t op = kSdmaOpPollRegmem | (func << 28) | kSdmaPollMemBit;
    const std::uint32_t dw5 = 0x04u | (0xfffu << 16);
    words_.push_back(op);
    words_.push_back(lo32(signal_va));
    words_.push_back(hi32(signal_va));
    words_.push_back(value);
    words_.push_back(mask);
    words_.push_back(dw5);
  }

  void timestamp_global(std::uint64_t signal_va) {
    const std::uint64_t ts_va = signal_va + 8ull;
    words_.push_back(kSdmaOpTimestamp | (kSdmaSubopTimestampGetGlobal << 8));
    words_.push_back(lo32(ts_va));
    words_.push_back(hi32(ts_va));
  }

  void write_linear(std::uint64_t dst_va, std::initializer_list<std::uint32_t> data) {
    if (data.size() == 0u) throw std::invalid_argument("SDMA write_linear requires >= 1 dword");
    words_.push_back(kSdmaOpWrite | (kSdmaSubopWriteLinear << 8));
    words_.push_back(lo32(dst_va));
    words_.push_back(hi32(dst_va));
    words_.push_back(static_cast<std::uint32_t>(data.size() - 1u));
    words_.insert(words_.end(), data.begin(), data.end());
  }

 private:
  ArchGeneration gen_;
  std::vector<std::uint32_t> words_;
};

// ---------------------------------------------------------------------------
// 64-Byte HSA AQL Kernel Dispatch & Vendor-Specific PM4-IB Wrapper
// ---------------------------------------------------------------------------
inline constexpr std::uint16_t kHsaAqlBaseHeader = 0x1500u;  // barrier=1, scacquire=SYSTEM, screlease=SYSTEM
inline constexpr std::uint16_t kHsaPacketTypeVendorSpecific = 0u;
inline constexpr std::uint16_t kHsaPacketTypeKernelDispatch = 2u;

struct alignas(64) AqlPacket64 {
  std::array<std::uint32_t, 16> dwords{};
};
static_assert(sizeof(AqlPacket64) == 64u, "HSA AQL packet must be exactly 64 bytes");

constexpr AqlPacket64 make_aql_kernel_dispatch(const KernelDispatchDesc& desc,
                                               std::array<std::uint32_t, 3> global_xyz,
                                               std::array<std::uint32_t, 3> local_xyz,
                                               std::uint64_t kernarg_va) noexcept {
  AqlPacket64 pkt{};
  const std::uint16_t header = static_cast<std::uint16_t>(kHsaAqlBaseHeader | kHsaPacketTypeKernelDispatch);
  const std::uint16_t setup = 3u;  // 3D grid dimensions
  pkt.dwords[0] = static_cast<std::uint32_t>(header) | (static_cast<std::uint32_t>(setup) << 16);
  pkt.dwords[1] = (local_xyz[0] & 0xffffu) | ((local_xyz[1] & 0xffffu) << 16);
  pkt.dwords[2] = (local_xyz[2] & 0xffffu);  // reserved0 = 0
  pkt.dwords[3] = global_xyz[0] * local_xyz[0];
  pkt.dwords[4] = global_xyz[1] * local_xyz[1];
  pkt.dwords[5] = global_xyz[2] * local_xyz[2];
  pkt.dwords[6] = desc.private_segment_size;
  pkt.dwords[7] = desc.group_segment_size;
  pkt.dwords[8] = lo32(desc.kernel_object_va);
  pkt.dwords[9] = hi32(desc.kernel_object_va);
  pkt.dwords[10] = lo32(kernarg_va);
  pkt.dwords[11] = hi32(kernarg_va);
  // dwords[12..15]: reserved2 (0) + completion_signal (0)
  return pkt;
}

constexpr AqlPacket64 make_aql_vendor_pm4_ib(std::uint64_t cmdbuf_va, std::uint32_t cmdbuf_dwords) noexcept {
  AqlPacket64 pkt{};
  const auto ib = make_indirect_buffer_packet(cmdbuf_va, cmdbuf_dwords);
  pkt.dwords[0] = static_cast<std::uint32_t>(kHsaAqlBaseHeader | kHsaPacketTypeVendorSpecific) | (1u << 16);
  pkt.dwords[1] = ib[0];
  pkt.dwords[2] = ib[1];
  pkt.dwords[3] = ib[2];
  pkt.dwords[4] = ib[3];
  pkt.dwords[5] = 10u;  // PM4 NOP trailer dword count matching AMDComputeAQLQueue.close_run
  return pkt;
}

// ---------------------------------------------------------------------------
// User-Space Ring Wrap & Doorbell Planners (amd_push / amd_sdma_submit)
// ---------------------------------------------------------------------------
struct RingPushPlan {
  std::size_t first_dst_dw = 0;
  std::size_t first_count_dw = 0;
  std::size_t second_dst_dw = 0;
  std::size_t second_count_dw = 0;
  std::size_t zero_tail_dst_dw = 0;
  std::size_t zero_tail_count_dw = 0;
  std::uint64_t next_wptr = 0;
  std::uint64_t doorbell_value = 0;
};

inline RingPushPlan plan_pm4_ring_push(std::size_t ring_dwords, std::uint64_t put_units, std::size_t payload_bytes,
                                       std::size_t unit_bytes = 4u, std::uint64_t doorbell_lag = 0u) {
  if (ring_dwords == 0u || unit_bytes == 0u || (unit_bytes % 4u) != 0u || (payload_bytes % unit_bytes) != 0u) {
    throw std::invalid_argument("plan_pm4_ring_push: invalid ring/unit/payload alignment");
  }
  const std::size_t payload_dw = payload_bytes / 4u;
  if (payload_dw > ring_dwords) throw std::overflow_error("plan_pm4_ring_push: payload exceeds ring capacity");
  const std::size_t tail_dw = static_cast<std::size_t>((put_units * (unit_bytes / 4u)) % ring_dwords);
  const std::size_t first_dw = std::min<std::size_t>(ring_dwords - tail_dw, payload_dw);
  const std::uint64_t next_put = put_units + static_cast<std::uint64_t>(payload_bytes / unit_bytes);
  RingPushPlan plan;
  plan.first_dst_dw = tail_dw;
  plan.first_count_dw = first_dw;
  plan.second_dst_dw = 0u;
  plan.second_count_dw = payload_dw - first_dw;
  plan.next_wptr = next_put;
  plan.doorbell_value = next_put - doorbell_lag;
  return plan;
}

inline RingPushPlan plan_sdma_ring_push(std::size_t ring_dwords, std::uint64_t put_bytes, std::size_t payload_bytes) {
  if (ring_dwords == 0u || (payload_bytes % 4u) != 0u || (put_bytes % 4u) != 0u) {
    throw std::invalid_argument("plan_sdma_ring_push: invalid alignment");
  }
  const std::size_t payload_dw = payload_bytes / 4u;
  if (payload_dw > ring_dwords) throw std::overflow_error("plan_sdma_ring_push: payload exceeds ring capacity");
  const std::size_t ring_bytes = ring_dwords * 4u;
  const std::size_t tail_dw = static_cast<std::size_t>((put_bytes % ring_bytes) / 4u);
  const bool fits = payload_dw <= (ring_dwords - tail_dw);
  RingPushPlan plan;
  if (fits) {
    plan.first_dst_dw = tail_dw;
    plan.first_count_dw = payload_dw;
    plan.next_wptr = put_bytes + payload_bytes;
  } else {
    plan.zero_tail_dst_dw = tail_dw;
    plan.zero_tail_count_dw = ring_dwords - tail_dw;
    plan.first_dst_dw = 0u;
    plan.first_count_dw = payload_dw;
    plan.next_wptr = put_bytes + (plan.zero_tail_count_dw + payload_dw) * 4ull;
  }
  plan.doorbell_value = plan.next_wptr;
  return plan;
}

// ---------------------------------------------------------------------------
// KFD CWSR Queue & Scratch Sizing (including Strix Halo gfx1151 = (11, 5, 1))
// ---------------------------------------------------------------------------
struct CwsrQueueGeometry {
  std::size_t vgpr_size_per_cu = 0;
  std::size_t sgrp_size_per_cu = 0x4000u;
  std::size_t lds_size_per_cu = 0x10000u;
  std::size_t hwreg_size_per_cu = 0x1000u;
  std::size_t wg_data_size = 0;
  std::size_t ctl_stack_size = 0;
  std::size_t ctx_save_restore_size = 0;
  std::size_t debug_memory_size = 0;
  std::size_t total_cwsr_buffer_size = 0;
  std::size_t eop_buffer_size = 0x1000u;
};

constexpr CwsrQueueGeometry compute_cwsr_queue_geometry(std::uint32_t major, std::uint32_t minor, std::uint32_t rev,
                                                        std::uint32_t cu_cnt, std::uint32_t waves_per_cu,
                                                        std::uint32_t lds_kb_per_cu = 64u, std::uint32_t xcc_cnt = 1u,
                                                        std::size_t page_size = 4096u) noexcept {
  CwsrQueueGeometry g{};
  const std::uint32_t eff_xcc = xcc_cnt == 0u ? 1u : xcc_cnt;
  const std::size_t wave_cnt = static_cast<std::size_t>(cu_cnt) * static_cast<std::size_t>(waves_per_cu);

  // Explicit Strix Halo gfx1151 (11,5,1), RDNA3 (11,0,0/1), RDNA4 (12,0,0/1), and CDNA gfx9 sizing.
  const bool is_vgpr_384k = (major == 11u && minor == 0u && (rev == 0u || rev == 1u)) ||
                            (major == 11u && minor == 5u && rev == 1u) ||
                            (major == 12u && minor == 0u && (rev == 0u || rev == 1u));
  g.vgpr_size_per_cu = is_vgpr_384k ? 0x60000u : (major == 9u ? 0x80000u : 0x40000u);
  g.lds_size_per_cu = (major == 9u && minor == 5u) ? (static_cast<std::size_t>(lds_kb_per_cu) << 10) : 0x10000u;

  const std::size_t per_cu = g.vgpr_size_per_cu + g.sgrp_size_per_cu + g.lds_size_per_cu + g.hwreg_size_per_cu;
  g.wg_data_size = align_up(per_cu * static_cast<std::size_t>(cu_cnt), page_size);
  const std::size_t ctl_per_wave = (major != 9u) ? 12u : 8u;
  g.ctl_stack_size = align_up(ctl_per_wave * wave_cnt + 8u + 40u, page_size);
  g.ctx_save_restore_size = g.wg_data_size + g.ctl_stack_size;
  g.debug_memory_size = align_up(wave_cnt * 32u, 64u);
  g.total_cwsr_buffer_size =
      align_up((g.ctx_save_restore_size + g.debug_memory_size) * static_cast<std::size_t>(eff_xcc), page_size);
  return g;
}

}  // namespace ingine::vendor::hip::hcq
