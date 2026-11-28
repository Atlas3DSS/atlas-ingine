// Host-compilable verification suite for AMDGPU user-space HCQ packet encoders (PM4 Type-3, SDMA6/4,
// 64-byte HSA AQL, KFD CWSR queue sizing including Strix Halo gfx1151, in-place decode-step patch tables),
// AMD RDNA3/RDNA4/CDNA3/CDNA4 & Apple Metal matrix-core fragment coordinate mappings, and Apple Metal
// tier policy / O(log N) AddressRangeTable / MTLIndirectCommandBuffer argument-buffer batch planner.
#include "core/amd_hcq_packets.h"
#include "core/vendor_policy.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define HCQ_CHECK(cond)                                                                      \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);          \
      ++g_failures;                                                                          \
    }                                                                                        \
  } while (0)

void test_pm4_packets_and_inplace_patch() {
  using namespace ingine::vendor::hip;
  using namespace ingine::vendor::hip::hcq;

  // Bit-exact PACKET3 header encoding verified against tinygrad pm4_nv.PACKET3.
  HCQ_CHECK(pm4_packet3(kPm4OpSetShReg, 1u) == 0xc0017600u);
  HCQ_CHECK(pm4_packet3(kPm4OpIndirectBuffer, 2u) == 0xc0023f00u);
  HCQ_CHECK(pm4_packet3(kPm4OpDispatchDirect, 3u) == 0xc0031500u);
  HCQ_CHECK(pm4_packet3(kPm4OpEventWrite, 0u) == 0xc0004600u);
  HCQ_CHECK(pm4_packet3(kPm4OpReleaseMem, 6u) == 0xc0064900u);
  HCQ_CHECK(pm4_packet3(kPm4OpAcquireMem, 6u) == 0xc0065800u);
  HCQ_CHECK(pm4_packet3(kPm4OpWaitRegMem, 5u) == 0xc0053c00u);
  HCQ_CHECK(pm4_packet3(kPm4OpPredExec, 0u) == 0xc0002300u);

  // Dispatch initiator & TMPRING bitfields verified against gc_11_0_0 / gc_12_0_1 / gc_9_4_3.
  HCQ_CHECK(encode_dispatch_initiator(ArchGeneration::Gfx11Rdna3, true) == 0x8005u);
  HCQ_CHECK(encode_dispatch_initiator(ArchGeneration::Gfx11Rdna3, false) == 0x5u);
  HCQ_CHECK(encode_dispatch_initiator(ArchGeneration::Gfx12Rdna4, true) == 0x8005u);
  HCQ_CHECK(encode_dispatch_initiator(ArchGeneration::Gfx9Cdna, true) == 0x5u);
  HCQ_CHECK(encode_tmpring_size(ArchGeneration::Gfx11Rdna3, 1024u, 32u) == 0x20400u);
  // Regression check: 32 KiB/lane on gfx1151 -> wavesize=8192 (bits 12:26), word must be 0x02000020 (NOT 0x20).
  HCQ_CHECK(compute_scratch_wavesize(ArchGeneration::Gfx11Rdna3, 32768u) == 8192u);
  HCQ_CHECK(encode_tmpring_size(ArchGeneration::Gfx11Rdna3, 32u, 8192u) == 0x02000020u);
  // RDNA4 (gfx1201) supports 18-bit wavesize (bits 12:29): wavesize=0x30000u survives intact.
  HCQ_CHECK(encode_tmpring_size(ArchGeneration::Gfx12Rdna4, 32u, 0x30000u) == ((0x30000u << 12) | 32u));
  HCQ_CHECK(compute_scratch_wavesize(ArchGeneration::Gfx11Rdna3, 0u) == 32u);  // max(0,128)*64/256
  HCQ_CHECK(compute_scratch_wavesize(ArchGeneration::Gfx9Cdna, 0u) == 8u);     // max(0,128)*64/1024

  // Indirect buffer packet matches AMDComputeQueue.submit.
  const auto ib = make_indirect_buffer_packet(0x0000123456789ab0ull, 0x42u);
  HCQ_CHECK(ib[0] == 0xc0023f00u);
  HCQ_CHECK(ib[1] == 0x56789ab0u);
  HCQ_CHECK(ib[2] == 0x00001234u);
  HCQ_CHECK(ib[3] == (0x42u | 0x00800000u));

  // Strix Halo gfx1151 (RDNA3.5 -> Gfx11Rdna3) dispatch + O(1) in-place kernarg & grid patching.
  const auto strix = classify_hip_arch("gfx1151");
  HCQ_CHECK(arch_generation_for(strix.family) == ArchGeneration::Gfx11Rdna3);
  Pm4CommandBuilder b11(arch_generation_for(strix.family), 1u);

  KernelDispatchDesc desc{};
  desc.entry_va = 0x00007f0012340000ull;
  desc.kernel_object_va = 0x00007f001233ff00ull;
  desc.rsrc1 = 0x00040081u;
  desc.rsrc2 = 0x00000090u;
  desc.rsrc3 = 0x00000004u;
  desc.private_segment_size = 0u;
  desc.group_segment_size = 16384u;
  desc.kernargs_segment_size = 64u;
  desc.wave32 = true;

  const std::uint64_t ka0 = 0x000000a000100000ull;
  const std::uint64_t scratch = 0x000000b000200000ull;
  const auto h = b11.dispatch_kernel(desc, {64u, 1u, 1u}, {256u, 1u, 1u}, ka0, scratch, 1024u, 0u);
  HCQ_CHECK(h.valid);
  const auto& w = b11.words();
  HCQ_CHECK(w[h.kernarg_lo_dw] == lo32(ka0));
  HCQ_CHECK(w[h.kernarg_hi_dw] == hi32(ka0));
  HCQ_CHECK(w[h.grid_x_dw] == 64u && w[h.grid_y_dw] == 1u && w[h.grid_z_dw] == 1u);
  HCQ_CHECK(w[h.grid_z_dw + 1u] == 0x8005u);

  // Verify gfx11 CWSR priv=1 (bit 20) set on COMPUTE_PGM_RSRC1.
  bool found_rsrc1 = false;
  for (std::size_t i = 0; i + 3 < w.size(); ++i) {
    if (w[i] == pm4_packet3(kPm4OpSetShReg, 2u) && w[i + 1] == (kRegComputePgmRsrc1 - kPm4SetShRegStart)) {
      HCQ_CHECK(w[i + 2] == (desc.rsrc1 | (1u << 20)));
      HCQ_CHECK(w[i + 3] == desc.rsrc2);
      found_rsrc1 = true;
    }
  }
  HCQ_CHECK(found_rsrc1);

  // O(1) decode-step in-place patch updates ONLY kernarg & grid words, leaving every other dword identical.
  const std::vector<std::uint32_t> snapshot = b11.words();
  const std::uint64_t ka1 = 0x000000a000100040ull;
  b11.patch_dispatch_kernarg(h, ka1);
  b11.patch_dispatch_grid(h, {72u, 2u, 1u});
  HCQ_CHECK(b11.words().size() == snapshot.size());
  HCQ_CHECK(b11.words()[h.kernarg_lo_dw] == lo32(ka1));
  HCQ_CHECK(b11.words()[h.kernarg_hi_dw] == hi32(ka1));
  HCQ_CHECK(b11.words()[h.grid_x_dw] == 72u && b11.words()[h.grid_y_dw] == 2u && b11.words()[h.grid_z_dw] == 1u);
  std::size_t diff_dwords = 0;
  for (std::size_t i = 0; i < snapshot.size(); ++i) {
    if (b11.words()[i] != snapshot[i]) ++diff_dwords;
  }
  HCQ_CHECK(diff_dwords == 3u);  // kernarg_lo, grid_x, grid_y changed (kernarg_hi & grid_z unchanged)

  // Verify RELEASE_MEM signal & timestamp + WAIT_REG_MEM words on gfx11.
  Pm4CommandBuilder sync_b(ArchGeneration::Gfx11Rdna3, 1u);
  sync_b.wait_reg_mem_memory(0x100000002000ull, 42u);
  HCQ_CHECK(sync_b.size_dwords() == 7u);
  HCQ_CHECK(sync_b.words()[0] == pm4_packet3(kPm4OpWaitRegMem, 5u));
  HCQ_CHECK(sync_b.words()[1] == (kWaitRegMemSpaceMemory | kWaitRegMemFuncGeq));
  HCQ_CHECK(sync_b.words()[4] == 42u && sync_b.words()[5] == 0xffffffffu && sync_b.words()[6] == 4u);

  sync_b.clear();
  sync_b.signal(0x100000002000ull, 99u);
  HCQ_CHECK(sync_b.size_dwords() == 8u);
  HCQ_CHECK(sync_b.words()[0] == pm4_packet3(kPm4OpReleaseMem, 6u));
  HCQ_CHECK(sync_b.words()[1] == (0x14u | (0x5u << 8) | kNvReleaseCacheFlush));
  HCQ_CHECK(sync_b.words()[2] == ((1u << 29) | (2u << 24)));
  HCQ_CHECK(sync_b.words()[5] == 99u && sync_b.words()[6] == 0u && sync_b.words()[7] == 0u);

  // Verify multi-XCC CDNA3 (gfx942, 8 XCCs) PRED_EXEC dword count patching & gfx9 RSRC3 register 0x2e2d.
  Pm4CommandBuilder b9(ArchGeneration::Gfx9Cdna, 8u);
  b9.signal(0x200000004000ull, 7u);
  HCQ_CHECK(b9.size_dwords() == 10u);  // 2 dwords PRED_EXEC + 8 dwords RELEASE_MEM
  HCQ_CHECK(b9.words()[0] == pm4_packet3(kPm4OpPredExec, 0u));
  HCQ_CHECK(b9.words()[1] == ((1u << 24) | 8u));  // xcc_mask=0b1, body_dwords=8
  HCQ_CHECK(b9.words()[3] == (0x14u | (0x5u << 8) | kGfx9ReleaseCacheFlush));

  b9.clear();
  desc.wave32 = false;
  (void)b9.dispatch_kernel(desc, {16u, 1u, 1u}, {64u, 1u, 1u}, ka0, scratch, 2048u, 0u);
  bool found_gfx9_rsrc3 = false;
  for (std::size_t i = 0; i + 2 < b9.words().size(); ++i) {
    if (b9.words()[i] == pm4_packet3(kPm4OpSetShReg, 1u) &&
        b9.words()[i + 1] == (kRegComputePgmRsrc3Gfx9 - kPm4SetShRegStart)) {
      HCQ_CHECK(b9.words()[i + 2] == desc.rsrc3);
      found_gfx9_rsrc3 = true;
    }
  }
  HCQ_CHECK(found_gfx9_rsrc3);

  // Regression check: enable_dispatch_ptr=true derives a second SGPR (kernarg_va + kernargs_segment_size);
  // patch_dispatch_kernarg must update BOTH SGPRs to match a fresh recording dword-for-dword.
  {
    KernelDispatchDesc dptr_desc = desc;
    dptr_desc.enable_dispatch_ptr = true;
    dptr_desc.kernargs_segment_size = 0x40u;
    dptr_desc.private_segment_size = 32768u;  // also tests 32 KiB/lane TMPRING encoding on gfx1151

    Pm4CommandBuilder patched(ArchGeneration::Gfx11Rdna3, 1u);
    const auto hp = patched.dispatch_kernel(dptr_desc, {32u, 1u, 1u}, {128u, 1u, 1u}, 0x1000ull, scratch, 32u, 0u);
    HCQ_CHECK(hp.valid && hp.has_dispatch_ptr);
    patched.patch_dispatch_kernarg(hp, 0x2000ull);

    Pm4CommandBuilder fresh(ArchGeneration::Gfx11Rdna3, 1u);
    (void)fresh.dispatch_kernel(dptr_desc, {32u, 1u, 1u}, {128u, 1u, 1u}, 0x2000ull, scratch, 32u, 0u);
    HCQ_CHECK(patched.words() == fresh.words());
    HCQ_CHECK(patched.words()[hp.dispatch_ptr_lo_dw] == 0x2040u);
    HCQ_CHECK(patched.words()[hp.kernarg_lo_dw] == 0x2000u);

    // Verify wavesize overflow on gfx9 (13-bit max 0x1fff) and gfx11 (15-bit max 0x7fff),
    // including uint32 wrap hazard at 67108864 (1<<26) AND strong exception safety (0 partial dwords).
    for (const auto& [gen, psize] : std::array<std::pair<ArchGeneration, std::uint32_t>, 3>{
             {{ArchGeneration::Gfx9Cdna, 0x40000u},
              {ArchGeneration::Gfx11Rdna3, 131072u},
              {ArchGeneration::Gfx11Rdna3, 67108864u}}}) {
      Pm4CommandBuilder b_ov(gen, 1u);
      KernelDispatchDesc huge = dptr_desc;
      huge.private_segment_size = psize;
      bool threw = false;
      try {
        (void)b_ov.dispatch_kernel(huge, {1u, 1u, 1u}, {64u, 1u, 1u}, 0x2000ull, scratch, 32u, 0u);
      } catch (const std::overflow_error&) {
        threw = true;
      }
      HCQ_CHECK(threw);
      HCQ_CHECK(b_ov.words().empty());  // strong exception safety: 0 partial dwords emitted
    }
    HCQ_CHECK(compute_scratch_wavesize(ArchGeneration::Gfx11Rdna3, 67108864u) == 16777216ull);
  }

  // Invalid SET_SH_REG address fails closed.
  bool bad_reg_threw = false;
  try {
    b11.set_sh_reg(0x1000u, {1u});
  } catch (const std::invalid_argument&) {
    bad_reg_threw = true;
  }
  HCQ_CHECK(bad_reg_threw);
}

void test_sdma_aql_ring_and_cwsr() {
  using namespace ingine::vendor::hip::hcq;

  // SDMA6 copy_linear splits transfers > 1 GiB (0x3fffffff mask), while SDMA4 (gfx9) splits > 4 MiB (0x3fffff mask).
  SdmaCommandBuilder s11(ArchGeneration::Gfx11Rdna3);
  const std::uint64_t copy_bytes = kSdma6MaxCopyBytes + 4096ull;
  s11.copy_linear(0x300000000000ull, 0x200000000000ull, copy_bytes);
  HCQ_CHECK(s11.size_dwords() == 14u);  // 2 x 7 dwords
  HCQ_CHECK(s11.words()[0] == 0x1u && s11.words()[1] == static_cast<std::uint32_t>(kSdma6MaxCopyBytes - 1ull));
  HCQ_CHECK(s11.words()[7] == 0x1u && s11.words()[8] == 4095u);
  HCQ_CHECK(s11.words()[10] == lo32(0x200000000000ull + kSdma6MaxCopyBytes));
  HCQ_CHECK(s11.words()[11] == hi32(0x200000000000ull + kSdma6MaxCopyBytes));
  HCQ_CHECK(s11.words()[12] == lo32(0x300000000000ull + kSdma6MaxCopyBytes));
  HCQ_CHECK(s11.words()[13] == hi32(0x300000000000ull + kSdma6MaxCopyBytes));

  SdmaCommandBuilder s9_copy(ArchGeneration::Gfx9Cdna);
  s9_copy.copy_linear(0x500000000000ull, 0x400000000000ull, kSdma4MaxCopyBytes + 1ull);
  HCQ_CHECK(s9_copy.size_dwords() == 14u);  // 4 MiB + 1 splits into 2 SDMA4 packets (never emits 0x400000)
  HCQ_CHECK(s9_copy.words()[0] == 0x1u && s9_copy.words()[1] == 0x003fffffu);
  HCQ_CHECK(s9_copy.words()[7] == 0x1u && s9_copy.words()[8] == 0u);  // 1 byte -> count_minus_1 = 0
  HCQ_CHECK(s9_copy.words()[10] == lo32(0x400000000000ull + kSdma4MaxCopyBytes));
  HCQ_CHECK(s9_copy.words()[12] == lo32(0x500000000000ull + kSdma4MaxCopyBytes));

  // SDMA6 fence uses MTYPE=3 on gfx11/12 vs MTYPE=0 on gfx9.
  s11.clear();
  s11.fence_and_trap(0x10002000ull, 123u);
  HCQ_CHECK(s11.size_dwords() == 6u);
  HCQ_CHECK(s11.words()[0] == 0x00030005u);
  HCQ_CHECK(s11.words()[3] == 123u && s11.words()[4] == 0x6u && s11.words()[5] == 0u);

  SdmaCommandBuilder s9(ArchGeneration::Gfx9Cdna);
  s9.fence_and_trap(0x10002000ull, 123u);
  HCQ_CHECK(s9.words()[0] == 0x5u);

  // SDMA6 timestamp_global & wait_mem.
  s11.clear();
  s11.timestamp_global(0x10002000ull);
  HCQ_CHECK(s11.size_dwords() == 3u && s11.words()[0] == 0x20du && s11.words()[1] == 0x10002008u);
  s11.wait_mem(0x10002000ull, 55u, 0xffffffffu, true);
  HCQ_CHECK(s11.words()[3] == (0x8u | (3u << 28) | 0x80000000u));
  HCQ_CHECK(s11.words()[8] == (0x04u | (0xfffu << 16)));

  // 64-byte HSA AQL kernel dispatch & vendor-specific PM4-IB wrapper.
  KernelDispatchDesc kd{};
  kd.kernel_object_va = 0x0000555500010000ull;
  kd.private_segment_size = 256u;
  kd.group_segment_size = 32768u;
  const auto aql_k = make_aql_kernel_dispatch(kd, {16u, 4u, 2u}, {64u, 1u, 1u}, 0x0000666600020000ull);
  HCQ_CHECK(aql_k.dwords[0] == ((3u << 16) | 0x1502u));
  HCQ_CHECK(aql_k.dwords[1] == (64u | (1u << 16)));
  HCQ_CHECK(aql_k.dwords[2] == 1u);
  HCQ_CHECK(aql_k.dwords[3] == 1024u && aql_k.dwords[4] == 4u && aql_k.dwords[5] == 2u);
  HCQ_CHECK(aql_k.dwords[6] == 256u && aql_k.dwords[7] == 32768u);
  HCQ_CHECK(aql_k.dwords[8] == lo32(kd.kernel_object_va) && aql_k.dwords[9] == hi32(kd.kernel_object_va));
  HCQ_CHECK(aql_k.dwords[10] == 0x00020000u && aql_k.dwords[11] == 0x00006666u);

  const auto aql_ib = make_aql_vendor_pm4_ib(0x0000777700004000ull, 32u);
  HCQ_CHECK(aql_ib.dwords[0] == 0x00011500u);
  HCQ_CHECK(aql_ib.dwords[1] == pm4_packet3(kPm4OpIndirectBuffer, 2u));
  HCQ_CHECK(aql_ib.dwords[2] == 0x00004000u && aql_ib.dwords[3] == 0x00007777u);
  HCQ_CHECK(aql_ib.dwords[4] == (32u | kPm4IndirectBufferValid));
  HCQ_CHECK(aql_ib.dwords[5] == 10u);
  for (std::size_t i = 6; i < 16; ++i) HCQ_CHECK(aql_ib.dwords[i] == 0u);

  // Ring push planners: PM4 wrap split vs SDMA contiguous zero-tail restart.
  const auto pm4_wrap = plan_pm4_ring_push(16u, 14u, 16u, 4u, 0u);  // 4 dwords at tail=14 -> 2 at 14, 2 at 0
  HCQ_CHECK(pm4_wrap.first_dst_dw == 14u && pm4_wrap.first_count_dw == 2u);
  HCQ_CHECK(pm4_wrap.second_dst_dw == 0u && pm4_wrap.second_count_dw == 2u);
  HCQ_CHECK(pm4_wrap.next_wptr == 18u && pm4_wrap.doorbell_value == 18u);

  // AQL queue: 64B unit, doorbell_lag = 1.
  const auto aql_push = plan_pm4_ring_push(1024u, 5u, 128u, 64u, 1u);
  HCQ_CHECK(aql_push.first_dst_dw == 80u && aql_push.first_count_dw == 32u && aql_push.second_count_dw == 0u);
  HCQ_CHECK(aql_push.next_wptr == 7u && aql_push.doorbell_value == 6u);

  // SDMA wrap: ring=16 dwords (64B), put=56B (tail=14), payload=16B (4 dw) -> zero 2 tail dw, restart at 0.
  const auto sdma_wrap = plan_sdma_ring_push(16u, 56u, 16u);
  HCQ_CHECK(sdma_wrap.zero_tail_dst_dw == 14u && sdma_wrap.zero_tail_count_dw == 2u);
  HCQ_CHECK(sdma_wrap.first_dst_dw == 0u && sdma_wrap.first_count_dw == 4u);
  HCQ_CHECK(sdma_wrap.next_wptr == 56u + 24u && sdma_wrap.doorbell_value == 80u);

  // Strix Halo gfx1151 (11,5,1) CWSR queue sizing (40 CUs, 32 waves/CU -> 1280 waves).
  const auto strix_cwsr = compute_cwsr_queue_geometry(11u, 5u, 1u, 40u, 32u, 64u, 1u, 4096u);
  HCQ_CHECK(strix_cwsr.vgpr_size_per_cu == 0x60000u);
  HCQ_CHECK(strix_cwsr.lds_size_per_cu == 0x10000u);
  HCQ_CHECK(strix_cwsr.wg_data_size == (0x60000u + 0x4000u + 0x10000u + 0x1000u) * 40u);
  HCQ_CHECK(strix_cwsr.ctl_stack_size == align_up(12u * 1280u + 48u, 4096u));
  HCQ_CHECK(strix_cwsr.debug_memory_size == 1280u * 32u);
  HCQ_CHECK(strix_cwsr.total_cwsr_buffer_size ==
            align_up(strix_cwsr.ctx_save_restore_size + strix_cwsr.debug_memory_size, 4096u));

  // CDNA4 gfx950 (9,5,0) with 160 KiB LDS & 8 XCCs.
  const auto cdna4_cwsr = compute_cwsr_queue_geometry(9u, 5u, 0u, 32u, 32u, 160u, 8u, 4096u);
  HCQ_CHECK(cdna4_cwsr.vgpr_size_per_cu == 0x80000u);
  HCQ_CHECK(cdna4_cwsr.lds_size_per_cu == 160u * 1024u);
  HCQ_CHECK(cdna4_cwsr.ctl_stack_size == align_up(8u * 1024u + 48u, 4096u));
  HCQ_CHECK(cdna4_cwsr.total_cwsr_buffer_size ==
            align_up((cdna4_cwsr.ctx_save_restore_size + cdna4_cwsr.debug_memory_size) * 8u, 4096u));
}

void test_matrix_core_coordinates_and_hip_codegen_flags() {
  using namespace ingine::vendor::hip;
  using namespace ingine::vendor::mlx;

  // Codegen policy checks across Strix Halo, RDNA4, CDNA3, CDNA4.
  const auto f_strix = classify_hip_codegen_flags(classify_hip_arch("gfx1151"));
  HCQ_CHECK(f_strix.prefer_cumode && f_strix.prefer_nontemporal_weight_loads && !f_strix.has_rdna4_half_frag_wmma &&
            f_strix.rdna_wmma_a_b_elems_per_lane == 16 && !f_strix.has_fp8_matrix_core);

  const auto f_rdna4 = classify_hip_codegen_flags(classify_hip_arch("gfx1201"));
  HCQ_CHECK(f_rdna4.prefer_cumode && !f_rdna4.prefer_nontemporal_weight_loads && f_rdna4.has_rdna4_half_frag_wmma &&
            f_rdna4.rdna_wmma_a_b_elems_per_lane == 8 && f_rdna4.has_fp8_matrix_core);

  const auto f_cdna4 = classify_hip_codegen_flags(classify_hip_arch("gfx950"));
  HCQ_CHECK(!f_cdna4.prefer_cumode && f_cdna4.has_mfma_wave64 && f_cdna4.has_fp8_matrix_core &&
            f_cdna4.requires_fp_contract_on);

  // RDNA4 16x16x16 WMMA: 32 lanes x 8 elems = 256 unique (m,k) coords covering 16x16 exactly once!
  std::array<int, 256> seen_a{};
  std::array<int, 256> seen_b{};
  for (int lane = 0; lane < 32; ++lane) {
    for (int elem = 0; elem < 8; ++elem) {
      const auto ca = rdna4_wmma_frag_a_coord(lane, elem);
      const auto cb = rdna4_wmma_frag_b_coord(lane, elem);
      HCQ_CHECK(ca.row >= 0 && ca.row < 16 && ca.col >= 0 && ca.col < 16);
      HCQ_CHECK(cb.row == ca.col && cb.col == ca.row);  // A and B relabel k identically
      seen_a[ca.row * 16 + ca.col]++;
      seen_b[cb.row * 16 + cb.col]++;
    }
  }
  for (int i = 0; i < 256; ++i) HCQ_CHECK(seen_a[i] == 1 && seen_b[i] == 1);

  // CDNA3/4 Wave64 MFMA 16x16xK (K=16 -> 4 elems, K=32 -> 8 elems, K=128 -> 32 elems) exact bijections!
  for (const int K : {16, 32, 128}) {
    const int elems = (16 * K) / 64;
    std::vector<int> cover_a(static_cast<std::size_t>(16 * K), 0);
    for (int lane = 0; lane < 64; ++lane) {
      for (int e = 0; e < elems; ++e) {
        const auto ca = mfma_16x16_frag_a_coord(K, lane, e);
        const auto cb = mfma_16x16_frag_b_coord(K, lane, e);
        HCQ_CHECK(ca.row >= 0 && ca.row < 16 && ca.col >= 0 && ca.col < K);
        HCQ_CHECK(cb.row == ca.col && cb.col == ca.row);
        cover_a[static_cast<std::size_t>(ca.row * K + ca.col)]++;
      }
    }
    for (int c : cover_a) HCQ_CHECK(c == 1);
  }
  std::array<int, 256> cover_c{};
  for (int lane = 0; lane < 64; ++lane) {
    for (int e = 0; e < 4; ++e) {
      const auto cc = mfma_16x16_frag_c_coord(lane, e);
      HCQ_CHECK(cc.row >= 0 && cc.row < 16 && cc.col >= 0 && cc.col < 16);
      cover_c[cc.row * 16 + cc.col]++;
    }
  }
  for (int c : cover_c) HCQ_CHECK(c == 1);

  // Apple Metal 8x8x8 simdgroup_matrix: 32 lanes x 2 elems = 64 exact unique (m,k), (k,n), (m,n) coords!
  std::array<int, 64> ma{}, mb{}, mc{};
  for (int lane = 0; lane < 32; ++lane) {
    for (int e = 0; e < 2; ++e) {
      const auto a = metal_simdgroup_8x8_frag_a_coord(lane, e);
      const auto b = metal_simdgroup_8x8_frag_b_coord(lane, e);
      const auto c = metal_simdgroup_8x8_frag_c_coord(lane, e);
      HCQ_CHECK(a.row >= 0 && a.row < 8 && a.col >= 0 && a.col < 8);
      HCQ_CHECK(b.row >= 0 && b.row < 8 && b.col >= 0 && b.col < 8);
      HCQ_CHECK(c.row >= 0 && c.row < 8 && c.col >= 0 && c.col < 8);
      ma[a.row * 8 + a.col]++;
      mb[b.row * 8 + b.col]++;
      mc[c.row * 8 + c.col]++;
    }
  }
  for (int i = 0; i < 64; ++i) HCQ_CHECK(ma[i] == 1 && mb[i] == 1 && mc[i] == 1);
}

void test_metal_tier_range_table_and_icb_planner() {
  using namespace ingine::vendor::mlx;

  // Apple GPU family tiers: BF16 at Apple6+, simdgroup/ICB at Apple7+, MTLResidencySet at Apple9+.
  const auto a5 = classify_apple_gpu_tier(5);
  HCQ_CHECK(!a5.supports_bf16 && !a5.supports_simdgroup_mm && !a5.uses_residency_set &&
            a5.recommended_max_command_buffers == 1024u);
  const auto a6 = classify_apple_gpu_tier(6);
  HCQ_CHECK(a6.supports_bf16 && !a6.supports_simdgroup_mm && !a6.uses_residency_set);
  const auto a7 = classify_apple_gpu_tier(7);  // M1
  HCQ_CHECK(a7.supports_bf16 && a7.supports_simdgroup_mm && a7.supports_icb_concurrent_dispatch &&
            !a7.uses_residency_set);
  const auto a9 = classify_apple_gpu_tier(9);  // M3/M4
  HCQ_CHECK(a9.supports_bf16 && a9.supports_simdgroup_mm && a9.supports_icb_concurrent_dispatch &&
            a9.uses_residency_set);

  // O(log N) AddressRangeTable lookup, boundary checks, and overlap rejection.
  AddressRangeTable<int> tbl;
  HCQ_CHECK(tbl.insert(0x10000u, 4096u, 101));
  HCQ_CHECK(tbl.insert(0x20000u, 8192u, 202));
  HCQ_CHECK(tbl.insert(0x11000u, 4096u, 102));  // adjacent to [0x10000, 0x11000) -> allowed
  HCQ_CHECK(!tbl.insert(0x10800u, 256u, 999));  // overlap inside 101 -> rejected
  HCQ_CHECK(!tbl.insert(0x1ff00u, 512u, 999));  // crosses into 202 -> rejected
  HCQ_CHECK(!tbl.insert(0x30000u, 0u, 999));    // zero length -> rejected
  HCQ_CHECK(tbl.size() == 3u);

  int h = 0;
  std::size_t off = 0;
  HCQ_CHECK(tbl.lookup(0x10000u, 4096u, h, off) && h == 101 && off == 0u);
  HCQ_CHECK(tbl.lookup(0x10ff0u, 16u, h, off) && h == 101 && off == 0xff0u);
  HCQ_CHECK(!tbl.lookup(0x10ff0u, 17u, h, off));  // spills 1 byte past 101 into 102 -> must fail
  HCQ_CHECK(tbl.lookup(0x11000u, 64u, h, off) && h == 102 && off == 0u);
  HCQ_CHECK(tbl.lookup(0x21000u, 4096u, h, off) && h == 202 && off == 0x1000u);
  HCQ_CHECK(!tbl.lookup(0x0ffffu, 1u, h, off));
  HCQ_CHECK(tbl.erase(0x10000u) && !tbl.lookup(0x10000u, 1u, h, off) && tbl.size() == 2u);

  // MTLIndirectBatchPlan: single contiguous arg buffer with 16B alignment & O(1) decode patching.
  MtlIndirectBatchPlan plan;
  struct InlineDecodeParams {
    std::uint32_t kv_pos;
    std::uint32_t seq_len;
  } p0{128u, 1u};

  const std::size_t d0 = plan.add_dispatch(1u, {32u, 1u, 1u}, {256u, 1u, 1u},
                                           {0x100000000ull, 0x200000000ull, 0x300000000ull}, &p0, sizeof(p0), true);
  const std::size_t d1 = plan.add_dispatch(2u, {16u, 1u, 1u}, {128u, 1u, 1u}, {0x300000000ull, 0x400000000ull}, nullptr,
                                           0u, false);
  HCQ_CHECK(d0 == 0u && d1 == 1u);
  HCQ_CHECK(plan.dispatches()[0].arg_buffer_offset == 0u && plan.dispatches()[0].arg_buffer_bytes == 32u);
  HCQ_CHECK(plan.dispatches()[1].arg_buffer_offset == 32u && plan.dispatches()[1].arg_buffer_bytes == 16u);
  HCQ_CHECK(plan.arg_buffer().size() == 48u);

  // Patch kv_pos and arg[1] GPU address in place.
  const std::uint64_t new_kv_addr = 0x200004000ull;
  const std::uint32_t new_kv_pos = 129u;
  plan.patch_gpu_address(d0, 1u, new_kv_addr);
  plan.patch_inline_bytes(d0, 0u, &new_kv_pos, sizeof(new_kv_pos));

  std::uint64_t read_addr = 0;
  std::uint32_t read_pos = 0;
  std::uint32_t read_seq = 0;
  std::memcpy(&read_addr, plan.arg_buffer().data() + 8u, sizeof(read_addr));
  std::memcpy(&read_pos, plan.arg_buffer().data() + 24u, sizeof(read_pos));
  std::memcpy(&read_seq, plan.arg_buffer().data() + 28u, sizeof(read_seq));
  HCQ_CHECK(read_addr == new_kv_addr && read_pos == 129u && read_seq == 1u);

  // Regression checks: inline_bytes kept distinct from alignment padding, null patch source & overflow rejected.
  const std::uint32_t tiny_param = 7u;  // 4 bytes inline + 8 bytes addr = 12 -> aligned to 16 (4 bytes padding)
  const std::size_t d2 = plan.add_dispatch(3u, {1u, 1u, 1u}, {32u, 1u, 1u}, {0x500000000ull}, &tiny_param, 4u, false);
  HCQ_CHECK(plan.dispatches()[d2].inline_bytes == 4u && plan.dispatches()[d2].arg_buffer_bytes == 16u);
  bool pad_rejected = false;
  try {
    const std::uint32_t bad = 1u;
    plan.patch_inline_bytes(d2, 4u, &bad, 4u);  // attempts write into alignment padding
  } catch (const std::out_of_range&) {
    pad_rejected = true;
  }
  HCQ_CHECK(pad_rejected);

  bool null_patch_rejected = false;
  try {
    plan.patch_inline_bytes(d2, 0u, nullptr, 4u);
  } catch (const std::invalid_argument&) {
    null_patch_rejected = true;
  }
  HCQ_CHECK(null_patch_rejected);

  bool ovf_rejected = false;
  try {
    const std::uint32_t dummy = 0u;
    (void)plan.add_dispatch(4u, {1u, 1u, 1u}, {32u, 1u, 1u}, {0x600000000ull}, &dummy,
                            std::numeric_limits<std::size_t>::max() - 4u, false);
  } catch (const std::overflow_error&) {
    ovf_rejected = true;
  }
  HCQ_CHECK(ovf_rejected);

  // Verify O(log N) AddressRangeTable::classify parity with BufferRangeMatch::Valid / OutOfBounds / Unregistered.
  {
    AddressRangeTable<int> rt;
    HCQ_CHECK(rt.insert(0x20000u, 0x1000u, 7));
    HCQ_CHECK(rt.insert(0x24000u, 0x2000u, 9));
    int h = 0;
    std::size_t off = 0, len = 0;
    HCQ_CHECK(rt.classify(0x20100u, 0x200u, h, off, len) == BufferRangeMatch::Valid && h == 7 && off == 0x100u &&
              len == 0x1000u);
    HCQ_CHECK(rt.classify(0x20f00u, 0x200u, h, off, len) == BufferRangeMatch::OutOfBounds && off == 0xf00u &&
              len == 0x1000u);
    HCQ_CHECK(rt.classify(0x23f00u, 0x200u, h, off, len) == BufferRangeMatch::OutOfBounds && off == 0u &&
              len == 0x2000u);
    HCQ_CHECK(rt.classify(0x22000u, 0x1000u, h, off, len) == BufferRangeMatch::Unregistered);
  }

  // Regression check: Metal SignalOrErrorWaiter wakes immediately on failed-before-signal command buffer
  // without deadlocking, and succeeds cleanly when both signal and terminal completion arrive.
  {
    auto waiter_fail = std::make_shared<SignalOrErrorWaiter>();
    std::thread gpu_fail([waiter_fail] {
      waiter_fail->notify_terminal_completion(true, "hal::stream_synchronize(MLX): command buffer failed: GPU fault");
    });
    bool caught_fail = false;
    try {
      waiter_fail->wait_signal_or_terminal();
      waiter_fail->wait_terminal();
    } catch (const std::runtime_error& e) {
      caught_fail = (std::strstr(e.what(), "GPU fault") != nullptr);
    }
    gpu_fail.join();
    HCQ_CHECK(caught_fail);

    auto waiter_ok = std::make_shared<SignalOrErrorWaiter>();
    std::thread gpu_ok([waiter_ok] {
      waiter_ok->notify_signaled();
      waiter_ok->notify_terminal_completion(false);
    });
    waiter_ok->wait_signal_or_terminal();
    waiter_ok->wait_terminal();
    gpu_ok.join();
  }
}

}  // namespace

int main() {
  test_pm4_packets_and_inplace_patch();
  test_sdma_aql_ring_and_cwsr();
  test_matrix_core_coordinates_and_hip_codegen_flags();
  test_metal_tier_range_table_and_icb_planner();

  if (g_failures != 0) {
    std::fprintf(stderr, "FAIL core_tinygrad_hcq_metal_host: %d checks failed\n", g_failures);
    return 1;
  }
  std::printf("PASS core_tinygrad_hcq_metal_host (PM4/SDMA/AQL/CWSR + RDNA4/CDNA3-4/Metal TC + Metal ICB/RangeTable)\n");
  return 0;
}
