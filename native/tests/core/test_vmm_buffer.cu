// Tests for single-slab CUDA VMM buffer (src/core/vmm_buffer):
// demand-paged mapping, zero-init (VMM + fallback + multi-extent regrow + cross-stream ordering), CUDA graph VA
// stability across grow->shrink->regrow, graph capture rejection (same-stream, cross-stream, implicit, fallback ctor),
// invalid device & OOM error handling, exact extent reclaim accounting (device-wide cudaMemGetInfo delta printed for
// diagnostics), and exception/move semantics.
#include "core/vmm_buffer.h"

#include "kernels/oracle.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace ingine::test;
using ingine::core::VmmSlabBuffer;

namespace {

__global__ void write_ramp_kernel(std::uint32_t* dst, std::size_t count, std::uint32_t bias) {
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    dst[i] = static_cast<std::uint32_t>(i) + bias;
  }
}

__global__ void count_nonzero_kernel(const std::uint32_t* src, std::size_t count, unsigned int* out_nz) {
  unsigned int local = 0u;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    if (src[i] != 0u) ++local;
  }
  if (local) atomicAdd(out_nz, local);
}

__global__ void count_ne_byte_kernel(const unsigned char* src, std::size_t count, unsigned char expected,
                                     unsigned int* out_ne) {
  unsigned int local = 0u;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    if (src[i] != expected) ++local;
  }
  if (local) atomicAdd(out_ne, local);
}

unsigned int count_nonzero(const void* ptr, std::size_t bytes, cudaStream_t stream) {
  DeviceArray<unsigned int> d_nz(1);
  INGINE_TEST_CUDA(cudaMemsetAsync(d_nz.get(), 0, sizeof(unsigned int), stream));
  count_nonzero_kernel<<<64, 256, 0, stream>>>(static_cast<const std::uint32_t*>(ptr), bytes / sizeof(std::uint32_t),
                                               d_nz.get());
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
  return d_nz.download()[0];
}

unsigned int count_ne_byte(const void* ptr, std::size_t bytes, unsigned char expected, cudaStream_t stream) {
  DeviceArray<unsigned int> d_ne(1);
  INGINE_TEST_CUDA(cudaMemsetAsync(d_ne.get(), 0, sizeof(unsigned int), stream));
  count_ne_byte_kernel<<<64, 256, 0, stream>>>(static_cast<const unsigned char*>(ptr), bytes, expected, d_ne.get());
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
  return d_ne.download()[0];
}

}  // namespace

int main() {
  if (skip_without_gpu()) return kSkip;

  // Test VMM capability query and construction BEFORE any stream is created (cold primary CUDA context).
  const bool vmm_ok = VmmSlabBuffer::supported();
  const std::size_t gran = VmmSlabBuffer::minimum_granularity();
  std::printf("INFO VmmSlabBuffer supported=%d minimum_granularity=%zu\n", int(vmm_ok), gran);

  constexpr std::size_t kMiB = 1024u * 1024u;
  constexpr std::size_t kReserve = 64u * kMiB;
  VmmSlabBuffer buf(kReserve, -1, /*allow_fallback=*/true);

  cudaStream_t stream = nullptr;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const void* base_ptr = buf.data();
  bool ok = (base_ptr != nullptr && buf.reserved_bytes() >= kReserve);
  if (vmm_ok) {
    ok &= (buf.is_vmm() && buf.mapped_bytes() == 0u && buf.logical_bytes() == 0u);
  }
  std::printf("%s reserve 64 MiB: is_vmm=%d mapped=%zu reserved=%zu\n", ok ? "PASS" : "FAIL", int(buf.is_vmm()),
              buf.mapped_bytes(), buf.reserved_bytes());

  // Invalid device id must throw std::runtime_error instead of silently allocating on device 0.
  bool threw_bad_dev = false;
  try {
    VmmSlabBuffer bad_dev(4u * kMiB, /*device_id=*/999, /*allow_fallback=*/true);
  } catch (const std::runtime_error&) {
    threw_bad_dev = true;
  }
  const bool bad_dev_clean = (cudaGetLastError() == cudaSuccess);
  ok &= (threw_bad_dev && bad_dev_clean);
  std::printf("%s invalid device_id throws (sticky_clean=%d)\n", (threw_bad_dev && bad_dev_clean) ? "PASS" : "FAIL",
              int(bad_dev_clean));

  // Fallback OOM must throw std::runtime_error cleanly without aborting or leaking sticky CUDA error.
  bool threw_fb_oom = false;
  try {
    VmmSlabBuffer huge_fb(std::size_t(1ull << 45), -1, /*allow_fallback=*/true, /*force_fallback=*/true);
  } catch (const std::runtime_error&) {
    threw_fb_oom = true;
  }
  const bool oom_clean = (cudaGetLastError() == cudaSuccess);
  ok &= (threw_fb_oom && oom_clean);
  std::printf("%s fallback OOM throws (sticky_clean=%d)\n", (threw_fb_oom && oom_clean) ? "PASS" : "FAIL",
              int(oom_clean));

  // Out-of-range must throw std::out_of_range
  bool threw_oor = false;
  try {
    buf.ensure_committed(buf.reserved_bytes() + 1u, stream);
  } catch (const std::out_of_range&) {
    threw_oor = true;
  }
  ok &= threw_oor;
  std::printf("%s ensure_committed out_of_range check\n", threw_oor ? "PASS" : "FAIL");

  // Commit initial 4 MiB and verify 0 non-zero bytes
  constexpr std::size_t kInit = 4u * kMiB;
  buf.ensure_committed(kInit, stream);
  const unsigned int nz_init = count_nonzero(buf.data(), kInit, stream);
  const bool init_ok = (buf.mapped_bytes() >= kInit && buf.logical_bytes() == kInit && buf.data() == base_ptr &&
                        nz_init == 0u);
  ok &= init_ok;
  std::printf("%s initial commit 4 MiB: mapped=%zu nz=%u\n", init_ok ? "PASS" : "FAIL", buf.mapped_bytes(), nz_init);

  // Capture a CUDA graph operating on the first 4 MiB of buf.data(), and verify capture-time grow/shrink throws.
  constexpr std::size_t kGraphElems = kInit / sizeof(std::uint32_t);
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  INGINE_TEST_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  bool cap_grow_threw = false;
  try {
    buf.ensure_committed(16u * kMiB, stream);
  } catch (const std::logic_error&) {
    cap_grow_threw = true;
  }
  bool cap_shrink_threw = false;
  try {
    (void)buf.shrink_to(0u, stream);
  } catch (const std::logic_error&) {
    cap_shrink_threw = true;
  }
  write_ramp_kernel<<<64, 256, 0, stream>>>(static_cast<std::uint32_t*>(buf.data()), kGraphElems, 7u);
  INGINE_TEST_CUDA(cudaStreamEndCapture(stream, &graph));
  INGINE_TEST_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  const bool cap_guard_ok = cap_grow_threw && cap_shrink_threw && (buf.logical_bytes() == kInit);
  ok &= cap_guard_ok;
  std::printf("%s CUDA graph capture rejects same-stream grow/shrink\n", cap_guard_ok ? "PASS" : "FAIL");

  // Cross-stream capture rejection: shrink_to on default nullptr stream while non-blocking `stream` is capturing
  // must throw std::logic_error BEFORE lowering logical_bytes_, without aborting or leaking sticky CUDA error.
  {
    cudaGraph_t tmp_graph = nullptr;
    INGINE_TEST_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    bool cross_shrink_threw = false;
    try {
      (void)buf.shrink_to(0u, nullptr);
    } catch (const std::logic_error&) {
      cross_shrink_threw = true;
    }
    const bool cross_shrink_clean = (cudaGetLastError() == cudaSuccess);
    const cudaError_t end_err = cudaStreamEndCapture(stream, &tmp_graph);
    if (end_err != cudaSuccess) (void)cudaGetLastError();
    if (tmp_graph != nullptr) INGINE_TEST_CUDA(cudaGraphDestroy(tmp_graph));
    // Per CUDA semantics, cudaDeviceSynchronize() during Global capture invalidates the active capture.
    const bool cross_ok = cross_shrink_threw && cross_shrink_clean && (end_err == cudaErrorStreamCaptureInvalidated) &&
                          (buf.logical_bytes() == kInit);
    ok &= cross_ok;
    std::printf("%s cross-stream capture rejects shrink_to(0, nullptr) (sticky_clean=%d end_invalidated=%d)\n",
                cross_ok ? "PASS" : "FAIL", int(cross_shrink_clean), int(end_err == cudaErrorStreamCaptureInvalidated));
  }

  // Fallback constructor under active Global-mode graph capture must throw std::logic_error (not runtime_error).
  {
    cudaGraph_t ctor_graph = nullptr;
    INGINE_TEST_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    bool ctor_cap_threw = false;
    try {
      VmmSlabBuffer cap_fb(4u * kMiB, -1, /*allow_fallback=*/true, /*force_fallback=*/true);
    } catch (const std::logic_error&) {
      ctor_cap_threw = true;
    }
    const bool ctor_clean = (cudaGetLastError() == cudaSuccess);
    const cudaError_t end_err = cudaStreamEndCapture(stream, &ctor_graph);
    if (end_err != cudaSuccess) (void)cudaGetLastError();
    if (ctor_graph != nullptr) INGINE_TEST_CUDA(cudaGraphDestroy(ctor_graph));
    const bool ctor_cap_ok = ctor_cap_threw && ctor_clean;
    ok &= ctor_cap_ok;
    std::printf("%s fallback ctor under capture throws logic_error (sticky_clean=%d)\n",
                ctor_cap_ok ? "PASS" : "FAIL", int(ctor_clean));
  }

  // Blocking-stream capture + default nullptr stream ensure_committed -> cudaErrorStreamCaptureImplicit -> logic_error.
  {
    cudaStream_t blocking_stream = nullptr;
    cudaGraph_t dummy_graph = nullptr;
    INGINE_TEST_CUDA(cudaStreamCreate(&blocking_stream));
    INGINE_TEST_CUDA(cudaStreamBeginCapture(blocking_stream, cudaStreamCaptureModeGlobal));
    bool implicit_cap_threw = false;
    try {
      buf.ensure_committed(8u * kMiB, nullptr);
    } catch (const std::logic_error&) {
      implicit_cap_threw = true;
    }
    const bool implicit_clean = (cudaGetLastError() == cudaSuccess);
    const cudaError_t end_err = cudaStreamEndCapture(blocking_stream, &dummy_graph);
    if (end_err != cudaSuccess) (void)cudaGetLastError();
    if (dummy_graph != nullptr) INGINE_TEST_CUDA(cudaGraphDestroy(dummy_graph));
    INGINE_TEST_CUDA(cudaStreamDestroy(blocking_stream));
    const bool imp_ok = implicit_cap_threw && implicit_clean && (buf.logical_bytes() == kInit);
    ok &= imp_ok;
    std::printf("%s implicit null-stream capture rejects ensure_committed (sticky_clean=%d)\n",
                imp_ok ? "PASS" : "FAIL", int(implicit_clean));
  }

  // Grow in steps up to 64 MiB and verify VA stability + zero-init + captured graph validity
  bool grow_ok = true;
  for (std::size_t target : {16u * kMiB, 32u * kMiB, 64u * kMiB}) {
    const std::size_t prev = buf.mapped_bytes();
    buf.ensure_committed(target, stream);
    grow_ok &= (buf.data() == base_ptr && buf.mapped_bytes() >= target && buf.logical_bytes() == target);
    if (buf.is_vmm() && buf.mapped_bytes() > prev) {
      const auto* delta_ptr = static_cast<const unsigned char*>(buf.data()) + prev;
      grow_ok &= (count_nonzero(delta_ptr, buf.mapped_bytes() - prev, stream) == 0u);
    }
    // Poison newly committed tail so re-grow zero-init is strictly tested after shrink
    if (buf.mapped_bytes() > kInit) {
      auto* tail_ptr = static_cast<unsigned char*>(buf.data()) + kInit;
      INGINE_TEST_CUDA(cudaMemsetAsync(tail_ptr, 0xA5, buf.mapped_bytes() - kInit, stream));
    }
  }
  INGINE_TEST_CUDA(cudaGraphLaunch(exec, stream));
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
  std::vector<std::uint32_t> head_host(256);
  INGINE_TEST_CUDA(cudaMemcpy(head_host.data(), buf.data(), head_host.size() * sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < head_host.size(); ++i) grow_ok &= (head_host[i] == static_cast<std::uint32_t>(i + 7u));
  ok &= grow_ok;
  std::printf("%s grow 4->64 MiB + captured graph launch without recapture\n", grow_ok ? "PASS" : "FAIL");

  // Shrink back to 4 MiB, verify OS physical reclaim, re-launch SAME graph, then re-grow and verify zero-init!
  bool shrink_ok = true;
  if (buf.is_vmm()) {
    std::size_t free_before = 0, free_after = 0, total_vram = 0;
    INGINE_TEST_CUDA(cudaMemGetInfo(&free_before, &total_vram));
    const std::size_t reclaimed = buf.shrink_to(kInit, stream);
    INGINE_TEST_CUDA(cudaMemGetInfo(&free_after, &total_vram));
    const std::size_t os_delta = (free_after > free_before) ? (free_after - free_before) : 0u;
    // Assert exact VMM extent reclaim; os_delta is printed for diagnostics because cudaMemGetInfo is device-wide.
    shrink_ok &= (reclaimed >= 56u * kMiB && buf.mapped_bytes() == kInit && buf.logical_bytes() == kInit);

    // Re-launch the exact same captured graph after shrink!
    INGINE_TEST_CUDA(cudaMemsetAsync(buf.data(), 0, kInit, stream));
    INGINE_TEST_CUDA(cudaGraphLaunch(exec, stream));
    INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
    INGINE_TEST_CUDA(cudaMemcpy(head_host.data(), buf.data(), head_host.size() * sizeof(std::uint32_t),
                                cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < head_host.size(); ++i) {
      shrink_ok &= (head_host[i] == static_cast<std::uint32_t>(i + 7u));
    }

    // Re-grow to 32 MiB and verify previously poisoned region is freshly zero-initialized (0 stale 0xA5 bytes!)
    buf.ensure_committed(32u * kMiB, stream);
    const unsigned int nz_regrow =
        count_nonzero(static_cast<const unsigned char*>(buf.data()) + kInit, 28u * kMiB, stream);
    shrink_ok &= (nz_regrow == 0u);

    const std::size_t reclaimed_all = buf.shrink_to(0u, stream);
    shrink_ok &= (reclaimed_all == 32u * kMiB && buf.mapped_bytes() == 0u && buf.logical_bytes() == 0u);
    std::printf("%s shrink reclaim=%zu MiB (os_delta=%zu MiB) regrow_nz=%u shrink_to_0=%zu MiB\n",
                shrink_ok ? "PASS" : "FAIL", reclaimed / kMiB, os_delta / kMiB, nz_regrow, reclaimed_all / kMiB);

    // Partial-extent VMM shrink/regrow + multi-extent spanning memset:
    // commit 16 MiB, poison, shrink to 4 MiB (0 extents unmapped), then grow to 24 MiB so one memset spans
    // both the retained [4, 16 MiB) tail and newly mapped [16, 24 MiB) extent, preserving [0, 4 MiB).
    VmmSlabBuffer pbuf(32u * kMiB, -1, /*allow_fallback=*/false);
    pbuf.ensure_committed(16u * kMiB, stream);
    INGINE_TEST_CUDA(cudaMemsetAsync(pbuf.data(), 0xA5, 16u * kMiB, stream));
    const std::size_t partial_reclaimed = pbuf.shrink_to(4u * kMiB, stream);
    pbuf.ensure_committed(24u * kMiB, stream);
    const unsigned int head_bad = count_ne_byte(pbuf.data(), 4u * kMiB, 0xA5, stream);
    const unsigned int tail_nz = count_nonzero(static_cast<const unsigned char*>(pbuf.data()) + 4u * kMiB, 20u * kMiB, stream);
    const bool partial_ok = (partial_reclaimed == 0u && pbuf.mapped_bytes() >= 24u * kMiB && head_bad == 0u && tail_nz == 0u);
    shrink_ok &= partial_ok;
    std::printf("%s partial-extent + multi-extent spanning VMM regrow: reclaimed=%zu head_bad=%u tail_nz=%u\n",
                partial_ok ? "PASS" : "FAIL", partial_reclaimed, head_bad, tail_nz);

    // Cross-stream ensure_committed ordering + sticky-error cleanliness when polling an in-flight zero event:
    // queue prior work on `stream` so `zero_ev_` is genuinely pending (cudaErrorNotReady) during both a same-stream
    // grow (4->16 MiB) and cross-stream commit on `stream_b`, asserting cudaPeekAtLastError() == cudaSuccess after each.
    // Also verify (a) already-completed zeroing clears pending state on a fresh buffer so subsequent cross-stream
    // Global graph capture succeeds without throwing or invalidating capture, and (b) two live host threads both
    // passing cudaStreamPerThread (constant handle 0x2) order safely via cudaStreamGetId().
    cudaStream_t stream_b = nullptr;
    INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking));
    VmmSlabBuffer xbuf(16u * kMiB, -1, /*allow_fallback=*/false);
    // Keep `stream` busy long enough that zero_ev_ is still NotReady when polled.
    for (int rep = 0; rep < 32; ++rep) {
      write_ramp_kernel<<<256, 256, 0, stream>>>(static_cast<std::uint32_t*>(pbuf.data()), kInit / sizeof(std::uint32_t),
                                                 static_cast<std::uint32_t>(rep));
    }
    xbuf.ensure_committed(4u * kMiB, stream);
    xbuf.ensure_committed(16u * kMiB, stream);
    const bool same_stream_sticky_clean = (cudaPeekAtLastError() == cudaSuccess);
    xbuf.ensure_committed(16u * kMiB, stream_b);
    const bool cross_stream_sticky_clean = (cudaPeekAtLastError() == cudaSuccess);
    const unsigned int x_nz = count_nonzero(xbuf.data(), 16u * kMiB, stream_b);

    VmmSlabBuffer capbuf(16u * kMiB, -1, /*allow_fallback=*/false);
    capbuf.ensure_committed(16u * kMiB, stream);
    INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
    cudaGraph_t cap_b = nullptr;
    INGINE_TEST_CUDA(cudaStreamBeginCapture(stream_b, cudaStreamCaptureModeGlobal));
    bool post_sync_cap_ok = true;
    try {
      capbuf.ensure_committed(16u * kMiB, stream_b);
    } catch (const std::exception&) {
      post_sync_cap_ok = false;
    }
    write_ramp_kernel<<<16, 256, 0, stream_b>>>(static_cast<std::uint32_t*>(capbuf.data()), 1024u, 3u);
    const cudaError_t cap_b_err = cudaStreamEndCapture(stream_b, &cap_b);
    if (cap_b_err != cudaSuccess) {
      (void)cudaGetLastError();
      post_sync_cap_ok = false;
    }
    if (cap_b != nullptr) INGINE_TEST_CUDA(cudaGraphDestroy(cap_b));
    INGINE_TEST_CUDA(cudaStreamDestroy(stream_b));

    VmmSlabBuffer ptbuf(16u * kMiB, -1, /*allow_fallback=*/false);
    std::atomic<bool> t1_committed{false};
    std::atomic<bool> t2_done{false};
    std::thread t1([&] {
      ptbuf.ensure_committed(16u * kMiB, cudaStreamPerThread);
      t1_committed.store(true, std::memory_order_release);
      while (!t2_done.load(std::memory_order_acquire)) std::this_thread::yield();
    });
    while (!t1_committed.load(std::memory_order_acquire)) std::this_thread::yield();
    unsigned int pt_nz = 1u;
    std::thread t2([&] {
      ptbuf.ensure_committed(16u * kMiB, cudaStreamPerThread);
      pt_nz = count_nonzero(ptbuf.data(), 16u * kMiB, cudaStreamPerThread);
    });
    t2.join();
    t2_done.store(true, std::memory_order_release);
    t1.join();
    const bool xstream_ok =
        (x_nz == 0u) && same_stream_sticky_clean && cross_stream_sticky_clean && post_sync_cap_ok && (pt_nz == 0u);
    shrink_ok &= xstream_ok;
    std::printf(
        "%s cross-stream + sticky_clean(%d/%d) + post-sync capture + cudaStreamPerThread: x_nz=%u cap_ok=%d pt_nz=%u\n",
        xstream_ok ? "PASS" : "FAIL", int(same_stream_sticky_clean), int(cross_stream_sticky_clean), x_nz,
        int(post_sync_cap_ok), pt_nz);
  }
  ok &= shrink_ok;

  // Fallback mode (force_fallback=true): ctor sync zero-init on non-blocking stream + shrink/regrow zeroing.
  {
    VmmSlabBuffer fbuf(16u * kMiB, -1, /*allow_fallback=*/true, /*force_fallback=*/true);
    bool fb_ok = (!fbuf.is_vmm() && fbuf.mapped_bytes() == 16u * kMiB && fbuf.logical_bytes() == 0u);
    fbuf.ensure_committed(16u * kMiB, stream);
    fb_ok &= (count_nonzero(fbuf.data(), 16u * kMiB, stream) == 0u);
    INGINE_TEST_CUDA(cudaMemsetAsync(fbuf.data(), 0x5A, 16u * kMiB, stream));
    fb_ok &= (fbuf.shrink_to(4u * kMiB, stream) == 0u && fbuf.logical_bytes() == 4u * kMiB);
    fbuf.ensure_committed(16u * kMiB, stream);
    const unsigned int head_bad = count_ne_byte(fbuf.data(), 4u * kMiB, 0x5A, stream);
    const unsigned int tail_nz = count_nonzero(static_cast<const unsigned char*>(fbuf.data()) + 4u * kMiB, 12u * kMiB, stream);
    fb_ok &= (head_bad == 0u && tail_nz == 0u && fbuf.logical_bytes() == 16u * kMiB);
    ok &= fb_ok;
    std::printf("%s fallback ctor zero-init + shrink/regrow zeroing: head_bad=%u tail_nz=%u\n",
                fb_ok ? "PASS" : "FAIL", head_bad, tail_nz);
  }

  // Move semantics check
  VmmSlabBuffer moved = std::move(buf);
  const bool move_ok = (buf.data() == nullptr && buf.reserved_bytes() == 0u && moved.data() == base_ptr);
  ok &= move_ok;
  std::printf("%s move semantics\n", move_ok ? "PASS" : "FAIL");

  INGINE_TEST_CUDA(cudaGraphExecDestroy(exec));
  INGINE_TEST_CUDA(cudaGraphDestroy(graph));
  INGINE_TEST_CUDA(cudaStreamDestroy(stream));
  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
