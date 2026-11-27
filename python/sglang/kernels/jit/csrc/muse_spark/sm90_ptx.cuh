// Inline-PTX helpers shared by Muse's SM90 kernels: mbarriers, bulk copies, wgmma fences, named barriers.
// Stock's sgl_kernel/mbarrier.cuh lacks the "memory" clobbers these kernels need to keep shared-memory reads after
// a wait. Barrier addresses are 32-bit shared-window offsets; pointer overloads convert.
#pragma once

#include <cstdint>

namespace sglang::muse_ptx {

#define MUSE_PTX_DEVI __device__ __forceinline__

MUSE_PTX_DEVI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

MUSE_PTX_DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
MUSE_PTX_DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar) : "memory");
}
// Arrive and add the bytes the next bulk copies will complete on this barrier.
MUSE_PTX_DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
MUSE_PTX_DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
MUSE_PTX_DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  mbar_init(smem_u32(bar), count);
}
MUSE_PTX_DEVI void mbar_arrive(uint64_t* bar) {
  mbar_arrive(smem_u32(bar));
}
MUSE_PTX_DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  mbar_wait(smem_u32(bar), parity);
}

MUSE_PTX_DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
MUSE_PTX_DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}
MUSE_PTX_DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}

// One vector atomic add of four consecutive floats in global memory.
MUSE_PTX_DEVI void add_partial4(float* address, const float (&value)[4]) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(address),
               "f"(value[0]),
               "f"(value[1]),
               "f"(value[2]),
               "f"(value[3])
               : "memory");
}

MUSE_PTX_DEVI void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
MUSE_PTX_DEVI void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
MUSE_PTX_DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

MUSE_PTX_DEVI void named_bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

#undef MUSE_PTX_DEVI

}  // namespace sglang::muse_ptx
