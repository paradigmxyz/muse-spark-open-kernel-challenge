// Shared sm90 (Hopper) helpers: mbarrier, wgmma and PDL wrappers, TMA map encoding.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <cudaTypedefs.h>

namespace sglang {
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
#define ASM(s) asm(s ::: "memory")
SGL_DEVICE u32 saddr(const void* p) { return u32(__cvta_generic_to_shared(p)); }
SGL_DEVICE u32 saddr(u32 a) { return a; }
// The mbarrier helpers take a shared-memory pointer or address.
template <class A> SGL_DEVICE void mbar_init(A bar, u32 count) {
  asm("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(saddr(bar)), "r"(count) : "memory");
}
template <class A> SGL_DEVICE void mbar_expect_tx(A bar, u32 bytes) {
  asm("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(saddr(bar)), "r"(bytes) : "memory");
}
template <class A> SGL_DEVICE void mbar_arrive(A bar) {
  asm("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(saddr(bar)) : "memory");
}
template <class A> SGL_DEVICE void mbar_wait(A bar, u32 parity) {
  u32 a = saddr(bar), ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  } while (!ok);
}
SGL_DEVICE void pdl_launch() { ASM("griddepcontrol.launch_dependents;"); }
SGL_DEVICE void wg_fence() { ASM("wgmma.fence.sync.aligned;"); }
SGL_DEVICE void wg_commit() { ASM("wgmma.commit_group.sync.aligned;"); }
// Waits until at most N committed wgmma groups are pending.
template <int N> SGL_DEVICE void wg_wait() { asm("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
// Opaque in/out asm use of each x[i]: pins the accumulators in registers.
template <int N> SGL_DEVICE void fence_regs(float (&x)[N]) {
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(x[i])::"memory");
}
// wgmma accumulator operands d[i] onwards; asm operand names %<t>0 to %<t>9.
#define D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define D16(i) D4(i), D4(i + 4), D4(i + 8), D4(i + 12)
#define R10(t) "%" #t "0, %" #t "1, %" #t "2, %" #t "3, %" #t "4, %" #t "5, %" #t "6, %" #t "7, %" #t "8, %" #t "9, "
// cuTensorMapEncodeTiled: unit element strides, no interleave, 256B L2 promotion, no out-of-bounds fill.
inline void tma_encode(CUtensorMap* map, CUtensorMapDataType type, int rank, const void* base, const cuuint64_t* dims,
    const cuuint64_t* strides, const cuuint32_t* box, CUtensorMapSwizzle swizzle) {
  static auto encode = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    host::RuntimeDeviceCheck(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    host::RuntimeCheck(sym, "cuTensorMapEncodeTiled unavailable");
    return (PFN_cuTensorMapEncodeTiled_v12000)sym;
  }();
  const cuuint32_t one[3] = {1, 1, 1};
  host::RuntimeCheck(encode(map, type, rank, (void*)base, dims, strides, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
}
}
