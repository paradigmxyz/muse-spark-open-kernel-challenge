// Inline PTX and host helpers shared by the Hopper wgmma kernels over Marlin-packed weights.
//
// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache
// License 2.0: the mbarrier ring and wgmma register-fragment wrappers of moe_wna16_wgmma.cuh and fp4_moe.cuh.

#pragma once

#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>

namespace sglang {

namespace device::marlin::ptx {

template <typename T>
SGL_DEVICE uint32_t to_shared(T* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

SGL_DEVICE void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(to_shared(bar)), "r"(count));
}

SGL_DEVICE void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// The mbarrier arrive and wait carry memory clobbers: the stage rings' generic smem reads must not move across them.
SGL_DEVICE void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

SGL_DEVICE void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(to_shared(bar)), "r"(bytes) : "memory");
}

SGL_DEVICE void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(to_shared(bar)),
      "r"(parity)
      : "memory");
}

// Operand plumbing. nvcc rejects symbolic asm operand names, so operands are positional: REGS_n is the PTX vector body
// "%0, ..., %(n-1)", OPS_n(c) the n constraints c(d[i]). The four A registers and the descriptor come after them, so
// each shape below spells out its own numbers.
// clang-format off
#define SGL_WGMMA_REGS_4 "%0, %1, %2, %3"
#define SGL_WGMMA_REGS_8 SGL_WGMMA_REGS_4 ", %4, %5, %6, %7"
#define SGL_WGMMA_REGS_12 SGL_WGMMA_REGS_8 ", %8, %9, %10, %11"
#define SGL_WGMMA_REGS_16 SGL_WGMMA_REGS_12 ", %12, %13, %14, %15"
#define SGL_WGMMA_REGS_20 SGL_WGMMA_REGS_16 ", %16, %17, %18, %19"
#define SGL_WGMMA_REGS_24 SGL_WGMMA_REGS_20 ", %20, %21, %22, %23"
#define SGL_WGMMA_REGS_28 SGL_WGMMA_REGS_24 ", %24, %25, %26, %27"
#define SGL_WGMMA_REGS_32 SGL_WGMMA_REGS_28 ", %28, %29, %30, %31"
#define SGL_WGMMA_REGS_48 SGL_WGMMA_REGS_32 \
  ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define SGL_WGMMA_REGS_64 SGL_WGMMA_REGS_48 \
  ", %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define SGL_WGMMA_REGS_80 SGL_WGMMA_REGS_64 \
  ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define SGL_WGMMA_REGS_128 SGL_WGMMA_REGS_80 \
  ", %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95" \
  ", %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111" \
  ", %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
#define SGL_WGMMA_OPS_4(c, o) c(d[o]), c(d[(o) + 1]), c(d[(o) + 2]), c(d[(o) + 3])
#define SGL_WGMMA_OPS_8(c, o) SGL_WGMMA_OPS_4(c, o), SGL_WGMMA_OPS_4(c, (o) + 4)
#define SGL_WGMMA_OPS_12(c, o) SGL_WGMMA_OPS_8(c, o), SGL_WGMMA_OPS_4(c, (o) + 8)
#define SGL_WGMMA_OPS_16(c, o) SGL_WGMMA_OPS_8(c, o), SGL_WGMMA_OPS_8(c, (o) + 8)
#define SGL_WGMMA_OPS_20(c, o) SGL_WGMMA_OPS_16(c, o), SGL_WGMMA_OPS_4(c, (o) + 16)
#define SGL_WGMMA_OPS_24(c, o) SGL_WGMMA_OPS_16(c, o), SGL_WGMMA_OPS_8(c, (o) + 16)
#define SGL_WGMMA_OPS_28(c, o) SGL_WGMMA_OPS_16(c, o), SGL_WGMMA_OPS_12(c, (o) + 16)
#define SGL_WGMMA_OPS_32(c, o) SGL_WGMMA_OPS_16(c, o), SGL_WGMMA_OPS_16(c, (o) + 16)
#define SGL_WGMMA_OPS_48(c, o) SGL_WGMMA_OPS_32(c, o), SGL_WGMMA_OPS_16(c, (o) + 32)
#define SGL_WGMMA_OPS_64(c, o) SGL_WGMMA_OPS_32(c, o), SGL_WGMMA_OPS_32(c, (o) + 32)
#define SGL_WGMMA_OPS_80(c, o) SGL_WGMMA_OPS_64(c, o), SGL_WGMMA_OPS_16(c, (o) + 64)
#define SGL_WGMMA_OPS_128(c, o) SGL_WGMMA_OPS_64(c, o), SGL_WGMMA_OPS_64(c, (o) + 64)
#define SGL_WGMMA_RS_INSTR(cols, n, a_regs, desc_reg, scale_d) \
  "wgmma.mma_async.sync.aligned.m64n" #cols "k16.f32.bf16.bf16 {" SGL_WGMMA_REGS_##n "}, {" a_regs "}, " desc_reg ", " \
  scale_d ", 1, 1, 0;"
#define SGL_WGMMA_RS(cols, n, a_regs, desc_reg) \
  if constexpr (kCols == cols) { \
    if constexpr (kClear) { \
      asm volatile(SGL_WGMMA_RS_INSTR(cols, n, a_regs, desc_reg, "0") \
                   : SGL_WGMMA_OPS_##n("=f", 0) \
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc)); \
    } else { \
      asm volatile(SGL_WGMMA_RS_INSTR(cols, n, a_regs, desc_reg, "1") \
                   : SGL_WGMMA_OPS_##n("+f", 0) \
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc)); \
    } \
  }
#define SGL_WGMMA_FOR_RS_SHAPE(F) \
  F(8, 4, "%4, %5, %6, %7", "%8") \
  F(16, 8, "%8, %9, %10, %11", "%12") \
  F(24, 12, "%12, %13, %14, %15", "%16") \
  F(32, 16, "%16, %17, %18, %19", "%20") \
  F(40, 20, "%20, %21, %22, %23", "%24") \
  F(48, 24, "%24, %25, %26, %27", "%28") \
  F(56, 28, "%28, %29, %30, %31", "%32") \
  F(64, 32, "%32, %33, %34, %35", "%36") \
  F(96, 48, "%48, %49, %50, %51", "%52") \
  F(128, 64, "%64, %65, %66, %67", "%68") \
  F(160, 80, "%80, %81, %82, %83", "%84") \
  F(256, 128, "%128, %129, %130, %131", "%132")
// clang-format on

/// Orders the wgmma that follow against this warpgroup's earlier register writes.
SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

/// Closes the group of wgmma issued since the last commit.
SGL_DEVICE void wgmma_commit_group() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

/// Waits until at most `kGroups` committed groups are still running.
template <int kGroups>
SGL_DEVICE void wgmma_wait_group() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kGroups) : "memory");
}

/// \brief One step of a 64 x kCols x 16 GEMM on BF16, summed in FP32, A in registers and B in shared memory.
template <int kCols, bool kClear = false>
SGL_DEVICE void wgmma_rs_f32_bf16(float* d, const uint32_t (&a)[4], uint64_t desc) {
  SGL_WGMMA_FOR_RS_SHAPE(SGL_WGMMA_RS)
}

}  // namespace device::marlin::ptx

namespace host::marlin {

inline auto encode_tiled_fn() -> PFN_cuTensorMapEncodeTiled_v12000 {
  static const auto fn = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    CHECK_CUDA(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    CHECK_HOST(status == cudaDriverEntryPointSuccess && sym != nullptr) << "cuTensorMapEncodeTiled unavailable";
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  return fn;
}

/// \brief A [height, width] tensor map of `base` with box [box_height, box_width]; stride in bytes.
inline CUtensorMap make_2d_map(
    const void* base,
    CUtensorMapDataType type,
    cuuint64_t width,
    cuuint64_t height,
    cuuint64_t stride,
    cuuint32_t box_width,
    cuuint32_t box_height,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2_promotion) {
  const cuuint64_t dims[2] = {width, height};
  const cuuint32_t box[2] = {box_width, box_height};
  const cuuint32_t element_strides[2] = {1, 1};
  CUtensorMap map{};
  const CUresult res = encode_tiled_fn()(
      &map,
      type,
      2,
      const_cast<void*>(base),
      dims,
      &stride,
      box,
      element_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      l2_promotion,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  CHECK_HOST(res == CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed: " << static_cast<int>(res);
  return map;
}

}  // namespace host::marlin

}  // namespace sglang
