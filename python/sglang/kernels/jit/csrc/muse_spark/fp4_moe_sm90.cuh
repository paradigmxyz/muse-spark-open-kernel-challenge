// Grouped NVFP4 W4A16 routed experts for Muse Spark on SM90 (Hopper).
//
// Contract. For one layer of Muse Spark's routed experts (hidden = intermediate = 4096, top-k 8; the kernels are
// specialized to these sizes) the kernels compute what SGLang's Marlin MoE path computes: BF16 activations and FP32
// accumulation; each GEMM output rounded to BF16 and multiplied by the BF16 global scale, as Marlin's epilogue does;
// the SwiGLU output rounded to BF16, with silu_and_mul's fast-math arithmetic; the post-expert RMSNorm and the top-k
// weighted sum in FP32. Only the order of FP32 sums differs. The Python wrapper checks eligibility (sm_90, BF16, these
// sizes, at most 32 local experts, block-scale bytes the decode maps exactly); any other layer keeps Marlin.
//
// Kernels, in launch order (all with programmatic dependent launch):
//   1. above 256 tokens per call, moe_route_tables and moe_route_bases place each (token, k) route to a local expert
//      at a row of that expert's token tiles, in route order, and clear the expert kernel's counters; at or below 256
//      tokens the gather does both itself;
//   2. moe_gather_kernel applies the optional pre-expert RMSNorm, copies each token into its routes' tile rows and
//      writes the tile plan;
//   3. moe_fused_persistent runs both GEMMs from one queue of items (a 128-row weight tile times a token tile): a
//      producer thread streams weight blocks and activation stages into a shared-memory ring (cp.async.bulk and
//      mbarriers), two consumer warpgroups decode FP4 to BF16 A operands in registers (wgmma; mma.sync for tiles of up
//      to 16 tokens) and a publisher warp copies epilogue tiles out; GEMM2 items wait for their tile's GEMM1 items;
//   4. moe_combine applies the post-expert RMSNorm (weight first) and sums each token's routes.
//
// Layouts. Weights are repacked once after loading into blocks of 128 rows x 64 K elements (4,096 code bytes + 512
// scale bytes): permutations of the checkpoint's E2M1 codes and E4M3 block scales, never requantized. A token tile of
// n rows is 64 K-stage blocks of n x 128 B; each row's 16-B chunks are XOR-swizzled by (row & 7), the 128B swizzle the
// wgmma B descriptor expects.
//
// Adapted, under the Apache License 2.0, from vjeux's Open Kernel Challenge prefill-layer expert kernels
// (github.com/vjeux/okc-2026 @ f35a41e, muse_prefill_layer.py).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sglang {

namespace muse_fp4_moe {

constexpr int kKStages = 64;  // K stages of 64 elements (K = 4096)
constexpr int kWeightBlockBytes =
    4608;  // bytes per (128-row tile, K stage) weight block: 4096 code bytes + 512 scale bytes

// The mbarrier and bulk-copy helpers below take shared-window addresses (32-bit), which the persistent kernel computes
// with plain integer arithmetic over its ring.
SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
SGL_DEVICE void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar) : "memory");
}

SGL_DEVICE void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// L2 prefetch of the next stage's weight block (no shared memory, no barrier): the weight stream keeps more bytes in
// flight than the ring holds.
SGL_DEVICE void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
SGL_DEVICE void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
// shared -> global bulk copy (async proxy), tracked per thread with bulk groups
SGL_DEVICE void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}
SGL_DEVICE void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
SGL_DEVICE void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
SGL_DEVICE void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

// one warp: D[16 rows x 8 tokens] += A[16 x 16] * B[16 x 8], BF16 inputs, FP32 accumulation
SGL_DEVICE void mma_16816(float* d, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
SGL_DEVICE void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}

SGL_DEVICE void named_bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

// Two GEMM outputs as SGLang's Marlin epilogue computes them: each FP32 accumulator rounded to BF16, then multiplied
// by the BF16 global scale in BF16 (__hmul2). acc carries the decode's 2^-7 weight scaling, which * 128 undoes exactly
// in FP32 before the rounding.
SGL_DEVICE __nv_bfloat162 marlin_output2(float a, float b, __nv_bfloat162 global_scale) {
  return __hmul2(__floats2bfloat162_rn(a * 128.f, b * 128.f), global_scale);
}
// silu(gate) * up in FP32 on the BF16 GEMM1 outputs with stock's arithmetic: silu_and_mul evaluates
// x / (1 + expf(-x)) * up (elementwise/activation.cuh) in a --use_fast_math build (get_activation_cuda_cflags), which
// nvcc compiles to exactly this flush-to-zero sequence: ex2.approx exp and approximate division.
SGL_DEVICE float swiglu(float gate, float up) {
  float r;
  asm("{\n.reg .f32 e, d, s;\n"
      "mul.ftz.f32 e, %1, 0fBFB8AA3B;\n"
      "ex2.approx.ftz.f32 e, e;\n"
      "add.ftz.f32 d, e, 0f3F800000;\n"
      "div.approx.ftz.f32 s, %1, d;\n"
      "mul.ftz.f32 %0, s, %2;\n}"
      : "=f"(r)
      : "f"(gate), "f"(up));
  return r;
}

// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
SGL_DEVICE uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;            // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;  // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;            // SWIZZLE_128B
  return d;
}

template <int N>
SGL_DEVICE void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
// clang-format off
template <>
SGL_DEVICE void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
               "}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_DEVICE void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
               "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
               "}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_DEVICE void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
               "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, "
               "%41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, "
               "%61, %62, %63"
               "}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_DEVICE void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
               "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, "
               "%41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, "
               "%61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, "
               "%81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, "
               "%100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, "
               "%116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
               "}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
                 "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                 "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
                 "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
                 "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
                 "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]),
                 "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]),
                 "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]),
                 "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]),
                 "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_DEVICE void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
               "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, "
               "%41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, "
               "%61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
               "}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
                 "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                 "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_DEVICE void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
               "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, "
               "%41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, "
               "%61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, "
               "%81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
               "}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
                 "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                 "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
                 "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
                 "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// clang-format on

SGL_DEVICE uint32_t bf162_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}
SGL_DEVICE __nv_bfloat162 u32_bf162(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}

// Two E4M3 block scales (low byte: row g, high byte: row g+8) -> bf16x2 of scale * 2^119.
// MUSE_FP4_MOE_FAST_SCALE (the host checks every scale byte is normal, or zero on an all-zero block): for a normal E4M3
// byte b the bf16 bits of value * 2^119 are exactly (b << 4) + 0x7780 (exponent rebias 120 + 119, mantissa bits moved
// up 4): one byte permute and one IMAD for the pair.
#ifndef MUSE_FP4_MOE_FAST_SCALE
#define MUSE_FP4_MOE_FAST_SCALE 1
#endif
SGL_DEVICE uint32_t scale_pair(uint32_t s2) {
#if MUSE_FP4_MOE_FAST_SCALE
  return __byte_perm(s2, 0u, 0x4140) * 16u + 0x77807780u;  // [b0, 0, b1, 0] -> (b << 4) + 0x7780 per half
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t h2;
  asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));
  // f16 (exact for every e4m3 value) -> bf16 with the exponent rebiased by 112 + 119
  return ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
#endif
}

// The scale pair of one k16 step straight from the 32-bit word holding two steps' pairs: the byte permute selects
// bytes 0,1 (hi = 0) or 2,3 (hi = 1) itself, so no shift or mask (hi is a compile-time constant in the unrolled loops).
SGL_DEVICE uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
#if MUSE_FP4_MOE_FAST_SCALE
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;  // m16 opaque: IMAD on the FMA pipe
#else
  return scale_pair((w >> (16 * hi)) & 0xFFFF);
#endif
}

// 8 E2M1 codes -> 4 bf16x2 A-fragment registers, scaled. A register half holds (sign << 15 | magnitude << 6), which
// as BF16 bits is exactly e2m1 * 2^-126, times scale * 2^119. 7 integer-pipe ops + 2 IMAD shifts per 8 weights; the
// shifts become multiplies by 16 / 64 held in registers (host values ptxas cannot fold), which run on the FMA pipe as
// IMAD instead of on the half-rate integer pipe. Bit positions in q (m0, m1, m2, sign):
//   a0: code A (6, 7, 8, 15),   code B (22, 23, 24, 31)   q & M
//   a1: code A (2, 3, 4, 11),   code B (18, 19, 20, 27)   (q * 16) & M
//   a2: code A (28, 29, 30, 5), code B (12, 13, 14, 21)   rotl(q, 10) & M
//   a3: code A (0, 1, 26, 9),   code B (16, 17, 10, 25)   (q * 64) & 0x80C080C0 | rotl(q, 14) & 0x01000100
SGL_DEVICE void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}

struct Args {
  const uint8_t* wrep;  // [E][NT][kKStages][kWeightBlockBytes]
  const uint8_t* xt;    // activations in tile layout (byte base; a tile starting at row r0 is at r0 * 8192)
  const int4* tiles;    // (expert, row0, padded width n, rows in use)
  const int* ntiles;    // device scalar
  const float* gscale;  // [E]
  uint8_t* out;         // gated: tile layout (bytes); else row-major bf16 [rows, 4096]
  int NT;
  int* counter;           // persistent kernel work queue (zeroed before launch)
  uint32_t mul16, mul64;  // 16 and 64, from the host: multiplies by them stay IMAD (FMA-heavy pipe), since ptxas sees
                          // through an inline-asm zero and turns `x * (16 + 0)` back into an integer-pipe shift
};

// ---- shared memory of the persistent kernel, in bytes from its 1024-aligned base ----
//   [0, 8 kNumSlots)                ring slots' full barriers (both bulk copies of the slot landed)
//   [8 kNumSlots, 16 kNumSlots)     ring slots' empty barriers (every consumer lane has read the slot)
//   [16 kNumSlots, 16 kNumSlots + 32)  item ring: 2 full and 2 empty barriers
//   [240, 252)                      publisher counters (see enqueue_out)
//   [256, 512)                      publisher queue: 8 entries of 32 B
//   [512, 520)                      item ring: the 2 claimed item indices
//   [1024, ...)                     the ring of kNumSlots slots, then the epilogue staging buffer
constexpr int kSmemPublishedOff = 240;    // jobs published by consumer thread 0; -(count + 1) once it exits
constexpr int kSmemQueuedOff = 244;       // consumer thread 0's own count of queued jobs
constexpr int kSmemStagingReadOff = 248;  // jobs whose staging buffer the publisher has finished reading
constexpr int kSmemPubQueueOff = 256;
constexpr int kSmemItemRingOff = 512;
constexpr int kSmemRingOff = 1024;
// A slot must hold the 8 K stages of an 8-token tile, 8 x (8 x 128 + kWeightBlockBytes) = 45,056 B; it is 1 KB larger
// and a multiple of 1 KB, so each slot's leading activation stages keep the 1024-byte alignment the 128B swizzle needs.
constexpr int kSlotBytes = 46080;
constexpr int kNumSlots = 4;
// Epilogue staging: one 128-token half of a GEMM2 tile at kStagePitch (34,816 B) or a whole GEMM1 tile (up to 32 KB);
// it fits in the shared memory left after the ring.
constexpr int kStagingBytes = 45056;
constexpr int kStagePitch = 272;  // bytes per staged GEMM2 row: 256 B of outputs + 16 B against bank conflicts
constexpr int kMaxSmemPerBlock = 227 * 1024;  // Hopper's opt-in maximum of dynamic shared memory per block
static_assert(
    kSmemRingOff + kNumSlots * kSlotBytes + kStagingBytes + 1023 <= kMaxSmemPerBlock,
    "ring and staging exceed shared memory");
static_assert(128 * kStagePitch <= kStagingBytes && 256 * 128 <= kStagingBytes, "an epilogue tile does not fit");

SGL_DEVICE uint32_t full_bar(uint32_t bars, int slot) {
  return bars + 8 * slot;
}
SGL_DEVICE uint32_t empty_bar(uint32_t bars, int slot) {
  return bars + 8 * (kNumSlots + slot);
}
// the item ring's barriers: full when the producer has written the claimed index, empty when every consumer read it
SGL_DEVICE uint32_t item_full_bar(uint32_t ibar, int k) {
  return ibar + 8 * k;
}
SGL_DEVICE uint32_t item_empty_bar(uint32_t ibar, int k) {
  return ibar + 16 + 8 * k;
}

// K stages per ring slot by tile width n: the largest power of two (a divisor of 64) with kps x (n x 128 +
// kWeightBlockBytes) <= kSlotBytes, so narrow tiles keep more weight bytes in flight; 160 tokens or more take one.
constexpr int kKps8 = 8, kKps16 = 4, kKps32 = 4, kKps64 = 2, kKps128 = 2;
// Token tiles up to this width commit one wgmma group per K stage (measured on H100; wider tiles issue per k16 step).
constexpr int kGroup4MaxN = 128;
// Token tiles up to this width use per-warp mma.sync instead of wgmma: with the A operand decoded in registers, ptxas
// serializes the wgmma pipeline (each wgmma waits for the previous one), which costs more than the tensor work saved.
constexpr int kMmaSyncMaxN = 16;
__host__ __device__ constexpr int kps_for(int n) {
  return n >= 160 ? 1 : n <= 8 ? kKps8 : n <= 16 ? kKps16 : n <= 32 ? kKps32 : n <= 64 ? kKps64 : kKps128;
}
static_assert(
    kKps8 * (8 * 128 + kWeightBlockBytes) <= kSlotBytes && 64 % kKps8 == 0, "N=8 stage does not fit a ring slot");
static_assert(
    kKps16 * (16 * 128 + kWeightBlockBytes) <= kSlotBytes && 64 % kKps16 == 0, "N=16 stage does not fit a ring slot");
static_assert(
    kKps32 * (32 * 128 + kWeightBlockBytes) <= kSlotBytes && 64 % kKps32 == 0, "N=32 stage does not fit a ring slot");
static_assert(
    kKps64 * (64 * 128 + kWeightBlockBytes) <= kSlotBytes && 64 % kKps64 == 0, "N=64 stage does not fit a ring slot");
static_assert(
    kKps128 * (128 * 128 + kWeightBlockBytes) <= kSlotBytes && 64 % kKps128 == 0,
    "N=128 stage does not fit a ring slot");
static_assert(256 * 128 + kWeightBlockBytes <= kSlotBytes, "N=256 stage does not fit a ring slot");

// Copy-out queue in shared memory: pubq is base + kSmemPubQueueOff, 8 entries of 32 B {dst, done, kind, bytes
// or tokens}; the counters at kSmemPublishedOff, kSmemQueuedOff and kSmemStagingReadOff sit just below it.
SGL_DEVICE volatile int* pub_counter(volatile long long* pubq, int off) {
  return reinterpret_cast<volatile int*>(reinterpret_cast<volatile uint8_t*>(pubq) + (off - kSmemPubQueueOff));
}
// Called by consumer thread 0 only, the single writer of the queued and published counts.
SGL_DEVICE void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount) {
  volatile int* cnt = pub_counter(pubq, kSmemQueuedOff);
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)pub_counter(pubq, kSmemPublishedOff))),
               "r"(n + 1)
               : "memory");
}
// consumer thread 0: wait until the publisher has read every queued staging buffer
SGL_DEVICE void wait_staging_free(volatile long long* pubq) {
  const int n = *pub_counter(pubq, kSmemQueuedOff);
  const uint32_t a = smem_u32((const void*)pub_counter(pubq, kSmemStagingReadOff));
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// The consumers hand an item's copy-out and its `done` publication to the publisher warp (queue at pubq), so the next
// item's main loop does not wait for the store fence.
// threads 0..127: producer (thread 0) and publisher (warp 1); warps 2-3 only make the consumers whole warpgroups
constexpr int kConsumerBase = 128;
constexpr int kThreads = 384;  // 128..383: two consumer warpgroups
template <int N>
SGL_DEVICE void consumer_item(
    const Args& p,
    uint8_t* ring,
    uint8_t* stg,
    uint32_t bars,
    int& slot,
    uint32_t& ph,
    int e,
    int row0,
    int ntile,
    bool gated,
    int* done,
    volatile long long* pubq) {
  // tiles of up to 64 tokens: the decode's shifts as multiplies by host values ptxas cannot fold, so they issue as IMAD
  // on the FMA pipe instead of the integer pipe (measured on H100: wider tiles run slower that way)
  constexpr bool kImadShifts = N <= 64;
  const uint32_t m16 = kImadShifts ? p.mul16 : 16u;
  const uint32_t m64 = kImadShifts ? p.mul64 : 64u;
  constexpr int kKps = kps_for(N);
  constexpr int kXBytes = N * 128;  // X bytes per K stage
  const int ctid = threadIdx.x - kConsumerBase;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2;
  // wgmma tiles up to kGroup4MaxN tokens: one commit group carries a whole K stage (4 x k16) and the next stage's
  // decode overlaps it (one group in flight, double-buffered A fragments)
  constexpr bool kGroup4 = N <= kGroup4MaxN;
  constexpr bool kMmaSync = N <= kMmaSyncMaxN;
  // a commit group's MMAs are shorter than the wgmma latency, so consecutive groups accumulate into independent
  // register sets, summed before the epilogue: two, and four for tiles of up to 32 tokens
  constexpr int kNumAcc = kGroup4 ? (N <= 32 ? 4 : 2) : 1;
  float acc[128];
  float acc2[128];             // only the first N/2 are live (and only when kNumAcc > 1)
  float acc3[128], acc4[128];  // kNumAcc == 4 only
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (kNumAcc > 1 ? N / 2 : 0); ++i)
    acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (kNumAcc > 2 ? N / 2 : 0); ++i)
    acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (kNumAcc > 3 ? N / 2 : 0); ++i)
    acc4[i] = 0.f;
  uint32_t afrag[kGroup4 ? 8 : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  // mma.sync B fragments: ldmatrix row addresses of this lane (row l & 7 of matrix l >> 3) in a swizzled X stage;
  // N = 8: matrices are K chunks 4t + (l >> 3) for k16 pairs t = 0, 1;
  // N = 16: token rows 8 * (l >> 4), chunks 2j + (l >> 3 & 1)
  uint32_t boff[kMmaSync ? (N == 8 ? 2 : 4) : 1];
  if constexpr (kMmaSync) {
    const int r = lane & 7, mi = lane >> 3;
#pragma unroll
    for (int t = 0; t < (N == 8 ? 2 : 4); ++t) {
      const int row = N == 8 ? r : (mi >> 1) * 8 + r;
      const int chunk = N == 8 ? 4 * t + mi : 2 * t + (mi & 1);
      boff[t] = row * 128 + ((chunk ^ r) << 4);
    }
  }
  // packed weights and scales are loaded one K stage ahead
  mbar_wait(full_bar(bars, slot), ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * kSlotBytes + kKps * kXBytes + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * kSlotBytes + kKps * kXBytes + soff);
  for (int it = 0; it < kKStages / kKps; ++it) {
    uint8_t* st = ring + slot * kSlotBytes;
    const uint8_t* wbase = st + kKps * kXBytes + woff;
    const uint8_t* sbase = st + kKps * kXBytes + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(full_bar(bars, slot), ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < kKps; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < kKps) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * kWeightBlockBytes);
        nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * kWeightBlockBytes);
      }
      // the K stage's X tile sits kk * kXBytes bytes into the slot: its descriptor is the slot's plus kk * kXBytes / 16
      const uint64_t desc = dbase + (uint64_t)((kk * kXBytes) >> 4);
      if constexpr (kMmaSync) {
        // B fragments of the stage's four k16 steps: N = 8: bb[j >> 1][2 (j & 1) + {0, 1}];
        // N = 16: bb[j][2 nb + {0, 1}]
        uint32_t bb[N == 8 ? 2 : 4][4];
        const uint32_t xs = smem_u32(st + kk * kXBytes);
#pragma unroll
        for (int t = 0; t < (N == 8 ? 2 : 4); ++t)
          ldmatrix_x4(bb[t], xs + boff[t]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          uint32_t a[4];
          convert8(q, scale_pair_sel(sw, j & 1, m16), a, m16, m64);
          // the same accumulator sets per (stage, k16 step) as the wgmma path below
          float* d = (kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc);
#pragma unroll
          for (int nb = 0; nb < N / 8; ++nb) {
            if constexpr (N == 8) {
              mma_16816(d, a, bb[j >> 1][2 * (j & 1)], bb[j >> 1][2 * (j & 1) + 1]);
            } else {
              mma_16816(d + 4 * nb, a, bb[j][2 * nb], bb[j][2 * nb + 1]);
            }
          }
        }
        // every read of the slot is done after its last stage: hand it back (each lane releases its own reads)
        if (kk == kKps - 1) mbar_arrive(empty_bar(bars, slot));
      } else if constexpr (kGroup4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_rs<N>(
              kNumAcc > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                          : ((kNumAcc > 1 && (kk & 1)) ? acc2 : acc),
              afrag[(kk & 1) * 4 + j],
              desc + 2 * j,
              1);
        wg_commit();
        wg_wait<1>();
        // the previous slot's MMAs are complete after this slot's first wait: hand it back early
        if (kk == 0 && prev >= 0) mbar_arrive(empty_bar(bars, prev));
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(empty_bar(bars, prev));
        }
      }
    }
    prev = slot;
    if (++slot == kNumSlots) {
      slot = 0;
      ph ^= 1;
    }
  }
  if constexpr (!kMmaSync) {
    wg_wait<0>();
    mbar_arrive(empty_bar(bars, prev));
  }
  if constexpr (kNumAcc > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (kNumAcc > 2) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] = (acc[i] + acc2[i]) + acc3[i];
  } else if constexpr (kNumAcc > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] += acc2[i];
  }
  // ---- epilogue through the dedicated staging buffer ----
  const __nv_bfloat162 gs = __float2bfloat162_rn(p.gscale[e]);  // the global scales hold BF16 values: exact
  if (ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);  // previous item's copy-out is done with the staging buffer
  if (gated) {
    const int q = wg * 4 + w;
    // stmatrix.trans: the accumulator fragment of an 8-token group is an 8x8 matrix [row g][token]; stored transposed,
    // each token's 8 rows (16 bytes) land in its tile-layout chunk in one instruction per 4 groups
    if constexpr (N < 32) {  // one (x1) or two (x2) groups
      uint32_t r[2];
#pragma unroll
      for (int jj = 0; jj < N / 8; ++jj) {
        // gate rows g and up rows g + 8 of tokens 2c, 2c + 1
        const float2 gt = __bfloat1622float2(marlin_output2(acc[4 * jj], acc[4 * jj + 1], gs));
        const float2 up = __bfloat1622float2(marlin_output2(acc[4 * jj + 2], acc[4 * jj + 3], gs));
        const float h0 = swiglu(gt.x, up.x), h1 = swiglu(gt.y, up.y);
        r[jj] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      // lanes 0..7 (x1) or 0..15 (x2) give the row addresses of matrix lane / 8
      const int rr = lane & 7, tokr = 8 * ((lane >> 3) & (N / 8 - 1)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      if constexpr (N == 8) {
        asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};" ::"r"(addr), "r"(r[0]) : "memory");
      } else {
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r[0]), "r"(r[1])
                     : "memory");
      }
    }
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        // gate rows g and up rows g + 8 of tokens 2c, 2c + 1
        const float2 gt = __bfloat1622float2(marlin_output2(acc[4 * jj], acc[4 * jj + 1], gs));
        const float2 up = __bfloat1622float2(marlin_output2(acc[4 * jj + 2], acc[4 * jj + 3], gs));
        const float h0 = swiglu(gt.x, up.x), h1 = swiglu(gt.y, up.y);
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
                   "r"(r[0]),
                   "r"(r[1]),
                   "r"(r[2]),
                   "r"(r[3])
                   : "memory");
    }
    // the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(1, 256);
    if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
  } else {
    // halves of up to 128 tokens through the 128-row staging buffer: half 1 (tiles over 128 rows) holds N - 128 rows
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, 256);  // (half 0 was copied out by the consumers themselves)
      // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
      if constexpr (NJ == 1) {  // one group (x2): lanes 0..15 give the row addresses of matrix lane / 8
        const uint32_t r0 = bf162_u32(marlin_output2(acc[0], acc[1], gs));
        const uint32_t r1 = bf162_u32(marlin_output2(acc[2], acc[3], gs));
        const int m = (lane >> 3) & 1, rr = lane & 7;
        const uint32_t addr = smem_u32(stg + rr * kStagePitch + ((wg * 4 + w) * 16 + 8 * m) * 2);
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r0), "r"(r1)
                     : "memory");
      }
#pragma unroll
      for (int j2 = 0; j2 < NJ / 2; ++j2) {
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ai = 4 * (2 * j2 + u + half * 16);
          r[2 * u] = bf162_u32(marlin_output2(acc[ai], acc[ai + 1], gs));
          r[2 * u + 1] = bf162_u32(marlin_output2(acc[ai + 2], acc[ai + 3], gs));
        }
        const int m = lane >> 3, rr = lane & 7;
        const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
        const uint32_t addr = smem_u32(stg + tl * kStagePitch + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
                     "r"(r[0]),
                     "r"(r[1]),
                     "r"(r[2]),
                     "r"(r[3])
                     : "memory");
      }
      constexpr int ntok = 8 * NJ;
      // the last half goes to the publisher warp (its copy loop overlaps the next item); a first half is copied by the
      // consumers, since the second half needs the staging buffer right away
      if (half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, 256);
        if (ctid == 0) enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1, ntok);
      } else {
        named_bar_sync(1, 256);
        for (int i = ctid; i < ntok * 16; i += 256) {
          const int tl = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
              *reinterpret_cast<const uint4*>(stg + tl * kStagePitch + c * 16);
        }
      }
    };
    gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
    if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();
  }
}

// ---- both expert GEMMs in one persistent launch: the queue holds every GEMM1 item, then every GEMM2 item; a GEMM2
// item's loads wait until all 64 GEMM1 n-tiles of its token tile have been written (per-tile counters) ----
struct FusedArgs {
  Args g1, g2;  // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)
  int* done;    // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)
};

__global__ void __launch_bounds__(kThreads, 1) moe_fused_persistent(FusedArgs fa) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * kNumSlots;
  volatile int* iring = reinterpret_cast<volatile int*>(base + kSmemItemRingOff);
  uint8_t* ring = base + kSmemRingOff;
  uint8_t* stg = ring + kNumSlots * kSlotBytes;
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + kSmemPubQueueOff);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + kSmemPublishedOff) = 0;
    *reinterpret_cast<volatile int*>(base + kSmemQueuedOff) = 0;
    *reinterpret_cast<volatile int*>(base + kSmemStagingReadOff) = 0;
    for (int s = 0; s < kNumSlots; ++s) {
      mbar_init(full_bar(bars, s), 1);
      mbar_init(empty_bar(bars, s), 8 * 32);  // every consumer lane releases: its own reads come first
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(item_full_bar(ibar, k), 1);
      mbar_init(item_empty_bar(ibar, k), 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  device::PDLWaitPrimary<true>();
  // only after the wait: the combine reads the gather's route rows before its own wait
  device::PDLTriggerSecondary<true>();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < kConsumerBase) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      int k = 0;
      uint32_t iph = 0;
      while (true) {
        mbar_wait(item_empty_bar(ibar, k), iph ^ 1);
        const int item = atomicAdd(fa.g1.counter, 1);
        iring[k] = item;
        mbar_arrive(item_full_bar(ibar, k));
        if (item >= nitems) break;
        const bool second = item >= n1;
        const Args& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
        const int4 ti = p.tiles[tile];
        const int e = ti.x, row0 = ti.y, n = ti.z;
        const int kps = kps_for(n);
        const uint32_t xb = n * 128;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * kKStages) * kWeightBlockBytes;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        // claims a ring slot for stage group `it` and starts its weight copy; the slot fills once its activations
        // follow
        auto load_weights = [&](int it, int s, uint32_t sph) {
          mbar_wait(empty_bar(bars, s), sph ^ 1);
          // the consumers read the slot through the generic proxy: order those reads before the bulk copy (async
          // proxy) overwrites it
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          mbar_expect_tx(full_bar(bars, s), kps * (xb + kWeightBlockBytes));
          bulk_g2s(
              smem_u32(ring + s * kSlotBytes) + kps * xb,
              wsrc + (size_t)it * kps * kWeightBlockBytes,
              kps * kWeightBlockBytes,
              full_bar(bars, s));
        };
        int early = 0;  // stage groups whose weight copies were issued before GEMM1's output was ready
        if (second) {
          const int need = fa.g1.NT;
          int v;
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
          if (v < need) {
            // GEMM2's weights do not depend on GEMM1: while the token tile's GEMM1 items finish, fill the ring with
            // them and start the rest of the item's weights towards L2
            early = kKStages / kps < kNumSlots ? kKStages / kps : kNumSlots;
            for (int it = 0; it < early; ++it)
              load_weights(it, (slot + it) % kNumSlots, (slot + it) < kNumSlots ? ph : ph ^ 1);
            for (int it = early; it < kKStages / kps; ++it)
              prefetch_l2(wsrc + (size_t)it * kps * kWeightBlockBytes, kps * kWeightBlockBytes);
            while (true) {
              __nanosleep(64);
              asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
              if (v >= need) break;
            }
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        if (!early)
          prefetch_l2(
              wsrc, kps * kWeightBlockBytes);  // a head start while the previous item's last stages are consumed
        for (int it = 0; it < kKStages / kps; ++it) {
          if (it >= early) {
            if (it + 1 < kKStages / kps && !early)
              prefetch_l2(wsrc + (size_t)(it + 1) * kps * kWeightBlockBytes, kps * kWeightBlockBytes);
            load_weights(it, slot, ph);
          }
          bulk_g2s(smem_u32(ring + slot * kSlotBytes), xsrc + (size_t)it * kps * xb, kps * xb, full_bar(bars, slot));
          if (++slot == kNumSlots) {
            slot = 0;
            ph ^= 1;
          }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      // publisher warp: copies each staged epilogue tile out with bulk copies (the consumers go on with their next
      // item), frees the staging buffer once read, and for GEMM1 tiles waits for the writes, then a GPU-scope release
      // and the tile's done counter (read with acquire by other CTAs' producers)
      const int lane = threadIdx.x - 32;
      const uint32_t stg_s = smem_u32(stg);
      int seen = 0;
      while (true) {
        int r = 0;
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];"
                     : "=r"(r)
                     : "r"(smem_u32(base + kSmemPublishedOff))
                     : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);  // one value for the warp (a later lane may see a newer count)
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          volatile long long* e = pubq + 4 * (seen & 7);
          uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
          int* d = reinterpret_cast<int*>(e[1]);
          const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy
            if (lane == 0) {
              bulk_s2g(dst, stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {  // token rows of 256 bytes (kStagePitch apart in staging): the warp copies them, 16 bytes per lane
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) =
                  *reinterpret_cast<const uint4*>(stg + tl * kStagePitch + c * 16);
            }
          }
          __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
          // the publisher warp is the only writer of the staging-read count (every lane stores the same value)
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + kSmemStagingReadOff)), "r"(seen + 1)
                       : "memory");
          if (lane == 0) {
            if (d) {
              if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              // publisher lane 0 is the only writer of this tile's done count; other CTAs' producers
              // read it with acquire before loading the tile
              atomicAdd(d, 1);
            }
          }
          ++seen;
        }
        if (r < 0) break;
        __nanosleep(64);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0;
    volatile long long* pq = pubq;
    while (true) {
      mbar_wait(item_full_bar(ibar, k), iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      mbar_arrive(item_empty_bar(ibar, k));  // every consumer thread: each orders its own read of the item first
      if (item >= nitems) {
        if (threadIdx.x == kConsumerBase) {  // consumer thread 0 posts the exit mark; the publisher drains and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + kSmemQueuedOff);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + kSmemPublishedOff)), "r"(-(pubn + 1))
                       : "memory");
        }
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      const bool first = item < n1;
      const Args& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      int* dn = first ? fa.done + tile : nullptr;
      switch (ti.z) {
        case 8:
          consumer_item<8>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 16:
          consumer_item<16>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 32:
          consumer_item<32>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 64:
          consumer_item<64>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 128:
          consumer_item<128>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 160:
          consumer_item<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 192:
          consumer_item<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        default:
          consumer_item<256>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
      }
    }
  }
}

// ---- routing plan: per-expert tiles of 256 rows plus one remainder tile ----
// an expert's remainder tile (r < 256 rows left after its full tiles): 8, 16, 32, 64, 128, 160, 192 or 256 rows
SGL_DEVICE int rem_tile(int r) {
  if (r == 0) return 0;
  if (r <= 8) return 8;
  if (r <= 16) return 16;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (r <= 128) return 128;
  if (r <= 160) return 160;
  if (r <= 192) return 192;
  return 256;
}
// tile width classes, widest first: 256, 224, ..., 32, then 16 and 8 (224 and 96 never occur)
constexpr int kTileClasses = 10;
SGL_DEVICE int class_width(int k) {
  return k < 8 ? 256 - 32 * k : (k == 8 ? 16 : 8);
}
SGL_DEVICE void plan_warp(const int* __restrict__ counts, int4* __restrict__ tiles, int* __restrict__ ntiles, int e) {
  // The persistent kernel takes items in tile-list order: widest tiles first (longest processing time first).
  // Each expert's rows stay contiguous (offsets) in tile-row order.
  const int c = counts[e];  // one warp, lane e = expert e
  const int full = c >> 8, r = c & 255;
  const int nr = rem_tile(r);
  const int rows = full * 256 + nr;
  // cnt: [0] rows, [1 + k] tiles of class k, [1 + kTileClasses] tiles
  int cnt[kTileClasses + 2];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < kTileClasses; ++k)
    cnt[1 + k] = (k == 0 ? full : 0) + (nr == class_width(k));
  cnt[1 + kTileClasses] = full + (nr > 0);
  int incl[kTileClasses + 2];
#pragma unroll
  for (int k = 0; k < kTileClasses + 2; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
  }
  const int r0 = incl[0] - rows;
  if (e == 31) *ntiles = incl[1 + kTileClasses];
  // class k's tiles follow every wider class; within a class, experts in lane order (each expert's first tile of the
  // class at incl - cnt). A remainder tile's last field is its used rows.
  int cbase = 0;
#pragma unroll
  for (int k = 0; k < kTileClasses; ++k) {
    int t = cbase + incl[1 + k] - cnt[1 + k];
    if (k == 0)
      for (int i = 0; i < full; ++i)
        tiles[t++] = make_int4(e, r0 + 256 * i, 256, 256);
    if (nr == class_width(k)) tiles[t] = make_int4(e, r0 + 256 * full, nr, r);
    cbase += __shfl_sync(0xffffffffu, incl[1 + k], 31);
  }
}

// ---- scatter each token's row into its local routes' tile slots ----
// p: [T, 4096] bf16; lid/pos: [T, 8] (pos: rank within the route block, plus route_bases); writes xt (tile layout);
// zero-fills pad rows; rrow[t*8+k] = row (or -1)
// The gather grid is T token blocks plus 32 x kPadFillParts blocks that zero the remainder tiles' pad rows; tuned on
// H100 (132 SMs), where 8 keeps the grid within about one wave at decode sizes.
constexpr int kPadFillParts = 8;
// Up to this many tokens every gather block derives the route tables itself from topk_ids (O(T x 8) per block, in a
// shared array of kOwnRoutesMaxTokens x 8 ints whose first T x 8 are used); larger batches use the route kernels.
constexpr int kOwnRoutesMaxTokens = 256;
// Calls of at least this many tokens run the gather and the combine with two virtual threads per thread. Measured on
// H100: gather -7 % and combine -14 % at 16,384 tokens, both together neutral at 2,048 and slightly slower at 300.
constexpr int kWideMinTokens = 2048;
// route-table blocks of 256 routes on the large-batch path
__host__ __device__ constexpr int route_blocks(int num_tokens) {
  return (num_tokens * 8 + 255) / 256;
}

// Every rank's expert inputs in symmetric memory, read by a sequence-parallel layer's gather instead of the call's own
// rows: token t of a call is row (token_base + t) % rows_per_rank of rank (token_base + t) / rows_per_rank. x is
// nullptr when the rows are local. The reads are over when the combine has finished: every combine block waits for the
// expert kernel, whose CTAs all wait for the gather first.
struct PeerInputs {
  const __nv_bfloat16* const* x;
  int rows_per_rank, rank, token_base;
};

// Token of block b in a pulling gather over num_tokens tokens: each rank starts at its own rows, so that at any moment
// the ranks read different owners' rows; in token order all ranks would queue on one owner's links.
// Only the order of the blocks changes: every token is still handled by exactly one block.
__device__ __forceinline__ int pull_token(const PeerInputs& peers, int b, int num_tokens) {
  const int shift = (peers.rank * peers.rows_per_rank - peers.token_base) % num_tokens;
  const int t = b + (shift < 0 ? shift + num_tokens : shift);
  return t < num_tokens ? t : t - num_tokens;
}

// Token blocks apply the pre-expert RMSNorm first when its weight is given. Every block works out the expert offsets
// itself (one warp scan over the 32 counts); block 0 also writes the plan
// (offsets, tile list, tile count, rows per expert) for the expert kernel. With kOwnRoutes (small batches), every
// block also derives the route tables from topk_ids: a route's row is the number of earlier routes, in token order, to
// its expert, so the placement is deterministic; and block 0 clears the expert kernel's queue head and tile counters.
// kVT > 1 (large grids): 256 / kVT threads, each doing kVT of the 256 virtual threads the norm's sums run on, as in
// moe_combine; warp w places routes kVT w .. kVT w + kVT - 1. Same sums in the same order for every kVT.
template <bool kOwnRoutes, int kVT = 1>
__global__ void __launch_bounds__(256 / kVT) moe_gather_kernel(
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ norm_weight,  // pre-expert RMSNorm weight, or nullptr: rows are copied as is
    float norm_eps,
    const int* __restrict__ topk_ids,     // kOwnRoutes
    int lo,                               // kOwnRoutes: first local expert
    int nloc,                             // kOwnRoutes: local experts
    const int* __restrict__ lid,          // !kOwnRoutes
    const int* __restrict__ pos,          // !kOwnRoutes
    const int* __restrict__ counts_in,    // !kOwnRoutes
    const int* __restrict__ route_bases,  // !kOwnRoutes: [32][route blocks], see moe_route_tables
    int* __restrict__ zero,               // kOwnRoutes: counters to clear for the expert kernel
    int zero_count,
    uint8_t* __restrict__ xt,
    int* __restrict__ rrow,
    int T,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    const PeerInputs peers) {
  static_assert(kVT == 1 || (!kOwnRoutes && kVT == 2), "virtual threads on the large-grid path only");
  constexpr int kBlock = 256 / kVT;
  device::PDLTriggerSecondary<true>();  // the expert kernel reads nothing of ours before its own wait
  device::PDLWaitPrimary<true>();
  const bool pull = peers.x != nullptr;
  const int b = blockIdx.x;  // blocks >= T zero pad rows
  const int tok = (pull && b < T) ? pull_token(peers, b, T) : b;
  const int tid = threadIdx.x;
  __shared__ int off_s[32];
  __shared__ int cnt_s[32];
  __shared__ int lid_s[kOwnRoutes ? kOwnRoutesMaxTokens * 8 : 1];
  const int* counts = counts_in;
  if constexpr (kOwnRoutes) {
    if (tid < 32) cnt_s[tid] = 0;
    __syncthreads();
    for (int i = tid; i < T * 8; i += 256) {
      const int e = topk_ids[i] - lo;
      const int l = (e >= 0 && e < nloc) ? e : -1;
      lid_s[i] = l;
      if (l >= 0) atomicAdd(&cnt_s[l], 1);
    }
    __syncthreads();
    counts = cnt_s;
    if (blockIdx.x == 0) {
      for (int i = tid; i < zero_count; i += 256)
        zero[i] = 0;
    }
  }
  // first tile row of every expert: an exclusive scan of the experts' padded row counts
  if (tid < 32) {
    const int c = counts[tid];
    const int full = c >> 8, r = c & 255;
    const int rows = full * 256 + rem_tile(r);
    int v = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (tid >= o) v += a2;
    }
    off_s[tid] = v - rows;
    if (blockIdx.x == 0) plan_warp(counts, tiles, ntiles, tid);
  }
  if (tok >= T) {
    __syncthreads();
    // pad-row zero fill: block (T + e*PARTS + part) zeroes part of expert e's pad rows
    const int idx = tok - T, e = idx / kPadFillParts, part = idx % kPadFillParts;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    // the remainder tile's pad rows [r, width); tile layout: 64 stage blocks of width * 128 B
    const int n = rem_tile(r);
    const int r0 = off_s[e] + 256 * full;
    for (int lr = r + part; lr < n; lr += kPadFillParts) {
      for (int i = tid; i < 64 * 8; i += kBlock) {
        const int stg = i >> 3, ch = i & 7;
        *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
            make_uint4(0, 0, 0, 0);
      }
    }
    return;
  }
  // virtual thread vt handles elements [16 vt, 16 vt + 16): stage vt / 4, chunks 2 (vt % 4), 2 (vt % 4) + 1
  const int lane = tid & 31, warp = tid >> 5;
  int vt[kVT];
  uint32_t outw[kVT][8];
  auto load_row = [&](const __nv_bfloat16* row) {
#pragma unroll
    for (int v = 0; v < kVT; ++v) {
      const uint4* src = reinterpret_cast<const uint4*>(row + vt[v] * 16);
      const uint4 v0 = src[0], v1 = src[1];
      outw[v][0] = v0.x;
      outw[v][1] = v0.y;
      outw[v][2] = v0.z;
      outw[v][3] = v0.w;
      outw[v][4] = v1.x;
      outw[v][5] = v1.y;
      outw[v][6] = v1.z;
      outw[v][7] = v1.w;
    }
  };
#pragma unroll
  for (int v = 0; v < kVT; ++v)
    vt[v] = 32 * (kVT * warp + v) + lane;
  if (!pull) load_row(p + (size_t)tok * 4096);
  // warp w places routes kVT w + kk of the token: their local experts (or -1)
  int l[kVT];
#pragma unroll
  for (int kk = 0; kk < kVT; ++kk) {
    if constexpr (kOwnRoutes) {
      l[kk] = lid_s[tok * 8 + kVT * warp + kk];
    } else {
      l[kk] = lid[tok * 8 + kVT * warp + kk];
    }
  }
  if (pull) {
    // the row is read from its owner only if one of its routes is to this rank's experts
    bool mine = false;
#pragma unroll
    for (int kk = 0; kk < kVT; ++kk)
      mine |= l[kk] >= 0;
    if (!__syncthreads_or(mine)) {
      if (lane == 0) {
#pragma unroll
        for (int kk = 0; kk < kVT; ++kk)
          rrow[tok * 8 + kVT * warp + kk] = -1;
      }
      return;
    }
    const int t = peers.token_base + tok;
    load_row(peers.x[t / peers.rows_per_rank] + (size_t)(t % peers.rows_per_rank) * 4096);
  }
  // the token's routes (row base, tile rows, row in tile), worked out while the row load is in flight
  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  __syncthreads();  // the expert offsets written by warp 0 above are read by every warp below
#pragma unroll
  for (int kk = 0; kk < kVT; ++kk) {
    const int k = kVT * warp + kk;
    int ps = 0;
    if (l[kk] >= 0) {
      if constexpr (kOwnRoutes) {
        for (int j0 = 0; j0 < tok * 8 + k; j0 += 32) {
          const int j = j0 + lane;
          ps += __popc(__ballot_sync(0xffffffffu, j < tok * 8 + k && lid_s[j] == l[kk]));
        }
      } else {
        ps = route_bases[l[kk] * route_blocks(T) + ((tok * 8 + k) >> 8)] + pos[tok * 8 + k];
      }
    }
    if (lane == 0) {
      if (l[kk] < 0) {
        rrow[tok * 8 + k] = -1;
        mn[k] = 0;
      } else {
        const int c = counts[l[kk]];
        const int full = c >> 8, r = c & 255;
        const int tl = ps >> 8;
        const int row0 = off_s[l[kk]] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : rem_tile(r);
        rrow[tok * 8 + k] = row0 + lr;
        mrow[k] = (long long)row0 * 8192 + lr * 128;
        mn[k] = n;
        mlr[k] = lr;
      }
    }
  }
  if (norm_weight != nullptr) {
    // the pre-expert RMSNorm as torch's rms_norm computes it: bf16((x * rsqrt(mean(x^2) + eps)) * w) in FP32
    __shared__ float red[8];
    float f[kVT][16];
    float ss[kVT];
#pragma unroll
    for (int v = 0; v < kVT; ++v) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 fv = __bfloat1622float2(u32_bf162(outw[v][i]));
        f[v][2 * i] = fv.x;
        f[v][2 * i + 1] = fv.y;
      }
      ss[v] = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i)
        ss[v] += f[v][i] * f[v][i];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        ss[v] += __shfl_xor_sync(0xffffffffu, ss[v], o);
      if (lane == 0) red[kVT * warp + v] = ss[v];
    }
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      tot += red[i];
    const float r = rsqrtf(tot * (1.f / 4096.f) + norm_eps);
#pragma unroll
    for (int v = 0; v < kVT; ++v) {
      const uint4* wsrc = reinterpret_cast<const uint4*>(norm_weight + vt[v] * 16);
      const uint4 w0 = wsrc[0], w1 = wsrc[1];
      const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 wv = __bfloat1622float2(u32_bf162(ww[i]));
        outw[v][i] = bf162_u32(__floats2bfloat162_rn((f[v][2 * i] * r) * wv.x, (f[v][2 * i + 1] * r) * wv.y));
      }
    }
  }
  __syncthreads();  // the route rows written by lane 0 of each warp above are read by every thread below
#pragma unroll
  for (int v = 0; v < kVT; ++v) {
    const int stg = vt[v] >> 2, ch0 = 2 * (vt[v] & 3);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int n = mn[k];
      if (n == 0) continue;
      const int lr = mlr[k];
      uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
      const int x = lr & 7;
      *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[v][0], outw[v][1], outw[v][2], outw[v][3]);
      *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) =
          make_uint4(outw[v][4], outw[v][5], outw[v][6], outw[v][7]);
    }
  }
}

// ---- route tables: local expert (or -1) and row position of every (token, k) route ----
// Rows are placed in route order, as on the small-batch path, so which rows share a tile (and so each row's sums) does
// not vary from run to run. moe_route_tables ranks each route among its block's earlier routes to the same expert and
// writes the block's per-expert totals; moe_route_bases turns those into per-block bases and the expert totals; the
// gather adds the base. route_block_counts: [32 experts][blocks of 256 routes].
__global__ void __launch_bounds__(256) moe_route_tables(
    const int* __restrict__ topk_ids,
    int lo,
    int nloc,
    int routes,
    int* __restrict__ lid,
    int* __restrict__ pos,
    int* __restrict__ route_block_counts) {
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();
  __shared__ int warp_cnt[8][32];  // routes per (warp, expert), then the warp's base within the block
  const int i = blockIdx.x * 256 + threadIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  reinterpret_cast<int*>(warp_cnt)[threadIdx.x] = 0;
  __syncthreads();
  int l = -1;
  if (i < routes) {
    const int e = topk_ids[i] - lo;
    if (e >= 0 && e < nloc) l = e;
  }
  const unsigned same = __match_any_sync(0xffffffffu, l);
  const int rank = __popc(same & ((1u << lane) - 1u));  // earlier lanes of this warp routed to the same expert
  if (l >= 0 && rank == 0) warp_cnt[warp][l] = __popc(same);
  __syncthreads();
  if (threadIdx.x < 32) {
    int run = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int c = warp_cnt[w][threadIdx.x];
      warp_cnt[w][threadIdx.x] = run;
      run += c;
    }
    route_block_counts[threadIdx.x * gridDim.x + blockIdx.x] = run;
  }
  __syncthreads();
  if (i < routes) {
    lid[i] = l;
    pos[i] = l >= 0 ? warp_cnt[warp][l] + rank : 0;
  }
}

// ---- per-expert base of each route-table block (exclusive prefix over blocks, in place) and expert totals ----
// One block per expert; each thread scans a contiguous run of route blocks. Block 0 also clears the expert kernel's
// queue head and tile counters (`zero`).
__global__ void __launch_bounds__(256) moe_route_bases(
    int* __restrict__ route_block_counts,
    int blocks,
    int* __restrict__ counts,
    int* __restrict__ zero,
    int zero_count) {
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();
  if (blockIdx.x == 0) {
    for (int i = threadIdx.x; i < zero_count; i += 256)
      zero[i] = 0;
  }
  __shared__ int warp_total[8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int* row = route_block_counts + (size_t)blockIdx.x * blocks;
  const int per = (blocks + 255) / 256, b0 = tid * per;
  int own = 0;
  for (int j = 0; j < per; ++j)
    if (b0 + j < blocks) own += row[b0 + j];
  int v = own;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += a;
  }
  if (lane == 31) warp_total[warp] = v;
  __syncthreads();
  int base = v - own;
  for (int w = 0; w < warp; ++w)
    base += warp_total[w];
  if (tid == 255) counts[blockIdx.x] = base + own;
  for (int j = 0; j < per; ++j) {
    if (b0 + j < blocks) {
      const int c = row[b0 + j];
      row[b0 + j] = base;
      base += c;
    }
  }
}

// ---- combine: the post-expert RMSNorm (weight first) and the top-k weighted sum, one block per token ----
// out[t] = sum over t's local routes, in slot order, of ((y * w) * rsqrt(mean((y * w)^2) + eps)) * route weight, in
// FP32 and in the order of SGLang's fused_post_expert_norm_weighted_sum; a token without local routes gets zeros.
// kGroup routes have their rows in flight together: all 8 for small grids (one round trip), fewer for large ones.
// The sums run as if the block had 256 threads of 16 elements (virtual threads): a thread of a 256 / kVT block does kVT
// of them, the (kVT * warp + v)-th virtual warp's lane, so every kGroup / kVT variant gives the same sums in the same
// order. Calls of kWideMinTokens or more take <1, 2>: more of a token's row in flight per thread, and a smaller block.
// One block per token: grids up to this size fit about one wave of 132-SM parts, where keeping all routes in flight
// pays; larger grids favour more rows in flight per SM. Measured on H100.
constexpr int kCombineAllRoutesMaxTokens = 128;
template <int kGroup, int kVT = 1>
__global__ void __launch_bounds__(256 / kVT) moe_combine(
    const __nv_bfloat16* __restrict__ y,
    const int* __restrict__ rrow,
    const float* __restrict__ topw,
    const __nv_bfloat16* __restrict__ norm_weight,
    float eps,
    __nv_bfloat16* __restrict__ out) {
  static_assert(kVT == 1 || kVT == 2, "virtual threads per thread");
  device::PDLTriggerSecondary<true>();
  const int tok = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __shared__ float red[kGroup][8];
  // the gather wrote rrow = -1 for routes to other ranks' experts. The rows and top-k weights are read before
  // PDLWaitPrimary (the expert kernel lets this kernel launch only after the gather has finished), through L2 so that
  // no stale L1 line from an earlier layer is used: one load per warp, lanes 0-7 the rows and 8-15 the weights.
  const int j = lane & 15;
  const int rv = __ldcg(j < 8 ? rrow + tok * 8 + j : reinterpret_cast<const int*>(topw) + tok * 8 + j - 8);
  // the local routes in slot order: their slots are the set bits of `local`; each route's row and weight are read
  // from lanes k and 8 + k when used
  unsigned local = __ballot_sync(0xffffffffu, lane < 8 && rv >= 0);
  const int nl = __popc(local);
  int base[kVT];  // first element of each of this thread's virtual threads
  // the norm weight stays packed (its BF16 to FP32 conversion is exact where it is used)
  uint32_t gw[kVT][8];
  float acc[kVT][16];
#pragma unroll
  for (int v = 0; v < kVT; ++v) {
    base[v] = (32 * (kVT * warp + v) + lane) * 16;
    const uint4* gsrc = reinterpret_cast<const uint4*>(norm_weight + base[v]);
    const uint4 g0 = gsrc[0], g1 = gsrc[1];
    gw[v][0] = g0.x;
    gw[v][1] = g0.y;
    gw[v][2] = g0.z;
    gw[v][3] = g0.w;
    gw[v][4] = g1.x;
    gw[v][5] = g1.y;
    gw[v][6] = g1.z;
    gw[v][7] = g1.w;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      acc[v][i] = 0.f;
  }
  device::PDLWaitPrimary<true>();  // y is the expert kernel's output
  for (int k0 = 0; k0 < nl; k0 += kGroup) {
    float x[kGroup][kVT][16];
    float ss[kGroup][kVT];
    float wt[kGroup];
#pragma unroll
    for (int u = 0; u < kGroup; ++u) {
      if (k0 + u < nl) {  // warp-uniform
        const int k = __ffs(local) - 1;
        local &= local - 1;
        const int row = __shfl_sync(0xffffffffu, rv, k);
        wt[u] = __int_as_float(__shfl_sync(0xffffffffu, rv, 8 + k));
#pragma unroll
        for (int v = 0; v < kVT; ++v) {
          const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)row * 4096 + base[v]);
          const uint4 v0 = src[0], v1 = src[1];
          const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
          const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(h0[i]), q = __bfloat1622float2(h1[i]);
            const float2 ga = __bfloat1622float2(u32_bf162(gw[v][i])), gb = __bfloat1622float2(u32_bf162(gw[v][4 + i]));
            x[u][v][2 * i] = f.x * ga.x;
            x[u][v][2 * i + 1] = f.y * ga.y;
            x[u][v][8 + 2 * i] = q.x * gb.x;
            x[u][v][8 + 2 * i + 1] = q.y * gb.y;
          }
          ss[u][v] = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i)
            ss[u][v] += x[u][v][i] * x[u][v][i];
        }
      } else {
#pragma unroll
        for (int v = 0; v < kVT; ++v) {
          ss[u][v] = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i)
            x[u][v][i] = 0.f;
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kGroup; ++u) {
#pragma unroll
      for (int v = 0; v < kVT; ++v) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
          ss[u][v] += __shfl_xor_sync(0xffffffffu, ss[u][v], o);
      }
    }
    if (k0) __syncthreads();  // the previous group's red[] has been read
    if (lane == 0) {
#pragma unroll
      for (int u = 0; u < kGroup; ++u) {
#pragma unroll
        for (int v = 0; v < kVT; ++v)
          red[u][kVT * warp + v] = ss[u][v];
      }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kGroup; ++u) {
      if (k0 + u < nl) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w)
          tot += red[u][w];
        const float rs = rsqrtf(tot * (1.f / 4096.f) + eps);
#pragma unroll
        for (int v = 0; v < kVT; ++v) {
#pragma unroll
          for (int i = 0; i < 16; ++i)
            acc[v][i] += x[u][v][i] * rs * wt[u];
        }
      }
    }
  }
#pragma unroll
  for (int v = 0; v < kVT; ++v) {
    uint4 o0, o1;
    __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      b0[i] = __floats2bfloat162_rn(acc[v][2 * i], acc[v][2 * i + 1]);
      b1[i] = __floats2bfloat162_rn(acc[v][8 + 2 * i], acc[v][8 + 2 * i + 1]);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + base[v]);
    dst[0] = o0;
    dst[1] = o1;
  }
}

}  // namespace muse_fp4_moe

namespace {

constexpr int kSmemBytes = muse_fp4_moe::kMaxSmemPerBlock;
// Pad rows per expert, a safe bound: rem_tile pads a remainder by less than 64 rows.
constexpr int kMaxPaddedRowsPerExpert = 256;

// The full tiles of all experts hold at most T x 8 / 256 tiles' worth of routes, plus one remainder tile per expert.
inline int64_t max_tiles(int64_t T) {
  return T * 8 / 256 + 32;
}
inline int64_t max_rows(int64_t T) {
  return T * 8 + 32 * kMaxPaddedRowsPerExpert;
}

// int32 workspace of one call: tiles [max_tiles, 4] (16-byte aligned) | counts [32] | zeroed each call: queue head,
// done [max_tiles] | lid, pos, rrow [T * 8] | ntiles (one word, padded to 4) | route block bases [32, route_blocks]
inline int64_t int_words(int64_t T) {
  return 4 * max_tiles(T) + 33 + max_tiles(T) + 3 * T * 8 + 4 + 32 * muse_fp4_moe::route_blocks(static_cast<int>(T));
}

void set_smem_attribute() {
  static const bool done = [] {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(
        muse_fp4_moe::moe_fused_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    return true;
  }();
  (void)done;
}

muse_fp4_moe::Args gemm_args(
    const void* w,
    const void* x,
    const int* tiles,
    const int* ntiles,
    const float* gscale,
    void* out,
    int n_tiles,
    int* counter) {
  muse_fp4_moe::Args a{};
  a.wrep = static_cast<const uint8_t*>(w);
  a.xt = static_cast<const uint8_t*>(x);
  a.tiles = reinterpret_cast<const int4*>(tiles);
  a.ntiles = ntiles;
  a.gscale = gscale;
  a.out = static_cast<uint8_t*>(out);
  a.NT = n_tiles;
  a.counter = counter;
  a.mul16 = 16u;
  a.mul64 = 64u;
  return a;
}

}  // namespace

/// \brief int32 workspace of a call with `num_tokens` tokens, in words.
inline int64_t muse_fp4_moe_sm90_int_workspace_words(int64_t num_tokens) {
  return int_words(num_tokens);
}

/// \brief bf16 workspace of a call with `num_tokens` tokens, in elements: the gathered activations (which GEMM2's
///        output then overwrites) and GEMM1's output, max_rows(num_tokens) x 4096 each.
inline int64_t muse_fp4_moe_sm90_act_workspace_elems(int64_t num_tokens) {
  return 2 * max_rows(num_tokens) * 4096;
}

/// \brief CTAs of the expert kernel that fit on one SM (at least 1 is needed; the kernel launches one per SM).
inline int64_t muse_fp4_moe_sm90_ctas_per_sm() {
  set_smem_attribute();
  int n = 0;
  host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &n, muse_fp4_moe::moe_fused_persistent, muse_fp4_moe::kThreads, kSmemBytes));
  return n;
}

/// \brief Routed experts with the post-expert RMSNorm and the top-k weighted sum.
/// \param x            [T, 4096] bf16 expert input (after the pre-expert norm), 16-byte aligned rows
/// \param topk_ids     [T, 8] int32 global expert ids
/// \param topk_weights [T, 8] fp32 route weights
/// \param w13          [E, 64, 64, 4608] uint8 packed gate/up weights of the local experts
/// \param w2           [E, 32, 64, 4608] uint8 packed down weights
/// \param w13_scale    [E] fp32 per-expert global scale of w13 (BF16 values)
/// \param w2_scale     [E] fp32 per-expert global scale of w2 (BF16 values)
/// \param norm_weight  [4096] bf16 effective post-expert norm weight
/// \param pre_norm_weight  [4096] bf16 pre-expert RMSNorm weight applied to x first, or an empty tensor (x is
///                         already normalized)
/// \param ints, acts   workspaces (muse_fp4_moe_sm90_int_workspace_words, muse_fp4_moe_sm90_act_workspace_elems)
/// \param out          [T, 4096] bf16 output
/// \param pre_norm_eps  epsilon of the pre-expert RMSNorm
/// \param peer_x, rows_per_rank, rank, token_base
///                     sequence-parallel inputs in symmetric memory, or an empty peer_x: [world] int64 addresses of
///                     every rank's [rows_per_rank, 4096] bf16 input rows, read instead of x (only the rows of tokens
///                     routed to this rank's experts). Token t of the call is global token token_base + t; rank is
///                     this rank's index in peer_x.
void muse_fp4_moe_sm90(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w13_scale,
    tvm::ffi::TensorView w2_scale,
    tvm::ffi::TensorView norm_weight,
    tvm::ffi::TensorView pre_norm_weight,
    tvm::ffi::TensorView ints,
    tvm::ffi::TensorView acts,
    tvm::ffi::TensorView out,
    int64_t local_expert_offset,
    double eps,
    int64_t num_ctas,
    double pre_norm_eps,
    tvm::ffi::TensorView peer_x,
    int64_t rows_per_rank,
    int64_t rank,
    int64_t token_base) {
  using namespace host;

  SymbolicSize T{"num_tokens"};
  SymbolicSize E{"num_local_experts"};
  SymbolicSize W{"world"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  const bool pull = peer_x.numel() > 0;
  if (pull) {
    TensorMatcher({W}).with_dtype<int64_t>().with_device(device_).verify(peer_x);
  } else {
    TensorMatcher({T, 4096}).with_dtype<bf16_t>().with_device(device_).verify(x);
  }
  TensorMatcher({T, 8}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
  TensorMatcher({T, 8}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
  TensorMatcher({T, 4096}).with_dtype<bf16_t>().with_device(device_).verify(out);
  TensorMatcher({E, 64, 64, 4608}).with_dtype<uint8_t>().with_device(device_).verify(w13);
  TensorMatcher({E, 32, 64, 4608}).with_dtype<uint8_t>().with_device(device_).verify(w2);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(w13_scale);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(w2_scale);
  TensorMatcher({4096}).with_dtype<bf16_t>().with_device(device_).verify(norm_weight);

  const int64_t num_tokens = T.unwrap();
  const int64_t nloc = E.unwrap();
  // arbitrary bound above the wrapper's 16,384-token calls; the int32 route and row indices hold well beyond it
  RuntimeCheck(num_tokens >= 1 && num_tokens <= 65536, "num_tokens must be in [1, 65536], got ", num_tokens);
  RuntimeCheck(nloc >= 1 && nloc <= 32, "1..32 local experts, got ", nloc);
  RuntimeCheck(ints.numel() >= int_words(num_tokens), "int workspace too small");
  RuntimeCheck(acts.numel() >= 2 * max_rows(num_tokens) * 4096, "activation workspace too small");
  RuntimeCheck(
      (pull || ((uintptr_t)x.data_ptr() & 15) == 0) && ((uintptr_t)ints.data_ptr() & 15) == 0 &&
          ((uintptr_t)norm_weight.data_ptr() & 15) == 0 && ((uintptr_t)acts.data_ptr() & 15) == 0,
      "x, norm_weight and the workspaces must be 16-byte aligned");
  if (pull) {
    const int64_t world = W.unwrap();
    RuntimeCheck(
        rows_per_rank >= 1 && rank >= 0 && rank < world && token_base >= 0 &&
            token_base + num_tokens <= world * rows_per_rank && world * rows_per_rank <= (int64_t{1} << 30),
        "peer rows out of range: rank ",
        rank,
        " of ",
        world,
        ", ",
        rows_per_rank,
        " rows per rank, tokens [",
        token_base,
        ", ",
        token_base + num_tokens,
        ")");
  }
  RuntimeCheck(
      pre_norm_weight.numel() == 0 ||
          (pre_norm_weight.numel() == 4096 && host::is_type<bf16_t>(pre_norm_weight.dtype()) &&
           ((uintptr_t)pre_norm_weight.data_ptr() & 15) == 0),
      "pre_norm_weight must be empty or a 16-byte aligned [4096] bf16 tensor");
  RuntimeCheck(num_ctas >= 1, "num_ctas must be positive");

  const int Tn = static_cast<int>(num_tokens);
  const int64_t mt = max_tiles(num_tokens);
  int* tiles = static_cast<int*>(ints.data_ptr());
  int* counts = tiles + 4 * mt;
  int* queue = counts + 32;
  int* done = queue + 1;
  int* lid = done + mt;
  int* pos = lid + num_tokens * 8;
  int* rrow = pos + num_tokens * 8;
  int* ntiles = rrow + num_tokens * 8;
  int* route_block_counts = ntiles + 4;
  __nv_bfloat16* xt = static_cast<__nv_bfloat16*>(acts.data_ptr());
  __nv_bfloat16* inter = xt + max_rows(num_tokens) * 4096;
  // GEMM2 writes a token tile's rows only after every GEMM1 item of that tile has finished reading them (the done
  // counters), so its output reuses the gathered rows.
  __nv_bfloat16* y = xt;

  const DLDevice device = device_.unwrap();
  const auto* x_ptr = static_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* pre_norm_ptr =
      pre_norm_weight.numel() ? static_cast<const __nv_bfloat16*>(pre_norm_weight.data_ptr()) : nullptr;
  const float pre_eps = static_cast<float>(pre_norm_eps);
  const auto* ids_ptr = static_cast<const int*>(topk_ids.data_ptr());
  const int lo = static_cast<int>(local_expert_offset);
  muse_fp4_moe::PeerInputs peers{};
  if (pull) {
    peers.x = static_cast<const __nv_bfloat16* const*>(peer_x.data_ptr());
    peers.rows_per_rank = static_cast<int>(rows_per_rank);
    peers.rank = static_cast<int>(rank);
    peers.token_base = static_cast<int>(token_base);
  }
  const dim3 gather_grid((unsigned)(Tn + 32 * muse_fp4_moe::kPadFillParts));
  const bool wide = num_tokens >= muse_fp4_moe::kWideMinTokens;
  if (num_tokens <= muse_fp4_moe::kOwnRoutesMaxTokens) {
    LaunchKernel gather(gather_grid, dim3(256), device);
    gather.enable_pdl(true);
    // the gather builds the route tables and clears the expert kernel's queue head and tile counters itself
    gather(
        muse_fp4_moe::moe_gather_kernel<true>,
        x_ptr,
        pre_norm_ptr,
        pre_eps,
        ids_ptr,
        lo,
        static_cast<int>(nloc),
        static_cast<const int*>(lid),
        static_cast<const int*>(nullptr),
        static_cast<const int*>(nullptr),
        static_cast<const int*>(nullptr),
        queue,
        static_cast<int>(1 + mt),
        reinterpret_cast<uint8_t*>(xt),
        rrow,
        Tn,
        reinterpret_cast<int4*>(tiles),
        ntiles,
        peers);
  } else {
    const int blocks = muse_fp4_moe::route_blocks(Tn);
    LaunchKernel(dim3((unsigned)blocks), dim3(256), device)
        .enable_pdl(true)(
            muse_fp4_moe::moe_route_tables, ids_ptr, lo, static_cast<int>(nloc), Tn * 8, lid, pos, route_block_counts);
    LaunchKernel(dim3(32), dim3(256), device)
        .enable_pdl(true)(
            muse_fp4_moe::moe_route_bases, route_block_counts, blocks, counts, queue, static_cast<int>(1 + mt));
    LaunchKernel gather(gather_grid, dim3(wide ? 128 : 256), device);
    gather.enable_pdl(true);
    gather(
        wide ? muse_fp4_moe::moe_gather_kernel<false, 2> : muse_fp4_moe::moe_gather_kernel<false, 1>,
        x_ptr,
        pre_norm_ptr,
        pre_eps,
        ids_ptr,
        lo,
        static_cast<int>(nloc),
        static_cast<const int*>(lid),
        static_cast<const int*>(pos),
        static_cast<const int*>(counts),
        static_cast<const int*>(route_block_counts),
        static_cast<int*>(nullptr),
        0,
        reinterpret_cast<uint8_t*>(xt),
        rrow,
        Tn,
        reinterpret_cast<int4*>(tiles),
        ntiles,
        peers);
  }

  muse_fp4_moe::FusedArgs fa{};
  fa.g1 =
      gemm_args(w13.data_ptr(), xt, tiles, ntiles, static_cast<const float*>(w13_scale.data_ptr()), inter, 64, queue);
  fa.g2 = gemm_args(w2.data_ptr(), inter, tiles, ntiles, static_cast<const float*>(w2_scale.data_ptr()), y, 32, queue);
  fa.done = done;
  set_smem_attribute();
  LaunchKernel launch(dim3((unsigned)num_ctas), dim3(muse_fp4_moe::kThreads), device, kSmemBytes);
  launch.enable_pdl(true);
  launch(muse_fp4_moe::moe_fused_persistent, fa);
  const bool small = Tn <= muse_fp4_moe::kCombineAllRoutesMaxTokens;
  LaunchKernel(dim3((unsigned)Tn), dim3(wide ? 128 : 256), device)
      .enable_pdl(true)(
          small  ? muse_fp4_moe::moe_combine<8>
          : wide ? muse_fp4_moe::moe_combine<1, 2>
                 : muse_fp4_moe::moe_combine<2>,
          static_cast<const __nv_bfloat16*>(y),
          static_cast<const int*>(rrow),
          static_cast<const float*>(topk_weights.data_ptr()),
          static_cast<const __nv_bfloat16*>(norm_weight.data_ptr()),
          static_cast<float>(eps),
          static_cast<__nv_bfloat16*>(out.data_ptr()));
}

}  // namespace sglang
