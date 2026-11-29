#pragma once

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

namespace muse_nvfp4_moe_large {

constexpr int HD = 4096;
constexpr int NLOC = 32;
constexpr int TOPK = 8;
constexpr int TM = 128;
constexpr int NCW = 2;
constexpr int NTH = (NCW + 1) * 128;
constexpr int PRODUCER_THREAD0 = NCW * 128;
constexpr int PRODUCER_REGS = 40, CONSUMER_REGS = 232;
constexpr int PIECE = 9216;
constexpr int STAGE_BYTES = 4 * PIECE;
constexpr int XCHUNK_ELEMS = TM * 128;
constexpr int XCHUNK_BYTES = XCHUNK_ELEMS * 2;
constexpr int TILE_ELEMS = TM * HD;
constexpr int NWS = 3;
constexpr int NXS = 3;
constexpr int META_WORDS = 72;
constexpr float TWO62 = 4.611686018427388e18f;
constexpr int SMEM_TABLES = 1024;
constexpr size_t SMEM_BYTES = (size_t)SMEM_TABLES + (size_t)NWS * STAGE_BYTES + (size_t)NXS * XCHUNK_BYTES;
static_assert(SMEM_BYTES <= 227 * 1024, "shared memory");

struct GemmParams {
  const unsigned char* w;
  const float* gs;
  const __nv_bfloat16* xin;
  __nv_bfloat16* out;
  const int* row_route;
  const int* meta;
  uint32_t zero;
  const int* tile_ready;  // Stage C: x tiles filled by a concurrent remote gather; producer waits for TM / 8 groups
  int snake;  // 1: full tiles first, then partial tiles largest first, dealt to CTAs in snake order
};

struct Tables {
  uint64_t bars[4 * 4];
  int cnt[NLOC], tb[NLOC], nt[NLOC], ib[NLOC + 1];
  int fb[NLOC + 1], pe[NLOC], np, snake;  // snake order: full-item prefix, partial experts by size, their count
};
static_assert(sizeof(Tables) <= SMEM_TABLES, "tables");
constexpr int BWF = 0, BWE = 4, BXF = 8, BXE = 12;

extern __shared__ __align__(128) unsigned char lsmem[];

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(smem_u32(p)));
  return v;
}
__device__ __forceinline__ uint2 lds64(const void* p) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(smem_u32(p)));
  return v;
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void afrag(uint32_t q, uint32_t sw, int js, uint32_t k16, uint32_t (&a)[4]) {
  uint32_t r0, r1, r2, r3;
  dq4(q, r0, r1, r2, r3);
  const uint32_t sb = (uint32_t)(js & 1) * 2u;
  const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16 + 0x5C005C00u;
  a[0] = bmul2l(r0, sgp); a[1] = bmul2h(r1, sgp);
  a[2] = bmul2l(r2, sgp); a[3] = bmul2h(r3, sgp);
}

template <int NT8> struct LMMA;
template <> struct LMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[4][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
        "}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
        :
        "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
        "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[4][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
        "}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
        :
        "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct LMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
        "}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
        :
        "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
        "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
        "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
        "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
        "}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
        :
        "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
        "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct LMMA<12> {
  static __device__ __forceinline__ void mma0(float (&d)[12][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
        "}, {%48, %49, %50, %51}, %52, 0, 1, 1, 0;\n"
        :
        "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
        "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
        "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
        "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]),
        "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]),
        "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[12][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
        "}, {%48, %49, %50, %51}, %52, 1, 1, 1, 0;\n"
        :
        "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
        "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
        "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
        "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct LMMA<16> {
  static __device__ __forceinline__ void mma0(float (&d)[16][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
        "}, {%64, %65, %66, %67}, %68, 0, 1, 1, 0;\n"
        :
        "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
        "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
        "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
        "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]),
        "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]),
        "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3]),
        "=f"(d[12][0]), "=f"(d[12][1]), "=f"(d[12][2]), "=f"(d[12][3]), "=f"(d[13][0]), "=f"(d[13][1]), "=f"(d[13][2]), "=f"(d[13][3]),
        "=f"(d[14][0]), "=f"(d[14][1]), "=f"(d[14][2]), "=f"(d[14][3]), "=f"(d[15][0]), "=f"(d[15][1]), "=f"(d[15][2]), "=f"(d[15][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[16][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
        "}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n"
        :
        "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
        "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
        "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
        "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
        "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]),
        "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};

struct Item { int e, u, tile, n; };
// Round r of this CTA. Items write disjoint output tiles, so the order changes timing only, never results.
__device__ __forceinline__ bool item_at(const Tables& S, int r, int& e, int& u, int& tile, int& n) {
  const int G = gridDim.x, b = blockIdx.x;
  if (!S.snake) {
    const int i = r * G + b;
    if (i >= S.ib[NLOC]) return false;
    int lo = 0;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1)
      if (lo + s < NLOC && S.ib[lo + s] <= i) lo += s;
    e = lo;
    const int l = i - S.ib[e], te = S.nt[e];
    u = l / te;
    const int tt = l - u * te;
    tile = S.tb[e] + tt;
    n = min(TM, S.cnt[e] - tt * TM);
    return true;
  }
  const int i = r * G + ((r & 1) ? G - 1 - b : b), full = S.fb[NLOC];
  if (i < full) {
    int lo = 0;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1)
      if (lo + s < NLOC && S.fb[lo + s] <= i) lo += s;
    e = lo;
    const int l = i - S.fb[e], ft = S.cnt[e] / TM;
    u = l / ft;
    tile = S.tb[e] + (l - u * ft);
    n = TM;
    return true;
  }
  const int q = i - full, units = (S.ib[NLOC] - full) / max(S.np, 1);
  if (S.np == 0 || q >= S.np * units) return false;
  const int k = q / units;
  e = S.pe[k];
  u = q - k * units;
  const int tt = S.nt[e] - 1;
  tile = S.tb[e] + tt;
  n = S.cnt[e] - tt * TM;
  return true;
}
__device__ __forceinline__ int n8_of(int n) { return ((n + 31) >> 5) << 2; }

struct Feed {
  const unsigned char* wsrc;
  const __nv_bfloat16* xsrc;
  uint32_t wn, xn, xbytes;
  int wi, wst, ws, xi, xst, xs, xtile;
};
template <int UNITS>
__device__ __forceinline__ void feed_w(const GemmParams& p, Tables& S, unsigned char* wring, Feed& f) {
  if (f.wsrc == nullptr) return;
  if (f.wn >= NWS) mbar_wait(S.bars + BWE + f.ws, ((f.wn / NWS) & 1) ^ 1);
  bulk_g2s(wring + f.ws * STAGE_BYTES, f.wsrc + (size_t)f.wst * STAGE_BYTES, STAGE_BYTES, S.bars + BWF + f.ws);
  ++f.wn;
  if (++f.ws == NWS) f.ws = 0;
  if (++f.wst == 16) {
    int e, u, tile, n;
    f.wst = 0;
    ++f.wi;
    f.wsrc = item_at(S, f.wi, e, u, tile, n) ? p.w + (size_t)(e * UNITS + u) * 16 * STAGE_BYTES : nullptr;
  }
}
__device__ __forceinline__ void feed_x_item(const GemmParams& p, const Tables& S, Feed& f) {
  int e, u, tile, n;
  if (item_at(S, f.xi, e, u, tile, n)) {
    f.xsrc = p.xin + (size_t)tile * TILE_ELEMS;
    f.xbytes = (uint32_t)n8_of(n) * 2048u;
    f.xtile = tile;
  } else {
    f.xsrc = nullptr;
  }
}
__device__ __forceinline__ void wait_tile_ready(const int* ready, int tile) {
  int v;
  do {
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(ready + tile) : "memory");
    if (v >= TM / 8) break;
    __nanosleep(64);
  } while (true);
  // The tile was written through the generic proxy by another kernel; the bulk copy reads through the async proxy.
  asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
__device__ __forceinline__ void feed_x(const GemmParams& p, Tables& S, unsigned char* xring, Feed& f) {
  if (f.xsrc == nullptr) return;
  if (p.tile_ready != nullptr && f.xst == 0) wait_tile_ready(p.tile_ready, f.xtile);
  if (f.xn >= NXS) mbar_wait(S.bars + BXE + f.xs, ((f.xn / NXS) & 1) ^ 1);
  bulk_g2s(xring + f.xs * XCHUNK_BYTES, f.xsrc + (size_t)f.xst * XCHUNK_ELEMS, f.xbytes, S.bars + BXF + f.xs);
  ++f.xn;
  if (++f.xs == NXS) f.xs = 0;
  if (++f.xst == 32) {
    f.xst = 0;
    ++f.xi;
    feed_x_item(p, S, f);
  }
}

__device__ __forceinline__ float silu_mul(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t movm_t(uint32_t a) {
  uint32_t d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
  return d;
}

template <int NT8, bool PB, int UNITS>
__device__ __forceinline__ void item_body(const GemmParams& p, Tables& S, unsigned char* wring, unsigned char* xring,
                                          int e, int u, int tile, int n, uint32_t& wn, uint32_t& xn) {
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wg = warp >> 2, wp = warp & 3;
  const uint32_t k16c = 16u + p.zero;
  constexpr int GS = 1;
  float acc[2][NT8][4];
  constexpr int NB = 2;
  uint32_t af[NB][GS][2][4];
  int prev_x = -1, b = 0;
  const int code_off = (wp * 32 + lane) * 16, sc_off = 8192 + (wp * 32 + lane) * 8;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = wn % NWS;
    mbar_wait(S.bars + BWF + ws, (wn / NWS) & 1);
    const unsigned char* w0 = wring + ws * STAGE_BYTES + (2 * wg) * PIECE;
    const unsigned char* w1 = w0 + PIECE;
    const uint2 sc0 = lds64(w0 + sc_off), sc1 = lds64(w1 + sc_off);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int xs = xn % NXS;
      mbar_wait(S.bars + BXF + xs, (xn / NXS) & 1);
      const uint64_t xd = wg_desc(smem_u32(xring + xs * XCHUNK_BYTES), 128, 2048);
#pragma unroll
      for (int l2 = 0; l2 < 2; ++l2) {
        const int lg = 2 * h + l2;
        const uint4 c0 = lds128(w0 + lg * 2048 + code_off), c1 = lds128(w1 + lg * 2048 + code_off);
        if (lg == 3) {
          __syncwarp();
          if (lane == 0) mbar_arrive(S.bars + BWE + ws);
        }
#pragma unroll
        for (int j0 = 0; j0 < 4; j0 += GS) {
#pragma unroll
          for (int jj = 0; jj < GS; ++jj) {
            const int js = j0 + jj;
            uint32_t q0 = js == 0 ? c0.x : js == 1 ? c0.y : js == 2 ? c0.z : c0.w;
            uint32_t q1 = js == 0 ? c1.x : js == 1 ? c1.y : js == 2 ? c1.z : c1.w;
            uint32_t s0 = js < 2 ? sc0.x : sc0.y, s1 = js < 2 ? sc1.x : sc1.y;
            asm volatile("" : "+r"(q0), "+r"(q1), "+r"(s0), "+r"(s1));
            afrag(q0, s0, js, k16c, af[b][jj][0]);
            afrag(q1, s1, js, k16c, af[b][jj][1]);
          }
          wg_fence();
#pragma unroll
          for (int jj = 0; jj < GS; ++jj) {
            const uint64_t xk = xd + (uint64_t)((l2 * 4 + j0 + jj) * 16);
            if (FIRST && h == 0 && l2 == 0 && j0 == 0 && jj == 0) {
              LMMA<NT8>::mma0(acc[0], af[b][0][0][0], af[b][0][0][1], af[b][0][0][2], af[b][0][0][3], xk);
              LMMA<NT8>::mma0(acc[1], af[b][0][1][0], af[b][0][1][1], af[b][0][1][2], af[b][0][1][3], xk);
            } else {
              LMMA<NT8>::mma(acc[0], af[b][jj][0][0], af[b][jj][0][1], af[b][jj][0][2], af[b][jj][0][3], xk);
              LMMA<NT8>::mma(acc[1], af[b][jj][1][0], af[b][jj][1][1], af[b][jj][1][2], af[b][jj][1][3], xk);
            }
          }
          wg_commit();
          wg_wait<NB - 1>();
          if (l2 == 0 && j0 == (NB - 2) * GS && prev_x >= 0) {
            if (lane == 0) mbar_arrive(S.bars + BXE + prev_x);
            prev_x = -1;
          }
          b = b + 1 == NB ? 0 : b + 1;
        }
      }
      prev_x = xs;
      ++xn;
    }
    ++wn;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = 1; st < 16; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive(S.bars + BXE + prev_x);

  const int g = lane >> 2, t = lane & 3;
  if (!PB) {
    const float gsg = p.gs[2 * e] * TWO62, gsu = p.gs[2 * e + 1] * TWO62;
#pragma unroll
    for (int rg = 0; rg < 2; ++rg) {
      const int cb = (u * 16 + (2 * wg + rg) * 4 + wp) * 8;
      __nv_bfloat16* ob = p.out + (size_t)tile * TILE_ELEMS + (size_t)(cb >> 7) * XCHUNK_ELEMS + ((cb & 127) >> 3) * 64;
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const uint32_t m = movm_t(pack_bf16(silu_mul(acc[rg][nt][0] * gsg, acc[rg][nt][2] * gsu),
                                            silu_mul(acc[rg][nt][1] * gsg, acc[rg][nt][3] * gsu)));
        if (nt * 8 + g < n) *reinterpret_cast<uint32_t*>(ob + nt * 1024 + g * 8 + 2 * t) = m;
      }
    }
  } else {
    const float gsc = p.gs[e] * TWO62;
    const int* rr = p.row_route + (size_t)tile * TM;
    int route[NT8];
#pragma unroll
    for (int nt = 0; nt < NT8; ++nt) route[nt] = nt * 8 + g < n ? __ldg(rr + nt * 8 + g) : 0;
#pragma unroll
    for (int nt = 0; nt < NT8; ++nt)
#pragma unroll
      for (int rg = 0; rg < 2; ++rg) {
        const int nb = (u * 16 + (2 * wg + rg) * 4 + wp) * 16;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t m = movm_t(pack_bf16(acc[rg][nt][2 * h] * gsc, acc[rg][nt][2 * h + 1] * gsc));
          if (nt * 8 + g < n) *reinterpret_cast<uint32_t*>(p.out + (size_t)route[nt] * HD + nb + 8 * h + 2 * t) = m;
        }
      }
  }
}

template <int UNITS>
__device__ __forceinline__ void produce(const GemmParams& p, Tables& S, unsigned char* wring, unsigned char* xring,
                                        bool weights) {
  Feed f;
  f.wn = f.xn = 0;
  f.wi = f.xi = 0;
  f.wst = f.ws = f.xst = f.xs = 0;
  f.xbytes = 0;
  int e, u, tile, n;
  if (weights) {
    f.wsrc = item_at(S, f.wi, e, u, tile, n) ? p.w + (size_t)(e * UNITS + u) * 16 * STAGE_BYTES : nullptr;
    while (f.wsrc != nullptr) feed_w<UNITS>(p, S, wring, f);
  } else {
    feed_x_item(p, S, f);
    while (f.xsrc != nullptr) feed_x(p, S, xring, f);
  }
}

template <bool PB>
__global__ void __launch_bounds__(NTH, 1) moe_large_gemm(const __grid_constant__ GemmParams p) {
  constexpr int UNITS = PB ? HD / 256 : 2 * HD / 256;
  Tables& S = *reinterpret_cast<Tables*>(lsmem);
  unsigned char* wring = lsmem + SMEM_TABLES;
  unsigned char* xring = wring + NWS * STAGE_BYTES;
  const int tid = threadIdx.x;
  if (tid < 32) {
    const int c = p.meta[tid], te = (c + TM - 1) / TM;
    S.cnt[tid] = c;
    S.tb[tid] = p.meta[NLOC + tid];
    S.nt[tid] = te;
    int incl = te * UNITS;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (tid >= d) incl += v;
    }
    S.ib[tid + 1] = incl;
    if (tid == 0) S.ib[0] = 0;
    const int ft = c / TM, rem = c - ft * TM;
    int fincl = ft * UNITS;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, fincl, d);
      if (tid >= d) fincl += v;
    }
    S.fb[tid + 1] = fincl;
    if (tid == 0) S.fb[0] = 0;
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int rj = __shfl_sync(0xffffffffu, rem, j);
      rank += (rj > rem) || (rj == rem && j < tid);
    }
    if (rem > 0) S.pe[rank] = tid;
    const int np = __popc(__ballot_sync(0xffffffffu, rem > 0));
    if (tid == 0) {
      S.np = np;
      S.snake = p.snake;
    }
  } else if (tid == 32) {
    for (int k = 0; k < 4; ++k) {
      mbar_init(S.bars + BWF + k, 1);
      mbar_init(S.bars + BWE + k, NCW * 4);
      mbar_init(S.bars + BXF + k, 1);
      mbar_init(S.bars + BXE + k, NCW * 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid >= PRODUCER_THREAD0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PRODUCER_REGS));
    if (tid == PRODUCER_THREAD0 || tid == PRODUCER_THREAD0 + 32)
      produce<UNITS>(p, S, wring, xring, tid == PRODUCER_THREAD0);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(CONSUMER_REGS));
  uint32_t wn = 0, xn = 0;
#pragma unroll 1
  for (int r = 0;; ++r) {
    int e, u, tile, n;
    if (!item_at(S, r, e, u, tile, n)) break;
    switch (n8_of(n)) {
      case 4: item_body<4, PB, UNITS>(p, S, wring, xring, e, u, tile, n, wn, xn); break;
      case 8: item_body<8, PB, UNITS>(p, S, wring, xring, e, u, tile, n, wn, xn); break;
      case 12: item_body<12, PB, UNITS>(p, S, wring, xring, e, u, tile, n, wn, xn); break;
      default: item_body<16, PB, UNITS>(p, S, wring, xring, e, u, tile, n, wn, xn); break;
    }
  }
}


constexpr int ROUTE_THREADS = 1024;
__global__ void __launch_bounds__(ROUTE_THREADS) moe_large_route(const int* __restrict__ ids, int routes, int lo,
                                                                 int* __restrict__ row_route, int* __restrict__ slot_local,
                                                                 int* __restrict__ meta, int* __restrict__ tile_ready,
                                                                 int tile_slots) {
  __shared__ int cnt[NLOC], fill[NLOC], tb[NLOC], te[NLOC];
  const int tid = threadIdx.x;
  if (tile_ready != nullptr)
    for (int t = tid; t < tile_slots; t += ROUTE_THREADS) tile_ready[t] = 0;
  if (tid < NLOC) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  const int r4 = routes >> 2;
  constexpr int UNR = 4;
#pragma unroll 1
  for (int b = 0; b < r4; b += ROUTE_THREADS * UNR) {
    int4 v[UNR];
#pragma unroll
    for (int k = 0; k < UNR; ++k) {
      const int i4 = b + k * ROUTE_THREADS + tid;
      v[k] = i4 < r4 ? __ldg(reinterpret_cast<const int4*>(ids) + i4) : make_int4(-1, -1, -1, -1);
    }
#pragma unroll
    for (int k = 0; k < UNR; ++k) {
      const int i4 = b + k * ROUTE_THREADS + tid;
      if (i4 < r4) {
        int l[4] = {v[k].x - lo, v[k].y - lo, v[k].z - lo, v[k].w - lo};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          l[c] = (l[c] >= 0 && l[c] < NLOC) ? l[c] : -1;
          if (l[c] >= 0) atomicAdd(&cnt[l[c]], 1);
        }
        reinterpret_cast<int4*>(slot_local)[i4] = make_int4(l[0], l[1], l[2], l[3]);
      }
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int c = cnt[tid], t = (c + TM - 1) / TM;
    int incl = t;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (tid >= d) incl += v;
    }
    tb[tid] = incl - t;
    te[tid] = t;
    meta[tid] = c;
    meta[NLOC + tid] = incl - t;
    if (tid == 31) meta[2 * NLOC] = incl;
  }
  __syncthreads();
#pragma unroll 1
  for (int b = 0; b < r4; b += ROUTE_THREADS * UNR) {
    int4 v[UNR];
#pragma unroll
    for (int k = 0; k < UNR; ++k) {
      const int i4 = b + k * ROUTE_THREADS + tid;
      v[k] = i4 < r4 ? reinterpret_cast<const int4*>(slot_local)[i4] : make_int4(-1, -1, -1, -1);
    }
#pragma unroll
    for (int k = 0; k < UNR; ++k) {
      const int i = (b + k * ROUTE_THREADS + tid) * 4;
      const int l[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
      for (int c = 0; c < 4; ++c)
        if (l[c] >= 0) row_route[tb[l[c]] * TM + atomicAdd(&fill[l[c]], 1)] = i + c;
    }
  }
  for (int e = 0; e < NLOC; ++e)
    for (int r = cnt[e] + tid; r < te[e] * TM; r += ROUTE_THREADS) row_route[tb[e] * TM + r] = -1;
}

constexpr int GATHER_THREADS = 256;
constexpr int GATHER_ROW_WORDS = HD / 2 + 4;
constexpr size_t GATHER_SMEM = (size_t)8 * GATHER_ROW_WORDS * 4;
template <bool REMOTE>
__global__ void __launch_bounds__(GATHER_THREADS) moe_large_gather_t(const __nv_bfloat16* __restrict__ x,
                                                                     const int64_t* __restrict__ peers, int shard_rows,
                                                                     const int* __restrict__ row_route,
                                                                     const int* __restrict__ meta,
                                                                     __nv_bfloat16* __restrict__ xt,
                                                                     int* __restrict__ tile_ready) {
  uint32_t* rows_s = reinterpret_cast<uint32_t*>(lsmem);
  __shared__ int tok[8];
  // Stage C: let the GEMM launch now on the other SMs; it waits per tile instead of for this whole kernel.
  if (tile_ready != nullptr) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int groups = meta[2 * NLOC] * (TM / 8), tid = threadIdx.x;
#pragma unroll 1
  for (int grp = blockIdx.x; grp < groups; grp += gridDim.x) {
    if (tid < 8) {
      const int route = row_route[grp * 8 + tid];
      tok[tid] = route >= 0 ? route >> 3 : -1;
    }
    __syncthreads();
    constexpr int LD = 8 * (HD / 8) / GATHER_THREADS;
    uint4 v[LD];
#pragma unroll
    for (int k = 0; k < LD; ++k) {
      const int c = tid + k * GATHER_THREADS, rr = c / (HD / 8), t = tok[rr];
      if constexpr (REMOTE) {
        // Peer shards are written by other GPUs before a cross-GPU barrier: bypass L1 (ld.global.cg).
        const int owner = t >= 0 ? t / shard_rows : 0;
        const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(peers[owner]) + (size_t)(t - owner * shard_rows) * HD;
        v[k] = t >= 0 ? __ldcg(reinterpret_cast<const uint4*>(row) + (c % (HD / 8))) : make_uint4(0u, 0u, 0u, 0u);
      } else {
        v[k] = t >= 0 ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * HD) + (c % (HD / 8))) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int k = 0; k < LD; ++k) {
      const int c = tid + k * GATHER_THREADS, rr = c / (HD / 8);
      *reinterpret_cast<uint4*>(rows_s + rr * GATHER_ROW_WORDS + (c % (HD / 8)) * 4) = v[k];
    }
    __syncthreads();
    __nv_bfloat16* dst = xt + (size_t)(grp / (TM / 8)) * TILE_ELEMS + (size_t)(grp % (TM / 8)) * 1024;
#pragma unroll 4
    for (int k = 0; k < LD; ++k) {
      const int idx = tid + k * GATHER_THREADS, rr = idx & 7, cm = idx >> 3, st = cm >> 5, G = cm & 31;
      const uint32_t* sr = rows_s + rr * GATHER_ROW_WORDS + st * 128 + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
      const uint4 o = make_uint4(sr[0], sr[32], sr[64], sr[96]);
      *reinterpret_cast<uint4*>(dst + (size_t)(st * 2 + (G >> 4)) * XCHUNK_ELEMS + (G & 15) * 64 + rr * 8) = o;
    }
    if (tile_ready != nullptr) __threadfence();  // every thread's tile stores, before the count is published
    __syncthreads();
    if (tile_ready != nullptr && tid == 0) atomicAdd(tile_ready + grp / (TM / 8), 1);
  }
}

static bool g_smem_attributes_set = false;

constexpr int64_t kW13BytesPerExpert = 32LL * 16 * STAGE_BYTES;
constexpr int64_t kW2BytesPerExpert = 16LL * 16 * STAGE_BYTES;

}

inline void muse_nvfp4_moe_large_run(
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView gs13,
    tvm::ffi::TensorView gs2,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView row_route,
    tvm::ffi::TensorView slot_local,
    tvm::ffi::TensorView meta,
    tvm::ffi::TensorView xt,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView y,
    int64_t local_start,
    tvm::ffi::TensorView peers,
    int64_t shard_rows,
    tvm::ffi::TensorView tile_ready,
    int64_t overlap_sms,
    int64_t snake) {
  using namespace host;
  using namespace muse_nvfp4_moe_large;

  SymbolicSize M{"num_tokens"}, R{"tile_rows"}, RT{"routes"}, W13{"w13_bytes"}, W2{"w2_bytes"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({M, HD}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(x);
  TensorMatcher({M, TOPK}).with_dtype<int32_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(topk_ids);
  TensorMatcher({NLOC, 2}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(gs13);
  TensorMatcher({NLOC}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(gs2);
  TensorMatcher({W13}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(w13);
  TensorMatcher({W2}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(w2);
  TensorMatcher({R}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(row_route);
  TensorMatcher({RT}).with_dtype<int32_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(slot_local);
  TensorMatcher({META_WORDS}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(meta);
  TensorMatcher({R, HD}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(xt).verify(inter);
  TensorMatcher({RT, HD}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(y);

  const int64_t num_tokens = M.unwrap(), rows = R.unwrap(), routes = RT.unwrap();
  CHECK_HOST(num_tokens >= 1 && num_tokens * TOPK < (1LL << 30)) << "num_tokens out of range: " << num_tokens;
  CHECK_HOST(routes == num_tokens * TOPK) << "slot_local / y must hold M * 8 routes";
  CHECK_HOST(rows % TM == 0 && rows >= routes + NLOC * (TM - 1)) << "tile scratch too small: " << rows << " rows";
  // A replica set holds fewer experts than NLOC; callers route only to the slots it holds.
  CHECK_HOST(W13.unwrap() > 0 && W13.unwrap() % kW13BytesPerExpert == 0 && W13.unwrap() <= NLOC * kW13BytesPerExpert &&
             W2.unwrap() / kW2BytesPerExpert == W13.unwrap() / kW13BytesPerExpert && W2.unwrap() % kW2BytesPerExpert == 0)
      << "w13 / w2 are not the WGS layout of up to 32 experts";
  CHECK_HOST(local_start >= 0 && local_start % NLOC == 0) << "local_start must be a multiple of 32";

  const DLDevice dev = device.unwrap();
  // peers: empty = gather from x; else int64 [world] device pointers to each rank's [shard_rows, HD] shard.
  const int64_t* peers_ptr = peers.numel() == 0 ? nullptr : static_cast<const int64_t*>(peers.data_ptr());
  CHECK_HOST(peers_ptr == nullptr || (peers.dtype().code == kDLInt && peers.dtype().bits == 64 && shard_rows > 0 &&
                                      peers.numel() * shard_rows >= num_tokens))
      << "remote gather needs int64 peer pointers covering every token";
  // Stage C (remote gather only): gather on overlap_sms SMs while GEMM 1 runs on the rest, per-tile ready counters.
  const bool overlap = peers_ptr != nullptr && overlap_sms > 0 && tile_ready.numel() * TM >= rows;
  int* ready = overlap ? static_cast<int*>(tile_ready.data_ptr()) : nullptr;
  int* rr = static_cast<int*>(row_route.data_ptr());
  int* mt = static_cast<int*>(meta.data_ptr());
  int* sl = static_cast<int*>(slot_local.data_ptr());
  auto* xtp = static_cast<__nv_bfloat16*>(xt.data_ptr());
  auto* ip = static_cast<__nv_bfloat16*>(inter.data_ptr());
  const uint32_t sms = runtime::get_sm_count(dev.device_id);

  LaunchKernel(1, ROUTE_THREADS, dev)(moe_large_route, static_cast<const int*>(topk_ids.data_ptr()),
                                      static_cast<int>(routes), static_cast<int>(local_start), rr, sl, mt, ready,
                                      static_cast<int>(rows / TM));
  if (!g_smem_attributes_set) {
    CHECK_CUDA(cudaFuncSetAttribute(moe_large_gather_t<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GATHER_SMEM));
    CHECK_CUDA(cudaFuncSetAttribute(moe_large_gather_t<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GATHER_SMEM));
    CHECK_CUDA(cudaFuncSetAttribute(moe_large_gemm<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES));
    CHECK_CUDA(cudaFuncSetAttribute(moe_large_gemm<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES));
    g_smem_attributes_set = true;
  }
  if (peers_ptr != nullptr) {
    const uint32_t gather_grid = overlap ? static_cast<uint32_t>(overlap_sms) : sms * 3;
    LaunchKernel(gather_grid, GATHER_THREADS, dev, GATHER_SMEM)(moe_large_gather_t<true>, static_cast<const __nv_bfloat16*>(nullptr),
                                               peers_ptr, shard_rows, static_cast<const int*>(rr), static_cast<const int*>(mt), xtp,
                                               ready);
  } else {
    LaunchKernel(sms * 3, GATHER_THREADS, dev, GATHER_SMEM)(moe_large_gather_t<false>, static_cast<const __nv_bfloat16*>(x.data_ptr()),
                                               static_cast<const int64_t*>(nullptr), 0, static_cast<const int*>(rr),
                                               static_cast<const int*>(mt), xtp, static_cast<int*>(nullptr));
  }
  GemmParams pa;
  pa.w = static_cast<const unsigned char*>(w13.data_ptr());
  pa.gs = static_cast<const float*>(gs13.data_ptr());
  pa.xin = xtp;
  pa.out = ip;
  pa.row_route = rr;
  pa.meta = mt;
  pa.zero = 0;
  pa.tile_ready = ready;
  pa.snake = static_cast<int>(snake != 0);
  const uint32_t gemm1_grid = overlap ? sms - static_cast<uint32_t>(overlap_sms) : sms;
  LaunchKernel(gemm1_grid, NTH, dev, SMEM_BYTES).enable_pdl(overlap)(moe_large_gemm<false>, pa);
  GemmParams pb = pa;
  pb.tile_ready = nullptr;
  pb.w = static_cast<const unsigned char*>(w2.data_ptr());
  pb.gs = static_cast<const float*>(gs2.data_ptr());
  pb.xin = ip;
  pb.out = static_cast<__nv_bfloat16*>(y.data_ptr());
  LaunchKernel(sms, NTH, dev, SMEM_BYTES)(moe_large_gemm<true>, pb);
}

}
