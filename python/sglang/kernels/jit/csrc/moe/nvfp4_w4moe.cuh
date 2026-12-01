// Routed NVFP4 experts on Hopper: GEMM1 + SwiGLU, then GEMM2 and the post-expert norm's per-route sum
// of squares, in one persistent launch over an atomic item queue of (expert, token tile, 128 weight rows).
// One weight bank serves every token count, from 8 rows up.
//
// Derived from adrian's Muse Spark open kernels (Apache-2.0).
//
// Each CTA runs weight and token producer threads, consumer warpgroups (64 weight rows each, FP32 accumulators)
// and two helper warps that finish a tile's epilogue beside the next item's MMAs. NVFP4 codes are repacked
// losslessly (see ops/moe/nvfp4_w4moe.py) and decoded in registers into wgmma A operands.
//
// SGL_W4MOE_NARROW picks one of two builds over the same bank. 0: two warpgroups and token tiles up to 288 rows.
// 1: four warpgroups and tiles up to 48 rows, for few routes per expert: wgmma issue, not memory, paces two
// warpgroups there, but re-reading an expert's weights per tile loses past about 512 tokens (measured on H200).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sglang {
namespace nvfp4_w4moe {

SGL_DEVICE uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SGL_DEVICE void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
SGL_DEVICE void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
// Orders this thread's generic shared-memory accesses before its later async-proxy ones (TMA / bulk copies, wgmma).
SGL_DEVICE void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

SGL_DEVICE bool mbar_try(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.b32 %0, 1, 0, P1;\n}\n"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok != 0;
}
SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) { while (!mbar_try(bar, parity)) {} }

#ifndef SGL_W4MOE_NARROW
#define SGL_W4MOE_NARROW 0
#endif

namespace w4moe {
constexpr bool NARROW = SGL_W4MOE_NARROW != 0;
constexpr int NC = NARROW ? 4 : 2;       // consumer warpgroups
constexpr int NTHREADS = 128 * (NC + 1);
constexpr int TILE_ROWS = NARROW ? 48 : 256;
constexpr int K_DIM = 4096, BK = 64, KB = K_DIM / BK, CHUNK = 2304, PAIR = 2 * CHUNK, LDO = 4096;
constexpr int G = 2, WSLOT = G * PAIR;   // G k blocks of one pair
constexpr int WSTRIDE = NC / 2 * WSLOT;  // a weight slot: NC / 2 adjacent pairs
// An item of weight pair w runs its k blocks from rot_kb(w) on, wrapping (both producers; the consumers follow the
// rings): a token tile's readers start in 2 groups instead of all on the first slot. That spreads the
// start-of-launch requests, while each group's readers still share their token copies under the weight stream
// (8 groups shared too little).
SGL_DEVICE int rot_kb(int w, int cnt) { return cnt > 128 ? (w & 1) * 32 : 0; }
static_assert(KB == 64, "rot_kb: 2 offsets of 32 k blocks");
constexpr int WS = 5, XS = 3;            // weight slots (10 k blocks), token slots
constexpr int XSLOT = 256 * BK * 2;      // 32 KB: 256 / N k blocks of an N-token tile
constexpr int XESLOT = NARROW ? 0 : 32 * BK * 2;  // 4 KB: a 256+r tile's extra rows
constexpr int XSTRIDE = XSLOT + XESLOT;  // 36 KB a token slot: the tile, extra rows at +XSLOT (N = 144: 2 k blocks)
constexpr int BP1 = 64, BP2 = 32;         // weight pairs of GEMM1 / GEMM2 in the bank
constexpr int NP1 = BP1 * 2 / NC, NP2 = BP2 * 2 / NC;   // items per token tile
constexpr int STAGE = NARROW ? 8192 : 32768;   // staging tile per consumer warpgroup: gate + up (2 x 256 x 64 B) / y 256 x 128 B
constexpr int SMEM_X = 0;
constexpr int SMEM_XE = SMEM_X + XSLOT;
constexpr int SMEM_STAGE = SMEM_X + XS * XSTRIDE;
constexpr int SMEM_W = SMEM_STAGE + NC * STAGE;
constexpr int SMEM_META = SMEM_W + WS * WSTRIDE;
constexpr int SMEM_BAR = SMEM_META + WS * 16;
constexpr int SMEM_LAYOUT = SMEM_BAR + 2 * (WS + XS) * 8;
constexpr int SMEM_GS = SMEM_LAYOUT + 6 * 34 * 4;     // the experts' global scales: g13 [32], then g2 [32]
constexpr int SMEM_HELP = SMEM_GS + 2 * 32 * 4;       // NC x int4 helper meta, NC full + NC empty barriers
constexpr int SMEM_IQ = SMEM_HELP + NC * 32;          // item queue: 4 x int4, 4 full + 4 empty barriers
constexpr int SMEM_TOTAL = SMEM_IQ + 4 * 16 + 8 * 8 + 1024;
static_assert(SMEM_TOTAL <= 232448, "shared memory");
static_assert(SMEM_HELP % 16 == 0 && SMEM_META % 16 == 0 && SMEM_BAR % 8 == 0 && SMEM_STAGE % 1024 == 0, "alignment");

// One arrive per (converged) warp from its elect.sync leader: no lane predicate for ptxas to see, no extra register.
SGL_DEVICE void mbar_arrive_warp(uint64_t* bar) {
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}"
               :: "r"(smem_u32(bar)) : "memory");
}
// The same 16 bytes stored by each warp's leader (every warp of the group stores the same value).
SGL_DEVICE void sts128_warp(void* dst, int4 v) {
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\n@p st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n}"
               :: "r"(smem_u32(dst)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
SGL_DEVICE uint64_t l2_policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
SGL_DEVICE uint64_t l2_policy_evict_normal() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
SGL_DEVICE uint64_t l2_policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
SGL_DEVICE void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
      :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
SGL_DEVICE void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
SGL_DEVICE void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
SGL_DEVICE void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> SGL_DEVICE void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// Shared-memory matrix descriptor (128B swizzle, 1024 B stride between 8-row groups), as two words:
// the low word carries the start address (>> 4, 14 bits: never carries for a < 228 KB address).
SGL_DEVICE uint32_t desc_lo(uint32_t saddr) { return ((saddr & 0x3FFFF) >> 4) | (1u << 16); }
constexpr uint32_t DESC_HI = (1024 >> 4) | (1u << 30);

SGL_DEVICE uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
SGL_DEVICE uint2 lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr));
  return v;
}


SGL_DEVICE void wgmma_n8(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %10, 0;\nmov.b64 d, {%8, %9};\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3"
    "}, {%4, %5, %6, %7}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n16(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %14, 0;\nmov.b64 d, {%12, %13};\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7"
    "}, {%8, %9, %10, %11}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n32(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %22, 0;\nmov.b64 d, {%20, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15"
    "}, {%16, %17, %18, %19}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n48(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %30, 0;\nmov.b64 d, {%28, %29};\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23"
    "}, {%24, %25, %26, %27}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n64(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %38, 0;\nmov.b64 d, {%36, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
    "%24, %25, %26, %27, %28, %29, %30, %31"
    "}, {%32, %33, %34, %35}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
      "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n72(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %42, 0;\nmov.b64 d, {%40, %41};\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
    "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35"
    "}, {%36, %37, %38, %39}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n96(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %54, 0;\nmov.b64 d, {%52, %53};\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
    "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
    "%36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
    "}, {%48, %49, %50, %51}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
      "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n128(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %70, 0;\nmov.b64 d, {%68, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
    "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
    "%36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, "
    "%60, %61, %62, %63"
    "}, {%64, %65, %66, %67}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
      "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
      "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
      "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n144(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %78, 0;\nmov.b64 d, {%76, %77};\n"
    "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
    "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
    "%36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, "
    "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71"
    "}, {%72, %73, %74, %75}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
      "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
      "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
      "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]),
      "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n160(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %86, 0;\nmov.b64 d, {%84, %85};\n"
    "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
    "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
    "%36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, "
    "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, "
    "%72, %73, %74, %75, %76, %77, %78, %79"
    "}, {%80, %81, %82, %83}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
      "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
      "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
      "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]),
      "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]),
      "+f"(d[78]), "+f"(d[79])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n176(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %94, 0;\nmov.b64 d, {%92, %93};\n"
    "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
    "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
    "%36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, "
    "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, "
    "%72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, "
    "%84, %85, %86, %87"
    "}, {%88, %89, %90, %91}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
      "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
      "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
      "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]),
      "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]),
      "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
      "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n192(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %102, 0;\nmov.b64 d, {%100, %101};\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
    "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
    "%36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, "
    "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, "
    "%72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, "
    "%84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
    "}, {%96, %97, %98, %99}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
      "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
      "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
      "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]),
      "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]),
      "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
      "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
      "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n224(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %118, 0;\nmov.b64 d, {%116, %117};\n"
    "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
    "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
    "%36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, "
    "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, "
    "%72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, "
    "%84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, "
    "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, "
    "%108, %109, %110, %111"
    "}, {%112, %113, %114, %115}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
      "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
      "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
      "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]),
      "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]),
      "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
      "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
      "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
      "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]),
      "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]),
      "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

SGL_DEVICE void wgmma_n256(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 d;\nsetp.ne.b32 p, %134, 0;\nmov.b64 d, {%132, %133};\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
    "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
    "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
    "%36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, "
    "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, "
    "%72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, "
    "%84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, "
    "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, "
    "%108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, "
    "%120, %121, %122, %123, %124, %125, %126, %127"
    "}, {%128, %129, %130, %131}, d, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
      "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
      "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
      "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]),
      "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]),
      "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
      "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),
      "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
      "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]),
      "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]),
      "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]),
      "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
      "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]),
      "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}

template <int N> SGL_DEVICE void wgmma_n(float* acc, const uint32_t* a, uint32_t lo) {
  if constexpr (N == 8) wgmma_n8(acc, a, lo, DESC_HI);
  if constexpr (N == 16) wgmma_n16(acc, a, lo, DESC_HI);
  if constexpr (N == 32) wgmma_n32(acc, a, lo, DESC_HI);
  if constexpr (N == 64) wgmma_n64(acc, a, lo, DESC_HI);
  if constexpr (N == 128) wgmma_n128(acc, a, lo, DESC_HI);
  if constexpr (N == 48) wgmma_n48(acc, a, lo, DESC_HI);
  if constexpr (N == 96) wgmma_n96(acc, a, lo, DESC_HI);
  if constexpr (N == 72) wgmma_n72(acc, a, lo, DESC_HI);
  if constexpr (N == 144) wgmma_n144(acc, a, lo, DESC_HI);
  if constexpr (N == 160) wgmma_n160(acc, a, lo, DESC_HI);
  if constexpr (N == 176) wgmma_n176(acc, a, lo, DESC_HI);
  if constexpr (N == 224) wgmma_n224(acc, a, lo, DESC_HI);
  if constexpr (N == 192) wgmma_n192(acc, a, lo, DESC_HI);
  if constexpr (N == 256) wgmma_n256(acc, a, lo, DESC_HI);
}

// Shifts as mul.lo (ptxas: IMAD.SHL, which issues beside the LOP3s).
SGL_DEVICE uint32_t mul_lo(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.lo.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// The four BF16x2 A registers of one k16 step from its code word (pack_weights stores F^-1 T): each half holds the
// code's sign at bit 15 and its 3 magnitude bits at bits 6-8, i.e. exactly code * 2^-126.
SGL_DEVICE void decode_word(uint32_t q, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = q & M;
  a[1] = mul_lo(q, 8u) & M;
  a[2] = (mul_lo(q, 2u) ^ mul_lo(q, 64u)) & M;
  a[3] = (mul_lo(q, 4u) ^ (q >> 3)) & M;
}
// x * {h, h}, h = half H of s (ptxas folds the half into the HMUL2 operand selector).
template <int H> SGL_DEVICE uint32_t bmul2_bc(uint32_t x, uint32_t s) {
  uint32_t r;
  if constexpr (H == 0)
    asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {l, l};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(x), "r"(s));
  else
    asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {h, h};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(x), "r"(s));
  return r;
}
// One k16 step: rows r (registers 0, 2) and r + 8 (1, 3) times their group scales (half H of s0 / s8).
template <int H> SGL_DEVICE void decode_step(uint32_t q, uint32_t s0, uint32_t s8, uint32_t (&A)[4]) {
  uint32_t t[4];
  decode_word(q, t);
  A[0] = bmul2_bc<H>(t[0], s0); A[1] = bmul2_bc<H>(t[1], s8); A[2] = bmul2_bc<H>(t[2], s0); A[3] = bmul2_bc<H>(t[3], s8);
}

// Four E4M3 block scales (bytes 0..3 of w) -> {bytes 0, 1} and {bytes 2, 3} as BF16x2 of scale * 2^118, the values
// decode_step multiplies by. E4M3 -> f16 is exact (every E4M3 value, subnormals included, is an f16 normal with at most
// 3 mantissa bits), so f16 >> 3 is that value's BF16 pattern times 2^-112 (exponent bias 15 vs 127, mantissa bits
// aligned; the upper half's 3 dropped bits are zero, so nothing crosses halves) and + 230 in each exponent field makes
// it scale * 2^118. prepare() stores every scale non-negative and zeroes the codes of zero-scale blocks (pack_weights),
// so the constant also being added to a zero scale multiplies only zero codes.
SGL_DEVICE void scales_bf16(uint32_t w, uint32_t& lo, uint32_t& hi) {
  uint32_t a, b;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}"
      : "=r"(a), "=r"(b) : "r"(w));
  lo = (a >> 3) + 0x73007300u;
  hi = (b >> 3) + 0x73007300u;
}
// The BF16x2 scale registers of one k block from its 8 scale bytes (row r: groups 0..3, then row r + 8: groups 0..3):
// x = row r groups 0, 1; y = row r groups 2, 3; z, w = the same for row r + 8.
SGL_DEVICE uint4 scales_kb(uint2 s8) {
  uint4 sc;
  scales_bf16(s8.x, sc.x, sc.y);
  scales_bf16(s8.y, sc.z, sc.w);
  return sc;
}

// chunk: shared address of this warpgroup's 2304-byte chunk. Codes: thread tid's 4 words at tid * 16 (word s = k16
// step s). Scales at 2048 + (warp * 8 + quad) * 8: the E4M3 bytes for row r (groups 0..3) then row r + 8 (groups 0..3).
// LAST: this is the slot's last k block; the cross-proxy fence goes right after its loads, where the warp waits for the
// loaded values anyway (the fence's MEMBAR then costs no extra stall), before the slot's release.
template <bool LAST = false>
SGL_DEVICE void decode_kb(uint32_t chunk, int tid, uint32_t (&A)[4][4]) {
  const int warp = tid >> 5, quad = (tid & 31) >> 2;
  const uint4 q = lds128(chunk + tid * 16);
  const uint2 s8 = lds64(chunk + 2048 + (warp * 8 + quad) * 8);
  if constexpr (LAST) fence_proxy_async();
  const uint4 sc = scales_kb(s8);
  decode_step<0>(q.x, sc.x, sc.z, A[0]);
  decode_step<1>(q.y, sc.x, sc.z, A[1]);
  decode_step<0>(q.z, sc.y, sc.w, A[2]);
  decode_step<1>(q.w, sc.y, sc.w, A[3]);
}

template <int N>
SGL_DEVICE void issue_kb(float* acc, const uint32_t (&A)[4][4], uint32_t xs) {
  const uint32_t d0 = desc_lo(xs);
  wg_fence();
#pragma unroll
  for (int s = 0; s < 4; ++s) wgmma_n<N>(acc, A[s], d0 + 2 * s);
  wg_commit();
}

template <int N>
SGL_DEVICE void issue_kb_x(float* acc, float* acc2, const uint32_t (&A)[4][4], uint32_t xs, uint32_t xe) {
  const uint32_t d0 = desc_lo(xs), d1 = desc_lo(xe);
  wg_fence();
#pragma unroll
  for (int s = 0; s < 4; ++s) { wgmma_n<N>(acc, A[s], d0 + 2 * s); wgmma_n<32>(acc2, A[s], d1 + 2 * s); }
  wg_commit();
}

struct Rings {
  uint8_t* x; uint8_t* xe; uint8_t* w; uint64_t* fx; uint64_t* ex; uint64_t* fw; uint64_t* ew; int4* meta;
};
struct Pos { int ws; uint32_t wph; int xs; uint32_t xph; };

SGL_DEVICE void next_w(Pos& p) { if (++p.ws == WS) { p.ws = 0; p.wph ^= 1; } }
SGL_DEVICE void next_x(Pos& p) { if (++p.xs == XS) { p.xs = 0; p.xph ^= 1; } }

// Token width N; M k blocks per token slot (M = 256 / N, 1 for N = 192). On entry p.ws is the item's first weight
// slot (already waited by the caller), on exit the next item's first slot. A weight slot is released right after
// its last k block is decoded. EXTRA: a 256+r tile (M = 1), whose extra rows' n32 wgmma share each decoded A (acc2).
template <int N, int M, bool EXTRA>
SGL_DEVICE void mainloop_t(float* acc, float* acc2, const Rings& R, Pos& p, int c, int tid) {
  uint32_t A[2][4][4];
  const uint32_t wbase = smem_u32(R.w) + c * CHUNK, xbase = smem_u32(R.x), xebase = smem_u32(R.xe);
  decode_kb(wbase + p.ws * WSLOT, tid, A[0]);
  int prev_x = -1;
#pragma unroll 1
  for (int kb = 0; kb < KB; kb += 2) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int k = kb + h;
      if (k % M == 0) mbar_wait(&R.fx[p.xs], p.xph);
      if constexpr (EXTRA) issue_kb_x<N>(acc, acc2, A[h], xbase + p.xs * XSTRIDE, xebase + p.xs * XSTRIDE);
      else issue_kb<N>(acc, A[h], xbase + p.xs * XSTRIDE + (k % M) * (N * 128));
      wg_wait<1>();
      if (prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
      prev_x = -1;
      if (k % M == M - 1) { prev_x = p.xs; next_x(p); }
      const int kn = k + 1;
      if (kn < KB) {
        const int gi = kn % G;
        if (gi == 0) mbar_wait(&R.fw[p.ws], p.wph);
        if (gi == G - 1) decode_kb<true>(wbase + p.ws * WSLOT + gi * PAIR, tid, A[h ^ 1]);
        else decode_kb(wbase + p.ws * WSLOT + gi * PAIR, tid, A[h ^ 1]);
        if (gi == G - 1) {
          __syncwarp();
          mbar_arrive_warp(&R.ew[p.ws]);
          next_w(p);
        }
      }
    }
  }
  wg_wait<0>();
  if (prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
}
// N <= 64 items (M = 8 / 4 k blocks per token slot): one loop iteration per token slot, its M k blocks unrolled. The
// code words and scales of 4 k blocks (2 weight slots) load in one batch as soon as both slots are full; both slots
// are then fenced and released at once and every decode reads registers (a load per k block would queue behind the
// tensor core's shared-memory reads of the group in flight, and the next wgmma.fence would wait for it). Sequence per
// k block: issue k, wait<1>, release the token slot whose last k block was k - 1, then (k + 1 < KB) load the next
// batch if k + 1 starts one, decode k + 1.
struct KbCodes { uint4 q, sc; };
// A value ptxas cannot share with other code: the batch's per-thread offsets are computed here, not reused from the
// wide loops' address math (shared, they change the wide loops' code).
SGL_DEVICE uint32_t opaque(uint32_t x) { asm volatile("mov.b32 %0, %0;" : "+r"(x)); return x; }
SGL_DEVICE void decode_codes(const KbCodes& c, uint32_t (&A)[4][4]) {
  decode_step<0>(c.q.x, c.sc.x, c.sc.z, A[0]);
  decode_step<1>(c.q.y, c.sc.x, c.sc.z, A[1]);
  decode_step<0>(c.q.z, c.sc.y, c.sc.w, A[2]);
  decode_step<1>(c.q.w, c.sc.y, c.sc.w, A[3]);
}
// Consumer warpgroup c's tile within a weight slot.
SGL_DEVICE uint32_t w_tile(int c) { return NARROW ? (c >> 1) * WSLOT + (c & 1) * CHUNK : c * CHUNK; }
// The 4 k blocks of weight slots p.ws and the next (the first already waited when `waited`), then both released.
SGL_DEVICE void load_batch4(const Rings& R, Pos& p, uint32_t wbase, int tid, KbCodes (&bt)[4], bool waited) {
  // codes: thread tid's 4 words at tid * 16; scales at 2048 + (warp * 8 + quad) * 8 (decode_kb's layout), converted
  // to BF16x2 here, a batch ahead of their decode
  const uint32_t qo = opaque(tid * 16), so = opaque(2048 + ((tid >> 5) * 8 + ((tid & 31) >> 2)) * 8);
  if (!waited) mbar_wait(&R.fw[p.ws], p.wph);
  const int s0 = p.ws;
  uint32_t ch = wbase + p.ws * WSTRIDE;
  bt[0] = KbCodes{lds128(ch + qo), scales_kb(lds64(ch + so))};
  bt[1] = KbCodes{lds128(ch + PAIR + qo), scales_kb(lds64(ch + PAIR + so))};
  next_w(p);
  mbar_wait(&R.fw[p.ws], p.wph);
  ch = wbase + p.ws * WSTRIDE;
  bt[2] = KbCodes{lds128(ch + qo), scales_kb(lds64(ch + so))};
  bt[3] = KbCodes{lds128(ch + PAIR + qo), scales_kb(lds64(ch + PAIR + so))};
  fence_proxy_async();   // generic reads of both slots, before the async-proxy refills
  __syncwarp();
  mbar_arrive_warp(&R.ew[s0]);
  mbar_arrive_warp(&R.ew[p.ws]);
  next_w(p);
}
// wgmma may read A until its group is done. Two sets let k + 1's decode run while k is in flight; the narrow build's
// 104 registers hold one set, so it waits for k first (two serialize its wgmma, one set with wait<1> gave NaN).
template <int N, int M>
SGL_DEVICE void mainloop_b(float* acc, const Rings& R, Pos& p, int c, int tid) {
  static_assert(G == 2 && M % 4 == 0 && KB % M == 0, "4-k-block batches in slot-unrolled iterations");
  constexpr int ASETS = NARROW ? 1 : 2;
  uint32_t A[ASETS][4][4];
  KbCodes bt[4];
  const uint32_t wbase = smem_u32(R.w) + w_tile(c), xbase = smem_u32(R.x);
  load_batch4(R, p, wbase, tid, bt, true);   // the item's first weight slot was waited by the caller
  decode_codes(bt[0], A[0]);
  int prev_x = -1;
#pragma unroll 1
  for (int kb = 0; kb < KB; kb += M) {
    mbar_wait(&R.fx[p.xs], p.xph);
    const uint32_t xs = xbase + p.xs * XSTRIDE;
#pragma unroll
    for (int j = 0; j < M; ++j) {
      issue_kb<N>(acc, A[j % ASETS], xs + j * (N * 128));
      wg_wait<ASETS - 1>();
      if (j == 0 && prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
      if (j == M - 1) { prev_x = p.xs; next_x(p); }
      if (j < M - 1 || kb + M < KB) {
        if (((j + 1) & 3) == 0) load_batch4(R, p, wbase, tid, bt, false);
        decode_codes(bt[(j + 1) & 3], A[(j + 1) % ASETS]);
      }
    }
  }
  wg_wait<0>();
  if (prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
}
// Wide items up to MB_MAX_N tokens (M = 1 / 2 k blocks per token slot): code words of 4 k blocks per batch, as
// mainloop_b, so no code load queues behind an MMA group's shared-memory reads; token slots turn over inside the
// 4-k-block iteration. Sequence per k block: (k % M == 0: wait its token slot) issue k, wait<1>, release the token slot
// whose last k block was k - 1, then (k + 1 < KB) load the next batch if k + 1 starts one, decode k + 1.
template <int N, int M>
SGL_DEVICE void mainloop_m(float* acc, const Rings& R, Pos& p, int c, int tid) {
  static_assert((M == 1 || M == 2) && KB % 4 == 0, "4-k-block batches over 1- / 2-k-block token slots");
  uint32_t A[2][4][4];
  KbCodes bt[4];
  const uint32_t wbase = smem_u32(R.w) + c * CHUNK, xbase = smem_u32(R.x);
  load_batch4(R, p, wbase, tid, bt, true);   // the item's first slot was waited by the caller
  decode_codes(bt[0], A[0]);
  int prev_x = -1;
#pragma unroll 1
  for (int kb = 0; kb < KB; kb += 4) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j % M == 0) mbar_wait(&R.fx[p.xs], p.xph);
      issue_kb<N>(acc, A[j & 1], xbase + p.xs * XSTRIDE + (j % M) * (N * 128));
      wg_wait<1>();
      if (prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
      prev_x = -1;
      if (j % M == M - 1) { prev_x = p.xs; next_x(p); }
      if (j < 3 || kb + 4 < KB) {
        if (j == 3) load_batch4(R, p, wbase, tid, bt, false);
        decode_codes(bt[(j + 1) & 3], A[(j + 1) & 1]);
      }
    }
  }
  wg_wait<0>();
  if (prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
}
// Wider items (N >= 160: one k block a token slot) measured no faster on mainloop_m: their token-slot waits,
// not code loads, limit them.
constexpr int MB_MAX_N = 144;   // widest item on mainloop_m
template <int N, int M>
SGL_DEVICE void mainloop(float* acc, const Rings& R, Pos& p, int c, int tid) {
  if constexpr (M >= 4) mainloop_b<N, M>(acc, R, p, c, tid);
  else if constexpr (N <= MB_MAX_N) mainloop_m<N, M>(acc, R, p, c, tid);
  else mainloop_t<N, M, false>(acc, nullptr, R, p, c, tid);
}

SGL_DEVICE int n_variant(int rows) {
  return rows <= 8 ? 8 : rows <= 16 ? 16 : rows <= 32 ? 32 : rows <= 48 ? 48 : rows <= 64 ? 64 : rows <= 72 ? 72 : rows <= 96 ? 96 : rows <= 128 ? 128 : rows <= 144 ? 144 : rows <= 160 ? 160 : rows <= 176 ? 176 : rows <= 192 ? 192 : rows <= 224 ? 224 : 256;   // the smallest instantiated width
}
SGL_DEVICE int kb_per_slot(int nv) { return nv <= 32 ? 8 : nv <= 72 ? 4 : nv <= 144 ? 2 : 1; }   // run_item's M

struct Item { int expert, row0, rows, wtile; };

// Remainder folding: r = cnt % 256 <= 128 rows go to the last a = ceil(r / 32) full tiles (if there are a).
SGL_DEVICE int absorbed(int cnt) {
  if constexpr (NARROW) return 0;
  const int q = cnt >> 8, r = cnt & 255, a = (r + 31) >> 5;
  return (r > 0 && r <= 128 && a <= q) ? a : 0;
}
SGL_DEVICE int n_tiles(int cnt) { return absorbed(cnt) ? (cnt >> 8) : (uint32_t)(cnt + TILE_ROWS - 1) / TILE_ROWS; }
SGL_DEVICE void tile_rows(int cnt, int t, int& off, int& rows) {
  const int a = absorbed(cnt);
  if (a == 0) { off = t * TILE_ROWS; rows = min(TILE_ROWS, cnt - off); return; }
  const int q = cnt >> 8, r = cnt & 255, j = t - (q - a);
  off = t * 256 + 32 * max(0, j);
  rows = 256 + (j < 0 ? 0 : (j < a - 1 ? 32 : r - 32 * (a - 1)));
}

// Item i of a phase with NT weight pairs: experts in s_order (token count, descending), each expert's tiles in
// bands of two, every weight pair of a band in turn (the band's tiles share the pair's weights in L2).
template <int NT>
SGL_DEVICE Item decode_item(int i, const int* s_start, const int* s_count, const int* s_prefix, const int* s_order) {
  constexpr int BAND = 2;
  int lo = 0;   // the expert slot: largest lo with s_prefix[lo] <= i (callers pass i < s_prefix[32])
#pragma unroll
  for (int step = 16; step > 0; step >>= 1)
    if (s_prefix[lo + step] <= i) lo += step;
  const int e = s_order[lo];
  const int li = i - s_prefix[lo];
  const int tiles = n_tiles(s_count[e]);
  const int band = li / (BAND * NT);
  const int bi = li - band * BAND * NT;
  const int width = min(BAND, tiles - band * BAND);
  const int wtile = bi / width;
  const int tile = band * BAND + (bi - wtile * width);
  int off, nrows;
  tile_rows(s_count[e], tile, off, nrows);
  return Item{e, s_start[e] + off, nrows, wtile};
}

SGL_DEVICE void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
SGL_DEVICE void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
SGL_DEVICE void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
SGL_DEVICE void tma_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
               :: "l"(map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
SGL_DEVICE void stsm_x1_trans(uint32_t addr, uint32_t r) {   // lanes 0-7 give the row addresses
  asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};" :: "r"(addr), "r"(r) : "memory");
}
SGL_DEVICE void stsm_x2_trans(uint32_t addr, const uint32_t (&r)[2]) {   // lanes 0-15 give the row addresses
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(addr), "r"(r[0]), "r"(r[1]) : "memory");
}
SGL_DEVICE void stsm_x4_trans(uint32_t addr, const uint32_t (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
SGL_DEVICE uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

// Consumer -> helper handoff of one staged tile: full / empty mbarriers, the tile's meta, the consumer's phase.
struct Help { uint64_t* full; uint64_t* empty; int4* meta; uint32_t ph; };

SGL_DEVICE uint32_t swiglu2(uint32_t gw, uint32_t uw) {
  float o[2];
#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const float gate = __uint_as_float(v ? (gw & 0xFFFF0000u) : (gw << 16));
    const float up = __uint_as_float(v ? (uw & 0xFFFF0000u) : (uw << 16));
    o[v] = gate / (1.f + __expf(-gate)) * up;
  }
  return pack_bf16x2(o[0], o[1]);
}

// GEMM1 consumer epilogue: gate and up rounded to BF16 into the staging tile as token rows of 32 features (64 B,
// 16-byte chunk c at c ^ ((row >> 1) & 3)); gate at +0, up at +16 KB. The helper warp does the rest.
// Weight rows of tile t: gate in row r, up in row r + 8 of feature 32 t + 8 warp + (r & 7).
template <int N>
SGL_DEVICE void epilogue_gu(const float* acc, int4 m, int tile, float g, int tid, uint32_t stage, Help& hp) {
  const int warp = tid >> 5, lane = tid & 31;
  mbar_wait(hp.empty, hp.ph ^ 1);          // the helper has read the previous item's tiles
#pragma unroll
  for (int s = 0; s < N / 32; ++s) {
    uint32_t wg4[4], wu4[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int jj = 4 * s + k;
      wg4[k] = pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g);
      wu4[k] = pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g);
    }
    const int tok = 32 * s + lane;
    const uint32_t off = tok * 64 + 16 * (warp ^ ((tok >> 1) & 3));
    stsm_x4_trans(stage + off, wg4);
    stsm_x4_trans(stage + STAGE / 2 + off, wu4);
  }
  if constexpr (N % 32 >= 16) {   // 16 tokens past the 32-token groups: two 8x8 matrices per register pair
    constexpr int s = N / 32;
    uint32_t wg2[2], wu2[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int jj = 4 * s + k;
      wg2[k] = pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g);
      wu2[k] = pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g);
    }
    const int tok = 32 * s + (lane & 15);
    const uint32_t off = tok * 64 + 16 * (warp ^ ((tok >> 1) & 3));
    stsm_x2_trans(stage + off, wg2);
    stsm_x2_trans(stage + STAGE / 2 + off, wu2);
  }
  if constexpr (N % 16 == 8) {    // the last 8 tokens (all of them at N = 8): one 8x8 matrix per register
    constexpr int tail = N - 8, jj = tail / 8;
    const int tok = tail + (lane & 7);
    const uint32_t off = tok * 64 + 16 * (warp ^ ((tok >> 1) & 3));
    stsm_x1_trans(stage + off, pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g));
    stsm_x1_trans(stage + STAGE / 2 + off, pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g));
  }
  sts128_warp(hp.meta, make_int4(m.y, m.z, tile, m.x));
  mbar_arrive(hp.full);
  hp.ph ^= 1;
}

// GEMM2 consumer epilogue. Rows i / i + 8 of warp w's 16 rows are features 16w + i / 16w + 8 + i of this m64 tile;
// a thread holds tokens 8 jj + 2q + {0, 1} of each: two m8n8 fragments [8 features x 8 tokens] per jj, written by
// stmatrix.trans as token rows of 8 features into the staging tile (128-byte rows, SWIZZLE_128B: 16-byte chunk c
// at c ^ (row & 7)). The helper warp stores the tile (TMA) and adds the sums of squares. xflag: folded extra rows
// (count << 18) whose y the consumer already stored.
template <int N>
SGL_DEVICE void epilogue_down(const float* acc, int4 m, int tile, float g, int tid, uint32_t stage, Help& hp, int xflag = 0) {
  const int warp = tid >> 5, lane = tid & 31;
  mbar_wait(hp.empty, hp.ph ^ 1);          // the helper's stores have read the previous tile
#pragma unroll
  for (int s = 0; s < N / 32; ++s) {
    uint32_t wa[4], wb[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int jj = 4 * s + k;
      wa[k] = pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g);
      wb[k] = pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g);
    }
    const int tok = 32 * s + lane;          // matrix (lane >> 3), row (lane & 7)
    stsm_x4_trans(stage + tok * 128 + 16 * ((2 * warp) ^ (tok & 7)), wa);
    stsm_x4_trans(stage + tok * 128 + 16 * ((2 * warp + 1) ^ (tok & 7)), wb);
  }
  if constexpr (N % 32 >= 16) {   // 16 tokens past the 32-token groups
    constexpr int s = N / 32;
    uint32_t wa[2], wb[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int jj = 4 * s + k;
      wa[k] = pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g);
      wb[k] = pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g);
    }
    const int tok = 32 * s + (lane & 15);
    stsm_x2_trans(stage + tok * 128 + 16 * ((2 * warp) ^ (tok & 7)), wa);
    stsm_x2_trans(stage + tok * 128 + 16 * ((2 * warp + 1) ^ (tok & 7)), wb);
  }
  if constexpr (N % 16 == 8) {    // the last 8 tokens
    constexpr int tail = N - 8, jj = tail / 8;
    const int tok = tail + (lane & 7);
    stsm_x1_trans(stage + tok * 128 + 16 * ((2 * warp) ^ (tok & 7)), pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g));
    stsm_x1_trans(stage + tok * 128 + 16 * ((2 * warp + 1) ^ (tok & 7)),
                  pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g));
  }
  fence_proxy_async();                      // this thread's writes, before the helper's TMA reads them
  sts128_warp(hp.meta, make_int4(m.y, m.z, tile, m.x | (1 << 16) | xflag));
  mbar_arrive(hp.full);
  hp.ph ^= 1;
}

// Order-independent accumulation: each partial sum of squares is converted to 32.32 fixed point and added with an
// integer atomic, so the total is exact and does not depend on which tile finishes first.
SGL_DEVICE void red_add_fx(unsigned long long* p, float v) {
  const unsigned long long q = (unsigned long long)__float2ll_rn(v * 4294967296.0f);
  asm volatile("red.global.add.u64 [%0], %1;" :: "l"(p), "l"(q) : "memory");
}

// The extra (<= 32) rows of a 256+r tile, stored from registers with the helper's rounding (the helper adds the
// GEMM2 rows' sums of squares from the stored y). GEMM1: gate in row r, up in row r + 8 of feature
// 32 tile + 8 warp + (lane >> 2), the helper's SwiGLU expression. GEMM2: rows r / r + 8 are features
// 64 tile + 16 warp + (lane >> 2) and + 8.
template <bool SWIGLU>
SGL_DEVICE void epilogue_extra(const float* acc2, int4 mx, int tile, float g, int tid, __nv_bfloat16* __restrict__ out) {
  const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int tok = jj * 8 + 2 * (lane & 3) + v;
      const float a = acc2[4 * jj + v] * g, b = acc2[4 * jj + 2 + v] * g;
      __nv_bfloat16* row = out + (size_t)(mx.y + tok) * LDO;
      if (tok < mx.z) {
        if constexpr (SWIGLU) {
          const float gate = __bfloat162float(__float2bfloat16_rn(a));
          const float up = __bfloat162float(__float2bfloat16_rn(b));
          row[tile * 32 + warp * 8 + (lane >> 2)] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
        } else {
          row[tile * 64 + warp * 16 + (lane >> 2)] = __float2bfloat16_rn(a);
          row[tile * 64 + warp * 16 + 8 + (lane >> 2)] = __float2bfloat16_rn(b);
        }
      }
    }
  }
}

// One lane's partial sum of squares over 8 consecutive features (one 16-byte chunk of a y row), fixed order.
SGL_DEVICE float ss_chunk(const uint4 v, const float* wf) {
  const uint32_t vq[4] = {v.x, v.y, v.z, v.w};
  float p = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float z0 = __fmul_rn(__uint_as_float(vq[e] << 16), wf[2 * e]);
    const float z1 = __fmul_rn(__uint_as_float(vq[e] & 0xFFFF0000u), wf[2 * e + 1]);
    p = __fmaf_rn(z0, z0, p);
    p = __fmaf_rn(z1, z1, p);
  }
  return p;
}
// The 8-lane tree that turns ss_chunk partials into one partial per token and 64-column tile.
SGL_DEVICE float ss_tree(float p) {
  p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 1));
  p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 2));
  return __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 4));
}

SGL_DEVICE int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

template <int N, int M>
SGL_DEVICE void run_item(float* acc, const Rings& R, Pos& p, int c, int ctid, int4 m, int ph, int tile, float g, uint32_t stage,
                   Help& hp) {
  mainloop<N, M>(acc, R, p, c, ctid);
  if (ph) epilogue_down<N>(acc, m, tile, g, ctid, stage, hp);
  else epilogue_gu<N>(acc, m, tile, g, ctid, stage, hp);
}

// x maps xN: token tiles of x for GEMM1, aN: of act for GEMM2 (N-row boxes of 64 columns); ymap: y stores.
// ctl: [0] item counter, [1] CTAs done, [2 ...] GEMM1 completions per token tile (expert e's tiles from s_tile0[e]);
// zero on entry, zero on exit.
__global__ void __launch_bounds__(NTHREADS, 1)
moe_kernel(const __grid_constant__ CUtensorMap x8, const __grid_constant__ CUtensorMap a8,
           const __grid_constant__ CUtensorMap x16, const __grid_constant__ CUtensorMap a16,
           const __grid_constant__ CUtensorMap x32, const __grid_constant__ CUtensorMap x64,
           const __grid_constant__ CUtensorMap x48, const __grid_constant__ CUtensorMap a48,
           const __grid_constant__ CUtensorMap x96, const __grid_constant__ CUtensorMap a96,
           const __grid_constant__ CUtensorMap x72, const __grid_constant__ CUtensorMap a72,
           const __grid_constant__ CUtensorMap x144, const __grid_constant__ CUtensorMap a144,
           const __grid_constant__ CUtensorMap x160, const __grid_constant__ CUtensorMap a160,
           const __grid_constant__ CUtensorMap x176, const __grid_constant__ CUtensorMap a176,
           const __grid_constant__ CUtensorMap x224, const __grid_constant__ CUtensorMap a224,
           const __grid_constant__ CUtensorMap x128, const __grid_constant__ CUtensorMap x192,
           const __grid_constant__ CUtensorMap x256, const __grid_constant__ CUtensorMap a32,
           const __grid_constant__ CUtensorMap a64, const __grid_constant__ CUtensorMap a128,
           const __grid_constant__ CUtensorMap a192, const __grid_constant__ CUtensorMap a256,
           const __grid_constant__ CUtensorMap ymap,
           const uint8_t* __restrict__ w13, const float* __restrict__ g13,
           const uint8_t* __restrict__ w2, const float* __restrict__ g2,
           const int64_t* __restrict__ layout, const int* __restrict__ counts, int region, int* __restrict__ ctl,
           __nv_bfloat16* __restrict__ act, __nv_bfloat16* __restrict__ y,
           const __nv_bfloat16* __restrict__ wpost, unsigned long long* __restrict__ ssum) {
  int* done = ctl + 2;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);   // pointer arithmetic keeps it shared
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + SMEM_BAR);
  Rings R;
  R.x = smem + SMEM_X;
  R.xe = smem + SMEM_XE;
  R.w = smem + SMEM_W;
  R.fw = bars;
  R.ew = bars + WS;
  R.fx = bars + 2 * WS;
  R.ex = bars + 2 * WS + XS;
  R.meta = reinterpret_cast<int4*>(smem + SMEM_META);
  int* s_start = reinterpret_cast<int*>(smem + SMEM_LAYOUT);
  int* s_count = s_start + 34;
  int* s_prefix = s_count + 34;
  int* s_order = s_prefix + 34;
  int* s_prefix2 = s_order + 34;
  int* s_tile0 = s_prefix2 + 34;   // [33]: expert e's first token tile (index order), total
  float* s_g = reinterpret_cast<float*>(smem + SMEM_GS);   // [64]: g13, then g2, per expert
  const int tid = threadIdx.x;
  const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);   // provably warp-uniform role (canonical_warp_group_idx)
  volatile int4* iq = reinterpret_cast<volatile int4*>(smem + SMEM_IQ);
  uint64_t* iq_full = reinterpret_cast<uint64_t*>(smem + SMEM_IQ + 4 * 16);
  uint64_t* iq_empty = iq_full + 4;
  int4* h_meta = reinterpret_cast<int4*>(smem + SMEM_HELP);
  uint64_t* h_full = reinterpret_cast<uint64_t*>(smem + SMEM_HELP + NC * 16);
  uint64_t* h_empty = h_full + NC;

  if (tid < 32) {
    // Expert layout, order (token count descending, then index) and per-phase item prefix sums.
    // Experts' rows: contiguous runs (layout prefix), or fixed regions of `region` rows (expert e from e * region).
    const int start = region ? tid * region : (int)layout[tid];
    const int cnt = region ? counts[tid] : (int)(layout[tid + 1] - layout[tid]);
    s_start[tid] = start;
    s_count[tid] = cnt;
    // read by every item's header: from global memory there, the warp-uniform value's register move waited out a
    // full load round trip before the item's first MMA
    s_g[tid] = g13[tid];
    s_g[32 + tid] = g2[tid];
    int t_incl = n_tiles(cnt);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, t_incl, o);
      if (tid >= o) t_incl += a;
    }
    s_tile0[tid + 1] = t_incl;
    if (tid == 0) s_tile0[0] = 0;
    int rank = 0;
#pragma unroll 8   // fully unrolled, ptxas hoists all 32 shuffles and spills (this code shares the producers' 40 registers)
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, cnt, j);
      rank += (cj > cnt) || (cj == cnt && j < tid);
    }
    s_order[rank] = tid;
    __syncwarp();
    const int e = s_order[tid];
    const int tl = n_tiles(__shfl_sync(0xffffffffu, cnt, e));
    int v = tl * NP1, v2 = tl * NP2;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, v, o), b = __shfl_up_sync(0xffffffffu, v2, o);
      if (tid >= o) { v += a; v2 += b; }
    }
    s_prefix[tid + 1] = v;
    s_prefix2[tid + 1] = v2;
    if (tid == 0) { s_prefix[0] = 0; s_prefix2[0] = 0; }
  }
  if (tid == 32) {
    for (int s = 0; s < WS; ++s) { mbar_init(&R.fw[s], 1); mbar_init(&R.ew[s], 4 * NC); }
    for (int s = 0; s < XS; ++s) { mbar_init(&R.fx[s], 1); mbar_init(&R.ex[s], 4 * NC); }
    for (int s = 0; s < 4; ++s) { mbar_init(&iq_full[s], 1); mbar_init(&iq_empty[s], 1); }
    for (int s = 0; s < NC; ++s) { mbar_init(&h_full[s], 128); mbar_init(&h_empty[s], 32); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int n0 = s_prefix[32];
  const int n_items = n0 + s_prefix2[32];

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    if (tid == 0) {
      // Weight producer: claims items, hands them to the token producer, streams their weight slots.
      Pos p{0, 0, 0, 0};
      int qs = 0;
      uint32_t qph = 0;
      // Weights of an expert with one band of token tiles are read once: evict_first. With more bands each pair is
      // re-read once per band, so its lines keep the normal policy.
      const uint64_t wpol_once = l2_policy_evict_first(), wpol_reread = l2_policy_evict_normal();
      // After a narrow item the next one is claimed while its 4th-last weight slot streams: the round trip stays off
      // the item boundary (narrow items release weight slots in pairs, so the ring's lead there is short).
      int i_next = atomicAdd(ctl, 1);
      while (true) {
        const int i = i_next;
        const int ph = i >= n0 ? 1 : 0;
        Item it{-1, 0, 0, 0};
        if (i < n_items) {
          if (ph == 0) it = decode_item<NP1>(i, s_start, s_count, s_prefix, s_order);
          else it = decode_item<NP2>(i - n0, s_start, s_count, s_prefix2, s_order);
        }
        const int tag = it.wtile | (ph << 16);
        mbar_wait(&iq_empty[qs], qph ^ 1);
        iq[qs].x = it.expert; iq[qs].y = it.row0; iq[qs].z = it.rows; iq[qs].w = tag;
        mbar_arrive(&iq_full[qs]);
        if (++qs == 4) { qs = 0; qph ^= 1; }
        if (it.expert < 0) {
          mbar_wait(&R.ew[p.ws], p.wph ^ 1);
          R.meta[p.ws] = make_int4(-1, 0, 0, 0);
          mbar_arrive(&R.fw[p.ws]);
          break;
        }
        const uint8_t* wsrc = ph == 0 ? w13 + ((size_t)it.expert * BP1 + it.wtile * (NC / 2)) * KB * PAIR
                                      : w2 + ((size_t)it.expert * BP2 + it.wtile * (NC / 2)) * KB * PAIR;
        const uint64_t wpol = n_tiles(s_count[it.expert]) <= 2 ? wpol_once : wpol_reread;
        const int rot = rot_kb(it.wtile, s_count[it.expert]);
        const bool claim_early = it.rows <= 64;   // narrow items (wide ones keep the claim at the item's end)
        for (int kb = 0; kb < KB; kb += G) {
          mbar_wait(&R.ew[p.ws], p.wph ^ 1);
          if (kb == 0) R.meta[p.ws] = make_int4(it.expert, it.row0, it.rows, tag);
          mbar_expect_tx(&R.fw[p.ws], (uint32_t)WSTRIDE);
          const size_t wkb = (size_t)((kb + rot) & (KB - 1)) * PAIR;
          bulk_load(R.w + p.ws * WSTRIDE, wsrc + wkb, WSLOT, &R.fw[p.ws], wpol);
          if constexpr (NARROW) bulk_load(R.w + p.ws * WSTRIDE + WSLOT, wsrc + (size_t)KB * PAIR + wkb, WSLOT, &R.fw[p.ws], wpol);
          next_w(p);
          if (claim_early && kb == KB - 4 * G) i_next = atomicAdd(ctl, 1);
        }
        if (!claim_early) i_next = atomicAdd(ctl, 1);
      }
    } else if (tid == 32) {
      // Token producer: follows the item queue. A GEMM2 tile waits for its 2 x 64 GEMM1 completions.
      Pos p{0, 0, 0, 0};
      int qs = 0;
      uint32_t qph = 0;
      const uint64_t xpol = l2_policy_evict_last();   // token tiles: re-read by every weight pair of the expert
      while (true) {
        mbar_wait(&iq_full[qs], qph);
        const int expert = iq[qs].x, row0 = iq[qs].y, rows = iq[qs].z, ph = iq[qs].w >> 16,
                  rot = expert < 0 ? 0 : rot_kb(iq[qs].w, s_count[expert]);
        mbar_arrive(&iq_empty[qs]);
        if (++qs == 4) { qs = 0; qph ^= 1; }
        if (expert < 0) break;
        const int extra = rows > 256 ? rows - 256 : 0;
        const int nv = n_variant(rows), m = kb_per_slot(nv);
        if (ph) {
          const int* d = done + s_tile0[expert] + (uint32_t)(row0 - s_start[expert]) / TILE_ROWS;
          while (ld_acquire(d) < NC * NP1) __nanosleep(64);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const CUtensorMap* tm = ph == 0 ? (nv == 8 ? &x8 : nv == 16 ? &x16 : nv == 32 ? &x32 : nv == 48 ? &x48 : nv == 64 ? &x64 : nv == 96 ? &x96 : nv == 128 ? &x128 : nv == 72 ? &x72 : nv == 144 ? &x144 : nv == 160 ? &x160 : nv == 176 ? &x176 : nv == 192 ? &x192 : nv == 224 ? &x224 : &x256)
                                        : (nv == 8 ? &a8 : nv == 16 ? &a16 : nv == 32 ? &a32 : nv == 48 ? &a48 : nv == 64 ? &a64 : nv == 96 ? &a96 : nv == 128 ? &a128 : nv == 72 ? &a72 : nv == 144 ? &a144 : nv == 160 ? &a160 : nv == 176 ? &a176 : nv == 192 ? &a192 : nv == 224 ? &a224 : &a256);
        for (int kb = 0; kb < KB; kb += m) {
          mbar_wait(&R.ex[p.xs], p.xph ^ 1);
          mbar_expect_tx(&R.fx[p.xs], (uint32_t)(nv * 128 * m + (extra ? XESLOT : 0)));
          const int kr = (kb + rot) & (KB - 1);
          for (int sub = 0; sub < m; ++sub)
            tma_load_2d(R.x + p.xs * XSTRIDE + sub * nv * 128, tm, &R.fx[p.xs], (kr + sub) * BK, row0, xpol);
          if (extra) tma_load_2d(R.xe + p.xs * XSTRIDE, ph == 0 ? &x32 : &a32, &R.fx[p.xs], kr * BK, row0 + 256, xpol);
          next_x(p);
        }
      }
    } else if (tid >= 64) {
      // Helper warp hw serves consumer warpgroups in turn (NC / 2 each; they run the same items in order). GEMM1 tiles: SwiGLU and global stores, then publish the tile half
      // for GEMM2. GEMM2 tiles: TMA stores, remainder rows and the per-route sums of squares.
      const int hw = (tid >> 5) - 2, lane = tid & 31, ch = lane & 7, tg = lane >> 3;
      uint32_t phs = 0;
      int sub = 0;
      while (true) {
        const int hc = NC / 2 * hw + sub;
        const uint32_t stage = smem_u32(smem + SMEM_STAGE + hc * STAGE);
        mbar_wait(&h_full[hc], (phs >> sub) & 1);
        phs ^= 1u << sub;
        const uint4 hmu = lds128(smem_u32(&h_meta[hc]));
        const int4 hm = make_int4((int)hmu.x, (int)hmu.y, (int)hmu.z, (int)hmu.w);
        if (hm.y < 0) {
          if (sub == NC / 2 - 1) break;
          ++sub;
          continue;
        }
        if (((hm.w >> 16) & 1) == 0) {
          __nv_bfloat16* obase = act + (size_t)hm.x * LDO + hm.z * 32;
          for (int u = lane; u < hm.y * 4; u += 32) {
            const int tok = u >> 2, c4 = u & 3;
            const uint32_t off = tok * 64 + 16 * (c4 ^ ((tok >> 1) & 3));
            const uint4 gv = lds128(stage + off), uv = lds128(stage + STAGE / 2 + off);
            uint4 o;
            o.x = swiglu2(gv.x, uv.x); o.y = swiglu2(gv.y, uv.y); o.z = swiglu2(gv.z, uv.z); o.w = swiglu2(gv.w, uv.w);
            *reinterpret_cast<uint4*>(obase + (size_t)tok * LDO + c4 * 8) = o;
          }
          // Publish this warpgroup half of the GEMM1 item (expert hm.w & 0xFFFF, its token tile). A folded item's
          // extra rows were stored by the consumer before its handoff, so this covers them.
          asm volatile("fence.proxy.async.global;" ::: "memory");
          __syncwarp();
          if (lane == 0) {
            const int e = hm.w & 0xFFFF;
            int* d = done + s_tile0[e] + (uint32_t)(hm.x - s_start[e]) / TILE_ROWS;
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(d) : "memory");
          }
        } else {
          const int row0 = hm.x, rows = hm.y, col0 = 64 * hm.z;
          const int nfull = rows >> 6;
          if (lane == 0) {
            for (int k = 0; k < nfull; ++k) tma_store_2d(&ymap, stage + k * 64 * 128, col0, row0 + 64 * k);
            bulk_commit();
          }
          for (int idx = 64 * nfull * 8 + lane; idx < rows * 8; idx += 32) {
            const int row = idx >> 3, c8 = idx & 7;
            const uint4 v = lds128(stage + row * 128 + 16 * (c8 ^ (row & 7)));
            *reinterpret_cast<uint4*>(y + (size_t)(row0 + row) * LDO + col0 + c8 * 8) = v;
          }
          const uint4 wv = *reinterpret_cast<const uint4*>(wpost + col0 + ch * 8);
          const uint32_t wq[4] = {wv.x, wv.y, wv.z, wv.w};
          float wf[8];
#pragma unroll
          for (int e = 0; e < 4; ++e) { wf[2 * e] = __uint_as_float(wq[e] << 16); wf[2 * e + 1] = __uint_as_float(wq[e] & 0xFFFF0000u); }
          for (int t0 = 0; t0 < rows; t0 += 8) {
            // Rows t0 + tg and t0 + 4 + tg as two branch-free chains (indices clamped; a row past the tile is
            // computed from a valid row and dropped: all 8 lanes of a row agree, so the tree never mixes them).
            const int ta = t0 + tg, tb = ta + 4, ra = min(ta, rows - 1), rb = min(tb, rows - 1);
            const uint4 va = lds128(stage + ra * 128 + 16 * (ch ^ (ra & 7)));
            const uint4 vb = lds128(stage + rb * 128 + 16 * (ch ^ (rb & 7)));
            float pa = ss_chunk(va, wf), pb = ss_chunk(vb, wf);
            pa = ss_tree(pa);
            pb = ss_tree(pb);
            if (ch == 0 && ta < rows) red_add_fx(ssum + row0 + ta, pa);
            if (ch == 0 && tb < rows) red_add_fx(ssum + row0 + tb, pb);
          }
          // A folded item's extra rows (stored by the consumer before this handoff): the same per-tile partial
          // from the stored y.
          const int ex = (hm.w >> 18) & 63;
          for (int t0 = 0; t0 < ex; t0 += 8) {
            const int ta = t0 + tg, tb = ta + 4, ra = min(ta, ex - 1), rb = min(tb, ex - 1);
            const uint4 va = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(row0 + rows + ra) * LDO + col0 + ch * 8));
            const uint4 vb = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(row0 + rows + rb) * LDO + col0 + ch * 8));
            float pa = ss_chunk(va, wf), pb = ss_chunk(vb, wf);
            pa = ss_tree(pa);
            pb = ss_tree(pb);
            if (ch == 0 && ta < ex) red_add_fx(ssum + row0 + rows + ta, pa);
            if (ch == 0 && tb < ex) red_add_fx(ssum + row0 + rows + tb, pb);
          }
          if (lane == 0) bulk_wait_read0();   // the stores have read the tile
        }
        __syncwarp();
        mbar_arrive(&h_empty[hc]);
        sub = (sub + 1) % (NC / 2);
      }
      if (lane == 0) bulk_wait0();
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(NARROW ? 104 : 224));
  const int ctid = tid - 128 * wg;
  const int c = wg - 1;
  const uint32_t stage = smem_u32(smem + SMEM_STAGE + c * STAGE);
  Help hp{&h_full[c], &h_empty[c], &h_meta[c], 0};
  Pos p{0, 0, 0, 0};
  while (true) {
    mbar_wait(&R.fw[p.ws], p.wph);
    int4 m = R.meta[p.ws];
    m.x = __shfl_sync(0xffffffffu, m.x, 0);   // the item fields as provably uniform values
    m.y = __shfl_sync(0xffffffffu, m.y, 0);
    m.z = __shfl_sync(0xffffffffu, m.z, 0);
    m.w = __shfl_sync(0xffffffffu, m.w, 0);
    if (m.x < 0) break;
    const int ph = m.w >> 16;
    const int nv = n_variant(m.z);
    const float g = s_g[32 * ph + m.x];
    const int tile = NC * (m.w & 0xFFFF) + c;   // this warpgroup's m64 tile of the expert
    float acc[NARROW ? 32 : 128];
#pragma unroll
    for (int i = 0; i < (NARROW ? 32 : 128); ++i) acc[i] = 0.f;
    if constexpr (NARROW) {
      if (nv == 48) run_item<48, 4>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
      else if (nv == 16) run_item<16, 8>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
      else if (nv == 8) run_item<8, 8>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
      else run_item<32, 8>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    } else if (m.z > 256) {
      // Folded tile: the <= 32 extra rows' outputs from registers first (stored before the main tile's handoff, so
      // the helper's publication / readback covers them), then the main tile through the helper.
      float acc2[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) acc2[i] = 0.f;
      mainloop_t<256, 1, true>(acc, acc2, R, p, c, ctid);
      const int4 mm = make_int4(m.x, m.y, 256, m.w), mx = make_int4(m.x, m.y + 256, m.z - 256, m.w);
      if (ph) {
        epilogue_extra<false>(acc2, mx, tile, g, ctid, y);
        epilogue_down<256>(acc, mm, tile, g, ctid, stage, hp, (m.z - 256) << 18);
      } else {
        epilogue_extra<true>(acc2, mx, tile, g, ctid, act);
        epilogue_gu<256>(acc, mm, tile, g, ctid, stage, hp);
      }
    }
    else if (nv == 256) run_item<256, 1>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 192) run_item<192, 1>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 128) run_item<128, 2>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 64) run_item<64, 4>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 48) run_item<48, 4>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 96) run_item<96, 2>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 72) run_item<72, 4>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 144) run_item<144, 2>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 160) run_item<160, 1>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 176) run_item<176, 1>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 224) run_item<224, 1>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 16) run_item<16, 8>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 8) run_item<8, 8>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else run_item<32, 8>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
  }
  {   // tell the helper warp to stop once it has finished the last tiles
    mbar_wait(hp.empty, hp.ph ^ 1);
    sts128_warp(hp.meta, make_int4(0, -1, 0, 0));
    mbar_arrive(hp.full);
  }
  if (ctid == 0) bulk_wait0();
  // The last CTA out resets the queue and the completion counters. Every item, poll and publish is done: the
  // helpers published before releasing their staging tiles, which the consumers waited for above.
  asm volatile("bar.sync 3, %0;" :: "r"(NC * 128) : "memory");
  if (tid == 128) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    s_count[0] = (atomicAdd(ctl + 1, 1) == (int)gridDim.x - 1);   // s_count's readers, the producers, have exited
  }
  asm volatile("bar.sync 3, %0;" :: "r"(NC * 128) : "memory");
  if (s_count[0]) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    for (int i = tid - 128; i < s_tile0[32]; i += NC * 128) done[i] = 0;
    if (tid == 128) { ctl[0] = 0; ctl[1] = 0; }
    __threadfence();
  }
}
}  // namespace w4moe

// box_rows x 64 columns of a [rows, 4096] BF16 matrix, 128-byte swizzle: token loads, and y stores in 64-row boxes
// (the GEMM2 staging layout).

static CUtensorMap moe_map(void* base, int64_t rows, int box_rows, CUtensorMapL2promotion promotion) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)w4moe::K_DIM, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)w4moe::K_DIM * 2};
  cuuint32_t box[2] = {(cuuint32_t)w4moe::BK, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, promotion, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  CHECK_HOST(r == CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed: " << static_cast<int>(r);
  return map;
}

}  // namespace nvfp4_w4moe

/**
 * \brief Runs the routed experts of one GPU over their permuted token rows.
 * \param x [rows, 4096] BF16 routed rows, expert-major.
 * \param act [rows, 4096] BF16 scratch for GEMM1 + SwiGLU.
 * \param y [rows, 4096] BF16 GEMM2 output.
 * \param w13 uint8 [32, 64, 64, 4608] repacked gate/up weights.
 * \param w2 uint8 [32, 32, 64, 4608] repacked down weights.
 * \param g13 [32] FP32 global scales of w13, including the decode's 2^8.
 * \param g2 [32] FP32 global scales of w2, likewise.
 * \param layout int64 [33] each expert's first row.
 * \param ctl int32 [>= 2 + rows / TILE_ROWS + 32] zero before the first launch; the kernel leaves it zeroed.
 * \param grid CTAs, one per SM.
 * \param wpost BF16 [4096] weight applied before the sum of squares.
 * \param ss int64 [rows] zeroed by the caller; ss[r] += sum_f (y[r, f] * wpost[f])^2 in 32.32 fixed point.
 */
void nvfp4_w4moe_run(
    const tvm::ffi::TensorView x,
    const tvm::ffi::TensorView act,
    const tvm::ffi::TensorView y,
    const tvm::ffi::TensorView w13,
    const tvm::ffi::TensorView w2,
    const tvm::ffi::TensorView g13,
    const tvm::ffi::TensorView g2,
    const tvm::ffi::TensorView layout,
    const tvm::ffi::TensorView ctl,
    const int64_t grid,
    const tvm::ffi::TensorView wpost,
    const tvm::ffi::TensorView ss) {
  using namespace host;
  using nvfp4_w4moe::moe_map;
  namespace w4moe = nvfp4_w4moe::w4moe;
  auto R = SymbolicSize{"rows"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({R, w4moe::K_DIM}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(x).verify(act).verify(y);
  TensorMatcher({32, w4moe::BP1, w4moe::KB, w4moe::PAIR}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(w13);
  TensorMatcher({32, w4moe::BP2, w4moe::KB, w4moe::PAIR}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(w2);
  TensorMatcher({32}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(g13).verify(g2);
  TensorMatcher({33}).with_dtype<int64_t>().with_device<kDLCUDA>(device).verify(layout);
  TensorMatcher({w4moe::K_DIM}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(wpost);
  TensorMatcher({R}).with_dtype<int64_t>().with_device<kDLCUDA>(device).verify(ss);
  const int64_t rows = R.unwrap();
  // One completion counter per token tile: sum_e ceil(count_e / TILE_ROWS) <= rows / TILE_ROWS + 32.
  auto C = SymbolicSize{"ctl"};
  TensorMatcher({C}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(ctl);
  CHECK_HOST(C.unwrap() >= 2 + rows / w4moe::TILE_ROWS + 32) << "ctl holds " << C.unwrap() << " counters, for " << rows << " rows";

  // 128 B: the first token copy of an item (beside every SM's weight stream) arrives sooner than with 256 B
  constexpr CUtensorMapL2promotion L2 = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
  CUtensorMap x8 = moe_map(x.data_ptr(), rows, 8, L2), a8 = moe_map(act.data_ptr(), rows, 8, L2);
  CUtensorMap x16 = moe_map(x.data_ptr(), rows, 16, L2), a16 = moe_map(act.data_ptr(), rows, 16, L2);
  CUtensorMap x32 = moe_map(x.data_ptr(), rows, 32, L2), x64 = moe_map(x.data_ptr(), rows, 64, L2);
  CUtensorMap x128 = moe_map(x.data_ptr(), rows, 128, L2), x192 = moe_map(x.data_ptr(), rows, 192, L2);
  CUtensorMap x256 = moe_map(x.data_ptr(), rows, 256, L2);
  CUtensorMap a32 = moe_map(act.data_ptr(), rows, 32, L2), a64 = moe_map(act.data_ptr(), rows, 64, L2);
  CUtensorMap a128 = moe_map(act.data_ptr(), rows, 128, L2), a192 = moe_map(act.data_ptr(), rows, 192, L2);
  CUtensorMap a256 = moe_map(act.data_ptr(), rows, 256, L2);
  CUtensorMap x48 = moe_map(x.data_ptr(), rows, 48, L2), a48 = moe_map(act.data_ptr(), rows, 48, L2);
  CUtensorMap x96 = moe_map(x.data_ptr(), rows, 96, L2), a96 = moe_map(act.data_ptr(), rows, 96, L2);
  CUtensorMap x72 = moe_map(x.data_ptr(), rows, 72, L2), a72 = moe_map(act.data_ptr(), rows, 72, L2);
  CUtensorMap x144 = moe_map(x.data_ptr(), rows, 144, L2), a144 = moe_map(act.data_ptr(), rows, 144, L2);
  CUtensorMap x160 = moe_map(x.data_ptr(), rows, 160, L2), a160 = moe_map(act.data_ptr(), rows, 160, L2);
  CUtensorMap x176 = moe_map(x.data_ptr(), rows, 176, L2), a176 = moe_map(act.data_ptr(), rows, 176, L2);
  CUtensorMap x224 = moe_map(x.data_ptr(), rows, 224, L2), a224 = moe_map(act.data_ptr(), rows, 224, L2);
  CUtensorMap ym = moe_map(y.data_ptr(), rows, 64, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  CHECK_CUDA(cudaFuncSetAttribute(w4moe::moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, w4moe::SMEM_TOTAL));
  LaunchKernel(static_cast<uint32_t>(grid), w4moe::NTHREADS, device.unwrap(), w4moe::SMEM_TOTAL)(
      w4moe::moe_kernel,
      x8, a8, x16, a16, x32, x64, x48, a48, x96, a96, x72, a72, x144, a144, x160, a160, x176, a176, x224, a224,
      x128, x192, x256, a32, a64, a128, a192, a256, ym,
      static_cast<const uint8_t*>(w13.data_ptr()),
      static_cast<const float*>(g13.data_ptr()),
      static_cast<const uint8_t*>(w2.data_ptr()),
      static_cast<const float*>(g2.data_ptr()),
      static_cast<const int64_t*>(layout.data_ptr()),
      static_cast<const int*>(nullptr),
      0,
      static_cast<int*>(ctl.data_ptr()),
      static_cast<bf16_t*>(act.data_ptr()),
      static_cast<bf16_t*>(y.data_ptr()),
      static_cast<const bf16_t*>(wpost.data_ptr()),
      static_cast<unsigned long long*>(ss.data_ptr()));
}

}  // namespace sglang
