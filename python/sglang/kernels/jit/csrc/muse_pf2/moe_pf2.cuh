// Muse Spark NVFP4 routed experts on Hopper (sm_90a): one fused persistent kernel for both expert GEMMs.
//
// One EP rank holds 32 local experts of Muse Spark (expert width 4096, intermediate 4096, top-8). A forward is
// four launches, each a programmatic dependent of the one before:
//   route_map  global top-k ids -> (local expert, row position) per route and per-expert route counts, in route order
//              (no atomics, so every replay places every row identically); zeroes the expert kernel's counters
//   gather     pre-expert RMSNorm of each token into its routes' rows (tile layout), plus the tile plan (one block)
//   experts    GEMM1 + SiLU-mul and GEMM2 in one persistent launch: warp-specialized wgmma with the NVFP4 weights
//              dequantized in registers; a GEMM2 item waits for the 64 GEMM1 items of its token tile
//   combine    per-route weight-first post-expert RMSNorm and the routing-weighted sum, one bf16 row per token
// The expert kernel is built with stock silu_and_mul's fast-math flags; everything else without them.
//
// Numerics follow the Marlin path (muse_spark_fp4_moe.py): each GEMM output is Marlin's fp32 accumulator
// rounded to bf16, times the bf16 global scale and rounded again; the gate scale serves both w13 halves; SiLU-mul is
// stock silu_and_mul's formula on the bf16 gate and up. Accumulation is fp32 throughout; only the order of the fp32
// partial sums differs from Marlin's (1, 2 or 4 register sets by tile width here; Marlin's k-slices follow its
// per-batch thread configuration), so outputs match Marlin's to fp32 summation order, not bit for bit.
//
// Expert weights are repacked in place (moe_pf2_glue.cuh), expert by expert: each (128-row n-tile, 64-wide k-block)
// is one 4608-byte block of 4096 code bytes then 512 block-scale bytes, and an expert's [n_tiles][64] blocks fill its
// codes tensor slice first, then its block-scale tensor slice. w13 interleaves gate/up rows in groups of 8.
//
// Derived from the Muse Spark kernel-challenge prefill layer (kernels/muse_prefill_layer.py of
// keell0renz/muse-open-kernel-challenge, commit 8e30e1b), Apache License 2.0. Upstream notices, verbatim:
// Copyright 2026 team keell0renz (Bohdan Agarkov)
// Copyright 2026 alygg77
// clang-format off
// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
// clang-format on
// Submitted by alygg77 under the Apache License 2.0 with this notice retained.
//
// modifications Copyright (c) 2026 apNV (pf2 MoE kernel by Juho Marttila), Apache License 2.0.

#pragma once

#include "moe_pf2_common.cuh"

namespace sglang {

namespace muse_pf2 {

// Expert kernel shared memory: barriers and queues, a ring of kNumSlots load slots, then the epilogue staging buffer.
constexpr int kSlotBytes = 43008;  // 1024-aligned; holds a stage of any token-tile width (see blocks_per_slot)
constexpr int kNumSlots = 4;
constexpr int kStagingBytes = 45056;  // 128 tokens x 272 B (GEMM2) or 256 tokens x 128 B (GEMM1)
constexpr int kExpertSmemBytes = 227 * 1024;
constexpr int kExpertThreads = 384;  // warpgroup 0: producer + publisher warps; warpgroups 1-2: consumers
constexpr int kConsumerThreads = 256;
// Offsets from the 1024-aligned base: published / consumer-side / staging-free job counts, the publisher queue
// (8 entries of 32 B), the producer -> consumer item ring (2 ints) and its two tile entries (int4).
constexpr int kPublishedOff = 240;
constexpr int kQueuedOff = 244;
constexpr int kStagingFreeOff = 248;
constexpr int kPublishQueueOff = 256;
constexpr int kItemRingOff = 512;
constexpr int kItemTileOff = 768;
constexpr int kRingOff = 1024;

static_assert(kRingOff + kNumSlots * kSlotBytes + kStagingBytes + 1023 <= kExpertSmemBytes, "shared memory");

// k-blocks per ring stage by token-tile width: a stage of X and W must fit one slot, and divide the 64 k-blocks.
SGL_DEVICE_HOST constexpr int blocks_per_slot(int n) {
  return n >= 160 ? 1 : (n <= 32 ? 4 : 2);
}
static_assert(4 * (32 * 128 + kWeightBytes) <= kSlotBytes, "N=32 stage does not fit a slot");
static_assert(2 * (128 * 128 + kWeightBytes) <= kSlotBytes, "N=128 stage does not fit a slot");
static_assert(256 * 128 + kWeightBytes <= kSlotBytes, "N=256 stage does not fit a slot");

// ---------------------------------------------------------------------------------------------------------------
// PTX helpers
// ---------------------------------------------------------------------------------------------------------------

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
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

SGL_DEVICE void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}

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

SGL_DEVICE void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
               :
               : "l"(dst), "r"(src), "r"(bytes)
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

SGL_DEVICE void named_bar_sync(int id, int count) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}

SGL_DEVICE int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE int ld_acquire_cta(uint32_t smem_addr) {
  int v;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(smem_addr) : "memory");
  return v;
}

SGL_DEVICE void st_release_cta(uint32_t smem_addr, int v) {
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_addr), "r"(v) : "memory");
}

// wgmma descriptor of a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
SGL_DEVICE uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;            // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;  // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;            // SWIZZLE_128B
  return d;
}

// mma.sync m16n8k16 (bf16 x bf16 -> fp32): its A fragment is one warp's share of the wgmma RS m64 A operand.
SGL_DEVICE void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

SGL_DEVICE void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

SGL_DEVICE void stsm_x4_trans(uint32_t addr, const uint32_t (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
               "r"(r[0]),
               "r"(r[1]),
               "r"(r[2]),
               "r"(r[3])
               : "memory");
}

// wgmma m64nNk16, A (dequantized weights) from registers, B (tokens) from shared memory, fp32 accumulators.
template <int N>
SGL_DEVICE void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);

// clang-format off: the specializations keep their accumulator operand lists eight to a line.
template <>
SGL_DEVICE void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
      "}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_DEVICE void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_DEVICE void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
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
SGL_DEVICE void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
      "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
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
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
      "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, "
      "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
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

template <>
SGL_DEVICE void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
      "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, "
      "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, "
      "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, "
      "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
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
        "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
        "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
        "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
        "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// clang-format on

// ---------------------------------------------------------------------------------------------------------------
// NVFP4 dequantization and the stock-matching epilogue arithmetic
// ---------------------------------------------------------------------------------------------------------------

// The block-scale pair of one k16 step (byte 0: row g, byte 1: row g + 8; hi selects the step's half of the word)
// as bf16x2 of scale * 2^119: for a positive normal e4m3 byte b (0x08..0x7E, as repack_kernel stores every scale)
// the bf16 bits are (b << 4) + 0x7780.
SGL_DEVICE uint32_t scale_pair(uint32_t word, int hi, uint32_t m16) {
  return __byte_perm(word, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
}

// 8 e2m1 codes -> the 4 bf16x2 A-fragment registers of one k16 step (rows g: a[0], a[2]; rows g + 8: a[1], a[3]),
// times their block scales. repack_kernel places every code so that a rotate, shift or multiply plus one mask puts
// it in a register half as (sign << 15 | magnitude << 6): exactly e2m1 * 2^-126 as bf16 bits, which the scale's
// 2^119 brings back to e2m1 * scale * 2^-7. m64 is 64 from the host so the shift runs as IMAD.
SGL_DEVICE void dequant8(uint32_t q, uint32_t scales, uint32_t (&a)[4], uint32_t m64) {
  const __nv_bfloat162 s = u32_bf162(scales);
  const __nv_bfloat162 s_lo = __low2bfloat162(s), s_hi = __high2bfloat162(s);
  constexpr uint32_t kMask = 0x81C081C0u;
  const uint32_t t6 = __funnelshift_l(q, q, 6);
  const uint32_t r0 = q & kMask;
  const uint32_t r1 = t6 & kMask;
  const uint32_t r2 = (q * (m64 >> 3)) & kMask;
  const uint32_t r3 = ((t6 & 0x001B001Bu) * 0x1084u) & kMask;  // three carry-free copies of four bit pairs
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), s_lo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), s_hi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), s_lo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), s_hi));
}

SGL_DEVICE uint32_t code_word(const uint4& q, int j) {
  return j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w;
}

SGL_DEVICE float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// Stock Marlin's NVFP4 output (marlin_moe/marlin_template.h) for two accumulators, with Marlin's own operations:
// its fp32 accumulator (ours times 2^-112; the explicit non-ftz multiply keeps bf16 subnormals under fast math)
// rounded to bf16 as a packed pair, then __hmul2 by the bf16 global scale premultiplied by 2^119.
SGL_DEVICE __nv_bfloat162 marlin_output2(float acc0, float acc1, __nv_bfloat162 global_scale) {
  return __hmul2(__floats2bfloat162_rn(mul_rn(acc0, 0x1p-112f), mul_rn(acc1, 0x1p-112f)), global_scale);
}

// Stock silu_and_mul (elementwise/activation.cuh, built with the same fast-math flags) on the bf16 gate and up.
SGL_DEVICE float silu_mul(float gate, float up) {
  return gate / (1.0f + expf(-gate)) * up;
}

// ---------------------------------------------------------------------------------------------------------------
// Expert kernel: consumer side of one work item (token tile x 128-row weight n-tile)
// ---------------------------------------------------------------------------------------------------------------

// One expert GEMM of the fused launch. x and out count in rows of 8192 B. GEMM1 reads the gathered activations in
// tile layout (a token tile from row r0 is at r0 * 8192: 64 k-blocks of n x 128 B, rows 128B-swizzled) and writes
// the intermediate in that layout; GEMM2 reads it and writes row-major bf16 [rows, 4096].
struct ExpertGemm {
  // Expert e's [n_tiles][64] weight blocks of kWeightBytes: the first n_tiles * 64 * 4096 bytes in weights_head
  // (the codes tensor, at e * that size), the rest in weights_tail (the block-scale tensor, at e * n_tiles * 64 * 512).
  const uint8_t* weights_head;
  const uint8_t* weights_tail;
  const float* global_scale;  // [E]: Marlin's bf16 global scale times 2^119, as fp32
  const uint8_t* x;
  uint8_t* out;
  uint32_t mul16, mul64;  // 16 and 64 from the host, so small-tile shifts stay IMAD on the FMA pipe
};

struct ExpertParams {
  ExpertGemm gemm1, gemm2;
  const int4* tiles;  // (expert, first row, width, real rows) per token tile
  const int* num_tiles;
  int* work_counter;  // zeroed by route_map
  int* gemm1_done;    // [max tiles] GEMM1 n-tiles published per token tile, zeroed by route_map
};

// Consumer thread 0 hands a staged epilogue tile to the publisher warp. kind 0: one contiguous tile-layout block
// (amount = bytes, bulk copy); kind 1: token rows of 256 B at a 272-B staging pitch (amount = tokens).
SGL_DEVICE void enqueue_out(uint8_t* base, void* dst, int* done, int kind, int amount) {
  volatile int* queued = reinterpret_cast<volatile int*>(base + kQueuedOff);
  const int n = *queued;
  volatile long long* e = reinterpret_cast<volatile long long*>(base + kPublishQueueOff) + 4 * (n & 7);
  e[0] = reinterpret_cast<long long>(dst);
  e[1] = reinterpret_cast<long long>(done);
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  *queued = n + 1;
  st_release_cta(smem_u32(base + kPublishedOff), n + 1);
}

// Consumer thread 0: wait until the publisher has read every queued staging buffer.
SGL_DEVICE void wait_staging_free(uint8_t* base) {
  const int n = *reinterpret_cast<volatile int*>(base + kQueuedOff);
  while (ld_acquire_cta(smem_u32(base + kStagingFreeOff)) < n) {
  }
}

// Main loop for a 32-row token tile with at most 8 real rows (tiny experts): each consumer warp multiplies its 16
// weight rows by the first 8-token group only, with mma.sync (a wgmma m64n32 costs the same however few rows are
// real). Same ring protocol as the wgmma loop; acc[0..3] of an n8 group equal the wgmma fragment's.
SGL_DEVICE void tiny_tile_loop(
    uint8_t* ring,
    uint32_t bars,
    int& slot,
    uint32_t& phase,
    int code_off,
    int scale_off,
    int lane,
    float (&c0)[128],
    float (&c1)[128],
    float (&c2)[128],
    float (&c3)[128],
    uint32_t m16,
    uint32_t m64) {
  constexpr int kKps = 4, kXBytes = 32 * 128, kWeightsOff = kKps * kXBytes;
  const int r8 = lane & 7;
  for (int it = 0; it < kKBlocks / kKps; ++it) {
    uint8_t* st = ring + slot * kSlotBytes;
    mbar_wait(bars + 8 * slot, phase);
    const uint32_t xs = smem_u32(st);
    uint4 wq[kKps];
    uint2 sc[kKps];
#pragma unroll
    for (int kk = 0; kk < kKps; ++kk) {
      wq[kk] = *reinterpret_cast<const uint4*>(st + kWeightsOff + kk * kWeightBytes + code_off);
      sc[kk] = *reinterpret_cast<const uint2*>(st + kWeightsOff + kk * kWeightBytes + kCodeBytes + scale_off);
    }
    // bf[kk][j] = (k lo, k hi) B fragment of tokens 0..7 at k16 step j of k-block kk
    uint32_t bf[kKps][4][2];
#pragma unroll
    for (int kk = 0; kk < kKps; ++kk) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int chunk = 2 * (2 * h + (lane >> 4)) + ((lane >> 3) & 1);
        uint32_t r[4];
        ldsm_x4(r, xs + kk * kXBytes + r8 * 128 + ((chunk ^ r8) << 4));
        bf[kk][2 * h][0] = r[0];
        bf[kk][2 * h][1] = r[1];
        bf[kk][2 * h + 1][0] = r[2];
        bf[kk][2 * h + 1][1] = r[3];
      }
    }
#pragma unroll
    for (int kk = 0; kk < kKps; ++kk) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t af[4];
        dequant8(code_word(wq[kk], j), scale_pair(j < 2 ? sc[kk].x : sc[kk].y, j & 1, m16), af, m64);
        float* acc = j == 0 ? c0 : j == 1 ? c1 : j == 2 ? c2 : c3;
        mma16816(acc, af, bf[kk][j][0], bf[kk][j][1]);
      }
    }
    // every read of this slot is in an issued instruction: hand it back (each lane arrives)
    mbar_arrive(bars + 8 * kNumSlots + 8 * slot);
    if (++slot == kNumSlots) {
      slot = 0;
      phase ^= 1;
    }
  }
}

// One work item on the 256 consumer threads: the n-tile's 128 weight rows times the tile's N tokens over K = 4096,
// then the epilogue. GEMM1 (gated): rows g / g + 8 of each 16-row slice are gate / up of intermediate column
// 8 * slice + g; the staged bf16 intermediate goes out as one bulk copy and bumps `done`. GEMM2: bf16 output rows.
template <int N>
SGL_DEVICE void run_item(
    const ExpertGemm& p,
    uint8_t* base,
    uint8_t* ring,
    uint8_t* stg,
    uint32_t bars,
    int& slot,
    uint32_t& phase,
    int expert,
    int row0,
    int ntile,
    bool gated,
    int* done,
    int nreal) {
  constexpr int kKps = blocks_per_slot(N);
  constexpr int kXBytes = N * 128;
  constexpr int kWeightsOff = kKps * kXBytes;  // a slot holds [X k-blocks][weight blocks]
  // Tiles up to 128 tokens commit one wgmma group per k-block and convert the next k-block meanwhile; their groups
  // are shorter than the wgmma latency, so they accumulate into 2 (4 at N = 32) independent register sets.
  constexpr bool kGroup4 = N <= 128;
  constexpr int kNumAcc = !kGroup4 ? 1 : (N <= 32 ? 4 : 2);
  const uint32_t m16 = N <= 64 ? p.mul16 : 16u;
  const uint32_t m64 = N <= 64 ? p.mul64 : 64u;
  const int ctid = threadIdx.x - 128;
  const float global_scale = __ldg(p.global_scale + expert);
  const int wg = ctid >> 7, warp = (ctid >> 5) & 3, lane = ctid & 31, g = lane >> 2;
  float acc[128], acc2[128], acc3[128], acc4[128];  // only the first N / 2 of each live set are used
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
  const int code_off = ((wg * 4 + warp) * 32 + lane) * 16;
  const int scale_off = ((wg * 4 + warp) * 8 + g) * 8;
  // codes and scales are loaded one k-block ahead, across stage boundaries too
  mbar_wait(bars + 8 * slot, phase);
  uint4 next_codes = *reinterpret_cast<const uint4*>(ring + slot * kSlotBytes + kWeightsOff + code_off);
  uint2 next_scales = *reinterpret_cast<const uint2*>(ring + slot * kSlotBytes + kWeightsOff + kCodeBytes + scale_off);
  bool tiny = false;
  if constexpr (N == 32) {
    if (nreal <= 8) {
      tiny = true;
      tiny_tile_loop(ring, bars, slot, phase, code_off, scale_off, lane, acc, acc2, acc3, acc4, m16, m64);
    }
  }
  if (!tiny) {
    for (int it = 0; it < kKBlocks / kKps; ++it) {
      uint8_t* st = ring + slot * kSlotBytes;
      const uint8_t* codes = st + kWeightsOff + code_off;
      const uint8_t* scales = st + kWeightsOff + kCodeBytes + scale_off;
      const uint64_t desc0 = desc_sw128(smem_u32(st));
      if (it > 0) {
        mbar_wait(bars + 8 * slot, phase);
        next_codes = *reinterpret_cast<const uint4*>(codes);
        next_scales = *reinterpret_cast<const uint2*>(scales);
      }
#pragma unroll
      for (int kk = 0; kk < kKps; ++kk) {
        const uint4 wq = next_codes;
        const uint2 sc = next_scales;
        if (kk + 1 < kKps) {
          next_codes = *reinterpret_cast<const uint4*>(codes + (kk + 1) * kWeightBytes);
          next_scales = *reinterpret_cast<const uint2*>(scales + (kk + 1) * kWeightBytes);
        }
        // the k-block's X tile sits kk * kXBytes into the slot
        const uint64_t desc = desc0 + (uint64_t)((kk * kXBytes) >> 4);
        if constexpr (kGroup4) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t s = scale_pair(j < 2 ? sc.x : sc.y, j & 1, m16);
            dequant8(code_word(wq, j), s, afrag[(kk & 1) * 4 + j], m64);
          }
          wg_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float (&d)[128] = kNumAcc > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                                          : ((kNumAcc > 1 && (kk & 1)) ? acc2 : acc);
            wgmma_rs<N>(d, afrag[(kk & 1) * 4 + j], desc + 2 * j, 1);
          }
          wg_commit();
          wg_wait<1>();
          // the previous stage's MMAs are complete after this stage's first wait: hand its slot back early
          if (kk == 0 && prev >= 0) mbar_arrive(bars + 8 * kNumSlots + 8 * prev);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t s = scale_pair(j < 2 ? sc.x : sc.y, j & 1, m16);
            dequant8(code_word(wq, j), s, afrag[j & 1], m64);
            wg_fence();
            wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
            wg_commit();
            wg_wait<1>();
            if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(bars + 8 * kNumSlots + 8 * prev);
          }
        }
      }
      prev = slot;
      if (++slot == kNumSlots) {
        slot = 0;
        phase ^= 1;
      }
    }
    wg_wait<0>();
    mbar_arrive(bars + 8 * kNumSlots + 8 * prev);
  }
  if constexpr (kNumAcc > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (kNumAcc > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] += acc2[i];
  }

  // ---- epilogue through the staging buffer ----
  const __nv_bfloat162 scale2 = __float2bfloat162_rn(global_scale);  // exact: a bf16 value times 2^119
  if (ctid == 0) wait_staging_free(base);
  named_bar_sync(1, kConsumerThreads);  // the previous item's copy-out is done with the staging buffer
  if (gated) {
    const int q = wg * 4 + warp;
    // stmatrix.trans: an 8-token group's fragment is an 8x8 matrix [row g][token]; stored transposed, each token's
    // 8 intermediate columns (16 B) land in its tile-layout chunk
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;  // gates of tokens 2t, 2t + 1 in acc[4 jj + 0, 1], their ups in acc[4 jj + 2, 3]
        const float2 gate = __bfloat1622float2(marlin_output2(acc[4 * jj], acc[4 * jj + 1], scale2));
        const float2 up = __bfloat1622float2(marlin_output2(acc[4 * jj + 2], acc[4 * jj + 3], scale2));
        r[u] = bf162_u32(__floats2bfloat162_rn(silu_mul(gate.x, up.x), silu_mul(gate.y, up.y)));
      }
      const int rr = lane & 7, tok = 8 * (4 * j4 + (lane >> 3)) + rr;
      stsm_x4_trans(smem_u32(stg + tok * 128 + ((q ^ rr) << 4)), r);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(1, kConsumerThreads);
    if (ctid == 0) enqueue_out(base, p.out + (size_t)row0 * kRowBytes + (size_t)ntile * N * 128, done, 0, N * 128);
  } else {
    // up to 128 tokens at a time through the 128-row staging buffer; the last part goes to the publisher warp (its
    // copy overlaps the next item), a first part of a wider tile is copied out by the consumers themselves
    auto store_rows = [&]<int kPart, int kGroups>() {
      if (kPart) named_bar_sync(1, kConsumerThreads);
#pragma unroll
      for (int j2 = 0; j2 < kGroups / 2; ++j2) {
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ai = 4 * (2 * j2 + u + kPart * 16);
          r[2 * u] = bf162_u32(marlin_output2(acc[ai], acc[ai + 1], scale2));
          r[2 * u + 1] = bf162_u32(marlin_output2(acc[ai + 2], acc[ai + 3], scale2));
        }
        const int m = lane >> 3, rr = lane & 7;
        const int tok = 8 * (2 * j2 + (m >> 1)) + rr;
        stsm_x4_trans(smem_u32(stg + tok * 272 + ((wg * 4 + warp) * 16 + 8 * (m & 1)) * 2), r);
      }
      constexpr int kTokens = 8 * kGroups;
      uint8_t* dst = p.out + (size_t)(row0 + kPart * 128) * kRowBytes + ntile * 256;
      named_bar_sync(1, kConsumerThreads);
      if (kPart == (N > 128 ? 1 : 0)) {
        if (ctid == 0) enqueue_out(base, dst, nullptr, 1, kTokens);
      } else {
        for (int i = ctid; i < kTokens * 16; i += kConsumerThreads) {
          const int tok = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(dst + (size_t)tok * kRowBytes + c * 16) =
              *reinterpret_cast<const uint4*>(stg + tok * 272 + c * 16);
        }
      }
    };
    store_rows.template operator()<0, (N > 128 ? 16 : N / 8)>();
    if constexpr (N > 128) store_rows.template operator()<1, (N - 128) / 8>();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Expert kernel: both GEMMs in one persistent launch
// ---------------------------------------------------------------------------------------------------------------

// Work queue: every GEMM1 item (token tile t, n-tile 0..63), then every GEMM2 item (t, 0..31), claimed in order with
// one atomic. A GEMM2 item's loads wait until all 64 GEMM1 n-tiles of its token tile are published; GEMM1 items are
// claimed earlier by running CTAs and never wait, so fewer resident CTAs than the grid cannot deadlock.
SGL_DEVICE void item_coords(int item, int num_gemm1_items, bool& second, int& tile, int& ntile) {
  second = item >= num_gemm1_items;
  const int i = second ? item - num_gemm1_items : item;
  tile = second ? i >> 5 : i >> 6;
  ntile = second ? i & 31 : i & 63;
}

// An item's weight blocks are contiguous in one tensor (w), except in the one n-tile per expert whose blocks cross
// from the codes-tensor slice into the block-scale slice: there the first head_left bytes are at w, the rest at tail.
// Each step moves the stage's bytes [off, off + bytes) of the item.
template <bool kCrosses>
SGL_DEVICE void
prefetch_stage(const uint8_t* w, const uint8_t* tail, uint32_t head_left, uint32_t off, uint32_t bytes) {
  if constexpr (!kCrosses) {
    prefetch_l2(w + off, bytes);
  } else {
    const uint32_t h = off >= head_left ? 0u : min(bytes, head_left - off);
    if (h) prefetch_l2(w + off, h);
    if (h < bytes) prefetch_l2(tail + (off + h - head_left), bytes - h);
  }
}

template <bool kCrosses>
SGL_DEVICE void copy_stage(
    uint32_t dst,
    const uint8_t* w,
    const uint8_t* tail,
    uint32_t head_left,
    uint32_t off,
    uint32_t bytes,
    uint32_t bar) {
  if constexpr (!kCrosses) {
    bulk_g2s(dst, w + off, bytes, bar);
  } else {
    const uint32_t h = off >= head_left ? 0u : min(bytes, head_left - off);
    if (h) bulk_g2s(dst, w + off, h, bar);
    if (h < bytes) bulk_g2s(dst + h, tail + (off + h - head_left), bytes - h, bar);
  }
}

// The producer's loads of one item: per stage, kps weight blocks then kps k-blocks of X into the next free slot, with
// an L2 prefetch of the weights one stage ahead (fire and forget).
template <bool kCrosses>
SGL_DEVICE void stream_item(
    uint8_t* ring,
    uint32_t bars,
    int& slot,
    uint32_t& phase,
    const uint8_t* x,
    const uint8_t* w,
    const uint8_t* tail,
    uint32_t head_left,
    uint32_t x_stage,
    uint32_t w_stage) {
  constexpr uint32_t kItemBytes = kKBlocks * kWeightBytes;
  prefetch_stage<kCrosses>(w, tail, head_left, 0, w_stage);
  for (uint32_t off = 0; off < kItemBytes; off += w_stage, x += x_stage) {
    if (off + w_stage < kItemBytes) prefetch_stage<kCrosses>(w, tail, head_left, off + w_stage, w_stage);
    mbar_wait(bars + 8 * kNumSlots + 8 * slot, phase ^ 1);
    const uint32_t full = bars + 8 * slot;
    mbar_expect_tx(full, x_stage + w_stage);
    const uint32_t dst = smem_u32(ring + slot * kSlotBytes);
    copy_stage<kCrosses>(dst + x_stage, w, tail, head_left, off, w_stage, full);
    bulk_g2s(dst, x, x_stage, full);
    if (++slot == kNumSlots) {
      slot = 0;
      phase ^= 1;
    }
  }
}

// Producer thread: claims items, waits for a GEMM2 item's inputs, streams X and W k-blocks into the slot ring.
SGL_DEVICE void produce_items(const ExpertParams& params, uint8_t* base, uint32_t bars, int num_tiles) {
  const uint32_t item_bars = bars + 16 * kNumSlots;  // item full[2], item empty[2]
  volatile int* item_ring = reinterpret_cast<volatile int*>(base + kItemRingOff);
  uint8_t* ring = base + kRingOff;
  const int num_gemm1_items = num_tiles * kGemm1NTiles;
  const int num_items = num_gemm1_items + num_tiles * kGemm2NTiles;
  int slot = 0, k = 0;
  uint32_t phase = 0, item_phase = 0;
  while (true) {
    mbar_wait(item_bars + 16 + 8 * k, item_phase ^ 1);
    const int item = atomicAdd(params.work_counter, 1);
    item_ring[k] = item;
    bool second = false;
    int tile = 0, ntile = 0;
    if (item < num_items) {
      item_coords(item, num_gemm1_items, second, tile, ntile);
      *reinterpret_cast<int4*>(base + kItemTileOff + 16 * k) = params.tiles[tile];
    }
    mbar_arrive(item_bars + 8 * k);
    if (item >= num_items) break;
    const ExpertGemm& p = second ? params.gemm2 : params.gemm1;
    const int4 ti = params.tiles[tile];
    const int expert = ti.x, row0 = ti.y, n = ti.z;
    if (second) {
      while (ld_acquire_gpu(params.gemm1_done + tile) < kGemm1NTiles)
        __nanosleep(64);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    const int kps = blocks_per_slot(n);
    const uint32_t x_stage = kps * n * 128, w_stage = kps * kWeightBytes;
    const int n_tiles = second ? kGemm2NTiles : kGemm1NTiles;
    const size_t head_bytes = (size_t)n_tiles * kKBlocks * kCodeBytes;  // the expert's codes-tensor slice
    const uint8_t* tail = p.weights_tail + (size_t)expert * n_tiles * kKBlocks * kScaleBytes;
    const uint8_t* x = p.x + (size_t)row0 * kRowBytes;
    const size_t w_off = (size_t)ntile * kKBlocks * kWeightBytes;
    if (w_off >= head_bytes) {
      stream_item<false>(ring, bars, slot, phase, x, tail + (w_off - head_bytes), tail, 0, x_stage, w_stage);
    } else if (w_off + kKBlocks * kWeightBytes <= head_bytes) {
      stream_item<false>(
          ring, bars, slot, phase, x, p.weights_head + expert * head_bytes + w_off, tail, 0, x_stage, w_stage);
    } else {
      stream_item<true>(
          ring,
          bars,
          slot,
          phase,
          x,
          p.weights_head + expert * head_bytes + w_off,
          tail,
          (uint32_t)(head_bytes - w_off),
          x_stage,
          w_stage);
    }
    k ^= 1;
    if (k == 0) item_phase ^= 1;
  }
}

// Publisher warp: copies each staged epilogue tile out (the consumers go on with their next item), frees the
// staging buffer once read, and for a GEMM1 tile waits for its writes, then a GPU-scope release and the tile's
// done counter (acquired by other CTAs' producers).
SGL_DEVICE void publish_outputs(uint8_t* base, uint8_t* stg, int lane) {
  volatile long long* queue = reinterpret_cast<volatile long long*>(base + kPublishQueueOff);
  const uint32_t stg_s = smem_u32(stg);
  int seen = 0;
  while (true) {
    int r = ld_acquire_cta(smem_u32(base + kPublishedOff));
    r = __shfl_sync(0xffffffffu, r, 0);  // one value for the warp
    const int avail = r < 0 ? -r - 1 : r;
    while (seen < avail) {
      volatile long long* e = queue + 4 * (seen & 7);
      uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
      int* done = reinterpret_cast<int*>(e[1]);
      const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
      if (kind == 0) {
        if (lane == 0) {
          bulk_s2g(dst, stg_s, amount);
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
      } else {
        for (int i = lane; i < amount * 16; i += 32) {
          const int tok = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(dst + (size_t)tok * kRowBytes + c * 16) =
              *reinterpret_cast<const uint4*>(stg + tok * 272 + c * 16);
        }
      }
      __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
      st_release_cta(smem_u32(base + kStagingFreeOff), seen + 1);
      if (lane == 0 && done != nullptr) {
        if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first
          asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        atomicAdd(done, 1);
      }
      ++seen;
    }
    if (r < 0) break;
    __nanosleep(64);
  }
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

// Grid: one persistent CTA per SM. kFine: the plan may hold 160- and 192-row tiles (remainders rounded to 32 rows from
// 512 tokens); it must match the plan's flag. Dependents (the combine) are released only as CTAs run out of items,
// so they do not take SMs from the work or from concurrent copy kernels while it lasts.
template <bool kFine>
__global__ void __launch_bounds__(kExpertThreads, 1) experts_kernel(const __grid_constant__ ExpertParams params) {
  pdl_wait();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* base = smem_raw + (((raw + 1023) & ~1023u) - raw);
  const uint32_t bars = smem_u32(base);  // full[kNumSlots], empty[kNumSlots], item full[2], item empty[2]
  const uint32_t item_bars = bars + 16 * kNumSlots;
  uint8_t* ring = base + kRingOff;
  uint8_t* stg = ring + kNumSlots * kSlotBytes;
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + kPublishedOff) = 0;
    *reinterpret_cast<volatile int*>(base + kQueuedOff) = 0;
    *reinterpret_cast<volatile int*>(base + kStagingFreeOff) = 0;
    for (int s = 0; s < kNumSlots; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * kNumSlots + 8 * s, kConsumerThreads);  // every consumer lane releases a slot
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(item_bars + 8 * k, 1);
      mbar_init(item_bars + 16 + 8 * k, kConsumerThreads);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int num_tiles = *params.num_tiles;
  const int num_gemm1_items = num_tiles * kGemm1NTiles;
  const int num_items = num_gemm1_items + num_tiles * kGemm2NTiles;
  // registers: 128 x 40 (producer warpgroup) + 256 x 232 (consumers) = the CTA's 384 x 168 at launch
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      produce_items(params, base, bars, num_tiles);
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      publish_outputs(base, stg, threadIdx.x - 32);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  volatile int* item_ring = reinterpret_cast<volatile int*>(base + kItemRingOff);
  int slot = 0, k = 0;
  uint32_t phase = 0, item_phase = 0;
  while (true) {
    mbar_wait(item_bars + 8 * k, item_phase);
    const int item = item_ring[k];
    const int4 ti = *reinterpret_cast<const int4*>(base + kItemTileOff + 16 * k);
    named_bar_sync(1, kConsumerThreads);
    mbar_arrive(item_bars + 16 + 8 * k);  // every reader orders its own read before the producer reuses the entry
    if (item >= num_items) {
      if (threadIdx.x == 128) {  // the publisher drains its queue and exits
        const int queued = *reinterpret_cast<volatile int*>(base + kQueuedOff);
        st_release_cta(smem_u32(base + kPublishedOff), -(queued + 1));
      }
      pdl_launch_dependents();
      break;
    }
    k ^= 1;
    if (k == 0) item_phase ^= 1;
    bool second;
    int tile, ntile;
    item_coords(item, num_gemm1_items, second, tile, ntile);
    const ExpertGemm& p = second ? params.gemm2 : params.gemm1;
    int* done = second ? nullptr : params.gemm1_done + tile;
    switch (ti.z) {
      case 32:
        run_item<32>(p, base, ring, stg, bars, slot, phase, ti.x, ti.y, ntile, !second, done, ti.w);
        break;
      case 64:
        run_item<64>(p, base, ring, stg, bars, slot, phase, ti.x, ti.y, ntile, !second, done, ti.w);
        break;
      case 128:
        run_item<128>(p, base, ring, stg, bars, slot, phase, ti.x, ti.y, ntile, !second, done, ti.w);
        break;
      case 160:
        if constexpr (kFine) {
          run_item<160>(p, base, ring, stg, bars, slot, phase, ti.x, ti.y, ntile, !second, done, ti.w);
        }
        break;
      case 192:
        if constexpr (kFine) {
          run_item<192>(p, base, ring, stg, bars, slot, phase, ti.x, ti.y, ntile, !second, done, ti.w);
        }
        break;
      default:
        run_item<256>(p, base, ring, stg, bars, slot, phase, ti.x, ti.y, ntile, !second, done, ti.w);
        break;
    }
  }
}

}  // namespace muse_pf2

// ---------------------------------------------------------------------------------------------------------------
// Host entry points
// ---------------------------------------------------------------------------------------------------------------

template <auto kKernel>
void set_expert_smem_once() {
  static const bool configured = [] {
    host::RuntimeDeviceCheck(
        ::cudaFuncSetAttribute(kKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, muse_pf2::kExpertSmemBytes));
    return true;
  }();
  (void)configured;
}

/// \brief The expert kernel of the Muse Spark pf2 MoE (one EP rank's 32 local experts), built with stock
/// silu_and_mul's fast-math flags.
struct MusePf2Experts {
  /// \brief Both expert GEMMs (GEMM1 + SiLU-mul, GEMM2) for the planned tiles, persistent on `num_ctas` CTAs.
  /// \param w13_codes [E, 8192, 2048] uint8 and w13_scales [E, 8192, 256] uint8 hold w13's repacked weight blocks
  ///        (see repack); likewise w2 [E, 4096, *].
  /// \param w13_global_scale [E] fp32 and w2_global_scale [E] fp32: Marlin's bf16 global scales times 2^119.
  /// \param xt [rows, 4096] bf16 gathered input; inter [rows, 4096] bf16 scratch; y [rows, 4096] bf16 out (y may
  ///        alias xt: a tile's GEMM2 rows are written only after all of its GEMM1 reads of xt are complete).
  /// \param counters [1 + max tiles] int32, zeroed by route_map.
  static void experts(
      tvm::ffi::TensorView w13_codes,
      tvm::ffi::TensorView w13_scales,
      tvm::ffi::TensorView w2_codes,
      tvm::ffi::TensorView w2_scales,
      tvm::ffi::TensorView w13_global_scale,
      tvm::ffi::TensorView w2_global_scale,
      tvm::ffi::TensorView xt,
      tvm::ffi::TensorView inter,
      tvm::ffi::TensorView y,
      tvm::ffi::TensorView tiles,
      tvm::ffi::TensorView num_tiles,
      tvm::ffi::TensorView counters,
      int64_t num_ctas,
      bool fine) {
    using namespace host;
    auto E = SymbolicSize{"num_experts"};
    auto R = SymbolicSize{"rows"};
    auto M = SymbolicSize{"max_tiles"};
    auto Z = SymbolicSize{"num_counters"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({E, 2 * muse_pf2::kHidden, muse_pf2::kHidden / 2})
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(w13_codes);
    TensorMatcher({E, 2 * muse_pf2::kHidden, muse_pf2::kHidden / 16})
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(w13_scales);
    TensorMatcher({E, muse_pf2::kHidden, muse_pf2::kHidden / 2})
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(w2_codes);
    TensorMatcher({E, muse_pf2::kHidden, muse_pf2::kHidden / 16})
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(w2_scales);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device).verify(w13_global_scale);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device).verify(w2_global_scale);
    TensorMatcher({R, muse_pf2::kHidden}).with_dtype<bf16_t>().with_device(device).verify(xt);
    TensorMatcher({R, muse_pf2::kHidden}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({R, muse_pf2::kHidden}).with_dtype<bf16_t>().with_device(device).verify(y);
    TensorMatcher({M, 4}).with_dtype<int32_t>().with_device(device).verify(tiles);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_tiles);
    TensorMatcher({Z}).with_dtype<int32_t>().with_device(device).verify(counters);
    RuntimeCheck(Z.unwrap() >= M.unwrap() + 1, "counters must hold the work counter and one count per tile");
    muse_pf2::ExpertParams params;
    params.gemm1 = muse_pf2::ExpertGemm{
        static_cast<const uint8_t*>(w13_codes.data_ptr()),
        static_cast<const uint8_t*>(w13_scales.data_ptr()),
        static_cast<const float*>(w13_global_scale.data_ptr()),
        static_cast<const uint8_t*>(xt.data_ptr()),
        static_cast<uint8_t*>(inter.data_ptr()),
        16u,
        64u};
    params.gemm2 = muse_pf2::ExpertGemm{
        static_cast<const uint8_t*>(w2_codes.data_ptr()),
        static_cast<const uint8_t*>(w2_scales.data_ptr()),
        static_cast<const float*>(w2_global_scale.data_ptr()),
        static_cast<const uint8_t*>(inter.data_ptr()),
        static_cast<uint8_t*>(y.data_ptr()),
        16u,
        64u};
    params.tiles = static_cast<const int4*>(tiles.data_ptr());
    params.num_tiles = static_cast<const int*>(num_tiles.data_ptr());
    params.work_counter = static_cast<int*>(counters.data_ptr());
    params.gemm1_done = params.work_counter + 1;
    auto launch = LaunchKernel(
        static_cast<unsigned>(num_ctas), muse_pf2::kExpertThreads, device.unwrap(), muse_pf2::kExpertSmemBytes);
    if (fine) {
      set_expert_smem_once<muse_pf2::experts_kernel<true>>();
      launch.enable_pdl(true)(muse_pf2::experts_kernel<true>, params);
    } else {
      set_expert_smem_once<muse_pf2::experts_kernel<false>>();
      launch.enable_pdl(true)(muse_pf2::experts_kernel<false>, params);
    }
  }
};

}  // namespace sglang
