# Adapted from the MoE part of kernels/muse_prefill_layer.py of https://github.com/keell0renz/muse-open-kernel-challenge
# (commit 890809c; Copyright 2026 team keell0renz (Bohdan Agarkov); Apache License 2.0), which is based on vjeux/okc-2026
# muse_prefill_layer.py as published by alygg77/okc-muse-spark-kernels (Apache-2.0). Notices retained from the source
# file:
#   Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache
#   License 2.0.
#   Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# (The source file's notices for ZhimaoL/sglang concern its prefill attention kernels, which are not included.)
# Changes for SGLang: see the module docstring.
"""Fused NVFP4 routed experts for large token batches (prefill) on Hopper.

One expert-parallel rank owns 32 of the model's 256 experts; every token picks 8 experts. For a batch of T tokens the
op runs, on the current stream and without host synchronisation (so it can be captured in a CUDA graph):

1. ``moe_local_routes_kernel``: the batch's routes to this rank's experts and each route's row inside its expert, in
   token order (deterministic);
2. ``moe_gather_kernel``: copies each token's row into its routes' token tiles (tiles of up to 256 rows per expert)
   and writes the tile plan;
3. ``moe_fused_persistent``: both expert GEMMs (gate/up with SwiGLU, then down) in one persistent launch, NVFP4
   weights dequantised exactly in registers as the wgmma A operand, BF16 activations, FP32 accumulation;
4. ``_combine_kernel`` (Triton): per route, the post-expert RMSNorm, times the routing weight, summed per token --
   the arithmetic of SGLang's ``fused_post_expert_norm_weighted_sum``.

The kernels are adapted from the MoE part of a Muse Spark prefill-layer kernel (see the notice above). Changes: only
the MoE path is kept; routing comes from the caller's top-k ids; the pre-expert norm is left to the caller; the GEMM1
epilogue uses SGLang's own SiLU on bf16-rounded gate/up values; ``repack_wgs_kernel`` rebuilds this kernel's weight
layout from the layout of ``muse_spark_fused_moe_w4a16`` (the kernel for smaller batches).

Every launch is checked on the host (dtypes, sizes, alignment) before it is made; a failed check raises. The one
wait between CTAs (a GEMM2 item waits for its token tile's GEMM1 items) has a bounded twin build
(``VARIANT_BOUNDED``) for start-up checks: it gives up after 20 ms and counts the event instead of waiting forever.

The weights use this kernel's own layout (``repack_reference`` documents it); ``repack_from_wgs`` builds it from the
layout of ``muse_spark_fused_moe_w4a16``, so only one layout needs to be stored.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.layers.muse_spark.muse_spark_fused_moe_w4a16 import load_inline_isolated

HIDDEN = 4096  # hidden size == expert intermediate size
TOP_K = 8
LOCAL_EXPERTS = 32
KS = 64  # weight blocks hold 64 K elements
WBLK = 4608  # bytes per (128-row n-tile, 64-K stage) block: 4096 code bytes + 512 scale bytes
W13_TILES = 2 * HIDDEN // 128
W2_TILES = HIDDEN // 128
W13_BYTES = LOCAL_EXPERTS * W13_TILES * KS * WBLK
W2_BYTES = LOCAL_EXPERTS * W2_TILES * KS * WBLK
MIN_TILE_ROWS = 32  # smallest token tile
TILE_SLACK = 64  # extra tile slots in the plan, beyond the bound
MAX_PADDED_ROWS_PER_EXPERT = 256
FINE_MIN_T = 512  # from this token count, remainder tiles round to 32 rows (plan and kernel must agree)
SMEM_BYTES = 227 * 1024  # dynamic shared memory of the fused kernel
# decode-kernel (WGS) piece bytes: 8192 code bytes + 1024 scale bytes, or 768 with 6-bit scales
WGS_PIECE_BYTES = {False: 8192 + 1024, True: 8192 + 768}
REPACK_SMEM_BYTES = 8 * WGS_PIECE_BYTES[False]
# fused-kernel builds (``variant`` argument): the kernel, and its twin whose cross-CTA wait gives up after 20 ms
VARIANT_DEFAULT, VARIANT_BOUNDED = 0, 1

CUDA_SRC = r"""// Fused NVFP4 x BF16 routed-expert MoE for large token batches (one GPU = 32 local experts of 256, top-8 routing).
// Adapted from the MoE part of kernels/muse_prefill_layer.py of keell0renz/muse-open-kernel-challenge (Apache-2.0;
// portions Copyright vjeux, https://github.com/vjeux/okc-2026, commit f35a41e; based on alygg77/okc-muse-spark-kernels),
// with: only the MoE path kept, the routing replaced by a deterministic local-route kernel, the pre-expert norm left
// to the caller, SGLang's SiLU in the GEMM1 epilogue, and a weight-layout bridge from muse_spark_fused_moe_w4a16's layout.
//
// out^T[w_rows, tokens] = W_e[w_rows, K] (NVFP4, dequantized in registers) x X^T[K, tokens] (BF16)
// sm_90: warp-specialized (1 producer warpgroup issuing cp.async.bulk, 2 consumer warpgroups
//        running wgmma m64nNk16 with the weights as the register A operand).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

// ---- programmatic dependent launch: every kernel lets its successor launch as soon as all of its blocks
// are running, and waits for its predecessor's results before touching global memory (a no-op when the kernel was not
// launched with the PDL attribute) ----
__device__ __forceinline__ void pdl_enter() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
// Before lane 0 hands a ring slot back, the whole warp's generic reads of it are ordered before the arrive (a warp
// barrier: the memory model orders the other lanes' LDS before lane 0's release only through it).
// MOE_ALLLANE_RELEASE: every lane arrives on the slot's empty barrier (count 32 per warp), so each lane's own reads are
// ordered before its own arrive without a warp barrier.
#define MOE_ALLLANE_RELEASE 1  // v70: formally ordered slot release, measured free
#define REL_LANES (MOE_ALLLANE_RELEASE ? 32 : 1)

namespace fused_moe_w4a16_prefill {

constexpr int KS = 64;        // k-stages of 64 elements (K = 4096)
constexpr int WBLK = 4608;    // bytes per (ntile, kstage) weight block: 4096 code bytes + 512 scale bytes

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// L2 prefetch of a weight block a few stages ahead of its TMA load (fire and forget: no smem, no barrier), so the
// weight stream keeps more bytes in flight than the 4-slot ring holds. MOE_L2PF = distance in stages (0: off).
#define MOE_L2PF 1  // Oct 26: 1 + ALL = +0.29% (search r21, x24)
#define MOE_L2PF_ALL 1  // 0: small token tiles only (2+ k-blocks per stage); 1: every item
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
// A ring slot whose weight codes and scales the consumers read with generic loads (LDS) is about to be overwritten by
// the async proxy (bulk copy): after the empty-barrier acquire, a proxy fence orders those generic reads before the
// async writes (PTX memory model; compute-sanitizer racecheck flags the slot reuse without it).
DEVI void rel_sync() {
}
DEVI void slot_proxy_fence() {
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
// shared -> global bulk copy (async proxy), tracked per thread with bulk groups
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}


DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// SwiGLU in the GEMM1 epilogue: SGLang's own SiLU, x / (1 + exp(-x)) (the expression of its activation kernel,
// which is also built with --use_fast_math), applied to gate and up values first rounded to bf16, as the stock path
// stores GEMM1's output in bf16 before its SiLU-and-mul.
DEVI float silu_exact(float x) { return x / (1.0f + expf(-x)); }
DEVI float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;           // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32; // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;           // SWIZZLE_128B
  return d;
}

template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
template <> DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
    "}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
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

template <> DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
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

template <> DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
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

template <> DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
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

template <> DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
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

#define MOE_FINE_MASK 6  // extra widths: 1 = 96, 2 = 160, 4 = 192, 8 = 224 (3+ of them: ptxas C7512, wgmma serialized)

DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
DEVI __nv_bfloat162 u32_bf162(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }

// Two E4M3 block scales (low byte: row g, high byte: row g+8) -> bf16x2 of scale * 2^119.
// MOE_FAST_SCALE (prepare checks that no block scale is zero or subnormal): for a normal E4M3 byte b the bf16 bits of
// value * 2^119 are exactly (b << 4) + 0x7780 (exponent rebias 120 + 119, mantissa bits moved up 4): one byte permute
// and one IMAD for the pair.
#ifndef MOE_FAST_SCALE
#define MOE_FAST_SCALE 1
#endif
DEVI uint32_t scale_pair(uint32_t s2) {
#if MOE_FAST_SCALE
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
DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
#if MOE_FAST_SCALE
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;  // m16 opaque: IMAD on the FMA pipe
#else
  return scale_pair((w >> (16 * hi)) & 0xFFFF);
#endif
}

// 8 E2M1 codes -> 4 bf16x2 A-fragment registers (scaled). The repack places each code's bits so that one rotate and
// one mask put it in place: a register half holds (sign << 15 | magnitude << 6), which as bf16 bits is exactly
// e2m1 * 2^-126 (subnormal for magnitude 1), times scale * 2^119. Bit positions in q (sign, m2, m1, m0):
//   a0 (row g):    code A (15, 8, 7, 6),   code B (31, 24, 23, 22)    q & M
//   a1 (row g+8):  code A (21, 14, 13, 12), code B (5, 30, 29, 28)    rotr(q, 6) & M
//   a2 (row g):    code A (25, 18, 17, 16), code B (9, 2, 1, 0)       rotr(q, 10) & M
//   a3 (row g+8):  code A (11, 4, 3, 10),  code B (27, 20, 19, 26)    rotl(q, 4) & 0x81808180 | rotr(q, 4) & 0x00400040
// (9 ALU ops for 8 weights, no IMAD shifts; the repack in the template writes this layout.)
// Dequant layout (via the scout): 7 integer-pipe ops + 2 IMAD shifts per 8 weights. Two of the shifts
// become multiplies by 16 / 64 held in registers (m16 = 16 + opaque 0, m64 = 64 + opaque 0), which run on the FMA pipe
// as IMAD instead of on the half-rate integer pipe. Bit positions in q (m0, m1, m2, sign):
//   a0: code A (6, 7, 8, 15),   code B (22, 23, 24, 31)   q & M
//   a1: code A (2, 3, 4, 11),   code B (18, 19, 20, 27)   (q * 16) & M
//   a2: code A (28, 29, 30, 5), code B (12, 13, 14, 21)   rotl(q, 10) & M
//   a3: code A (0, 1, 26, 9),   code B (16, 17, 10, 25)   (q * 64) & 0x80C080C0 | rotl(q, 14) & 0x01000100
DEVI uint32_t opaque_zero() {
  uint32_t z;
  asm volatile("mov.u32 %0, 0;" : "=r"(z));
  return z;
}
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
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
  const uint8_t* wrep;   // [E][NT][KS][WBLK]
  const uint8_t* xt;     // activations in tile layout (byte base; a tile starting at row r0 is at r0 * 8192)
  const int4* tiles;     // (expert, row0, n, 0)
  const int* ntiles;     // device scalar
  const float* gscale;   // [E]
  uint8_t* out;          // GATED: tile layout (bytes); else row-major bf16 [rows, 4096]
  int NT;
  int smem_bytes;
  int* counter;          // persistent kernel work queue (zeroed before launch)
  int flags;             // experiments only (0 in production): bit 2 = skip the NVFP4 conversion
  uint32_t mul16, mul64;  // 16 and 64, from the host: multiplies by them stay IMAD (FMA-heavy pipe), since ptxas sees
                          // through an inline-asm zero and turns `x * (16 + 0)` back into an integer-pipe shift
};
#define MOE_OPAQUE_MUL 1

// ---- persistent variant: grid = #SMs, items (tile, ntile) round-robin, fixed slot ring + separate staging ----
constexpr int SLOT = 43008;     // bytes per ring slot (1024-aligned): fits kps k-stages of any tile size
constexpr int NSLOT = 4;

// k-blocks per ring stage by token-tile size (a stage must fit SLOT: N=32 allows 1/2/4, N=64 and 128 1/2, N=256 1)
#define MOE_KPS32 4
#define MOE_KPS64 2
#define MOE_KPS128 2
#define MOE_GROUP4_MAX 128  // token tiles up to this size commit one wgmma group per stage (see GROUP4)
// tile widths: 32, 64 (small: weight-conversion-bound), 96, 128 (two k-blocks a stage), 160..256 in steps of 32 (one
// k-block a stage; an expert's last tile is its remaining rows rounded up to 32, not to 128/256)
DEVI int kps_for(int n) { return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128)); }
// a stage (kps k-blocks of X and W) must fit its ring slot and kps must divide the 64 k-blocks (Oct 26: the search's
// "kps64_4 +0.16%" was a kernel writing 8 KB past each slot: 4 x (64 x 128 + 4608) = 51200 > SLOT)
static_assert(MOE_KPS32 * (32 * 128 + WBLK) <= SLOT && 64 % MOE_KPS32 == 0, "MOE_KPS32: stage does not fit a ring slot");
static_assert(MOE_KPS64 * (64 * 128 + WBLK) <= SLOT && 64 % MOE_KPS64 == 0, "MOE_KPS64: stage does not fit a ring slot");
static_assert(MOE_KPS128 * (128 * 128 + WBLK) <= SLOT && 64 % MOE_KPS128 == 0, "MOE_KPS128: stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");

// Copy-out queue in shared memory (fused sm_90 kernel): pubq = base + 256, 8 entries of 32 bytes {dst, done, kind,
// bytes or tokens}; base + 240 = jobs published (st.release by consumer thread 0; negative = -(count + 1) at exit),
// base + 244 = consumer thread 0's own count, base + 248 = jobs whose staging reads the publisher has finished.
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;  // base + 244
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  reinterpret_cast<volatile int*>(e)[6] = row0;   // CIT (GEMM2): the tile's first row and real row count
  reinterpret_cast<volatile int*>(e)[7] = nreal;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}
// consumer thread 0: wait until the publisher has read every queued staging buffer
DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// pubq (fused sm_90 kernel): instead of fencing and bumping `done` itself, the consumers hand the GEMM1 n-tile's
// completion to the producer warpgroup's publisher warp (smem queue at pubq = base + 256, published count at base + 240,
// consumer thread 0's running count at base + 244), so the next item's main loop does not wait for the store fence.
// Fused kernel threads: producer warpgroup at 0..127 (thread 0 issues the loads, warp 1 publishes), consumers at
// 128..383.
#define MOE_CB 128  // first consumer thread
#define MOE_FUSED_THREADS 384
template <int N, int CB>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                        int e, int row0, int ntile, bool GATED, int* done, volatile long long* pubq, int nreal) {
#define MOE_IMAD_MAXN 64  // IMAD shifts only for small token tiles (N=128 measured 2-3% slower with them)
  const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
  // small tiles: multipliers ptxas cannot see (host values), so the shifts run as IMAD on the FMA-heavy pipe
  const uint32_t m16 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;
  const uint32_t m64 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
  constexpr int XB = N * 128;  // X bytes per k-stage
  const int ctid = threadIdx.x - CB;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  // small token tiles: the wgmma is short, so one commit group carries a whole k-stage (4 x k16) and the next
  // stage's conversions overlap it (one group in flight, double-buffered A fragments)
#define MOE_G4_96 0  // 96-row tiles in the grouped path compile to wgmma serialization for the whole kernel (C7512)
  constexpr bool GROUP4 = N <= MOE_GROUP4_MAX && (N != 96 || MOE_G4_96);
  // small token tiles: a commit group's MMAs are shorter than the wgmma latency, so consecutive groups accumulate into
  // two independent register sets (summed before the epilogue) instead of one dependency chain
#define MOE_NACC2 1
  // MOE_NACC2 = 0: one accumulator everywhere, so a row's sums do not depend on its tile size (bitwise-deterministic
  // outputs even though the router places rows with atomics)
  // MOE_NACC4 (tiles up to MOE_NACC4_MAXN tokens): the k16 steps of a group also alternate between two sets, so each
  // group is two short dependency chains instead of one of four (four accumulator sets in all)
#define MOE_NACC4 1
#define MOE_NACC4_MAXN 32
  constexpr int NACC = (GROUP4 && MOE_NACC2) ? ((MOE_NACC4 && N <= MOE_NACC4_MAXN) ? 4 : 2) : 1;
  float acc[128];
  float acc2[128];  // only the first N/2 are live (and only when NACC > 1)
  float acc3[128], acc4[128];  // NACC == 4 only
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;
  uint32_t afrag[GROUP4 ? 8 : 2][4];  // two k-blocks of A fragments (k-block parity)
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  // packed weights/scales are loaded one k-block ahead, across stage boundaries too
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
        nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);
      }

      // the k-block's X tile sits kk * XB bytes into the slot: its descriptor is the slot's plus kk * XB / 16
      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_rs<N>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                               : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
                      afrag[(kk & 1) * 4 + j], desc + 2 * j, 1);
        wg_commit();
        wg_wait<1>();
        // the previous stage's MMAs are complete after the first wait of this stage: hand its slot back early
        if (kk == 0 && prev >= 0) {
          rel_sync();
          if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) {
            rel_sync();
            if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
          }
        }
      }
    }
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  }
  wg_wait<0>();
  rel_sync();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
  if constexpr (NACC > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 2) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc2[i]) + acc3[i];
  } else if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
  }
  // ---- epilogue through the dedicated staging buffer ----
  const float cs = p.gscale[e] * 128.f;
  if (pubq && ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);  // previous item's copy-out is done with the staging buffer
  if (GATED) {
    const int q = wg * 4 + w;
    // stmatrix.trans: the accumulator fragment of an 8-token group is an 8x8 matrix [row g][token]; stored transposed,
    // each token's 8 rows (16 bytes) land in its tile-layout chunk in one instruction per 4 groups
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        // rows g / g+8 of the warp's 16-row slice are gate / up of one intermediate column
        const float h0 = silu_exact(round_bf16(acc[4 * jj] * cs)) * round_bf16(acc[4 * jj + 2] * cs);
        const float h1 = silu_exact(round_bf16(acc[4 * jj + 1] * cs)) * round_bf16(acc[4 * jj + 3] * cs);
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                   "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    if (pubq) {  // fused sm_90: the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar_sync(1, 256);
      if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
    } else {
      named_bar_sync(1, 256);
      uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
      const uint4* src = reinterpret_cast<const uint4*>(stg);
      for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
      if (done) {  // fused kernel: publish this n-tile of the tile's intermediate rows
        __threadfence();
        named_bar_sync(1, 256);
        if (ctid == 0) atomicAdd(done, 1);
      }
    }
  } else {
    const int c0 = (wg * 4 + w) * 16 + g;
    // halves of up to 128 tokens through the 128-row staging buffer: half 1 (tiles over 128 rows) holds N - 128 rows
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, 256);  // (half 0 was copied out by the consumers themselves)
      // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
      if constexpr (NJ >= 2) {
#pragma unroll
        for (int j2 = 0; j2 < NJ / 2; ++j2) {
          uint32_t r[4];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int ai = 4 * (2 * j2 + u + half * 16);
            r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));
            r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));
          }
          const int m = lane >> 3, rr = lane & 7;
          const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
          const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                       "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
        }
      } else {
#pragma unroll
        for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            const int tl = 8 * jj + 2 * t + b;
            const int ai = 4 * (jj + half * 16) + b;
            __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
            r[c0] = __float2bfloat16_rn(acc[ai] * cs);
            r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);
          }
        }
      }
      constexpr int ntok = 8 * NJ;
      // the last half goes to the publisher warp (its copy loop overlaps the next item); a first half is copied by the
      // consumers, since the second half needs the staging buffer right away
      if (pubq && half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, 256);
        if (ctid == 0)
          enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1, ntok, row0, nreal);
      } else {
        named_bar_sync(1, 256);
        for (int i = ctid; i < ntok * 16; i += 256) {
          const int tl = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
              *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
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
  Args g1, g2;     // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)
  int* done;       // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)
  int* hang;       // BOUNDED builds only: incremented when a GEMM2 wait gives up (nullptr otherwise)
  int flags;       // bit 8: fine remainder tiles (FINE instantiation); bits 0/1 (load X / W only for an item's first
                   // stages) are timing experiments of the original kernel and always 0 here
};

// The only wait on other CTAs: a GEMM2 item's producer waits for its tile's 64 GEMM1 n-tiles. It cannot deadlock (a
// GEMM2 item is taken from the queue only after every GEMM1 item has been taken by a running CTA, and GEMM1 items never
// wait). BOUNDED builds give up after this long, count the event in fa.hang and go on (with wrong data): a diagnostic
// twin that turns a missed hand-off into a wrong result instead of a hang.
#define MOE_BOUNDED_WAIT_NS 20000000ull  // 20 ms (a whole 16k-token MoE takes ~4 ms)

template <int FINE, bool BOUNDED>
__global__ void __launch_bounds__(MOE_FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {
  pdl_enter();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * NSLOT;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t* ring = base + 1024;
  uint8_t* stg = ring + NSLOT * SLOT;
  // publisher queue (sm_90): count at base + 240, 32 done-pointers at base + 256
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    for (int s = 0; s < NSLOT; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      int k = 0;
      uint32_t iph = 0;
      while (true) {
        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
        const int item = atomicAdd(fa.g1.counter, 1);
        iring[k] = item;
        mbar_arrive(ibar + 8 * k);
        if (item >= nitems) break;
        const bool second = item >= n1;
        const Args& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
        const int4 ti = p.tiles[tile];
        const int e = ti.x, row0 = ti.y, n = ti.z;
        if (second) {
          const int need = fa.g1.NT;
          int v;
          unsigned long long t0 = 0;
          if constexpr (BOUNDED) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
            if (v >= need) break;
            if constexpr (BOUNDED) {
              unsigned long long now;
              asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
              if (now - t0 > MOE_BOUNDED_WAIT_NS) {
                atomicAdd(fa.hang, 1);
                break;
              }
            }
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_for(n);
        const uint32_t xb = n * 128;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        const bool pf = MOE_L2PF > 0 && (MOE_L2PF_ALL || kps >= 2);
        if (pf) {  // the item's first stages: a head start while the previous item's last stages are consumed
          for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
        }
        for (int it = 0; it < KS / kps; ++it) {
          if (pf && it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
          slot_proxy_fence();
          const uint32_t full = bars + 8 * slot;
          const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;
          mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? kps * WBLK : 0) + (!lx && !lw ? 16 : 0));
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          if (lx) bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          if (lw) bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
          if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);
          if (++slot == NSLOT) { slot = 0; ph ^= 1; }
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
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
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
          } else {  // token rows of 256 bytes (272-byte staging pitch): the warp copies them, 16 bytes per lane
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          }
          __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          if (lane == 0) {
            if (d) {
              if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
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
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      if (MOE_ALLLANE_RELEASE || threadIdx.x == MOE_CB) mbar_arrive(ibar + 16 + 8 * k);  // all: each reader orders its own read
      if (item >= nitems) {
        if (threadIdx.x == MOE_CB) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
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
        case 32: consumer_item<32, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w); break;
        case 64: consumer_item<64, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w); break;
        case 128: consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w); break;
        case 160:
          if constexpr (FINE != 0)
            consumer_item<160, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w);
          break;
        case 192:
          if constexpr (FINE != 0)
            consumer_item<192, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w);
          break;
        default: consumer_item<256, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w); break;
      }
    }
  }
}

// ---- routing plan: per-expert tiles of 256 rows plus one remainder tile of 32/64/128/256 ----
// an expert's last (remainder) tile: 32 or 64 rows when it fits, else the rows rounded up to 32
DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (!fine) return r <= 128 ? 128 : 256;
  if ((MOE_FINE_MASK & 1) && r <= 96) return 96;
  if (r <= 128) return 128;
  if ((MOE_FINE_MASK & 2) && r <= 160) return 160;
  if ((MOE_FINE_MASK & 4) && r <= 192) return 192;
  if ((MOE_FINE_MASK & 8) && r <= 224) return 224;
  return 256;
}
#define MOE_SPLIT_REM 1
// an expert's remainder rows as one or two tiles: without fine widths, 129..192 rows become 128 + 32/64 (cheaper than
// one 256-row tile: ~22 + 11..16 vs ~41 us per weight n-tile item)
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
  if (MOE_SPLIT_REM && !fine && r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128, 0);
  } else {
    na = rem_tile(r, fine);
    nb = 0;
  }
}
DEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
                    int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {
  const int fine = order >> 8;  // bit 8: fine remainder tiles (the expert kernel must be the FINE instantiation)
  order &= 255;
  // Tile list order (the persistent kernel takes items from it through an atomic counter):
  //   0: expert order; 1: biggest first (all 256-row tiles, then 128, 64, 32: longest-processing-time);
  //   2: the 256/128-row (compute-bound) tiles biggest first with the 64/32-row (weight-streaming) tiles spread
  //      between them, the last fifth of the small tiles at the end.
  // Each expert's rows stay contiguous (offsets) in tile-row order.
  const int c = counts[e];  // one warp, lane e = expert e
  const int full = c >> 8, r = c & 255;
  int nr, nb;  // remainder tile widths (nb: second remainder tile or 0)
  rem_tiles(r, fine, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
  // size classes, widest first: 256, 224, 192, 160, 128, 96 ("big", tensor-bound), 64, 32 ("small")
  // cnt: [0] rows, [1 + k] tiles of class k (k = 0..7), [9] tiles
  int cnt[10];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 8; ++k) cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
  cnt[9] = nt;
  int incl[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
  }
  int tot[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
  const int r0 = incl[0] - rows;
  offsets[e] = r0;
  rows_per_expert[e] = rows;
  if (e == 31) *ntiles = tot[9];
  if (order == 0) {
    const int t0 = incl[9] - nt;
    for (int i = 0; i < full; ++i) tiles[t0 + i] = make_int4(e, r0 + 256 * i, 256, 256);
    if (nr) tiles[t0 + full] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
    if (nb) tiles[t0 + full + 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
    return;
  }
  // class bases in widest-first order; big ranks k (classes 0..5), small ranks j (classes 6, 7)
  int cbase[8];
  {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { cbase[k] = (k == 6) ? 0 : acc; acc = (k == 5) ? 0 : acc + tot[1 + k]; }
  }
  const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6], S = tot[7] + tot[8];
  auto pos_big = [&](int k) -> int {
    if (order == 1 || B == 0) return k;
    return k + min(S, (4 * k * S) / (5 * B));
  };
  auto pos_small = [&](int j) -> int {
    if (order == 1) return B + j;
    if (B == 0) return j;
    const int lim = (4 * S) / 5;
    const int bb = j < lim ? (5 * B * (j + 1) + 4 * S - 1) / (4 * S) : B;
    return j + bb;
  };
  // class 0 (256): this expert's full tiles and a 256-row remainder, at in-class ranks incl - cnt ..
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i) tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k) tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, 32, r);
  // a split remainder's second tile (32 or 64 rows; the first one, 128 rows, was placed above)
  if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}

// ---- scatter each token's row into its local routes' tile slots ----
// p: [T, 4096] bf16 (already pre-expert-normalized by the caller); lid/pos: [T, 8]; counts: [32]. Writes xt (tile
// layout: a tile starting at row r0 is at byte r0 * 8192, 64 k-stages of n * 128 bytes, 128-byte swizzle by row),
// zero-fills each tile's pad rows and sets rrow[t * 8 + k] = the route's row (or -1 for a route to another rank).
// Every block works out the expert offsets itself (one warp scan over the 32 counts); block 0 also writes the whole
// plan (offsets, tile list, tile count, rows per expert) for the expert kernel. Grid: T token blocks + 32 * 8
// pad-fill blocks.
#define MOE_PADFILL_PARTS 8  // pad-fill blocks per expert (fewer blocks: the gather grid fits one wave at small T)
__global__ void __launch_bounds__(256, 1) moe_gather_kernel(const __nv_bfloat16* __restrict__ p, const int* __restrict__ lid,
                                                            const int* __restrict__ pos, const int* __restrict__ counts,
                                                            uint8_t* __restrict__ xt, int* __restrict__ rrow, int T,
                                                            int* __restrict__ offsets_out, int4* __restrict__ tiles,
                                                            int* __restrict__ ntiles, int* __restrict__ rows_out, int order) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int fine = order >> 8;
  __shared__ int off_s[32];
  if (tid < 32) {
    const int c = counts[tid];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    const int rows = full * 256 + nr + nb;
    int v = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (tid >= o) v += a2;
    }
    off_s[tid] = v - rows;
    if (blockIdx.x == 0) plan_warp(counts, offsets_out, tiles, ntiles, rows_out, order, tid);
  }
  const int* offsets = off_s;
  if (tok >= T) {
    __syncthreads();
    // pad-row zero fill: block (T + e*PARTS + part) zeroes part of expert e's pad rows
    const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    // remainder tile(s): pad rows [used, width) of each; tile layout: 64 stage blocks of width * 128 B
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += MOE_PADFILL_PARTS) {
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  // thread handles elements [16*tid, 16*tid+16): stage tid/4, chunks 2*(tid%4), 2*(tid%4)+1
  const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 16);
  const uint4 v0 = src[0], v1 = src[1];
  // the token's routes (row base, tile rows, row in tile), worked out by 8 threads while the row load is in flight
  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  __syncwarp();  // warp 0: off_s is complete
  if (tid < 8) {
    const int k = tid;
    const int l = lid[tok * 8 + k];
    if (l < 0) {
      rrow[tok * 8 + k] = -1;
      mn[k] = 0;
    } else {
      const int ps = pos[tok * 8 + k];
      const int c = counts[l];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, fine, nr, nb);
      const int tl = ps >> 8;
      int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {  // a split remainder's second tile
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      rrow[tok * 8 + k] = row0 + lr;
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
  }
  __syncthreads();
  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = v0;
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = v1;
  }
}

// ---- local routes of one rank: topk ids (global expert ids, [T, 8]) -> lid (local expert or -1), pos (the route's
// row inside its expert) and counts[32]. Positions follow the order of the flattened route index t * 8 + k, so the
// layout of every expert's rows (and so every row's tile) is the same on every run. One block per local expert; each
// thread scans a contiguous run of routes twice (count, then assign after a block-wide exclusive scan). Block 0 also
// marks the routes of other ranks (lid -1, pos 0). ----
constexpr int ROUTE_THREADS = 1024;
__global__ void __launch_bounds__(ROUTE_THREADS) moe_local_routes_kernel(const int* __restrict__ ids, int n, int lo,
                                                                         int nloc, int* __restrict__ lid,
                                                                         int* __restrict__ pos, int* __restrict__ counts) {
  __shared__ int warp_base[ROUTE_THREADS / 32];
  const int e = blockIdx.x, expert = lo + e;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int per = (n + ROUTE_THREADS - 1) / ROUTE_THREADS;
  const int begin = min(n, tid * per), end = min(n, begin + per);
  int mine = 0;
  for (int i = begin; i < end; ++i) mine += ids[i] == expert;
  int incl = mine;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  if (lane == 31) warp_base[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    const int tot = warp_base[lane];
    int wi = tot;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, wi, o);
      if (lane >= o) wi += v;
    }
    warp_base[lane] = wi - tot;
  }
  __syncthreads();
  int next = warp_base[warp] + incl - mine;
  for (int i = begin; i < end; ++i) {
    const int x = ids[i];
    if (x == expert) {
      lid[i] = e;
      pos[i] = next++;
    } else if (e == 0 && (x < lo || x >= lo + nloc)) {
      lid[i] = -1;
      pos[i] = 0;
    }
  }
  if (tid == ROUTE_THREADS - 1) counts[e] = next;
}

// ---- weight layout bridge: the decode kernel's large-batch ("WGS") layout -> this kernel's layout ----
// Both layouts hold the same NVFP4 codes and e4m3 block scales; this is a byte permutation (codes move between
// 32-bit words and bit slots; scales move as 8-byte runs), plus the exact expansion of 6-bit scales when the WGS copy
// stores them that way (SC6: every scale byte in 0x40..0x7F, stored as byte - 0x40).
//
// WGS, per expert and matrix (R rows; unit = 256 rows): [unit][stage st (256 K)][piece q (64 rows)][PB bytes], a piece
//   = 8192 code bytes [grp 4][warp 4][lane 32][4 words] + scales (1024 bytes [warp][g][t][j][h], or 768 with SC6).
//   K is permuted inside every stage, and the gate/up rows are interleaved and permuted (see the decode kernel's packer).
// This kernel, per expert and matrix: [n-tile (128 rows)][k-stage ks (64 K)][4608 bytes]: 4096 code bytes
//   [wg 2][w 4][g 8][t 4][j 4 words] + 512 scale bytes [wg][w][g][j][half], natural K order.
// A word here (n-tile, ks, wg, w, g, t, j) takes its codes from two WGS words of one lane: X (grp = t >> 1) and Y
// (grp = 2 + (t >> 1)); register slots 0 and 1 of the output come from X, 2 and 3 from Y, and the source slots are
// 0/1 for even t, 2/3 for odd t. A code keeps its bits within a slot; moving between slots is a rotation per bit group.
constexpr int WGS_CODE_BYTES = 8192;
constexpr uint32_t SLOT01 = 0x89DC89DCu;     // bits of register slots 0 and 1 (see convert8)
constexpr uint32_t SLOT23 = 0x76237623u;     // bits of register slots 2 and 3
constexpr uint32_t MV0_2_ROT22 = 0x81D081D0u;  // slot 0 -> slot 2, and the m2 bits of slot 1 -> slot 3: rotate left 22
constexpr uint32_t MV1_3_ROT30 = 0x080C080Cu;  // slot 1 -> slot 3, other bits: rotate left 30
constexpr uint32_t MV2_0_ROT10 = 0x74207420u;  // slot 2 -> slot 0, and the m2 bits of slot 3 -> slot 1: rotate left 10
constexpr uint32_t MV3_1_ROT2 = 0x02030203u;   // slot 3 -> slot 1, other bits: rotate left 2
DEVI uint32_t rotl32(uint32_t x, int s) { return __funnelshift_l(x, x, s); }
DEVI uint32_t bridge_word(uint32_t x, uint32_t y, bool odd) {
  if (!odd) return (x & SLOT01) | rotl32(y & MV0_2_ROT22, 22) | rotl32(y & MV1_3_ROT30, 30);
  return rotl32(x & MV2_0_ROT10, 10) | rotl32(x & MV3_1_ROT2, 2) | (y & SLOT23);
}
// The 8 scale bytes [j][h] of WGS thread slot tau of a piece (scales at piece offset 8192).
DEVI uint2 wgs_scales(const uint8_t* piece, int tau, bool sc6) {
  if (!sc6) return *reinterpret_cast<const uint2*>(piece + WGS_CODE_BYTES + tau * 8);
  // SC6: plane W (128 x 4 bytes) then plane H (128 x 2 bytes); byte n = 4 v_n | 2-bit piece of v_6 (n < 3) or v_7
  const uint32_t wb = *reinterpret_cast<const uint32_t*>(piece + WGS_CODE_BYTES + tau * 4);
  const uint32_t hb = *reinterpret_cast<const uint16_t*>(piece + WGS_CODE_BYTES + 512 + tau * 2);
  uint32_t v[8];
#pragma unroll
  for (int n = 0; n < 4; ++n) v[n] = (wb >> (8 * n + 2)) & 63u;
  v[4] = (hb >> 2) & 63u;
  v[5] = (hb >> 10) & 63u;
  v[6] = (wb & 3u) | (((wb >> 8) & 3u) << 2) | (((wb >> 16) & 3u) << 4);
  v[7] = ((wb >> 24) & 3u) | ((hb & 3u) << 2) | (((hb >> 8) & 3u) << 4);
  uint2 out;
  out.x = (v[0] + 0x40u) | ((v[1] + 0x40u) << 8) | ((v[2] + 0x40u) << 16) | ((v[3] + 0x40u) << 24);
  out.y = (v[4] + 0x40u) | ((v[5] + 0x40u) << 8) | ((v[6] + 0x40u) << 16) | ((v[7] + 0x40u) << 24);
  return out;
}
// Grid (16 stages, 16 groups, experts); 256 threads; dynamic smem = pieces * piece_bytes.
// gated (gate/up, 8192 rows): group m = n-tiles 4m..4m+3 <- WGS units 2m, 2m+1 (8 pieces), 16 output blocks.
// not gated (down, 4096 rows): group ub = n-tiles 2ub, 2ub+1 <- WGS unit ub (4 pieces), 8 output blocks.
__global__ void __launch_bounds__(256) repack_wgs_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                                        long long src_bytes, long long dst_bytes, int gated,
                                                        int piece_bytes, int sc6) {
  extern __shared__ __align__(16) uint8_t pieces[];
  const int st = blockIdx.x, grp = blockIdx.y, e = blockIdx.z, tid = threadIdx.x;
  const int units = gated ? 32 : 16, ntiles = gated ? 64 : 32;
  const long long src_e = (long long)units * 16 * 4 * piece_bytes;
  const long long dst_e = (long long)ntiles * KS * WBLK;
  // load: gated -> units 2m (pieces 0..3) and 2m+1 (pieces 4..7); else unit ub (pieces 0..3); each run contiguous
  const int nunits = gated ? 2 : 1;
  const int run = 4 * piece_bytes / 16;  // uint4 per unit
  for (int u = 0; u < nunits; ++u) {
    const int unit = gated ? 2 * grp + u : grp;
    const long long off = e * src_e + ((long long)unit * 16 + st) * 4 * piece_bytes;
    const uint4* s = reinterpret_cast<const uint4*>(src + off);
    uint4* d = reinterpret_cast<uint4*>(pieces + u * 4 * piece_bytes);
    if (off + (long long)run * 16 > src_bytes) return;  // (never: the host sizes the grid from the tensors)
    for (int i = tid; i < run; i += 256) d[i] = s[i];
  }
  __syncthreads();
  const int nblk = gated ? 16 : 8;
  // codes: one output block (4096 bytes) per pass, one 16-byte chunk (4 words) per thread
  for (int b = 0; b < nblk; ++b) {
    const int ntl = b >> 2, kl = b & 3;
    const int nt = gated ? 4 * grp + ntl : 2 * grp + ntl, ks = 4 * st + kl;
    const int c = tid, wg = c >> 7, w = (c >> 5) & 3, g = (c >> 2) & 7, t = c & 3;
    int piece, warp_a, lane_a;
    if (gated) {
      piece = (w & 1) * 4 + (wg | ((g >> 2) << 1));
      warp_a = ((g >> 1) & 1) | ((w >> 1) << 1);
      lane_a = ((g & 1) | (ntl << 1)) * 4 + kl;
    } else {
      piece = wg + 2 * ntl;
      warp_a = w;
      lane_a = g * 4 + kl;
    }
    const uint8_t* pc = pieces + piece * piece_bytes;
    const uint4 xq = *reinterpret_cast<const uint4*>(pc + (((t >> 1) * 4 + warp_a) * 32 + lane_a) * 16);
    const uint4 yq = *reinterpret_cast<const uint4*>(pc + (((2 + (t >> 1)) * 4 + warp_a) * 32 + lane_a) * 16);
    const bool odd = t & 1;
    const uint4 o = make_uint4(bridge_word(xq.x, yq.x, odd), bridge_word(xq.y, yq.y, odd), bridge_word(xq.z, yq.z, odd),
                               bridge_word(xq.w, yq.w, odd));
    const long long doff = e * dst_e + ((long long)nt * KS + ks) * WBLK + c * 16;
    if (doff + 16 <= dst_bytes) *reinterpret_cast<uint4*>(dst + doff) = o;
  }
  // scales: 64 runs of 8 bytes per output block
  for (int i = tid; i < nblk * 64; i += 256) {
    const int b = i >> 6, r8 = i & 63;
    const int ntl = b >> 2, kl = b & 3;
    const int nt = gated ? 4 * grp + ntl : 2 * grp + ntl, ks = 4 * st + kl;
    const int wg = r8 >> 5, w = (r8 >> 3) & 3, g = r8 & 7;
    int piece, tau;
    if (gated) {
      piece = (w & 1) * 4 + (wg | ((g >> 2) << 1));
      tau = ((((g >> 1) & 1) | ((w >> 1) << 1)) * 8 + ((g & 1) | (ntl << 1))) * 4 + kl;
    } else {
      piece = wg + 2 * ntl;
      tau = (w * 8 + g) * 4 + kl;
    }
    const uint2 s = wgs_scales(pieces + piece * piece_bytes, tau, sc6 != 0);
    const long long doff = e * dst_e + ((long long)nt * KS + ks) * WBLK + 4096 + r8 * 8;
    if (doff + 8 <= dst_bytes) *reinterpret_cast<uint2*>(dst + doff) = s;
  }
}

}  // namespace fused_moe_w4a16_prefill

// ------------------------------------------------------------------------------------------------ host launchers
// Each returns the CUDA error of its launch (0 = success); the C++ wrappers turn a non-zero code into an exception.
using namespace fused_moe_w4a16_prefill;

// Launch with programmatic stream serialization (PDL): the kernel may start while its predecessor finishes; every
// kernel here calls pdl_enter() (griddepcontrol.wait) before touching global memory.
template <typename... KArgs, typename... As>
static inline cudaError_t launch_pdl(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, As... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g;
  cfg.blockDim = b;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
}

static Args make_args(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out,
                      int NT, int smem, int* counter) {
  Args a;
  a.wrep = (const uint8_t*)wrep; a.xt = (const uint8_t*)xt; a.tiles = (const int4*)tiles; a.ntiles = ntiles;
  a.gscale = gscale; a.out = (uint8_t*)out; a.NT = NT; a.smem_bytes = smem; a.counter = counter; a.flags = 0; a.mul16 = 16u; a.mul64 = 64u;
  return a;
}

int moe_prefill_init(int smem, int repack_smem) {
  const cudaFuncAttribute at = cudaFuncAttributeMaxDynamicSharedMemorySize;
  cudaError_t e = cudaFuncSetAttribute(moe_fused_persistent<0, false>, at, smem);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(moe_fused_persistent<1, false>, at, smem);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(moe_fused_persistent<0, true>, at, smem);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(moe_fused_persistent<1, true>, at, smem);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(repack_wgs_kernel, at, repack_smem);
  return (int)e;
}

int moe_prefill_local_routes(const int* ids, int n, int lo, int nloc, int* lid, int* pos, int* counts, cudaStream_t st) {
  moe_local_routes_kernel<<<nloc, ROUTE_THREADS, 0, st>>>(ids, n, lo, nloc, lid, pos, counts);
  return (int)cudaGetLastError();
}

int moe_prefill_gather(const void* p, const int* lid, const int* pos, const int* counts, void* xt, int* rrow, int T, int* offsets,
              int* tiles, int* ntiles, int* rows, int order, cudaStream_t st) {
  return (int)launch_pdl(moe_gather_kernel, dim3(T + 32 * MOE_PADFILL_PARTS), dim3(256), 0, st, (const __nv_bfloat16*)p,
                         lid, pos, counts, (uint8_t*)xt, rrow, T, offsets, (int4*)tiles, ntiles, rows, order);
}

// variant: 0 = the kernel; 1 = its twin with the bounded GEMM2 wait (hang must point to a zeroed int)
int moe_prefill_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
             const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, int fine, int variant,
             int* hang, cudaStream_t st) {
  FusedArgs fa;
  fa.g1 = make_args(w13, xt, tiles, ntiles, gs13, inter, 64, smem, counter);
  fa.g2 = make_args(w2, inter, tiles, ntiles, gs2, y, 32, smem, counter);
  fa.done = done;
  fa.hang = hang;
  fa.flags = fine ? 1 << 8 : 0;  // must match the instantiation launched below
  const dim3 g((unsigned)nctas), b(MOE_FUSED_THREADS);
  if (variant == 0 && fine) return (int)launch_pdl(moe_fused_persistent<1, false>, g, b, (size_t)smem, st, fa);
  if (variant == 0) return (int)launch_pdl(moe_fused_persistent<0, false>, g, b, (size_t)smem, st, fa);
  if (variant == 1 && hang != nullptr && fine) return (int)launch_pdl(moe_fused_persistent<1, true>, g, b, (size_t)smem, st, fa);
  if (variant == 1 && hang != nullptr) return (int)launch_pdl(moe_fused_persistent<0, true>, g, b, (size_t)smem, st, fa);
  return (int)cudaErrorInvalidValue;
}

int moe_prefill_repack(const void* src, void* dst, long long src_bytes, long long dst_bytes, int gated, int piece_bytes, int sc6,
              int nexp, cudaStream_t st) {
  const dim3 grid(16, 16, (unsigned)nexp);
  const size_t smem = (size_t)(gated ? 8 : 4) * piece_bytes;
  repack_wgs_kernel<<<grid, 256, smem, st>>>((const uint8_t*)src, (uint8_t*)dst, src_bytes, dst_bytes, gated, piece_bytes,
                                              sc6);
  return (int)cudaGetLastError();
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

int moe_prefill_init(int smem, int repack_smem);
int moe_prefill_local_routes(const int* ids, int n, int lo, int nloc, int* lid, int* pos, int* counts, cudaStream_t st);
int moe_prefill_gather(const void* p, const int* lid, const int* pos, const int* counts, void* xt, int* rrow, int T, int* offsets,
              int* tiles, int* ntiles, int* rows, int order, cudaStream_t st);
int moe_prefill_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
             const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, int fine, int variant,
             int* hang, cudaStream_t st);
int moe_prefill_repack(const void* src, void* dst, long long src_bytes, long long dst_bytes, int gated, int piece_bytes, int sc6,
              int nexp, cudaStream_t st);

static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }
static int64_t max_rows(int64_t T) { return T * 8 + 32 * 256; }
static int64_t max_tiles(int64_t T) { return T * 8 / 32 + 64; }
static void check_launch(int err, const char* what) {
  TORCH_CHECK(err == 0, what, ": ", cudaGetErrorString((cudaError_t)err));
}
static void check_i32(const torch::Tensor& t, int64_t numel, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt32 && t.is_contiguous() && t.numel() >= numel, what,
              ": needs a contiguous CUDA int32 tensor of at least ", numel, " elements");
}
static void check_bf16(const torch::Tensor& t, int64_t numel, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.is_contiguous() && t.numel() >= numel, what,
              ": needs a contiguous CUDA bf16 tensor of at least ", numel, " elements");
}
static void check_align16(const torch::Tensor& t, const char* what) {
  TORCH_CHECK(((uintptr_t)t.data_ptr() & 15) == 0, what, ": needs a 16-byte aligned data pointer");
}
// Dynamic shared memory the fused kernel uses: 1 KB of barriers and queues, 4 ring slots of 43,008 B, the epilogue
// staging (at most 128 rows of 272 B) and up to 1 KB of alignment padding.
static const int64_t kFusedSmemMin = 1024 + 4 * 43008 + 128 * 272 + 1024;

void moe_init(int64_t smem, int64_t repack_smem) { check_launch(moe_prefill_init((int)smem, (int)repack_smem), "moe_init"); }

void local_routes(torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts) {
  TORCH_CHECK(nloc == 32 && lo >= 0, "local_routes: 32 local experts expected");
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) == 8 && ids.size(0) > 0, "local_routes: ids must be [T, 8]");
  check_i32(ids, ids.numel(), "ids");
  check_i32(lid, ids.numel(), "lid");
  check_i32(pos, ids.numel(), "pos");
  check_i32(counts, 32, "counts");
  check_launch(moe_prefill_local_routes(ids.data_ptr<int>(), (int)ids.numel(), (int)lo, (int)nloc, lid.data_ptr<int>(),
                               pos.data_ptr<int>(), counts.data_ptr<int>(), cur()), "local_routes");
}

void gather(torch::Tensor p, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts, torch::Tensor xt, torch::Tensor rrow,
            torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor rows, int64_t order) {
  TORCH_CHECK(p.dim() == 2 && p.size(1) == 4096 && p.size(0) > 0, "gather: p must be [T, 4096]");
  const int64_t T = p.size(0);
  check_bf16(p, T * 4096, "p");
  TORCH_CHECK(((uintptr_t)p.data_ptr() & 15) == 0 && ((uintptr_t)xt.data_ptr() & 15) == 0, "gather: 16-byte alignment");
  check_i32(lid, T * 8, "lid");
  check_i32(pos, T * 8, "pos");
  check_i32(counts, 32, "counts");
  check_bf16(xt, max_rows(T) * 4096, "xt");
  check_i32(rrow, T * 8, "rrow");
  check_i32(offsets, 32, "offsets");
  check_i32(tiles, max_tiles(T) * 4, "tiles");
  check_i32(ntiles, 1, "ntiles");
  check_i32(rows, 32, "rows");
  check_align16(tiles, "tiles");  // the plan is written as int4
  check_launch(moe_prefill_gather(p.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(), counts.data_ptr<int>(), xt.data_ptr(),
                         rrow.data_ptr<int>(), (int)T, offsets.data_ptr<int>(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(),
                         rows.data_ptr<int>(), (int)order, cur()), "gather");
}

void fused(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y, torch::Tensor tiles,
           torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas, int64_t smem, torch::Tensor counter,
           torch::Tensor done, int64_t T, int64_t fine, int64_t variant, torch::Tensor hang) {
  TORCH_CHECK(w13.is_cuda() && w13.scalar_type() == torch::kUInt8 && w13.is_contiguous() && w13.numel() == 32LL * 64 * 64 * 4608,
              "fused: w13 must be this kernel's gate/up layout");
  TORCH_CHECK(w2.is_cuda() && w2.scalar_type() == torch::kUInt8 && w2.is_contiguous() && w2.numel() == 32LL * 32 * 64 * 4608,
              "fused: w2 must be this kernel's down layout");
  TORCH_CHECK(T > 0 && nctas > 0 && fine == (T >= 512 ? 1 : 0), "fused: bad token count / grid / fine flag");
  check_bf16(xt, max_rows(T) * 4096, "xt");
  check_bf16(inter, max_rows(T) * 4096, "inter");
  check_bf16(y, max_rows(T) * 4096, "y");
  check_i32(tiles, max_tiles(T) * 4, "tiles");
  check_i32(ntiles, 1, "ntiles");
  check_i32(counter, 1, "counter");
  check_i32(done, max_tiles(T), "done");
  // bulk (TMA) copies read w13 / w2 / xt / inter and write inter; y rows and the plan are accessed 16 bytes at a time
  check_align16(w13, "w13");
  check_align16(w2, "w2");
  check_align16(xt, "xt");
  check_align16(inter, "inter");
  check_align16(y, "y");
  check_align16(tiles, "tiles");
  int smem_limit = 0;
  TORCH_CHECK(cudaDeviceGetAttribute(&smem_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, (int)w13.get_device()) == cudaSuccess &&
              smem >= kFusedSmemMin && smem <= smem_limit, "fused: dynamic shared memory ", smem, " outside [", kFusedSmemMin,
              ", ", smem_limit, "]");
  TORCH_CHECK(gs13.is_cuda() && gs13.scalar_type() == torch::kFloat32 && gs13.numel() == 32, "fused: gs13 must be fp32 [32]");
  TORCH_CHECK(gs2.is_cuda() && gs2.scalar_type() == torch::kFloat32 && gs2.numel() == 32, "fused: gs2 must be fp32 [32]");
  int* h = nullptr;
  if (variant == 1) {
    check_i32(hang, 1, "hang");
    h = hang.data_ptr<int>();
  }
  check_launch(moe_prefill_fused(w13.data_ptr(), w2.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(), tiles.data_ptr<int>(),
                        ntiles.data_ptr<int>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), (int)nctas, (int)smem,
                        counter.data_ptr<int>(), done.data_ptr<int>(), (int)fine, (int)variant, h, cur()), "fused");
}

void repack(torch::Tensor src, torch::Tensor dst, int64_t gated, int64_t piece_bytes, int64_t sc6) {
  TORCH_CHECK((sc6 && piece_bytes == 8960) || (!sc6 && piece_bytes == 9216), "repack: piece size does not match sc6");
  const int64_t units = gated ? 32 : 16, ntiles = gated ? 64 : 32;
  TORCH_CHECK(src.is_cuda() && src.scalar_type() == torch::kUInt8 && src.is_contiguous() &&
              src.numel() == 32LL * units * 16 * 4 * piece_bytes, "repack: src must be the 32-expert WGS copy");
  TORCH_CHECK(dst.is_cuda() && dst.scalar_type() == torch::kUInt8 && dst.is_contiguous() &&
              dst.numel() == 32LL * ntiles * 64 * 4608, "repack: dst must be the 32-expert layout");
  TORCH_CHECK(((uintptr_t)src.data_ptr() & 15) == 0 && ((uintptr_t)dst.data_ptr() & 15) == 0, "repack: 16-byte alignment");
  check_launch(moe_prefill_repack(src.data_ptr(), dst.data_ptr(), (long long)src.numel(), (long long)dst.numel(), (int)gated,
                         (int)piece_bytes, (int)sc6, 32, cur()), "repack");
}
"""

_FUNCTIONS = ["moe_init", "local_routes", "gather", "fused", "repack"]
_EXT = None


def extension():
    """Compile (once per process) and return the extension; sm_90 only."""
    global _EXT
    if _EXT is None:
        import hashlib

        major, minor = torch.cuda.get_device_capability()
        if major != 9:
            raise RuntimeError("the fused W4A16 MoE prefill kernel needs an sm_90 GPU")
        arch = "%d%da" % (major, minor)
        tag = hashlib.sha1((CUDA_SRC + CPP_SRC).encode()).hexdigest()[:12]
        module = load_inline_isolated(
            name="fused_moe_w4a16_prefill_%s_sm%s" % (tag, arch),
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=_FUNCTIONS,
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_%s,code=sm_%s" % (arch, arch),
                "-std=c++20",
                "--use_fast_math",
            ],
            verbose=False,
        )
        module.moe_init(SMEM_BYTES, REPACK_SMEM_BYTES)
        _EXT = module
    return _EXT


def max_rows(T: int) -> int:
    """Rows of the token-tile buffers for T tokens (every route plus each expert's padding)."""
    return T * TOP_K + LOCAL_EXPERTS * MAX_PADDED_ROWS_PER_EXPERT


def max_tiles(T: int) -> int:
    """Upper bound on the plan's tile count for T tokens (min-size tiles + slack)."""
    return T * TOP_K // MIN_TILE_ROWS + TILE_SLACK


@triton.jit
def _combine_kernel(
    y_ptr,
    rrow_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    eps,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
):
    # SGLang's fused_post_expert_norm_weighted_sum, reading each route's row through rrow (-1: another rank's route)
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    w = tl.load(w_ptr + offs).to(tl.float32)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        row = tl.load(rrow_ptr + tok * TOPK + k)
        if row >= 0:
            x = tl.load(y_ptr + row.to(tl.int64) * H + offs).to(tl.float32)
            if WEIGHT_FIRST:
                y = x * w
                var = tl.sum(y * y, axis=0) / H
                y = y * tl.rsqrt(var + eps)
            else:
                var = tl.sum(x * x, axis=0) / H
                y = x * tl.rsqrt(var + eps) * w
            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            acc += y * s
    tl.store(out_ptr + tok.to(tl.int64) * H + offs, acc.to(out_ptr.dtype.element_ty))


def routed_experts(
    hidden,
    topk_ids,
    topk_weights,
    w13,
    w2,
    gs13,
    gs2,
    lo,
    norm_weight,
    eps,
    weight_first=True,
    variant=VARIANT_DEFAULT,
    hang=None,
):
    """Routed-expert output of this rank, fully combined: ``out[T, 4096]`` bf16.

    hidden        [T, 4096] bf16, already normalised by the pre-expert norm
    topk_ids      [T, 8] global expert ids; routes outside ``lo .. lo + 31`` belong to other ranks
    topk_weights  [T, 8] routing weights
    w13, w2       this kernel's weight layout (``repack_from_wgs`` / ``repack_reference``)
    gs13, gs2     fp32 [32] per-expert global scales (gate/up: one scale per expert, as the Marlin path uses)
    norm_weight   [4096] effective post-expert RMSNorm weight; eps, weight_first: the norm's form
    variant       VARIANT_DEFAULT; VARIANT_BOUNDED (start-up twin: GEMM2 waits give up after 20 ms and count in
                  ``hang``, a zeroed int32 [1])
    """
    T = int(hidden.shape[0])
    if hidden.dim() != 2 or hidden.shape[1] != HIDDEN or T == 0:
        raise ValueError(
            f"routed_experts: hidden must be [T > 0, {HIDDEN}], got {tuple(hidden.shape)}"
        )
    if tuple(topk_ids.shape) != (T, TOP_K) or tuple(topk_weights.shape) != (T, TOP_K):
        raise ValueError(
            f"routed_experts: topk_ids {tuple(topk_ids.shape)} and topk_weights {tuple(topk_weights.shape)} "
            f"must both be [{T}, {TOP_K}]"
        )
    ext = extension()
    dev = hidden.device
    x = hidden.contiguous()
    if x.data_ptr() & 15:  # rows are read 16 bytes at a time
        x = x.clone()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    i32 = dict(dtype=torch.int32, device=dev)
    lid = torch.empty((T, TOP_K), **i32)
    pos = torch.empty((T, TOP_K), **i32)
    counts = torch.empty((LOCAL_EXPERTS,), **i32)
    offsets = torch.empty((LOCAL_EXPERTS,), **i32)
    rows = torch.empty((LOCAL_EXPERTS,), **i32)
    tiles = torch.empty((max_tiles(T), 4), **i32)
    ntiles = torch.empty((1,), **i32)
    zb = torch.zeros(
        (1 + max_tiles(T),), **i32
    )  # work counter | per-tile GEMM1 completion
    rrow = torch.empty((T, TOP_K), **i32)
    xt = torch.empty((max_rows(T), HIDDEN), dtype=torch.bfloat16, device=dev)
    inter = torch.empty_like(xt)
    y = xt  # the down projection's rows overwrite the gathered input rows (each tile's input is dead by then)
    fine = 1 if T >= FINE_MIN_T else 0
    ext.local_routes(ids, lo, LOCAL_EXPERTS, lid, pos, counts)
    ext.gather(
        x, lid, pos, counts, xt, rrow, offsets, tiles, ntiles, rows, 1 | (fine << 8)
    )
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    no_hang = hang if hang is not None else zb[:0]
    ext.fused(
        w13,
        w2,
        xt,
        inter,
        y,
        tiles,
        ntiles,
        gs13,
        gs2,
        nsm,
        SMEM_BYTES,
        zb[0:1],
        zb[1:],
        T,
        fine,
        variant,
        no_hang,
    )
    out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    _combine_kernel[(T,)](
        y,
        rrow,
        norm_weight,
        tw,
        out,
        eps,
        TOPK=TOP_K,
        H=HIDDEN,
        WEIGHT_FIRST=weight_first,
        num_warps=8,
        num_stages=2,
    )
    return out


def local_routes(topk_ids, lo):
    """(lid, pos, counts) from moe_local_routes_kernel (``route_reference`` computes the same with torch)."""
    ext = extension()
    ids = topk_ids.to(torch.int32).contiguous()
    lid = torch.empty_like(ids)
    pos = torch.empty_like(ids)
    counts = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=ids.device)
    ext.local_routes(ids, lo, LOCAL_EXPERTS, lid, pos, counts)
    return lid, pos, counts


def repack_from_wgs(wgs13, wgs2, sc6, out13=None, out2=None):
    """This kernel's layout from muse_spark_fused_moe_w4a16's copies (its state's ``w13`` and ``w2``)."""
    ext = extension()
    dev = wgs13.device
    if out13 is None:
        out13 = torch.empty((W13_BYTES,), dtype=torch.uint8, device=dev)
    if out2 is None:
        out2 = torch.empty((W2_BYTES,), dtype=torch.uint8, device=dev)
    pb = WGS_PIECE_BYTES[bool(sc6)]
    ext.repack(wgs13, out13, 1, pb, int(bool(sc6)))
    ext.repack(wgs2, out2, 0, pb, int(bool(sc6)))
    return out13, out2


def route_reference(ids, lo, nloc=LOCAL_EXPERTS):
    """(lid, pos, counts) as moe_local_routes_kernel computes them, with torch ops (validation)."""
    flat = ids.reshape(-1).to(torch.int64)
    local = (flat >= lo) & (flat < lo + nloc)
    e = torch.where(local, flat - lo, torch.zeros_like(flat))
    onehot = torch.zeros((flat.numel(), nloc), dtype=torch.int64, device=ids.device)
    onehot.scatter_(1, e.unsqueeze(1), local.to(torch.int64).unsqueeze(1))
    before = onehot.cumsum(0) - onehot
    pos = torch.where(
        local, before.gather(1, e.unsqueeze(1)).squeeze(1), torch.zeros_like(flat)
    )
    lid = torch.where(local, e, torch.full_like(flat, -1))
    counts = onehot.sum(0)
    return (
        lid.view(ids.shape).to(torch.int32),
        pos.view(ids.shape).to(torch.int32),
        counts.to(torch.int32),
    )


def _codes(packed):
    """uint8 [..., K/2] -> uint8 codes [..., K] (element 2i = low nibble)."""
    lo = packed & 15
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


# Nibble slot i -> bit positions of (m0, m1, m2, sign) in the 32-bit word (see convert8 in CUDA_SRC).
_CODE_POS = {
    3: (6, 7, 8, 15),
    7: (22, 23, 24, 31),
    2: (2, 3, 4, 11),
    6: (18, 19, 20, 27),
    1: (28, 29, 30, 5),
    5: (12, 13, 14, 21),
    0: (0, 1, 26, 9),
    4: (16, 17, 10, 25),
}


def repack_reference(w, sf, gated):
    """The layout from raw NVFP4 tensors (the original kernel's packer; specification of the layout and reference
    for ``repack_from_wgs``). w: uint8 [E, N, 2048]; sf: e4m3 [E, N, 256] -> uint8 [E, N/128, KS, WBLK]."""
    E, N, _ = w.shape
    n_tiles = N // 128
    dev = w.device
    if gated:
        nt = torch.arange(n_tiles, device=dev).view(n_tiles, 1, 1)
        q = torch.arange(8, device=dev).view(1, 8, 1)
        lr = torch.arange(16, device=dev).view(1, 1, 16)
        perm = torch.where(
            lr < 8, 64 * nt + 8 * q + lr, 4096 + 64 * nt + 8 * q + lr - 8
        ).reshape(-1)
    else:
        perm = torch.arange(N, device=dev)
    out = torch.empty((E, n_tiles, KS, WBLK), dtype=torch.uint8, device=dev)
    sf_u8 = sf.view(torch.uint8)
    shifts = torch.tensor(
        [3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev
    )  # (half, hk, b) order below
    pos = torch.tensor(
        [_CODE_POS[int(i)] for i in shifts.tolist()], dtype=torch.int64, device=dev
    )  # [8, 4]
    for e in range(E):
        c = _codes(w[e][perm]).to(torch.int32)  # [N, 4096]
        # rows: [nt, wg, w, half, g]; k: [ks, j, hk, t, b]
        c = c.view(n_tiles, 2, 4, 2, 8, KS, 4, 2, 4, 2)
        # -> [nt, ks, wg, w, g, t, j, half, hk, b]
        c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(
            n_tiles, KS, 2, 4, 8, 4, 4, 8
        )
        # code bit b of the code in nibble slot i goes to bit _CODE_POS[i][b] (b: m0, m1, m2, sign)
        cb = (
            c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev)
        ) & 1  # [..., 8, 4]
        words = (cb << pos).sum((-1, -2)) & 0xFFFFFFFF
        wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(
            torch.uint8
        )
        out[e, :, :, :4096] = wbytes.reshape(n_tiles, KS, 4096)
        s = sf_u8[e][perm].view(
            n_tiles, 2, 4, 2, 8, KS, 4
        )  # rows [nt, wg, w, half, g]; cols [ks, j]
        s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(
            n_tiles, KS, 512
        )  # [nt, ks, wg, w, g, j, half]
        out[e, :, :, 4096:] = s
    return out
