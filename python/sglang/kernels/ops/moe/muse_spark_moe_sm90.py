"""Routed experts of Muse Spark Open (NVFP4 W4A16) on Hopper for batches of up to 1024 tokens.

Kernels (one PDL chain, CUDA-graph capturable, no host syncs):
  1. route    : 1 CTA. Local routes -> expert-sorted pair list (cnt/off, pair->token, pair->weight,
                token/slot->pair), experts ranked by token count, each expert's tokens split into
                balanced token tiles (multiple of 8), item tables, zeroes ss and the work-queue counters.
                Tokens are sorted by local pair count so the finalize can pair heavy with light tokens.
  2. moe_main<MB>: GEMM1 and GEMM2 in one persistent kernel, 1 CTA/SM, 384 threads: 2 consumer warpgroups,
                1 weight-producer warp, 2 x-producer warps and 1 store warp. Work item = (expert,
                R = 128*MB weight rows, token tile) x full K = 4096, taken from an atomic queue in LPT order
                (hot experts first; the token tiles of one expert are interleaved per row tile so their
                weight re-reads hit L2).
                Producer: cp.async.bulk of the pre-packed weight stage (9 KB) + cp.async 16 B of the
                token rows into a 128B-swizzled smem tile (wgmma B operand), 4-slot ring of 41 KB slots.
                Consumers: E2M1*E4M3 -> BF16 exact dequant straight into wgmma A-fragment registers
                (RS wgmma m64nNk16, N = token tile rounded to 8, so each dequantized weight is reused
                by all tokens of the tile), double-buffered A registers, async wgmma.
                GEMM1 epilogue: FP32 global scale, SiLU(gate)*up -> BF16 inter.  GEMM2 epilogue: global
                scale, *(1+w), FP32 y + per-pair sum of squares.  One queue: GEMM1 items, then GEMM2
                items; a GEMM2 item waits (acquire spin, rare) until the 4096/R GEMM1 items of its
                (expert, token tile) have published their inter columns (release counter per segment).
  3. finalize (fused at the end of moe_main after a grid barrier; all CTAs are co-resident):
                out[t] = sum over t's local pairs of topk_w * y * rsqrt(ss/4096 + eps), BF16.

Scheduling details:
  - Hot experts (more than NMAX = 64 tokens) get ceil(cnt / 128) token tiles as items of 128 weight rows
    (MB = 1), so every weight is dequantized once per <= 128 tokens; each consumer warpgroup owns one m64 tile.
    Other experts use 256-row items (MB = 2) with token tiles of <= 64.
  - Registers: after the tables are loaded the producer warpgroup runs setmaxnreg.dec 56 and the two consumer
    warpgroups setmaxnreg.inc 224 (the pool is the CTA's launch allocation); both return to 168 before the
    shared tail (grid barrier, finalize).
  - K-split tail: the GEMM2 items of the smallest experts are queued as two 16-stage K halves that
    red.global.add.f32 their partial sums into rows zeroed by the segment's GEMM1 items; two addends onto +0.0
    give RN(a + b) in either arrival order, so the output is deterministic.
  - Late claim: the weight producer claims its next queue item CLAIM_LEAD stages before the end of the current
    item, so the CTA that frees up first takes the next item.
  - Epilogue staging: consumers write each item's rows to an smem buffer behind the ring; the store warp
    bulk-stores one contiguous row per token and publishes the GEMM1 items.

Numerics: the weights are dequantized exactly, the GEMMs accumulate in FP32 and every value is rounded to BF16
where the Marlin path rounds it (STOCK_ROUND), so the result differs from Marlin's only by the order of the FP32
accumulation.  SiLU uses __fdividef, the division SGLang's own activation kernels compile to on sm_9x
(--use_fast_math).

Exact dequant: E2M1 code in BF16 bits = v*2^-126; E4M3 scale byte b -> BF16 (b<<4)+0x7780 = s*2^119; one bf16x2
multiply gives v*s*2^-7 exactly; 2^7 is folded into the FP32 global scale.  Requires block scales that are
positive normal E4M3 (or zero with zero codes).

Interface (module state = compiled kernels only):
  st  = moe_prepare(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, local_start=0, local_count=32)
  out = moe_forward(x_bf16[M,4096], topk_ids_int32[M,8] (global ids), topk_weights_f32[M,8], st,
                    local_start_dev=None, w_pre=None)  # int32[1] device tensor; local expert = (id - ls) & 255 < count
  split launch (same kernels, e.g. the route on a side stream):
  rt  = moe_route_launch(topk_ids_int32, topk_weights_f32, st, local_start=None)   # {meta, pair_w, tok_pair, ss, ctr}
  out = moe_main_launch(x_bf16, rt, st, w_pre=None)
"""

import ctypes

import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc


H = 4096
I = 4096
TOPK = 8
PIECE = 4608             # one (128-row tile, k64 chunk): 4096 B codes + 512 B scales
NSLOT = 4
# Round to bf16 where the Marlin path does (GEMM outputs, SiLU(gate)*up, the post-expert norm); set before the first
# moe_prepare.  The GEMM2 items store the fp32 accumulator (K halves add into it) and the finalize applies Marlin's
# bf16(bf16(acc) * gs2), so the K-split tail rounds the same way.
STOCK_ROUND = True
WSLOT = 4 * PIECE
XSLOT = 16384
SLOT = 41984             # contiguous ring slot (HMAX 128)
STG_BYTES = 59136        # epilogue staging buffer behind the ring
SMEM_MAIN = 1024 + NSLOT * SLOT + STG_BYTES
META_PT = 512
NCTR = 2 + 512

_WG_NS = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128)


def _wgmma_src():
    out = []
    for n in _WG_NS:
        na = n // 2
        regs = ", ".join(f"%{i}" for i in range(na))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(na))
        out.append(f'''
__device__ __forceinline__ void wgmma_n{n}(float* d, const u32* a, u64 desc, int sc) {{
  asm volatile("{{\\n.reg .pred p;\\n"
               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{na}, %{na + 1}, %{na + 2}, %{na + 3}}}, %{na + 4}, 1, 1, 1, 0;\\n}}"
               : {cons}
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sc));
}}''')
    disp = "\n".join(f"  if (N == {n}) wgmma_n{n}(d, a, desc, sc);" for n in _WG_NS)
    out.append(f'''
template <int N> __device__ __forceinline__ void wgmma_t(float* d, const u32* a, u64 desc, int sc) {{
{disp}
}}''')
    return "\n".join(out)


SRC = r'''
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

#define KDIM 4096
#define NSLOT 4
#define PIECE 4608
#define WSLOT 18432
#define XSLOT 16384
#define SLOT 41984      // ring slot stride: [MB=2: weights 18 KB | x 16 KB] or [hot: weights 9 KB | x 2 x N x 128 B]
#define HOT_XOFF 9216   // hot stage: x tile offset in the slot (after 2 pieces of weights)
#define XLAG 6
#define M_CNT 0
#define M_OFF 32
#define M_GE 64
#define M_GNT 96
#define M_GTS 128
#define M_IB1 160
#define M_IB2 200
#define M_SB 240
#define M_NG 280
#define M_N1 281
#define M_N2 282
#define M_TAB 288
#define M_PT 512
#define HMAX 128      // hot experts (more than NMAX = 64 tokens): 128-row items, token tiles up to HMAX
#ifndef CLAIM_LEAD
#define CLAIM_LEAD 4   // stages before the end of an item's weight issue at which the next item is claimed
#endif
#ifndef KS_MAXN
#define KS_MAXN 8      // K-split only groups whose token tile is <= KS_MAXN
#endif
#ifndef KS_CAP
#define KS_CAP 100       // ... and at most KS_CAP % of gridDim.x G2 items in total
#endif

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 r; asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ u32 pack_bf2(float lo, float hi) { return (u32)f2bf(lo) | ((u32)f2bf(hi) << 16); }
#ifndef STOCK_ROUND
#define STOCK_ROUND 0
#endif
__device__ __forceinline__ float bf16r(float f) { return __uint_as_float(((u32)f2bf(f)) << 16); }
// SGLang's silu_and_mul as built for Hopper (--use_fast_math): g / (1 + 2^(-g log2 e)) * u, approximate ex2 and div, ftz
__device__ __forceinline__ float silu_mul_stock(float g, float u) {
  float t, e, d, q, r;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g), "f"(d));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(u), "f"(q));
  return r;
}
// Marlin's GEMM epilogue: bf16 accumulator, then a bf16 multiply by the bf16 global scale (gs here carries 2^7)
#define MARLIN_ROUND(a, gs) bf16r(bf16r((a) * 128.f) * ((gs) * 0.0078125f))
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// ---- exact E2M1 x E4M3 dequant into an m16k16 A fragment ("rot" bit layout) ----
__device__ __forceinline__ u32 bmul_lo(u32 a, u32 s) {
  u32 d; asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(s)); return d;
}
__device__ __forceinline__ u32 bmul_hi(u32 a, u32 s) {
  u32 d; asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(s)); return d;
}
__device__ __forceinline__ u32 lop_or_and(u32 a, u32 b, u32 c) { u32 d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ u32 imul(u32 a, u32 b) { u32 d; asm("mul.lo.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 lop_and(u32 a, u32 b) { u32 d; asm("and.b32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 shfl_w(u32 a, int s) { u32 d; asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(a), "r"(s)); return d; }
__device__ __forceinline__ u32 madlo(u32 a, u32 b, u32 c) { u32 d; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ u32 madhi(u32 a, u32 b, u32 c) { u32 d; asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ void deq_rots(u32 q, u32 X, u32* a, u32 m4, u32 m64) {
  const u32 M = 0x81C081C0u;
  const u32 r0 = lop_and(imul(q, m4), M);
  const u32 r1 = lop_and(imul(q, m64), M);
  const u32 r2 = lop_and(shfl_w(q, 12), M);
  const u32 r3 = lop_or_and(q, 0x81808180u, lop_and(shfl_w(q, 8), 0x00400040u));
  a[0] = bmul_lo(r0, X); a[1] = bmul_hi(r1, X); a[2] = bmul_lo(r2, X); a[3] = bmul_hi(r3, X);
}

// ---- mbarrier / bulk copy / cp.async ----
__device__ __forceinline__ void mbar_init(u32 bar, u32 count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(u32 bar, u32 bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_arrive_cnt(u32 bar, u32 c) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 bar, u32 phase) {
  u32 ok;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void cp16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16z(u32 dst, const void* src, u32 srcsz) {   // srcsz 0: zero-fill, no global read
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(srcsz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_arrive_noinc(u32 bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 r; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a)); return r;
}
__device__ __forceinline__ uint2 lds64(u32 a) {
  uint2 r; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a)); return r;
}
__device__ __forceinline__ void bar_consumers() { asm volatile("bar.sync 1, 256;" ::: "memory"); }

// ---- wgmma ----
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void keep(u32& r) { asm volatile("" : "+r"(r) :: "memory"); }
__device__ __forceinline__ void keepf(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void keepd(u64& r) { asm volatile("" : "+l"(r) :: "memory"); }
// K-major B tile, 128B swizzle, 8-row atoms of 1024 B
__device__ __forceinline__ u64 make_desc(u32 addr) {
  return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
''' + _wgmma_src() + r'''

// s0 / nst: K range of the item (0 / 32, or a K half 0 / 16, 16 / 16); zr: G1 item of a K-split segment (zero its
// 128-column slice of the segment's y rows before publishing)
struct ItemDesc { int phase, e, p0, n, rt, seg, s0, nst, zr, mb; };   // mb: 1 = hot 128-row item (nst = 64 slot-uses)

// K-split tail plan: the trailing groups of the LPT order (smallest experts) whose token tile is <= KS_MAXN, as many
// whole groups as fit in KS_CAP % of gridDim.x G2 items (16 row tiles per token tile).  Returns the first split group
// (ng if none) and the number of split items.
__device__ __forceinline__ int ks_plan(const int* s_tab, int& nsplit) {
  const int ng = s_tab[M_NG], cap = (int)(gridDim.x * KS_CAP / 100);
  int ns = 0, gs = ng;
  for (int gi = ng - 1; gi >= 0; --gi) {
    const int add = 16 * s_tab[M_GNT + gi];
    if (s_tab[M_GTS + gi] > KS_MAXN || ns + add > cap) break;
    ns += add; gs = gi;
  }
  nsplit = ns;
  return gs;
}

// ---------------------------------------------------------------------------------------------
// consumer: one item (MB m64 blocks per warpgroup per k-piece; MB=2: stage = k64 of 2 x 128 rows,
// MB=1: stage = k128 of 128 rows), N tokens.  acc[mb] is the m64 x N accumulator of warpgroup wg.
// ---------------------------------------------------------------------------------------------
// ---- epilogue staging: consumers -> smem rows -> warp 10 bulk stores ----
struct StgDesc { int phase, seg, n, bytes, stride, pad; unsigned long long dst, dstep; };
struct StgCtx { u32 stg, sfull, sempty; int e; StgDesc* desc; };
#define STG_BYTES 59136   // max(56 tokens x 1040 B (G2, 256 rows fp32 + 16 B pad), 112 x 528 B (hot G2), G1 <= 18432)
__device__ __forceinline__ void sts32(u32 a, u32 v) { asm volatile("st.shared.b32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void sts64f(u32 a, float x, float y) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ void bulk_s2g(unsigned long long dst, u32 src, u32 bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}
// staging buffer free: warp 10 has completed the previous epilogue's bulk stores (they read it)
__device__ __forceinline__ void stg_acquire(const StgCtx& sc) {
  if (sc.e > 0) mbar_wait(sc.sempty, (sc.e - 1) & 1);
}
// hand the staged rows to warp 10: generic smem writes -> async proxy (each writer fences), one arrive per consumer warp
// (count 8; __syncwarp orders the lanes' writes before lane 0's release-arrive), the descriptor from thread 0
__device__ __forceinline__ void stg_release(StgCtx& sc, int phase, int seg, int n, int bytes, int stride, const void* dst,
                                            unsigned long long dstep) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (threadIdx.x == 0) {
    StgDesc* p = sc.desc;
    p->phase = phase; p->seg = seg; p->n = n; p->bytes = bytes; p->stride = stride;
    p->dst = (unsigned long long)dst; p->dstep = dstep;
  }
  if ((threadIdx.x & 31) == 0) mbar_arrive(sc.sfull);
  ++sc.e;
}
__device__ __forceinline__ void red_add2(float* p, float a, float b) {   // y[0] += a, y[1] += b at L2 (relaxed, RN)
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ void ldsm_x4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma16816(float* c, const u32* a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#ifndef MMA_SYNC_MAXN
#define MMA_SYNC_MAXN 16
#endif

template <int MB, int N>
__device__ __forceinline__ void run_item(const ItemDesc& d, int sg0, u32 wring, u32 xring, u32 full0, u32 empty0,
                                         const float* __restrict__ gsc13, const float* __restrict__ gsc2,
                                         u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss,
                                         const u16* __restrict__ pw, u32 k16, u32 k28, u32 m4, u32 m64, int mode,
                                         StgCtx& sc) {
  static_assert(MB == 2, "256-row items only");
  constexpr int KQ = 2, NST = 32, NA = N / 2;
  constexpr bool NSYNC = N <= MMA_SYNC_MAXN;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = warp >> 2, w = warp & 3, g = lane >> 2, t = lane & 3;
  float acc[MB][NA];
#pragma unroll
  for (int m = 0; m < MB; ++m)
#pragma unroll
    for (int i = 0; i < NA; ++i) { acc[m][i] = 0.f; keepf(acc[m][i]); }
  u32 A0[2][2][4][4];
  const u32 woff = ((wg * 4 + w) * 32 + lane) * 16;
  const u32 soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;

  // stage = k128 of the 256-row tile: slot pieces [rows 0-127 k64 #0][#1][rows 128-255 k64 #0][#1]
  int cslot = sg0 % NSLOT;          // ring slot / phase parity of the current stage, tracked incrementally
  u32 cpar = (sg0 / NSLOT) & 1;
  auto load = [&](u32 (&A)[2][2][4][4], int s) {
    const int slot = cslot;
    mbar_wait(full0 + slot * 8, cpar);
    // Proxy rules for this acquire: (1) the weights arrive by TMA (cp.async.bulk, async proxy) and are signalled through
    // the mbarrier's complete_tx, which makes them visible to generic loads (LDS) after this try_wait -- the same rule
    // every CUTLASS TMA consumer relies on, so no fence is needed for them on either path; (2) the x rows are written by
    // cp.async (generic proxy) and signalled by cp.async.mbarrier.arrive: wgmma reads them through the async proxy, so the
    // wgmma path needs fence.proxy.async here; the mma.sync path reads them with ldmatrix (generic proxy) and needs none.
    if (!NSYNC && !(mode & 16)) fence_proxy_async();
    if (mode & 32) return;
    const u32 wb = wring + slot * SLOT;
    uint4 q[2][2];
    uint2 sc[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) { q[j][h] = lds128(wb + (2 * j + h) * PIECE + woff); sc[j][h] = lds64(wb + (2 * j + h) * PIECE + soff); }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const u32 X0 = madlo(lop_and(sc[j][h].x, 0x00FF00FFu), k16, 0x77807780u);
        const u32 X1 = madhi(lop_and(sc[j][h].x, 0xFF00FF00u), k28, 0x77807780u);
        const u32 X2 = madlo(lop_and(sc[j][h].y, 0x00FF00FFu), k16, 0x77807780u);
        const u32 X3 = madhi(lop_and(sc[j][h].y, 0xFF00FF00u), k28, 0x77807780u);
        const uint4 qq = q[j][h];
        if (mode & 2) {  // probe: no dequant
#pragma unroll
          for (int i = 0; i < 4; ++i) { A[j][h][0][i] = qq.x ^ X0; A[j][h][1][i] = qq.y ^ X1; A[j][h][2][i] = qq.z ^ X2; A[j][h][3][i] = qq.w ^ X3; }
        } else {
          deq_rots(qq.x, X0, A[j][h][0], m4, m64);
          deq_rots(qq.y, X1, A[j][h][1], m4, m64);
          deq_rots(qq.z, X2, A[j][h][2], m4, m64);
          deq_rots(qq.w, X3, A[j][h][3], m4, m64);
        }
      }
  };
  auto mma = [&](u32 (&A)[2][2][4][4], int s) {
    const int slot = cslot;
    const u32 xs = xring + slot * SLOT;
    if constexpr (NSYNC) {
      // small token tiles: per-warp mma.sync m16n8k16 (A fragments = the wgmma RS layout; B via ldmatrix from the
      // 128B-swizzled x tile, shared by both 128-row pieces; accumulator layout = wgmma's) -> no warpgroup sync
      const int lr = lane & 7, lc = lane >> 3;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const u32 xh = xs + h * N * 128;
#pragma unroll
        for (int nt = 0; nt < N / 8; ++nt) {
          const int row = nt * 8 + lr;
#pragma unroll
          for (int k2 = 0; k2 < 2; ++k2) {
            u32 b0, b1, b2, b3;
            ldsm_x4(xh + row * 128 + ((((4 * k2) + lc) ^ (row & 7)) << 4), b0, b1, b2, b3);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              mma16816(&acc[j][4 * nt], A[j][h][2 * k2], b0, b1);
              mma16816(&acc[j][4 * nt], A[j][h][2 * k2 + 1], b2, b3);
            }
          }
        }
      }
      return;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int i = 0; i < 4; ++i) keep(A[j][h][kk][i]);
    // one descriptor per stage, the k16 / k64-half steps as immediate adds (start address field = byte offset >> 4; the
    // x tile ends below 256 KB, so the 14-bit field never carries): a descriptor per wgmma costs a dependent chain of
    // uniform ops before each one
    const u64 d0 = make_desc(xs);
    wgmma_fence();
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          wgmma_t<N>(acc[j], A[j][h][kk], d0 + (u64)((h * N * 128 + kk * 32) >> 4), 1);
    wgmma_commit();
  };
  auto keepA = [&](u32 (&A)[2][2][4][4]) {
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int i = 0; i < 4; ++i) keep(A[j][h][kk][i]);
  };
  auto release = [&](int s) {
    // mma.sync path: the slot was read with LDS (weights) and ldmatrix (x tile), generic proxy.  Nothing in the source
    // keeps ptxas from issuing the arrive before those loads have returned (it is free to hoist it above the HMMAs that
    // consume them).  fence.proxy.async (MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S) makes the warp wait for all its
    // loads of the slot and orders them before the async-proxy (TMA) refill.
    // RS-wgmma path: the release follows wgmma.wait_group 0 of the stage's wgmmas (their A registers came from the LDS
    // through the dequant, so those loads had returned at issue; the x tile is read by the wgmma itself, async proxy,
    // complete at the wait) -> no fence needed.
    if constexpr (NSYNC) fence_proxy_async();
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + cslot * 8);
  };

  const int nst = d.nst;
#pragma unroll 1
  for (int s = 0; s < nst; ++s) {
    load(A0, s);
    if (!(mode & 1)) mma(A0, s);
    if constexpr (!NSYNC) wgmma_wait<0>();
    keepA(A0);
    release(s);
    if (++cslot == NSLOT) { cslot = 0; cpar ^= 1u; }
  }
#pragma unroll
  for (int m = 0; m < MB; ++m)
#pragma unroll
    for (int i = 0; i < NA; ++i) keepf(acc[m][i]);

  // ---- epilogue (staged in smem, bulk-stored by warp 10) ----
  const int n = (mode & 8) ? 0 : d.n, p0 = d.p0;
  const bool even = (g & 1) == 0;
  stg_acquire(sc);
  if (d.phase == 1) {
    // inter row slice of a token: 128 bf16 columns [rt 128, +128) = 256 B, staged at 272 B per token (conflict-free)
    constexpr u32 STR = 272;
    const float gs = gsc13[d.e];
#pragma unroll
    for (int m = 0; m < MB; ++m) {
      const int c = m * 64 + wg * 32 + w * 8 + g;   // local inter column (m16 tile = 8 gate + 8 up rows)
#pragma unroll
      for (int j = 0; j < N / 8; ++j) {
#if STOCK_ROUND
        const float va = silu_mul_stock(MARLIN_ROUND(acc[m][4 * j], gs), MARLIN_ROUND(acc[m][4 * j + 2], gs));
        const float vb = silu_mul_stock(MARLIN_ROUND(acc[m][4 * j + 1], gs), MARLIN_ROUND(acc[m][4 * j + 3], gs));
#else
        // silu with __fdividef: SGLang's fast-math numerics (get_activation_cuda_cflags)
        const float ga = acc[m][4 * j] * gs, gb = acc[m][4 * j + 1] * gs;
        const float ua = acc[m][4 * j + 2] * gs, ub = acc[m][4 * j + 3] * gs;
        const float va = __fdividef(ga, 1.f + __expf(-ga)) * ua;
        const float vb = __fdividef(gb, 1.f + __expf(-gb)) * ub;
#endif
        const float pa = __shfl_xor_sync(0xffffffffu, va, 4);
        const float pb = __shfl_xor_sync(0xffffffffu, vb, 4);
        const int ta = 8 * j + 2 * t, tb = ta + 1;
        if (even) {
          if (ta < n) sts32(sc.stg + ta * STR + c * 2, pack_bf2(va, pa));
        } else {
          if (tb < n) sts32(sc.stg + tb * STR + (c - 1) * 2, pack_bf2(pb, vb));
        }
      }
    }
    if (d.zr) {   // K-split segment: zero this row tile's 128-column slice of its y rows (published with inter)
      for (int i = tid; i < n * 32; i += 256)
        *reinterpret_cast<float4*>(yout + (size_t)(p0 + (i >> 5)) * KDIM + d.rt * 128 + (i & 31) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    stg_release(sc, 1, d.seg, n, 256, STR, inter + (size_t)p0 * KDIM + d.rt * 128, KDIM * 2);
  } else {
    const float gs = gsc2[d.e];
    const bool half = d.nst != NST;   // K half of a split item: add into the zeroed y rows (direct reds, not staged)
    // y row slice of a token: 256 fp32 rows [rt 256, +256) = 1 KB, staged at 1040 B per token; 56 tokens fit, the rest
    // (N = 64 only) are stored directly
    constexpr u32 STR = 1040;
    constexpr int JS = N / 8 < 7 ? N / 8 : 7;
#pragma unroll
    for (int m = 0; m < MB; ++m) {
      const int lr = m * 128 + wg * 64 + w * 16 + g;   // local y row
      const int r0 = d.rt * 128 * MB + lr;
      const u16 w0 = pw[r0], w1 = pw[r0 + 8];
#if STOCK_ROUND
      // fp32 accumulator (K halves add their partials); the finalize applies gs2 and (1 + w) as stock rounds them
      (void)w0; (void)w1;
      const float s0 = gs, s1 = gs;
#define SCALE_Y(a, sc_) ((a) * 128.f)
#else
      const float s0 = gs * (1.f + __uint_as_float(((u32)w0) << 16));
      const float s1 = gs * (1.f + __uint_as_float(((u32)w1) << 16));
#define SCALE_Y(a, sc_) ((a) * (sc_))
#endif
#pragma unroll
      for (int j = 0; j < N / 8; ++j) {
        const float y00 = SCALE_Y(acc[m][4 * j], s0), y01 = SCALE_Y(acc[m][4 * j + 1], s0);
        const float y10 = SCALE_Y(acc[m][4 * j + 2], s1), y11 = SCALE_Y(acc[m][4 * j + 3], s1);
        const float p00 = __shfl_xor_sync(0xffffffffu, y00, 4), p01 = __shfl_xor_sync(0xffffffffu, y01, 4);
        const float p10 = __shfl_xor_sync(0xffffffffu, y10, 4), p11 = __shfl_xor_sync(0xffffffffu, y11, 4);
        const int ta = 8 * j + 2 * t, tb = ta + 1;
        if (!half && j < JS) {
          if (even) {
            if (ta < n) { sts64f(sc.stg + ta * STR + lr * 4, y00, p00); sts64f(sc.stg + ta * STR + (lr + 8) * 4, y10, p10); }
          } else {
            if (tb < n) { sts64f(sc.stg + tb * STR + (lr - 1) * 4, p01, y01); sts64f(sc.stg + tb * STR + (lr + 7) * 4, p11, y11); }
          }
        } else if (even) {
          if (ta < n) {
            float* yr = yout + (size_t)(p0 + ta) * KDIM + r0;
            if (!half) {
              *reinterpret_cast<float2*>(yr) = make_float2(y00, p00);
              *reinterpret_cast<float2*>(yr + 8) = make_float2(y10, p10);
            } else { red_add2(yr, y00, p00); red_add2(yr + 8, y10, p10); }
          }
        } else {
          if (tb < n) {
            float* yr = yout + (size_t)(p0 + tb) * KDIM + r0 - 1;
            if (!half) {
              *reinterpret_cast<float2*>(yr) = make_float2(p01, y01);
              *reinterpret_cast<float2*>(yr + 8) = make_float2(p11, y11);
            } else { red_add2(yr, p01, y01); red_add2(yr + 8, p11, y11); }
          }
        }
      }
    }
    stg_release(sc, 2, d.seg, half ? 0 : min(n, JS * 8), 1024, STR, yout + (size_t)p0 * KDIM + d.rt * 256, KDIM * 4);
  }
}

// ---------------------------------------------------------------------------------------------
// moe_main<MB>: persistent, 1 CTA/SM: warps 0-7 = 2 consumer warpgroups, warp 8 = producer.
// GEMM1 + GEMM2 items from one atomic queue (ctr[0]); ctr[2 + seg] = finished GEMM1 items of segment seg.
// ---------------------------------------------------------------------------------------------
// x producer for one item of NB 8-row token blocks: token rows (lane >> 3) + 4i, i < 2 NB, 16 B column chunk lane & 7, into
// the slot's 128B-swizzled B tile.  Rows >= n are zero-filled (src-size 0: no global read; their output columns are never
// stored).  An item is 32 stages = 8 rounds of the 4-slot ring and always starts at slot 0 (stage counter = 32 k), so
// the slots are compile-time constants and the empty-barrier parity of round q is (q + 1) & 1 (round 0 waits on parity 1
// of fresh barriers, which completes at once).
template <int NB>
__device__ __forceinline__ void xprod_item(const ItemDesc& d, int r0, int c, u32 dsw0, u32 dsw1, const u16* __restrict__ x,
                                           const u16* __restrict__ inter, const int* __restrict__ meta, u32 xring,
                                           u32 full0, u32 empty0) {
  static_assert(NSLOT == 4, "constant ring slots assume 4 slots and 16 / 32 stages per item");
  constexpr int NR = 2 * NB, N = 8 * NB, NST = 32;
  const int n = d.n, p0 = d.p0;
  const char* rp[NR];
  u32 sz[NR];
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const int r = r0 + 4 * i;
    const bool ok = i < NR - 2 || r < n;   // rows of the first NB - 1 blocks always exist (n > 8 (NB - 1)): 2 predicates
    sz[i] = ok ? 16u : 0u;
    const int row = d.phase == 1 ? __ldcg(meta + M_PT + p0 + (ok ? r : 0)) : p0 + (ok ? r : 0);
    rp[i] = reinterpret_cast<const char*>((d.phase == 1 ? x : inter) + (size_t)row * KDIM + d.s0 * 128 + c * 8);
  }
  const u32 xb0 = xring + dsw0, xb1 = xring + dsw1;
#pragma unroll 1
  for (int q = 0; q < d.nst / NSLOT; ++q) {
    const u32 par = (q + 1) & 1;
#pragma unroll
    for (int u = 0; u < NSLOT; ++u) {
      mbar_wait(empty0 + 8 * u, par);
#pragma unroll
      for (int kq = 0; kq < 2; ++kq)
#pragma unroll
        for (int i = 0; i < NR; ++i)
          cp16z(((i & 1) ? xb1 : xb0) + u * SLOT + kq * N * 128 + 512 * i, rp[i] + u * 256 + kq * 128, sz[i]);
      cp_arrive_noinc(full0 + 8 * u);
      if ((threadIdx.x & 31) == 0) mbar_arrive(full0 + 8 * u);   // release.cta after this lane's segment acquire (see moe_main)
    }
#pragma unroll
    for (int i = 0; i < NR; ++i) rp[i] += NSLOT * 256;
  }
}

// x producer for one hot item: N = 8 NB token rows (NB in {8, 10, 12, 14, 16}); stage v (k128) into slot v % 4 at
// HOT_XOFF, k64 half kq at + kq N 128 (same 128B-swizzled layout as xprod_item).  32 stages = 8 rounds.  The first
// NB - 2 blocks always exist: hot tiles have n > N - 16 (N >= 80), and the trailing tile of a hot group has
// n >= cnt / ntt - 8 (ntt - 1) >= 56 > 48 (N = 64) for any count <= 512.
template <int NB, int H>
__device__ __forceinline__ void xprod_hot(const ItemDesc& d, int r0, int c, u32 dsw0, u32 dsw1, const u16* __restrict__ x,
                                          const u16* __restrict__ inter, const int* __restrict__ meta, u32 xring,
                                          u32 full0, u32 empty0) {
  static_assert(NSLOT == 4, "constant ring slots assume 4 slots");
  constexpr int NR = 2 * NB, NH = NB;   // rows per lane: all NR of the tile's, this warp's half NH
  const int n = d.n, p0 = d.p0;
  // row indices packed two per register (16 bit each: x rows are tokens, inter rows pairs, both < 65536) from one base
  // pointer -- 64-bit row pointers (STACK 152) or 32-bit offsets (STACK 344) do not fit the producer
  // warpgroup's 56 registers
  const char* xbase = reinterpret_cast<const char*>(d.phase == 1 ? x : inter) + c * 16;
  u32 rw[NH / 2];
  u32 sz[NH];
#pragma unroll
  for (int ii = 0; ii < NH; ++ii) {
    const int i = H * NH + ii;
    const int r = r0 + 4 * i;
    const bool ok = i < NR - 4 || r < n;
    sz[ii] = ok ? 16u : 0u;
    const int row = d.phase == 1 ? __ldcg(meta + M_PT + p0 + (ok ? r : 0)) : p0 + (ok ? r : 0);
    if (ii & 1) rw[ii >> 1] |= (u32)row << 16; else rw[ii >> 1] = (u32)row;
  }
  constexpr int N = 8 * NB;
  const u32 xb0 = xring - WSLOT + HOT_XOFF + dsw0, xb1 = xring - WSLOT + HOT_XOFF + dsw1;
#pragma unroll 1
  for (int q = 0; q < d.nst / NSLOT; ++q) {
    const u32 par = (q + 1) & 1;
#pragma unroll
    for (int u = 0; u < NSLOT; ++u) {
      mbar_wait(empty0 + 8 * u, par);
      // row-major: one 64-bit source address per row, both k64 halves from it (few live registers)
#pragma unroll
      for (int ii = 0; ii < NH; ++ii) {
        const int i = H * NH + ii;
        const char* src = xbase + (size_t)((ii & 1) ? (rw[ii >> 1] >> 16) : (rw[ii >> 1] & 0xFFFFu)) * (KDIM * 2) + u * 256;
        const u32 dst = ((i & 1) ? xb1 : xb0) + u * SLOT + 512 * i;
        cp16z(dst, src, sz[ii]);
        cp16z(dst + N * 128, src + 128, sz[ii]);
      }
      cp_arrive_noinc(full0 + 8 * u);
      if ((threadIdx.x & 31) == 0) mbar_arrive(full0 + 8 * u);   // release.cta after this lane's segment acquire
      // keep ptxas from hoisting the 32 per-row 64-bit addresses out of the slot loop (they do not fit)
#pragma unroll
      for (int j = 0; j < NH / 2; ++j) asm volatile("" : "+r"(rw[j]));
    }
    xbase += NSLOT * 256;
  }
}

// consumer for one hot item: 128-row block d.rt, N tokens, 32 k128 stages, one slot each.
template <int N>
__device__ __forceinline__ void run_hot(const ItemDesc& d, int sg0, u32 wring, u32 xring, u32 full0, u32 empty0,
                                        const float* __restrict__ gsc13, const float* __restrict__ gsc2,
                                        u16* __restrict__ inter, float* __restrict__ yout, const u16* __restrict__ pw,
                                        u32 k16, u32 k28, u32 m4, u32 m64, StgCtx& sc) {
  constexpr int NA = N / 2, NSTG = 32;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = warp >> 2, w = warp & 3, g = lane >> 2, t = lane & 3;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) { acc[i] = 0.f; keepf(acc[i]); }
  u32 A[2][4][4];
  const u32 woff = ((wg * 4 + w) * 32 + lane) * 16;
  const u32 soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  int cslot = sg0 % NSLOT;   // 0 (items start at slot 0)
  u32 cpar = (sg0 / NSLOT) & 1;
#pragma unroll 1
  for (int s = 0; s < NSTG; ++s) {
    mbar_wait(full0 + cslot * 8, cpar);
    // weights: TMA (async proxy) -> LDS after the try_wait, no fence; x rows: cp.async (generic proxy) -> wgmma (async)
    fence_proxy_async();
    const u32 wb = wring + cslot * SLOT;
    uint4 q[2];
    uint2 sc[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) { q[h] = lds128(wb + h * PIECE + woff); sc[h] = lds64(wb + h * PIECE + soff); }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const u32 X0 = madlo(lop_and(sc[h].x, 0x00FF00FFu), k16, 0x77807780u);
      const u32 X1 = madhi(lop_and(sc[h].x, 0xFF00FF00u), k28, 0x77807780u);
      const u32 X2 = madlo(lop_and(sc[h].y, 0x00FF00FFu), k16, 0x77807780u);
      const u32 X3 = madhi(lop_and(sc[h].y, 0xFF00FF00u), k28, 0x77807780u);
      deq_rots(q[h].x, X0, A[h][0], m4, m64);
      deq_rots(q[h].y, X1, A[h][1], m4, m64);
      deq_rots(q[h].z, X2, A[h][2], m4, m64);
      deq_rots(q[h].w, X3, A[h][3], m4, m64);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int i = 0; i < 4; ++i) keep(A[h][kk][i]);
    const u64 d0 = make_desc(wb + HOT_XOFF);   // one descriptor per stage (see run_item)
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      // k64 half h of the x tile
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_t<N>(acc, A[h][kk], d0 + (u64)((h * N * 128 + kk * 32) >> 4), 1);
    }
    wgmma_commit();
    wgmma_wait<0>();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int i = 0; i < 4; ++i) keep(A[h][kk][i]);
    // release after wait_group 0 (A came from registers; the wgmma's x reads are complete): no proxy fence needed
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + cslot * 8);
    if (++cslot == NSLOT) { cslot = 0; cpar ^= 1u; }
  }
#pragma unroll
  for (int i = 0; i < NA; ++i) keepf(acc[i]);
  const int n = d.n, p0 = d.p0;
  const bool even = (g & 1) == 0;
  stg_acquire(sc);
  if (d.phase == 1) {
    // inter row slice of a token: 64 bf16 columns [rt 64, +64) = 128 B, staged at 144 B per token
    constexpr u32 STR = 144;
    const float gs = gsc13[d.e];
    const int c = wg * 32 + w * 8 + g;   // local inter column
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
#if STOCK_ROUND
      const float va = silu_mul_stock(MARLIN_ROUND(acc[4 * j], gs), MARLIN_ROUND(acc[4 * j + 2], gs));
      const float vb = silu_mul_stock(MARLIN_ROUND(acc[4 * j + 1], gs), MARLIN_ROUND(acc[4 * j + 3], gs));
#else
      // silu with __fdividef: SGLang's fast-math numerics (see run_item)
      const float ga = acc[4 * j] * gs, gb = acc[4 * j + 1] * gs;
      const float ua = acc[4 * j + 2] * gs, ub = acc[4 * j + 3] * gs;
      const float va = __fdividef(ga, 1.f + __expf(-ga)) * ua;
      const float vb = __fdividef(gb, 1.f + __expf(-gb)) * ub;
#endif
      const float pa = __shfl_xor_sync(0xffffffffu, va, 4);
      const float pb = __shfl_xor_sync(0xffffffffu, vb, 4);
      const int ta = 8 * j + 2 * t, tb = ta + 1;
      if (even) {
        if (ta < n) sts32(sc.stg + ta * STR + c * 2, pack_bf2(va, pa));
      } else {
        if (tb < n) sts32(sc.stg + tb * STR + (c - 1) * 2, pack_bf2(pb, vb));
      }
    }
    stg_release(sc, 1, d.seg, n, 128, STR, inter + (size_t)p0 * KDIM + d.rt * 64, KDIM * 2);
  } else {
    // y row slice of a token: 128 fp32 rows [rt 128, +128) = 512 B, staged at 528 B per token; 112 tokens fit
    constexpr u32 STR = 528;
    constexpr int JS = N / 8 < 14 ? N / 8 : 14;
    const float gs = gsc2[d.e];
    const int lr = wg * 64 + w * 16 + g;
    const int r0 = d.rt * 128 + lr;
    const u16 w0 = pw[r0], w1 = pw[r0 + 8];
#if STOCK_ROUND
    (void)w0; (void)w1;
    const float s0 = gs, s1 = gs;
#define SCALE_YH(a, sc_) ((a) * 128.f)
#else
    const float s0 = gs * (1.f + __uint_as_float(((u32)w0) << 16));
    const float s1 = gs * (1.f + __uint_as_float(((u32)w1) << 16));
#define SCALE_YH(a, sc_) ((a) * (sc_))
#endif
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      const float y00 = SCALE_YH(acc[4 * j], s0), y01 = SCALE_YH(acc[4 * j + 1], s0);
      const float y10 = SCALE_YH(acc[4 * j + 2], s1), y11 = SCALE_YH(acc[4 * j + 3], s1);
      const float p00 = __shfl_xor_sync(0xffffffffu, y00, 4), p01 = __shfl_xor_sync(0xffffffffu, y01, 4);
      const float p10 = __shfl_xor_sync(0xffffffffu, y10, 4), p11 = __shfl_xor_sync(0xffffffffu, y11, 4);
      const int ta = 8 * j + 2 * t, tb = ta + 1;
      if (j < JS) {
        if (even) {
          if (ta < n) { sts64f(sc.stg + ta * STR + lr * 4, y00, p00); sts64f(sc.stg + ta * STR + (lr + 8) * 4, y10, p10); }
        } else {
          if (tb < n) { sts64f(sc.stg + tb * STR + (lr - 1) * 4, p01, y01); sts64f(sc.stg + tb * STR + (lr + 7) * 4, p11, y11); }
        }
      } else if (even) {
        if (ta < n) {
          float* yr = yout + (size_t)(p0 + ta) * KDIM + r0;
          *reinterpret_cast<float2*>(yr) = make_float2(y00, p00);
          *reinterpret_cast<float2*>(yr + 8) = make_float2(y10, p10);
        }
      } else {
        if (tb < n) {
          float* yr = yout + (size_t)(p0 + tb) * KDIM + r0 - 1;
          *reinterpret_cast<float2*>(yr) = make_float2(p01, y01);
          *reinterpret_cast<float2*>(yr + 8) = make_float2(p11, y11);
        }
      }
    }
    stg_release(sc, 2, d.seg, min(n, JS * 8), 512, STR, yout + (size_t)p0 * KDIM + d.rt * 128, KDIM * 4);
  }
}

// ---- finalize (out of line: the dry pass and the real windows run the same instructions) ----
// out[t] = sum_sl pair_w * y_sl * rsqrt(mean(y_sl^2) + 1e-8), sl in slot order.  Window w = tokens (w, w + NW); a CTA of
// arrival rank r < F takes windows r, r + F, ...; each window's local pairs (token w's slots in order, then w + NW's) are
// processed 4 at a time (one y round trip and one block reduction per 4 pairs).
#ifndef FIN_F
#define FIN_F 64      // finalizing CTAs: at least min(NW, FIN_F) ...
#endif
#ifndef FIN_WPC
#define FIN_WPC 2     // ... and enough for <= FIN_WPC windows each
#endif
#define FIN_WMAX 8    // windows per CTA held in smem (M <= 1024, F >= 64)
__device__ __forceinline__ int fin_ncta(int NW) {
  const int a = NW < FIN_F ? NW : FIN_F, b = (NW + FIN_WPC - 1) / FIN_WPC, f = a > b ? a : b;
  return f < (int)gridDim.x ? f : (int)gridDim.x;
}
__device__ __noinline__ void fin_run(const float* __restrict__ yout, const float* __restrict__ ss, const float* __restrict__ gsc2,
                                     const u16* __restrict__ pw, const int* __restrict__ tok_pair, const float* __restrict__ pair_w,
                                     u16* __restrict__ out, const int* ctr1, int M, int NW, int F, int rank,
                                     const int* __restrict__ fin_tok) {
  __shared__ int s_fl[FIN_WMAX + 1][16][2];   // (pair | token << 30, weight bits); list 0 = the dry pass's
  __shared__ int s_fc[FIN_WMAX + 1], s_ft[FIN_WMAX + 1][2];   // s_ft: the windows' tokens
  __shared__ float s_red4[4][8];
  const int tid = threadIdx.x, lane = tid & 31, wq = tid >> 5;
  const int nwin = (NW - 1 - rank) / F + 1;   // rank < F <= NW
  if (tid == 0) {
    // the pair lists of this CTA's windows (all before the grid is complete), and the dry pass's: 4 x y row 0, tokens 0 1 0 1
    for (int j = 0; j < nwin; ++j) {
      const int w = rank + j * F;
      const int ta = __ldcg(fin_tok + w), tb = M - 1 - w > w ? __ldcg(fin_tok + M - 1 - w) : M;   // heavy + light
      s_ft[1 + j][0] = ta; s_ft[1 + j][1] = tb;
      int pid[16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int t = h == 0 ? ta : tb;
        int4 a = make_int4(-1, -1, -1, -1), b = a;
        if (t < M) {
          a = __ldcg(reinterpret_cast<const int4*>(tok_pair + (size_t)t * 8));
          b = __ldcg(reinterpret_cast<const int4*>(tok_pair + (size_t)t * 8) + 1);
        }
        pid[8 * h + 0] = a.x; pid[8 * h + 1] = a.y; pid[8 * h + 2] = a.z; pid[8 * h + 3] = a.w;
        pid[8 * h + 4] = b.x; pid[8 * h + 5] = b.y; pid[8 * h + 6] = b.z; pid[8 * h + 7] = b.w;
      }
      float pwv[16];
#pragma unroll
      for (int e = 0; e < 16; ++e) pwv[e] = pid[e] >= 0 ? __ldcg(pair_w + pid[e]) : 0.f;
      int cnt = 0;
#pragma unroll
      for (int e = 0; e < 16; ++e)
        if (pid[e] >= 0) { s_fl[1 + j][cnt][0] = pid[e] | ((e >> 3) << 30); s_fl[1 + j][cnt][1] = __float_as_int(pwv[e]); ++cnt; }
      s_fc[1 + j] = cnt;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) { s_fl[0][k][0] = (k & 1) << 30; s_fl[0][k][1] = 0; }
    s_fc[0] = 4;
  }
#if STOCK_ROUND
  // stock's weight-first post-expert norm: z = bf16(y) * bf16(1 + w) in fp32, z * rsqrt(mean(z^2) + eps) * score
  float wf[16];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint2 wv = *reinterpret_cast<const uint2*>(pw + (j * 256 + tid) * 4);
    wf[4 * j] = bf16r(1.f + __uint_as_float(wv.x << 16)); wf[4 * j + 1] = bf16r(1.f + __uint_as_float(wv.x & 0xFFFF0000u));
    wf[4 * j + 2] = bf16r(1.f + __uint_as_float(wv.y << 16)); wf[4 * j + 3] = bf16r(1.f + __uint_as_float(wv.y & 0xFFFF0000u));
  }
#endif
  asm volatile("bar.sync 2, 256;" ::: "memory");
  for (int job = 0; job <= nwin; ++job) {
    if (job == 1) {   // the dry pass is done: wait for the grid (y complete), then the real windows
      if (tid == 0) {
        int v;
        while (true) {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ctr1) : "memory");
          if (v >= (int)gridDim.x) break;
          __nanosleep(100);
        }
      }
      asm volatile("bar.sync 2, 256;" ::: "memory");
      pdl_trigger();
    }
    const int cnt = s_fc[job];
    float acc0[16], acc1[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
    for (int b0 = 0; b0 < cnt; b0 += 4) {
      int pid4[4], tk4[4];
      float pw4[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const bool v = b0 + k < cnt;
        const int e0 = v ? s_fl[job][b0 + k][0] : -1;
        pid4[k] = v ? (e0 & 0x3FFFFFFF) : -1;
        tk4[k] = v ? (e0 >> 30) : 0;
        pw4[k] = v ? __int_as_float(s_fl[job][b0 + k][1]) : 0.f;
      }
      float yv[4][16], q[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int pidx = pid4[k];
        const float4* src = reinterpret_cast<const float4*>(yout + (size_t)(pidx < 0 ? 0 : pidx) * KDIM) + tid;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
          if (pidx >= 0) v = __ldcg(src + j * 256);
          yv[k][4 * j] = v.x; yv[k][4 * j + 1] = v.y; yv[k][4 * j + 2] = v.z; yv[k][4 * j + 3] = v.w;
        }
#if STOCK_ROUND
        // Marlin's epilogue y = bf16(bf16(acc) * gs2) (route left the pair's local expert in ss), then z = y * bf16(1 + w)
        const float gb = pidx >= 0 ? gsc2[__float_as_int(__ldcg(ss + pidx)) & 31] * 0.0078125f : 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) yv[k][i] = bf16r(bf16r(yv[k][i]) * gb) * wf[i];
#endif
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        q[k] = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) q[k] = fmaf(yv[k][i], yv[k][i], q[k]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q[k] += __shfl_xor_sync(0xffffffffu, q[k], o);
      }
      if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) s_red4[k][wq] = q[k];
      }
      asm volatile("bar.sync 2, 256;" ::: "memory");
      float tot[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        tot[k] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[k] += s_red4[k][i];
      }
      asm volatile("bar.sync 2, 256;" ::: "memory");
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (pid4[k] >= 0) {
#if STOCK_ROUND
          const float rs = rsqrtf(tot[k] * (1.f / 4096.f) + 1e-8f), sc = pw4[k];
          if (tk4[k] == 0) {
#pragma unroll
            for (int i = 0; i < 16; ++i) acc0[i] = fmaf(yv[k][i] * rs, sc, acc0[i]);
          } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) acc1[i] = fmaf(yv[k][i] * rs, sc, acc1[i]);
          }
#else
          const float r = pw4[k] * rsqrtf(tot[k] * (1.f / 4096.f) + 1e-8f);
          if (tk4[k] == 0) {
#pragma unroll
            for (int i = 0; i < 16; ++i) acc0[i] = fmaf(r, yv[k][i], acc0[i]);   // explicit FMA: acc += r * y would contract to one anyway
          } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) acc1[i] = fmaf(r, yv[k][i], acc1[i]);
          }
#endif
        }
      }
    }
    if (job > 0) {   // (the dry pass writes nothing but s_red4)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int t = s_ft[job][h];
        if (t >= M) break;
        u32* o = reinterpret_cast<u32*>(out + (size_t)t * KDIM);
        const float* a = h == 0 ? acc0 : acc1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = (j * 256 + tid) * 4;
          *reinterpret_cast<uint2*>(o + col / 2) = make_uint2(pack_bf2(a[j * 4 + 0], a[j * 4 + 1]), pack_bf2(a[j * 4 + 2], a[j * 4 + 3]));
        }
      }
    }
    asm volatile("bar.sync 2, 256;" ::: "memory");   // s_red4 reuse by the next window
  }
}

template <int MB>
__global__ void __launch_bounds__(384, 1)
moe_main(const unsigned char* __restrict__ w13p, const unsigned char* __restrict__ w2p,
         const float* __restrict__ gsc13, const float* __restrict__ gsc2,
         const u16* __restrict__ x, const int* __restrict__ meta, u16* __restrict__ inter,
         float* __restrict__ yout, float* __restrict__ ss, const u16* __restrict__ pw,
         int* __restrict__ ctr, int phase, u32 k16, u32 k28, u32 m4, u32 m64, int mode,
         unsigned long long* __restrict__ tsb, int M, const float* __restrict__ pair_w,
         const int* __restrict__ tok_pair, u16* __restrict__ out, const int* __restrict__ fin_tok) {
  mode = 0;   // production build: probe modes folded away (moe_forward's mode= is ignored)
  // optional globaltimer trace (tsb != nullptr): per CTA 128 slots: [0] entry, [1] tables loaded,
  // [2] producer exit, [3] consumer exit, [4 + 2k] item k desc posted, [5 + 2k] item k done (consumer warp 0)
  auto TS = [&](int slot) {
    if (tsb != nullptr && slot < 128) {
      unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); tsb[blockIdx.x * 128 + slot] = t;
    }
  };
  if (threadIdx.x == 0) TS(0);
  constexpr int KQ = 2, NST = 32;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ __align__(8) unsigned long long s_full[NSLOT], s_empty[NSLOT], s_ifull[4], s_sfull, s_sempty;
  __shared__ StgDesc s_stg;
  __shared__ ItemDesc s_item[4];
  __shared__ int s_tab[M_TAB];
  __shared__ int s_tok[64];
  __shared__ float s_red[8];
  __shared__ int s_rank;
  const u32 base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 wring = base, xring = base + WSLOT;   // slot i: wring + i * SLOT (weights), xring + i * SLOT (MB=2 x tile)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const u32 full0 = smem_u32(&s_full[0]), empty0 = smem_u32(&s_empty[0]), ifull0 = smem_u32(&s_ifull[0]);

  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { mbar_init(full0 + 8 * s, 67); mbar_init(empty0 + 8 * s, 8); }   // 1 + 33 + 33
    for (int i = 0; i < 4; ++i) mbar_init(ifull0 + 8 * i, 1);
    mbar_init(smem_u32(&s_sfull), 8);    // one arrive per consumer warp
    mbar_init(smem_u32(&s_sempty), 1);   // warp 10
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  pdl_wait();   // route kernel's meta
  for (int i = tid; i < M_TAB; i += blockDim.x) s_tab[i] = __ldcg(meta + i);
  __syncthreads();
  if (threadIdx.x == 0) TS(1);
  // register reallocation: warpgroup 2 (producer warps 8, 9 + idle 10, 11) 168 -> 56, consumer
  // warpgroups 168 -> 224 (56 x 128 + 224 x 256 <= 384 x 168, the CTA's launch allocation); both return to 168 before the shared tail below.
  // Each setmaxnreg is one static instruction per warpgroup (the regions nest, so ptxas sees each budget).
  if (warp >= 8) {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 56;" ::: "memory");
  if (warp == 8) {
    // ------------------------------ weight producer ------------------------------
    // queue: items [0, n1) = GEMM1, [n1, n1 + n2) = GEMM2.  This warp takes items, posts their descriptors
    // (ring of 4; it is at most one item ahead of the x producer and the consumers) and streams the weights.
    const int n1 = s_tab[M_N1], n2 = s_tab[M_N2];
    int nsplit;
    const int gsplit = ks_plan(s_tab, nsplit);
    const int bsplit = n1 + n2 - nsplit;   // queue entries >= bsplit: the two K halves of each of the last nsplit G2 items
    const int limit = n1 + n2 + nsplit;
    int sg = 0;   // stages issued
    int idx_next = blockIdx.x;   // first item: static (the queue counter hands out items gridDim.x, gridDim.x + 1, ...)
    for (int k = 0;; ++k) {
      const int idx = __shfl_sync(0xffffffffu, idx_next, 0);
      ItemDesc dsc;
      dsc.phase = 0;
      if (idx < limit) {
        int qi = idx;
        dsc.s0 = 0; dsc.nst = NST;
        if (idx >= bsplit) { qi = bsplit + ((idx - bsplit) >> 1); dsc.s0 = ((idx - bsplit) & 1) * (NST / 2); dsc.nst = NST / 2; }
        const int ph = qi < n1 ? 1 : 2;
        const int li = ph == 1 ? qi : qi - n1;
        const int* ib = s_tab + (ph == 1 ? M_IB1 : M_IB2);
        int gi = 0;
        while (ib[gi + 1] <= li) ++gi;
        const int loc = li - ib[gi];
        const int ntt = s_tab[M_GNT + gi];
        const int rt = loc / ntt, tt = loc - rt * ntt;
        const int e = s_tab[M_GE + gi], tsz = s_tab[M_GTS + gi];
        dsc.phase = ph; dsc.e = e; dsc.rt = rt;
        dsc.p0 = s_tab[M_OFF + e] + tt * tsz;
        dsc.n = min(tsz, s_tab[M_CNT + e] - tt * tsz);
        dsc.seg = s_tab[M_SB + gi] + tt;
        dsc.zr = ph == 1 && gi >= gsplit;
        dsc.mb = tsz > 64 ? 1 : 2;               // hot group (split groups have tsz <= KS_MAXN: never hot)
      }
      if (lane == 0) {
        s_item[k & 3] = dsc;
        mbar_arrive(ifull0 + 8 * (k & 3));
        TS(4 + 2 * k);
        if (tsb != nullptr && k < 128)   // trace: item k's (phase, expert, row tile, n)
          tsb[gridDim.x * 128 + blockIdx.x * 128 + k] = ((unsigned long long)dsc.phase << 24) | (dsc.e << 16) | (dsc.rt << 8) | dsc.n
                                                       | (dsc.phase != 0 && dsc.mb == 2 && dsc.nst != NST ? (1ull << 30) | ((unsigned long long)(dsc.s0 != 0) << 29) : 0ull)
                                                       | (dsc.phase != 0 && dsc.mb == 1 ? (1ull << 28) : 0ull);
      }
      if (dsc.phase == 0) break;
      // next item: claimed CLAIM_LEAD stages before the end of this item's issue (the atomic's latency hides behind those
      // stages' slot waits; the consumers still hold NSLOT stages), so the CTA that frees up first gets it
      const int s_claim = dsc.s0 + dsc.nst - CLAIM_LEAD;
      const unsigned char* wb = (dsc.phase == 1 ? w13p + (size_t)dsc.e * (64 * 64 * PIECE) : w2p + (size_t)dsc.e * (32 * 64 * PIECE))
                                + (size_t)dsc.rt * dsc.mb * 64 * PIECE;
#pragma unroll 1
      for (int s = dsc.s0; s < dsc.s0 + dsc.nst; ++s, ++sg) {
        const int slot = sg % NSLOT;
        if (sg >= NSLOT) mbar_wait(empty0 + 8 * slot, ((sg / NSLOT) - 1) & 1);
        if (s == s_claim && lane == 0) idx_next = atomicAdd(ctr, 1) + (int)gridDim.x;
        if (lane == 0) {
          const u32 bar = full0 + 8 * slot;
          if (dsc.mb == 2) {
            mbar_expect_tx(bar, WSLOT);
            bulk_g2s(wring + slot * SLOT, wb + (size_t)(2 * s) * PIECE, 2 * PIECE, bar);
            bulk_g2s(wring + slot * SLOT + 2 * PIECE, wb + (size_t)(64 + 2 * s) * PIECE, 2 * PIECE, bar);
          } else {   // hot: stage s = pieces (block rt, k64 2s, 2s + 1) at the slot start, the x tile behind them
            mbar_expect_tx(bar, 2 * PIECE);
            bulk_g2s(wring + slot * SLOT, wb + (size_t)(2 * s) * PIECE, 2 * PIECE, bar);
          }
        }
        __syncwarp();
      }
    }
    if (lane == 0) TS(2);
  } else if (warp == 9 || warp == 11) {
    // ------------------------------ x producers (warp 9 + warp 11) ------------------------------
    // token rows of the item's tile into the slot's 128B-swizzled B tile (cp.async 16 B); each lane's
    // arrival on the full barrier fires when its copies have landed.  GEMM2 items first wait until all
    // GEMM1 items of their segment have published inter (rare: only around the GEMM1/GEMM2 boundary).
    const int nrt1 = 8192 / (128 * MB);
    const int r0 = lane >> 3, c = lane & 7;
    const u32 dsw0 = (u32)(r0 * 128 + ((c ^ r0) << 4)), dsw1 = (u32)(r0 * 128 + ((c ^ (r0 + 4)) << 4));
    const bool xh = warp == 11;   // second x producer: hot items' second half of the token rows, arrivals only otherwise
    for (int k = 0;; ++k) {
      mbar_wait(ifull0 + 8 * (k & 3), (k >> 2) & 1);
      const ItemDesc d = s_item[k & 3];
      if (d.phase == 0) break;
      if (d.phase == 2 && lane == 0) {   // GEMM2: wait until all GEMM1 items of the segment published inter
        const int* dp = ctr + 2 + d.seg;
        int v;
        while (true) {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(dp) : "memory");
          if (v >= (d.mb == 1 ? 2 * nrt1 : nrt1)) break;
          __nanosleep(256);
        }
      }
      __syncwarp();
      if (d.mb == 1) {
#define XRUNH(NB) do { if (xh) xprod_hot<NB, 1>(d, r0, c, dsw0, dsw1, x, inter, meta, xring, full0, empty0); \
                          else xprod_hot<NB, 0>(d, r0, c, dsw0, dsw1, x, inter, meta, xring, full0, empty0); } while (0)
        switch ((d.n + 15) >> 4) {
          case 1: case 2: case 3: case 4: XRUNH(8); break; case 5: XRUNH(10); break; case 6: XRUNH(12); break;
          case 7: XRUNH(14); break; default: XRUNH(16); break;
        }
#undef XRUNH
        continue;
      }
      if (xh) {   // 256-row item: warp 9 loads the whole x tile; warp 11 arrives for its 33 counts once the slot is free
#pragma unroll 1
        for (int q = 0; q < d.nst / NSLOT; ++q)
#pragma unroll
          for (int u = 0; u < NSLOT; ++u) {
            mbar_wait(empty0 + 8 * u, (q + 1) & 1);
            if (lane == 0) mbar_arrive_cnt(full0 + 8 * u, 33);
          }
        continue;
      }
      const int nb = (d.n + 7) >> 3;
#define XRUN(NB) xprod_item<NB>(d, r0, c, dsw0, dsw1, x, inter, meta, xring, full0, empty0)
      switch (nb) {
        case 1: XRUN(1); break; case 2: XRUN(2); break; case 3: XRUN(3); break; case 4: XRUN(4); break;
        case 5: XRUN(5); break; case 6: XRUN(6); break; case 7: XRUN(7); break; default: XRUN(8); break;
      }
#undef XRUN
    }
  }
  else if (warp == 10) {
    // ------------------------------ epilogue store warp ------------------------------
    // per item: wait for the 8 consumer warps' staged rows, bulk-store one contiguous row per token (lane 0 issues all, so
    // its wait_group covers every copy), wait for completion, publish GEMM1 items, free the staging buffer
    const u32 stg = wring + NSLOT * SLOT, sfull = smem_u32(&s_sfull), sempty = smem_u32(&s_sempty);
    for (int e = 0;; ++e) {
      mbar_wait(sfull, e & 1);
      int done = 0;
      if (lane == 0) {
        const StgDesc sd = s_stg;
        if (sd.phase == 0) {
          done = 1;
        } else {
          for (int i = 0; i < sd.n; ++i) bulk_s2g(sd.dst + (unsigned long long)i * sd.dstep, stg + i * sd.stride, sd.bytes);
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
          if (sd.phase == 1) {   // GEMM1: the segment's GEMM2 items may read these inter rows (and the zeroed y rows)
            asm volatile("fence.proxy.async.global;" ::: "memory");
            asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(ctr + 2 + sd.seg) : "memory");
          }
          mbar_arrive(sempty);
        }
      }
      if (__shfl_sync(0xffffffffu, done, 0)) break;
    }
    // the y rows' bulk stores are complete (wait_group 0 above): order them before the grid barrier's release
    if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  // back to the launch budget for the shared tail (waits until the consumers have given their registers back)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 168;" ::: "memory");
  } else {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;" ::: "memory");
  // ------------------------------ consumers ------------------------------
  int sg = 0;
  StgCtx sc{wring + NSLOT * SLOT, smem_u32(&s_sfull), smem_u32(&s_sempty), 0, &s_stg};
  for (int k = 0;; ++k) {
    mbar_wait(ifull0 + 8 * (k & 3), (k >> 2) & 1);
    const ItemDesc d = s_item[k & 3];
    if (d.phase == 0) break;
    const int nb = (d.n + 7) >> 3;
    // opaque per-item copies of the output pointers: keeps ptxas from hoisting the epilogues' 64-bit row addresses
    // (yout + 8 j rows) out of the item loop into long-lived registers (they spill: 88 B stack)
    float* yo = yout;
    u16* io = inter;
    asm volatile("" : "+l"(yo), "+l"(io));
#define RUNH(NN) run_hot<NN>(d, sg, wring, xring, full0, empty0, gsc13, gsc2, io, yo, pw, k16, k28, m4, m64, sc)
#define RUN(NN) run_item<MB, NN>(d, sg, wring, xring, full0, empty0, gsc13, gsc2, io, yo, ss, pw, k16, k28, m4, m64, mode, sc)
    if (d.mb == 1) {
      switch ((d.n + 15) >> 4) {
        case 1: case 2: case 3: case 4: RUNH(64); break; case 5: RUNH(80); break; case 6: RUNH(96); break;
        case 7: RUNH(112); break; default: RUNH(128); break;
      }
    } else if (MB == 2) {
      switch (nb) {
        case 1: RUN(8); break; case 2: RUN(16); break; case 3: RUN(24); break; case 4: RUN(32); break;
        case 5: RUN(40); break; case 6: RUN(48); break; case 7: RUN(56); break; default: RUN(64); break;
      }
    } else {
      switch (nb) {
        case 1: RUN(8); break; case 2: RUN(16); break; case 3: RUN(24); break; default: RUN(32); break;
      }
    }
#undef RUN
#undef RUNH
    sg += d.nst;
    // (GEMM1 items are published by warp 10 once their staged inter rows are stored)
    if (tid == 0) TS(5 + 2 * k);
  }
  // stop warp 10: sentinel descriptor once it has freed the staging buffer
  stg_acquire(sc);
  if (tid == 0) s_stg.phase = 0;
  __syncwarp();
  if (lane == 0) mbar_arrive(sc.sfull);
  if (tid == 0) TS(3);
  asm volatile("setmaxnreg.dec.sync.aligned.u32 168;" ::: "memory");
  }

  // ---- grid barrier (all CTAs are resident: grid = #SMs, 1 CTA/SM) + finalize (arrival-ranked, see fin_run) ----
  __syncthreads();
  if (tid == 0) {
    // release arrive (cumulative over this CTA's y stores, observed through the __syncthreads) that returns the rank
    int r;
    asm volatile("atom.release.gpu.global.add.s32 %0, [%1], 1;" : "=r"(r) : "l"(ctr + 1) : "memory");
    s_rank = r;
  }
  __syncthreads();
  const int NW = (M + 1) >> 1, F = fin_ncta(NW), rank = s_rank;
  if (rank >= F || tid >= 256) return;   // late arrivals: no finalize (their y rows are released above)
  fin_run(yout, ss, gsc2, pw, tok_pair, pair_w, out, ctr + 1, M, NW, F, rank, fin_tok);
}

// Optional pre-expert RMSNorm (w_pre given): xn[t] = bf16(x[t] * rsqrt(mean(x[t]^2) + 1e-5) * (1 + w_pre)), one CTA per token.
__global__ void __launch_bounds__(256) moe_prenorm(const u16* __restrict__ x, const u16* __restrict__ wp, u16* __restrict__ xn) {
  __shared__ float red[8];
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x, tid = threadIdx.x;
  const uint4* row = reinterpret_cast<const uint4*>(x + (size_t)t * KDIM);
  const uint4* wr = reinterpret_cast<const uint4*>(wp);
  uint4 v[2] = {row[tid], row[tid + 256]};
  float f[16];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const u32 q[4] = {v[h].x, v[h].y, v[h].z, v[h].w};
#pragma unroll
    for (int i = 0; i < 4; ++i) { f[h * 8 + 2 * i] = __uint_as_float(q[i] << 16); f[h * 8 + 2 * i + 1] = __uint_as_float(q[i] & 0xFFFF0000u); }
  }
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) sq = fmaf(f[i], f[i], sq);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if ((tid & 31) == 0) red[tid >> 5] = sq;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float rinv = rsqrtf(tot * (1.f / KDIM) + 1e-5f);
  uint4* orow = reinterpret_cast<uint4*>(xn + (size_t)t * KDIM);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 wv = wr[tid + 256 * h];
    const u32 q[4] = {wv.x, wv.y, wv.z, wv.w};
    u32 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#if STOCK_ROUND
      const float w0 = bf16r(1.f + __uint_as_float(q[i] << 16)), w1 = bf16r(1.f + __uint_as_float(q[i] & 0xFFFF0000u));
#else
      const float w0 = 1.f + __uint_as_float(q[i] << 16), w1 = 1.f + __uint_as_float(q[i] & 0xFFFF0000u);
#endif
      o[i] = pack_bf2(f[h * 8 + 2 * i] * rinv * w0, f[h * 8 + 2 * i + 1] * rinv * w1);
    }
    orow[tid + 256 * h] = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

// One CTA (1024 threads): compact local routes into an expert-sorted pair list + LPT item tables.
// Pair slot of route i (local expert e) = off[e] + number of earlier routes (route order) to e: per (chunk of 1024
// routes, warp) counts from match_any, prefix-summed per expert by warp e (deterministic, no global atomics).
// 4 __syncthreads, no serial loops,
// conflict-free smem (rows padded to 33).
#define RT_MAXC 8   // up to 8 chunks of 1024 routes (T <= 1024)
__global__ void __launch_bounds__(1024) moe_route(const int* __restrict__ ids, const float* __restrict__ wts, int nroutes,
                          const int* __restrict__ local_start_p, int local_count, int* meta, float* pair_w,
                          int* tok_pair, float* ss, int* ctr, int nctr, int nmax, int nrt1, int nrt2, int* fin_tok) {
  __shared__ int cnt[32], off[32], ge[32], gnt[32], gts[32];
  __shared__ int s_tc[1024], s_wb[32][9], s_bt[9];   // local pairs per token; finalize-order sort scratch
  __shared__ int wc[RT_MAXC][32][33];   // [chunk][warp][expert (+1 pad)]: routes of that warp-chunk, then their exclusive prefix
  pdl_wait();
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nch = (nroutes + 1023) >> 10;
  const int local_start = *local_start_p;
  int ev[RT_MAXC], rk[RT_MAXC];
  float wv[RT_MAXC];
#pragma unroll
  for (int c = 0; c < RT_MAXC; ++c) {
    ev[c] = -1; wv[c] = 0.f;
    const int i = c * 1024 + tid;
    if (c < nch && i < nroutes) {
      const int el = (__ldg(ids + i) - local_start) & 255;
      const float wi = __ldg(wts + i);   // unconditional: both loads in flight together
      if (el < local_count) { ev[c] = el; wv[c] = wi; }
    }
  }
  for (int i = tid; i < nctr; i += 1024) ctr[i] = 0;
  for (int c = 0; c < nch; ++c) wc[c][warp][lane] = 0;
#pragma unroll
  for (int c = 0; c < RT_MAXC; ++c) {   // token (c * 128 + tid / 8) = lanes 8k .. 8k + 7 of this warp-chunk
    if (c < nch) {
      const unsigned lm = __ballot_sync(0xffffffffu, ev[c] >= 0);
      if ((lane & 7) == 0 && c * 1024 + tid < nroutes) s_tc[(c * 1024 + tid) >> 3] = __popc((lm >> (lane & 24)) & 0xFFu);
    }
  }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < RT_MAXC; ++c) {
    if (c < nch) {
      const unsigned same = __match_any_sync(0xffffffffu, ev[c]);
      rk[c] = __popc(same & ((1u << lane) - 1u));
      if (ev[c] >= 0 && rk[c] == 0) wc[c][warp][ev[c]] = __popc(same);
    }
  }
  __syncthreads();
  {   // warp e: exclusive prefix of expert e's counts over (chunk, warp) in route order; lane = warp index
    const int e = warp;
    int base = 0;
    for (int c = 0; c < nch; ++c) {
      const int v = wc[c][lane][e];
      int inc = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += t; }
      wc[c][lane][e] = base + inc - v;
      base += __shfl_sync(0xffffffffu, inc, 31);
    }
    if (lane == 0) {
      cnt[e] = base;
      int ntt = 0, tsz = 0;   // token tiles of expert e (computed here, off the tail of the kernel)
      if (base > 0) {
        // hot experts (> nmax tokens): ceil(cnt / HMAX) tiles of round8(cnt / ntt) > nmax tokens (128-row items);
        // the tile size > nmax is what marks the group as hot downstream
        ntt = base > nmax ? (base + HMAX - 1) / HMAX : 1;
        tsz = (((base + ntt - 1) / ntt) + 7) & ~7;
      }
      gnt[e] = ntt; gts[e] = tsz;
    }
  }
  __syncthreads();
  {   // warp e: LPT rank of expert e (count descending, ties by index) -> ge[rank] = e; warp 0 also: off[] = prefix
    const int e = warp, ce = cnt[e], cf = cnt[lane];
    const unsigned before = __ballot_sync(0xffffffffu, cf > ce || (cf == ce && lane < e));
    if (lane == 0) ge[__popc(before)] = e;
    if (warp == 0) {
      int a = cf;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, a, o); if (lane >= o) a += t; }
      off[lane] = a - cf;
      meta[M_CNT + lane] = cf; meta[M_OFF + lane] = a - cf;
    }
  }
  __syncthreads();
  if (warp == 0) {   // group (LPT order) tables
    const int gi = lane, e = ge[gi], cg = cnt[e], ntt = gnt[e], tsz = gts[e];
    const int r1 = tsz > nmax ? 2 * nrt1 : nrt1, r2 = tsz > nmax ? 2 * nrt2 : nrt2;   // hot groups: 128-row items
    int v1 = r1 * ntt, v2 = r2 * ntt, vs = ntt, vg = cg > 0 ? 1 : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int t1 = __shfl_up_sync(0xffffffffu, v1, o), t2 = __shfl_up_sync(0xffffffffu, v2, o);
      const int ts = __shfl_up_sync(0xffffffffu, vs, o), tg = __shfl_up_sync(0xffffffffu, vg, o);
      if (lane >= o) { v1 += t1; v2 += t2; vs += ts; vg += tg; }
    }
    meta[M_GE + gi] = e; meta[M_GNT + gi] = ntt; meta[M_GTS + gi] = tsz;
    meta[M_IB1 + gi] = v1 - r1 * ntt; meta[M_IB2 + gi] = v2 - r2 * ntt; meta[M_SB + gi] = vs - ntt;
    if (gi == 31) {
      meta[M_IB1 + 32] = v1; meta[M_IB2 + 32] = v2; meta[M_SB + 32] = vs;
      meta[M_NG] = vg; meta[M_N1] = v1; meta[M_N2] = v2;
    }
  }
#pragma unroll
  for (int c = 0; c < RT_MAXC; ++c) {
    const int i = c * 1024 + tid;
    if (c < nch && i < nroutes) {
      const int e = ev[c];
      if (e >= 0) {
        const int pidx = off[e] + wc[c][warp][e] + rk[c];
        meta[M_PT + pidx] = i >> 3;
        pair_w[pidx] = wv[c];
#if STOCK_ROUND
        ss[pidx] = __int_as_float(e);   // the pair's local expert, for the finalize's gs2
#endif
        tok_pair[i] = pidx;
      } else {
        tok_pair[i] = -1;
      }
    }
  }
  {   // finalize order: tokens by local pair count, descending, stable (token index); thread t = token t
    const int M = nroutes >> 3, t = tid;
    const int key = t < M ? 8 - s_tc[t] : -1;   // bucket 0 = 8 pairs ... 8 = none
    int rkw = 0;
#pragma unroll
    for (int b = 0; b < 9; ++b) {
      const unsigned m = __ballot_sync(0xffffffffu, key == b);
      if (lane == 0) s_wb[warp][b] = __popc(m);
      if (key == b) rkw = __popc(m & ((1u << lane) - 1u));
    }
    __syncthreads();
    if (warp < 9) {   // warp b: exclusive prefix of bucket b's warp counts (lane = warp index)
      const int v = s_wb[lane][warp];
      int inc = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int q = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += q; }
      __syncwarp();
      s_wb[lane][warp] = inc - v;
      if (lane == 31) s_bt[warp] = inc;
    }
    __syncthreads();
    if (key >= 0) {
      int base = 0;
      for (int b = 0; b < key; ++b) base += s_bt[b];
      fin_tok[base + s_wb[warp][key] + rkw] = t;
    }
  }
}

// grid (M), block 256: each thread 16 columns.
__global__ void moe_finalize(const float* __restrict__ y, const float* __restrict__ ss, const float* __restrict__ pair_w,
                             const int* __restrict__ tok_pair, u16* __restrict__ out) {
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x, tid = threadIdx.x;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll 1
  for (int s = 0; s < 8; ++s) {
    const int pidx = tok_pair[t * 8 + s];
    if (pidx < 0) continue;
    const float r = pair_w[pidx] * rsqrtf(ss[pidx] * (1.f / 4096.f) + 1e-8f);
    const float4* src = reinterpret_cast<const float4*>(y + (size_t)pidx * KDIM) + tid;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 v = src[j * 256];
      acc[j * 4 + 0] += r * v.x; acc[j * 4 + 1] += r * v.y; acc[j * 4 + 2] += r * v.z; acc[j * 4 + 3] += r * v.w;
    }
  }
  u32* o = reinterpret_cast<u32*>(out + (size_t)t * KDIM);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = (j * 256 + tid) * 4;
    o[col / 2] = pack_bf2(acc[j * 4 + 0], acc[j * 4 + 1]);
    o[col / 2 + 1] = pack_bf2(acc[j * 4 + 2], acc[j * 4 + 3]);
  }
}
'''

# ----------------------------------------------------------------------------------------------
# host: NVRTC compile (in-process), driver-API launch with PDL
# ----------------------------------------------------------------------------------------------
_MODS = {}
NVRTC_EXTRA = []


def _check(r, what):
    err = r[0] if isinstance(r, tuple) else r
    if int(err) != 0:
        raise RuntimeError(f"{what}: {err}")
    return r[1:] if isinstance(r, tuple) and len(r) > 1 else None


def _compile(names):
    todo = [n for n in names if n not in _MODS]
    if todo:
        torch.cuda.init()
        err, prog = nvrtc.nvrtcCreateProgram((f"#define STOCK_ROUND {int(STOCK_ROUND)}\n" + SRC).encode(), b"moe_large.cu", 0, [], [])
        for n in todo:
            _check(nvrtc.nvrtcAddNameExpression(prog, n.encode()), "name")
        opts = [b"--gpu-architecture=sm_90a", b"--std=c++17", b"-default-device"] + [o.encode() for o in NVRTC_EXTRA]
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(r[0]) != 0:
            _, n = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("nvrtc: " + log.decode(errors="replace")[:8000])
        _, n = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = b" " * n
        nvrtc.nvrtcGetCUBIN(prog, cubin)
        (mod,) = _check(cu.cuModuleLoadData(cubin), "load")
        for n in todo:
            (low,) = _check(nvrtc.nvrtcGetLoweredName(prog, n.encode()), "lowered")
            (fn,) = _check(cu.cuModuleGetFunction(mod, low), "getfn")
            _MODS[n] = fn
    return [_MODS[n] for n in names]


def _set_smem(fn, nbytes):
    _check(cu.cuFuncSetAttribute(fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                 nbytes), "smem attr")


def _launch(fn, grid, block, smem, args, pdl=True):
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
    cfg.sharedMemBytes = smem
    cfg.hStream = torch.cuda.current_stream().cuda_stream
    attrs = []
    if pdl:
        a = cu.CUlaunchAttribute()
        a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a.value.programmaticStreamSerializationAllowed = 1
        attrs.append(a)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    vals = tuple(a[0] for a in args)
    types = tuple(a[1] for a in args)
    _check(cu.cuLaunchKernelEx(cfg, fn, (vals, types), 0), "launch")


# ----------------------------------------------------------------------------------------------
# weight repack (lossless permutation of the NVFP4 codes and E4M3 scales)
# ----------------------------------------------------------------------------------------------
def _unpack_codes(packed):
    """uint8 [R, K/2] -> uint8 codes [R, K] (low nibble first)."""
    return torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)


def _check_scales(s_u8, codes_packed):
    if bool((s_u8 & 0x80).any()) or bool(((s_u8 & 0x7F) == 0x7F).any()):
        raise NotImplementedError("block scales must be non-negative finite E4M3")
    exp0 = (s_u8 & 0x78) == 0
    if bool((exp0 & ((s_u8 & 0x07) != 0)).any()):
        raise NotImplementedError("subnormal E4M3 block scales are not supported by this kernel")
    zero = (s_u8 & 0x7F) == 0
    if bool(zero.any()):
        codes = _unpack_codes(codes_packed).view(codes_packed.shape[0], -1, 16)
        if bool((((codes & 7) != 0) & zero.unsqueeze(-1)).any()):
            raise NotImplementedError("zero block scale with non-zero codes")


_TGT = {3: 15, 2: 8, 1: 7, 0: 6}


def _rot_src(i, t):
    """'rot' layout: source bit of fragment register i's target bit t (see deq_rots)."""
    if i == 0: return (t - 2) % 32
    if i == 1: return (t - 6) % 32
    if i == 2: return (t - 12) % 32
    return (t - 8) % 32 if t % 16 == 6 else t


def _pack_words_rot(c):
    """c: int64 [..., 4 regs, 2 lanes] E2M1 codes -> int64 words [...]."""
    w = torch.zeros(c.shape[:-2], dtype=torch.int64, device=c.device)
    for i in range(4):
        for kp in range(2):
            for cb in range(4):
                w |= ((c[..., i, kp] >> cb) & 1) << _rot_src(i, _TGT[cb] + 16 * kp)
    return w


def _pack_chunks(codes, sf):
    """codes uint8 [R, 4096] (final row order), sf uint8 [R, 256] -> uint8 [R/128, 64, PIECE].
    Chunk (128-row tile rt, k64 chunk c): codes [wg 2][w 4][lane 32][kk 4][4 B] (word kk = rot-packed
    m16k16 A fragment of rows rt*128+wg*64+w*16+[0,16), k = 64c+16kk+[0,16)), then scales
    [wg][w][g 8][S(g,0) S(g,1) S(g+8,0) S(g+8,1) S(g,2) S(g,3) S(g+8,2) S(g+8,3)]."""
    R = codes.shape[0]
    nt = R // 128
    c = codes.view(nt, 2, 4, 2, 8, 64, 4, 2, 4, 2).to(torch.int64)    # rt, wg, w, h, g, c, kk, kh, t, kpair
    c = c.permute(0, 5, 1, 2, 4, 8, 6, 7, 3, 9).reshape(nt, 64, 2, 4, 8, 4, 4, 4, 2)  # .., kk, (kh h), kpair
    words = _pack_words_rot(c)
    wb = torch.stack([((words >> (8 * b)) & 255) for b in range(4)], dim=-1).to(torch.uint8).reshape(nt, 64, 4096)
    s = sf.view(nt, 2, 4, 2, 8, 64, 2, 2).permute(0, 5, 1, 2, 4, 6, 3, 7).reshape(nt, 64, 512)
    return torch.cat((wb, s), dim=-1).contiguous()


def _main_name(mb):
    return f"moe_main<{mb}>"


def _all_kernel_names():
    return ["moe_prenorm", "moe_route", "moe_finalize", _main_name(2)]


def _gs(g):
    return g.to(torch.bfloat16).float() if STOCK_ROUND else g.float()


def moe_prepare(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, local_start=0, local_count=32):
    dev = w13.device
    assert local_count <= 32
    E = local_count
    w13p = torch.empty((E, 64, 64, PIECE), dtype=torch.uint8, device=dev)
    w2p = torch.empty((E, 32, 64, PIECE), dtype=torch.uint8, device=dev)
    # gate/up interleave: m16 tile i = gate rows [8i, 8i+8) then up rows [8i, 8i+8)
    perm = torch.arange(2 * I, device=dev).view(2, I // 8, 8).permute(1, 0, 2).reshape(-1)
    for j, e in enumerate(range(local_start, local_start + local_count)):
        sf13 = w13_sf[e].view(torch.uint8)
        sf2 = w2_sf[e].view(torch.uint8)
        _check_scales(sf13, w13[e])
        _check_scales(sf2, w2[e])
        w13p[j] = _pack_chunks(_unpack_codes(w13[e])[perm], sf13[perm])
        w2p[j] = _pack_chunks(_unpack_codes(w2[e]), sf2)
    _compile(_all_kernel_names())
    _set_smem(_MODS[_main_name(2)], SMEM_MAIN)
    torch.cuda.synchronize()
    return {
        "w13p": w13p, "w2p": w2p,
        # bf16-rounded under STOCK_ROUND, as Marlin carries them
        "gsc13": (_gs(w13_gs[local_start:local_start + local_count]) * 128.0).contiguous(),
        "gsc2": (_gs(w2_gs[local_start:local_start + local_count]) * 128.0).contiguous(),
        "pw": post_norm_w.contiguous(),
        "local_start_dev": torch.tensor([local_start], dtype=torch.int32, device=dev),
        "local_count": local_count,
        "nsm": torch.cuda.get_device_properties(dev).multi_processor_count,
    }


def _mb_for(m):
    """m64 blocks per warpgroup (rows per item = 128*MB) for M tokens (shape only)."""
    return 2   # 256-row items, k128 stages


def moe_route_launch(ids, wts, st, local_start=None):
    """moe_forward's moe_route launch alone, on the current stream (it waits on its predecessor before reading
    ids / wts and zeroes the counters itself).  ids int32 [M, 8] global expert ids, wts fp32 [M, 8] (both
    contiguous), local_start: int32 device tensor [1] (None: the one in st).  Returns the per-call buffers
    moe_main_launch needs (allocated on the current stream: if moe_main_launch runs on another stream, keep them
    alive across the join, e.g. with record_stream)."""
    P = ids.numel()
    assert P <= 8 * 1024, "moe_route handles up to 8192 routes (T <= 1024)"
    dev = ids.device
    vp, ci = ctypes.c_void_p, ctypes.c_int
    MB = 2
    rt = {"meta": torch.empty(META_PT + P, dtype=torch.int32, device=dev),
          "pair_w": torch.empty(P, dtype=torch.float32, device=dev),
          "tok_pair": torch.empty(P, dtype=torch.int32, device=dev),
          "ss": torch.empty(P, dtype=torch.float32, device=dev),
          "ctr": torch.empty(NCTR, dtype=torch.int32, device=dev),
          "fin_tok": torch.empty(P // 8, dtype=torch.int32, device=dev)}   # finalize token order
    lsd = st["local_start_dev"] if local_start is None else local_start
    _launch(_MODS["moe_route"], (1, 1, 1), 1024, 0,
            [(ids.data_ptr(), vp), (wts.data_ptr(), vp), (P, ci), (lsd.data_ptr(), vp),
             (st["local_count"], ci), (rt["meta"].data_ptr(), vp), (rt["pair_w"].data_ptr(), vp),
             (rt["tok_pair"].data_ptr(), vp), (rt["ss"].data_ptr(), vp), (rt["ctr"].data_ptr(), vp), (NCTR, ci),
             (64, ci), (8192 // (128 * MB), ci), (4096 // (128 * MB), ci), (rt["fin_tok"].data_ptr(), vp)])
    return rt


def _prenorm_launch(x, w_pre):
    xn = torch.empty_like(x)
    _launch(_MODS["moe_prenorm"], (x.shape[0], 1, 1), 256, 0,
            [(x.data_ptr(), ctypes.c_void_p), (w_pre.data_ptr(), ctypes.c_void_p), (xn.data_ptr(), ctypes.c_void_p)])
    return xn


def _main_launch(x, rt, st, mode=0, tsb=None):
    M = x.shape[0]
    P = M * TOPK
    assert rt["tok_pair"].numel() == P
    vp, ci, cu32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
    MB = _mb_for(M)
    assert MB == 2
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((P, H), dtype=torch.float32, device=x.device)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    kc = [(16, cu32), (1 << 28, cu32), (4, cu32), (64, cu32)]
    _launch(_MODS[_main_name(MB)], (st["nsm"], 1, 1), 384, SMEM_MAIN,
            [(st["w13p"].data_ptr(), vp), (st["w2p"].data_ptr(), vp), (st["gsc13"].data_ptr(), vp),
             (st["gsc2"].data_ptr(), vp), (x.data_ptr(), vp), (rt["meta"].data_ptr(), vp), (inter.data_ptr(), vp),
             (y.data_ptr(), vp), (rt["ss"].data_ptr(), vp), (st["pw"].data_ptr(), vp), (rt["ctr"].data_ptr(), vp),
             (3, ci)] + kc + [(mode, ci), (0 if tsb is None else tsb[0].data_ptr(), vp), (M, ci),
                              (rt["pair_w"].data_ptr(), vp), (rt["tok_pair"].data_ptr(), vp), (out.data_ptr(), vp),
                              (rt["fin_tok"].data_ptr(), vp)])
    return out


def moe_main_launch(x, rt, st, w_pre=None):
    """The rest of moe_forward given moe_route_launch's buffers, on the current stream: the optional pre-expert
    RMSNorm (w_pre) and moe_main.  x bf16 [M, 4096] -> bf16 [M, 4096]."""
    if w_pre is not None:
        x = _prenorm_launch(x, w_pre)
    return _main_launch(x, rt, st)


def moe_forward(x, topk_ids, topk_weights, st, local_start_dev=None, w_pre=None, mb=None, mode=0, tsb=None):
    """x bf16 [M, 4096]; topk_ids int32 [M, 8] global expert ids; topk_weights fp32 [M, 8] -> bf16 [M, 4096].
    w_pre (bf16 [4096], optional): x is then the raw pooler output; the pre-expert RMSNorm
    x_n = bf16(x * rsqrt(mean(x^2) + 1e-5) * (1 + w_pre)) is applied first (own kernel in the PDL chain).
    = moe_route_launch + moe_main_launch (launch order: prenorm, route, main -- any order of the first two works)."""
    assert mb is None or mb == 2
    if w_pre is not None:
        x = _prenorm_launch(x, w_pre)
    rt = moe_route_launch(topk_ids, topk_weights, st, local_start_dev)
    return _main_launch(x, rt, st, mode=mode, tsb=tsb)


def build_state(w13p, w2p, gsc13, gsc2, pw, local_start_dev, local_count):
    """moe_prepare's state from weights packed elsewhere (the same layout as moe_prepare's packing): w13p uint8
    [E, 64, 64, PIECE], w2p uint8 [E, 32, 64, PIECE], gsc13 / gsc2 fp32 [E] global scales times 2^7, pw bf16 [H]
    post-expert norm weight (applied as 1 + pw), local_start_dev int32 [1] (first local expert's global id)."""
    _compile(_all_kernel_names())
    _set_smem(_MODS[_main_name(2)], SMEM_MAIN)
    return {
        "w13p": w13p, "w2p": w2p, "gsc13": gsc13, "gsc2": gsc2, "pw": pw,
        "local_start_dev": local_start_dev, "local_count": local_count,
        "nsm": torch.cuda.get_device_properties(w13p.device).multi_processor_count,
    }
