"""Routed experts of Muse Spark Open (NVFP4 W4A16) on Hopper for decode-sized batches (up to 512 tokens).

Kernels (one PDL chain, CUDA-graph capturable, no host syncs, no torch ops in between):
  1. route    : 1 CTA. Compacts the routes that hit local experts into an expert-sorted pair list
                (cnt/off per expert, pair -> token, pair -> weight, token/slot -> pair), zeroes ss.
  2. gemm<1>  : persistent, 1 CTA/SM, 16 warps. Work item = (expert, token tile, 32-row block of the
                gate/up-interleaved W13) x full K. Warp w owns m-tile (w&1) and k-group (w>>1, 512 k).
                Weights are loaded straight from global into a 4-deep per-warp register ring
                (ld.global.nc, prefetching the next item), dequantized E2M1*E4M3 -> BF16 exactly and fed
                to mma.sync m16n8k16 (weights = M, tokens = N). Activations of the current expert live
                in shared memory. Epilogue: 8-way k-group reduction in smem, FP32 global scale,
                SiLU(gate)*up -> BF16 inter.
  3. gemm<2>  : same over W2 / inter; epilogue: global scale, *(1+w), FP32 y + per-pair sum of squares.
                Its weight prefetch is issued before griddepcontrol.wait (overlaps gemm<1>'s tail).
  4. finalize : out[t] = sum over t's local pairs of topk_w * y * rsqrt(ss/4096 + eps), BF16.

Numerics: the weights are dequantized exactly, the GEMMs accumulate in FP32 and every value is rounded to BF16
where the Marlin path rounds it (GEMM outputs, SiLU(gate)*up, the scaled GEMM2 output, the weighted sum), so the
result differs from Marlin's only by the order of the FP32 accumulation.

Exact dequant: an E2M1 code placed in BF16 bits (sign->15, e1e0m->8..6) is v*2^-126 (subnormal for
v=0.5); the E4M3 block scale byte b becomes the BF16 S = s*2^119 = (b<<4)+0x7780 and one bf16x2
multiply gives v*s*2^-7 exactly; 2^7 is folded into the FP32 global scale.
Requires block scales that are positive normal E4M3 (or zero with all-zero codes); prepare() checks.

Interface (module state = compiled kernels only):
  st  = moe_prepare(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, local_start, local_count)
  out = moe_forward(x_bf16[M,4096], topk_ids_int32[M,8] (global ids), topk_weights_f32[M,8], st,
                    local_start_dev=None)   # optional int32[1] device tensor overriding st's local_start
"""

import ctypes

import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc


H = 4096
I = 4096
TOPK = 8
ITEM_BYTES = 73728       # 32 rows x 4096 k: 64 KB E2M1 fragments + 8 KB scales
NWARP = 16
NTHR = NWARP * 32
BSTR = 8192 + 16         # padded smem row of B (bf16 x 4096), conflict-free ldmatrix
POST_NORM_EPS = 1e-8
MAXR = 4096
RT_HDR = 268  # route table header words (kernel #define RT_HDR)
SMEM_F = 8 * 18432 + 2 * 8 * 2 * 128 * 4 + MAXR * (2 + 2)
# kernel configs (NST ring stages, MR max routes, TT n8-tiles per token tile)
#   (4, 4096, 1): 8-token tiles: M <= 32 and M > 256
#   (4, 2048, 2): 16-token tiles for 32 < M <= 256 (they win where many experts hold 9..16 tokens)
#   Measured on H200: a 4-stage ring beats 6 and 8 at every batch size (TT=1: bs1 37.3 / 38.1 / 41.7 us;
#   TT=2: bs16 92.6 vs 103.0, bs128 249.5 vs 259.5, bs256 372.8 vs 381.1 us).
_CFGS = ((4, 4096, 1), (4, 2048, 2))
# fused pre-norm kernels: 16-token tiles with a 1024-route table (M <= 128), so that the CTA's shared memory
# (+8 KB w_pre, +2 KB partial sums) stays under the 196 KB carveout step: crossing it shrinks L1 from 60 to 28 KB
# and costs ~10 us at T48 (measured on H20 and H200)
_CFGS_PN = ((4, 4096, 1), (4, 1024, 2))
# 16-token tiles (TT = 2) from M = 17.  Measured on H200 with the model's own routing: T32 114.4 -> 106.1 us
# (8-token tiles re-stream the hot experts: 15 passes over the weights for 10 distinct experts, 11 with 16-token
# tiles); T16 72.1 us with 8-token tiles vs 75.0 (only ~1 tile saved), so M <= 16 keeps TT = 1.
TT2_MIN_M = 17
# flags bit 4 (16): G1 epilogue publishes done1 with red.release.gpu after a __syncwarp instead of
# __threadfence + atomicAdd (measured on H200: 1-2.5 % faster at every small T)
DEFAULT_FLAGS = 16
# done1[e] / grid-barrier counters live 256 B apart (st["sync"][64 * i]), not in one hot L2 line; the G2 done1
# wait polls with one thread and releases the consumers with bar.sync; the grid barrier spins without __nanosleep.
# Compile-time switches (set before the first compile, i.e. before moe_prepare / build_state): PIECE_LAYOUT reads
# muse_spark_moe_sm90's PIECE weight pack through tensor maps, so a layer keeps one packed copy; STOCK_ROUND rounds
# to bf16 where the Marlin path does.
PIECE_LAYOUT = True
STOCK_ROUND = True
STOCK_FUSED_PN = True    # STOCK_ROUND: the pre-expert norm inside the main kernel (False: as its own kernel)
PIECE = 4608             # PIECE_LAYOUT: one (128-row tile, k64 chunk): 4096 B codes + 512 B scales
W2Q = 6  # cost of a 16-token item in quarters of an 8-token item (cost-weighted CTA ranges); 4, 5, 7, 8 measured worse


def _cfg_smem(nst, mr, tt):
    return nst * 18432 + 2 * (8 * 2 * 128 * tt) * 4 + (tt - 1) * 8 * BSTR + mr * 4


def _cfg_for(M, st, pn=False):
    if "cfg" in st:
        return st["cfg"]
    cf = _CFGS_PN if pn else _CFGS
    return cf[1] if TT2_MIN_M <= M and M * 8 <= cf[1][1] else cf[0]

SRC = r'''
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

#define KDIM 4096
#define ITEM_BYTES 73728
#define S_OFF 65536
#define BSTR 8208
#define NWARP 16

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 r; asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_cg(const void* p) {
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void sts128(u32 addr, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ void ldsm_x4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const u32* a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a * {lo(s), lo(s)} and a * {hi(s), hi(s)}: ptxas folds the broadcast into .H0_H0 / .H1_H1 selectors
__device__ __forceinline__ u32 bmul_lo(u32 a, u32 s) {
  u32 d; asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(s)); return d;
}
__device__ __forceinline__ u32 bmul_hi(u32 a, u32 s) {
  u32 d; asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(s)); return d;
}
__device__ __forceinline__ u16 f2bf(float f) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r;
}
#ifndef PIECE_LAYOUT
#define PIECE_LAYOUT 0
#endif
#ifndef STOCK_ROUND
#define STOCK_ROUND 0
#endif
#if PIECE_LAYOUT
// 5-D tensor box (tensor map in global memory, generic address) -> smem, optionally with an L2 cache policy
__device__ __forceinline__ void tma5(u32 dst, const void* map, int c0, int c1, int c2, int c3, int c4, u32 bar) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma5_ef(u32 dst, const void* map, int c0, int c1, int c2, int c3, int c4, u32 bar, u64 pol) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(bar), "l"(pol) : "memory");
}
#endif
#if STOCK_ROUND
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
#endif
__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float(((u32)h) << 16); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// q: one thread's 8 E2M1 codes of an m16k16 A tile (nibbles 3,7 | 2,6 | 1,5 | 0,4 -> regs 0..3)
// X: bf16x2 {S(row g), S(row g+8)}, S = scale * 2^119.  Output: exact v*s*2^-7 BF16 A fragment.
// ALU-pipe ops (LOP3) are half rate on sm_90: shifts go to the FMA pipe (IMAD.SHL / IMAD.HI),
// each output register costs 2 LOP3.
__device__ __forceinline__ u32 lop_or_and(u32 a, u32 b, u32 c) {  // (a & b) | c, one LOP3
  u32 d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ u32 imul(u32 a, u32 b) {  // forces IMAD (FMA pipe) for a left shift
  u32 d; asm("mul.lo.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ u32 imulhi(u32 a, u32 b) {  // IMAD.HI: a >> (32 - log2 b)
  u32 d; asm("mul.hi.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void deq_tile(u32 q, u32 X, u32* a) {
  const u32 S = 0x80008000u, M = 0x01C001C0u;
  const u32 r0 = lop_or_and(q, S, imulhi(q, 1u << 26) & M);
  const u32 r1 = lop_or_and(imul(q, 1u << 4), S, imulhi(q, 1u << 30) & M);
  const u32 r2 = lop_or_and(imul(q, 1u << 8), S, imul(q, 1u << 2) & M);
  const u32 r3 = lop_or_and(imul(q, 1u << 12), S, imul(q, 1u << 6) & M);
  a[0] = bmul_lo(r0, X); a[1] = bmul_hi(r1, X); a[2] = bmul_lo(r2, X); a[3] = bmul_hi(r3, X);
}

// ---- extractors for the alternative layouts (multipliers come from c_mul[] so ptxas keeps IMADs) ----
__device__ __forceinline__ u32 lop_and(u32 a, u32 b) { u32 d; asm("and.b32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 lop_orand(u32 a, u32 b, u32 c) { u32 d; asm("lop3.b32 %0, %1, %2, %3, 0xA8;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }  // (a|b)&c
__device__ __forceinline__ void mulwide(u32 a, u32 b, u32& lo, u32& hi) {
  asm("{ .reg .u64 t; mul.wide.u32 t, %2, %3; mov.b64 {%0, %1}, t; }" : "=r"(lo), "=r"(hi) : "r"(a), "r"(b));
}
__device__ __forceinline__ u32 shfl_w(u32 a, int s) { u32 d; asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(a), "r"(s)); return d; }
__device__ __forceinline__ u32 shr_u(u32 a, int s) { u32 d; asm("shr.b32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(s)); return d; }
// X = bf16x2 {S(g), S(g+8)};  rot layout: 2 IMAD + 2 IMAD.WIDE + 5 LOP3 (+4 HMUL2)
__device__ __forceinline__ void deq_rot(u32 q, u32 X, u32* a, u32 m4, u32 m64, u32 m4096, u32 m256) {
  const u32 M = 0x81C081C0u;
  u32 l12, h12, l8, h8;
  mulwide(q, m4096, l12, h12);
  mulwide(q, m256, l8, h8);
  const u32 r0 = lop_and(imul(q, m4), M);
  const u32 r1 = lop_and(imul(q, m64), M);
  const u32 r2 = lop_orand(l12, h12, M);
  const u32 r3 = lop_or_and(q, 0x81808180u, lop_orand(l8, h8, 0x00400040u));
  a[0] = bmul_lo(r0, X); a[1] = bmul_hi(r1, X); a[2] = bmul_lo(r2, X); a[3] = bmul_hi(r3, X);
}
// rot layout with SHF rotates instead of IMAD.WIDE: 2 IMAD + 2 SHF + 5 LOP3
__device__ __forceinline__ void deq_rots(u32 q, u32 X, u32* a, u32 m4, u32 m64) {
  const u32 M = 0x81C081C0u;
  const u32 r0 = lop_and(imul(q, m4), M);
  const u32 r1 = lop_and(imul(q, m64), M);
  const u32 r2 = lop_and(shfl_w(q, 12), M);
  const u32 r3 = lop_or_and(q, 0x81808180u, lop_and(shfl_w(q, 8), 0x00400040u));
  a[0] = bmul_lo(r0, X); a[1] = bmul_hi(r1, X); a[2] = bmul_lo(r2, X); a[3] = bmul_hi(r3, X);
}
// res layout: 3 IMAD + 2 IMAD.HI + 6 LOP3
__device__ __forceinline__ void deq_res(u32 q, u32 X, u32* a, u32 m8, u32 m64, u32 m2, u32 h29, u32 h25) {
  const u32 M = 0x81C081C0u;
  const u32 r0 = lop_and(q, M);
  const u32 r1 = lop_and(imul(q, m8), M);
  const u32 r2 = lop_and(imul(q, m64), M);
  const u32 r3 = lop_or_and(imul(q, m2), 0x80008000u, lop_or_and(imulhi(q, h29), 0x01800180u, lop_and(imulhi(q, h25), 0x00400040u)));
  a[0] = bmul_lo(r0, X); a[1] = bmul_hi(r1, X); a[2] = bmul_lo(r2, X); a[3] = bmul_hi(r3, X);
}
// scale pair from word sw = [S(g,0), S(g,1), S(g+8,0), S(g+8,1)] bytes: X0 = ks0 pair, X1 = ks1 pair
__device__ __forceinline__ u32 madlo(u32 a, u32 b, u32 c) { u32 d; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ u32 prmt_odd(u32 a) {  // [b1, 0, b3, 0]
  u32 d; asm("prmt.b32 %0, %1, %2, 0x4341;" : "=r"(d) : "r"(a), "r"(0u)); return d;
}
__device__ __forceinline__ u32 madhi(u32 a, u32 b, u32 c) { u32 d; asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }

// ---- mbarrier / bulk-copy helpers ----
__device__ __forceinline__ void mbar_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u32 bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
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
// weight stream (read once per call): L2 evict_first, so it does not evict the re-read buffers (x, inter, ypair)
__device__ __forceinline__ void bulk_g2s_ef(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ u64 policy_evict_first() {
  u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ u32 ldcg32(const void* p) { u32 r; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(r) : "l"(p)); return r; }
__device__ __forceinline__ void cp_async16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 r; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a) : "memory"); return r;
}
// pre-norm B element pair: bf16x2(x * (1 + w)) in fp32 (the 1/rms factor is applied in the G1 epilogue)
__device__ __forceinline__ u32 pn_cvt(u32 xv, u32 wv) {
  const float lo = __uint_as_float(xv << 16) * (1.f + __uint_as_float(wv << 16));
  const float hi = __uint_as_float(xv & 0xFFFF0000u) * (1.f + __uint_as_float(wv & 0xFFFF0000u));
  u32 pk; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk) : "f"(hi), "f"(lo)); return pk;
}
// bf16x2 a * b + c with one rounding (fused pre-norm: x + x * w = x * (1 + w))
__device__ __forceinline__ u32 bfma2(u32 a, u32 b, u32 c) {
  u32 d; asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
template <int N> struct IC { static constexpr int value = N; };
__device__ __forceinline__ void bar_consumers() { asm volatile("bar.sync 1, 256;" ::: "memory"); }


__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void bar_go_arrive() { asm volatile("bar.arrive 2, 288;" ::: "memory"); }
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int lds_volatile(const int* p) {
  int v; asm volatile("ld.volatile.shared.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory"); return v;
}
__device__ __forceinline__ void prefetch_l2(const void* p, u32 bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_go_sync() { asm volatile("bar.sync 2, 288;" ::: "memory"); }
__device__ __forceinline__ void mbar_arrive_if(u32 bar, bool p) {  // branch-free (keeps one basic block)
  asm volatile("{ .reg .pred q; setp.ne.u32 q, %1, 0; @q mbarrier.arrive.shared::cta.b64 _, [%0]; }" :: "r"(bar), "r"((u32)p) : "memory");
}
__device__ __forceinline__ u32 lanemask_lt() { u32 r; asm("mov.u32 %0, %%lanemask_lt;" : "=r"(r)); return r; }

// ---------------------------------------------------------------------------------------------
// moe_fused: the whole routed-expert MoE in one persistent kernel (grid = #SMs, 1 CTA/SM, all
// CTAs co-resident).  8 consumer warps + 1 producer/epilogue warp per CTA.
//  prologue  : every CTA compacts the routes that hit local experts (deterministic order, identical
//              in all CTAs) and builds the global work list (warp 8 = TMA producer, warp 9 = epilogue)
//              G1(e0) G1(e1) G2(e0) G1(e2) G2(e1) ... G2(e_last);  item = (phase, expert, 8-token tile,
//              32-row block) x full K; CTA c takes items c, c+G, c+2G, ...
//  G1 item   : 32 gate/up-interleaved W13 rows -> 16 inter columns (SiLU(g)*u, BF16) for <= 8 tokens;
//              bumps done1[e] (release) after its stores.
//  G2 item   : waits done1[e] == #G1 items of e (acquire), 32 W2 rows -> FP32 y (scaled by g2 and
//              1 + post_norm_w) and per-row-block partial sums of squares.
//  epilogue  : grid barrier, then token t (t = c, c+G, ...) = sum of its local pairs
//              topk_w * y * rsqrt(sum_sq / 4096 + 1e-8), BF16.  The last CTA out resets the counters.
// Weights stream through an 8-stage cp.async.bulk ring (18 KB stages, 144 KB in flight); the B
// fragments of the current 8-token tile live in 64 registers per lane (straight from global/L2).
// ---------------------------------------------------------------------------------------------
#define TW 8
#define TSTAGE 18432
#define NSTAGE 8
#define MAXR 4096
#define MAXSEG 64
#define RED_HALF (TW * 2 * 128)
#define RED_FLOATS (RED_HALF * TT)
// per-instantiation layout: NST ring stages, MR max routes (M * 8)
#define SM_RED (NST * TSTAGE)
#define SM_B1 (SM_RED + 2 * RED_FLOATS * 4)
#define SM_PTOK (SM_B1 + (TT - 1) * 8 * BSTR)
#define SM_EPAIR (SM_PTOK + MR * 2)
#define SM_PAIRW (SM_EPAIR + MR * 2)
#define SM_TOTAL SM_PAIRW
// route table (RT = 1 reads it, RT = 2 writes it), int32 words: header (nseg, n1, cnt, off, segment table), the
// TT = 2 ranges of the main kernel's gmain CTAs [4 * gmain], then u16 pair -> token [R] and i16 route -> pair [R]
#define RT_NSEG 1
#define RT_N1 2
#define RT_CNT 8
#define RT_OFF 40
#define RT_SEGS 72
#define RT_SEGE 137
#define RT_SEGP 201
#define RT_HDR 268

// PN = 1: fused pre-expert RMSNorm (wpre != nullptr); PN = 0 compiles it out of the hot loop
// TT = 2: 16-token tiles (second 8-token half of B in a padded smem tile at SM_B1)
// RT = 0: routes in its prologue; 1: reads the route table rtab (main kernel); 2: route kernel, writes rtab
template <int PN, int NST, int MR, int TT, int RT>
__global__ void __launch_bounds__((TW + 2) * 32, 1)
moe_fused_t(const unsigned char* __restrict__ w13t, const unsigned char* __restrict__ w2t,
          const float* __restrict__ gsc13, const float* __restrict__ gsc2,
          const u16* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ wts, int M,
          const int* __restrict__ local_start_p, int local_count,
          u16* __restrict__ inter, float* __restrict__ ypair, float* __restrict__ sspart, int* __restrict__ sync,
          u16* __restrict__ out, const u16* __restrict__ pw, const u16* __restrict__ wpre, u32 k16, u32 k28, u32 m4, u32 m64,
          int flags, int w2q, unsigned long long* tsb, int* __restrict__ rtab, int gmain) {
  auto TS = [&](int slot, bool who) {
    if (tsb != nullptr && who) {
      unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); tsb[blockIdx.x * 64 + slot] = t;
    }
  };
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) unsigned long long s_full[NST], s_empty[NST], s_rfull[2], s_rempty[2];
  __shared__ int s_cnt[32], s_off[32], s_base[32], s_wcnt[TW][32];
  __shared__ int s_seg_start[MAXSEG + 1], s_seg_e[MAXSEG], s_seg_ph[MAXSEG], s_nseg, s_n1;
  __shared__ int s_rng[4], s_go;
  __shared__ int s_rx[RT == 2 ? 8 : 1][32], s_rW[4];  // RT = 2, TT = 2: cut-point terms
  __shared__ float s_gsc[2][32], s_fr[8];
#if STOCK_ROUND
  __shared__ float s_fw[8];   // finalize: the slots' routing weights (stock applies them after the norm)
#endif
  __shared__ int s_fp[8];
  __shared__ float s_psq[PN ? 4 : 1][TW][8 * TT];       // PN: per-key slot, per-warp partial sum of x^2 per token
  __shared__ __align__(16) u16 s_wp[PN ? KDIM : 8];     // PN: w_pre, staged before griddepcontrol.wait
  __shared__ __align__(16) u16 s_pw[KDIM];
  const u32 ring = smem_u32(smem);
  float* red = reinterpret_cast<float*>(smem + SM_RED);
  // RT = 2 (route kernel, 1 CTA, co-resident with other kernels): its own small dynamic smem, ids [R] int32,
  // pair -> token [R] u16, route -> pair [R] i16 (R = 8 M: 16-byte aligned)
  u16* s_ptok = reinterpret_cast<u16*>(smem + (RT == 2 ? 32 * M : SM_PTOK));
  short* s_epair = reinterpret_cast<short*>(smem + (RT == 2 ? 48 * M : SM_EPAIR));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, c = blockIdx.x;
  TS(0, tid == 0);

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { mbar_init(smem_u32(&s_full[s]), 1); mbar_init(smem_u32(&s_empty[s]), TW); }
    for (int s = 0; s < 2; ++s) { mbar_init(smem_u32(&s_rfull[s]), TW); mbar_init(smem_u32(&s_rempty[s]), 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // flags & 8 (ids_ready): topk ids / weights / local_start are complete at launch (layer: produced on a
  // joined side stream); only x comes through PDL.  Routing, work lists and the weight TMA then run
  // before griddepcontrol.wait; consumers / epilogue wait before their first x load / global store.
  if (!(flags & 8)) pdl_wait();  // x / topk come from the previous kernel of the layer
  pdl_trigger();
  if (tid == 0 && !(flags & 128)) {
    // this CTA's 1/G slice of x into L2 now, while DRAM is idle: the consumers' first B loads (L2) then do not
    // wait behind the first wave of weight TMA
    const u32 xb = (u32)M * (KDIM * 2);
    const u32 ch = ((xb + G - 1) / G + 15) & ~15u;
    const u32 o = (u32)c * ch;
    if (o < xb) prefetch_l2(reinterpret_cast<const unsigned char*>(x) + o, min(ch, xb - o));
  }
  const int R = M * 8;
  int* s_ids = reinterpret_cast<int*>(smem + (RT == 2 ? 0 : SM_RED));  // raw topk ids (RT != 2: in the unused red buffers)
  int ls = 0;
  if constexpr (RT == 1) {
    // the route kernel's table (complete at launch: it reaches this launch over a full graph edge): header, this
    // CTA's TT = 2 range and both pair tables, every load issued before the barrier (one L2 round trip)
    if (tid < RT_HDR) {
      const int v = __ldcg(rtab + tid);
      if (tid == RT_NSEG) s_nseg = v;
      else if (tid == RT_N1) s_n1 = v;
      else if (tid >= RT_CNT && tid < RT_CNT + 32) s_cnt[tid - RT_CNT] = v;
      else if (tid >= RT_OFF && tid < RT_OFF + 32) s_off[tid - RT_OFF] = v;
      else if (tid >= RT_SEGS && tid < RT_SEGS + MAXSEG + 1) s_seg_start[tid - RT_SEGS] = v;
      else if (tid >= RT_SEGE && tid < RT_SEGE + MAXSEG) s_seg_e[tid - RT_SEGE] = v;
      else if (tid >= RT_SEGP && tid < RT_SEGP + MAXSEG) s_seg_ph[tid - RT_SEGP] = v;
    }
    if (TT == 2 && tid >= RT_HDR && tid < RT_HDR + 4) s_rng[tid - RT_HDR] = __ldcg(rtab + RT_HDR + 4 * c + (tid - RT_HDR));
    const uint4* tab = reinterpret_cast<const uint4*>(rtab + RT_HDR + 4 * gmain);
    for (int i = tid; i < R / 4; i += (TW + 2) * 32) {  // R / 8 uint4 of pair -> token, then R / 8 of route -> pair
      const uint4 v = __ldcg(tab + i);
      if (i < R / 8) reinterpret_cast<uint4*>(s_ptok)[i] = v; else reinterpret_cast<uint4*>(s_epair)[i - R / 8] = v;
    }
    if (tid == 0) s_go = 0;
  } else {
  // every global load of the prologue is issued before the first barrier: one memory round trip
  for (int i = tid; i < R; i += (TW + 2) * 32) s_ids[i] = ids[i];
  if (tid < 32) {
    s_cnt[tid] = 0; s_base[tid] = 0;
    if (tid == 0) { s_nseg = *local_start_p; s_go = 0; }
  }
  __syncthreads();
  ls = s_nseg;
  for (int i = tid; i < R; i += (TW + 2) * 32) {
    const int e = (s_ids[i] - ls) & 255;  // local_start may wrap around 256
    if (e < local_count) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  if (warp == 0) {
    // segment table (warp-parallel): G1(e) for the active experts in id order, then G2(e)
    const int cnt = s_cnt[lane];
    const int nt = (cnt + 8 * TT - 1) / (8 * TT);
    const u32 act = __ballot_sync(0xffffffffu, cnt > 0);
    const int na = __popc(act), rk = __popc(act & lanemask_lt());
    int o = cnt, p1 = nt << 8, p2 = nt << 7;  // inclusive scans
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, o, d), b1 = __shfl_up_sync(0xffffffffu, p1, d), b2 = __shfl_up_sync(0xffffffffu, p2, d);
      if (lane >= d) { o += a; p1 += b1; p2 += b2; }
    }
    const int t1 = __shfl_sync(0xffffffffu, p1, 31), t2 = __shfl_sync(0xffffffffu, p2, 31);
    s_off[lane] = o - cnt;
    if (cnt > 0) {
      s_seg_start[rk] = p1 - (nt << 8); s_seg_e[rk] = lane; s_seg_ph[rk] = 1;
      s_seg_start[na + rk] = t1 + p2 - (nt << 7); s_seg_e[na + rk] = lane; s_seg_ph[na + rk] = 2;
    }
    if (lane == 0) { s_seg_start[2 * na] = t1 + t2; s_nseg = 2 * na; s_n1 = t1; }
    if constexpr (TT == 2) {
      // cost-weighted ranges: item weight 4 (<= 8 tokens) or w2q (9..16 tokens); G2 weight = G1 weight / 2.
      // lane = expert; the lane whose segment holds a cut point converts it to an item index (ballot).
      const int wf = w2q, lt = cnt - 16 * (nt - 1), wl = lt > 8 ? wf : 4;
      const int w1 = cnt > 0 ? ((nt - 1) * wf + wl) << 8 : 0;
      int sw1 = w1, sw2 = w1 >> 1;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, sw1, d), b2 = __shfl_up_sync(0xffffffffu, sw2, d);
        if (lane >= d) { sw1 += a; sw2 += b2; }
      }
      const int W1 = __shfl_sync(0xffffffffu, sw1, 31), W2 = __shfl_sync(0xffffffffu, sw2, 31);
      const int is1 = p1 - (nt << 8), is2 = t1 + p2 - (nt << 7);  // this expert's G1 / G2 segment starts
      // float cut points / ceil-divisions: not exact, but monotonic and evaluated identically in every CTA,
      // so neighbouring CTAs agree on their shared boundary (no integer divisions on the prologue's path)
      if constexpr (RT == 2) {
        // route kernel: publish this expert's terms of the cut-point formula below; every CTA's cut points are
        // then evaluated in parallel (one thread each) with the same float arithmetic
        s_rx[0][lane] = sw1 - w1; s_rx[1][lane] = sw1; s_rx[2][lane] = sw2 - (w1 >> 1); s_rx[3][lane] = sw2;
        s_rx[4][lane] = nt; s_rx[5][lane] = wl; s_rx[6][lane] = is1; s_rx[7][lane] = is2;
        if (lane == 0) { s_rW[0] = W1; s_rW[1] = W2; s_rW[2] = t1; s_rW[3] = t2; }
      } else {
      const float rG = __frcp_rn((float)G), rwf = __frcp_rn((float)wf), rwl = __frcp_rn((float)wl);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int p2_ = t >> 1, cc = c + (t & 1);
        const int Wt = p2_ ? W2 : W1;
        const int p = min(__float2int_rd((float)cc * ((float)Wt * rG)), Wt);
        const int ws = p2_ ? sw2 - (w1 >> 1) : sw1 - w1, we = p2_ ? sw2 : sw1;
        const bool own = cnt > 0 && ws <= p && p < we;
        const u32 bal = __ballot_sync(0xffffffffu, own);
        const int L = p2_ ? 128 : 256, q = p - ws, fw = (nt - 1) * L * wf;
        int idx = q < fw ? __float2int_ru((float)q * rwf) : (nt - 1) * L + __float2int_ru((float)(q - fw) * rwl);
        idx = (p2_ ? is2 : is1) + min(idx, nt * L);
        idx = __shfl_sync(0xffffffffu, idx, bal ? __ffs(bal) - 1 : 0);
        if (lane == 0) s_rng[t] = bal ? idx : (p2_ ? t1 + t2 : t1);
      }
      }
    }
  }
  }  // RT != 1
  __syncthreads();
  // deterministic route compaction (8 consumer warps): pair index = off[e] + #earlier routes (in t*8+s order) to e
  auto compact = [&]() {
    for (int r0 = 0; r0 < R; r0 += TW * 32) {
      const int i = r0 + tid;
      int e = -1;
      if (i < R) { e = (s_ids[i] - ls) & 255; if (e >= local_count) e = -1; }
      s_wcnt[warp][lane] = 0;
      __syncwarp();
      const u32 peers = __match_any_sync(0xffffffffu, e);
      const int rw = __popc(peers & lanemask_lt());
      if (e >= 0 && rw == 0) s_wcnt[warp][e] = __popc(peers);
      bar_consumers();
      if (e >= 0) {
        int before = s_base[e];
        for (int w = 0; w < warp; ++w) before += s_wcnt[w][e];
        const int p = s_off[e] + before + rw;
        s_ptok[p] = (u16)(i >> 3);
        s_epair[i] = (short)p;
      } else if (i < R) {
        s_epair[i] = -1;
      }
      bar_consumers();
      if (tid < 32) {
        int tot = 0;
        for (int w = 0; w < TW; ++w) tot += s_wcnt[w][tid];
        s_base[tid] += tot;
      }
      bar_consumers();
    }
  };
  if constexpr (RT == 2) {
    // route kernel.  TT = 2: CTA cc's range starts (phase p2_) for all gmain + 1 boundaries, one thread each:
    // the owner of cut position p is the one expert with ws <= p < we (ranges are disjoint and ordered, empty for
    // inactive experts), i.e. #experts with we <= p; then the range conversion with that expert's terms
    if constexpr (TT == 2) {
      for (int t = tid; t < 2 * (gmain + 1); t += (TW + 2) * 32) {
        const int p2_ = t > gmain, cc = p2_ ? t - (gmain + 1) : t;
        const int Wt = s_rW[p2_];
        const float rG = __frcp_rn((float)gmain);
        const int p = min(__float2int_rd((float)cc * ((float)Wt * rG)), Wt);
        int e = 0;
#pragma unroll
        for (int k = 0; k < 32; ++k) e += s_rx[1 + 2 * p2_][k] <= p;
        int v = p2_ ? s_rW[2] + s_rW[3] : s_rW[2];
        if (e < 32) {
          const int ws = s_rx[2 * p2_][e], nt = s_rx[4][e], wl = s_rx[5][e], wf = w2q;
          const float rwf = __frcp_rn((float)wf), rwl = __frcp_rn((float)wl);
          const int L = p2_ ? 128 : 256, q = p - ws, fw = (nt - 1) * L * wf;
          const int idx = q < fw ? __float2int_ru((float)q * rwf) : (nt - 1) * L + __float2int_ru((float)(q - fw) * rwl);
          v = s_rx[6 + p2_][e] + min(idx, nt * L);
        }
        if (cc < gmain) rtab[RT_HDR + 4 * cc + 2 * p2_] = v;
        if (cc > 0) rtab[RT_HDR + 4 * (cc - 1) + 2 * p2_ + 1] = v;
      }
    }
    // then the compaction and the table
    if (warp < TW) compact();
    __syncthreads();
    if (tid < RT_HDR) {
      int v = 0;
      if (tid == RT_NSEG) v = s_nseg;
      else if (tid == RT_N1) v = s_n1;
      else if (tid >= RT_CNT && tid < RT_CNT + 32) v = s_cnt[tid - RT_CNT];
      else if (tid >= RT_OFF && tid < RT_OFF + 32) v = s_off[tid - RT_OFF];
      else if (tid >= RT_SEGS && tid < RT_SEGS + MAXSEG + 1) v = s_seg_start[tid - RT_SEGS];
      else if (tid >= RT_SEGE && tid < RT_SEGE + MAXSEG) v = s_seg_e[tid - RT_SEGE];
      else if (tid >= RT_SEGP && tid < RT_SEGP + MAXSEG) v = s_seg_ph[tid - RT_SEGP];
      rtab[tid] = v;
    }
    uint4* tab = reinterpret_cast<uint4*>(rtab + RT_HDR + 4 * gmain);
    for (int i = tid; i < R / 4; i += (TW + 2) * 32)
      tab[i] = i < R / 8 ? reinterpret_cast<const uint4*>(s_ptok)[i] : reinterpret_cast<const uint4*>(s_epair)[i - R / 8];
    return;
  }
  // CTA c: contiguous range of the G1 list, then a contiguous range of the G2 list
  const int N1 = s_n1, N2 = s_seg_start[s_nseg] - s_n1;
  int a1 = (c * N1) / G, b1 = ((c + 1) * N1) / G;
  int a2 = N1 + (c * N2) / G, b2 = N1 + ((c + 1) * N2) / G;
  if constexpr (TT == 2) { a1 = s_rng[0]; b1 = s_rng[1]; a2 = s_rng[2]; b2 = s_rng[3]; }
  const int n1loc = b1 - a1;
  const int nloc = n1loc + (b2 - a2);
  auto gidx = [&](int j) { return j < n1loc ? a1 + j : a2 + (j - n1loc); };
  TS(1, tid == 0);

  auto decode = [&](int i, int& k, int& ph, int& e, int& rb, int& T, int& p0, int& key) {
    while (s_seg_start[k + 1] <= i) ++k;
    ph = s_seg_ph[k]; e = s_seg_e[k];
    const int lg = ph == 1 ? 8 : 7;
    const int loc = i - s_seg_start[k];
    const int tt = loc >> lg;
    rb = loc & ((1 << lg) - 1);
    T = min(8 * TT, s_cnt[e] - tt * 8 * TT);
    p0 = s_off[e] + tt * 8 * TT;
    key = ((ph * 32 + e) << 10) + tt;
  };

  if (warp == TW) {
    // ------------------------------------ TMA producer warp ------------------------------------
    int k1 = 0, n = 0;
    const u64 pol = policy_evict_first();  // flags 0x20000: off
    for (int j = 0; j < nloc; ++j) {
      if (lane == 0) {
        int ph, e, rb, T, p0, key;
        decode(gidx(j), k1, ph, e, rb, T, p0, key);
#if PIECE_LAYOUT
        // PIECE: w13t points at the 4 tensor maps (W13 codes, W13 scales, W2 codes, W2 scales; 128 B each);
        // item = segment rb % 4 of row tile rb / 4 of this expert
        const unsigned char* mp = w13t + (ph == 1 ? 0 : 256);
        const int prt = ph == 1 ? (e << 6) + (rb >> 2) : (e << 5) + (rb >> 2), pg = rb & 3;
#else
        const unsigned char* base = ph == 1 ? w13t + ((size_t)((e << 8) + rb)) * ITEM_BYTES
                                            : w2t + ((size_t)((e << 7) + rb)) * ITEM_BYTES;
#endif
#pragma unroll 1
        for (int q = 0; q < 4; ++q, ++n) {
          const int slot = n % NST;
          if (n >= NST) mbar_wait(smem_u32(&s_empty[slot]), ((n / NST) - 1) & 1);
          mbar_expect_tx(smem_u32(&s_full[slot]), TSTAGE);
#if PIECE_LAYOUT
          // stage q: codes [kg 8][cl 2][1024 B] = box (128 u64, 2, 1, 8, 1), scales [kg][cl][128 B] = box (16 u64, ...)
          if (!(flags & 0x20000)) {
            tma5_ef(ring + slot * TSTAGE, mp, 128 * pg, 0, q, 0, prt, smem_u32(&s_full[slot]), pol);
            tma5_ef(ring + slot * TSTAGE + 16384, mp + 128, 512 + 16 * pg, 0, q, 0, prt, smem_u32(&s_full[slot]), pol);
          } else {
            tma5(ring + slot * TSTAGE, mp, 128 * pg, 0, q, 0, prt, smem_u32(&s_full[slot]));
            tma5(ring + slot * TSTAGE + 16384, mp + 128, 512 + 16 * pg, 0, q, 0, prt, smem_u32(&s_full[slot]));
          }
#else
          if (!(flags & 0x20000)) bulk_g2s_ef(ring + slot * TSTAGE, base + q * TSTAGE, TSTAGE, smem_u32(&s_full[slot]), pol);
          else bulk_g2s(ring + slot * TSTAGE, base + q * TSTAGE, TSTAGE, smem_u32(&s_full[slot]));
#endif
        }
#if !PIECE_LAYOUT
        if ((flags & 64) && j == n1loc) {
          // G1 -> G2 transition: the consumers are about to stall on done1 while the ring holds only the first
          // G2 stages, so DRAM would idle; pull the next (flags >> 8) & 7 G2 items into L2 meanwhile
          int kp = k1;
          const int P = (flags >> 8) & 7;
          for (int jj = j + 1; jj < nloc && jj <= j + P; ++jj) {
            int ph2, e2, rb2, T2, p02, key2;
            decode(gidx(jj), kp, ph2, e2, rb2, T2, p02, key2);
            const unsigned char* b2p = w2t + ((size_t)((e2 << 7) + rb2)) * ITEM_BYTES;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) prefetch_l2(b2p + q * TSTAGE, TSTAGE);
          }
        }
#endif
      }
      __syncwarp();
      if (j == 0 && !(flags & 1)) {  // consumers have issued their first B loads; release the rest of the ring
        if (flags & 32) {
          if (lane == 0) while (lds_volatile(&s_go) < TW) {}
          __syncwarp();
        } else {
          bar_go_sync();
        }
      }
    }
    if (nloc == 0 && !(flags & 1) && !(flags & 32)) bar_go_sync();
    TS(3, lane == 0);
  } else if (warp == TW + 1) {
    // -------------------------------------- epilogue warp --------------------------------------
    for (int i = lane; i < KDIM / 8; i += 32) reinterpret_cast<uint4*>(s_pw)[i] = reinterpret_cast<const uint4*>(pw)[i];
    if (flags & 8) pdl_wait();  // before the first global store (inter / ypair may alias the producer kernel's memory)
    s_gsc[0][lane] = lane < local_count ? gsc13[lane] : 0.f;
    s_gsc[1][lane] = lane < local_count ? gsc2[lane] : 0.f;
    __syncwarp();
    int k2 = 0;
    int run = 0;  // G1 items of the current expert finished since this CTA's last done1 publish
    int ekey = -1, epk = -1;  // PN: current G1 key and its key count (slot epk & 3 of s_psq)
    float rv[TT][4];          // PN: 1/rms of this lane's token columns for the current G1 key
#pragma unroll
    for (int h2 = 0; h2 < TT; ++h2)
#pragma unroll
      for (int c2 = 0; c2 < 4; ++c2) rv[h2][c2] = 1.f;
    for (int jj = 0; jj < nloc; ++jj) {
      const int b = jj & 1, u = jj >> 1;
      int ph, e, rb, T, p0, key;
      decode(gidx(jj), k2, ph, e, rb, T, p0, key);
      mbar_wait(smem_u32(&s_rfull[b]), u & 1);
      const float* rd = red + b * RED_FLOATS;
      if (ph == 1) {
        const float gs = s_gsc[0][e];
        const int jc = lane & 15, m = jc >> 3, gg = jc & 7;
        if constexpr (PN && !STOCK_ROUND) {
          if (key != ekey) {
            // fused pre-norm: the consumers stored this key's per-warp sums of x^2 before their rfull arrive
            ekey = key; ++epk;
#pragma unroll
            for (int h2 = 0; h2 < TT; ++h2) {
              if (h2 == 0 || T > 8) {
#pragma unroll
                for (int c2 = 0; c2 < 4; ++c2) {
                  const int tc = 8 * h2 + (lane >> 4) + 2 * c2;
                  float sq = 0.f;
#pragma unroll
                  for (int k = 0; k < TW; ++k) sq += s_psq[epk & 3][k][tc];
                  rv[h2][c2] = rsqrtf(sq * (1.f / KDIM) + 1e-5f);
                }
              }
            }
          }
        }
        float v[TT][4];
#pragma unroll
        for (int h2 = 0; h2 < TT; ++h2) {
          if (h2 == 0 || T > 8) {
            const float* rh = rd + h2 * RED_HALF;
#pragma unroll
            for (int c2 = 0; c2 < 4; ++c2) {
              const int col = (lane >> 4) + 2 * c2, tc = 8 * h2 + col;
              const int i = col & 1, l2 = gg * 4 + (col >> 1);
              float hg = 0.f, hu = 0.f;
#pragma unroll
              for (int k = 0; k < TW; ++k) {
                hg += rh[(k * 2 + m) * 128 + i * 32 + l2];
                hu += rh[(k * 2 + m) * 128 + (i + 2) * 32 + l2];
              }
#if STOCK_ROUND
              // stock: Marlin's epilogue bf16(bf16(acc) * bf16 gs) (gs carries 2^7, the accumulator 2^-7), then SGLang's
              // fast-math silu_and_mul (PN builds: B is already normalized, no 1/rms here)
              (void)tc;
              const float gb = gs * 0.0078125f;
              v[h2][c2] = silu_mul_stock(bf16r(bf16r(hg * 128.f) * gb), bf16r(bf16r(hu * 128.f) * gb));
#else
              const float sc = (PN && tc < T) ? gs * rv[h2][c2] : gs;
              hg *= sc; hu *= sc;
              v[h2][c2] = hg / (1.f + __expf(-hg)) * hu;
#endif
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&s_rempty[b]));
#pragma unroll
        for (int h2 = 0; h2 < TT; ++h2)
#pragma unroll
          for (int c2 = 0; c2 < 4; ++c2) {
            const int tc = 8 * h2 + (lane >> 4) + 2 * c2;
            if (tc < T) inter[(size_t)(p0 + tc) * KDIM + rb * 16 + jc] = f2bf(v[h2][c2]);
          }
        if (flags & 16) {
          // publish once per run of this expert's G1 items (the run ends at the CTA's last G1 item or where the
          // G1 list moves to the next expert's segment); the release covers every inter store of the run
          ++run;
          if (jj == n1loc - 1 || gidx(jj) + 1 >= s_seg_start[k2 + 1]) {
            __syncwarp();  // the warp's inter stores are ordered before lane 0's (cumulative) release
            if (lane == 0) red_release_add(&sync[e * 64], run);
            run = 0;
          }
        } else {
          __threadfence();
          __syncwarp();
          if (lane == 0) atomicAdd(&sync[e * 64], 1);
        }
      } else {
        const float gs = s_gsc[1][e];
        const int ri = lane, m = ri >> 4, r16 = ri & 15, gg = r16 & 7, ih = r16 >> 3;
        const int row = rb * 32 + ri;
#if STOCK_ROUND
        // stock: y = bf16(bf16(acc) * bf16 gs2) (Marlin), z = y * bf16(1 + w) in fp32 (the post-expert norm's
        // weight-first form); the sum of squares below is over z
        const float gb = gs * 0.0078125f, wfr = bf16r(1.f + bf2f(s_pw[row]));
#else
        const float sc = gs * (1.f + bf2f(s_pw[row]));
#endif
        float v[TT][8];
#pragma unroll
        for (int h2 = 0; h2 < TT; ++h2) {
          if (h2 == 0 || T > 8) {
            const float* rh = rd + h2 * RED_HALF;
#pragma unroll
            for (int col = 0; col < 8; ++col) {
              const int i = ih * 2 + (col & 1), l2 = gg * 4 + (col >> 1);
              float sacc = 0.f;
#pragma unroll
              for (int k = 0; k < TW; ++k) sacc += rh[(k * 2 + m) * 128 + i * 32 + l2];
#if STOCK_ROUND
              v[h2][col] = bf16r(bf16r(sacc * 128.f) * gb) * wfr;
#else
              v[h2][col] = sacc * sc;
#endif
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&s_rempty[b]));
#pragma unroll
        for (int h2 = 0; h2 < TT; ++h2)
#pragma unroll
          for (int col = 0; col < 8; ++col) {
            const int tc = 8 * h2 + col;
            if (tc < T) {
              ypair[(size_t)(p0 + tc) * KDIM + row] = v[h2][col];
              float q2 = v[h2][col] * v[h2][col];
#pragma unroll
              for (int o = 16; o > 0; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
              if (lane == 0) sspart[(p0 + tc) * 128 + rb] = q2;
            }
          }
      }
      TS(4 + min(jj, 57), lane == 0);
    }
  } else {
    // ------------------------------------- consumers -------------------------------------
    if constexpr (PN) {
      // w_pre is a prepared weight (constant while the graph runs), so it is read before griddepcontrol.wait;
      // the route compaction's consumer barriers order these stores before the first B conversion
#if STOCK_ROUND
      // stock: B = bf16(x * rinv * bf16(1 + w_pre)); stage bf16(1 + w_pre)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wpre) + tid + 256 * h);
        const u32 q[4] = {wv.x, wv.y, wv.z, wv.w};
        u32 o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          o[i] = (u32)f2bf(1.f + __uint_as_float(q[i] << 16)) | ((u32)f2bf(1.f + __uint_as_float(q[i] & 0xFFFF0000u)) << 16);
        reinterpret_cast<uint4*>(s_wp)[tid + 256 * h] = make_uint4(o[0], o[1], o[2], o[3]);
      }
#else
      reinterpret_cast<uint4*>(s_wp)[tid] = __ldg(reinterpret_cast<const uint4*>(wpre) + tid);
      reinterpret_cast<uint4*>(s_wp)[tid + 256] = __ldg(reinterpret_cast<const uint4*>(wpre) + tid + 256);
#endif
    }
    if constexpr (RT == 0) {
      compact();
    } else {
      bar_consumers();  // RT = 1: the PN w_pre stores above are ordered before the first B conversion
    }
    if (flags & 8) pdl_wait();  // x (and its pre-norm moments) come from the previous kernel
    TS(2, tid == 0);
    const int kg = warp, g = lane >> 2, t4 = lane & 3;
    int cur_key = -1, kc = 0, n = 0;
    int pk = -1;  // PN: G1 key count (slot pk & 3 of s_psq)
    u32 bR[32][2];
    // second-half B tile (TT == 2): rows 8..15 of the current token tile, [token 8][K 4096] bf16 with a
    // padded row stride; warp kg only ever touches its own K slice [512 kg, 512 kg + 512)
    const u32 b1base = smem_u32(smem + SM_B1);
    const u32 b1ld = b1base + (lane & 7) * BSTR + (kg * 512 + (lane >> 3) * 8) * 2;  // ldmatrix row address
    for (int j = 0; j < nloc; ++j) {
      int ph, e, rb, T, p0, key;
      decode(gidx(j), kc, ph, e, rb, T, p0, key);
      if (key != cur_key) {
        cur_key = key;
        if (PN && ph == 1) ++pk;
        const int gi = g < T ? g : 0;
        const u16* src;
        if (ph == 1) {
          src = x + (size_t)s_ptok[p0 + gi] * KDIM + kg * 512 + 2 * t4;
        } else {
          const int need = ((s_cnt[e] + 8 * TT - 1) / (8 * TT)) << 8;
          if (tid == 0) { while (ld_acquire(&sync[e * 64]) < need) __nanosleep(32); }
          bar_consumers();  // tid 0's acquire, then the CTA barrier, orders every consumer's inter loads
          src = inter + (size_t)(p0 + gi) * KDIM + kg * 512 + 2 * t4;
        }
        const bool pn = PN && ph == 1;
        const bool two = TT == 2 && T > 8;
        if (two) {
          // raw rows of tokens 8..15 (missing ones duplicate token 8) -> smem via cp.async (L2 only)
#pragma unroll
          for (int it = 0; it < 16; ++it) {
            const int tk = it >> 1, kc8 = (it & 1) * 32 + lane;
            const int tt = 8 + tk < T ? 8 + tk : 8;
            const u16* rp = ph == 1 ? x + (size_t)s_ptok[p0 + tt] * KDIM : inter + (size_t)(p0 + tt) * KDIM;
            cp_async16(b1base + tk * BSTR + (kg * 512 + kc8 * 8) * 2, rp + kg * 512 + kc8 * 8);
          }
          cp_async_commit();
        }
#pragma unroll
        for (int ks = 0; ks < 32; ++ks) {
          bR[ks][0] = ldcg32(src + ks * 16);
          bR[ks][1] = ldcg32(src + ks * 16 + 8);
        }
        if (j == 0 && (flags & 32) && !(flags & 1) && lane == 0) atomicAdd(&s_go, 1);  // loads issued, not completed
        if (pn) {
          // fused pre-norm: this warp's per-token sum of x^2 over its K slice (raw B registers; lanes g >= T hold
          // token 0, never read), then B = bf16(x + x * w_pre) with one bf16x2 FMA per pair (a single rounding);
          // the epilogue applies 1/rms to gate / up.  (A tensor-core X X^T variant spills at the 168-register cap.)
          float sq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int ks = 0; ks < 32; ++ks) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const u32 xv = bR[ks][hh];
              const float lo = __uint_as_float(xv << 16), hi = __uint_as_float(xv & 0xFFFF0000u);
              float& a = sq[hh * 2 + (ks & 1)];
              a = fmaf(lo, lo, a); a = fmaf(hi, hi, a);
            }
          }
          float q = (sq[0] + sq[1]) + (sq[2] + sq[3]);
          q += __shfl_xor_sync(0xffffffffu, q, 1);
          q += __shfl_xor_sync(0xffffffffu, q, 2);
          if (t4 == 0) s_psq[pk & 3][kg][g] = q;
#if !STOCK_ROUND
          const u32* wp32 = reinterpret_cast<const u32*>(s_wp) + kg * 256 + t4;
#pragma unroll
          for (int ks = 0; ks < 32; ++ks)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) bR[ks][hh] = bfma2(bR[ks][hh], wp32[ks * 8 + hh * 4], bR[ks][hh]);
#endif
        }
        if (two) {
          cp_async_wait_all();
          if (pn) {
            // tokens 8..15 (raw rows in smem): per-token sum of x^2 over this warp's K slice, in-place conversion
#pragma unroll 1
            for (int tk = 0; tk < 8; ++tk) {
              float sq = 0.f;
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                const int kc8 = hf * 32 + lane;
                const u32 a = b1base + tk * BSTR + (kg * 512 + kc8 * 8) * 2;
                const uint4 xv = lds128(a);
                const uint4 wv = reinterpret_cast<const uint4*>(s_wp)[kg * 64 + kc8];
                const u32 x4[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                  const float lo = __uint_as_float(x4[h] << 16), hi = __uint_as_float(x4[h] & 0xFFFF0000u);
                  sq = fmaf(lo, lo, sq); sq = fmaf(hi, hi, sq);
                }
#if STOCK_ROUND
                (void)wv;  // converted after the consumer barrier (needs rinv)
#else
                sts128(a, make_uint4(bfma2(xv.x, wv.x, xv.x), bfma2(xv.y, wv.y, xv.y), bfma2(xv.z, wv.z, xv.z),
                                     bfma2(xv.w, wv.w, xv.w)));
#endif
              }
#pragma unroll
              for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
              if (lane == 0) s_psq[pk & 3][kg][8 + tk] = sq;
            }
          }
#if !STOCK_ROUND
          __syncwarp();  // ldmatrix reads rows copied / converted by the other lanes of this warp
#endif
        }
#if STOCK_ROUND
        if (pn) {
          // stock pre-norm: all 8 warps' sums of x^2 of this key's tokens, then B = bf16(x * rinv * bf16(1 + w))
          bar_consumers();
          const u32* wp32 = reinterpret_cast<const u32*>(s_wp) + kg * 256 + t4;
          {
            float sq = 0.f;
#pragma unroll
            for (int k = 0; k < TW; ++k) sq += s_psq[pk & 3][k][g];
            const float ri = rsqrtf(sq * (1.f / KDIM) + 1e-5f);
#pragma unroll
            for (int ks = 0; ks < 32; ++ks)
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                const u32 xv = bR[ks][hh], wv = wp32[ks * 8 + hh * 4];
                bR[ks][hh] = (u32)f2bf(__uint_as_float(xv << 16) * ri * __uint_as_float(wv << 16))
                           | ((u32)f2bf(__uint_as_float(xv & 0xFFFF0000u) * ri * __uint_as_float(wv & 0xFFFF0000u)) << 16);
              }
          }
          if (two) {
#pragma unroll 1
            for (int tk = 0; tk < 8; ++tk) {
              float sq = 0.f;
#pragma unroll
              for (int k = 0; k < TW; ++k) sq += s_psq[pk & 3][k][8 + tk];
              const float ri = rsqrtf(sq * (1.f / KDIM) + 1e-5f);
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                const int kc8 = hf * 32 + lane;
                const u32 a = b1base + tk * BSTR + (kg * 512 + kc8 * 8) * 2;
                const uint4 xv = lds128(a);
                const uint4 wv = reinterpret_cast<const uint4*>(s_wp)[kg * 64 + kc8];
                const u32 x4[4] = {xv.x, xv.y, xv.z, xv.w}, w4[4] = {wv.x, wv.y, wv.z, wv.w};
                u32 o[4];
#pragma unroll
                for (int h = 0; h < 4; ++h)
                  o[h] = (u32)f2bf(__uint_as_float(x4[h] << 16) * ri * __uint_as_float(w4[h] << 16))
                       | ((u32)f2bf(__uint_as_float(x4[h] & 0xFFFF0000u) * ri * __uint_as_float(w4[h] & 0xFFFF0000u)) << 16);
                sts128(a, make_uint4(o[0], o[1], o[2], o[3]));
              }
            }
          }
        }
        if (two) __syncwarp();  // ldmatrix reads rows copied / converted by the other lanes of this warp
#endif
      }
      if (j == 0 && !(flags & 1) && !(flags & 32)) bar_go_arrive();
      auto body = [&](auto nbc) {
        constexpr int NB = decltype(nbc)::value;
        float acc[NB][2][2][4];
#pragma unroll
        for (int h2 = 0; h2 < NB; ++h2)
#pragma unroll
          for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
              for (int i = 0; i < 4; ++i) acc[h2][m][h][i] = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q, ++n) {
          const int slot = n % NST;
          mbar_wait(smem_u32(&s_full[slot]), (n / NST) & 1);
          const unsigned char* sb = smem + slot * TSTAGE;
#if PIECE_LAYOUT
          // PIECE stage: codes [kg][cl 2][mt 2][lane 32][k16 4][4 B], scales [kg][cl][mt][g 8][2 x 4 B]
          // (k16 / scale word = 2 (a & 1) + ks for 32-k unit a = 2 cl + (a & 1)): the same words as A / S below
          uint4 P[2][2];
          uint2 SP[2][2];
#pragma unroll
          for (int cl = 0; cl < 2; ++cl)
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
              P[cl][mt] = *reinterpret_cast<const uint4*>(sb + kg * 2048 + cl * 1024 + mt * 512 + lane * 16);
              SP[cl][mt] = *reinterpret_cast<const uint2*>(sb + 16384 + kg * 256 + cl * 128 + mt * 64 + g * 8);
            }
#else
          uint4 A[4], S[2];
#pragma unroll
          for (int a = 0; a < 4; ++a) A[a] = *reinterpret_cast<const uint4*>(sb + kg * 2048 + a * 512 + lane * 16);
          S[0] = *reinterpret_cast<const uint4*>(sb + 16384 + kg * 256 + g * 16);
          S[1] = *reinterpret_cast<const uint4*>(sb + 16384 + kg * 256 + 128 + g * 16);
#endif
#pragma unroll
          for (int a = 0; a < 4; ++a) {
            const int kp = q * 4 + a;
#if !PIECE_LAYOUT
            const uint4 Sv = S[a >> 1];
#endif
            u32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            if constexpr (NB == 2) ldsm_x4(b1ld + kp * 64, c0, c1, c2, c3);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#if PIECE_LAYOUT
              const u32 sw = (a & 1) ? SP[a >> 1][m].y : SP[a >> 1][m].x;
              const u32 q0 = (a & 1) ? P[a >> 1][m].z : P[a >> 1][m].x;
              const u32 q1 = (a & 1) ? P[a >> 1][m].w : P[a >> 1][m].y;
#else
              const u32 sw = (a & 1) ? (m ? Sv.w : Sv.z) : (m ? Sv.y : Sv.x);
              const u32 q0 = m ? A[a].z : A[a].x;
              const u32 q1 = m ? A[a].w : A[a].y;
#endif
              const u32 X0 = madlo(lop_and(sw, 0x00FF00FFu), k16, 0x77807780u);
              const u32 X1 = madlo(prmt_odd(sw), k16, 0x77807780u);
              u32 a0[4], a1[4];
              deq_rots(q0, X0, a0, m4, m64);
              deq_rots(q1, X1, a1, m4, m64);
              mma16816(acc[0][m][0], a0, bR[2 * kp][0], bR[2 * kp][1]);
              mma16816(acc[0][m][1], a1, bR[2 * kp + 1][0], bR[2 * kp + 1][1]);
              if constexpr (NB == 2) {
                mma16816(acc[1][m][0], a0, c0, c1);
                mma16816(acc[1][m][1], a1, c2, c3);
              }
            }
          }
          // the slot is refilled by TMA (async proxy): order this warp's generic-proxy reads of it first
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
          if (lane == 0) mbar_arrive(smem_u32(&s_empty[slot]));
        }
        const int b = j & 1, u = j >> 1;
        mbar_wait(smem_u32(&s_rempty[b]), (u & 1) ^ 1);
        float* rd = red + b * RED_FLOATS;
#pragma unroll
        for (int h2 = 0; h2 < NB; ++h2)
#pragma unroll
          for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i)
              rd[h2 * RED_HALF + (kg * 2 + m) * 128 + i * 32 + lane] = acc[h2][m][0][i] + acc[h2][m][1][i];
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&s_rfull[b]));
      };
      if constexpr (TT == 2) {
        if (T > 8) body(IC<2>{}); else body(IC<1>{});
      } else {
        body(IC<1>{});
      }
    }
    if (nloc == 0 && !(flags & 1) && !(flags & 32)) bar_go_arrive();
  }

  // --------------------------------- grid barrier + combine ---------------------------------
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    atomicAdd(&sync[32 * 64], 1);
    while (ld_acquire(&sync[32 * 64]) < G) {}
  }
  __syncthreads();
  TS(62, tid == 0);
  // finalize: unit = (token, 1024-column chunk); y loads, sum-of-squares loads and topk weights all
  // issued before the first use (one L2 round trip per unit)
  for (int uu = c; uu < M * 4; uu += G) {
    const int t = uu >> 2, ch = uu & 3;
    float4 yv[8];
    if (tid < 256) {
#pragma unroll
      for (int s8 = 0; s8 < 8; ++s8) {
        const int p = s_epair[t * 8 + s8];
        yv[s8] = p >= 0 ? __ldcg(reinterpret_cast<const float4*>(ypair + (size_t)p * KDIM + ch * 1024) + tid)
                        : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      const int p = s_epair[t * 8 + warp];
      float sq = 0.f, wt = 0.f;
      if (p >= 0) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(sspart + p * 128) + lane);
        sq = v.x + v.y + v.z + v.w;
        wt = wts[t * 8 + warp];
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
#if STOCK_ROUND
      if (lane == 0) { s_fr[warp] = p >= 0 ? rsqrtf(sq * (1.f / 4096.f) + 1e-8f) : 0.f; s_fw[warp] = wt; }
#else
      if (lane == 0) s_fr[warp] = p >= 0 ? wt * rsqrtf(sq * (1.f / 4096.f) + 1e-8f) : 0.f;
#endif
    }
    __syncthreads();
    if (tid < 256) {
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
      for (int s8 = 0; s8 < 8; ++s8) {
        const float r = s_fr[s8];
#if STOCK_ROUND
        // stock: out += (z * rsqrt(mean(z^2) + eps)) * score, slot order
        const float wq = s_fw[s8];
        a0 = fmaf(yv[s8].x * r, wq, a0); a1 = fmaf(yv[s8].y * r, wq, a1);
        a2 = fmaf(yv[s8].z * r, wq, a2); a3 = fmaf(yv[s8].w * r, wq, a3);
#else
        a0 += r * yv[s8].x; a1 += r * yv[s8].y; a2 += r * yv[s8].z; a3 += r * yv[s8].w;
#endif
      }
      uint2 o2;
      o2.x = (u32)f2bf(a0) | ((u32)f2bf(a1) << 16);
      o2.y = (u32)f2bf(a2) | ((u32)f2bf(a3) << 16);
      reinterpret_cast<uint2*>(out + (size_t)t * KDIM + ch * 1024)[tid] = o2;
    }
    __syncthreads();
  }
  if (tid == 0) {
    const int old = atomicAdd(&sync[33 * 64], 1);
    if (old == G - 1) {
      for (int e = 0; e < 32; ++e) sync[e * 64] = 0;
      sync[32 * 64] = 0;
      sync[33 * 64] = 0;
      __threadfence();
    }
  }
  TS(63, tid == 0);
}
#if STOCK_ROUND
// STOCK_ROUND pre-expert RMSNorm (one CTA per token): xn = bf16(x * rinv * bf16(1 + w)), rinv = rsqrt(mean(x^2) +
// 1e-5) (as muse_spark_moe_sm90's moe_prenorm: same per-thread fma order, 8-warp sum)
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
      const float w0 = bf16r(1.f + __uint_as_float(q[i] << 16)), w1 = bf16r(1.f + __uint_as_float(q[i] & 0xFFFF0000u));
      o[i] = (u32)f2bf(f[h * 8 + 2 * i] * rinv * w0) | ((u32)f2bf(f[h * 8 + 2 * i + 1] * rinv * w1) << 16);
    }
    orow[tid + 256 * h] = make_uint4(o[0], o[1], o[2], o[3]);
  }
}
#endif
'''

# ----------------------------------------------------------------------------------------------
# host: NVRTC compile (in-process), driver-API launch with PDL
# ----------------------------------------------------------------------------------------------
_MODS = {}


def _check(r, what):
    err = r[0] if isinstance(r, tuple) else r
    if int(err) != 0:
        raise RuntimeError(f"{what}: {err}")
    return r[1:] if isinstance(r, tuple) and len(r) > 1 else None


def _compile(names):
    todo = [n for n in names if n not in _MODS]
    if todo:
        torch.cuda.init()
        defs = f"#define PIECE_LAYOUT {int(PIECE_LAYOUT)}\n#define STOCK_ROUND {int(STOCK_ROUND)}\n"
        err, prog = nvrtc.nvrtcCreateProgram((defs + SRC).encode(), b"moe.cu", 0, [], [])
        for n in todo:
            _check(nvrtc.nvrtcAddNameExpression(prog, n.encode()), "name")
        opts = [b"--gpu-architecture=sm_90a", b"--std=c++17", b"-default-device"]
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


def _nt_for(m):
    """n-tiles per token tile for M tokens (shape only)."""
    return 1 if m <= 8 else 2


def _gemm_name(phase, nt):
    return f"moe_gemm<{phase}, {nt}>"


def _gemm_smem(nt):
    return 8 * nt * BSTR + 2 * 8 * 2 * nt * 128 * 4


# ----------------------------------------------------------------------------------------------
# weight repack (lossless permutation of the NVFP4 codes and E4M3 scales)
# ----------------------------------------------------------------------------------------------
def _unpack_codes(packed):
    """uint8 [R, K/2] -> uint8 codes [R, K] (low nibble first)."""
    return torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)


def _pack_expert(codes, sf):
    """codes uint8 [R, 4096] (final row order), sf uint8 [R, 256] -> uint8 [R/32, ITEM_BYTES].
    Item (32 rows): A region [kg 8][mt 2][j 8][lane 32][16 B], S region [kg][mt][jj 4][g 8][16 B]."""
    R = codes.shape[0]
    nrb = R // 32
    # rows: rb, mt, h, g ; k: kg, j, kk, ks, kh, t, kpair   (kp = 2j + kk, k16 = kh*8 + 2t + kpair)
    c = codes.view(nrb, 2, 2, 8, 8, 8, 2, 2, 2, 4, 2).to(torch.int64)
    # -> rb, kg, mt, j, g, t, kk, ks, h, kh, kpair
    c = c.permute(0, 4, 1, 5, 3, 9, 6, 7, 2, 8, 10)
    sh = torch.empty(2, 2, 2, dtype=torch.int64, device=codes.device)
    for h in range(2):
        for kh in range(2):
            for kpair in range(2):
                sh[h, kh, kpair] = 4 * (kpair * 4 + 3 - h - 2 * kh)
    words = (c << sh).sum(dim=(-3, -2, -1))  # rb, kg, mt, j, g, t, kk, ks
    wb = torch.stack([((words >> (8 * b)) & 255) for b in range(4)], dim=-1).to(torch.uint8)
    wb = wb.reshape(nrb, 65536)
    # scales: rows rb, mt, h, g ; groups kg, jj, qq, ks (kp = 4jj + qq) -> rb, kg, mt, jj, g, qq, h, ks
    s = sf.view(nrb, 2, 2, 8, 8, 4, 4, 2).permute(0, 4, 1, 5, 3, 6, 2, 7).contiguous()
    return torch.cat((wb, s.reshape(nrb, 8192)), dim=-1).contiguous()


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


def _pack_expert_t(codes, sf):
    """Layout for moe_gemm_t: [rb][stage q 4][A: kg 8, a 4, lane 32, 16 B | S: kg 8, hh 2, g 8, 16 B]."""
    R = codes.shape[0]
    nrb = R // 32
    # rows: rb, mt, h, g ; k: kg(8), qtr(4), a(4), ks(2), kh(2), t(4), kpair(2)  (kp = 4*qtr + a)
    c = codes.view(nrb, 2, 2, 8, 8, 4, 4, 2, 2, 4, 2).to(torch.int64)
    # -> rb, qtr, kg, a, g, t, mt, ks, kh, h, kpair  (fragment register = h + 2*kh)
    c = c.permute(0, 5, 4, 6, 3, 9, 1, 7, 8, 2, 10).reshape(nrb, 4, 8, 4, 8, 4, 2, 2, 4, 2)
    words = _pack_words_rot(c)
    wb = torch.stack([((words >> (8 * b)) & 255) for b in range(4)], dim=-1).to(torch.uint8).reshape(nrb, 4, 16384)
    # scales: rows rb, mt, h, g ; groups kg(8), qtr(4), hh(2), kk(2), ks(2) -> rb, qtr, kg, hh, g, kk, mt, h, ks
    s = sf.view(nrb, 2, 2, 8, 8, 4, 2, 2, 2).permute(0, 5, 4, 6, 3, 7, 1, 2, 8).reshape(nrb, 4, 2048)
    return torch.cat((wb, s), dim=-1).reshape(nrb, ITEM_BYTES).contiguous()


def _ef_off(M):
    """Flags bit 17 (weight-stream evict_first off) for single-token calls."""
    return 0x20000 if M == 1 else 0


def _kname(pn, nst, mr, tt, rt):
    return f"moe_fused_t<{pn}, {nst}, {mr}, {tt}, {rt}>"


def _all_kernel_names():
    sep = STOCK_ROUND and not STOCK_FUSED_PN   # stock's pre-norm as its own kernel: no fused pre-norm kernels
    pns = ((0, _CFGS),) if sep else ((0, _CFGS), (1, _CFGS_PN))
    main = [_kname(pn, nst, mr, tt, rt) for rt in (0, 1) for pn, cf in pns for (nst, mr, tt) in cf]
    extra = ["moe_prenorm"] if sep else []
    return main + [_kname(0, nst, mr, tt, 2) for (nst, mr, tt) in sorted(set(c for _, cf in pns for c in cf))] + extra


def _set_all_smem():
    for n in _all_kernel_names():
        if "<" not in n:
            continue
        nst, mr, tt, rt = (int(v) for v in n[n.index("<") + 1:-1].split(",")[1:5])
        if rt != 2:  # the route kernel takes 8 R <= 32 KB (default limit)
            _set_smem(_MODS[n], _cfg_smem(nst, mr, tt))


def _pack_chunks(codes, sf):
    """PIECE pack (as muse_spark_moe_sm90._pack_chunks): codes uint8 [R, 4096] (final row order), sf uint8 [R, 256] -> uint8
    [R/128, 64, PIECE].  Chunk (128-row tile rt, k64 chunk c): codes [wg 2][w 4][lane 32][kk 4][4 B] (word kk =
    rot-packed m16k16 A fragment of rows rt*128+wg*64+w*16+[0,16), k = 64c+16kk+[0,16)), then scales
    [wg][w][g 8][S(g,0) S(g,1) S(g+8,0) S(g+8,1) S(g,2) S(g,3) S(g+8,2) S(g+8,3)]."""
    R = codes.shape[0]
    nt = R // 128
    c = codes.view(nt, 2, 4, 2, 8, 64, 4, 2, 4, 2).to(torch.int64)    # rt, wg, w, h, g, c, kk, kh, t, kpair
    c = c.permute(0, 5, 1, 2, 4, 8, 6, 7, 3, 9).reshape(nt, 64, 2, 4, 8, 4, 4, 4, 2)  # .., kk, (kh h), kpair
    words = _pack_words_rot(c)
    wb = torch.stack([((words >> (8 * b)) & 255) for b in range(4)], dim=-1).to(torch.uint8).reshape(nt, 64, 4096)
    s = sf.view(nt, 2, 4, 2, 8, 64, 2, 2).permute(0, 5, 1, 2, 4, 6, 3, 7).reshape(nt, 64, 512)
    return torch.cat((wb, s), dim=-1).contiguous()


def _tmap_u64(ptr, dims, strides_b, box):
    """CUtensorMap bytes over u64 elements: dims / box innermost first, strides_b = byte strides of dims 1..; no
    swizzle, L2 promotion PIECE_L2_PROMO."""
    r = len(dims)
    res = cu.cuTensorMapEncodeTiled(
        cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT64, r, ptr, [cu.cuuint64_t(d) for d in dims],
        [cu.cuuint64_t(v) for v in strides_b], [cu.cuuint32_t(b) for b in box], [cu.cuuint32_t(1)] * r,
        cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
        getattr(cu.CUtensorMapL2promotion, "CU_TENSOR_MAP_L2_PROMOTION_" + PIECE_L2_PROMO),
        cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    (m,) = _check(res, "tensor map")
    return bytes(ctypes.string_at(m.getPtr(), 128))


# PIECE_LAYOUT: L2 promotion of the weight boxes (NONE and L2_128B measured best)
PIECE_L2_PROMO = "NONE"


def _piece_maps(w13p, w2p):
    """The 4 tensor maps of the PIECE stage boxes (uint8 [512] on the packs' device): per pack [576 u64][cl 2][q 4]
    [kg 8][row tile] (byte strides 4608, 9216, 36864, 294912); codes box (128, 2, 1, 8, 1), scales box (16, 2, 1, 8, 1)."""
    out = b""
    for p in (w13p, w2p):
        assert p.dtype == torch.uint8 and p.is_contiguous() and p.shape[-2:] == (64, PIECE) and p.data_ptr() % 16 == 0
        nrt = p.numel() // (64 * PIECE)
        dims, st = [576, 2, 4, 8, nrt], [PIECE, 2 * PIECE, 8 * PIECE, 64 * PIECE]
        out += _tmap_u64(p.data_ptr(), dims, st, [128, 2, 1, 8, 1]) + _tmap_u64(p.data_ptr(), dims, st, [16, 2, 1, 8, 1])
    return torch.frombuffer(bytearray(out), dtype=torch.uint8).to(w13p.device)


def build_state(w13p, w2p, gsc13, gsc2, pw, local_start_dev, local_count):
    """PIECE_LAYOUT: the kernel state from weights packed by muse_spark_moe_sm90 (a layer keeps one packed copy):
    w13p uint8 [E, 64, 64, PIECE], w2p uint8 [E, 32, 64, PIECE], gsc13 / gsc2 fp32 [E] global scales times 2^7
    (bf16-rounded under STOCK_ROUND), pw bf16 [H] post-expert norm weight (applied as 1 + pw), local_start_dev int32
    [1], local_count <= 32.  Same signature as muse_spark_moe_sm90.build_state."""
    assert PIECE_LAYOUT, "build_state needs the PIECE_LAYOUT build"
    assert local_count <= 32 and w13p.shape[0] >= local_count and w2p.shape[0] >= local_count
    dev = w13p.device
    _compile(_all_kernel_names())
    _set_all_smem()
    return {
        "w13p": w13p, "w2p": w2p, "maps": _piece_maps(w13p, w2p),
        "gsc13": gsc13, "gsc2": gsc2, "pw": pw, "local_start_dev": local_start_dev,
        "sync": torch.zeros(34 * 64, dtype=torch.int32, device=dev),  # done1[32], grid barrier x2; self-resetting
        "local_count": local_count,
        "nsm": torch.cuda.get_device_properties(dev).multi_processor_count,
    }


def _wptrs(st):
    """The kernel's two weight pointer arguments: the tensor maps (PIECE_LAYOUT) or this module's own packs."""
    return (st["maps"].data_ptr(), 0) if PIECE_LAYOUT else (st["w13t"].data_ptr(), st["w2t"].data_ptr())


def _prenorm(x, w_pre):
    """STOCK_ROUND: stock's pre-expert norm as its own kernel (PDL), bf16(x * rinv * bf16(1 + w_pre))."""
    assert w_pre.dtype == torch.bfloat16 and w_pre.numel() == H and w_pre.is_contiguous() and w_pre.data_ptr() % 16 == 0
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[-1] == H
    xn = torch.empty_like(x)
    _launch(_MODS["moe_prenorm"], (x.shape[0], 1, 1), 256, 0,
            [(x.data_ptr(), ctypes.c_void_p), (w_pre.data_ptr(), ctypes.c_void_p), (xn.data_ptr(), ctypes.c_void_p)])
    return xn


def moe_prepare(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, local_start=0, local_count=32):
    if PIECE_LAYOUT:  # the standalone entry of the PIECE build: muse_spark_moe_sm90's packing, then build_state
        return _prepare_piece(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, local_start, local_count)
    dev = w13.device
    assert local_count <= 32
    E = local_count
    w13t = torch.empty((E, 256, ITEM_BYTES), dtype=torch.uint8, device=dev)
    w2t = torch.empty((E, 128, ITEM_BYTES), dtype=torch.uint8, device=dev)
    # gate/up interleave: m-tile i = gate rows [8i, 8i+8) then up rows [8i, 8i+8)
    perm = torch.arange(2 * I, device=dev).view(2, I // 8, 8).permute(1, 0, 2).reshape(-1)
    for j, e in enumerate(range(local_start, local_start + local_count)):
        sf13 = w13_sf[e].view(torch.uint8)
        sf2 = w2_sf[e].view(torch.uint8)
        _check_scales(sf13, w13[e])
        _check_scales(sf2, w2[e])
        w13t[j] = _pack_expert_t(_unpack_codes(w13[e])[perm], sf13[perm])
        w2t[j] = _pack_expert_t(_unpack_codes(w2[e]), sf2)
    _compile(_all_kernel_names())
    _set_all_smem()
    torch.cuda.synchronize()
    return {
        "w13t": w13t, "w2t": w2t,
        "gsc13": (w13_gs[local_start:local_start + local_count].float() * 128.0).contiguous(),
        "gsc2": (w2_gs[local_start:local_start + local_count].float() * 128.0).contiguous(),
        "pw": post_norm_w.contiguous(),
        "local_start_dev": torch.tensor([local_start], dtype=torch.int32, device=dev),
        "sync": torch.zeros(34 * 64, dtype=torch.int32, device=dev),  # done1[32], grid barrier x2; self-resetting
        "local_count": local_count,
        "nsm": torch.cuda.get_device_properties(dev).multi_processor_count,
    }


def _prepare_piece(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, local_start, local_count):
    dev = w13.device
    E = local_count
    w13p = torch.empty((E, 64, 64, PIECE), dtype=torch.uint8, device=dev)
    w2p = torch.empty((E, 32, 64, PIECE), dtype=torch.uint8, device=dev)
    perm = torch.arange(2 * I, device=dev).view(2, I // 8, 8).permute(1, 0, 2).reshape(-1)
    for j, e in enumerate(range(local_start, local_start + local_count)):
        sf13 = w13_sf[e].view(torch.uint8)
        sf2 = w2_sf[e].view(torch.uint8)
        _check_scales(sf13, w13[e])
        _check_scales(sf2, w2[e])
        w13p[j] = _pack_chunks(_unpack_codes(w13[e])[perm], sf13[perm])
        w2p[j] = _pack_chunks(_unpack_codes(w2[e]), sf2)
    gs = (lambda g: g.to(torch.bfloat16).float()) if STOCK_ROUND else (lambda g: g.float())
    st = build_state(w13p, w2p, (gs(w13_gs[local_start:local_start + local_count]) * 128.0).contiguous(),
                     (gs(w2_gs[local_start:local_start + local_count]) * 128.0).contiguous(), post_norm_w.contiguous(),
                     torch.tensor([local_start], dtype=torch.int32, device=dev), local_count)
    torch.cuda.synchronize()
    return st


def moe_forward(x, topk_ids, topk_weights, st, local_start_dev=None, w_pre=None, ids_ready=False, tsb=None, flags=None):
    """x bf16 [M, 4096]; topk_ids int32 [M, 8] global expert ids; topk_weights fp32 [M, 8] -> bf16 [M, 4096].
    w_pre (bf16 [4096], optional): x is then the raw pooler output and the kernel applies the
    pre-expert RMSNorm on the fly: B = bf16(x * (1 + w_pre)), gate/up scaled by rsqrt(mean(x^2) + 1e-5) in FP32.
    w_pre must be a constant (prepared) weight: the kernel reads it before griddepcontrol.wait.
    ids_ready=True: topk_ids / topk_weights / local_start_dev are complete when the kernel launches (only x is
    produced by the PDL predecessor); routing, work lists and the weight prefetch then overlap the predecessor.
    !!! ids_ready REQUIRES that topk_ids / topk_weights / local_start_dev reach this launch through a NON-KERNEL
    !!! graph node (memcpy / event join = full dependency edge).  Under stream capture a kernel -> kernel edge into
    !!! this PDL launch is PROGRAMMATIC, so a kernel that writes the ids would race with the routing, which runs
    !!! before griddepcontrol.wait.  (Robust fallback that tolerates programmatic edges: v035_layer.py.)"""
    if STOCK_ROUND and not STOCK_FUSED_PN and w_pre is not None:  # stock's pre-norm as its own kernel
        x, w_pre = _prenorm(x, w_pre), None
    M = x.shape[0]
    R = M * TOPK
    if w_pre is not None:
        assert w_pre.dtype == torch.bfloat16 and w_pre.numel() == H and w_pre.is_contiguous() and w_pre.data_ptr() % 16 == 0
    assert R <= MAXR, "too many tokens for the fused kernel's shared-memory route table"
    dev = x.device
    vp, ci, cu32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
    inter = torch.empty((R, I), dtype=torch.bfloat16, device=dev)
    ypair = torch.empty((R, H), dtype=torch.float32, device=dev)
    sspart = torch.empty((R, 128), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    lsd = st["local_start_dev"] if local_start_dev is None else local_start_dev
    tb = tsb[0].data_ptr() if tsb is not None else 0
    nst, mr, tt = _cfg_for(M, st, w_pre is not None)
    assert R <= mr
    _launch(_MODS[_kname(1 if w_pre is not None else 0, nst, mr, tt, 0)], (st["nsm"], 1, 1), 320,
            _cfg_smem(nst, mr, tt),
            [(_wptrs(st)[0], vp), (_wptrs(st)[1], vp), (st["gsc13"].data_ptr(), vp),
             (st["gsc2"].data_ptr(), vp), (x.data_ptr(), vp), (topk_ids.data_ptr(), vp),
             (topk_weights.data_ptr(), vp), (M, ci), (lsd.data_ptr(), vp), (st["local_count"], ci),
             (inter.data_ptr(), vp), (ypair.data_ptr(), vp), (sspart.data_ptr(), vp), (st["sync"].data_ptr(), vp),
             (out.data_ptr(), vp), (st["pw"].data_ptr(), vp), (w_pre.data_ptr() if w_pre is not None else 0, vp), (16, cu32), (1 << 28, cu32), (4, cu32), (64, cu32),
             ((st.get("flags", DEFAULT_FLAGS) if flags is None else flags) | (9 if ids_ready else 0) | _ef_off(M), ci), (st.get("w2q", W2Q), ci), (tb, vp),
             (0, vp), (st["nsm"], ci)])
    return out


def moe_route_launch(topk_ids, topk_weights, st, local_start_dev=None, fused_prenorm=False):
    """Decode layer, split routing (1/2): the route kernel alone (1 CTA), on the current stream -- the layer's side
    stream right after the routing kernel.  It waits on its PDL predecessor before reading topk_ids /
    local_start_dev and writes the route table the main kernel reads instead of routing in its prologue.
    fused_prenorm: whether moe_main_launch will get w_pre (the table depends on the tile config, which does).
    Returns the per-call buffers for moe_main_launch (allocated on the current stream: keep them alive across the
    join, e.g. record_stream, when the main kernel runs on another stream).
    !!! The table must reach moe_main_launch through a NON-KERNEL graph node (memcpy / event join = full edge):
    !!! the main kernel reads it before griddepcontrol.wait, and under stream capture every kernel -> kernel edge
    !!! into its PDL launch is programmatic.  The layer's side stream already ends in a D2D memcpy (ids_full);
    !!! launch this route kernel before that copy."""
    if STOCK_ROUND and not STOCK_FUSED_PN:  # moe_main_launch runs the pre-norm as its own kernel
        fused_prenorm = False
    M = topk_ids.shape[0]
    R = M * TOPK
    assert R <= MAXR and topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
    assert topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
    nst, mr, tt = _cfg_for(M, st, fused_prenorm)
    assert R <= mr
    G = st["nsm"]
    vp, ci, cu32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
    rt = torch.empty(RT_HDR + 4 * G + R, dtype=torch.int32, device=topk_ids.device)
    lsd = st["local_start_dev"] if local_start_dev is None else local_start_dev
    # flags: no ids_ready (wait for the routing kernel first), no x prefetch (bit 7)
    _launch(_MODS[_kname(0, nst, mr, tt, 2)], (1, 1, 1), 320, 8 * R,
            [(0, vp), (0, vp), (0, vp), (0, vp), (0, vp), (topk_ids.data_ptr(), vp), (0, vp), (M, ci), (lsd.data_ptr(), vp),
             (st["local_count"], ci), (0, vp), (0, vp), (0, vp), (0, vp), (0, vp), (0, vp), (0, vp),
             (16, cu32), (1 << 28, cu32), (4, cu32), (64, cu32), ((st.get("flags", DEFAULT_FLAGS) & ~9) | 128, ci),
             (st.get("w2q", W2Q), ci), (0, vp), (rt.data_ptr(), vp), (G, ci)])
    return {"rt": rt, "wts": topk_weights, "M": M, "cfg": (nst, mr, tt), "fused_prenorm": fused_prenorm}


def moe_main_launch(x, rt, st, w_pre=None, tsb=None, flags=None):
    """Decode layer, split routing (2/2): the expert kernel given moe_route_launch's buffers, on the current stream
    (PDL after the pooler / rmsnorm: only x comes through griddepcontrol.wait).  Same math, work lists and output
    bits as moe_forward(..., ids_ready=True).  x bf16 [M, 4096] -> bf16 [M, 4096]; w_pre as in moe_forward."""
    if STOCK_ROUND and not STOCK_FUSED_PN and w_pre is not None:  # stock's pre-norm as its own kernel
        x, w_pre = _prenorm(x, w_pre), None
    M = x.shape[0]
    R = M * TOPK
    assert rt["M"] == M and rt["fused_prenorm"] == (w_pre is not None), "moe_route_launch got another M / fused_prenorm"
    if w_pre is not None:
        assert w_pre.dtype == torch.bfloat16 and w_pre.numel() == H and w_pre.is_contiguous() and w_pre.data_ptr() % 16 == 0
    nst, mr, tt = _cfg_for(M, st, w_pre is not None)
    assert (nst, mr, tt) == rt["cfg"]
    dev = x.device
    vp, ci, cu32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
    inter = torch.empty((R, I), dtype=torch.bfloat16, device=dev)
    ypair = torch.empty((R, H), dtype=torch.float32, device=dev)
    sspart = torch.empty((R, 128), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    tb = tsb[0].data_ptr() if tsb is not None else 0
    _launch(_MODS[_kname(1 if w_pre is not None else 0, nst, mr, tt, 1)], (st["nsm"], 1, 1), 320, _cfg_smem(nst, mr, tt),
            [(_wptrs(st)[0], vp), (_wptrs(st)[1], vp), (st["gsc13"].data_ptr(), vp),
             (st["gsc2"].data_ptr(), vp), (x.data_ptr(), vp), (0, vp), (rt["wts"].data_ptr(), vp), (M, ci), (0, vp),
             (st["local_count"], ci), (inter.data_ptr(), vp), (ypair.data_ptr(), vp), (sspart.data_ptr(), vp),
             (st["sync"].data_ptr(), vp), (out.data_ptr(), vp), (st["pw"].data_ptr(), vp),
             (w_pre.data_ptr() if w_pre is not None else 0, vp), (16, cu32), (1 << 28, cu32), (4, cu32), (64, cu32),
             ((st.get("flags", DEFAULT_FLAGS) if flags is None else flags) | 9 | _ef_off(M), ci), (st.get("w2q", W2Q), ci), (tb, vp),
             (rt["rt"].data_ptr(), vp), (st["nsm"], ci)])
    return out
