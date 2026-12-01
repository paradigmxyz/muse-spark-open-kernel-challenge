"""Routed experts of Muse Spark Open (NVFP4 W4A16) on Hopper for prefill-sized batches (more than 1024 tokens).

Large-tile grouped GEMM, no BF16 weight copies anywhere (dequant in registers):
  0. routing (torch, graph-safe): local routes sorted by expert (stable argsort), per-route sorted position.
  1. mb_plan (1 warp): per-expert offsets, token tiles of <= 256 rows (balanced, multiple of 8; experts in
     descending count order), tile tables; zeroes the two work-queue counters.
  2. mb_gather (1 CTA / token): optional pre-expert RMSNorm, then the token's row is written to each of its local
     routes' tile row, in the GEMM's B-operand layout: per (tile, k64 chunk) one 32 KB block = 256 rows x 128 B,
     128B-swizzled, so each pipeline stage is one contiguous cp.async.bulk.
  3. mb_gemm<1> (persistent, 1 CTA/SM, 384 threads: 2 consumer warpgroups + 1 producer warp): item = (tile,
     128 rows of w13 = 64 gate/up channel pairs) x K 4096 in 64 k64 stages (weight piece 4.5 KB + x block
     N*128 B per stage, NSLOT-deep ring).  Consumers dequantize E2M1 x E4M3 exactly into RS-wgmma A fragments
     (m64nNk16, N = tile rows rounded up to a multiple of 16).  Epilogue: global scale, SiLU(gate)*up -> BF16,
     staged through shared memory and written as whole 128 B rows straight into GEMM2's B-operand blocks (the
     item's 64 channels are GEMM2's k64 chunk rb).
  4. mb_gemm<2>: item = (tile, 128 rows of w2) x K 4096; epilogue: y = BF16(acc * gs2 * (1 + w_post)) per route row.
  5. mb_combine (1 CTA / token): out[t] = sum over t's local routes of w * y * rsqrt(mean(y^2) + 1e-8), BF16.
Work items come from an atomic queue; items are grouped GT tiles at a time, row-tile-major inside a group, so the
CTAs in flight share weight pieces and x blocks through L2.

Numerics: the weights are dequantized exactly, the GEMMs accumulate in FP32 and every value is rounded to BF16
where the Marlin path rounds it (STOCK_ROUND), so the result differs from Marlin's only by the order of the FP32
accumulation.

  st  = mb_prepare(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w)          # this GPU's 32 experts
  out = mb_forward(x_bf16[T,4096], topk_ids[T,8] (global ids), topk_w f32[T,8], local_start_dev int32[1], st,
                   w_pre=None)   # w_pre: pre-expert RMSNorm weight (applied as 1 + w), x is then the raw pooler output
"""

import ctypes

import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc

H = 4096
I = 4096
TOPK = 8
NEXP = 32
# Cross-rank balance of a prefill chunk's experts (mb_lend_plan): experts other ranks lend this one per layer, pieces
# one expert can be lent in, and token blocks a piece is made of. Arbitrary sizes, generous for c030's per-layer
# hottest-rank load of up to 2.5x the mean.
LEND_SLOTS = 8
NLOC = NEXP + LEND_SLOTS
LEND_PIECES = 4
LEND_BLOCKS = 64
# Lend table (int32): per expert the token block its owner's share ends at, its number of lent pieces, then the pieces
# (borrower rank, borrower slot, first block, end block).
L_OWN, L_NP, L_PC = 0, 256, 512
L_SZ = 512 + 256 * LEND_PIECES * 4
# Route counts per expert and token block, mb_lend_plan's dynamic shared memory.
LEND_SMEM = 256 * LEND_BLOCKS * 4
PIECE = 4608
XBLK = 32768
NSLOT = 5
# Round to bf16 where the Marlin path does (GEMM outputs, SiLU(gate)*up, the post-expert norm); set before the first
# mb_prepare.
STOCK_ROUND = True
# Read muse_spark_moe_sm90's packing (block-scale words not rotated: one more shf per word in the dequant), so a
# layer keeps one packed copy.  The global scales stay x 2^22 here; mb_state_from_piece_pack takes that module's
# x 2^7 ones.
SHARED_PIECE_LAYOUT = True
GT = 8
MAXT = 1024
P_TE, P_TP, P_TN = 64, 64 + MAXT, 64 + 2 * MAXT
P_OFF, P_TB, P_NE = 64 + 3 * MAXT, 64 + 3 * MAXT + NLOC, 64 + 3 * MAXT + 2 * NLOC
PLAN_SZ = 64 + 3 * MAXT + 3 * NLOC
STAGE = 16384   # epilogue staging: 64 tokens x 128 B per consumer warpgroup
SMEM = 1024 + NSLOT * (XBLK + PIECE) + 256 + STAGE
_NS = tuple(range(16, 257, 16))


def _wgmma_src():
    out = []
    for n in _NS:
        na = n // 2
        regs = ", ".join(f"%{i}" for i in range(na))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(na))
        out.append(f'''
__device__ __forceinline__ void wgmma_n{n}(float* d, const u32* a, u64 desc) {{
  asm volatile("{{\\n"
               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{na}, %{na + 1}, %{na + 2}, %{na + 3}}}, %{na + 4}, 1, 1, 1, 0;\\n}}"
               : {cons}
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}}''')
    disp = "\n".join(f"  if (N == {n}) wgmma_n{n}(d, a, desc);" for n in _NS)
    out.append(f'''
template <int N> __device__ __forceinline__ void wgmma_t(float* d, const u32* a, u64 desc) {{
{disp}
}}''')
    return "\n".join(out)


SRC = r'''
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;

#define KDIM 4096
#define PIECE 4608
#define XBLK 32768
#define NSLOT ''' + str(NSLOT) + r'''
#define GT ''' + str(GT) + r'''
#define MAXT ''' + str(MAXT) + r'''
#define P_TE ''' + str(P_TE) + r'''
#define P_TP ''' + str(P_TP) + r'''
#define P_TN ''' + str(P_TN) + r'''
#define P_OFF ''' + str(P_OFF) + r'''
#define P_TB ''' + str(P_TB) + r'''
#define P_NE ''' + str(P_NE) + r'''
#define NEXP ''' + str(NEXP) + r'''
#define NLOC ''' + str(NLOC) + r'''
#define LEND_SLOTS ''' + str(LEND_SLOTS) + r'''
#define LEND_PIECES ''' + str(LEND_PIECES) + r'''
#define LEND_BLOCKS ''' + str(LEND_BLOCKS) + r'''
#define L_OWN ''' + str(L_OWN) + r'''
#define L_NP ''' + str(L_NP) + r'''
#define L_PC ''' + str(L_PC) + r'''

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 r; asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ u32 pack_bf2(float lo, float hi) { return (u32)f2bf(lo) | ((u32)f2bf(hi) << 16); }
__device__ __forceinline__ float bf_lo(u32 v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(u32 v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ float tanh_fast(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float silu_mul(float g, float u) { const float h = 0.5f * g; return fmaf(h, tanh_fast(h), h) * u; }
#ifndef STOCK_ROUND
#define STOCK_ROUND 0
#endif
#ifndef SHARED_PIECE_LAYOUT
#define SHARED_PIECE_LAYOUT 0
#endif
__device__ __forceinline__ float bf16r(float f) { return bf_lo((u32)f2bf(f)); }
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

// ---- mbarrier / bulk copy ----
__device__ __forceinline__ void mbar_init(u32 bar, u32 count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(u32 bar, u32 bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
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
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 r; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a)); return r;
}
__device__ __forceinline__ uint2 lds64(u32 a) {
  uint2 r; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a)); return r;
}

// ---- wgmma ----
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void keep(u32& r) { asm volatile("" : "+r"(r) :: "memory"); }
__device__ __forceinline__ void stsm4t(u32 a, u32 r0, u32 r1, u32 r2, u32 r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm2t(u32 a, u32 r0, u32 r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(a), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ void keepf(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
// K-major B tile, 128B swizzle, 8-row atoms of 1024 B
__device__ __forceinline__ u64 make_desc(u32 addr) {
  return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
''' + _wgmma_src() + r'''

// ------------------------------------------------------------------------------------------------
// plan: 64 threads, one per local expert (own, then lent; NLOC <= 64).  counts[NLOC + 1] (index NLOC = another
// rank's) -> per-expert offsets / tile bases / tile rows, tile tables.
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(64) mb_plan(const int* __restrict__ counts, int* __restrict__ plan,
                                              int* __restrict__ ctr, int* __restrict__ dep) {
  __shared__ int s_c[64], s_n[64], s_lo;
  const int e = threadIdx.x, lane = e & 31;
  for (int i = e; i < MAXT; i += 64) dep[i] = 0;
  const int c = e < NLOC ? counts[e] : 0;
  int off = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, off, o); if (lane >= o) off += v; }
  if (e == 31) s_lo = off;
  const int ntt = (c + 255) >> 8;
  s_c[e] = c;
  s_n[e] = ntt;
  __syncthreads();
  off += (e >= 32 ? s_lo : 0) - c;
  const int ne = ntt ? ((((c + ntt - 1) / ntt) + 7) & ~7) : 0;
  int tb = 0, ntiles = 0;
  for (int j = 0; j < NLOC; ++j) {
    const int cj = s_c[j], nj = s_n[j];
    if (cj > c || (cj == c && j < e)) tb += nj;
    ntiles += nj;
  }
  if (e < NLOC) {
    plan[P_OFF + e] = off;
    plan[P_TB + e] = tb;
    plan[P_NE + e] = ne;
    for (int jt = 0; jt < ntt; ++jt) {
      plan[P_TE + tb + jt] = e;
      plan[P_TP + tb + jt] = off + jt * ne;
      plan[P_TN + tb + jt] = min(ne, c - jt * ne);
    }
    ctr[2 + e] = 0;   // the gather's per-expert position cursors
  }
  if (e == 0) { plan[0] = ntiles; ctr[0] = 0; ctr[1] = 0; }
}

// count: local expert per route (NLOC = another rank's), warp-aggregated histogram into counts (zeroed by the caller).
// With a lend table (mb_lend_plan): an own expert's routes past its owner's share of token blocks go to their
// borrower, and the routes of the pieces lent to rank me are local experts NEXP + slot. A route's block: token / blk.
__global__ void __launch_bounds__(256) mb_count(const int* __restrict__ ids, const int* __restrict__ lsp, int P,
                                                int* __restrict__ key, int* __restrict__ counts,
                                                const int* __restrict__ lend, int me, int blk) {
  const int i = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x & 31;
  int e = NLOC;
  if (i < P) {
    const int g = ids[i], l = (g - *lsp) & 255;
    if (l < NEXP) e = l;
    if (lend != nullptr && (unsigned)g < 256u) {
      const int b = (i >> 3) / blk;
      if (b >= lend[L_OWN + g]) e = NLOC;
      const int4* pc = reinterpret_cast<const int4*>(lend + L_PC) + g * LEND_PIECES;
      for (int q = 0; q < lend[L_NP + g]; ++q) {
        const int4 p = pc[q];   // borrower, slot, first block, end block
        if (p.x == me && b >= p.z && b < p.w) e = NEXP + p.y;
      }
    }
    key[i] = e;
  }
  const unsigned m = __match_any_sync(0xffffffffu, e);
  if (e < NLOC && lane == __ffs(m) - 1) atomicAdd(counts + e, __popc(m));
}

// ------------------------------------------------------------------------------------------------
// gather: one CTA (256 threads) per token: optional pre-expert RMSNorm (as muse_spark_moe_sm90's moe_prenorm), then the row
// goes to each local route's tile row in the swizzled B blocks: block (tile, c) = rows x 128 B, 16 B chunk q of row r at
// ((q ^ (r & 7)) << 4).
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) mb_gather(const u16* __restrict__ x, const u16* __restrict__ wp,
                                                 const int* __restrict__ key, int* __restrict__ inv,
                                                 const int* __restrict__ plan, int* __restrict__ cursor,
                                                 u16* __restrict__ xt) {
  __shared__ float red[8];
  __shared__ int s_pos[8];
  const int t = blockIdx.x, tid = threadIdx.x;
  if (tid < 8) {
    const int e = key[t * 8 + tid];
    int p = -1;
    if (e < NLOC) p = plan[P_OFF + e] + atomicAdd(cursor + e, 1);
    s_pos[tid] = p;
    inv[t * 8 + tid] = p;
  }
  const uint4* row = reinterpret_cast<const uint4*>(x + (size_t)t * KDIM);
  uint4 v[2] = {row[tid], row[tid + 256]};
  if (wp != nullptr) {
    float f[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const u32 q[4] = {v[h].x, v[h].y, v[h].z, v[h].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) { f[h * 8 + 2 * i] = bf_lo(q[i]); f[h * 8 + 2 * i + 1] = bf_hi(q[i]); }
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
    const uint4* wr = reinterpret_cast<const uint4*>(wp);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 wv = wr[tid + 256 * h];
      const u32 q[4] = {wv.x, wv.y, wv.z, wv.w};
      u32 o[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#if STOCK_ROUND
        o[i] = pack_bf2(f[h * 8 + 2 * i] * rinv * bf16r(1.f + bf_lo(q[i])), f[h * 8 + 2 * i + 1] * rinv * bf16r(1.f + bf_hi(q[i])));
#else
        o[i] = pack_bf2(f[h * 8 + 2 * i] * rinv * (1.f + bf_lo(q[i])), f[h * 8 + 2 * i + 1] * rinv * (1.f + bf_hi(q[i])));
#endif
      v[h] = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int s = 0; s < 8; ++s) {
    const int e = key[t * 8 + s];
    if (e >= NLOC) continue;
    const int q = s_pos[s] - plan[P_OFF + e];
    const int ne = plan[P_NE + e];
    const int jt = q / ne;
    const int tile = plan[P_TB + e] + jt, rr = q - jt * ne;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int ch = tid + 256 * h;          // 16 B chunk of the row: k = 8 ch
      const int c = ch >> 3, q16 = ch & 7;   // k64 block, chunk in the 128 B row
      uint4* dst = reinterpret_cast<uint4*>(xt + ((size_t)tile * 64 + c) * (XBLK / 2) + rr * 64 + ((q16 ^ (rr & 7)) << 3));
      *dst = v[h];
    }
  }
}

// ------------------------------------------------------------------------------------------------
// combine: one CTA (512 threads) per token.
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128) mb_combine(const u16* __restrict__ y, const int* __restrict__ key,
                                                  const int* __restrict__ inv, const float* __restrict__ wts,
                                                  const u16* __restrict__ pw, u16* __restrict__ out) {
  // one CTA (128 threads, 32 columns each) per token.  pass 1: each local route's sum of squares (per-warp partials in
  // smem); pass 2: re-read the rows (L1) and accumulate.
  __shared__ float red[8][4];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if STOCK_ROUND
  // stock's weight-first post-expert norm: z = y * bf16(1 + w) in fp32, then z * rsqrt(mean(z^2) + eps) * score
  float wf[4][8];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const uint4 wv = reinterpret_cast<const uint4*>(pw)[tid + 128 * h];
    const u32 q[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) { wf[h][2 * i] = bf16r(1.f + bf_lo(q[i])); wf[h][2 * i + 1] = bf16r(1.f + bf_hi(q[i])); }
  }
#define MB_Z(h, i, v) ((v) * wf[h][i])
#else
#define MB_Z(h, i, v) (v)
#endif
  int ps[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) { const int k = key[t * 8 + s]; ps[s] = k < NLOC ? inv[t * 8 + s] : -1; }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (ps[s] >= 0) {
      const uint4* r = reinterpret_cast<const uint4*>(y + (size_t)ps[s] * KDIM);
      uint4 v[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) v[h] = r[tid + 128 * h];
      float sq = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const u32 q[4] = {v[h].x, v[h].y, v[h].z, v[h].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float a = MB_Z(h, 2 * i, bf_lo(q[i])), b = MB_Z(h, 2 * i + 1, bf_hi(q[i])); sq = fmaf(a, a, fmaf(b, b, sq)); }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
      if (lane == 0) red[s][warp] = sq;
    }
  }
  __syncthreads();
  float acc[4][8];
#pragma unroll
  for (int h = 0; h < 4; ++h)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[h][i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (ps[s] >= 0) {
      const float rs = rsqrtf((red[s][0] + red[s][1] + red[s][2] + red[s][3]) * (1.f / KDIM) + 1e-8f), ws = wts[t * 8 + s];
#if STOCK_ROUND
#define MB_ACC(a, h, i, v) a = fmaf(MB_Z(h, i, v) * rs, ws, a)
#else
      const float sc = ws * rs;
#define MB_ACC(a, h, i, v) a = fmaf(sc, v, a)
#endif
      const uint4* r = reinterpret_cast<const uint4*>(y + (size_t)ps[s] * KDIM);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const uint4 v = r[tid + 128 * h];
        const u32 q[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) { MB_ACC(acc[h][2 * i], h, 2 * i, bf_lo(q[i])); MB_ACC(acc[h][2 * i + 1], h, 2 * i + 1, bf_hi(q[i])); }
      }
    }
  }
  uint4* o = reinterpret_cast<uint4*>(out + (size_t)t * KDIM);
#pragma unroll
  for (int h = 0; h < 4; ++h)
    o[tid + 128 * h] = make_uint4(pack_bf2(acc[h][0], acc[h][1]), pack_bf2(acc[h][2], acc[h][3]),
                                  pack_bf2(acc[h][4], acc[h][5]), pack_bf2(acc[h][6], acc[h][7]));
}

// ------------------------------------------------------------------------------------------------
// lend plan.  Every rank holds the same routes, so every rank derives the same plan without communicating.
// mb_lend_hist: per expert and token block (LEND_BLOCKS blocks of blk tokens) a route count, into cb (zeroed first).
// mb_lend_plan (one CTA): greedily lends a run of the last blocks of the most loaded rank's largest expert to the
// least loaded rank with a free slot, while that leaves the borrower at least LEND_GAIN below the current maximum.
// Loads in local routes: max(c, 64 a tile of up to 256 rows) for c routes, plus LEND_FETCH + LEND_PEN a lent piece.
// Writes the lend table (read by mb_count), rank me's lent experts' global scales (from gsc_all) and, for
// mb_lend_fetch, their weights' addresses in the owners' buffers (peer_w; w13 then w2 a slot) and their count.
// mb_lend_fetch copies those weights into this rank's staging slots, which mb_moe reads as local experts 32..39.
// ------------------------------------------------------------------------------------------------
// A lent expert's 28.3 MB over NVLink at an assumed ~330 GB/s: ~85 us, 560 local routes of ~0.15 us (c033 bench).
#define LEND_FETCH 560
// Arbitrary, in local routes: a lent piece's fixed cost, the smallest piece, the smallest gain worth a move.
#define LEND_PEN 128
#define LEND_MIN 128
#define LEND_GAIN 256
#define LEND_MOVES 32
__device__ __forceinline__ int mb_cost(int c) { return c ? max(c, 64 * ((c + 255) >> 8)) : 0; }
__global__ void __launch_bounds__(256) mb_lend_hist(const int* __restrict__ ids, int P, int blk, int ne,
                                                    int* __restrict__ cb) {
  const int i = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x & 31;
  int bin = -1;
  if (i < P) {
    const int g = ids[i];
    if ((unsigned)g < (unsigned)ne) bin = g * LEND_BLOCKS + (i >> 3) / blk;
  }
  const unsigned m = __match_any_sync(0xffffffffu, bin);
  if (bin >= 0 && lane == __ffs(m) - 1) atomicAdd(cb + bin, __popc(m));
}
__global__ void __launch_bounds__(1024) mb_lend_plan(const int* __restrict__ cbg, int me, int world,
                                                     int* __restrict__ lend, const u64* __restrict__ peer_w,
                                                     const float* __restrict__ gsc_all, float* __restrict__ gsc13,
                                                     float* __restrict__ gsc2, u64* __restrict__ lent_src) {
  extern __shared__ int cb[];   // [world * NEXP][LEND_BLOCKS] route counts
  __shared__ int own_end[256], own_cnt[256], np[256], load[32], nslot[32];
  __shared__ int4 pc[256 * LEND_PIECES];
  const int tid = threadIdx.x, ne = world * NEXP;
  for (int i = tid; i < ne * LEND_BLOCKS / 4; i += 1024)
    reinterpret_cast<int4*>(cb)[i] = reinterpret_cast<const int4*>(cbg)[i];
  __syncthreads();
  if (tid < ne) {
    int s = 0;
    for (int b = 0; b < LEND_BLOCKS; ++b) s += cb[tid * LEND_BLOCKS + b];
    own_cnt[tid] = s;
    own_end[tid] = LEND_BLOCKS;
    np[tid] = 0;
  }
  __syncthreads();
  if (tid < 32) {
    const int lane = tid;
    int ld = 0;
    if (lane < world)
      for (int j = 0; j < NEXP; ++j) ld += mb_cost(own_cnt[lane * NEXP + j]);
    load[lane] = ld;
    nslot[lane] = 0;
    __syncwarp();
    for (int mv = 0; mv < LEND_MOVES; ++mv) {
      // hot: the most loaded rank; cold: the least loaded one with a free slot (lowest rank on ties)
      int hv = lane < world ? load[lane] : -1, hr = lane;
      int cv = lane < world && nslot[lane] < LEND_SLOTS ? load[lane] : 0x7fffffff, cr = lane;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const int v = __shfl_xor_sync(0xffffffffu, hv, o), r = __shfl_xor_sync(0xffffffffu, hr, o);
        if (v > hv || (v == hv && r < hr)) { hv = v; hr = r; }
        const int w = __shfl_xor_sync(0xffffffffu, cv, o), s = __shfl_xor_sync(0xffffffffu, cr, o);
        if (w < cv || (w == cv && s < cr)) { cv = w; cr = s; }
      }
      if (cv == 0x7fffffff) break;
      // routes that would level hot and cold, the piece's fetch included
      const int want = (hv - cv - LEND_FETCH - LEND_PEN) / 2;
      if (want < LEND_MIN) break;
      // the hot rank's expert with the most routes it still owns and a piece left (lowest index on ties)
      const int e = hr * NEXP + lane;
      int bv = np[e] < LEND_PIECES ? own_cnt[e] : -1, be = e;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const int v = __shfl_xor_sync(0xffffffffu, bv, o), x = __shfl_xor_sync(0xffffffffu, be, o);
        if (v > bv || (v == bv && x < be)) { bv = v; be = x; }
      }
      if (bv < LEND_MIN) break;
      // the longest run of its last owned blocks with at most `want` routes: sums from the end, two blocks a lane
      const int end = own_end[be];
      int v0 = lane < end ? cb[be * LEND_BLOCKS + end - 1 - lane] : 0;
      int v1 = lane + 32 < end ? cb[be * LEND_BLOCKS + end - 33 - lane] : 0;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, v0, o), c = __shfl_up_sync(0xffffffffu, v1, o);
        if (lane >= o) { v0 += a; v1 += c; }
      }
      v1 += __shfl_sync(0xffffffffu, v0, 31);
      const unsigned m0 = __ballot_sync(0xffffffffu, lane < end && v0 <= want);
      const unsigned m1 = __ballot_sync(0xffffffffu, lane + 32 < end && v1 <= want);
      const int run = m1 ? 64 - __clz(m1) : 32 - __clz(m0);   // blocks; the sums only grow with the run
      const int moved = run == 0 ? 0 : run <= 32 ? __shfl_sync(0xffffffffu, v0, run - 1)
                                                 : __shfl_sync(0xffffffffu, v1, run - 33);
      const int add = mb_cost(moved) + LEND_FETCH + LEND_PEN;
      if (moved < LEND_MIN || cv + add > hv - LEND_GAIN) break;
      if (lane == 0) {
        const int k = end - run, q = np[be]++;
        pc[be * LEND_PIECES + q] = make_int4(cr, nslot[cr]++, k, end);
        own_end[be] = k;
        load[hr] += mb_cost(own_cnt[be] - moved) - mb_cost(own_cnt[be]);
        own_cnt[be] -= moved;
        load[cr] += add;
      }
      __syncwarp();
    }
  }
  __syncthreads();
  for (int i = tid; i < 256; i += 1024) {
    lend[L_OWN + i] = i < ne ? own_end[i] : LEND_BLOCKS;
    lend[L_NP + i] = i < ne ? np[i] : 0;
  }
  for (int i = tid; i < 256 * LEND_PIECES; i += 1024) {
    const int g = i / LEND_PIECES;
    const int4 p = g < ne && i % LEND_PIECES < np[g] ? pc[i] : make_int4(-1, 0, 0, 0);
    reinterpret_cast<int4*>(lend + L_PC)[i] = p;
    if (p.x == me) {
      const int o = g / NEXP, j = g % NEXP;
      lent_src[p.y] = peer_w[o] + (u64)j * (64 * 64 * PIECE);
      lent_src[LEND_SLOTS + p.y] = peer_w[world + o] + (u64)j * (32 * 64 * PIECE);
      gsc13[NEXP + p.y] = gsc_all[g];
      gsc2[NEXP + p.y] = gsc_all[ne + g];
    }
  }
  if (tid == 0) lent_src[2 * LEND_SLOTS] = (u64)nslot[me];
}
__global__ void __launch_bounds__(512) mb_lend_fetch(const u64* __restrict__ src, int4* __restrict__ stage13,
                                                     int4* __restrict__ stage2) {
  constexpr long long N13 = 64LL * 64 * PIECE / 16, N2 = 32LL * 64 * PIECE / 16;   // int4 a slot
  const int n = (int)src[2 * LEND_SLOTS];
  const long long step = (long long)gridDim.x * 512, i0 = (long long)blockIdx.x * 512 + threadIdx.x;
  for (int sl = 0; sl < n; ++sl) {
    const int4* a = reinterpret_cast<const int4*>(src[sl]);
    const int4* b = reinterpret_cast<const int4*>(src[LEND_SLOTS + sl]);
    int4* da = stage13 + sl * N13;
    int4* db = stage2 + sl * N2;
    for (long long i = i0; i < N13; i += step) da[i] = a[i];
    for (long long i = i0; i < N2; i += step) db[i] = b[i];
  }
}

// ------------------------------------------------------------------------------------------------
// grouped GEMM.  PH 1: w13 (64 row tiles of 128), SiLU*up epilogue into GEMM2's B blocks; PH 2: w2 (32 row tiles), y rows.
// ------------------------------------------------------------------------------------------------
struct Item { int tile, rb, e, n, p0, ph, q; };
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ u32 smid() { u32 r; asm("mov.u32 %0, %smid;" : "=r"(r)); return r; }
// k64 weight pieces per pipeline stage: one mbarrier round trip per stage costs ~0.3 us per SM whatever its bytes, so
// small-N stages carry 2-4 pieces (extra pieces and the x chunks share the stage's 32 KB x slot)
__device__ __forceinline__ constexpr int pk_of(int ncls) { return ncls <= 32 ? 4 : ncls <= 96 ? 2 : 1; }

template <int PH, int N, int PK>
__device__ __forceinline__ void run_item(const Item& d, int sg0, u32 wring, u32 xring, u32 full0, u32 empty0,
                                         const float* __restrict__ gsc, u16* __restrict__ out,
                                         const u16* __restrict__ pw, u32 k16, u32 k28, u32 m4, u32 m64, int mode,
                                         u32 stg) {
  constexpr int NA = N / 2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = warp >> 2, w = warp & 3, g = lane >> 2, t = lane & 3;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) { acc[i] = 0.f; keepf(acc[i]); }
  const u32 woff = ((wg * 4 + w) * 32 + lane) * 16;
  const u32 soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  int slot = sg0 % NSLOT;
  u32 par = (sg0 / NSLOT) & 1;
#pragma unroll 1
  for (int s = 0; s < 64; s += PK) {
    mbar_wait(full0 + slot * 8, par);
    const u32 xs = xring + slot * XBLK;
    u32 A[PK][4][4];
#pragma unroll
    for (int j = 0; j < PK; ++j) {
      const u32 wb = j == 0 ? wring + slot * PIECE : xs + PK * N * 128 + (j - 1) * PIECE;
      const uint4 qq = lds128(wb + woff);
      const uint2 sc = lds64(wb + soff);
      // bf16x2 scale pairs: E4M3 bits (non-negative, normal) under exponent field 0xE0 (an OR: its low 4 bits are 0);
      // the scale words are stored rotated left by 4, so bytes 0/2 sit at bits 4-10 / 20-26 and bytes 1/3 after a
      // rotate by 24; the 2^-15 against the exact bf16 exponent bias is folded into the global scale
#if SHARED_PIECE_LAYOUT   // scale words as stored unrotated: rotate by 4 here
      const u32 X0 = lop_or_and(shfl_w(sc.x, 4), 0x07F007F0u, 0x70007000u);
      const u32 X1 = lop_or_and(shfl_w(sc.x, 28), 0x07F007F0u, 0x70007000u);
      const u32 X2 = lop_or_and(shfl_w(sc.y, 4), 0x07F007F0u, 0x70007000u);
      const u32 X3 = lop_or_and(shfl_w(sc.y, 28), 0x07F007F0u, 0x70007000u);
#else
      const u32 X0 = lop_or_and(sc.x, 0x07F007F0u, 0x70007000u);
      const u32 X1 = lop_or_and(shfl_w(sc.x, 24), 0x07F007F0u, 0x70007000u);
      const u32 X2 = lop_or_and(sc.y, 0x07F007F0u, 0x70007000u);
      const u32 X3 = lop_or_and(shfl_w(sc.y, 24), 0x07F007F0u, 0x70007000u);
#endif
      deq_rots(qq.x, X0, A[j][0], m4, m64);
      deq_rots(qq.y, X1, A[j][1], m4, m64);
      deq_rots(qq.z, X2, A[j][2], m4, m64);
      deq_rots(qq.w, X3, A[j][3], m4, m64);
    }
#pragma unroll
    for (int j = 0; j < PK; ++j)
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int i = 0; i < 4; ++i) keep(A[j][kk][i]);
    {
      // one descriptor per stage, the k16 steps as immediate adds (address field = byte offset >> 4): computing each
      // descriptor from its address costs a dependent chain of uniform ops per wgmma, which starves the tensor core
      const u64 d0 = make_desc(xs);
      wgmma_fence();
#pragma unroll
      for (int j = 0; j < PK; ++j)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_t<N>(acc, A[j][kk], d0 + (u64)((j * N * 128 + kk * 32) >> 4));
      wgmma_commit();
      wgmma_wait<0>();
    }
#pragma unroll
    for (int j = 0; j < PK; ++j)
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int i = 0; i < 4; ++i) keep(A[j][kk][i]);
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + slot * 8);
    if (++slot == NSLOT) { slot = 0; par ^= 1u; }
  }
#pragma unroll
  for (int i = 0; i < NA; ++i) keepf(acc[i]);

  // Epilogue: the accumulators are transposed into shared memory with stmatrix.trans (rows = tokens), then written
  // out as whole rows with 16 B stores; 64 tokens per round.  stmatrix lane L gives the row address of matrix L / 8,
  // row L % 8; matrix rows are 8 tokens.
  const int n = d.n;
  const float gs = gsc[d.e];
  const int mq = lane >> 3, mi = lane & 7;
  if (PH == 1) {
    // inter row (token) = this item's 64 channels, 128 B with the global block's 16 B-chunk swizzle (chunk ^ token % 8),
    // staged in the same layout so rows copy out unchanged; this warp's 8 channels are chunk wg * 4 + w
    u16* blk = out + ((size_t)d.tile * 64 + d.rb) * (XBLK / 2);
    const int ck = wg * 4 + w;
#pragma unroll
    for (int c = 0; c < (N + 63) / 64; ++c) {
      constexpr int NB = N / 8;
#pragma unroll
      for (int j = 8 * c; j < 8 * c + 8 && j < NB; j += 4) {
        u32 r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int jq = j + q < NB ? j + q : j;
#if STOCK_ROUND
          // Marlin: bf16 accumulator, then a bf16 multiply by the bf16 global scale (gs here carries 2^22)
          const float gb = gs * 0x1p-22f;
          const float va = silu_mul_stock(bf16r(bf16r(acc[4 * jq] * 0x1p22f) * gb), bf16r(bf16r(acc[4 * jq + 2] * 0x1p22f) * gb));
          const float vb = silu_mul_stock(bf16r(bf16r(acc[4 * jq + 1] * 0x1p22f) * gb), bf16r(bf16r(acc[4 * jq + 3] * 0x1p22f) * gb));
#else
          const float va = silu_mul(acc[4 * jq] * gs, acc[4 * jq + 2] * gs);
          const float vb = silu_mul(acc[4 * jq + 1] * gs, acc[4 * jq + 3] * gs);
#endif
          r[q] = pack_bf2(va, vb);   // channel g, tokens 8 jq + 2t, + 1
        }
        const u32 a = stg + (8 * (j + mq) + mi - 64 * c) * 128 + ((ck ^ mi) << 4);
        if (j + 4 <= NB) stsm4t(a, r[0], r[1], r[2], r[3]);
        else stsm2t(a, r[0], r[1]);
      }
      asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int e = k * 256 + tid, tl = e >> 3, rr = 64 * c + tl;
        if (rr < n) *reinterpret_cast<uint4*>(blk + rr * 64 + (e & 7) * 8) = lds128(stg + tl * 128 + (e & 7) * 16);
      }
      asm volatile("bar.sync 1, 256;" ::: "memory");
    }
  } else {
    // y rows (tokens) x this warpgroup's 64 columns, per warpgroup staging, chunks swizzled by token % 8
    const int r0 = d.rb * 128 + wg * 64 + w * 16 + g;
#if STOCK_ROUND
    // Marlin: bf16 accumulator x bf16 global scale; the (1 + w) moves to the combine (stock's weight-first norm)
    const float gb = gs * 0x1p-22f;
#define MB_Y(a, sc) (bf16r((a) * 0x1p22f) * gb)
#else
    const float s0 = gs * (1.f + bf_lo((u32)pw[r0])), s1 = gs * (1.f + bf_lo((u32)pw[r0 + 8]));
#define MB_Y(a, sc) ((a) * (sc))
#endif
    const u32 sw = stg + wg * 8192;
    u16* yo = out + (size_t)d.p0 * KDIM + d.rb * 128 + wg * 64;
#pragma unroll
    for (int c = 0; c < (N + 63) / 64; ++c) {
#pragma unroll
      for (int j = 8 * c; j < 8 * c + 8 && j < N / 8; j += 2) {
        const int tl = 8 * (j + (mq >> 1)) + mi - 64 * c;
        stsm4t(sw + tl * 128 + (((2 * w + (mq & 1)) ^ mi) << 4),
               pack_bf2(MB_Y(acc[4 * j], s0), MB_Y(acc[4 * j + 1], s0)), pack_bf2(MB_Y(acc[4 * j + 2], s1), MB_Y(acc[4 * j + 3], s1)),
               pack_bf2(MB_Y(acc[4 * j + 4], s0), MB_Y(acc[4 * j + 5], s0)), pack_bf2(MB_Y(acc[4 * j + 6], s1), MB_Y(acc[4 * j + 7], s1)));
      }
      asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
      const int tw = tid & 127;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int e = k * 128 + tw, tl = e >> 3, ch = e & 7, rr = 64 * c + tl;
        if (rr < n) *reinterpret_cast<uint4*>(yo + (size_t)rr * KDIM + ch * 8) = lds128(sw + tl * 128 + ((ch ^ (tl & 7)) << 4));
      }
      asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
    }
  }
}

// one consumer instantiation per (phase, 16-token class, pieces per stage)
#define MB_ITEM(PH, NN, GS, OUT)                                                                                     \
  {                                                                                                                  \
    run_item<PH, NN, pk_of(NN)>(d, sg, wring, xring, full0, empty0, GS, OUT, pw, k16, k28, m4, m64, mode, stg);          \
  }
#define MB_DISPATCH(PH, GS, OUT)   \
  switch ((d.n + 15) >> 4) {       \
    case 1: MB_ITEM(PH, 16, GS, OUT); break; \
    case 2: MB_ITEM(PH, 32, GS, OUT); break; \
    case 3: MB_ITEM(PH, 48, GS, OUT); break; \
    case 4: MB_ITEM(PH, 64, GS, OUT); break; \
    case 5: MB_ITEM(PH, 80, GS, OUT); break; \
    case 6: MB_ITEM(PH, 96, GS, OUT); break; \
    case 7: MB_ITEM(PH, 112, GS, OUT); break; \
    case 8: MB_ITEM(PH, 128, GS, OUT); break; \
    case 9: MB_ITEM(PH, 144, GS, OUT); break; \
    case 10: MB_ITEM(PH, 160, GS, OUT); break; \
    case 11: MB_ITEM(PH, 176, GS, OUT); break; \
    case 12: MB_ITEM(PH, 192, GS, OUT); break; \
    case 13: MB_ITEM(PH, 208, GS, OUT); break; \
    case 14: MB_ITEM(PH, 224, GS, OUT); break; \
    case 15: MB_ITEM(PH, 240, GS, OUT); break; \
    case 16: MB_ITEM(PH, 256, GS, OUT); break; \
    default: break;                \
  }

__global__ void __launch_bounds__(384, 1) mb_moe(const u8* __restrict__ w13p, const u8* __restrict__ w2p,
                                                 const float* __restrict__ gsc13, const float* __restrict__ gsc2,
                                                 const u16* __restrict__ xt, u16* __restrict__ inter, u16* __restrict__ y,
                                                 const int* __restrict__ plan, int* __restrict__ ctr, int* __restrict__ dep,
                                                 const u16* __restrict__ pw, u32 k16, u32 k28, u32 m4, u32 m64,
                                                 int gt, int mode, unsigned long long* __restrict__ trace,
                                                 const u64* __restrict__ lent_w) {
  constexpr int RT1 = 64, RT2 = 32;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const u32 base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 xring = base, wring = base + NSLOT * XBLK;
  const u32 bars = wring + NSLOT * PIECE;
  const u32 full0 = bars, empty0 = bars + 8 * NSLOT, ifull0 = bars + 16 * NSLOT, iempty0 = ifull0 + 16;
  const u32 stg = bars + 256;   // epilogue staging (STAGE bytes)
  Item* s_item = reinterpret_cast<Item*>(smem_raw + (iempty0 + 16 - smem_u32(smem_raw)));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { mbar_init(full0 + 8 * s, 1); mbar_init(empty0 + 8 * s, 8); }
    for (int i = 0; i < 2; ++i) { mbar_init(ifull0 + 8 * i, 1); mbar_init(iempty0 + 8 * i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int ntiles = plan[0];
  const int n1 = ntiles * RT1, n2 = ntiles * RT2;
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (warp == 8) {
      // the whole warp runs the loop (setmaxnreg below is .sync.aligned: all 32 lanes must reach it together);
      // lane 0 claims, posts and issues, the other lanes follow the same uniform control flow
      int sg = 0;
      for (int k = 0;; ++k) {
        int idx = 0;
        if (lane == 0) idx = atomicAdd(ctr, 1);
        idx = __shfl_sync(0xffffffffu, idx, 0);
        Item d;
        d.tile = -1;
        d.q = idx;
        if (trace != nullptr && lane == 0 && idx < n1 + n2) trace[5 * idx] = gtime();
        if (idx < n1 + n2) {
          const int RT = idx < n1 ? RT1 : RT2;
          d.ph = idx < n1 ? 1 : 2;
          if (idx >= n1) idx -= n1;
          const int gi = idx / (gt * RT), r = idx - gi * (gt * RT);
          const int gsz = min(gt, ntiles - gi * gt);
          d.rb = r / gsz;
          d.tile = gi * gt + (r - d.rb * gsz);
          d.e = plan[P_TE + d.tile];
          d.p0 = plan[P_TP + d.tile];
          d.n = plan[P_TN + d.tile];
        }
        mbar_wait(iempty0 + 8 * (k & 1), ((k >> 1) & 1) ^ 1);
        if (lane == 0) {
          s_item[k & 1] = d;
          mbar_arrive(ifull0 + 8 * (k & 1));
        }
        __syncwarp();
        if (d.tile < 0) break;
        const int ncls = (d.n + 15) & ~15;
        const u32 xbytes = ncls * 128;
        const int RT = d.ph == 1 ? RT1 : RT2;
        // a lent expert's weights: the staging slot mb_lend_fetch copied them into from its owner
        const u8* wsrc = d.e < NEXP ? (d.ph == 1 ? w13p : w2p) + ((size_t)(d.e * RT + d.rb) * 64) * PIECE
                                    : reinterpret_cast<const u8*>(lent_w[(d.ph - 1) * LEND_SLOTS + d.e - NEXP])
                                          + ((size_t)d.rb * 64) * PIECE;
        const u8* xsrc = reinterpret_cast<const u8*>(d.ph == 1 ? xt : inter) + (size_t)d.tile * 64 * XBLK;
        if (d.ph == 2) {
          // the tile's inter blocks: published by its RT1 G1 items (generic stores, then red.release); read by TMA
          if (lane == 0) {
            int v;
            for (;;) {
              asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(dep + d.tile) : "memory");
              if (v >= RT1) break;
              __nanosleep(200);
            }
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          __syncwarp();
        }
        if (trace != nullptr && lane == 0) trace[5 * d.q + 1] = gtime();
        const int pk = pk_of(ncls);
        for (int s = 0; s < 64; s += pk) {
          const int slot = sg % NSLOT;
          const u32 par = (sg / NSLOT) & 1;
          mbar_wait(empty0 + 8 * slot, par ^ 1);
          if (lane == 0) {
            const u32 fb = full0 + 8 * slot, xs = xring + slot * XBLK;
            mbar_expect_tx(fb, pk * (PIECE + xbytes));
            bulk_g2s(wring + slot * PIECE, wsrc + (size_t)s * PIECE, PIECE, fb);
            if (pk > 1) bulk_g2s(xs + pk * xbytes, wsrc + (size_t)(s + 1) * PIECE, (pk - 1) * PIECE, fb);
            for (int j = 0; j < pk; ++j) bulk_g2s(xs + j * xbytes, xsrc + (size_t)(s + j) * XBLK, xbytes, fb);
          }
          __syncwarp();
          ++sg;
        }
      }
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 168;" ::: "memory");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int sg = 0;
    for (int k = 0;; ++k) {
      mbar_wait(ifull0 + 8 * (k & 1), (k >> 1) & 1);
      const Item d = s_item[k & 1];
      __syncwarp();
      if (lane == 0) mbar_arrive(iempty0 + 8 * (k & 1));
      if (d.tile < 0) break;
      if (trace != nullptr && tid == 0) trace[5 * d.q + 2] = gtime();
      u16* io = inter;
      u16* yo = y;
      asm volatile("" : "+l"(io), "+l"(yo));
      if (d.ph == 1) {
        MB_DISPATCH(1, gsc13, io);
        // publish: every consumer thread's inter stores, then one release per item
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(dep + d.tile) : "memory");
      } else {
        MB_DISPATCH(2, gsc2, yo);
      }
      if (trace != nullptr && tid == 0) {
        trace[5 * d.q + 3] = gtime();
        trace[5 * d.q + 4] = ((unsigned long long)smid() << 32) | ((u32)d.ph << 16) | (u32)d.n;
      }
      sg += 64 / pk_of((d.n + 15) & ~15);
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 168;" ::: "memory");
  }
}
'''

_MODS = {}
NVRTC_EXTRA = []
_LOG = []


def _check(r, what):
    err = r[0] if isinstance(r, tuple) else r
    if int(err) != 0:
        raise RuntimeError(f"{what}: {err}")
    return r[1:] if isinstance(r, tuple) and len(r) > 1 else None


def _compile(names):
    todo = [n for n in names if n not in _MODS]
    if todo:
        torch.cuda.init()
        err, prog = nvrtc.nvrtcCreateProgram((f"#define STOCK_ROUND {int(STOCK_ROUND)}\n#define SHARED_PIECE_LAYOUT {int(SHARED_PIECE_LAYOUT)}\n" + SRC).encode(), b"mb016.cu", 0, [], [])
        for n in todo:
            _check(nvrtc.nvrtcAddNameExpression(prog, n.encode()), "name")
        opts = [b"--gpu-architecture=sm_90a", b"--std=c++17", b"-default-device"] + [o.encode() for o in NVRTC_EXTRA]
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        _, n = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * n
        nvrtc.nvrtcGetProgramLog(prog, log)
        _LOG.append(log.decode(errors="replace"))
        if int(r[0]) != 0:
            raise RuntimeError("nvrtc: " + _LOG[-1][:8000])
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


def _launch(fn, grid, block, smem, args):
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
    cfg.sharedMemBytes = smem
    cfg.hStream = torch.cuda.current_stream().cuda_stream
    cfg.attrs = []
    cfg.numAttrs = 0
    vals = tuple(a[0] for a in args)
    types = tuple(a[1] for a in args)
    _check(cu.cuLaunchKernelEx(cfg, fn, (vals, types), 0), "launch")


# ----------------------------------------------------------------------------------------------
# weight repack (lossless permutation of the NVFP4 codes and E4M3 scales; muse_spark_moe_sm90's PIECE layout)
# ----------------------------------------------------------------------------------------------
def _unpack_codes(packed):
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
    if i == 0: return (t - 2) % 32
    if i == 1: return (t - 6) % 32
    if i == 2: return (t - 12) % 32
    return (t - 8) % 32 if t % 16 == 6 else t


def _pack_words_rot(c):
    w = torch.zeros(c.shape[:-2], dtype=torch.int64, device=c.device)
    for i in range(4):
        for kp in range(2):
            for cb in range(4):
                w |= ((c[..., i, kp] >> cb) & 1) << _rot_src(i, _TGT[cb] + 16 * kp)
    return w


def _pack_chunks(codes, sf):
    R = codes.shape[0]
    nt = R // 128
    c = codes.view(nt, 2, 4, 2, 8, 64, 4, 2, 4, 2).to(torch.int64)
    c = c.permute(0, 5, 1, 2, 4, 8, 6, 7, 3, 9).reshape(nt, 64, 2, 4, 8, 4, 4, 4, 2)
    words = _pack_words_rot(c)
    wb = torch.stack([((words >> (8 * b)) & 255) for b in range(4)], dim=-1).to(torch.uint8).reshape(nt, 64, 4096)
    s = sf.view(nt, 2, 4, 2, 8, 64, 2, 2).permute(0, 5, 1, 2, 4, 6, 3, 7).reshape(nt, 64, 128, 4).to(torch.int64)
    sw = s[..., 0] | (s[..., 1] << 8) | (s[..., 2] << 16) | (s[..., 3] << 24)
    if not SHARED_PIECE_LAYOUT:
        sw = ((sw << 4) | (sw >> 28)) & 0xFFFFFFFF   # rotate each little-endian scale word left by 4 (lossless)
    s = torch.stack([((sw >> (8 * b)) & 255) for b in range(4)], dim=-1).to(torch.uint8).reshape(nt, 64, 512)
    return torch.cat((wb, s), dim=-1).contiguous()


_NAMES = ["mb_count", "mb_plan", "mb_gather", "mb_combine", "mb_moe", "mb_lend_hist", "mb_lend_plan", "mb_lend_fetch"]


def _gs(g):
    """Per-expert global scales; bf16-rounded under STOCK_ROUND, as Marlin carries them."""
    return g.to(torch.bfloat16).float() if STOCK_ROUND else g.float()


def _state(w13p, w2p, gsc13, gsc2, pw):
    """The kernels' state: the global scales get LEND_SLOTS more entries, mb_lend_plan's for the lent experts."""
    _compile(_NAMES)
    _set_smem(_MODS["mb_moe"], SMEM)
    _set_smem(_MODS["mb_lend_plan"], LEND_SMEM)
    dev = w13p.device
    pad = torch.zeros(LEND_SLOTS, dtype=torch.float32, device=dev)
    return {
        "w13p": w13p, "w2p": w2p,
        "gsc13": torch.cat((gsc13.float(), pad)), "gsc2": torch.cat((gsc2.float(), pad)),
        "pw": pw, "nsm": torch.cuda.get_device_properties(dev).multi_processor_count,
        # set by mb_connect_lending: the owners' weight buffers, every expert's global scales, the staging slots
        "peer_w": None, "gsc_all": None, "rank": 0, "world": 1, "stage13": None, "stage2": None, "fetch": None,
        # mb_moe's lent experts' weights (w13 then w2 a slot): this rank's staging slots
        "lent_w": torch.zeros(2 * LEND_SLOTS, dtype=torch.int64, device=dev),
        # written by mb_lend_plan for mb_lend_fetch: the owners' copies of those weights, then the slot count
        "lent_src": torch.zeros(2 * LEND_SLOTS + 1, dtype=torch.int64, device=dev),
    }


def mb_connect_lending(st, peer_w13, peer_w2, gsc_all, rank, world):
    """Let mb_forward(lend=True) balance a layer across its EP group: peer_w13 / peer_w2 are every rank's w13p / w2p
    base address as mapped in this process (symmetric memory), gsc_all fp32 [2 * world * NEXP] every expert's gsc13
    then gsc2 (this module's scaling), in rank order."""
    assert world * NEXP <= 256 and len(peer_w13) == len(peer_w2) == world
    dev = st["w13p"].device
    st["peer_w"] = torch.tensor(list(peer_w13) + list(peer_w2), dtype=torch.int64, device=dev)
    st["gsc_all"] = gsc_all.float().contiguous()
    st["rank"], st["world"] = rank, world
    st["stage13"], st["stage2"], st["fetch"] = _staging(dev)
    st["lent_w"] = torch.tensor([st["stage13"].data_ptr() + s * 64 * 64 * PIECE for s in range(LEND_SLOTS)]
                                + [st["stage2"].data_ptr() + s * 32 * 64 * PIECE for s in range(LEND_SLOTS)],
                                dtype=torch.int64, device=dev)


# Per device: the staging slots of lent experts (shared by all layers, which run one after another) and the stream
# that fills them while the routes are counted and gathered.
_STAGING = {}


def _staging(dev):
    if dev not in _STAGING:
        _STAGING[dev] = (torch.empty(LEND_SLOTS * 64 * 64 * PIECE, dtype=torch.uint8, device=dev),
                         torch.empty(LEND_SLOTS * 32 * 64 * PIECE, dtype=torch.uint8, device=dev),
                         torch.cuda.Stream(device=dev))
    return _STAGING[dev]


def mb_prepare(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
    dev = w13.device
    E = w13.shape[0]
    assert E == NEXP
    w13p = torch.empty((E, 64, 64, PIECE), dtype=torch.uint8, device=dev)
    w2p = torch.empty((E, 32, 64, PIECE), dtype=torch.uint8, device=dev)
    perm = torch.arange(2 * I, device=dev).view(2, I // 8, 8).permute(1, 0, 2).reshape(-1)
    for e in range(E):
        sf13 = w13_sf[e].view(torch.uint8)
        sf2 = w2_sf[e].view(torch.uint8)
        _check_scales(sf13, w13[e])
        _check_scales(sf2, w2[e])
        w13p[e] = _pack_chunks(_unpack_codes(w13[e])[perm], sf13[perm])
        w2p[e] = _pack_chunks(_unpack_codes(w2[e]), sf2)
    st = _state(w13p, w2p, _gs(w13_gs) * 2.0 ** 22, _gs(w2_gs) * 2.0 ** 22, post_norm_w.contiguous())
    torch.cuda.synchronize()
    return st


def mb_lend_table(ids, T, st):
    """The lend table of a call over T tokens' routes (int32 [T * TOPK], the same on every rank); also writes st's lent
    weights and global scales."""
    dev = ids.device
    vp, ci = ctypes.c_void_p, ctypes.c_int
    P = T * TOPK
    ne = st["world"] * NEXP
    blk = (T + LEND_BLOCKS - 1) // LEND_BLOCKS
    counts = torch.zeros(ne * LEND_BLOCKS, dtype=torch.int32, device=dev)
    _launch(_MODS["mb_lend_hist"], ((P + 255) // 256, 1, 1), 256, 0,
            [(ids.data_ptr(), vp), (P, ci), (blk, ci), (ne, ci), (counts.data_ptr(), vp)])
    tab = torch.empty(L_SZ, dtype=torch.int32, device=dev)
    _launch(_MODS["mb_lend_plan"], (1, 1, 1), 1024, LEND_SMEM,
            [(counts.data_ptr(), vp), (st["rank"], ci), (st["world"], ci), (tab.data_ptr(), vp),
             (st["peer_w"].data_ptr(), vp), (st["gsc_all"].data_ptr(), vp), (st["gsc13"].data_ptr(), vp),
             (st["gsc2"].data_ptr(), vp), (st["lent_src"].data_ptr(), vp)])
    return tab


def mb_forward(x, topk_ids, topk_weights, local_start_dev, st, w_pre=None, gt=GT, mode=0, trace=None, lend=False):
    """This rank's experts over x [T, H] (every rank's expert ids in topk_ids). lend=True (after mb_connect_lending;
    every rank of the group passes the same topk_ids) balances the experts' work across the group's ranks first."""
    T = x.shape[0]
    P = T * TOPK
    dev = x.device
    vp, ci, cu32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
    ids = topk_ids.to(torch.int32).contiguous()
    blk = (T + LEND_BLOCKS - 1) // LEND_BLOCKS
    lend_tab = None
    if lend:
        lend_tab = mb_lend_table(ids, T, st)
        fetch = st["fetch"]
        fetch.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(fetch):
            _launch(_MODS["mb_lend_fetch"], (2 * st["nsm"], 1, 1), 512, 0,
                    [(st["lent_src"].data_ptr(), vp), (st["stage13"].data_ptr(), vp), (st["stage2"].data_ptr(), vp)])
    key = torch.empty(P, dtype=torch.int32, device=dev)
    counts = torch.zeros(NLOC + 1, dtype=torch.int32, device=dev)
    _launch(_MODS["mb_count"], ((P + 255) // 256, 1, 1), 256, 0,
            [(ids.data_ptr(), vp), (local_start_dev.data_ptr(), vp), (P, ci), (key.data_ptr(), vp), (counts.data_ptr(), vp),
             (0 if lend_tab is None else lend_tab.data_ptr(), vp), (st["rank"], ci), (blk, ci)])
    inv = torch.empty(P, dtype=torch.int32, device=dev)
    plan = torch.empty(PLAN_SZ, dtype=torch.int32, device=dev)
    ctr = torch.empty(2 + NLOC, dtype=torch.int32, device=dev)
    dep = torch.empty(MAXT, dtype=torch.int32, device=dev)
    _launch(_MODS["mb_plan"], (1, 1, 1), 64, 0,
            [(counts.data_ptr(), vp), (plan.data_ptr(), vp), (ctr.data_ptr(), vp), (dep.data_ptr(), vp)])
    maxt = min(MAXT, (P + 255) // 256 + NLOC)
    xt = torch.empty((maxt * 64 * XBLK // 2,), dtype=torch.bfloat16, device=dev)
    _launch(_MODS["mb_gather"], (T, 1, 1), 256, 0,
            [(x.data_ptr(), vp), (0 if w_pre is None else w_pre.data_ptr(), vp), (key.data_ptr(), vp),
             (inv.data_ptr(), vp), (plan.data_ptr(), vp), (ctr.data_ptr() + 8, vp), (xt.data_ptr(), vp)])
    inter = torch.empty_like(xt)
    kc = [(16, cu32), (1 << 28, cu32), (4, cu32), (64, cu32)]
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    if lend:
        torch.cuda.current_stream().wait_stream(fetch)
    _launch(_MODS["mb_moe"], (st["nsm"], 1, 1), 384, SMEM,
            [(st["w13p"].data_ptr(), vp), (st["w2p"].data_ptr(), vp), (st["gsc13"].data_ptr(), vp),
             (st["gsc2"].data_ptr(), vp), (xt.data_ptr(), vp), (inter.data_ptr(), vp), (y.data_ptr(), vp),
             (plan.data_ptr(), vp), (ctr.data_ptr(), vp), (dep.data_ptr(), vp), (st["pw"].data_ptr(), vp)] + kc
            + [(gt, ci), (mode, ci), (0 if trace is None else trace.data_ptr(), vp),
               (st["lent_w"].data_ptr() if lend else 0, vp)])
    out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    _launch(_MODS["mb_combine"], (T, 1, 1), 128, 0,
            [(y.data_ptr(), vp), (key.data_ptr(), vp), (inv.data_ptr(), vp),
             (topk_weights.float().contiguous().data_ptr(), vp), (st["pw"].data_ptr(), vp), (out.data_ptr(), vp)])
    return out


def mb_state_from_piece_pack(w13p, w2p, gsc13, gsc2, pw):
    """mb state over weights packed by muse_spark_moe_sm90 (needs SHARED_PIECE_LAYOUT): w13p uint8 [E, 64, 64, PIECE],
    w2p uint8 [E, 32, 64, PIECE], gsc13 / gsc2 fp32 [E] = that module's global scales x 2^7 (bf16-rounded first under
    STOCK_ROUND), pw bf16 [H] post-expert norm weight."""
    assert SHARED_PIECE_LAYOUT and w13p.shape[0] == NEXP
    return _state(w13p, w2p, gsc13 * 2.0 ** 15, gsc2 * 2.0 ** 15, pw)
