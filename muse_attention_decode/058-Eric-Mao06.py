# okc: problem=muse_attention_decode
"""Decode steps (q_len 1) and verify blocks (q_len 8) as hand-written CUDA kernels (compiled
once with NVRTC via cupy). Verify: 4 warps share one cp.async K/V ring per CTA; warp w owns KV
head w/2 and 4 of the 8 tokens (two m16 tiles of 8 heads x 2 tokens, K = that head's 64 dims).

CUDA decode kernel, grid splits x batch x KV-head pairs, 4 warps per CTA:
- Each warp walks its own 32-key blocks of the split independently (no CTA barriers in the
  loop): page-table indices are prefetched several blocks ahead in registers, whole 128-byte
  K and V rows (both KV heads) are copied with cp.async into a per-warp shared-memory ring.
- Swap-AB per KV head (DSW 1): S^T = K Q^T with mma.sync m16n8k32 E4M3 x E4M3 -> FP32 (M = 16
  keys, N = the KV head's 8 query heads), O^T = V^T P^T with mma.sync m16n8k16 FP16 -> FP32
  (M = 16 dims, N = 8 heads, K = 16 keys); P^T's accumulator fragment becomes PV's B fragment
  by movmatrix.trans. Dims are permuted identically in Q and K so each K fragment is one
  16-byte smem read, and V's dims so each thread reads 8 contiguous bytes of a value row.
  (DSW 0: the 16 query heads as the M rows of one product over both KV heads, zero-padded.)
- Online softmax in FP32 (exp2), P in FP16, V E4M3 -> FP16 (exact), FP32 accumulators.
  Swizzled shared-memory layouts keep the reads conflict-free.
- The split that holds the step's own token normalizes, RoPEs, E4M3-casts and stores the new
  key and value first, then reads them back like any cached row.
- Warps merge in shared memory; splits merge in a small Triton kernel with RMSNorm x
  sigmoid(gate). A single request's sliding step runs its 16 splits as one cluster instead: each
  CTA st.async's every other CTA's heads' partials into the inbox of the CTA that finishes that
  head and stores its own heads' partials locally; the inbox mbarrier counts the remote bytes and
  the local writers' arrivals (no cluster barrier, no remote reads).
- Two-level merge (DHCL): clusters of DCS consecutive splits push-merge the same way into one
  partial each, and the split combine takes NSPLIT / DCS partials instead of NSPLIT.
- Sliding decode at 2..32 (request, KV pair)s: one 8-CTA cluster per request, merged on chip the
  same way (no combine launch).
- Sliding verify: a lone request runs one KV head per CTA (V5HEAD); every sliding verify shape
  runs the step's own 8 keys as a gather-free 8-key step before the loop (V5MINI), with the RoPE
  inverse frequencies as exp2f (V5EXPI). All four warps of a warpgroup normalize and RoPE the own
  keys, with the angles the query prologue already took for those tokens (V5OKR).
- DKH1 (a lone request's sliding step): one KV head per CTA, so each KV head's window is its
  own 16-CTA cluster (grid z = KV heads, not pairs). Every warp still reads one 32-key block, but
  of 64-byte half rows, and runs half the query prologue, mma and merge code; ranks 0-7 of each
  cluster finish one of its 8 query heads. At 2..32 requests the pair path stays: there the two
  KV heads' halves of each 128-byte row, read by different SMs, cost more than the shorter code
  saves (B=16 7.8-8.4 vs 7.6 us, B=32 11.5-14.9 vs 10.2).
- VM (swap-AB decode): the CTA's warp merge goes through a tile of whole mma accumulator fragments (each 2 dims x 2
  heads) in swizzled 16-byte chunks: 8 STS.128 per lane instead of 32 scalar stores, two LDS.128 per source warp
  per merge thread (2 heads x 4 dims), both conflict-free; same pushes, same arithmetic order.
- K first (DKF in the swap-AB decode loop, V5KF in attn_verify5's producer): each block's K rows are their own
  cp.async group, issued before its V rows, so QK and the softmax start as soon as K lands; V is converted to FP16
  after its own wait. The same bytes and arithmetic, in a different gather order.
- DTRIM (swap-AB decode): block 0 skips the rescale of its all-zero accumulators, the CTA merge reads each warp's
  m and l with one LDS.128, and the cluster owner's merge folds 1 / l and v_scale into the RMSNorm eps
  (o rsqrt(mean(o^2) + eps (l / v_scale)^2)), so no IEEE divide follows the inbox wait. Exact algebra.
- swap-AB decode block math (BSCF / BLZY / BONL): the block max is taken over the raw scores and scaled once
  (score_c > 0 and rounding is monotone, so it is the max of the scaled scores) and P = ex2(fma(s, score_c, -m));
  the running max moves only when a block's max passes it by more than BLZY_T (FA4's lazy rescale: P <= 2^8 in
  FP16, the acc rescale and its warp vote skipped otherwise); l is the FP32 sum of the same FP16 P that
  multiplies V, from one more PV mma per 16 keys against a tile of ones (rows 0..7; 8..15 zero), which leaves
  every lane holding its heads' full sums (no per-element adds, no final shuffles).
- head1 entry chain (V5QE / V5SQ, verify at one (request, KV pair)): the consumers' query loads, and on the own-key
  split those keys' loads, go out at kernel entry instead of after seq's index math and the mbarrier-init barrier;
  seq can be read once per CTA through shared memory. The same loads and arithmetic, issued earlier.
Every key of the window / context is attended.
"""

import functools

import numpy as np
import torch
import triton
import triton.language as tl

import cupy as cp

try:
    from triton.language.extra import libdevice
except ImportError:  # older Triton
    from triton.language.extra.cuda import libdevice
from triton.language.extra import cuda as _tec

LOG2E = 1.4426950408889634
RMS_EPS = 1e-5

CUDA_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

#define NEG_INF (__int_as_float(0xff800000))
#ifndef BSCF
#define BSCF 0
#endif
#ifndef BLZY
#define BLZY 0
#endif
#ifndef BONL
#define BONL 0
#endif
#define BLZY_T 8.0f
#define ONE_H2 0x3C003C00u
#define BLK 32
#define NT (NWARPS * 32)
#define KP (HKV / 2)
#define ROWB (HKV * 64)
#define STAGE_BYTES (2 * BLK * 128)

__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float(((u32)h) << 16); }
__device__ __forceinline__ u16 f2bf(float f) {
    u32 u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (u16)(u >> 16);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(u32 dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp16h(u32 dst, const void* src, unsigned long long pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol));
}
__device__ __forceinline__ unsigned long long pol_evict_first() {
    unsigned long long p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ unsigned long long pol_evict_last() {
    unsigned long long p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void stg2h(float* a, float x, float y, unsigned long long pol) {
    asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(a), "f"(x), "f"(y), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
// one arrival on the mbarrier once all of this thread's earlier cp.asyncs have landed (counted in its init count)
__device__ __forceinline__ void cp_mbar_arrive_noinc(u32 a) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint4 lds128(u32 addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}
__device__ __forceinline__ void sts32(u32 addr, u32 v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(addr), "r"(v)); }
__device__ __forceinline__ uint2 lds64d(u32 addr) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr));
    return v;
}
// transpose of an 8 x 8 16-bit tile held as an mma fragment (lane (g, t): row g, cols 2t, 2t + 1)
__device__ __forceinline__ u32 movt(u32 a) {
    u32 d; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a)); return d;
}
// decode K ring swizzle: swap-AB (DSW) reads 16-B chunk 4 h + t of key rows g, g + 8, so odd keys move by 4 chunks
#if DSW
#define KSW(key) (((key) & 1) << 2)
#else
#define KSW(key) ((key) & 1)
#endif
__device__ __forceinline__ void mma_fp8(float* d, const u32* a, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 pack_h2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e2h(u32 x16) {
    u32 r; u16 x = (u16)x16; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(x)); return r;
}
__device__ __forceinline__ u32 pack_e4(float a, float b, float c, float d) {
    u16 lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
    return (u32)lo | ((u32)hi << 16);
}
// VM (swap-AB): the CTA's warp merge on a tile of whole mma fragments. Head pair P = 4h + t (local heads 2P, 2P + 1)
// and dim pair dp = 4g + mt hold acc[h][mt] as is ((2dp, 2P), (2dp, 2P + 1), (2dp + 1, 2P), (2dp + 1, 2P + 1)) in
// 16-B chunk VCH(P, dp), so a lane stores its 8 fragments with 8 STS.128 and no register moves (the [32][33] float
// tile took 32 scalar STS, 2-way conflicted). The swizzle keeps the stores and the merge's LDS.128 conflict-free.
#define VMG (VM && DSW)
#define VCH(P, dp) ((P) * 32 + ((dp) ^ ((P) & 3) ^ (((dp) >> 3) & 1)))
// DKH1: one KV head per CTA (NHK = 1) instead of a pair; HCL = the query heads a CTA (and its cluster) attends for
#if DKH1
#define NHK 1
#else
#define NHK 2
#endif
#define HCL (8 * NHK)
#if CLUSTER
// DCS = CTAs per cluster: NSPLIT (a request's splits merge on chip into the gated output), or fewer with
// DHCL 1 (each cluster of DCS consecutive splits merges on chip into one partial; the combine takes NSPLIT / DCS)
#ifndef DCS
#define DCS NSPLIT
#endif
#ifndef DHCL
#define DHCL 0
#endif
#define CLDIMS __cluster_dims__(DCS, 1, 1)
// heads each CTA of a cluster finishes; with more CTAs than heads (DKH1, DCS 16), ranks HCL.. finish none
#define HPCD ((HCL / DCS) > 0 ? (HCL / DCS) : 1)
#else
#define CLDIMS
#endif
// thread-block clusters: the NSPLIT CTAs of one (request, KV pair) merge their partials through
// distributed shared memory, so one kernel writes the gated output (no second launch)
__device__ __forceinline__ void cluster_sync_all() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ u32 dsm_map(u32 addr, u32 rank) {
    u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ float dsm_f(u32 a) {
    float v; asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ float2 dsm_f2(u32 a) {
    float2 v; asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory"); return v;
}
// merge row `row` of the cluster's NSPLIT partial tiles (o at cbase + (row * 64 + d) * 4, m and l at
// moff / loff + row * 4); lane owns dims 2 lane, 2 lane + 1; gated RMSNorm; returns packed bf16x2
__device__ __forceinline__ u32 cluster_merge_row(u32 cbase, u32 moff, u32 loff, int row, int lane, u32 gw, float vs) {
    float mr[NSPLIT], lr[NSPLIT];
    float2 orr[NSPLIT];
#pragma unroll
    for (int r = 0; r < NSPLIT; ++r) {
        const u32 rb = dsm_map(cbase, (u32)r);
        mr[r] = dsm_f(rb + moff + row * 4);
        lr[r] = dsm_f(rb + loff + row * 4);
        orr[r] = dsm_f2(rb + (row * 64 + 2 * lane) * 4);
    }
    float M = NEG_INF;
#pragma unroll
    for (int r = 0; r < NSPLIT; ++r) M = fmaxf(M, mr[r]);
    float Lt = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int r = 0; r < NSPLIT; ++r) {
        const float wt = ex2(mr[r] - M);
        Lt += wt * lr[r]; o0 += wt * orr[r].x; o1 += wt * orr[r].y;
    }
    float a0 = o0 / Lt * vs, a1 = o1 / Lt * vs;
    float ss = a0 * a0 + a1 * a1;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rr = rsqrtf(ss / 64.0f + 1e-5f);
    const float g0 = bf2f(gw & 0xffff), g1 = bf2f(gw >> 16);
    const float y0 = a0 * rr / (1.0f + __expf(-g0)), y1 = a1 * rr / (1.0f + __expf(-g1));
    return (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
}
#if CLUSTER
// push merge (PUSH 1): each CTA st.async's head h's partial (o[64], m, l) straight into the inbox of the CTA that
// finishes h (plain stores when that is itself), and the inbox mbarrier counts the bytes and the local arrivals.
// No cluster barrier and no remote read on the critical path
// (the pull merge spent ~1.7 us of the B=1 sliding step in two cluster syncs and a DSMEM round trip, cc-attn-002).
#define IBS 72  // inbox row stride in floats: o[64], m, l, pad (288 B rows keep the v4 stores 16-B aligned)
__device__ __forceinline__ void st_async4(u32 a, float x, float y, float z, float w, u32 mb) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(mb) : "memory");
}
__device__ __forceinline__ void st_async2(u32 a, float x, float y, u32 mb) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                 :: "r"(a), "f"(x), "f"(y), "r"(mb) : "memory");
}
__device__ __forceinline__ void mbar_wait_cl0(u32 a) {
    asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
                 "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(a), "r"(0u) : "memory");
}
// st.async writes a remote CTA's shared memory only, so a CTA's partials for its own heads go in with plain stores
// and one release arrive per writing thread on its own inbox mbarrier
__device__ __forceinline__ void st_local4(u32 a, float x, float y, float z, float w) {
    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void st_local2(u32 a, float x, float y) {
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cta(u32 a) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.release.cta.shared::cta.b64 st, [%0];\n}\n" :: "r"(a) : "memory");
}
// merge head j of this CTA from the local inbox ([DCS sources][HPCD heads] rows); lane owns dims
// 2 lane, 2 lane + 1; s0, s1 = sigmoid(gate); gated RMSNorm; returns packed bf16x2
__device__ __forceinline__ u32 inbox_merge_row(const float* ib, int j, int lane, float s0, float s1, float vs) {
#if DTRIM
    // vs is 1 / v_scale here. m and l in one 8-B load per source; 1 / Lt and v_scale folded into the RMS eps, so no
    // IEEE divide sits on the chain: (o v / Lt) rsqrt(mean((o v / Lt)^2) + eps) = o rsqrt(mean(o^2) + eps (Lt / v)^2)
    float2 ml[DCS], orr[DCS];
#pragma unroll
    for (int r = 0; r < DCS; ++r) {
        const float* row = ib + (r * HPCD + j) * IBS;
        ml[r] = *reinterpret_cast<const float2*>(row + 64);
        orr[r] = *reinterpret_cast<const float2*>(row + 2 * lane);
    }
    float M = NEG_INF;
#pragma unroll
    for (int r = 0; r < DCS; ++r) M = fmaxf(M, ml[r].x);
    float Lt = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int r = 0; r < DCS; ++r) {
        const float wt = ex2(ml[r].x - M);
        Lt += wt * ml[r].y; o0 += wt * orr[r].x; o1 += wt * orr[r].y;
    }
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float lv = Lt * vs;
    const float rr = rsqrtf(ss / 64.0f + 1e-5f * lv * lv);
    const float y0 = o0 * rr * s0, y1 = o1 * rr * s1;
    return (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
#else
    float mr[DCS], lr[DCS];
    float2 orr[DCS];
#pragma unroll
    for (int r = 0; r < DCS; ++r) {
        const float* row = ib + (r * HPCD + j) * IBS;
        mr[r] = row[64];
        lr[r] = row[65];
        orr[r] = *reinterpret_cast<const float2*>(row + 2 * lane);
    }
    float M = NEG_INF;
#pragma unroll
    for (int r = 0; r < DCS; ++r) M = fmaxf(M, mr[r]);
    float Lt = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int r = 0; r < DCS; ++r) {
        const float wt = ex2(mr[r] - M);
        Lt += wt * lr[r]; o0 += wt * orr[r].x; o1 += wt * orr[r].y;
    }
    float a0 = o0 / Lt * vs, a1 = o1 / Lt * vs;
    float ss = a0 * a0 + a1 * a1;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rr = rsqrtf(ss / 64.0f + 1e-5f);
    const float y0 = a0 * rr * s0, y1 = a1 * rr * s1;
    return (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
#endif
}
// DHCL: the same merge of head j, kept as the cluster's partial (o unnormalized, m, l) for the split combine.
// A cluster with no keys for this request (every source m = -inf) gives m = -inf, l = 0, o = 0.
__device__ __forceinline__ void inbox_merge_part(const float* ib, int j, int lane, float& M, float& Lt, float& o0,
                                                 float& o1) {
    float mr[DCS], lr[DCS];
    float2 orr[DCS];
#pragma unroll
    for (int r = 0; r < DCS; ++r) {
        const float* row = ib + (r * HPCD + j) * IBS;
        mr[r] = row[64];
        lr[r] = row[65];
        orr[r] = *reinterpret_cast<const float2*>(row + 2 * lane);
    }
    M = NEG_INF;
#pragma unroll
    for (int r = 0; r < DCS; ++r) M = fmaxf(M, mr[r]);
    Lt = 0.f; o0 = 0.f; o1 = 0.f;
    if (M != NEG_INF) {
#pragma unroll
        for (int r = 0; r < DCS; ++r) {
            const float wt = ex2(mr[r] - M);
            Lt += wt * lr[r]; o0 += wt * orr[r].x; o1 += wt * orr[r].y;
        }
    }
}
#endif

__device__ __forceinline__ int row_of(const int* ptb, int p) {
#if PS == 0
    return __ldg(ptb + p);
#else
    return (__ldg(ptb + (p >> PS)) << PS) | (p & ((1 << PS) - 1));
#endif
}

#ifndef DORD
#define DORD 0
#endif
#if DORD
// 058: attn_decode's request slot y (blockIdx.y) -> a request by length rank (0 = longest, ties by index):
// slots 0..h-1 -> ranks 0..h-1, slots h..nb-1 -> ranks nb-1..h (nb <= 32), as attn_verify5's V5ORD 2. In the one-wave
// split grid an SM holds slot y's CTAs next to slot y + nb/2's, so a long request shares the SM with a short one.
// Every warp computes it from the step's lengths; *seq gets the chosen request's length from the same load.
__device__ __forceinline__ int d_order_b(const int* __restrict__ seq_lens, int y, int nb, int* seq) {
    const int lane = threadIdx.x & 31;
    const int len = lane < nb ? __ldg(seq_lens + lane) : -1;
    int rank = 0;
#pragma unroll 8
    for (int i = 0; i < nb; ++i) {
        const int li = __shfl_sync(0xffffffffu, len, i);
        rank += (li > len || (li == len && i < lane)) ? 1 : 0;
    }
    const int h = nb >> 1;
    const int want = y < h ? y : nb - 1 + h - y;
    const u32 m = __ballot_sync(0xffffffffu, lane < nb && rank == want);
    const int b = __ffs((int)m) - 1;
    *seq = __shfl_sync(0xffffffffu, len, b);
    return b;
}
#endif

extern "C" __global__ void CLDIMS __launch_bounds__(NT) attn_decode(
    const u16* __restrict__ qkv, u8* __restrict__ kc, u8* __restrict__ vc, const int* __restrict__ pt,
    const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int* __restrict__ counter, u16* __restrict__ out,
    int qkv_stride, int pt_stride, float score_c, float theta)
{
    extern __shared__ __align__(128) u8 smem[];
    __shared__ int s_last;
#if PDLT
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // let the combine grid get scheduled now
#endif
#if CLUSTER && PUSH
    // inbox for this CTA's heads, filled by every CTA of the cluster. Its mbarrier expects the remote rows' bytes
    // ((NSPLIT - 1) sources x 16 / NSPLIT heads x 264 B, each o[64] + m + l, by st.async) and one arrival from each
    // of the 8 threads per own head that store this CTA's own rows locally. Initialized here, published to the
    // cluster by a relaxed arrive whose wait sits just before the pushes, long after every CTA has arrived.
    __shared__ __align__(16) float s_inbox[16 * IBS];
    __shared__ __align__(8) unsigned long long s_mbar;
    if (threadIdx.x == 0) {
        const u32 mb = smem_u32(&s_mbar);
        // VMG: 16 threads (4 dims each) store each own head's row, not 8
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mb), "r"(1 + (VMG ? 16 : 8) * HPCD) : "memory");
        asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
                     :: "r"(mb), "r"((DCS - 1) * HPCD * 264) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
#if DORD
#if CLUSTER || FUSED
#error "DORD is written for the plain split grid with the separate combine"
#endif
    int seq;
    const int s = blockIdx.x, b = d_order_b(seq_lens, (int)blockIdx.y, (int)gridDim.y, &seq);
#else
    const int s = blockIdx.x, b = blockIdx.y;
#endif
#if DKH1
#if !(CLUSTER && PUSH && DSW) || DHCL
#error "DKH1 is the swap-AB cluster push path with one cluster per request"
#endif
    // grid z = KV heads: kp = the pair, hsel = the head within it; local head index 0 is KV head hsel
    const int kp = blockIdx.z >> 1, hsel = blockIdx.z & 1;
#define HG(h) (hsel)
#else
    const int kp = blockIdx.z;
#define HG(h) (h)
#endif
    const int qh0 = kp * 16 + (NHK == 1 ? 8 * HG(0) : 0);  // global query head of local head 0
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
#if !DORD
    const int seq = __ldg(seq_lens + b);
#endif
    const long long tok = (long long)b;  // q_len 1
    const u16* qrow = qkv + tok * qkv_stride;
#if DCLE
    // the step's cache row, loaded with seq (its address doesn't depend on seq), so the owner warp's store doesn't
    // wait one more cold DRAM round trip after the query prologue
    const long long loc_e = cache_loc[tok];
#endif
#if DPWE && ROPE
    const float inv_e = 1.0f / powf(theta, (float)(2 * lane) / 64.0f);  // independent of seq: runs under its load
#endif

    // ---- raw query loads first ----
    uint4 qraw[4];
#if DSW
    // lane (g, t) owns heads 8 h + g (h = 0, 1: one per KV head; DKH1: KV head hsel only), dims 16 t .. 16 t + 15
#pragma unroll
    for (int h = 0; h < NHK; ++h) {
        const uint4* src = reinterpret_cast<const uint4*>(qrow + (kp * 16 + 8 * HG(h) + g) * 64 + 16 * t);
        qraw[2 * h] = src[0];
        qraw[2 * h + 1] = src[1];
    }
#else
    // lane (g, t) owns head h = g + 8 (t >> 1), dims 32 (t & 1) .. +32
    const int qh = g + 8 * (t >> 1), qd0 = 32 * (t & 1);
    {
        const uint4* src = reinterpret_cast<const uint4*>(qrow + (kp * 16 + qh) * 64 + qd0);
#pragma unroll
        for (int k = 0; k < 4; ++k) qraw[k] = src[k];
    }
#endif
#if CLUSTER
    constexpr int HPC = HPCD;                              // heads this CTA finishes (if rk * HPC < HCL)
    constexpr int GPW = (HPC + NWARPS - 1) / NWARPS;
    const int rk = s & (DCS - 1);                          // rank in the cluster
    const bool fin = rk * HPC < HCL;
    u32 gq[GPW];
#pragma unroll
    for (int i = 0; i < GPW; ++i) {
        const int j = warp + i * NWARPS;
        gq[i] = (!DHCL && j < HPC && fin) ? *reinterpret_cast<const u32*>(qrow + (HQ + 2 * HKV) * 64 + (qh0 + rk * HPC + j) * 64 + 2 * lane) : 0u;
    }
#endif

    const int hi = seq + 1;
    int lo = 0;
#if WINDOW > 0
    lo = max(seq - (WINDOW - 1), 0);
#endif
    const int nblk = (hi - lo + BLK - 1) / BLK;
    const int bper = (nblk + NSPLIT - 1) / NSPLIT;
    const int b0 = s * bper;
    const int b1 = min(b0 + bper, nblk);
    const int c0 = lo + b0 * BLK;
    const int c1 = min(lo + b1 * BLK, hi);
    const int* ptb = pt + (long long)b * pt_stride;
#if SCALED
    score_c *= __ldg(ksc);
#endif
    const int nw = (b1 - b0 - warp > 0) ? (b1 - b0 - warp + NWARPS - 1) / NWARPS : 0;
    // the warp whose last block holds position seq writes the step's key/value and patches its ring
    const bool owner = (c1 > seq) && (seq >= c0) && (nw > 0) && (b0 + warp + (nw - 1) * NWARPS == nblk - 1);
    const int ne = lane >> 4, nd0 = 4 * (lane & 15);
    uint2 kraw = make_uint2(0u, 0u), vraw = make_uint2(0u, 0u);
    if (owner) {
        kraw = *reinterpret_cast<const uint2*>(qrow + (HQ + kp * 2 + ne) * 64 + nd0);
        vraw = *reinterpret_cast<const uint2*>(qrow + (HQ + HKV + kp * 2 + ne) * 64 + nd0);
    }

    u8* ring = smem + warp * (STAGES * STAGE_BYTES);
    const u32 ring_s = smem_u32(ring);
    const u8* kbase = kc + kp * 128;
    const u8* vbase = vc + kp * 128;

    auto load_idx = [&](int i) -> int {
        const int p = lo + (b0 + warp + i * NWARPS) * BLK + lane;
        return (i < nw && p < c1) ? row_of(ptb, p) : 0;
    };
    // part: 1 = the block's K rows, 2 = its V rows, 3 = both (interleaved per key)
    auto issue = [&](int i, int idx, int part) {
        const u32 kst = ring_s + (i % STAGES) * STAGE_BYTES;
        const u32 vst = kst + BLK * 128;
#if DKH1
        // only KV head hsel's 64 bytes of each row: logical chunks 4 hsel .. 4 hsel + 3, at their usual swizzled
        // places in the 128-byte ring row (the other half of the row is never read)
        const int q = 4 * hsel + (lane & 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = (lane >> 2) + 8 * j;
#else
        const int q = lane & 7;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = (lane >> 3) + 4 * j;
#endif
            const long long row = __shfl_sync(0xffffffffu, idx, key);
            if (part & 1) cp16(kst + key * 128 + ((q ^ KSW(key)) << 4), kbase + row * ROWB + q * 16);
            if (part & 2) cp16(vst + key * 128 + ((q ^ (key & 6)) << 4), vbase + row * ROWB + q * 16);
        }
    };
    // DKF (swap-AB): each block's K and V are separate cp.async groups, K first, so QK and the softmax run while
    // the block's V is still landing (a lone SM's gathers land in issue order: its second 8 KB ~0.4 us after the
    // first). Group order K0 V0 K1 V1 ..., so block i's K is complete at wait_group 2 STAGES - 1, its V at
    // 2 STAGES - 2.
#if DKF && !DSW
#error "DKF is the swap-AB decode path"
#endif
    auto issue_block = [&](int i, int idx, bool on) {
#if DKF
        if (on) issue(i, idx, 1);
        cp_commit();
        if (on) issue(i, idx, 2);
        cp_commit();
#else
        if (on) issue(i, idx, 3);
        cp_commit();
#endif
    };

    // ---- start the gathers before any math ----
    int idx_pro[STAGES - 1];
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) idx_pro[i] = load_idx(i);
    int idxq[PF];
#pragma unroll
    for (int d = 0; d < PF; ++d) idxq[d] = load_idx(STAGES - 1 + d);
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) issue_block(i, idx_pro[i], i < nw);

    // ---- RoPE table: lane l holds pair l's cos/sin at position seq ----
#if ROPE
    float rc, rsn;
    {
#if DPWE
        const float inv = inv_e;
#else
        const float inv = 1.0f / powf(theta, (float)(2 * lane) / 64.0f);
#endif
        sincosf((float)seq * inv, &rsn, &rc);
    }
#endif

    // ---- queries: norm, RoPE, E4M3 fragments ----
#if DSW
    // Q^T as the B operand of S^T = K Q^T (m16n8k32, n = the 8 heads of one KV head). The k order is permuted the
    // same way in K's A fragments: k-step c, k 4t..4t+3 <-> dims 16t + 8c + 0..3, k 4t+16..4t+19 <-> 16t + 8c + 4..7,
    // so qb[h][w] holds dims 16t + 4w .. 16t + 4w + 3 of head 8 h + g and every K fragment is one lds128.
    u32 qb[NHK][4];
#pragma unroll
    for (int h = 0; h < NHK; ++h) {
        float x[16];
        const u32 ws[8] = {qraw[2 * h].x, qraw[2 * h].y, qraw[2 * h].z, qraw[2 * h].w,
                           qraw[2 * h + 1].x, qraw[2 * h + 1].y, qraw[2 * h + 1].z, qraw[2 * h + 1].w};
#pragma unroll
        for (int u = 0; u < 8; ++u) { x[2 * u] = bf2f(ws[u] & 0xffff); x[2 * u + 1] = bf2f(ws[u] >> 16); }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float r = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 16; ++k) x[k] *= r;
#if ROPE
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float cs = __shfl_sync(0xffffffffu, rc, 8 * t + k);
            const float sn = __shfl_sync(0xffffffffu, rsn, 8 * t + k);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
#pragma unroll
        for (int w = 0; w < 4; ++w) qb[h][w] = pack_e4(x[4 * w], x[4 * w + 1], x[4 * w + 2], x[4 * w + 3]);
    }
#else
    u32 qa[4][4];
    {
        float x[32];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const u32 ws[4] = {qraw[k].x, qraw[k].y, qraw[k].z, qraw[k].w};
#pragma unroll
            for (int u = 0; u < 4; ++u) { x[8 * k + 2 * u] = bf2f(ws[u] & 0xffff); x[8 * k + 2 * u + 1] = bf2f(ws[u] >> 16); }
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 32; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        const float r = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 32; ++k) x[k] *= r;
#if ROPE
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float cs = __shfl_sync(0xffffffffu, rc, qd0 / 2 + k);
            const float sn = __shfl_sync(0xffffffffu, rsn, qd0 / 2 + k);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
        const bool first = t < 2;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const u32 lo4 = pack_e4(x[8 * c], x[8 * c + 1], x[8 * c + 2], x[8 * c + 3]);
            const u32 hi4 = pack_e4(x[8 * c + 4], x[8 * c + 5], x[8 * c + 6], x[8 * c + 7]);
            qa[c][0] = first ? lo4 : 0u;
            qa[c][1] = first ? 0u : lo4;
            qa[c][2] = first ? hi4 : 0u;
            qa[c][3] = first ? 0u : hi4;
        }
    }
#endif

    // ---- the step's own key and value (owner warp): norm, RoPE, E4M3, store ----
    u32 k8 = 0, v8 = 0;
    {
        float x[4] = {bf2f(kraw.x & 0xffff), bf2f(kraw.x >> 16), bf2f(kraw.y & 0xffff), bf2f(kraw.y >> 16)};
        float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float r = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 4; ++k) x[k] *= r;
#if ROPE
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float cs = __shfl_sync(0xffffffffu, rc, nd0 / 2 + k);
            const float sn = __shfl_sync(0xffffffffu, rsn, nd0 / 2 + k);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
        float v[4] = {bf2f(vraw.x & 0xffff), bf2f(vraw.x >> 16), bf2f(vraw.y & 0xffff), bf2f(vraw.y >> 16)};
#if SCALED
        const float ks = __ldg(ksc), vs = __ldg(vsc);
#pragma unroll
        for (int k = 0; k < 4; ++k) { x[k] = x[k] / ks; v[k] = v[k] / vs; }
#endif
        k8 = pack_e4(x[0], x[1], x[2], x[3]);
        v8 = pack_e4(v[0], v[1], v[2], v[3]);
#if DKH1
        if (owner && ne == hsel) {  // each KV head's cluster stores its own head's half of the row
#else
        if (owner) {
#endif
#if DCLE
            const long long loc = loc_e;
#else
            const long long loc = cache_loc[tok];
#endif
            *reinterpret_cast<u32*>(kc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = k8;
            *reinterpret_cast<u32*>(vc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = v8;
        }
    }

#define OSZ 1056
#if DSW
    // swap-AB. Per KV head h: S^T = K Q^T (M = 16 keys, N = its 8 heads, 2 FP8 k-steps of 32 dims) and
    // O^T = V^T P^T (M = 16 dims, N = 8 heads, K = 16 keys). Rows of PV m-tile mt are dims 8g + 2mt (row g) and
    // 8g + 2mt + 1 (row g + 8), so lane (g, t) gathers 8 contiguous V bytes per key. P^T's D fragment becomes
    // PV's B fragment by one movmatrix.trans per 8 x 8 tile. Per 32-key block: 8 QK + 16 PV mma (DSW 0: 16 + 32,
    // half of them on zero-padded k or unused rows) + 8 movmatrix; 32 accumulators (DSW 0: 64).
    float mm[NHK][2], ll[NHK][2];
    float acc[NHK][4][4];
#if BONL
    float lac[NHK][4];  // D of P^T against the ones tile: c0 / c1 = l of heads 8h + 2t / + 1, c2 = c3 = 0
#endif
#pragma unroll
    for (int h = 0; h < NHK; ++h) {
        mm[h][0] = mm[h][1] = NEG_INF; ll[h][0] = ll[h][1] = 0.f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) acc[h][mt][0] = acc[h][mt][1] = acc[h][mt][2] = acc[h][mt][3] = 0.f;
#if BONL
        lac[h][0] = lac[h][1] = lac[h][2] = lac[h][3] = 0.f;
#endif
    }
    for (int i = 0; i < nw; ++i) {
        const int ii = i + STAGES - 1;
        issue_block(ii, idxq[0], ii < nw);
#pragma unroll
        for (int d = 0; d < PF - 1; ++d) idxq[d] = idxq[d + 1];
        idxq[PF - 1] = load_idx(ii + PF);
#if DKF
        cp_wait<2 * STAGES - 1>();  // block i's K has landed
#else
        cp_wait<STAGES - 1>();
#endif
        __syncwarp();

        const u32 kst = ring_s + (i % STAGES) * STAGE_BYTES;
        const u32 vst = kst + BLK * 128;
        const int pos0 = lo + (b0 + warp + i * NWARPS) * BLK;
        const bool partial = pos0 + BLK > c1;
        const bool patch = owner && i == nw - 1;
        const int pks = seq - pos0, pq16 = 4 * ne + (nd0 >> 4), pwithin = nd0 & 15;
        if (patch) {
            // the stale cache row was copied before the step's row was stored: patch the ring
            sts32(kst + pks * 128 + ((pq16 ^ KSW(pks)) << 4) + pwithin, k8);
#if !DKF
            sts32(vst + pks * 128 + ((pq16 ^ (pks & 6)) << 4) + pwithin, v8);
#endif
            __syncwarp();
        }

        // S^T: st[h][mt] = keys 16 mt + g (c0, c1), + 8 (c2, c3) x heads 8 h + 2t (c0, c2), + 1 (c1, c3)
        float st[NHK][2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int ka = 16 * mt + g, kb8 = ka + 8;
#pragma unroll
            for (int h = 0; h < NHK; ++h) {
                const uint4 kA = lds128(kst + ka * 128 + (((4 * HG(h) + t) ^ KSW(ka)) << 4));
                const uint4 kB = lds128(kst + kb8 * 128 + (((4 * HG(h) + t) ^ KSW(kb8)) << 4));
                st[h][mt][0] = st[h][mt][1] = st[h][mt][2] = st[h][mt][3] = 0.f;
                const u32 fa0[4] = {kA.x, kB.x, kA.y, kB.y};  // k-step 0: dims 16t + 0..7 of keys ka, kb8
                mma_fp8(st[h][mt], fa0, qb[h][0], qb[h][1]);
                const u32 fa1[4] = {kA.z, kB.z, kA.w, kB.w};  // k-step 1: dims 16t + 8..15
                mma_fp8(st[h][mt], fa1, qb[h][2], qb[h][3]);
            }
        }
        // V^T A fragments in FP16 (exact). Without DKF they are converted before the softmax: they don't depend on
        // the scores, so ptxas can interleave them with the QK -> max -> ex2 latency chain (009). With DKF the
        // block's V may still be in flight here, so they are converted after its wait, below. vh[h][ks][mt][r]
        u32 vh[NHK][2][4][4];
        auto convert_v = [&]() {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ka = 16 * ks + 2 * t;  // keys ka, ka + 1, ka + 8, ka + 9 share the swizzle (ka & 6) = 2t
#pragma unroll
                for (int h = 0; h < NHK; ++h) {
                    const u32 off = (((4 * HG(h) + (g >> 1)) ^ (2 * t)) << 4) + ((g & 1) << 3);
                    const uint2 vA = lds64d(vst + ka * 128 + off);
                    const uint2 vB = lds64d(vst + (ka + 1) * 128 + off);
                    const uint2 vC = lds64d(vst + (ka + 8) * 128 + off);
                    const uint2 vD = lds64d(vst + (ka + 9) * 128 + off);
                    const u32 wa[2] = {vA.x, vA.y}, wb[2] = {vB.x, vB.y}, wc[2] = {vC.x, vC.y}, wd[2] = {vD.x, vD.y};
#pragma unroll
                    for (int w = 0; w < 2; ++w) {  // dims 8g + 4w .. + 3 -> m-tiles 2w (dims +0, +1), 2w + 1 (+2, +3)
                        const u32 ab01 = __byte_perm(wa[w], wb[w], 0x5140), ab23 = __byte_perm(wa[w], wb[w], 0x7362);
                        const u32 cd01 = __byte_perm(wc[w], wd[w], 0x5140), cd23 = __byte_perm(wc[w], wd[w], 0x7362);
                        vh[h][ks][2 * w][0] = e2h(ab01); vh[h][ks][2 * w][1] = e2h(ab01 >> 16);
                        vh[h][ks][2 * w][2] = e2h(cd01); vh[h][ks][2 * w][3] = e2h(cd01 >> 16);
                        vh[h][ks][2 * w + 1][0] = e2h(ab23); vh[h][ks][2 * w + 1][1] = e2h(ab23 >> 16);
                        vh[h][ks][2 * w + 1][2] = e2h(cd23); vh[h][ks][2 * w + 1][3] = e2h(cd23 >> 16);
                    }
                }
            }
        };
#if !DKF
        convert_v();
#elif DKF == 2
        cp_wait<2 * STAGES - 2>();  // block i's V has landed; converted here, so it still overlaps the softmax
        __syncwarp();
        if (patch) {
            sts32(vst + pks * 128 + ((pq16 ^ (pks & 6)) << 4) + pwithin, v8);
            __syncwarp();
        }
        convert_v();
#endif
        float mx[NHK][2];
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
            mx[h][0] = mx[h][1] = NEG_INF;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float a = BSCF ? st[h][mt][c] : st[h][mt][c] * score_c;
                    if (partial && pos0 + 16 * mt + g + 8 * (c >> 1) >= c1) a = NEG_INF;
                    st[h][mt][c] = a;
                    mx[h][c & 1] = fmaxf(mx[h][c & 1], a);
                }
            }
        }
        float al[NHK][2], mu[NHK][2];
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float x = mx[h][e];
                x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 4));
                x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 8));
                x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 16));
                if (BSCF) x *= score_c;
#if BLZY
                // a head with no keys yet has mm = -inf, so its first finite block max always moves it (al = 0)
                const bool up = x > mm[h][e] + BLZY_T;
                const float mn = up ? x : mm[h][e];
                mu[h][e] = (mn == NEG_INF) ? 0.f : mn;
                al[h][e] = up ? ex2(mm[h][e] - mn) : 1.0f;
#else
                const float mn = fmaxf(mm[h][e], x);
                mu[h][e] = (mn == NEG_INF) ? 0.f : mn;
                al[h][e] = ex2(mm[h][e] - mu[h][e]);
#endif
                mm[h][e] = mn;
            }
        }
        float ps[NHK][2];
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
            ps[h][0] = ps[h][1] = 0.f;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    st[h][mt][c] = ex2(BSCF ? fmaf(st[h][mt][c], score_c, -mu[h][c & 1]) : st[h][mt][c] - mu[h][c & 1]);
                    if (!BONL) ps[h][c & 1] += st[h][mt][c];
                }
            }
        }
#if !BONL
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
            ll[h][0] = ll[h][0] * al[h][0] + ps[h][0];
            ll[h][1] = ll[h][1] * al[h][1] + ps[h][1];
        }
#endif
        if (!DTRIM || i > 0) {  // DTRIM: block 0's acc is still all zeros (and its al is 0), so it skips the rescale
            bool resc = false;
#pragma unroll
            for (int h = 0; h < NHK; ++h) resc |= (al[h][0] != 1.0f) | (al[h][1] != 1.0f);
            if (__any_sync(0xffffffffu, resc)) {
#pragma unroll
                for (int h = 0; h < NHK; ++h) {
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        acc[h][mt][0] *= al[h][0]; acc[h][mt][1] *= al[h][1];
                        acc[h][mt][2] *= al[h][0]; acc[h][mt][3] *= al[h][1];
                    }
#if BONL
                    lac[h][0] *= al[h][0]; lac[h][1] *= al[h][1];
#endif
                }
            }
        }
#if DKF == 1
        cp_wait<2 * STAGES - 2>();  // block i's V has landed
        __syncwarp();
        if (patch) {
            sts32(vst + pks * 128 + ((pq16 ^ (pks & 6)) << 4) + pwithin, v8);
            __syncwarp();
        }
        convert_v();
#endif
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const u32 pb0 = movt(pack_h2(st[h][ks][0], st[h][ks][1]));  // P[head g][keys 16ks + 2t, +1]
                const u32 pb1 = movt(pack_h2(st[h][ks][2], st[h][ks][3]));  // P[head g][keys 16ks + 8 + 2t, +1]
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
                    mma_f16(acc[h][mt], vh[h][ks][mt][0], vh[h][ks][mt][1], vh[h][ks][mt][2], vh[h][ks][mt][3], pb0, pb1);
#if BONL
                mma_f16(lac[h], ONE_H2, 0u, ONE_H2, 0u, pb0, pb1);
#endif
            }
        }
        __syncwarp();
    }
    cp_wait<0>();

    // ---- merge the warps: lane (g, t) holds heads 8 h + 2t + e, dims 8g .. 8g + 7 ----
#pragma unroll
    for (int h = 0; h < NHK; ++h) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#if BONL
            ll[h][e] = lac[h][e];
#else
            float x = ll[h][e];
            x += __shfl_xor_sync(0xffffffffu, x, 4);
            x += __shfl_xor_sync(0xffffffffu, x, 8);
            x += __shfl_xor_sync(0xffffffffu, x, 16);
            ll[h][e] = x;
#endif
        }
    }
    __syncwarp();
    {
#if VMG
        float* os = reinterpret_cast<float*>(ring);           // [8 head pairs][32 dim pairs] chunks of 4 floats
        float* ms = os + OSZ;                                  // [16]
        float* ls = ms + 16;                                   // [16]
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
            const int P = 4 * h + t;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
                *reinterpret_cast<float4*>(os + 4 * VCH(P, 4 * g + mt)) =
                    make_float4(acc[h][mt][0], acc[h][mt][1], acc[h][mt][2], acc[h][mt][3]);
            if (g == 0) {
#if DTRIM  // m and l of head pair P side by side: the merge reads them with one LDS.128 per source warp
                *reinterpret_cast<float4*>(ms + 4 * P) = make_float4(mm[h][0], mm[h][1], ll[h][0], ll[h][1]);
#else
                *reinterpret_cast<float2*>(ms + 2 * P) = make_float2(mm[h][0], mm[h][1]);
                *reinterpret_cast<float2*>(ls + 2 * P) = make_float2(ll[h][0], ll[h][1]);
#endif
            }
        }
#else
        float* os = reinterpret_cast<float*>(ring);           // [32 segments][33]
        float* ms = os + OSZ;                                  // [16]
        float* ls = ms + 16;                                   // [16]
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int hh = 8 * h + 2 * t + e;  // local head (DKH1: 0..7)
                const int sb = (2 * hh + (g >> 2)) * 33 + 8 * (g & 3);
#pragma unroll
                for (int j = 0; j < 8; ++j) os[sb + j] = acc[h][j >> 1][2 * (j & 1) + e];
                if (g == 0) { ms[hh] = mm[h][e]; ls[hh] = ll[h][e]; }
            }
        }
#endif
    }
#else
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }

    for (int i = 0; i < nw; ++i) {
        const int ii = i + STAGES - 1;
        issue_block(ii, idxq[0], ii < nw);
#pragma unroll
        for (int d = 0; d < PF - 1; ++d) idxq[d] = idxq[d + 1];
        idxq[PF - 1] = load_idx(ii + PF);
        cp_wait<STAGES - 1>();
        __syncwarp();

        const u32 kst = ring_s + (i % STAGES) * STAGE_BYTES;
        const u32 vst = kst + BLK * 128;
        const int pos0 = lo + (b0 + warp + i * NWARPS) * BLK;
        const bool partial = pos0 + BLK > c1;
        if (owner && i == nw - 1) {
            // the stale cache row was copied before the step's row was stored: patch the ring
            const int ks = seq - pos0;
            const int q16 = 4 * ne + (nd0 >> 4), within = nd0 & 15;
            sts32(kst + ks * 128 + ((q16 ^ (ks & 1)) << 4) + within, k8);
            sts32(vst + ks * 128 + ((q16 ^ (ks & 6)) << 4) + within, v8);
            __syncwarp();
        }

        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = 8 * j + g;
            const uint4 k0 = lds128(kst + key * 128 + (((2 * t) ^ (g & 1)) << 4));
            const uint4 k1 = lds128(kst + key * 128 + (((2 * t + 1) ^ (g & 1)) << 4));
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            mma_fp8(sc[j], qa[0], k0.x, k0.y);
            mma_fp8(sc[j], qa[1], k0.z, k0.w);
            mma_fp8(sc[j], qa[2], k1.x, k1.y);
            mma_fp8(sc[j], qa[3], k1.z, k1.w);
        }
        float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float a = sc[j][e] * score_c, c = sc[j][2 + e] * score_c;
                if (partial && pos0 + 8 * j + 2 * t + e >= c1) { a = NEG_INF; c = NEG_INF; }
                sc[j][e] = a; sc[j][2 + e] = c;
                mx0 = fmaxf(mx0, a); mx1 = fmaxf(mx1, c);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float mu0 = (mn0 == NEG_INF) ? 0.f : mn0, mu1 = (mn1 == NEG_INF) ? 0.f : mn1;
        const float al0 = ex2(m0 - mu0), al1 = ex2(m1 - mu1);
        m0 = mn0; m1 = mn1;
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sc[j][e] = ex2(sc[j][e] - mu0); ps0 += sc[j][e];
                sc[j][2 + e] = ex2(sc[j][2 + e] - mu1); ps1 += sc[j][2 + e];
            }
        }
        l0 = l0 * al0 + ps0;
        l1 = l1 * al1 + ps1;
        const float alo = (t < 2) ? al0 : al1;
        if (__any_sync(0xffffffffu, alo != 1.0f)) {
#pragma unroll
            for (int i2 = 0; i2 < 16; ++i2) {
                acc[i2][0] *= al0; acc[i2][1] *= al0; acc[i2][2] *= al1; acc[i2][3] *= al1;
            }
        }
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const u32 a0 = pack_h2(sc[2 * s2][0], sc[2 * s2][1]);
            const u32 a1 = pack_h2(sc[2 * s2][2], sc[2 * s2][3]);
            const u32 a2 = pack_h2(sc[2 * s2 + 1][0], sc[2 * s2 + 1][1]);
            const u32 a3 = pack_h2(sc[2 * s2 + 1][2], sc[2 * s2 + 1][3]);
            const int ka = 16 * s2 + 2 * t;
            const u32 off = ((g ^ (2 * t)) << 4);
            const uint4 vA = lds128(vst + ka * 128 + off);
            const uint4 vB = lds128(vst + (ka + 1) * 128 + off);
            const uint4 vC = lds128(vst + (ka + 8) * 128 + off);
            const uint4 vD = lds128(vst + (ka + 9) * 128 + off);
            const u32 wa[4] = {vA.x, vA.y, vA.z, vA.w}, wb[4] = {vB.x, vB.y, vB.z, vB.w};
            const u32 wc[4] = {vC.x, vC.y, vC.z, vC.w}, wd[4] = {vD.x, vD.y, vD.z, vD.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const u32 ab01 = __byte_perm(wa[w], wb[w], 0x5140), ab23 = __byte_perm(wa[w], wb[w], 0x7362);
                const u32 cd01 = __byte_perm(wc[w], wd[w], 0x5140), cd23 = __byte_perm(wc[w], wd[w], 0x7362);
                mma_f16(acc[4 * w + 0], a0, a1, a2, a3, e2h(ab01), e2h(cd01));
                mma_f16(acc[4 * w + 1], a0, a1, a2, a3, e2h(ab01 >> 16), e2h(cd01 >> 16));
                mma_f16(acc[4 * w + 2], a0, a1, a2, a3, e2h(ab23), e2h(cd23));
                mma_f16(acc[4 * w + 3], a0, a1, a2, a3, e2h(ab23 >> 16), e2h(cd23 >> 16));
            }
        }
        __syncwarp();
    }
    cp_wait<0>();

    // ---- merge the warps ----
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    __syncwarp();
    // Each lane's 32 floats (head qh, dims qd0 .. qd0 + 31) go to one 33-float segment, so the 32 lanes store to
    // 32 different banks (an unpadded [16][64] tile put every lane on bank 0: 32-way conflicts on 32 stores).
    float* os = reinterpret_cast<float*>(ring);           // [32 segments][33]
    float* ms = os + OSZ;                                  // [16]
    float* ls = ms + 16;                                   // [16]
    {
        const bool lo2 = t < 2;  // a select, not acc[i][runtime index]: keeps acc out of local memory
        const int sg0 = (2 * qh + (qd0 >> 5)) * 33;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            os[sg0 + i] = lo2 ? acc[i][0] : acc[i][2];
            os[sg0 + 16 + i] = lo2 ? acc[i][1] : acc[i][3];
        }
        if (t == 0) { ms[g] = m0; ls[g] = l0; }
        if (t == 2) { ms[g + 8] = m1; ls[g + 8] = l1; }
    }
#endif
    __syncthreads();
    const long long pbase = (long long)(b * KP + kp) * NSPLIT;
    const long long base = (pbase + s) * 16;
#if CLUSTER && PUSH
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every CTA's inbox mbarrier is initialized
#endif
#if VMG
    // one thread per (head pair, 4 dims): two LDS.128 per warp give dims d0 .. d0 + 3 of heads h and h + 1
    for (int e = tid; e < 8 * HCL; e += NT) {
        const int P = e >> 4, h = 2 * P, d0 = 4 * (e & 15);
        const int ca = 4 * VCH(P, 2 * (e & 15)), cb = 4 * VCH(P, 2 * (e & 15) + 1);
#if DTRIM
        float4 mw[NWARPS];  // (m, m, l, l) of heads h, h + 1
#else
        float2 mw[NWARPS];
#endif
        float M0 = NEG_INF, M1 = NEG_INF;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
#if DTRIM
            mw[w] = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(smem + w * (STAGES * STAGE_BYTES)) + OSZ + 2 * h);
#else
            mw[w] = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(smem + w * (STAGES * STAGE_BYTES)) + OSZ + h);
#endif
            M0 = fmaxf(M0, mw[w].x);
            M1 = fmaxf(M1, mw[w].y);
        }
        float o[8], L0 = 0.f, L1 = 0.f;  // o[0..3]: head h, o[4..7]: head h + 1
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = 0.f;
        if (M0 != NEG_INF) {  // a warp with blocks has a finite max for every head of its KV head
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const float* osw = reinterpret_cast<const float*>(smem + w * (STAGES * STAGE_BYTES));
                const float w0 = ex2(mw[w].x - M0), w1 = ex2(mw[w].y - M1);
#if DTRIM
                const float2 lw = make_float2(mw[w].z, mw[w].w);
#else
                const float2 lw = *reinterpret_cast<const float2*>(osw + OSZ + 16 + h);
#endif
                L0 += w0 * lw.x; L1 += w1 * lw.y;
                const float4 xa = *reinterpret_cast<const float4*>(osw + ca);  // dims d0, d0 + 1
                const float4 xb = *reinterpret_cast<const float4*>(osw + cb);  // dims d0 + 2, d0 + 3
                o[0] += w0 * xa.x; o[4] += w1 * xa.y; o[1] += w0 * xa.z; o[5] += w1 * xa.w;
                o[2] += w0 * xb.x; o[6] += w1 * xb.y; o[3] += w0 * xb.z; o[7] += w1 * xb.w;
            }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int hd = h + u;
            const float Mh = u ? M1 : M0, Lh = u ? L1 : L0;
            const float a0 = o[4 * u], a1 = o[4 * u + 1], a2 = o[4 * u + 2], a3 = o[4 * u + 3];
#if CLUSTER && PUSH
            const u32 dst = (u32)(hd / HPC);
            const u32 la = smem_u32(s_inbox + (rk * HPC + hd % HPC) * IBS + d0);
            if (dst == (u32)rk) {  // own head: local stores, then this thread's arrival (16 per own head)
                st_local4(la, a0, a1, a2, a3);
                if (d0 == 0) st_local2(la + 256, Mh, Lh);
                mbar_arrive_cta(smem_u32(&s_mbar));
            } else {
                const u32 ra = dsm_map(la, dst);
                const u32 rm = dsm_map(smem_u32(&s_mbar), dst);
                st_async4(ra, a0, a1, a2, a3, rm);
                if (d0 == 0) st_async2(ra + 256, Mh, Lh, rm);
            }
#elif CLUSTER
            float* cO = reinterpret_cast<float*>(smem + 8192);  // warp 0's ring, past its tile and ms/ls
            *reinterpret_cast<float4*>(cO + hd * 64 + d0) = make_float4(a0, a1, a2, a3);
            if (d0 == 0) { cO[16 * 64 + hd] = Mh; cO[16 * 64 + 16 + hd] = Lh; }
#else
            *reinterpret_cast<float4*>(part_o + (base + hd) * 64 + d0) = make_float4(a0, a1, a2, a3);
            if (d0 == 0) { part_m[base + hd] = Mh; part_l[base + hd] = Lh; }
#endif
        }
    }
#else
    // one thread per (head, 8 dims): the head's max, weights and sum once (the per-element loop redid them for
    // each of the 1024 elements: 0.9-1.6 us of every decode CTA's critical path, probe cc-attn-002)
    for (int e = tid; e < 8 * HCL; e += NT) {
        const int h = e >> 3, d0 = (e & 7) * 8;
        const int so = (2 * h + (d0 >> 5)) * 33 + (d0 & 31);
        float mw[NWARPS], M = NEG_INF;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            mw[w] = reinterpret_cast<const float*>(smem + w * (STAGES * STAGE_BYTES))[OSZ + h];
            M = fmaxf(M, mw[w]);
        }
        float o[8], Lt = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = 0.f;
        if (M != NEG_INF) {
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const float* osw = reinterpret_cast<const float*>(smem + w * (STAGES * STAGE_BYTES));
                const float wt = ex2(mw[w] - M);
                Lt += wt * osw[OSZ + 16 + h];
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j] += wt * osw[so + j];
            }
        }
#if CLUSTER && PUSH
        {
            // head h belongs to rank h / HPC; this CTA's row there is (source rk, head h % HPC)
            const u32 dst = (u32)(h / HPC);
            const u32 la = smem_u32(s_inbox + (rk * HPC + h % HPC) * IBS + d0);
            if (dst == (u32)rk) {  // own head: local stores, then this thread's arrival (8 per own head)
                st_local4(la, o[0], o[1], o[2], o[3]);
                st_local4(la + 16, o[4], o[5], o[6], o[7]);
                if (d0 == 0) st_local2(la + 256, M, Lt);
                mbar_arrive_cta(smem_u32(&s_mbar));
            } else {
                const u32 ra = dsm_map(la, dst);
                const u32 rm = dsm_map(smem_u32(&s_mbar), dst);
                st_async4(ra, o[0], o[1], o[2], o[3], rm);
                st_async4(ra + 16, o[4], o[5], o[6], o[7], rm);
                if (d0 == 0) st_async2(ra + 256, M, Lt, rm);
            }
        }
#elif CLUSTER
        float* cO = reinterpret_cast<float*>(smem + 8192);  // warp 0's ring, past its os/ms/ls
        *reinterpret_cast<float4*>(cO + h * 64 + d0) = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(cO + h * 64 + d0 + 4) = make_float4(o[4], o[5], o[6], o[7]);
        if (d0 == 0) { cO[16 * 64 + h] = M; cO[16 * 64 + 16 + h] = Lt; }
#else
        float4* po = reinterpret_cast<float4*>(part_o + (base + h) * 64 + d0);
        po[0] = make_float4(o[0], o[1], o[2], o[3]);
        po[1] = make_float4(o[4], o[5], o[6], o[7]);
        if (d0 == 0) { part_m[base + h] = M; part_l[base + h] = Lt; }
#endif
    }
#endif  // VMG
#if CLUSTER && PUSH
    {
#if SCALED
        const float vs = __ldg(vsc);
#else
        const float vs = 1.0f;
#endif
        const float vsa = DTRIM ? 1.0f / vs : vs;  // inbox_merge_row's v_scale argument (DTRIM takes its inverse)
        // only warps with a head to finish wait; the CTA stays resident (its inbox valid) until they are done,
        // and every push into it has landed by then, so no closing cluster barrier is needed
        if (warp < HPC && fin) {  // DKH1 at DCS 16: ranks 8.. own no head; nothing is pushed to them
#if DHCL
            (void)vs;
            mbar_wait_cl0(smem_u32(&s_mbar));
            const long long cb = ((long long)(b * KP + kp) * (NSPLIT / DCS) + s / DCS) * 16;
#pragma unroll
            for (int i = 0; i < GPW; ++i) {
                const int j = warp + i * NWARPS;
                if (j < HPC) {
                    const int h = rk * HPC + j;
                    float M, Lt, o0, o1;
                    inbox_merge_part(s_inbox, j, lane, M, Lt, o0, o1);
                    reinterpret_cast<float2*>(part_o + (cb + h) * 64)[lane] = make_float2(o0, o1);
                    if (lane == 0) { part_m[cb + h] = M; part_l[cb + h] = Lt; }
                }
            }
#else
            float sg[GPW][2];
#pragma unroll
            for (int i = 0; i < GPW; ++i) {  // the gate is an input: its sigmoid goes before the wait
                sg[i][0] = 1.0f / (1.0f + __expf(-bf2f(gq[i] & 0xffff)));
                sg[i][1] = 1.0f / (1.0f + __expf(-bf2f(gq[i] >> 16)));
            }
            mbar_wait_cl0(smem_u32(&s_mbar));
#pragma unroll
            for (int i = 0; i < GPW; ++i) {
                const int j = warp + i * NWARPS;
                if (j < HPC) {
                    const int h = rk * HPC + j;
                    const u32 y = inbox_merge_row(s_inbox, j, lane, sg[i][0], sg[i][1], vsa);
                    *reinterpret_cast<u32*>(out + tok * (HQ * 64) + (qh0 + h) * 64 + 2 * lane) = y;
                }
            }
#endif
        }
    }
#elif CLUSTER
    cluster_sync_all();
    {
        const u32 cbase = smem_u32(smem + 8192);
#if SCALED
        const float vs = __ldg(vsc);
#else
        const float vs = 1.0f;
#endif
#pragma unroll
        for (int i = 0; i < GPW; ++i) {
            const int j = warp + i * NWARPS;
            if (j < HPC) {
                const int h = s * HPC + j;
                const u32 y = cluster_merge_row(cbase, 16 * 64 * 4, (16 * 64 + 16) * 4, h, lane, gq[i], vs);
                *reinterpret_cast<u32*>(out + tok * (HQ * 64) + (kp * 16 + h) * 64 + 2 * lane) = y;
            }
        }
    }
    cluster_sync_all();  // keep this CTA's tile alive until every CTA of the cluster has read it
#endif
#if FUSED
    // ---- the last split of this (request, KV pair) to finish merges all splits ----
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int prev = atomicAdd(counter + b * KP + kp, 1);
        s_last = (prev == NSPLIT - 1);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    // warp w handles heads w, w + NWARPS, ...; lane owns dims 2 lane, 2 lane + 1
    for (int h = warp; h < 16; h += NWARPS) {
        float M = NEG_INF;
        for (int sp = 0; sp < NSPLIT; ++sp) M = fmaxf(M, __ldcg(part_m + (pbase + sp) * 16 + h));
        float Lt = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll 4
        for (int sp = 0; sp < NSPLIT; ++sp) {
            const long long r = (pbase + sp) * 16 + h;
            const float wt = ex2(__ldcg(part_m + r) - M);
            Lt += wt * __ldcg(part_l + r);
            const float2 o = __ldcg(reinterpret_cast<const float2*>(part_o + r * 64) + lane);
            o0 += wt * o.x; o1 += wt * o.y;
        }
        float a0 = o0 / Lt, a1 = o1 / Lt;
#if SCALED
        a0 *= __ldg(vsc); a1 *= __ldg(vsc);
#endif
        float ss = a0 * a0 + a1 * a1;
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
        const float r = rsqrtf(ss / 64.0f + 1e-5f);
        const int col = (kp * 16 + h) * 64 + 2 * lane;
        const u32 gw = *reinterpret_cast<const u32*>(qrow + (HQ + 2 * HKV) * 64 + col);
        const float g0 = bf2f(gw & 0xffff), g1 = bf2f(gw >> 16);
        const float y0 = a0 * r / (1.0f + __expf(-g0)), y1 = a1 * r / (1.0f + __expf(-g1));
        *reinterpret_cast<u32*>(out + tok * (HQ * 64) + col) = (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
    }
    if (tid == 0) counter[b * KP + kp] = 0;
#endif
}
#undef HG

// ======================= verify blocks (q_len 8) =======================
__device__ __forceinline__ uint2 lds64(u32 addr) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr));
    return v;
}
__device__ __forceinline__ void sts64(u32 addr, uint2 v) {
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(addr), "r"(v.x), "r"(v.y));
}

extern "C" __global__ void __launch_bounds__(128) attn_verify(
    const u16* __restrict__ qkv, u8* __restrict__ kc, u8* __restrict__ vc, const int* __restrict__ pt,
    const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int qkv_stride, int pt_stride, float score_c, float theta)
{
    extern __shared__ __align__(128) u8 smem[];
    const int s = blockIdx.x, b = blockIdx.y, kp = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = warp >> 1, th = warp & 1;  // KV head of the pair, token half
    const int seq = __ldg(seq_lens + b);
    const u16* qkvb = qkv + (long long)b * 8 * qkv_stride;

    // ---- raw loads first: queries (rows (r, hf): token 4 th + 2 r + hf, head 8 e + g, dims 16 t..+16) ----
    uint4 qraw[2][2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const uint4* src = reinterpret_cast<const uint4*>(
                qkvb + (long long)(4 * th + 2 * r + hf) * qkv_stride + (kp * 16 + 8 * e + g) * 64 + 16 * t);
            qraw[r][hf][0] = src[0];
            qraw[r][hf][1] = src[1];
        }
    const int hi = seq + 8;
    int lo = 0;
#if WINDOW > 0
    lo = max(seq - (WINDOW - 1), 0);
#endif
    const int nblk = (hi - lo + BLK - 1) / BLK;
    const int bper = (nblk + NSPLIT - 1) / NSPLIT;
    const int b0 = s * bper;
    const int b1 = min(b0 + bper, nblk);
    const int c0 = lo + b0 * BLK;
    const int c1 = min(lo + b1 * BLK, hi);
    const int n = max(b1 - b0, 0);
    const int* ptb = pt + (long long)b * pt_stride;
#if SCALED
    score_c *= __ldg(ksc);
#endif
    // the block's own keys/values: thread -> token nj, KV head ne, dims nd0..+8
    const int nj = tid >> 4, ne = (tid >> 3) & 1, nd0 = 8 * (tid & 7);
    const bool has_new = c1 > seq;
    const int np = seq + nj;
    const bool my_new = has_new && np >= c0 && np < c1;
    uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = make_uint4(0u, 0u, 0u, 0u);
    if (has_new) {
        kraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + kp * 2 + ne) * 64 + nd0);
        vraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + HKV + kp * 2 + ne) * 64 + nd0);
    }

    const u32 ring_s = smem_u32(smem);
    const u8* kbase = kc + kp * 128;
    const u8* vbase = vc + kp * 128;
    auto load_idx = [&](int i) -> int {
        const int p = lo + (b0 + i) * BLK + (tid >> 2);
        return (i < n && p < c1) ? row_of(ptb, p) : 0;
    };
    auto issue = [&](int i, int idx) {
        const u32 kst = ring_s + (i % STAGES) * STAGE_BYTES;
        const u32 vst = kst + BLK * 128;
        const int key = tid >> 2;
        const long long row = idx;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int q = 2 * (tid & 3) + u;
            cp16(kst + key * 128 + ((q ^ (4 * (key & 1))) << 4), kbase + row * ROWB + q * 16);
            cp16(vst + key * 128 + ((q ^ (key & 6)) << 4), vbase + row * ROWB + q * 16);
        }
    };
    int idx_pro[STAGES - 1];
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) idx_pro[i] = load_idx(i);
    int idxq[PF];
#pragma unroll
    for (int d = 0; d < PF; ++d) idxq[d] = load_idx(STAGES - 1 + d);
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < n) issue(i, idx_pro[i]);
        cp_commit();
    }

    // ---- queries ----
#if ROPE
    float rc[4], rsn[4];
    {
        const float inv = 1.0f / powf(theta, (float)(2 * lane) / 64.0f);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) sincosf((float)(seq + 4 * th + jj) * inv, &rsn[jj], &rc[jj]);
    }
#endif
    u32 qa[2][2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float x[16];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const u32 ws[4] = {qraw[r][hf][k].x, qraw[r][hf][k].y, qraw[r][hf][k].z, qraw[r][hf][k].w};
#pragma unroll
                for (int u = 0; u < 4; ++u) { x[8 * k + 2 * u] = bf2f(ws[u] & 0xffff); x[8 * k + 2 * u + 1] = bf2f(ws[u] >> 16); }
            }
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
            for (int k = 0; k < 16; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float cs = __shfl_sync(0xffffffffu, rc[2 * r + hf], 8 * t + k);
                const float sn = __shfl_sync(0xffffffffu, rsn[2 * r + hf], 8 * t + k);
                const float ev = x[2 * k], od = x[2 * k + 1];
                x[2 * k] = ev * cs - od * sn;
                x[2 * k + 1] = ev * sn + od * cs;
            }
#endif
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                qa[r][c][hf] = pack_e4(x[8 * c], x[8 * c + 1], x[8 * c + 2], x[8 * c + 3]);
                qa[r][c][2 + hf] = pack_e4(x[8 * c + 4], x[8 * c + 5], x[8 * c + 6], x[8 * c + 7]);
            }
        }

    // ---- the block's own keys and values: norm, RoPE, E4M3, store (patched into the ring later) ----
    uint2 kn8 = make_uint2(0u, 0u), vn8 = make_uint2(0u, 0u);
    if (has_new) {
        float x[8], v[8];
        const u32 kw[4] = {kraw.x, kraw.y, kraw.z, kraw.w}, vw[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x[2 * u] = bf2f(kw[u] & 0xffff); x[2 * u + 1] = bf2f(kw[u] >> 16);
            v[2 * u] = bf2f(vw[u] & 0xffff); v[2 * u + 1] = bf2f(vw[u] >> 16);
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ip = nd0 / 2 + k;
            const float inv = 1.0f / powf(theta, (float)(2 * ip) / 64.0f);
            float sn, cs;
            sincosf((float)np * inv, &sn, &cs);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
#if SCALED
        const float ks = __ldg(ksc), vs = __ldg(vsc);
#pragma unroll
        for (int k = 0; k < 8; ++k) { x[k] = x[k] / ks; v[k] = v[k] / vs; }
#endif
        kn8 = make_uint2(pack_e4(x[0], x[1], x[2], x[3]), pack_e4(x[4], x[5], x[6], x[7]));
        vn8 = make_uint2(pack_e4(v[0], v[1], v[2], v[3]), pack_e4(v[4], v[5], v[6], v[7]));
        if (my_new) {
            const long long loc = cache_loc[(long long)b * 8 + nj];
            *reinterpret_cast<uint2*>(kc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = kn8;
            *reinterpret_cast<uint2*>(vc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = vn8;
        }
    }

    float m[2][2], l[2][2];
    float acc[2][8][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        m[r][0] = m[r][1] = NEG_INF;
        l[r][0] = l[r][1] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f; }
    }

    for (int i = 0; i < n; ++i) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        const int ii = i + STAGES - 1;
        if (ii < n) issue(ii, idxq[0]);
        cp_commit();
#pragma unroll
        for (int d = 0; d < PF - 1; ++d) idxq[d] = idxq[d + 1];
        idxq[PF - 1] = load_idx(ii + PF);

        const u32 kst = ring_s + (i % STAGES) * STAGE_BYTES;
        const u32 vst = kst + BLK * 128;
        const int pos0 = lo + (b0 + i) * BLK;
        if (has_new && pos0 + BLK > seq) {
            if (my_new && np >= pos0 && np < pos0 + BLK) {
                const int ks = np - pos0;
                const int q16 = 4 * ne + ((tid & 7) >> 1), within = 8 * (tid & 1);
                sts64(kst + ks * 128 + ((q16 ^ (4 * (ks & 1))) << 4) + within, kn8);
                sts64(vst + ks * 128 + ((q16 ^ (ks & 6)) << 4) + within, vn8);
            }
            __syncthreads();
        }
        bool need = (pos0 + BLK > c1) || (pos0 + BLK > seq);
#if WINDOW > 0
        need = need || (pos0 < seq + 8 - WINDOW);
#endif

        float S[2][4][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int key = 8 * kt + g;
            const uint4 kb = lds128(kst + key * 128 + (((4 * e + t) ^ (4 * (g & 1))) << 4));
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                S[r][kt][0] = S[r][kt][1] = S[r][kt][2] = S[r][kt][3] = 0.f;
                mma_fp8(S[r][kt], qa[r][0], kb.x, kb.y);
                mma_fp8(S[r][kt], qa[r][1], kb.z, kb.w);
            }
        }
        float mx[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            mx[r][0] = mx[r][1] = NEG_INF;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                    for (int ee = 0; ee < 2; ++ee) {
                        float val = S[r][kt][2 * hf + ee] * score_c;
                        if (need) {
                            const int p = pos0 + 8 * kt + 2 * t + ee;
                            const int j = 4 * th + 2 * r + hf;
                            bool ok = (p < c1) && (p <= seq + j);
#if WINDOW > 0
                            ok = ok && (p > seq + j - WINDOW);
#endif
                            if (!ok) val = NEG_INF;
                        }
                        S[r][kt][2 * hf + ee] = val;
                        mx[r][hf] = fmaxf(mx[r][hf], val);
                    }
        }
        bool any_rescale = false;
        float al[2][2], mu[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float v = mx[r][hf];
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
                const float mn = fmaxf(m[r][hf], v);
                mu[r][hf] = (mn == NEG_INF) ? 0.f : mn;
                al[r][hf] = ex2(m[r][hf] - mu[r][hf]);
                any_rescale |= (al[r][hf] != 1.0f);
                m[r][hf] = mn;
            }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                S[r][kt][0] = ex2(S[r][kt][0] - mu[r][0]); ps0 += S[r][kt][0];
                S[r][kt][1] = ex2(S[r][kt][1] - mu[r][0]); ps0 += S[r][kt][1];
                S[r][kt][2] = ex2(S[r][kt][2] - mu[r][1]); ps1 += S[r][kt][2];
                S[r][kt][3] = ex2(S[r][kt][3] - mu[r][1]); ps1 += S[r][kt][3];
            }
            l[r][0] = l[r][0] * al[r][0] + ps0;
            l[r][1] = l[r][1] * al[r][1] + ps1;
        }
        if (__any_sync(0xffffffffu, any_rescale)) {
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int i2 = 0; i2 < 8; ++i2) {
                    acc[r][i2][0] *= al[r][0]; acc[r][i2][1] *= al[r][0];
                    acc[r][i2][2] *= al[r][1]; acc[r][i2][3] *= al[r][1];
                }
        }
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const int ka = 16 * s2 + 2 * t;
            const u32 off = (((4 * e + (g >> 1)) ^ (2 * t)) << 4) + 8 * (g & 1);
            const uint2 vA = lds64(vst + ka * 128 + off);
            const uint2 vB = lds64(vst + (ka + 1) * 128 + off);
            const uint2 vC = lds64(vst + (ka + 8) * 128 + off);
            const uint2 vD = lds64(vst + (ka + 9) * 128 + off);
            u32 a[2][4];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                a[r][0] = pack_h2(S[r][2 * s2][0], S[r][2 * s2][1]);
                a[r][1] = pack_h2(S[r][2 * s2][2], S[r][2 * s2][3]);
                a[r][2] = pack_h2(S[r][2 * s2 + 1][0], S[r][2 * s2 + 1][1]);
                a[r][3] = pack_h2(S[r][2 * s2 + 1][2], S[r][2 * s2 + 1][3]);
            }
            const u32 wa[2] = {vA.x, vA.y}, wb[2] = {vB.x, vB.y}, wc[2] = {vC.x, vC.y}, wd[2] = {vD.x, vD.y};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const u32 ab01 = __byte_perm(wa[w], wb[w], 0x5140), ab23 = __byte_perm(wa[w], wb[w], 0x7362);
                const u32 cd01 = __byte_perm(wc[w], wd[w], 0x5140), cd23 = __byte_perm(wc[w], wd[w], 0x7362);
                const u32 bb[4][2] = {{e2h(ab01), e2h(cd01)}, {e2h(ab01 >> 16), e2h(cd01 >> 16)},
                                      {e2h(ab23), e2h(cd23)}, {e2h(ab23 >> 16), e2h(cd23 >> 16)}};
#pragma unroll
                for (int k = 0; k < 4; ++k)
#pragma unroll
                    for (int r = 0; r < 2; ++r)
                        mma_f16(acc[r][4 * w + k], a[r][0], a[r][1], a[r][2], a[r][3], bb[k][0], bb[k][1]);
            }
        }
    }
    cp_wait<0>();

    // ---- partials: each warp owns its rows ----
    const long long base = ((long long)(b * KP + kp) * NSPLIT + s) * 128;
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float lt = l[r][hf];
            lt += __shfl_xor_sync(0xffffffffu, lt, 1);
            lt += __shfl_xor_sync(0xffffffffu, lt, 2);
            const int j = 4 * th + 2 * r + hf;
            const long long row = base + (8 * e + g) * 8 + j;
            float4* dst = reinterpret_cast<float4*>(part_o + row * 64 + 16 * t);
            dst[0] = make_float4(acc[r][0][2 * hf], acc[r][1][2 * hf], acc[r][2][2 * hf], acc[r][3][2 * hf]);
            dst[1] = make_float4(acc[r][4][2 * hf], acc[r][5][2 * hf], acc[r][6][2 * hf], acc[r][7][2 * hf]);
            dst[2] = make_float4(acc[r][0][2 * hf + 1], acc[r][1][2 * hf + 1], acc[r][2][2 * hf + 1], acc[r][3][2 * hf + 1]);
            dst[3] = make_float4(acc[r][4][2 * hf + 1], acc[r][5][2 * hf + 1], acc[r][6][2 * hf + 1], acc[r][7][2 * hf + 1]);
            if (t == 0) { part_m[row] = m[r][hf]; part_l[row] = lt; }
        }
}



// ======================= verify v4 (q_len 8): QK and PV on wgmma, PV overlapped with the next block =======================
// Warpgroup e (warps 4e..4e+3) owns KV head e: 64 rows = 8 heads x 8 tokens, warp w % 4 holds rows
// 16 (w % 4) .. +15 exactly as wgmma's m64 A/D fragments expect. Each 64-key block: QK with mma.sync E4M3,
// online softmax in FP32, P in FP16 registers as wgmma's A; V is converted E4M3 -> FP16 once per CTA
// into a transposed (dim-major, 128B-swizzled) tile that wgmma reads as B (K-major).
#if defined(V4) || defined(V5)
#define VB 64
#define VNT 8
#define VSTAGE (2 * VB * 128)
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ unsigned long long sw128_desc(u32 addr) {
    return (unsigned long long)((addr >> 4) & 0x3FFFu) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0(float (&d)[8][4]) {
    asm volatile("wgmma.wait_group.sync.aligned 0;"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        :: "memory");
}
__device__ __forceinline__ void wg_qk(float (&d)[8][4], const u32 (&a)[4], unsigned long long desc, int accum) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accum));
}

// one asm block per GEMM: issue, commit and wait together, so no register of an in-flight wgmma is visible to the compiler
__device__ __forceinline__ void wg_qk_sync(float (&d)[8][4], const u32 (&a0)[4], const u32 (&a1)[4], unsigned long long desc) {
    asm volatile("{\n.reg .pred p;\n.reg .b64 d1;\nsetp.ne.b32 p, %41, 0;\nadd.s64 d1, %40, 2;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %40, p, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, d1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
        : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]), "l"(desc), "r"(0)
        : "memory");
}
__device__ __forceinline__ void wg_pv_sync(float (&d)[8][4], const u32 (&pa)[4][4], unsigned long long desc) {
    asm volatile("{\n.reg .b64 d1, d2, d3;\nadd.s64 d1, %48, 2;\nadd.s64 d2, %48, 4;\nadd.s64 d3, %48, 6;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %48, 1, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, d1, 1, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, d2, 1, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, d3, 1, 1, 1, 0;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]), "r"(pa[1][0]), "r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]),
          "r"(pa[2][0]), "r"(pa[2][1]), "r"(pa[2][2]), "r"(pa[2][3]), "r"(pa[3][0]), "r"(pa[3][1]), "r"(pa[3][2]), "r"(pa[3][3]), "l"(desc)
        : "memory");
}
__device__ __forceinline__ void wg_pv_sync_mn(float (&d)[8][4], const u32 (&pa)[4][4], unsigned long long desc) {
    asm volatile("{\n.reg .b64 d1, d2, d3;\nadd.s64 d1, %48, 128;\nadd.s64 d2, %48, 256;\nadd.s64 d3, %48, 384;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %48, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, d1, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, d2, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, d3, 1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]), "r"(pa[1][0]), "r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]),
          "r"(pa[2][0]), "r"(pa[2][1]), "r"(pa[2][2]), "r"(pa[2][3]), "r"(pa[3][0]), "r"(pa[3][1]), "r"(pa[3][2]), "r"(pa[3][3]), "l"(desc)
        : "memory");
}

__device__ __forceinline__ void wg_qk_ss(float (&d)[8][4], unsigned long long da, unsigned long long db) {
    asm volatile("{\n.reg .pred p;\n.reg .b64 a1, b1;\nsetp.ne.b32 p, %34, 0;\nadd.s64 a1, %32, 2;\nadd.s64 b1, %33, 2;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, a1, b1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
        : "l"(da), "l"(db), "r"(0)
        : "memory");
}
// 018: the low word of sw128_desc(addr); the high word is the constant 0x40000040. The k-step offsets below are
// 32-bit adds on the low word: the address field (bits 0-13) can't carry past bit 31, so they equal sw128_desc's
// 64-bit adds bit for bit
__device__ __forceinline__ u32 sw128_lo(u32 addr) { return ((addr >> 4) & 0x3FFFu) | (1u << 16); }
__device__ __forceinline__ void wg_qk_ss_lo(float (&d)[8][4], unsigned long long da, u32 blo) {
    asm volatile("{\n.reg .pred p;\n.reg .b32 hi, l1;\n.reg .b64 a1, b0, b1;\nsetp.ne.b32 p, %34, 0;\nadd.s64 a1, %32, 2;\n"
        "mov.b32 hi, 0x40000040;\nadd.u32 l1, %33, 2;\nmov.b64 b0, {%33, hi};\nmov.b64 b1, {l1, hi};\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, b0, p, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, a1, b1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
        : "l"(da), "r"(blo), "r"(0)
        : "memory");
}
__device__ __forceinline__ void wg_pv_sync_mn_lo(float (&d)[8][4], const u32 (&pa)[4][4], u32 vlo) {
    asm volatile("{\n.reg .b32 hi, l1, l2, l3;\n.reg .b64 d0, d1, d2, d3;\nmov.b32 hi, 0x40000040;\n"
        "add.u32 l1, %48, 128;\nadd.u32 l2, %48, 256;\nadd.u32 l3, %48, 384;\n"
        "mov.b64 d0, {%48, hi};\nmov.b64 d1, {l1, hi};\nmov.b64 d2, {l2, hi};\nmov.b64 d3, {l3, hi};\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, d0, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, d1, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, d2, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, d3, 1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]), "r"(pa[1][0]), "r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]),
          "r"(pa[2][0]), "r"(pa[2][1]), "r"(pa[2][2]), "r"(pa[2][3]), "r"(pa[3][0]), "r"(pa[3][1]), "r"(pa[3][2]), "r"(pa[3][3]), "r"(vlo)
        : "memory");
}
// QK issue only (fence, two SS wgmmas, commit); the caller waits with wg_wait0(d) after independent work
__device__ __forceinline__ void wg_qk_ss_issue(float (&d)[8][4], unsigned long long da, unsigned long long db) {
    asm volatile("{\n.reg .pred p;\n.reg .b64 a1, b1;\nsetp.ne.b32 p, %34, 0;\nadd.s64 a1, %32, 2;\nadd.s64 b1, %33, 2;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, a1, b1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "l"(da), "l"(db), "r"(0)
        : "memory");
}
__device__ __forceinline__ void reg_fence(float (&d)[8][4]) {
    asm volatile(""
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]));
}
__device__ __forceinline__ void wg_pv(float (&d)[8][4], u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
#endif
#ifdef V4
extern "C" __global__ void CLDIMS __launch_bounds__(256, VMINB) attn_verify4(
    const u16* __restrict__ qkv, u8* __restrict__ kc, u8* __restrict__ vc, const int* __restrict__ pt,
    const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int qkv_stride, int pt_stride, float score_c, float theta, u16* __restrict__ out)
{
    extern __shared__ __align__(128) u8 smem[];
#if PDLT
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // let the combine grid get scheduled now
#endif
    const int s = blockIdx.x, b = blockIdx.y, kp = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = warp >> 2, tq = warp & 3;
    const int seq = __ldg(seq_lens + b);
    const u16* qkvb = qkv + (long long)b * 8 * qkv_stride;

    uint2 qraw[2][4];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const u16* src = qkvb + (long long)(2 * tq + hf) * qkv_stride + (kp * 16 + 8 * e + g) * 64 + 4 * t;
#pragma unroll
        for (int u = 0; u < 4; ++u) qraw[hf][u] = *reinterpret_cast<const uint2*>(src + 16 * u);
    }
#if CLUSTER
    constexpr int RPC = 128 / NSPLIT;                       // rows (head x token) this CTA finishes
    constexpr int GPW = (RPC + 7) / 8;
    u32 gq[GPW];
#pragma unroll
    for (int i = 0; i < GPW; ++i) {
        const int row = s * RPC + warp + 8 * i;             // row = head * 8 + token
        gq[i] = (warp + 8 * i < RPC) ? *reinterpret_cast<const u32*>(qkvb + (long long)(row & 7) * qkv_stride + (HQ + 2 * HKV) * 64 + (kp * 16 + (row >> 3)) * 64 + 2 * lane) : 0u;
    }
#endif
    const int hi = seq + 8;
    int lo = 0;
#if WINDOW > 0
    lo = max(seq - (WINDOW - 1), 0);
#endif
    const int nblk = (hi - lo + VB - 1) / VB;
    const int bper = (nblk + NSPLIT - 1) / NSPLIT;
    const int b0 = s * bper;
    const int b1 = min(b0 + bper, nblk);
    const int c0 = lo + b0 * VB;
    const int c1 = min(lo + b1 * VB, hi);
    const int n = max(b1 - b0, 0);
    const int* ptb = pt + (long long)b * pt_stride;
#if SCALED
    score_c *= __ldg(ksc);
#endif
    // the block's own keys/values (threads 0..127): token nj, KV head ne, dims nd0..+8
#if V4WG  // each warpgroup loads, converts and patches only its own KV head: no CTA-wide barrier in the loop
    const int t128 = tid & 127, nj = (t128 >> 3) & 7, ne = e, nd0 = 8 * (t128 & 7);
    const bool nthr = t128 < 64;
#define KROW ((tid & 127) >> 2)
#define KCHUNK (4 * e + (tid & 3))
#else
    const int nj = (tid >> 4) & 7, ne = (tid >> 3) & 1, nd0 = 8 * (tid & 7);
    const bool nthr = tid < 128;
#define KROW (tid >> 3)
#define KCHUNK (tid & 7)
#endif
    const bool has_new = c1 > seq;
    const int np = seq + nj;
    const bool my_new = nthr && has_new && np >= c0 && np < c1;
    uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = make_uint4(0u, 0u, 0u, 0u);
    if (has_new && nthr) {
        kraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + kp * 2 + ne) * 64 + nd0);
        vraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + HKV + kp * 2 + ne) * 64 + nd0);
    }

    const u32 ring_s = (smem_u32(smem) + 1023u) & ~1023u;
    const u32 vt_s = ring_s + STAGES * VSTAGE;  // FP16 V^T: [2 heads][64 dims][64 keys], 128B-swizzled rows
    const u32 q_s = vt_s + (V4DB ? 32768 : 16384);  // E4M3 Q: [2 heads][64 rows][128 B] (first 64 B used), 128B-swizzled
    const u8* kbase = kc + kp * 128;
    const u8* vbase = vc + kp * 128;
    constexpr int KK = VB / 32;  // keys per thread per stage
    auto load_idx = [&](int i, int kk) -> int {
        const int p = lo + (b0 + i) * VB + KROW + 32 * kk;
        return (i < n && p < c1) ? row_of(ptb, p) : 0;
    };
    auto issue = [&](int i, const int* idx) {
        const u32 kst = ring_s + (i % STAGES) * VSTAGE;
        const u32 vst = kst + VB * 128;
        const int q = KCHUNK;
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
            const int key = KROW + 32 * kk;
            const long long row = idx[kk];
            cp16(kst + key * 128 + ((q ^ (key & 7)) << 4), kbase + row * ROWB + q * 16);
#if V4MN
            cp16(vst + key * 128 + ((q ^ (key & 7)) << 4), vbase + row * ROWB + q * 16);
#else
            cp16(vst + key * 128 + ((q ^ ((key >> 3) & 7)) << 4), vbase + row * ROWB + q * 16);
#endif
        }
    };
    int idx_pro[STAGES - 1][KK];
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i)
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) idx_pro[i][kk] = load_idx(i, kk);
    int idxq[PF][KK];
#pragma unroll
    for (int d = 0; d < PF; ++d)
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) idxq[d][kk] = load_idx(STAGES - 1 + d, kk);
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < n) issue(i, idx_pro[i]);
        cp_commit();
    }

    // ---- queries: rows hf = 0, 1 (tokens 2 tq + hf) ----
#if ROPE
    float rc[2], rsn[2];
    {
        const float inv = 1.0f / powf(theta, (float)(2 * lane) / 64.0f);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) sincosf((float)(seq + 2 * tq + jj) * inv, &rsn[jj], &rc[jj]);
    }
#endif
    u32 qa[2][4];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        float x[16];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x[4 * u] = bf2f(qraw[hf][u].x & 0xffff); x[4 * u + 1] = bf2f(qraw[hf][u].x >> 16);
            x[4 * u + 2] = bf2f(qraw[hf][u].y & 0xffff); x[4 * u + 3] = bf2f(qraw[hf][u].y >> 16);
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 16; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int pr = 8 * (k >> 1) + 2 * t + (k & 1);  // pair (dims 2 pr, 2 pr + 1) = x[2 k], x[2 k + 1]
            const float cs = __shfl_sync(0xffffffffu, rc[hf], pr);
            const float sn = __shfl_sync(0xffffffffu, rsn[hf], pr);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            qa[c][hf] = pack_e4(x[8 * c], x[8 * c + 1], x[8 * c + 2], x[8 * c + 3]);
            qa[c][2 + hf] = pack_e4(x[8 * c + 4], x[8 * c + 5], x[8 * c + 6], x[8 * c + 7]);
        }
    }

#if V4QSS
    {   // row m = 16 tq + 8 hf + g of warpgroup e's A tile; dims 32 c + 16 h + 4 t .. +3
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int mrow = 16 * tq + 8 * hf + g;
            const u32 rb = q_s + e * 8192 + mrow * 128;
#pragma unroll
            for (int c = 0; c < 2; ++c)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int chunk = 2 * c + h;
                    sts32(rb + ((chunk ^ (mrow & 7)) << 4) + 4 * t, qa[c][2 * h + hf]);
                }
        }
        fence_async_smem();
    }
#endif
    // ---- the block's own keys and values: norm, RoPE, E4M3, store (patched into the ring later) ----
    uint2 kn8 = make_uint2(0u, 0u), vn8 = make_uint2(0u, 0u);
    if (has_new && nthr) {
        float x[8], v[8];
        const u32 kw[4] = {kraw.x, kraw.y, kraw.z, kraw.w}, vw[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x[2 * u] = bf2f(kw[u] & 0xffff); x[2 * u + 1] = bf2f(kw[u] >> 16);
            v[2 * u] = bf2f(vw[u] & 0xffff); v[2 * u + 1] = bf2f(vw[u] >> 16);
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ip = nd0 / 2 + k;
            const float inv = 1.0f / powf(theta, (float)(2 * ip) / 64.0f);
            float sn, cs;
            sincosf((float)np * inv, &sn, &cs);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
#if SCALED
        const float ks = __ldg(ksc), vs = __ldg(vsc);
#pragma unroll
        for (int k = 0; k < 8; ++k) { x[k] = x[k] / ks; v[k] = v[k] / vs; }
#endif
        kn8 = make_uint2(pack_e4(x[0], x[1], x[2], x[3]), pack_e4(x[4], x[5], x[6], x[7]));
        vn8 = make_uint2(pack_e4(v[0], v[1], v[2], v[3]), pack_e4(v[4], v[5], v[6], v[7]));
        if (my_new) {
            const long long loc = cache_loc[(long long)b * 8 + nj];
            *reinterpret_cast<uint2*>(kc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = kn8;
            *reinterpret_cast<uint2*>(vc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = vn8;
        }
    }

    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }

    u32 pa[4][4];
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) pa[s2][0] = pa[s2][1] = pa[s2][2] = pa[s2][3] = 0u;
    for (int i = 0; i < n; ++i) {
        cp_wait<STAGES - 2>();
        const int ii = i + STAGES - 1;
        auto issue_next = [&]() {
            if (ii < n) issue(ii, idxq[0]);
            cp_commit();
#pragma unroll
            for (int d = 0; d < PF - 1; ++d)
#pragma unroll
                for (int kk = 0; kk < KK; ++kk) idxq[d][kk] = idxq[d + 1][kk];
#pragma unroll
            for (int kk = 0; kk < KK; ++kk) idxq[PF - 1][kk] = load_idx(ii + PF, kk);
        };
#if !V4ONE
        fence_async_smem();
#if V4WG
        bar_named(1 + e, 128);
#else
        __syncthreads();
#endif
        issue_next();
#endif

        const u32 kst = ring_s + (i % STAGES) * VSTAGE;
        const u32 vst = kst + VB * 128;
        const int pos0 = lo + (b0 + i) * VB;
        if (has_new && pos0 + VB > seq) {
#if V4ONE
            bar_named(1 + e, 128);  // every thread's cp.async of this stage has landed before the patch
#endif
            if (my_new && np >= pos0 && np < pos0 + VB) {
                const int ks = np - pos0;
                const int q16 = 4 * ne + ((tid & 7) >> 1), within = 8 * (tid & 1);
                sts64(kst + ks * 128 + ((q16 ^ (ks & 7)) << 4) + within, kn8);
#if V4MN
                sts64(vst + ks * 128 + ((q16 ^ (ks & 7)) << 4) + within, vn8);
#else
                sts64(vst + ks * 128 + ((q16 ^ ((ks >> 3) & 7)) << 4) + within, vn8);
#endif
            }
            fence_async_smem();
#if V4WG
            bar_named(1 + e, 128);
#else
            __syncthreads();
#endif
        }
        bool need = (pos0 + VB > c1) || (pos0 + VB > seq);
#if WINDOW > 0
        need = need || (pos0 < seq + 8 - WINDOW);
#endif

#if V4QE  // QK of this block runs on the tensor cores while the V conversion below runs on the ALUs
        float S[VNT][4];
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) S[kt][0] = S[kt][1] = S[kt][2] = S[kt][3] = 0.f;
        wg_qk_ss_issue(S, sw128_desc(q_s + e * 8192), sw128_desc(kst + 64 * e));
#endif
#if V4MN
        {   // V (E4M3, [key][128 B]) -> FP16 [key][64 dims] of this warpgroup's head, 128B-swizzled rows
            const int t128 = tid & 127;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int it = t128 + 128 * r, key = it >> 2, j = it & 3;
                const uint4 w = lds128(vst + key * 128 + (((4 * e + j) ^ (key & 7)) << 4));
                const u32 rowb = vt_s + (V4DB ? (i & 1) * 16384 : 0) + e * 8192 + key * 128;
                asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(rowb + (((2 * j) ^ (key & 7)) << 4)),
                             "r"(e2h(w.x)), "r"(e2h(w.x >> 16)), "r"(e2h(w.y)), "r"(e2h(w.y >> 16)));
                asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(rowb + (((2 * j + 1) ^ (key & 7)) << 4)),
                             "r"(e2h(w.z)), "r"(e2h(w.z >> 16)), "r"(e2h(w.w)), "r"(e2h(w.w >> 16)));
            }
            fence_async_smem();
        }
#if V4ONE
        // one barrier per block: each thread converted only the V chunks it cp.async'd itself, so after its
        // fence every K/V byte of the stage and the FP16 V tile are visible to wgmma once all have arrived
        bar_named(1 + e, 128);
        issue_next();  // the stage being refilled was last read by the previous block's QK, done by now
#endif
#else
        {   // V (E4M3, [key][128 B]) -> V^T (FP16): thread = 8 keys x 4 dims of one head
            const int kg = tid & 7, dg = (tid >> 3) & 15, he = tid >> 7;
            const int q = 4 * he + (dg >> 2);
            const u32 src = vst + 8 * kg * 128 + ((q ^ kg) << 4) + 4 * (dg & 3);
            u32 w[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w[j]) : "r"(src + j * 128));
            u32 o[4][4];  // [dim i][key pair]
#pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                const u32 lo = __byte_perm(w[2 * jp], w[2 * jp + 1], 0x5140), hi = __byte_perm(w[2 * jp], w[2 * jp + 1], 0x7362);
                o[0][jp] = e2h(lo); o[1][jp] = e2h(lo >> 16); o[2][jp] = e2h(hi); o[3][jp] = e2h(hi >> 16);
            }
#pragma unroll
            for (int i2 = 0; i2 < 4; ++i2) {
                const int R = 64 * he + 4 * dg + i2;
                const u32 dst = vt_s + (V4DB ? (i & 1) * 16384 : 0) + (R >> 3) * 1024 + (R & 7) * 128 + ((kg ^ (R & 7)) << 4);
                asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(dst), "r"(o[i2][0]), "r"(o[i2][1]), "r"(o[i2][2]), "r"(o[i2][3]));
            }
            fence_async_smem();
        }
#endif
#if V4QE
        wg_wait0(S);
#else
        float S[VNT][4];
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) S[kt][0] = S[kt][1] = S[kt][2] = S[kt][3] = 0.f;
        reg_fence(S);
#endif
#if ABL & 512
        {
            float S2[VNT][4];
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt) S2[kt][0] = S2[kt][1] = S2[kt][2] = S2[kt][3] = 0.f;
            reg_fence(S2);
            wg_fence();
            wg_qk(S2, qa[0], sw128_desc(kst + 64 * e), 0);
            wg_qk(S2, qa[1], sw128_desc(kst + 64 * e + 32), 1);
            wg_commit();
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            reg_fence(S2);
#if ABL & 4096
            {
                float S3[VNT][4];
#pragma unroll
                for (int kt = 0; kt < VNT; ++kt) {
                    S3[kt][0] = S3[kt][1] = S3[kt][2] = S3[kt][3] = 0.f;
                    const u32 rowa = kst + (8 * kt + g) * 128 + 4 * t;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        u32 b0, b1;
                        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(b0) : "r"(rowa + (((4 * e + 2 * c) ^ g) << 4)));
                        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(b1) : "r"(rowa + (((4 * e + 2 * c + 1) ^ g) << 4)));
                        mma_fp8(S3[kt], qa[c], b0, b1);
                    }
                }
                int bad = 0; float worst = 0.f; int wk = -1;
#pragma unroll
                for (int kt = 0; kt < VNT; ++kt)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float dlt = fabsf(S3[kt][j] - S2[kt][j]);
                        if (!(dlt <= 1e-3f * fabsf(S3[kt][j]) + 1e-3f)) { ++bad; if (!(dlt <= worst)) { worst = dlt; wk = kt * 4 + j; } }
                    }
                if (blockIdx.x < 3 && blockIdx.y == 0 && (bad > 0 || (lane == 0 && (warp == 0 || warp == 4))))
                    printf("DBG s=%d i=%d warp=%d lane=%d bad=%d worst=%g at %d: mma %g wg %g | S00 %g %g\n", blockIdx.x, i, warp, lane, bad, worst, wk,
                           wk >= 0 ? S3[wk / 4][wk % 4] : 0.f, wk >= 0 ? S2[wk / 4][wk % 4] : 0.f, S3[0][0], S2[0][0]);
            }
#endif
#if ABL & 1024
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt) { S[kt][0] = S2[kt][0]; S[kt][1] = S2[kt][1]; S[kt][2] = S2[kt][2]; S[kt][3] = S2[kt][3]; }
#else
            if (S2[0][0] == 12345.f && S2[7][3] == 777.f) acc[0][0] += 1.f;
#endif
        }
#endif
#if (ABL & 256) && !(ABL & 1024)
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            const u32 rowa = kst + (8 * kt + g) * 128 + 4 * t;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                u32 b0, b1;
                asm volatile("ld.shared.u32 %0, [%1];" : "=r"(b0) : "r"(rowa + (((4 * e + 2 * c) ^ g) << 4)));
                asm volatile("ld.shared.u32 %0, [%1];" : "=r"(b1) : "r"(rowa + (((4 * e + 2 * c + 1) ^ g) << 4)));
                mma_fp8(S[kt], qa[c], b0, b1);
            }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#elif V4QE
#elif V4QSS
        wg_qk_ss(S, sw128_desc(q_s + e * 8192), sw128_desc(kst + 64 * e));
#elif V4SYNC
        wg_qk_sync(S, qa[0], qa[1], sw128_desc(kst + 64 * e));
#elif !(ABL & 1024)
        {
        wg_fence();
        wg_qk(S, qa[0], sw128_desc(kst + 64 * e), 0);
        wg_qk(S, qa[1], sw128_desc(kst + 64 * e + 32), 1);
        wg_commit();
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");  // this block's S, and the previous PV
        }
#endif
#if ABL & 2048
        __syncthreads();
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#endif
        reg_fence(S);
        reg_fence(acc);
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2)
            asm volatile("" : "+r"(pa[s2][0]), "+r"(pa[s2][1]), "+r"(pa[s2][2]), "+r"(pa[s2][3]));
        if (need) {
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                    for (int ee = 0; ee < 2; ++ee) {
                        const int p = pos0 + 8 * kt + 2 * t + ee;
                        const int j = 2 * tq + hf;
                        bool ok = (p < c1) && (p <= seq + j);
#if WINDOW > 0
                        ok = ok && (p > seq + j - WINDOW);
#endif
                        if (!ok) S[kt][2 * hf + ee] = NEG_INF;
                    }
        }
        float mx[2] = {NEG_INF, NEG_INF};
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            mx[0] = fmaxf(mx[0], fmaxf(S[kt][0], S[kt][1]));
            mx[1] = fmaxf(mx[1], fmaxf(S[kt][2], S[kt][3]));
        }
        bool any_rescale = false;
        float al[2], mu[2];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float v = mx[hf];
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
            const float mn = fmaxf(m[hf], v * score_c);
            mu[hf] = (mn == NEG_INF) ? 0.f : mn;
            al[hf] = ex2(m[hf] - mu[hf]);
            any_rescale |= (al[hf] != 1.0f);
            m[hf] = mn;
        }
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mu[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mu[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mu[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mu[1])); ps1 += S[kt][3];
        }
        l[0] = l[0] * al[0] + ps0;
        l[1] = l[1] * al[1] + ps1;
        if (__any_sync(0xffffffffu, any_rescale)) {
#pragma unroll
            for (int i2 = 0; i2 < 8; ++i2) {
                acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
                acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
            }
        }
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            pa[s2][0] = pack_h2(S[2 * s2][0], S[2 * s2][1]);
            pa[s2][1] = pack_h2(S[2 * s2][2], S[2 * s2][3]);
            pa[s2][2] = pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]);
            pa[s2][3] = pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]);
        }
#if !V4ONE
        bar_named(1 + e, 128);  // this head's V^T is written and visible to the async proxy
#endif
        wg_fence();
        {
            const u32 vt_h = vt_s + (V4DB ? (i & 1) * 16384 : 0) + e * 8192;
#if V4MN
            wg_pv_sync_mn(acc, pa, sw128_desc(vt_h));
#elif V4SYNC
            wg_pv_sync(acc, pa, sw128_desc(vt_h));
#else
#pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) wg_pv(acc, pa[s2][0], pa[s2][1], pa[s2][2], pa[s2][3], sw128_desc(vt_h + 32 * s2));
#endif
        }
#if !V4SYNC
        wg_commit();  // completes under the next block's conversion and QK
#endif
#if V4DEFER == 0
        wg_wait0(acc);
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2)
            asm volatile("" : "+r"(pa[s2][0]), "+r"(pa[s2][1]), "+r"(pa[s2][2]), "+r"(pa[s2][3]));
#endif
    }
    wg_wait0(acc);
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2)
        asm volatile("" : "+r"(pa[s2][0]), "+r"(pa[s2][1]), "+r"(pa[s2][2]), "+r"(pa[s2][3]));
    cp_wait<0>();
#if CLUSTER
    __syncthreads();  // both warpgroups are done with the ring: reuse it for this CTA's partial tile
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        float lt = l[hf];
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        const int row = (8 * e + g) * 8 + 2 * tq + hf;
#pragma unroll
        for (int j2 = 0; j2 < 8; ++j2)
            asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(ring_s + (row * 64 + 8 * j2 + 2 * t) * 4), "f"(acc[j2][2 * hf]), "f"(acc[j2][2 * hf + 1]) : "memory");
        if (t == 0) {
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ring_s + (128 * 64 + row) * 4), "f"(m[hf]) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ring_s + (128 * 64 + 128 + row) * 4), "f"(lt) : "memory");
        }
    }
    cluster_sync_all();
    {
#if SCALED
        const float vs = __ldg(vsc);
#else
        const float vs = 1.0f;
#endif
#pragma unroll
        for (int i = 0; i < GPW; ++i) {
            if (warp + 8 * i < RPC) {
                const int row = s * RPC + warp + 8 * i;
                const u32 y = cluster_merge_row(ring_s, 128 * 64 * 4, (128 * 64 + 128) * 4, row, lane, gq[i], vs);
                *reinterpret_cast<u32*>(out + ((long long)b * 8 + (row & 7)) * (HQ * 64) + (kp * 16 + (row >> 3)) * 64 + 2 * lane) = y;
            }
        }
    }
    cluster_sync_all();  // keep this CTA's tile alive until every CTA of the cluster has read it
#else
    const long long base = ((long long)(b * KP + kp) * NSPLIT + s) * 128;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        float lt = l[hf];
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        const int j = 2 * tq + hf;
        const long long row = base + (8 * e + g) * 8 + j;
#pragma unroll
        for (int j2 = 0; j2 < 8; ++j2)
            *reinterpret_cast<float2*>(part_o + row * 64 + 8 * j2 + 2 * t) = make_float2(acc[j2][2 * hf], acc[j2][2 * hf + 1]);
        if (t == 0) { part_m[row] = m[hf]; part_l[row] = lt; }
    }
#endif
}
#endif


// ======================= verify v5 (q_len 8): warp-specialized =======================
// Warps 0-7 are two consumer warpgroups (warpgroup e owns KV head e, rows as in v4): QK on wgmma (Q and K
// from shared memory), online softmax in FP32, PV on wgmma (FP16 P from registers x FP16 V). Warps 8 ..
// 8 + NPW - 1 are the producer: page-table lookups, cp.async gathers of whole K and V rows (E4M3) into an
// SK-stage ring, and the exact E4M3 -> FP16 conversion of V into a 2-stage tile. Producer and consumers
// hand stages over with mbarriers (full: K landed and V converted; kempty: QK done; vempty: PV done), so
// loads and the conversion leave the consumers' serial path.
#ifdef V5
#define NPT (32 * NPW)
// V5HEAD: one KV head per CTA (grid z = 2 x pairs, one consumer warpgroup); the producer gathers only that head's
// 64 bytes of each K and V row, so a lone request's split spreads over twice the SMs with half the bytes each
#ifndef V5HEAD
#define V5HEAD 0
#endif
#ifndef V5VCF
#define V5VCF 0
#endif
// V5OKR: the own keys' norm and RoPE run on all four warps of a warpgroup (warp tq: tokens 2 tq, 2 tq + 1), with
// the RoPE angles the query prologue already took for those tokens, so no sincosf or exp2f of their own.
#ifndef V5OKR
#define V5OKR 0
#endif
// V5QE (head1): the consumers' query loads (and on the mini / okr path the own keys' loads) go out at entry, before
// the seq-dependent index math and the mbarrier-init barrier, so their DRAM trip overlaps seq's instead of following it
#ifndef V5QE
#define V5QE 0
#endif
// V5SQ: seq is loaded by thread 0 and read from shared memory after that barrier (one request per CTA, not one per
// warp, for the line every CTA of the grid reads)
#ifndef V5SQ
#define V5SQ 0
#endif
// V5LZ: block 0's K-full comes from its own copies (each producer thread's cp.async.mbarrier.arrive.noinc right after
// them), so the first QK no longer waits for block 1's page-table hop and issue; the consumers then run the
// cross-proxy fence for that block themselves
#ifndef V5LZ
#define V5LZ 0
#endif
#if V5QE && !V5HEAD
#error "V5QE is written for the head1 kernel"
#endif
#if V5QE && V5OKR && (!V5MINI || V5UNI)
#error "V5QE's own-key loads follow V5OKR (mini, no uni)"
#endif
#if V5HEAD
#define NCT 128
#if V5NOMAX == 7
#error "head1 is not built for nomax 7 (its rebuild and epilogue re-derive the pair from ctaid.z)"
#endif
#else
#define NCT 256
#endif
__device__ __forceinline__ void mbar_init(u32 a, u32 cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 a) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(u32 a, u32 par) {
    asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n"
                 :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void sts128(u32 addr, u32 a, u32 b, u32 c, u32 d) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ float lg2f_(float x) {
    float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ u16 lds16u(u32 addr) {
    u16 v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr) : "memory"); return v;
}
// two E4M3 bytes -> two floats (exact)
__device__ __forceinline__ void e4x2f(u16 x, float* f) {
    asm("{\n.reg .b16 a, b;\n.reg .b32 y;\ncvt.rn.f16x2.e4m3x2 y, %2;\nmov.b32 {a, b}, y;\ncvt.f32.f16 %0, a;\n"
        "cvt.f32.f16 %1, b;\n}\n" : "=f"(f[0]), "=f"(f[1]) : "h"(x));
}
__device__ __forceinline__ u32 lds32u(u32 addr) {
    u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory"); return v;
}
#ifndef V5ORD
#define V5ORD 0
#endif
#if V5ORD
// request slot y (blockIdx.y) -> the request whose length rank (0 = longest, ties by index) is want(y), computed by
// every warp from the step's lengths (nb <= 32 requests). In a one-wave grid an SM holds slot y's CTAs next to slot
// y + nb/2's, so ORD 2 (slots 0..h-1 take ranks 0..h-1, slots h..nb-1 ranks nb-1..h) pairs a long request with a short
// one; ORD 1 is longest first, ORD 3 interleaves (even slots long, odd slots short)
__device__ __forceinline__ int v5_order_b(const int* __restrict__ seq_lens, int y, int nb) {
    const int lane = threadIdx.x & 31;
    const int len = lane < nb ? __ldg(seq_lens + lane) : -1;
    int rank = 0;
    for (int i = 0; i < nb; ++i) {
        const int li = __shfl_sync(0xffffffffu, len, i);
        rank += (li > len || (li == len && i < lane)) ? 1 : 0;
    }
    const int h = nb >> 1;
#if V5ORD == 1
    const int want = y;
#elif V5ORD == 2
    const int want = y < h ? y : nb - 1 + h - y;
#else
    const int want = (y & 1) ? nb - 1 - (y >> 1) : (y >> 1);
#endif
    const u32 m = __ballot_sync(0xffffffffu, lane < nb && rank == want);
    return __ffs((int)m) - 1;
}
#endif
// four E4M3 bytes -> four floats (exact)
__device__ __forceinline__ void e4x4f(u32 x, float* f) {
    asm("{\n.reg .b16 l, h, a, b, c, d;\n.reg .b32 x, y;\nmov.b32 {l, h}, %4;\ncvt.rn.f16x2.e4m3x2 x, l;\n"
        "cvt.rn.f16x2.e4m3x2 y, h;\nmov.b32 {a, b}, x;\nmov.b32 {c, d}, y;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n"
        "cvt.f32.f16 %2, c;\ncvt.f32.f16 %3, d;\n}\n" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "r"(x));
}
#if V5E2I
// exact E4M3 pair -> FP16 pair times 2^-8 on the integer pipe (see 027); acc is scaled by 256 at the end
__device__ __forceinline__ u32 cv_lo(u32 x) {
    u32 v; asm("prmt.b32 %0, %1, %2, 0x9180;" : "=r"(v) : "r"(x), "r"(0u)); return (v << 7) & 0xBF80BF80u;
}
__device__ __forceinline__ u32 cv_hi(u32 x) {
    u32 v; asm("prmt.b32 %0, %1, %2, 0xB3A2;" : "=r"(v) : "r"(x), "r"(0u)); return (v << 7) & 0xBF80BF80u;
}
#else
__device__ __forceinline__ u32 cv_lo(u32 x) {
    u32 r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.rn.f16x2.e4m3x2 %0, l;\n}\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ u32 cv_hi(u32 x) {
    u32 r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(r) : "r"(x)); return r;
}
#endif

#if V5PVH
// two k16 steps of PV (32 keys) with P from registers, issued and committed; waited with wg_wait_acc_pa
__device__ __forceinline__ void wg_pv_half(float (&d)[8][4], const u32 (&p0)[4], const u32 (&p1)[4], unsigned long long desc) {
    asm volatile("{\n.reg .b64 d1;\nadd.s64 d1, %40, 128;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %40, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, d1, 1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(p0[0]), "r"(p0[1]), "r"(p0[2]), "r"(p0[3]), "r"(p1[0]), "r"(p1[1]), "r"(p1[2]), "r"(p1[3]), "l"(desc)
        : "memory");
}
__device__ __forceinline__ void wg_wait_acc_pa(float (&d)[8][4], u32 (&pa)[4][4]) {
    asm volatile("wgmma.wait_group.sync.aligned 0;"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+r"(pa[0][0]), "+r"(pa[0][1]), "+r"(pa[0][2]), "+r"(pa[0][3]), "+r"(pa[1][0]), "+r"(pa[1][1]), "+r"(pa[1][2]), "+r"(pa[1][3]),
          "+r"(pa[2][0]), "+r"(pa[2][1]), "+r"(pa[2][2]), "+r"(pa[2][3]), "+r"(pa[3][0]), "+r"(pa[3][1]), "+r"(pa[3][2]), "+r"(pa[3][3])
        :: "memory");
}
#endif

#if V5MINI
// the step's own 8 keys: S = Q K^T as m64n8k32 x 2 (64 dims), issued, committed and waited in one asm block
__device__ __forceinline__ void wg_qk8_ss(float (&d)[4], unsigned long long da, unsigned long long db) {
    asm volatile("{\n.reg .pred p;\n.reg .b64 a1, b1;\nsetp.ne.b32 p, %6, 0;\nadd.s64 a1, %4, 2;\nadd.s64 b1, %5, 2;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, a1, b1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "l"(da), "l"(db), "r"(0)
        : "memory");
}
// one k16 step of PV (keys 8..15 of the step are zero in both P and V), B MN-major
__device__ __forceinline__ void wg_pv1_mn(float (&d)[8][4], const u32 (&a)[4], unsigned long long desc) {
    asm volatile("{\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc)
        : "memory");
}
#endif

extern "C" __global__ void __launch_bounds__(NCT + NPT, VMINB) attn_verify5(
    const u16* __restrict__ qkv, u8* __restrict__ kc, u8* __restrict__ vc, const int* __restrict__ pt,
    const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int qkv_stride, int pt_stride, float score_c, float theta, u16* __restrict__ out)
{
    extern __shared__ __align__(128) u8 smem[];
#if PDLT
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#if V5RAMP
    // grid (batch, splits, pairs): CTAs launch split-major (every request's split 0 first), and split sizes ramp
    // down from (1 + R/8) to (1 - R/8) times the mean, so the CTAs that start last are the short ones and the
    // second wave ends evenly
    const int s = blockIdx.y, b = blockIdx.x, kp = blockIdx.z >> V5HEAD;
#if V5ORD
#error "V5ORD remaps blockIdx.y, the request slot of the batch-major grid; the ramp grid is split-major"
#endif
#elif V5ORD
#if 16 * (SK + NV) > 240 || V5SQ
#error "V5ORD's request slot (byte 248 of the mbarrier region) needs the mbarriers below byte 240 and no V5SQ"
#endif
#if V5HORD
#error "V5ORD and V5HORD both remap the grid"
#endif
    const int s = blockIdx.x, kp = blockIdx.z >> V5HEAD;
    const int b = v5_order_b(seq_lens, (int)blockIdx.y, (int)gridDim.y);
#elif V5HEAD && V5HORD == 1
    // head fastest in the launch order (grid x = 2 x splits): at 2 x 132 CTAs an SM's two CTAs hold one KV
    // head's splits s and s + 66 instead of both heads' halves of split s's rows
    const int s = blockIdx.x >> 1, b = blockIdx.y, kp = blockIdx.z;
#elif V5HEAD && V5HORD == 2
    // head 1's splits rotated by half: an SM's two CTAs hold different heads of different rows
    const int s = (blockIdx.z & 1) ? (blockIdx.x + NSPLIT / 2) % NSPLIT : blockIdx.x, b = blockIdx.y,
              kp = blockIdx.z >> 1;
#else
    const int s = blockIdx.x, b = blockIdx.y, kp = blockIdx.z >> V5HEAD;
#endif
#if V5HEAD && V5HORD == 1
    const int eh = blockIdx.x & 1;
#elif V5HEAD
    const int eh = blockIdx.z & 1;  // this CTA's KV head inside the pair
#endif
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if V5SQ
#if 16 * (SK + NV) > 240
#error "V5SQ's seq slot (byte 240 of the mbarrier region) overlaps the mbarriers"
#endif
    // seq's slot: past the mbarriers in their 1024-byte region (16 x (SK + NV) bytes); thread 0 stores it only after
    // its own query loads are out
    const u32 seq_sh = ((smem_u32(smem) + 1023u) & ~1023u) + SK * 16384 + NV * 16384 + 8192 + 240;
    int seq0 = 0;
    if (tid == 0) seq0 = __ldg(seq_lens + b);
#else
    const int seq = __ldg(seq_lens + b);
#endif
    const u16* qkvb = qkv + (long long)b * 8 * qkv_stride;
#if V5OKR && (!V5MINI || V5UNI)
#error "V5OKR is written for the V5MINI consumer without the V5UNI lambda"
#endif
#if V5QE
    // the consumers' loads that need no seq: the query rows (and, on the split with the step's own keys, their K / V
    // rows and cache rows), the same addresses the consumer prologue reads
    uint2 qpre[2][4];
#if V5MINI && V5OKR
    long long nloc_pre = 0;
    uint2 kpre = make_uint2(0u, 0u), vpre = make_uint2(0u, 0u);
#endif
#if SCALED
    float ksc_pre = 1.0f;
#endif
    if (warp < NCT / 32) {
        const int g_ = lane >> 2, t_ = lane & 3, tq_ = warp & 3;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const u16* src = qkvb + (long long)(2 * tq_ + hf) * qkv_stride + (kp * 16 + 8 * eh + g_) * 64 + 4 * t_;
#pragma unroll
            for (int u = 0; u < 4; ++u) qpre[hf][u] = *reinterpret_cast<const uint2*>(src + 16 * u);
        }
#if V5MINI && V5OKR
        if (s == NSPLIT - 1) {
            const int oj_ = 2 * tq_ + (lane >> 4), od0_ = 4 * (lane & 15);
            nloc_pre = __ldg(cache_loc + (long long)b * 8 + oj_);
            kpre = *reinterpret_cast<const uint2*>(qkvb + (long long)oj_ * qkv_stride + (HQ + kp * 2 + eh) * 64 + od0_);
            vpre = *reinterpret_cast<const uint2*>(qkvb + (long long)oj_ * qkv_stride + (HQ + HKV + kp * 2 + eh) * 64 + od0_);
        }
#endif
#if SCALED
        ksc_pre = __ldg(ksc);
#endif
    }
#endif
#if V5SQ
    {
        const u32 bq = ((smem_u32(smem) + 1023u) & ~1023u) + SK * 16384 + NV * 16384 + 8192;  // bar_s
        if (tid == 0) {
            sts32(seq_sh, (u32)seq0);
#pragma unroll
            for (int i = 0; i < SK; ++i) { mbar_init(bq + 8 * i, NPT); mbar_init(bq + 8 * (SK + i), NCT / 32); }
#pragma unroll
            for (int i = 0; i < NV; ++i) { mbar_init(bq + 16 * SK + 8 * i, NPT); mbar_init(bq + 16 * SK + 8 * (NV + i), NCT / 32); }
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }
    __syncthreads();
    const int seq = (int)lds32u(seq_sh);
#endif
#if V5MINI
    // the blocks hold only cached keys (2047 in a full window = 32 blocks, not 33 with the own keys); the step's
    // own 8 keys run as a separate 8-key step after the loop, which only the last split lets through its mask
    const int hi = seq;
#else
    const int hi = seq + 8;
#endif
    int lo = 0;
#if WINDOW > 0
    lo = max(seq - (WINDOW - 1), 0);
#endif
    const int nblk = (hi - lo + VB - 1) / VB;
#if V5RAMP
    const int b0 = (int)((long long)nblk * s * ((8 + V5RAMP) * NSPLIT - V5RAMP * s) / (8 * NSPLIT * NSPLIT));
    const int b1 = (int)((long long)nblk * (s + 1) * ((8 + V5RAMP) * NSPLIT - V5RAMP * (s + 1)) / (8 * NSPLIT * NSPLIT));
#else
    const int bper = (nblk + NSPLIT - 1) / NSPLIT;
    const int b0 = s * bper;
    const int b1 = min(b0 + bper, nblk);
#endif
    const int c0 = lo + b0 * VB;
    const int c1 = min(lo + b1 * VB, hi);
    const int n = max(b1 - b0, 0);
    const int* ptb = pt + (long long)b * pt_stride;

    const u32 ring_s = (smem_u32(smem) + 1023u) & ~1023u;  // K E4M3: [SK][64 keys][128 B], 128B-swizzled
    const u32 v8_s = ring_s + SK * 8192;                     // V E4M3: [SK][64 keys][128 B], same layout
    const u32 vt_s = v8_s + SK * 8192;                       // V FP16: [NV stages][2 heads][64 keys][128 B]
    const u32 q_s = vt_s + NV * 16384;                       // Q E4M3: [64 rows][128 B], head e in bytes 64e..64e+63
    const u32 bar_s = q_s + 8192;                            // kfull[SK], kempty[SK], vfull[NV], vempty[NV]
#if V5MINI
    const u32 mk_s = bar_s + 1024;  // own keys: K E4M3 [8 keys][128 B], then V FP16 [2 heads][16 keys][128 B] (8..15 zero)
#endif
#define BFULL(i) (bar_s + 8 * (i))
#define BKEMP(i) (bar_s + 8 * (SK + (i)))
#define BVFUL(i) (bar_s + 16 * SK + 8 * (i))
#define BVEMP(i) (bar_s + 16 * SK + 8 * (NV + (i)))
#if !V5SQ
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < SK; ++i) { mbar_init(BFULL(i), NPT); mbar_init(BKEMP(i), NCT / 32); }
#pragma unroll
        for (int i = 0; i < NV; ++i) { mbar_init(BVFUL(i), NPT); mbar_init(BVEMP(i), NCT / 32); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#if V5ORD
        sts32(bar_s + 248, (u32)b);  // the nomax 7 rebuild and epilogue read the request back from here
#endif
    }
    __syncthreads();
#endif

    if (warp >= NCT / 32) {  // ---------------- producer ----------------
#if NPW == 4 && !V5HEAD
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(PREG));
#endif
        // thread pl copies 16-byte chunk q of KPL consecutive keys KPL kq .. KPL kq + KPL - 1 (K and V), so one
        // warp instruction moves 4 whole 128-byte rows and its page-table entries are contiguous; the loop is
        // unrolled by SK so every shared address is a per-thread base register plus an immediate
#if V5HEAD
        // only this CTA's head: logical chunks 4 eh .. 4 eh + 3 of each row, at the same swizzled places
        constexpr int KPL = 256 / NPT;
        constexpr int NC = KPL < 8 ? KPL : 8;
        const int pl = tid - NCT, q = 4 * eh + (pl & 3), kq = pl >> 2;
#else
        constexpr int KPL = 512 / NPT;
        constexpr int NC = KPL < 8 ? KPL : 8;
        const int pl = tid - 256, q = pl & 7, kq = pl >> 3;
#endif
        const u8* ksrc = kc + kp * 128 + q * 16;
        const u8* vsrc = vc + kp * 128 + q * 16;
        // V5VCF: the upper half of each quarter-warp converts its keys in the order r ^ 1 (the copies keep whole rows
        // per quarter-warp). Both halves of a quarter-warp write the same four FP16 V chunk places (head 0 and head 1
        // tiles, or keys 4 apart), so each sts128 was a 2-way bank conflict; at the opposite key parity they fill the
        // other four places
#if V5VCF
        const bool hs = (pl >> 2) & 1;
#endif
        u32 ko[NC], vo[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int key = KPL * kq + c;
            ko[c] = ring_s + key * 128 + ((q ^ (key & 7)) << 4);
            vo[c] = vt_s + (q >> 2) * 8192 + key * 128 + (((2 * (q & 3)) ^ (key & 7)) << 4);  // + 16384 x V stage
        }
        int ix[KPL];
#if V5L2 & 1
        const unsigned long long kvpol = pol_evict_first();
#endif
        auto ldrun = [&](int j) {
            const int p0 = lo + (b0 + j) * VB + KPL * kq;
#if PS == 0
            const int* src = ptb + p0;
            if (KPL >= 4 && j < n && p0 + KPL <= c1 && (reinterpret_cast<unsigned long long>(src) & 15ull) == 0ull) {
#pragma unroll
                for (int v = 0; v < KPL / 4; ++v) {
                    const int4 x = __ldg(reinterpret_cast<const int4*>(src) + v);
                    ix[4 * v] = x.x; ix[4 * v + 1] = x.y; ix[4 * v + 2] = x.z; ix[4 * v + 3] = x.w;
                }
            } else
#endif
            {
#pragma unroll
                for (int r = 0; r < KPL; ++r) ix[r] = (j < n && p0 + r < c1) ? row_of(ptb, p0 + r) : 0;
            }
        };
        ldrun(0);
        const int jend = n + SK - 1;
#if V5UNR & 1
#if !V5TRIM
#error "V5UNR is built on V5TRIM (SK == NV)"
#endif
        // SK == NV: block jc = j - (SK - 1) converts into V stage (u + 1) % SK, and every parity is pp = (j0 / SK) & 1
        // or its complement, so no division or modulo by SK runs per block
        u32 pp = 0u;
#endif
        for (int j0 = 0; j0 < jend; j0 += SK) {
#pragma unroll
            for (int u = 0; u < SK; ++u) {  // block j = j0 + u lives in stage u
                const int j = j0 + u;
                if (j < jend) {
                    if (j < n) {
#if V5UNR & 1
                        if (j0 > 0) mbar_wait(BKEMP(u), pp ^ 1u);  // both QKs of block j - SK are done
#else
                        if (j >= SK) mbar_wait(BKEMP(u), ((j / SK) + 1) & 1);  // both QKs of block j - SK are done
#endif
#if V5KF
                        // K first, as its own cp.async group, then V: kfull no longer waits for the block's V
#pragma unroll
                        for (int r = 0; r < KPL; ++r) {
                            const u32 d = ko[r % NC] + u * 8192 + (r / NC) * (NC * 128);
#if V5L2 & 1
                            cp16h(d, ksrc + (size_t)(u32)ix[r] * ROWB, kvpol);
#else
                            cp16(d, ksrc + (size_t)(u32)ix[r] * ROWB);
#endif
                        }
                        cp_commit();
#if V5LZ
                        if (j == 0) cp_mbar_arrive_noinc(BFULL(0));  // block 0's K alone, ahead of its V in the burst
#endif
#pragma unroll
                        for (int r = 0; r < KPL; ++r) {
                            const u32 d = ko[r % NC] + u * 8192 + (r / NC) * (NC * 128);
#if V5L2 & 1
                            cp16h(d + SK * 8192, vsrc + (size_t)(u32)ix[r] * ROWB, kvpol);
#else
                            cp16(d + SK * 8192, vsrc + (size_t)(u32)ix[r] * ROWB);
#endif
                        }
#else
#pragma unroll
                        for (int r = 0; r < KPL; ++r) {
                            const u32 d = ko[r % NC] + u * 8192 + (r / NC) * (NC * 128);
#if V5L2 & 1
                            cp16h(d, ksrc + (size_t)(u32)ix[r] * ROWB, kvpol);
                            cp16h(d + SK * 8192, vsrc + (size_t)(u32)ix[r] * ROWB, kvpol);
#else
                            cp16(d, ksrc + (size_t)(u32)ix[r] * ROWB);
                            cp16(d + SK * 8192, vsrc + (size_t)(u32)ix[r] * ROWB);
#endif
                        }
#if V5LZ
                        if (j == 0) cp_mbar_arrive_noinc(BFULL(0));
#endif
#endif
                        ldrun(j + 1);
                    }
#if V5KF
                    else {
                        cp_commit();  // two groups per block (K, V) on every iteration
                    }
#endif
                    cp_commit();
                    const int jc = j - (SK - 1), uc = (u + 1) % SK;  // the block whose V is converted now, its stage
                    if (jc >= 0) {
#if V5KF
                        cp_wait<2 * SK - 1>();  // this thread's K copies of block jc have landed
#else
                        cp_wait<SK - 1>();  // this thread's copies of block jc have landed
#endif
#if V5LZ
                        if (jc != 0)  // block 0 arrived from its copies
#endif
                        {
                            fence_async_smem();  // its K is visible to wgmma (async proxy): QK may start
                            mbar_arrive(BFULL(uc));
                        }
#if V5KF
                        cp_wait<2 * SK - 2>();  // and its V copies
#endif
#if V5UNR & 1
                        const int vs = uc;
                        if (jc >= NV) mbar_wait(BVEMP(vs), (u == SK - 1) ? (pp ^ 1u) : pp);  // both PVs of block jc - NV are done
#else
                        const int vs = jc % NV;
                        if (jc >= NV) mbar_wait(BVEMP(vs), ((jc / NV) + 1) & 1);  // both PVs of block jc - NV are done
#endif
                        const u32 vsb = vs * 16384;
#pragma unroll
                        for (int r = 0; r < KPL; ++r) {  // each thread converts exactly the chunks it copied
#if V5VCF
                            const u32 kr = hs ? ko[(r ^ 1) % NC] : ko[r % NC], vr = hs ? vo[(r ^ 1) % NC] : vo[r % NC];
                            const uint4 w = lds128(kr + (SK + uc) * 8192 + (r / NC) * (NC * 128));
                            const u32 dv = vr + vsb + (r / NC) * (NC * 128);
#else
                            const uint4 w = lds128(ko[r % NC] + (SK + uc) * 8192 + (r / NC) * (NC * 128));
                            const u32 dv = vo[r % NC] + vsb + (r / NC) * (NC * 128);
#endif
                            sts128(dv, cv_lo(w.x), cv_hi(w.x), cv_lo(w.y), cv_hi(w.y));
#if V5VCF
                            sts128(dv ^ 16u, cv_lo(w.z), cv_hi(w.z), cv_lo(w.w), cv_hi(w.w));  // the chunk's pair
#else
                            sts128(dv + ((r & 1) ? -16 : 16), cv_lo(w.z), cv_hi(w.z), cv_lo(w.w), cv_hi(w.w));
#endif
                        }
                        fence_async_smem();  // the FP16 V is visible to wgmma
                        mbar_arrive(BVFUL(vs));
                    }
                }
            }
#if V5UNR & 1
            pp ^= 1u;
#endif
        }
        return;
    }

    // ---------------- consumers ----------------
#if NPW == 4 && !V5HEAD
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CREG));
#endif
#if V5UNI
    // the warpgroup index as a template constant: every shared address and wgmma descriptor is then warp-uniform
    // (uniform datapath, no R2UR before each wgmma)
    auto consumer = [&](const int e) {  // inlined twice, with e = 0 and e = 1 folded in
#else
    {
#if V5HEAD
    const int e = eh;
#else
    const int e = warp >> 2;
#endif
#endif
    const int g = lane >> 2, t = lane & 3;
    const int tq = warp & 3;
    uint2 qraw[2][4];
#if V5QE
#pragma unroll
    for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int u = 0; u < 4; ++u) qraw[hf][u] = qpre[hf][u];
#else
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const u16* src = qkvb + (long long)(2 * tq + hf) * qkv_stride + (kp * 16 + 8 * e + g) * 64 + 4 * t;
#pragma unroll
        for (int u = 0; u < 4; ++u) qraw[hf][u] = *reinterpret_cast<const uint2*>(src + 16 * u);
    }
#endif
#if SCALED
#if V5QE
    score_c *= ksc_pre;
#else
    score_c *= __ldg(ksc);
#endif
#endif
    // the block's own keys/values (threads 0..63 of each warpgroup): token nj, KV head e, dims nd0..+8
    const int t128 = tid & 127, nj = (t128 >> 3) & 7, ne = e, nd0 = 8 * (t128 & 7);
    const bool nthr = t128 < 64;
#if V5MINI
    const bool has_new = s == NSPLIT - 1;
    const int np = seq + nj;
    const bool my_new = nthr && has_new;
#if V5OKR
    // V5OKR's own keys: lane L of warp tq takes token oj = 2 tq + L / 16, dims od0 .. od0 + 3 of KV head e
    const int oj = 2 * tq + (lane >> 4), od0 = 4 * (lane & 15);
#endif
    // the cache row index does not depend on seq: load it at entry, not after the RoPE (a cold trip before the
    // Q-tile barrier on the split that also runs the own-key step)
    long long nloc = 0;
#if V5OKR
#if V5QE
    nloc = nloc_pre;
    const uint2 kraw2 = kpre, vraw2 = vpre;  // loaded at entry on the same split (has_new = s == NSPLIT - 1)
#else
    uint2 kraw2 = make_uint2(0u, 0u), vraw2 = make_uint2(0u, 0u);
    if (has_new) {
        nloc = __ldg(cache_loc + (long long)b * 8 + oj);
        kraw2 = *reinterpret_cast<const uint2*>(qkvb + (long long)oj * qkv_stride + (HQ + kp * 2 + e) * 64 + od0);
        vraw2 = *reinterpret_cast<const uint2*>(qkvb + (long long)oj * qkv_stride + (HQ + HKV + kp * 2 + e) * 64 + od0);
    }
#endif
#else
    if (my_new) nloc = __ldg(cache_loc + (long long)b * 8 + nj);
#endif
#else
    const bool has_new = c1 > seq;
    const int np = seq + nj;
    const bool my_new = nthr && has_new && np >= c0 && np < c1;
#endif
#if !V5OKR
    uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = make_uint4(0u, 0u, 0u, 0u);
    if (has_new && nthr) {
        kraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + kp * 2 + ne) * 64 + nd0);
        vraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + HKV + kp * 2 + ne) * 64 + nd0);
    }
#endif

    // ---- queries: rows hf = 0, 1 (tokens 2 tq + hf) ----
#if ROPE
#if V5EXPI
    // theta^(-i/32) as 2^(i rl): one exp2f per pair instead of powf + a division (#786: the own-key prologue's 4
    // powf + 4 divisions + 4 sincosf on 64 threads per warpgroup held the Q-tile barrier for 1.3 us)
    const float rl = -log2f(theta) * 0.03125f;
#endif
    float rc[2], rsn[2];
    {
#if V5EXPI
        const float inv = exp2f((float)lane * rl);
#else
        const float inv = 1.0f / powf(theta, (float)(2 * lane) / 64.0f);
#endif
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) sincosf((float)(seq + 2 * tq + jj) * inv, &rsn[jj], &rc[jj]);
    }
#endif
    {
        u32 qa[2][4];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float x[16];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                x[4 * u] = bf2f(qraw[hf][u].x & 0xffff); x[4 * u + 1] = bf2f(qraw[hf][u].x >> 16);
                x[4 * u + 2] = bf2f(qraw[hf][u].y & 0xffff); x[4 * u + 3] = bf2f(qraw[hf][u].y >> 16);
            }
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
            for (int k = 0; k < 16; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int pr = 8 * (k >> 1) + 2 * t + (k & 1);
                const float cs = __shfl_sync(0xffffffffu, rc[hf], pr);
                const float sn = __shfl_sync(0xffffffffu, rsn[hf], pr);
                const float ev = x[2 * k], od = x[2 * k + 1];
                x[2 * k] = ev * cs - od * sn;
                x[2 * k + 1] = ev * sn + od * cs;
            }
#endif
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                qa[c][hf] = pack_e4(x[8 * c], x[8 * c + 1], x[8 * c + 2], x[8 * c + 3]);
                qa[c][2 + hf] = pack_e4(x[8 * c + 4], x[8 * c + 5], x[8 * c + 6], x[8 * c + 7]);
            }
        }
        // row m = 16 tq + 8 hf + g of warpgroup e's A tile; dims 32 c + 16 h + 4 t .. +3 = logical chunk 4 e + 2 c + h
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int mrow = 16 * tq + 8 * hf + g;
            const u32 rb = q_s + mrow * 128;
#pragma unroll
            for (int c = 0; c < 2; ++c)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int chunk = 4 * e + 2 * c + h;
                    sts32(rb + ((chunk ^ (mrow & 7)) << 4) + 4 * t, qa[c][2 * h + hf]);
                }
        }
    }
    // ---- the block's own keys and values: norm, RoPE, E4M3, store (patched into the stages later) ----
    uint2 kn8 = make_uint2(0u, 0u), vn8 = make_uint2(0u, 0u);
#if V5OKR
    {
        u32 kn4 = 0u, vn4 = 0u;
        if (has_new) {
            float x[4], v[4];
            x[0] = bf2f(kraw2.x & 0xffff); x[1] = bf2f(kraw2.x >> 16); x[2] = bf2f(kraw2.y & 0xffff); x[3] = bf2f(kraw2.y >> 16);
            v[0] = bf2f(vraw2.x & 0xffff); v[1] = bf2f(vraw2.x >> 16); v[2] = bf2f(vraw2.y & 0xffff); v[3] = bf2f(vraw2.y >> 16);
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) ss += x[k] * x[k];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            ss += __shfl_xor_sync(0xffffffffu, ss, 8);
            const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
            for (int k = 0; k < 4; ++k) x[k] *= rr;
#if ROPE
            // lane i of this warp holds frequency i's angles for tokens seq + 2 tq + jj in rc[jj], rsn[jj]
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int fi = (od0 >> 1) + k;
                const float ca = __shfl_sync(0xffffffffu, rc[0], fi), cb = __shfl_sync(0xffffffffu, rc[1], fi);
                const float sa = __shfl_sync(0xffffffffu, rsn[0], fi), sb = __shfl_sync(0xffffffffu, rsn[1], fi);
                const float cs = (lane >> 4) ? cb : ca, sn = (lane >> 4) ? sb : sa;
                const float ev = x[2 * k], od = x[2 * k + 1];
                x[2 * k] = ev * cs - od * sn;
                x[2 * k + 1] = ev * sn + od * cs;
            }
#endif
#if SCALED
            const float ks = __ldg(ksc), vs = __ldg(vsc);
#pragma unroll
            for (int k = 0; k < 4; ++k) { x[k] = x[k] / ks; v[k] = v[k] / vs; }
#endif
            kn4 = pack_e4(x[0], x[1], x[2], x[3]);
            vn4 = pack_e4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<u32*>(kc + nloc * ROWB + (kp * 2 + e) * 64 + od0) = kn4;
            *reinterpret_cast<u32*>(vc + nloc * ROWB + (kp * 2 + e) * 64 + od0) = vn4;
        }
        // every split writes the own-key tiles (zeros outside the last split), so no NaN reaches P x V
        sts32(mk_s + oj * 128 + (((4 * e + (od0 >> 4)) ^ (oj & 7)) << 4) + (od0 & 15), kn4);
        const u32 vq = mk_s + 1024 + e * 2048 + oj * 128 + (((od0 >> 3) ^ (oj & 7)) << 4) + 2 * (od0 & 7);
        sts64(vq, make_uint2(cv_lo(vn4), cv_hi(vn4)));
        sts64(vq + 1024, make_uint2(0u, 0u));
    }
#else
    if (has_new && nthr) {
        float x[8], v[8];
        const u32 kw[4] = {kraw.x, kraw.y, kraw.z, kraw.w}, vw[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x[2 * u] = bf2f(kw[u] & 0xffff); x[2 * u + 1] = bf2f(kw[u] >> 16);
            v[2 * u] = bf2f(vw[u] & 0xffff); v[2 * u + 1] = bf2f(vw[u] >> 16);
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ip = nd0 / 2 + k;
#if V5EXPI
            const float inv = exp2f((float)ip * rl);
#else
            const float inv = 1.0f / powf(theta, (float)(2 * ip) / 64.0f);
#endif
            float sn, cs;
            sincosf((float)np * inv, &sn, &cs);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
#if SCALED
        const float ks = __ldg(ksc), vs = __ldg(vsc);
#pragma unroll
        for (int k = 0; k < 8; ++k) { x[k] = x[k] / ks; v[k] = v[k] / vs; }
#endif
        kn8 = make_uint2(pack_e4(x[0], x[1], x[2], x[3]), pack_e4(x[4], x[5], x[6], x[7]));
        vn8 = make_uint2(pack_e4(v[0], v[1], v[2], v[3]), pack_e4(v[4], v[5], v[6], v[7]));
        if (my_new) {
#if V5MINI
            const long long loc = nloc;
#else
            const long long loc = cache_loc[(long long)b * 8 + nj];
#endif
            *reinterpret_cast<uint2*>(kc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = kn8;
            *reinterpret_cast<uint2*>(vc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = vn8;
        }
    }
#if V5MINI
    if (nthr) {  // every split writes the own-key tiles (zeros outside the last split), so no NaN reaches P x V
        sts64(mk_s + nj * 128 + (((4 * ne + ((tid & 7) >> 1)) ^ (nj & 7)) << 4) + 8 * (tid & 1), kn8);
        const u32 vq = mk_s + 1024 + ne * 2048 + nj * 128 + (((tid & 7) ^ (nj & 7)) << 4);
        sts128(vq, cv_lo(vn8.x), cv_hi(vn8.x), cv_lo(vn8.y), cv_hi(vn8.y));
        sts128(vq + 1024, 0u, 0u, 0u, 0u);
    }
#endif
#endif
    fence_async_smem();
    bar_named(1 + e, 128);  // this warpgroup's Q tile is written and visible to wgmma

    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    u32 pa[4][4];
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) pa[s2][0] = pa[s2][1] = pa[s2][2] = pa[s2][3] = 0u;
    const u32 qdesc_a = q_s + 64 * e;
#if V5SPEC
    float mus[2] = {0.f, 0.f};  // the exponent offset that goes with m (0 while a row has seen no key)
#endif
#if V5NOMAX == 7
    int dblk = -1;       // the block this warp dropped (P overflowed), rebuilt after the loop
    bool safe7 = false;  // max-first from then on
    volatile int park7[3];  // what the rebuild needs, kept out of the hot loop's registers
    park7[0] = lo + b0 * VB; park7[1] = c1; park7[2] = seq;
#endif
#if V5MINI && V5MPRE
#if V5NOMAX || !V5PVH
#error "mini is built on the max-tracked paths with pvh 1 (no nomax)"
#endif
    {  // the step's own 8 keys first (token j attends own keys 0..j): it needs no gather, so it runs while the
       // producer's first K/V block is still landing. m = -inf, l = 0, acc = 0 here, so there is nothing to rescale.
       // Every split runs it (no wgmma under a branch), masked off outside the last one. Its exact row max is the
       // first reference, so the lazy / spec loop after it starts from the same m as the plain one.
        float Sn[4];
        wg_qk8_ss(Sn, sw128_desc(qdesc_a), sw128_desc(mk_s + 64 * e));
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
            for (int ee = 0; ee < 2; ++ee)
                if (!(has_new && 2 * t + ee <= 2 * tq + hf)) Sn[2 * hf + ee] = NEG_INF;
        float mu[2];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float v = fmaxf(Sn[2 * hf], Sn[2 * hf + 1]);
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
            m[hf] = v * score_c;
            mu[hf] = (m[hf] == NEG_INF) ? 0.f : m[hf];
#if V5SPEC
            mus[hf] = mu[hf];
#endif
        }
        const float p0 = ex2(fmaf(Sn[0], score_c, -mu[0])), p1 = ex2(fmaf(Sn[1], score_c, -mu[0]));
        const float p2 = ex2(fmaf(Sn[2], score_c, -mu[1])), p3 = ex2(fmaf(Sn[3], score_c, -mu[1]));
        l[0] = p0 + p1;
        l[1] = p2 + p3;
        const u32 pn[4] = {pack_h2(p0, p1), pack_h2(p2, p3), 0u, 0u};
        wg_pv1_mn(acc, pn, sw128_desc(mk_s + 1024 + 2048 * e));
    }
#endif

#if V5TRIM
#if SK != NV || V5NOMAX != 7 || V5MINI || WINDOW > 0
#error "V5TRIM is written for the nomax 7 full-layer loop with SK == NV"
#endif
    // the loop's bookkeeping as counters and block-index thresholds: stage st = i % SK with parity ph = (i / SK) & 1,
    // blocks i >= i_need reach past c1 or seq (masked), blocks i >= i_pblk hold this step's own keys
#if !(V5UNR & 2)
    int st = 0;
#endif
    u32 ph = 0u;
    const int i_need = (min(c1, seq) - lo) / VB - b0;
    const int i_pblk = has_new ? (seq - lo) / VB - b0 : 0x7fffffff;
    bool slow7 = true;  // safe7, or a row of this warp that has seen no key yet: the max-first path
#endif
#if V5UNR & 2
#if !V5TRIM
#error "V5UNR is built on V5TRIM (SK == NV)"
#endif
    // unrolled by SK: in each copy the stage st is a constant, so its ring, mbarrier and descriptor addresses are
    // fixed offsets, and only the parity ph is carried (flipped once per SK blocks)
    for (int i0 = 0; i0 < n; i0 += SK) {
#pragma unroll
    for (int st = 0; st < SK; ++st) {
    const int i = i0 + st;
    if (i < n) {
#else
    for (int i = 0; i < n; ++i) {
#endif
#if V5TRIM
        const int vs = st;
        mbar_wait(BFULL(st), ph);
#if V5LZ
        if (i == 0) fence_async_smem();  // the producer did not fence block 0 after it landed
#endif
#else
        const int st = i % SK, vs = i % NV;
        mbar_wait(BFULL(st), (i / SK) & 1);
#if V5LZ
        if (i == 0) fence_async_smem();  // the producer did not fence block 0 after it landed
#endif
#endif
        const u32 kst = ring_s + st * 8192;
        const u32 vt_h = vt_s + vs * 16384 + e * 8192;
#if V5TRIM
        const bool pblk = i >= i_pblk;
#else
        const int pos0 = lo + (b0 + i) * VB;
        const bool pblk = !V5MINI && has_new && pos0 + VB > seq;  // the block holds this step's own keys: patch them in
        const bool pme = my_new && np >= pos0 && np < pos0 + VB;
        const int ks = np - pos0;
#endif
        if (pblk) {
#if V5TRIM
            const int pos0 = lo + (b0 + i) * VB;
            const bool pme = my_new && np >= pos0 && np < pos0 + VB;
            const int ks = np - pos0;
#endif
            if (pme) {
                const int q16 = 4 * ne + ((tid & 7) >> 1), within = 8 * (tid & 1);
                sts64(kst + ks * 128 + ((q16 ^ (ks & 7)) << 4) + within, kn8);
            }
            fence_async_smem();
            bar_named(1 + e, 128);
        }
#if V5TRIM
        const bool need = i >= i_need;
#else
        bool need = (pos0 + VB > c1) || (pos0 + VB > seq);
#endif
#if WINDOW > 0
        need = need || (pos0 < seq + 8 - WINDOW);
#endif
        float S[VNT][4];
#if V5UNR & 4
        wg_qk_ss_lo(S, sw128_desc(qdesc_a), sw128_lo(kst + 64 * e));
#else
        wg_qk_ss(S, sw128_desc(qdesc_a), sw128_desc(kst + 64 * e));
#endif
        if (lane == 0) mbar_arrive(BKEMP(st));
        reg_fence(S);
        reg_fence(acc);
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2)
            asm volatile("" : "+r"(pa[s2][0]), "+r"(pa[s2][1]), "+r"(pa[s2][2]), "+r"(pa[s2][3]));
        if (need) {
#if V5TRIM
            const int pos0 = lo + (b0 + i) * VB;
#endif
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                    for (int ee = 0; ee < 2; ++ee) {
                        const int p = pos0 + 8 * kt + 2 * t + ee;
                        const int j = 2 * tq + hf;
                        bool ok = (p < c1) && (p <= seq + j);
#if WINDOW > 0
                        ok = ok && (p > seq + j - WINDOW);
#endif
                        if (!ok) S[kt][2 * hf + ee] = NEG_INF;
                    }
        }
#if V5NOMAX >= 6 && (V5PVH || !V5SPEC)
#error "nomax 6/7 are built on spec 1, pvh 0"
#endif
#if V5NOMAX == 7 && V5E2I
#error "nomax 7 rebuilds with unscaled E4M3 V"
#endif
#if V5NOMAX < 6
        float mx[2] = {NEG_INF, NEG_INF};
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            mx[0] = fmaxf(mx[0], fmaxf(S[kt][0], S[kt][1]));
            mx[1] = fmaxf(mx[1], fmaxf(S[kt][2], S[kt][3]));
        }
        bool any_rescale = false;
        float al[2], mu[2];
#if V5SPEC
        // lazy rescale without the quad reductions in the common case: each thread checks its own 16 scores per row
        // against the reference max; only a warp with a jump somewhere reduces over the quad and moves the max
        al[0] = al[1] = 1.0f;
        if (__any_sync(0xffffffffu, (mx[0] * score_c > m[0] + (float)V5LAZY) || (mx[1] * score_c > m[1] + (float)V5LAZY))) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float v = mx[hf];
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
                const float vsc = v * score_c;
                const bool up = vsc > m[hf] + (float)V5LAZY;
                const float mn = up ? vsc : m[hf];
                const float muv = (mn == NEG_INF) ? 0.f : mn;
                if (up) al[hf] = ex2(m[hf] - muv);
                any_rescale |= up;
                m[hf] = mn;
                mus[hf] = muv;
            }
        }
        mu[0] = mus[0]; mu[1] = mus[1];
#else
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float v = mx[hf];
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
#if V5LAZY
            // lazy rescale (exact): the reference max moves only when the block max exceeds it by more than V5LAZY
            // (log2 units), so P <= 2^V5LAZY (fine in FP16) and acc is rescaled only on those rare jumps
            const float vsc = v * score_c;
            const bool up = vsc > m[hf] + (float)V5LAZY;
            const float mn = up ? vsc : m[hf];
            mu[hf] = (mn == NEG_INF) ? 0.f : mn;
            al[hf] = up ? ex2(m[hf] - mu[hf]) : 1.0f;
            any_rescale |= up;
#else
            const float mn = fmaxf(m[hf], v * score_c);
            mu[hf] = (mn == NEG_INF) ? 0.f : mn;
            al[hf] = ex2(m[hf] - mu[hf]);
            any_rescale |= (al[hf] != 1.0f);
#endif
            m[hf] = mn;
        }
#endif
#endif
#if V5PVH
        // rescale first; P of keys 0..31 goes to the tensor cores while keys 32..63's exponentials are computed
        if (__any_sync(0xffffffffu, any_rescale)) {
#pragma unroll
            for (int i2 = 0; i2 < 8; ++i2) {
                acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
                acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
            }
        }
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mu[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mu[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mu[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mu[1])); ps1 += S[kt][3];
        }
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            pa[s2][0] = pack_h2(S[2 * s2][0], S[2 * s2][1]);
            pa[s2][1] = pack_h2(S[2 * s2][2], S[2 * s2][3]);
            pa[s2][2] = pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]);
            pa[s2][3] = pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]);
        }
        mbar_wait(BVFUL(vs), (i / NV) & 1);
        if (pblk) {
            if (pme) sts128(vt_h + ks * 128 + (((tid & 7) ^ (ks & 7)) << 4), cv_lo(vn8.x), cv_hi(vn8.x), cv_lo(vn8.y), cv_hi(vn8.y));
            fence_async_smem();
            bar_named(1 + e, 128);
        }
        const unsigned long long vdesc = sw128_desc(vt_h);
        wg_pv_half(acc, pa[0], pa[1], vdesc);
#pragma unroll
        for (int kt = 4; kt < 8; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mu[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mu[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mu[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mu[1])); ps1 += S[kt][3];
        }
#pragma unroll
        for (int s2 = 2; s2 < 4; ++s2) {
            pa[s2][0] = pack_h2(S[2 * s2][0], S[2 * s2][1]);
            pa[s2][1] = pack_h2(S[2 * s2][2], S[2 * s2][3]);
            pa[s2][2] = pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]);
            pa[s2][3] = pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]);
        }
        wg_pv_half(acc, pa[2], pa[3], vdesc + 256);
        l[0] = l[0] * al[0] + ps0;
        l[1] = l[1] * al[1] + ps1;
        wg_wait_acc_pa(acc, pa);
#else
#if V5NOMAX >= 6
        // No block max in the common case: P = 2^(s c - mu) in place; a per-thread sum <= 2^15 proves every P <= 2^15.
        // Otherwise the warp takes the max of its P values per row and moves the reference up by k = floor(log2
        // max P), scaling this block's P, the row sum, acc and l by the exact power of two 2^-k (no QK redo).
        float al[2] = {1.0f, 1.0f};
        bool any_rescale = false;
        #if V5NOMAX == 7
#if V5TRIM
        const bool fresh = pblk || slow7;
#else
        const bool fresh = pblk || safe7 || __any_sync(0xffffffffu, (m[0] == NEG_INF) || (m[1] == NEG_INF));
#endif
#else
        const bool fresh = __any_sync(0xffffffffu, (m[0] == NEG_INF) || (m[1] == NEG_INF));
#endif
        if (fresh) {
            float mx[2] = {NEG_INF, NEG_INF};
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt) {
                mx[0] = fmaxf(mx[0], fmaxf(S[kt][0], S[kt][1]));
                mx[1] = fmaxf(mx[1], fmaxf(S[kt][2], S[kt][3]));
            }
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float v = mx[hf];
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
                const float vsc = v * score_c;
                const bool up = vsc > m[hf] + (float)V5LAZY;
                const float mn = up ? vsc : m[hf];
                const float muv = (mn == NEG_INF) ? 0.f : mn;
                if (up) al[hf] = ex2(m[hf] - muv);
                any_rescale |= up;
                m[hf] = mn;
                mus[hf] = muv;
            }
#if V5TRIM
            slow7 = safe7 || __any_sync(0xffffffffu, (m[0] == NEG_INF) || (m[1] == NEG_INF));
            if (__any_sync(0xffffffffu, any_rescale)) {
#pragma unroll
                for (int i2 = 0; i2 < 8; ++i2) {
                    acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
                    acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
                }
            }
#endif
        }
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mus[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mus[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mus[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mus[1])); ps1 += S[kt][3];
        }
        if (!fresh && __any_sync(0xffffffffu, (ps0 > (float)(V5NMT)) || (ps1 > (float)(V5NMT)))) {
            float pm0 = 0.f, pm1 = 0.f;
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt) {
                pm0 = fmaxf(pm0, fmaxf(S[kt][0], S[kt][1]));
                pm1 = fmaxf(pm1, fmaxf(S[kt][2], S[kt][3]));
            }
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 1));
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 2));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 1));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 2));
#if V5NOMAX == 7
            if (V5RCALL || __any_sync(0xffffffffu, !(pm0 <= (float)(V5CAT)) || !(pm1 <= (float)(V5CAT)))) {
                // P near or past the FP32 range (V5RCALL: test hook). Drop this block's P for now: it is rebuilt
                // exactly after the loop; from here on this warp takes the max-first path, so it drops at most one
#pragma unroll
                for (int kt = 0; kt < VNT; ++kt)  // in place (an assigned constant makes ptxas spill the hot loop)
                    asm volatile("and.b32 %0, %0, 0;\n\tand.b32 %1, %1, 0;\n\tand.b32 %2, %2, 0;\n\tand.b32 %3, %3, 0;"
                                 : "+f"(S[kt][0]), "+f"(S[kt][1]), "+f"(S[kt][2]), "+f"(S[kt][3]));
                asm volatile("and.b32 %0, %0, 0;\n\tand.b32 %1, %1, 0;" : "+f"(ps0), "+f"(ps1));
                dblk = i;
                safe7 = true;
#if V5TRIM
                slow7 = true;
#endif
            } else {
#endif
            const int k0 = min((__float_as_int(pm0) >> 23) - 127, 126), k1 = min((__float_as_int(pm1) >> 23) - 127, 126);
            const bool u0 = pm0 > 256.f, u1 = pm1 > 256.f;
            const float s0 = u0 ? __int_as_float((127 - k0) << 23) : 1.0f, s1 = u1 ? __int_as_float((127 - k1) << 23) : 1.0f;
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt) {
                S[kt][0] *= s0; S[kt][1] *= s0; S[kt][2] *= s1; S[kt][3] *= s1;
            }
            ps0 *= s0; ps1 *= s1;
            if (u0) { al[0] = s0; mus[0] += (float)k0; m[0] = mus[0]; }
            if (u1) { al[1] = s1; mus[1] += (float)k1; m[1] = mus[1]; }
            any_rescale |= u0 || u1;
#if V5TRIM
            if (__any_sync(0xffffffffu, u0 || u1)) {
#pragma unroll
                for (int i2 = 0; i2 < 8; ++i2) {
                    acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
                    acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
                }
            }
#endif
#if V5NOMAX == 7
            }
#endif
        }
#else
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mu[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mu[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mu[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mu[1])); ps1 += S[kt][3];
        }
#endif
        l[0] = l[0] * al[0] + ps0;
        l[1] = l[1] * al[1] + ps1;
#if !V5TRIM  // V5TRIM rescales acc inside the two branches that can move the reference
        if (__any_sync(0xffffffffu, any_rescale)) {
#pragma unroll
            for (int i2 = 0; i2 < 8; ++i2) {
                acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
                acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
            }
        }
#endif
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            pa[s2][0] = pack_h2(S[2 * s2][0], S[2 * s2][1]);
            pa[s2][1] = pack_h2(S[2 * s2][2], S[2 * s2][3]);
            pa[s2][2] = pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]);
            pa[s2][3] = pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]);
        }
#if V5TRIM
        mbar_wait(BVFUL(st), ph);
#else
        mbar_wait(BVFUL(vs), (i / NV) & 1);
#endif
        if (pblk) {
#if V5TRIM
            const int pos0 = lo + (b0 + i) * VB;
            const bool pme = my_new && np >= pos0 && np < pos0 + VB;
            const int ks = np - pos0;
#endif
            if (pme) sts128(vt_h + ks * 128 + (((tid & 7) ^ (ks & 7)) << 4), cv_lo(vn8.x), cv_hi(vn8.x), cv_lo(vn8.y), cv_hi(vn8.y));
            fence_async_smem();
            bar_named(1 + e, 128);
        }
#if V5UNR & 4
        wg_pv_sync_mn_lo(acc, pa, sw128_lo(vt_h));
#else
        wg_pv_sync_mn(acc, pa, sw128_desc(vt_h));
#endif
#endif
        if (lane == 0) mbar_arrive(BVEMP(vs));
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2)
            asm volatile("" : "+r"(pa[s2][0]), "+r"(pa[s2][1]), "+r"(pa[s2][2]), "+r"(pa[s2][3]));
#if V5UNR & 2
    }  // i < n
    }  // st
    ph ^= 1u;
    }
#else
#if V5TRIM
        if (++st == SK) { st = 0; ph ^= 1u; }
#endif
    }
#endif
#if V5MINI && !V5MPRE
#if V5SPEC || V5LAZY || V5NOMAX || !V5PVH
#error "mini is built on the plain max path (pvh 1, no lazy / spec / nomax)"
#endif
    {  // the step's own 8 keys (token j attends own keys 0..j); every split runs it, masked off outside the last one
        float Sn[4];
        wg_qk8_ss(Sn, sw128_desc(qdesc_a), sw128_desc(mk_s + 64 * e));
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
            for (int ee = 0; ee < 2; ++ee)
                if (!(has_new && 2 * t + ee <= 2 * tq + hf)) Sn[2 * hf + ee] = NEG_INF;
        const float mxa[2] = {fmaxf(Sn[0], Sn[1]), fmaxf(Sn[2], Sn[3])};
        float al[2], mu[2];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float v = mxa[hf];
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
            const float mn = fmaxf(m[hf], v * score_c);
            mu[hf] = (mn == NEG_INF) ? 0.f : mn;
            al[hf] = ex2(m[hf] - mu[hf]);
            m[hf] = mn;
        }
#pragma unroll
        for (int i2 = 0; i2 < 8; ++i2) {
            acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
            acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
        }
        const float p0 = ex2(fmaf(Sn[0], score_c, -mu[0])), p1 = ex2(fmaf(Sn[1], score_c, -mu[0]));
        const float p2 = ex2(fmaf(Sn[2], score_c, -mu[1])), p3 = ex2(fmaf(Sn[3], score_c, -mu[1]));
        l[0] = l[0] * al[0] + (p0 + p1);
        l[1] = l[1] * al[1] + (p2 + p3);
        const u32 pn[4] = {pack_h2(p0, p1), pack_h2(p2, p3), 0u, 0u};
        wg_pv1_mn(acc, pn, sw128_desc(mk_s + 1024 + 2048 * e));
    }
#endif
#if V5NOMAX == 7
    if (dblk >= 0) {  // warp-uniform
        // the block this warp dropped, rebuilt exactly: FP32 scores from the E4M3 Q tile and the keys' cache rows,
        // FP32 P, E4M3 V from the cache (the block holds none of this step's own keys: those take the max-first path).
        // Indices are re-derived here so that none of them occupies a register through the hot loop.
        u32 tx, by_, bz_;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tx));
        asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(by_));
        asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(bz_));
        const int ln = tx & 31, gg = ln >> 2, tt = ln & 3, wq = (tx >> 5) & 3;
        const int pos0 = park7[0] + dblk * VB, c1x = park7[1], seqx = park7[2];
#if V5RAMP
        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(by_));
#elif V5ORD
        by_ = lds32u(((smem_u32(smem) + 1023u) & ~1023u) + SK * 16384 + NV * 16384 + 8192 + 248);
#endif
        const int* ptbx = pt + (long long)by_ * pt_stride;
        const int kvh = bz_ * 2 + e;
        const u32 qsx = qdesc_a - 64 * e;
        float S[VNT][4];  // runtime-indexed: local memory (this path is cold)
#pragma unroll 1
        for (int el = 0; el < 32; ++el) {
                const int kt = el >> 2, x = el & 3;
                const int hf = x >> 1, ee = x & 1;
                const int p = pos0 + 8 * kt + 2 * tt + ee;
                const int j = 2 * wq + hf;
                bool ok = (p < c1x) && (p <= seqx + j);
#if WINDOW > 0
                ok = ok && (p > seqx + j - WINDOW);
#endif
                float sv = NEG_INF;
                if (ok) {
                    const int row = 16 * wq + 8 * hf + gg;
                    const u32* kr = reinterpret_cast<const u32*>(kc + (size_t)(u32)row_of(ptbx, p) * ROWB + kvh * 64);
                    const u32 qb = qsx + row * 128;
                    float a = 0.f;
#pragma unroll 1
                    for (int c = 0; c < 16; ++c) {  // dims 4c .. 4c + 3: Q chunk 4e + c / 4, bytes 4 (c % 4) ..
                        float qf[4], kf[4];
                        e4x4f(lds32u(qb + (((4 * e + (c >> 2)) ^ (row & 7)) << 4) + 4 * (c & 3)), qf);
                        e4x4f(kr[c], kf);
                        a = fmaf(qf[0], kf[0], a); a = fmaf(qf[1], kf[1], a);
                        a = fmaf(qf[2], kf[2], a); a = fmaf(qf[3], kf[3], a);
                    }
                    sv = a;
                }
                S[kt][x] = sv;
        }
        float al[2] = {1.0f, 1.0f}, mx[2] = {NEG_INF, NEG_INF};
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            mx[0] = fmaxf(mx[0], fmaxf(S[kt][0], S[kt][1]));
            mx[1] = fmaxf(mx[1], fmaxf(S[kt][2], S[kt][3]));
        }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float v = mx[hf];
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
            const float vsc = v * score_c;
            const bool up = vsc > m[hf] + (float)V5LAZY;
            const float mn = up ? vsc : m[hf];
            const float muv = (mn == NEG_INF) ? 0.f : mn;
            if (up) al[hf] = ex2(m[hf] - muv);
            m[hf] = mn;
            mus[hf] = muv;
        }
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mus[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mus[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mus[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mus[1])); ps1 += S[kt][3];
        }
        l[0] = l[0] * al[0] + ps0;
        l[1] = l[1] * al[1] + ps1;
#pragma unroll
        for (int i2 = 0; i2 < 8; ++i2) {
            acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
            acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
        }
        // P x V: quad lane 4 g + (k % 8) / 2 holds P[row][k] in slot (k / 8, 2 hf + k % 2); acc[j2][2 hf + ee] is
        // row 16 tq + 8 hf + g, dim 8 j2 + 2 t + ee
#pragma unroll 1
        for (int k = 0; k < 64; ++k) {
            const int src = (ln & ~3) | ((k & 7) >> 1);
            const float p0 = __shfl_sync(0xffffffffu, S[k >> 3][k & 1], src);
            const float p1 = __shfl_sync(0xffffffffu, S[k >> 3][2 + (k & 1)], src);
            // V is read by position, never by P's value: every key either row may attend (inside the cache, causal, in
            // the window) is read even when its P rounded to 0; keys outside the cache are never read
            const int pk = pos0 + k;
            bool vok = (pk < c1x) && (pk <= seqx + 2 * wq + 1);
#if WINDOW > 0
            vok = vok && (pk > seqx + 2 * wq - WINDOW);
#endif
            if (vok) {  // warp-uniform
                const u8* vr = vc + (size_t)(u32)row_of(ptbx, pos0 + k) * ROWB + kvh * 64 + 2 * tt;
#pragma unroll
                for (int j2 = 0; j2 < 8; ++j2) {
                    float vf[2];
                    e4x2f(*reinterpret_cast<const u16*>(vr + 8 * j2), vf);
                    acc[j2][0] = fmaf(p0, vf[0], acc[j2][0]); acc[j2][1] = fmaf(p0, vf[1], acc[j2][1]);
                    acc[j2][2] = fmaf(p1, vf[0], acc[j2][2]); acc[j2][3] = fmaf(p1, vf[1], acc[j2][3]);
                }
            }
        }
    }
#endif
#if V5NOMAX == 7
    {  // the epilogue's indices re-derived as well, so they need no register through the loop and the rebuild
    u32 tx3, bx3, by3, bz3;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tx3));
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(bx3));
    asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(by3));
    asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(bz3));
#if V5ORD
    by3 = lds32u(((smem_u32(smem) + 1023u) & ~1023u) + SK * 16384 + NV * 16384 + 8192 + 248);
#endif
#if V5RAMP
    const int s = by3, b = bx3, kp = bz3, g = (tx3 & 31) >> 2, t = tx3 & 3, tq = (tx3 >> 5) & 3;
#else
    const int s = bx3, b = by3, kp = bz3, g = (tx3 & 31) >> 2, t = tx3 & 3, tq = (tx3 >> 5) & 3;
#endif
#endif
#if V5E2I
#pragma unroll
    for (int i2 = 0; i2 < 8; ++i2) { acc[i2][0] *= 256.f; acc[i2][1] *= 256.f; acc[i2][2] *= 256.f; acc[i2][3] *= 256.f; }
#endif
    const long long base = ((long long)(b * KP + kp) * NSPLIT + s) * 128;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        float lt = l[hf];
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        const int j = 2 * tq + hf;
        const long long row = base + (8 * e + g) * 8 + j;
#if V5L2 & 2
        const unsigned long long opol = pol_evict_last();
#pragma unroll
        for (int j2 = 0; j2 < 8; ++j2)
            stg2h(part_o + row * 64 + 8 * j2 + 2 * t, acc[j2][2 * hf], acc[j2][2 * hf + 1], opol);
#else
#pragma unroll
        for (int j2 = 0; j2 < 8; ++j2)
            *reinterpret_cast<float2*>(part_o + row * 64 + 8 * j2 + 2 * t) = make_float2(acc[j2][2 * hf], acc[j2][2 * hf + 1]);
#endif
        if (t == 0) { part_m[row] = m[hf]; part_l[row] = lt; }
    }
#if V5NOMAX == 7
    }
#endif
#if V5UNI
    };
#if V5HEAD
    if (eh == 0) consumer(0); else consumer(1);
#else
    if (warp < 4) consumer(0); else consumer(1);
#endif
#else
    }
#endif
}
#undef BFULL
#undef BKEMP
#undef BVEMP
#undef BVFUL
#endif

// ======================= verify v3 (q_len 8): v2 + PV on wgmma =======================
// Warpgroup e (warps 4e..4e+3) owns KV head e: 64 rows = 8 heads x 8 tokens, warp w % 4 holds rows
// 16 (w % 4) .. +15 exactly as wgmma's m64 A/D fragments expect. Each 64-key block: QK with mma.sync E4M3,
// online softmax in FP32, P in FP16 registers as wgmma's A; V is converted E4M3 -> FP16 once per CTA
// into a transposed (dim-major, 128B-swizzled) tile that wgmma reads as B (K-major).
#ifdef V3
#define VB 64
#define VNT 8
#define VSTAGE (2 * VB * 128)
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ unsigned long long sw128_desc(u32 addr) {
    return (unsigned long long)((addr >> 4) & 0x3FFFu) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0(float (&d)[8][4]) {
    asm volatile("wgmma.wait_group.sync.aligned 0;"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        :: "memory");
}
__device__ __forceinline__ void wg_pv(float (&d)[8][4], u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
extern "C" __global__ void __launch_bounds__(256, VMINB) attn_verify3(
    const u16* __restrict__ qkv, u8* __restrict__ kc, u8* __restrict__ vc, const int* __restrict__ pt,
    const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int qkv_stride, int pt_stride, float score_c, float theta)
{
    extern __shared__ __align__(128) u8 smem[];
    const int s = blockIdx.x, b = blockIdx.y, kp = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = warp >> 2, tq = warp & 3;
    const int seq = __ldg(seq_lens + b);
    const u16* qkvb = qkv + (long long)b * 8 * qkv_stride;

    uint4 qraw[2][2];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const uint4* src = reinterpret_cast<const uint4*>(
            qkvb + (long long)(2 * tq + hf) * qkv_stride + (kp * 16 + 8 * e + g) * 64 + 16 * t);
        qraw[hf][0] = src[0];
        qraw[hf][1] = src[1];
    }
    const int hi = seq + 8;
    int lo = 0;
#if WINDOW > 0
    lo = max(seq - (WINDOW - 1), 0);
#endif
    const int nblk = (hi - lo + VB - 1) / VB;
    const int bper = (nblk + NSPLIT - 1) / NSPLIT;
    const int b0 = s * bper;
    const int b1 = min(b0 + bper, nblk);
    const int c0 = lo + b0 * VB;
    const int c1 = min(lo + b1 * VB, hi);
    const int n = max(b1 - b0, 0);
    const int* ptb = pt + (long long)b * pt_stride;
#if SCALED
    score_c *= __ldg(ksc);
#endif
    // the block's own keys/values (threads 0..127): token nj, KV head ne, dims nd0..+8
    const int nj = (tid >> 4) & 7, ne = (tid >> 3) & 1, nd0 = 8 * (tid & 7);
    const bool has_new = c1 > seq;
    const int np = seq + nj;
    const bool my_new = tid < 128 && has_new && np >= c0 && np < c1;
    uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = make_uint4(0u, 0u, 0u, 0u);
    if (has_new && tid < 128) {
        kraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + kp * 2 + ne) * 64 + nd0);
        vraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + HKV + kp * 2 + ne) * 64 + nd0);
    }

    const u32 ring_s = (smem_u32(smem) + 1023u) & ~1023u;
    const u32 vt_s = ring_s + STAGES * VSTAGE;  // FP16 V^T: [2 heads][64 dims][64 keys], 128B-swizzled rows
    const u8* kbase = kc + kp * 128;
    const u8* vbase = vc + kp * 128;
    constexpr int KK = VB / 32;  // keys per thread per stage
    auto load_idx = [&](int i, int kk) -> int {
        const int p = lo + (b0 + i) * VB + (tid >> 3) + 32 * kk;
        return (i < n && p < c1) ? row_of(ptb, p) : 0;
    };
    auto issue = [&](int i, const int* idx) {
        const u32 kst = ring_s + (i % STAGES) * VSTAGE;
        const u32 vst = kst + VB * 128;
        const int q = tid & 7;
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
            const int key = (tid >> 3) + 32 * kk;
            const long long row = idx[kk];
            cp16(kst + key * 128 + ((q ^ (4 * (key & 1))) << 4), kbase + row * ROWB + q * 16);
            cp16(vst + key * 128 + ((q ^ ((key >> 3) & 7)) << 4), vbase + row * ROWB + q * 16);
        }
    };
    int idx_pro[STAGES - 1][KK];
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i)
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) idx_pro[i][kk] = load_idx(i, kk);
    int idxq[PF][KK];
#pragma unroll
    for (int d = 0; d < PF; ++d)
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) idxq[d][kk] = load_idx(STAGES - 1 + d, kk);
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < n) issue(i, idx_pro[i]);
        cp_commit();
    }

    // ---- queries: rows hf = 0, 1 (tokens 2 tq + hf) ----
#if ROPE
    float rc[2], rsn[2];
    {
        const float inv = 1.0f / powf(theta, (float)(2 * lane) / 64.0f);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) sincosf((float)(seq + 2 * tq + jj) * inv, &rsn[jj], &rc[jj]);
    }
#endif
    u32 qa[2][4];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        float x[16];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const u32 ws[4] = {qraw[hf][k].x, qraw[hf][k].y, qraw[hf][k].z, qraw[hf][k].w};
#pragma unroll
            for (int u = 0; u < 4; ++u) { x[8 * k + 2 * u] = bf2f(ws[u] & 0xffff); x[8 * k + 2 * u + 1] = bf2f(ws[u] >> 16); }
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 16; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float cs = __shfl_sync(0xffffffffu, rc[hf], 8 * t + k);
            const float sn = __shfl_sync(0xffffffffu, rsn[hf], 8 * t + k);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            qa[c][hf] = pack_e4(x[8 * c], x[8 * c + 1], x[8 * c + 2], x[8 * c + 3]);
            qa[c][2 + hf] = pack_e4(x[8 * c + 4], x[8 * c + 5], x[8 * c + 6], x[8 * c + 7]);
        }
    }

    // ---- the block's own keys and values: norm, RoPE, E4M3, store (patched into the ring later) ----
    uint2 kn8 = make_uint2(0u, 0u), vn8 = make_uint2(0u, 0u);
    if (has_new && tid < 128) {
        float x[8], v[8];
        const u32 kw[4] = {kraw.x, kraw.y, kraw.z, kraw.w}, vw[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x[2 * u] = bf2f(kw[u] & 0xffff); x[2 * u + 1] = bf2f(kw[u] >> 16);
            v[2 * u] = bf2f(vw[u] & 0xffff); v[2 * u + 1] = bf2f(vw[u] >> 16);
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ip = nd0 / 2 + k;
            const float inv = 1.0f / powf(theta, (float)(2 * ip) / 64.0f);
            float sn, cs;
            sincosf((float)np * inv, &sn, &cs);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
#if SCALED
        const float ks = __ldg(ksc), vs = __ldg(vsc);
#pragma unroll
        for (int k = 0; k < 8; ++k) { x[k] = x[k] / ks; v[k] = v[k] / vs; }
#endif
        kn8 = make_uint2(pack_e4(x[0], x[1], x[2], x[3]), pack_e4(x[4], x[5], x[6], x[7]));
        vn8 = make_uint2(pack_e4(v[0], v[1], v[2], v[3]), pack_e4(v[4], v[5], v[6], v[7]));
        if (my_new) {
            const long long loc = cache_loc[(long long)b * 8 + nj];
            *reinterpret_cast<uint2*>(kc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = kn8;
            *reinterpret_cast<uint2*>(vc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = vn8;
        }
    }

    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }

    for (int i = 0; i < n; ++i) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        const int ii = i + STAGES - 1;
        if (ii < n) issue(ii, idxq[0]);
        cp_commit();
#pragma unroll
        for (int d = 0; d < PF - 1; ++d)
#pragma unroll
            for (int kk = 0; kk < KK; ++kk) idxq[d][kk] = idxq[d + 1][kk];
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) idxq[PF - 1][kk] = load_idx(ii + PF, kk);

        const u32 kst = ring_s + (i % STAGES) * VSTAGE;
        const u32 vst = kst + VB * 128;
        const int pos0 = lo + (b0 + i) * VB;
        if (has_new && pos0 + VB > seq) {
            if (my_new && np >= pos0 && np < pos0 + VB) {
                const int ks = np - pos0;
                const int q16 = 4 * ne + ((tid & 7) >> 1), within = 8 * (tid & 1);
                sts64(kst + ks * 128 + ((q16 ^ (4 * (ks & 1))) << 4) + within, kn8);
                sts64(vst + ks * 128 + ((q16 ^ ((ks >> 3) & 7)) << 4) + within, vn8);
            }
            __syncthreads();
        }
        bool need = (pos0 + VB > c1) || (pos0 + VB > seq);
#if WINDOW > 0
        need = need || (pos0 < seq + 8 - WINDOW);
#endif

        {   // V (E4M3, [key][128 B]) -> V^T (FP16): thread = 8 keys x 4 dims of one head
            const int kg = tid & 7, dg = (tid >> 3) & 15, he = tid >> 7;
            const int q = 4 * he + (dg >> 2);
            const u32 src = vst + 8 * kg * 128 + ((q ^ kg) << 4) + 4 * (dg & 3);
            u32 w[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w[j]) : "r"(src + j * 128));
            u32 o[4][4];  // [dim i][key pair]
#pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                const u32 lo = __byte_perm(w[2 * jp], w[2 * jp + 1], 0x5140), hi = __byte_perm(w[2 * jp], w[2 * jp + 1], 0x7362);
                o[0][jp] = e2h(lo); o[1][jp] = e2h(lo >> 16); o[2][jp] = e2h(hi); o[3][jp] = e2h(hi >> 16);
            }
#pragma unroll
            for (int i2 = 0; i2 < 4; ++i2) {
                const int R = 64 * he + 4 * dg + i2;
                const u32 dst = vt_s + (R >> 3) * 1024 + (R & 7) * 128 + ((kg ^ (R & 7)) << 4);
                asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(dst), "r"(o[i2][0]), "r"(o[i2][1]), "r"(o[i2][2]), "r"(o[i2][3]));
            }
            fence_async_smem();
        }
        float S[VNT][4];
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            const int key = 8 * kt + g;
            const uint4 kb = lds128(kst + key * 128 + (((4 * e + t) ^ (4 * (g & 1))) << 4));
            S[kt][0] = S[kt][1] = S[kt][2] = S[kt][3] = 0.f;
            mma_fp8(S[kt], qa[0], kb.x, kb.y);
            mma_fp8(S[kt], qa[1], kb.z, kb.w);
        }
        if (need) {
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                    for (int ee = 0; ee < 2; ++ee) {
                        const int p = pos0 + 8 * kt + 2 * t + ee;
                        const int j = 2 * tq + hf;
                        bool ok = (p < c1) && (p <= seq + j);
#if WINDOW > 0
                        ok = ok && (p > seq + j - WINDOW);
#endif
                        if (!ok) S[kt][2 * hf + ee] = NEG_INF;
                    }
        }
        float mx[2] = {NEG_INF, NEG_INF};
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            mx[0] = fmaxf(mx[0], fmaxf(S[kt][0], S[kt][1]));
            mx[1] = fmaxf(mx[1], fmaxf(S[kt][2], S[kt][3]));
        }
        bool any_rescale = false;
        float al[2], mu[2];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float v = mx[hf];
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
            const float mn = fmaxf(m[hf], v * score_c);
            mu[hf] = (mn == NEG_INF) ? 0.f : mn;
            al[hf] = ex2(m[hf] - mu[hf]);
            any_rescale |= (al[hf] != 1.0f);
            m[hf] = mn;
        }
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mu[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mu[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mu[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mu[1])); ps1 += S[kt][3];
        }
        l[0] = l[0] * al[0] + ps0;
        l[1] = l[1] * al[1] + ps1;
        if (__any_sync(0xffffffffu, any_rescale)) {
#pragma unroll
            for (int i2 = 0; i2 < 8; ++i2) {
                acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
                acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
            }
        }
        u32 pa[4][4];
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            pa[s2][0] = pack_h2(S[2 * s2][0], S[2 * s2][1]);
            pa[s2][1] = pack_h2(S[2 * s2][2], S[2 * s2][3]);
            pa[s2][2] = pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]);
            pa[s2][3] = pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]);
        }
        bar_named(1 + e, 128);  // this head's V^T is written and visible to the async proxy
        wg_fence();
        {
            const u32 vt_h = vt_s + e * 8192;
#pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) wg_pv(acc, pa[s2][0], pa[s2][1], pa[s2][2], pa[s2][3], sw128_desc(vt_h + 32 * s2));
        }
        wg_commit();
        wg_wait0(acc);
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2)
            asm volatile("" : "+r"(pa[s2][0]), "+r"(pa[s2][1]), "+r"(pa[s2][2]), "+r"(pa[s2][3]));
    }
    cp_wait<0>();

    const long long base = ((long long)(b * KP + kp) * NSPLIT + s) * 128;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        float lt = l[hf];
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        const int j = 2 * tq + hf;
        const long long row = base + (8 * e + g) * 8 + j;
#pragma unroll
        for (int j2 = 0; j2 < 8; ++j2)
            *reinterpret_cast<float2*>(part_o + row * 64 + 8 * j2 + 2 * t) = make_float2(acc[j2][2 * hf], acc[j2][2 * hf + 1]);
        if (t == 0) { part_m[row] = m[hf]; part_l[row] = lt; }
    }
}
#endif

// ======================= verify v2 (q_len 8): 8 warps, one 16-row MMA tile per warp =======================
// warp w: KV head e = w / 4 of the pair, tokens 2 (w % 4) and 2 (w % 4) + 1; MMA row g = head 8 e + g at the
// first token, row g + 8 the same head at the second. VB keys per ring stage, shared by the CTA.
#ifdef VB
#define VNT (VB / 8)
#define VSTAGE (2 * VB * 128)
extern "C" __global__ void __launch_bounds__(256, VMINB) attn_verify2(
    const u16* __restrict__ qkv, u8* __restrict__ kc, u8* __restrict__ vc, const int* __restrict__ pt,
    const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int qkv_stride, int pt_stride, float score_c, float theta)
{
    extern __shared__ __align__(128) u8 smem[];
    const int s = blockIdx.x, b = blockIdx.y, kp = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = warp >> 2, tq = warp & 3;
    const int seq = __ldg(seq_lens + b);
    const u16* qkvb = qkv + (long long)b * 8 * qkv_stride;

    uint4 qraw[2][2];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const uint4* src = reinterpret_cast<const uint4*>(
            qkvb + (long long)(2 * tq + hf) * qkv_stride + (kp * 16 + 8 * e + g) * 64 + 16 * t);
        qraw[hf][0] = src[0];
        qraw[hf][1] = src[1];
    }
    const int hi = seq + 8;
    int lo = 0;
#if WINDOW > 0
    lo = max(seq - (WINDOW - 1), 0);
#endif
    const int nblk = (hi - lo + VB - 1) / VB;
    const int bper = (nblk + NSPLIT - 1) / NSPLIT;
    const int b0 = s * bper;
    const int b1 = min(b0 + bper, nblk);
    const int c0 = lo + b0 * VB;
    const int c1 = min(lo + b1 * VB, hi);
    const int n = max(b1 - b0, 0);
    const int* ptb = pt + (long long)b * pt_stride;
#if SCALED
    score_c *= __ldg(ksc);
#endif
    // the block's own keys/values (threads 0..127): token nj, KV head ne, dims nd0..+8
    const int nj = (tid >> 4) & 7, ne = (tid >> 3) & 1, nd0 = 8 * (tid & 7);
    const bool has_new = c1 > seq;
    const int np = seq + nj;
    const bool my_new = tid < 128 && has_new && np >= c0 && np < c1;
    uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = make_uint4(0u, 0u, 0u, 0u);
    if (has_new && tid < 128) {
        kraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + kp * 2 + ne) * 64 + nd0);
        vraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + HKV + kp * 2 + ne) * 64 + nd0);
    }

    const u32 ring_s = smem_u32(smem);
    const u8* kbase = kc + kp * 128;
    const u8* vbase = vc + kp * 128;
    constexpr int KK = VB / 32;  // keys per thread per stage
    auto load_idx = [&](int i, int kk) -> int {
        const int p = lo + (b0 + i) * VB + (tid >> 3) + 32 * kk;
        return (i < n && p < c1) ? row_of(ptb, p) : 0;
    };
    auto issue = [&](int i, const int* idx) {
        const u32 kst = ring_s + (i % STAGES) * VSTAGE;
        const u32 vst = kst + VB * 128;
        const int q = tid & 7;
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
            const int key = (tid >> 3) + 32 * kk;
            const long long row = idx[kk];
            cp16(kst + key * 128 + ((q ^ (4 * (key & 1))) << 4), kbase + row * ROWB + q * 16);
            cp16(vst + key * 128 + ((q ^ (key & 6)) << 4), vbase + row * ROWB + q * 16);
        }
    };
    int idx_pro[STAGES - 1][KK];
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i)
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) idx_pro[i][kk] = load_idx(i, kk);
    int idxq[PF][KK];
#pragma unroll
    for (int d = 0; d < PF; ++d)
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) idxq[d][kk] = load_idx(STAGES - 1 + d, kk);
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < n) issue(i, idx_pro[i]);
        cp_commit();
    }

    // ---- queries: rows hf = 0, 1 (tokens 2 tq + hf) ----
#if ROPE
    float rc[2], rsn[2];
    {
        const float inv = 1.0f / powf(theta, (float)(2 * lane) / 64.0f);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) sincosf((float)(seq + 2 * tq + jj) * inv, &rsn[jj], &rc[jj]);
    }
#endif
    u32 qa[2][4];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        float x[16];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const u32 ws[4] = {qraw[hf][k].x, qraw[hf][k].y, qraw[hf][k].z, qraw[hf][k].w};
#pragma unroll
            for (int u = 0; u < 4; ++u) { x[8 * k + 2 * u] = bf2f(ws[u] & 0xffff); x[8 * k + 2 * u + 1] = bf2f(ws[u] >> 16); }
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 16; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float cs = __shfl_sync(0xffffffffu, rc[hf], 8 * t + k);
            const float sn = __shfl_sync(0xffffffffu, rsn[hf], 8 * t + k);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            qa[c][hf] = pack_e4(x[8 * c], x[8 * c + 1], x[8 * c + 2], x[8 * c + 3]);
            qa[c][2 + hf] = pack_e4(x[8 * c + 4], x[8 * c + 5], x[8 * c + 6], x[8 * c + 7]);
        }
    }

    // ---- the block's own keys and values: norm, RoPE, E4M3, store (patched into the ring later) ----
    uint2 kn8 = make_uint2(0u, 0u), vn8 = make_uint2(0u, 0u);
    if (has_new && tid < 128) {
        float x[8], v[8];
        const u32 kw[4] = {kraw.x, kraw.y, kraw.z, kraw.w}, vw[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x[2 * u] = bf2f(kw[u] & 0xffff); x[2 * u + 1] = bf2f(kw[u] >> 16);
            v[2 * u] = bf2f(vw[u] & 0xffff); v[2 * u + 1] = bf2f(vw[u] >> 16);
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ip = nd0 / 2 + k;
            const float inv = 1.0f / powf(theta, (float)(2 * ip) / 64.0f);
            float sn, cs;
            sincosf((float)np * inv, &sn, &cs);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
#if SCALED
        const float ks = __ldg(ksc), vs = __ldg(vsc);
#pragma unroll
        for (int k = 0; k < 8; ++k) { x[k] = x[k] / ks; v[k] = v[k] / vs; }
#endif
        kn8 = make_uint2(pack_e4(x[0], x[1], x[2], x[3]), pack_e4(x[4], x[5], x[6], x[7]));
        vn8 = make_uint2(pack_e4(v[0], v[1], v[2], v[3]), pack_e4(v[4], v[5], v[6], v[7]));
        if (my_new) {
            const long long loc = cache_loc[(long long)b * 8 + nj];
            *reinterpret_cast<uint2*>(kc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = kn8;
            *reinterpret_cast<uint2*>(vc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = vn8;
        }
    }

    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }

    for (int i = 0; i < n; ++i) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        const int ii = i + STAGES - 1;
        if (ii < n) issue(ii, idxq[0]);
        cp_commit();
#pragma unroll
        for (int d = 0; d < PF - 1; ++d)
#pragma unroll
            for (int kk = 0; kk < KK; ++kk) idxq[d][kk] = idxq[d + 1][kk];
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) idxq[PF - 1][kk] = load_idx(ii + PF, kk);

        const u32 kst = ring_s + (i % STAGES) * VSTAGE;
        const u32 vst = kst + VB * 128;
        const int pos0 = lo + (b0 + i) * VB;
        if (has_new && pos0 + VB > seq) {
            if (my_new && np >= pos0 && np < pos0 + VB) {
                const int ks = np - pos0;
                const int q16 = 4 * ne + ((tid & 7) >> 1), within = 8 * (tid & 1);
                sts64(kst + ks * 128 + ((q16 ^ (4 * (ks & 1))) << 4) + within, kn8);
                sts64(vst + ks * 128 + ((q16 ^ (ks & 6)) << 4) + within, vn8);
            }
            __syncthreads();
        }
        bool need = (pos0 + VB > c1) || (pos0 + VB > seq);
#if WINDOW > 0
        need = need || (pos0 < seq + 8 - WINDOW);
#endif

        float S[VNT][4];
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            const int key = 8 * kt + g;
            const uint4 kb = lds128(kst + key * 128 + (((4 * e + t) ^ (4 * (g & 1))) << 4));
            S[kt][0] = S[kt][1] = S[kt][2] = S[kt][3] = 0.f;
            mma_fp8(S[kt], qa[0], kb.x, kb.y);
            mma_fp8(S[kt], qa[1], kb.z, kb.w);
        }
        if (need) {
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                    for (int ee = 0; ee < 2; ++ee) {
                        const int p = pos0 + 8 * kt + 2 * t + ee;
                        const int j = 2 * tq + hf;
                        bool ok = (p < c1) && (p <= seq + j);
#if WINDOW > 0
                        ok = ok && (p > seq + j - WINDOW);
#endif
                        if (!ok) S[kt][2 * hf + ee] = NEG_INF;
                    }
        }
        float mx[2] = {NEG_INF, NEG_INF};
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            mx[0] = fmaxf(mx[0], fmaxf(S[kt][0], S[kt][1]));
            mx[1] = fmaxf(mx[1], fmaxf(S[kt][2], S[kt][3]));
        }
        bool any_rescale = false;
        float al[2], mu[2];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float v = mx[hf];
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
            const float mn = fmaxf(m[hf], v * score_c);
            mu[hf] = (mn == NEG_INF) ? 0.f : mn;
            al[hf] = ex2(m[hf] - mu[hf]);
            any_rescale |= (al[hf] != 1.0f);
            m[hf] = mn;
        }
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mu[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mu[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mu[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mu[1])); ps1 += S[kt][3];
        }
        l[0] = l[0] * al[0] + ps0;
        l[1] = l[1] * al[1] + ps1;
        if (__any_sync(0xffffffffu, any_rescale)) {
#pragma unroll
            for (int i2 = 0; i2 < 8; ++i2) {
                acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
                acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
            }
        }
#pragma unroll
        for (int s2 = 0; s2 < VB / 16; ++s2) {
            const int ka = 16 * s2 + 2 * t;
            const u32 off = (((4 * e + (g >> 1)) ^ (2 * t)) << 4) + 8 * (g & 1);
            const uint2 vA = lds64(vst + ka * 128 + off);
            const uint2 vB = lds64(vst + (ka + 1) * 128 + off);
            const uint2 vC = lds64(vst + (ka + 8) * 128 + off);
            const uint2 vD = lds64(vst + (ka + 9) * 128 + off);
            const u32 a0 = pack_h2(S[2 * s2][0], S[2 * s2][1]);
            const u32 a1 = pack_h2(S[2 * s2][2], S[2 * s2][3]);
            const u32 a2 = pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]);
            const u32 a3 = pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]);
            const u32 wa[2] = {vA.x, vA.y}, wb[2] = {vB.x, vB.y}, wc[2] = {vC.x, vC.y}, wd[2] = {vD.x, vD.y};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const u32 ab01 = __byte_perm(wa[w], wb[w], 0x5140), ab23 = __byte_perm(wa[w], wb[w], 0x7362);
                const u32 cd01 = __byte_perm(wc[w], wd[w], 0x5140), cd23 = __byte_perm(wc[w], wd[w], 0x7362);
                mma_f16(acc[4 * w + 0], a0, a1, a2, a3, e2h(ab01), e2h(cd01));
                mma_f16(acc[4 * w + 1], a0, a1, a2, a3, e2h(ab01 >> 16), e2h(cd01 >> 16));
                mma_f16(acc[4 * w + 2], a0, a1, a2, a3, e2h(ab23), e2h(cd23));
                mma_f16(acc[4 * w + 3], a0, a1, a2, a3, e2h(ab23 >> 16), e2h(cd23 >> 16));
            }
        }
    }
    cp_wait<0>();

    const long long base = ((long long)(b * KP + kp) * NSPLIT + s) * 128;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        float lt = l[hf];
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        const int j = 2 * tq + hf;
        const long long row = base + (8 * e + g) * 8 + j;
        float4* dst = reinterpret_cast<float4*>(part_o + row * 64 + 16 * t);
        dst[0] = make_float4(acc[0][2 * hf], acc[1][2 * hf], acc[2][2 * hf], acc[3][2 * hf]);
        dst[1] = make_float4(acc[4][2 * hf], acc[5][2 * hf], acc[6][2 * hf], acc[7][2 * hf]);
        dst[2] = make_float4(acc[0][2 * hf + 1], acc[1][2 * hf + 1], acc[2][2 * hf + 1], acc[3][2 * hf + 1]);
        dst[3] = make_float4(acc[4][2 * hf + 1], acc[5][2 * hf + 1], acc[6][2 * hf + 1], acc[7][2 * hf + 1]);
        if (t == 0) { part_m[row] = m[hf]; part_l[row] = lt; }
    }
}
#endif
"""

_MODS = {}
_DEBUG = False
CL_ALL = 0  # cluster merge on full layers too


def _cuda_kernel(defs, name="attn_decode"):
    defs = dict({"FUSED": 0, "NWARPS": 4, "CLUSTER": 0, "PUSH": 0, "PDLT": 0, "V4ONE": 0, "DSW": 0, "DCLE": 0,
                 "DPWE": 0, "DKH1": 0, "VM": 0, "DKF": 0, "V5KF": 0, "DTRIM": 0, "DORD": 0}, **defs)
    key = (name,) + tuple(sorted(defs.items()))
    k = _MODS.get(key)
    if k is None:
        head = "".join(f"#define {n} {v}\n" for n, v in defs.items())
        opts = ("-std=c++17", "-arch=sm_90a") if name in ("attn_verify3", "attn_verify4", "attn_verify5") or defs["CLUSTER"] else ("-std=c++17",)
        mod = cp.RawModule(code=head + CUDA_SRC, options=opts)
        k = mod.get_function(name)
        smem = (defs["NWARPS"] if name == "attn_decode" else 1) * defs["STAGES"] * 2 * defs.get("VB", 32) * 128 + defs.get("SMPAD", 0)
        if name == "attn_verify3":
            smem = defs["STAGES"] * 2 * 64 * 128 + 16384 + 1024
        if name == "attn_verify4":
            smem = defs["STAGES"] * 2 * 64 * 128 + (32768 if defs.get("V4DB", 1) else 16384) + 16384 + 1024
        if name == "attn_verify5":
            smem = _v5_smem(defs["SK"], defs["NV"], defs.get("V5MINI", 0))
        k.max_dynamic_shared_size_bytes = smem
        if defs["CLUSTER"] and defs.get("DCS", defs["NSPLIT"]) > 8:
            cp.cuda.driver.funcSetAttribute(k.kernel.ptr, 14, 1)  # CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
        _MODS[key] = k
        if _DEBUG:
            print("KREG", name, sorted(defs.items()), "regs", k.num_regs, "local", k.local_size_bytes, flush=True)
        if _PTXLOG and name == "attn_verify5":
            _ptx_log(head + CUDA_SRC, opts, name, defs, k)
    return k


_PTXLOG = False  # sweep probe only: ptxas's report (registers, spills, C75xx) per verify config
_PTX_TAGS = ("WINDOW", "V5HEAD", "NPW", "SK", "NV", "V5NOMAX", "V5TRIM", "V5UNR", "V5RAMP", "V5PVH", "V5UNI", "V5SPEC",
             "V5LAZY", "V5MINI", "V5OKR", "CREG", "PREG", "VMINB")


def _ptx_log(src, opts, name, defs, k):
    """Recompile the same source with NVRTC in-process, ptxas verbose, and print ptxas's lines for `name`."""
    import re
    from cupy.cuda import nvrtc
    tag = " ".join(f"{t}={defs[t]}" for t in _PTX_TAGS if t in defs)
    tried = []
    for extra in (("--ptxas-options=-v",), ("-Xptxas", "-v"), ("-Xptxas=-v",), ()):
        prog = nvrtc.createProgram(src, "k.cu", [], [])
        err = ""
        try:
            nvrtc.compileProgram(prog, list(opts) + list(extra))
        except Exception as e:
            err = str(e)[:100]
        try:
            log = nvrtc.getProgramLog(prog)
        except Exception as e:
            log = f"<no log: {e}>"
        nvrtc.destroyProgram(prog)
        if err:
            tried.append(f"{extra} {err} {log[:120]!r}")
            continue
        cur, keep = None, []
        for ln in log.splitlines():
            mm = re.search(r"unction '(\w+)'|unction properties for (\w+)", ln)
            if mm:
                cur = mm.group(1) or mm.group(2)
            if (cur == name or name in ln) and re.search(r"C75|eriali|spill|Used|stack|arning|Potential", ln):
                keep.append(re.sub(r"\s+", " ", ln.strip())[:200])
        print(f"PTXLOG [{tag}] opt={' '.join(extra) or 'none'} nvrtc={nvrtc.getVersion()} regs={k.num_regs} "
              f"local={k.local_size_bytes} loglines={len(log.splitlines())}: " + " || ".join(keep), flush=True)
        if not keep:
            print("PTXLOG raw:", log[:400].replace("\n", " | "), flush=True)
        return
    print(f"PTXLOG [{tag}] every option failed: " + " ;; ".join(tried), flush=True)


@triton.jit
def _merge_rows(part_o, part_m, part_l, qkv, out, v_scale_p, qkv_stride, eps, b, kb, r, sg,
                NSPLIT: tl.constexpr, NSP: tl.constexpr, R: tl.constexpr, SC: tl.constexpr, L: tl.constexpr,
                HQ: tl.constexpr, HKV: tl.constexpr, SCALED: tl.constexpr, FOLD: tl.constexpr = 0):
    """Merge the splits of rows r ([R] row indices inside the pair's M rows), gated norm, store."""
    M: tl.constexpr = 16 * L
    KB: tl.constexpr = HKV // 2
    bk = b * KB + kb
    ss = tl.arange(0, NSP)
    sv = ss < NSPLIT
    idx = (bk * NSPLIT + ss)[:, None] * M + r[None, :]  # [NSP, R]
    d = tl.arange(0, 64)
    if NSP <= SC:  # one pass: m, l and o are loaded together, so the merge is one L2 round trip, not three
        m = tl.load(part_m + idx, mask=sv[:, None], other=float("-inf"), cache_modifier=".cg")
        lp = tl.load(part_l + idx, mask=sv[:, None], other=0.0, cache_modifier=".cg")
        o = tl.load(part_o + idx[:, :, None] * 64 + d[None, None, :], mask=sv[:, None, None], other=0.0,
                    cache_modifier=".cg")
        mx = tl.max(m, 0)
        w = tl.exp2(m - mx[None, :])
        lt = tl.sum(w * lp, 0)
        a = tl.sum(o * w[:, :, None], 0)
    else:
        m = tl.load(part_m + idx, mask=sv[:, None], other=float("-inf"), cache_modifier=".cg")
        mx = tl.max(m, 0)
        lt = tl.sum(tl.exp2(m - mx[None, :]) * tl.load(part_l + idx, mask=sv[:, None], other=0.0,
                                                        cache_modifier=".cg"), 0)
        a = tl.zeros([R, 64], tl.float32)
        for s0 in tl.static_range(0, NSP, SC):
            si = s0 + tl.arange(0, SC)
            svc = si < NSPLIT
            ic = (bk * NSPLIT + si)[:, None] * M + r[None, :]  # [SC, R]
            w = tl.exp2(tl.load(part_m + ic, mask=svc[:, None], other=float("-inf"), cache_modifier=".cg") - mx[None, :])
            o = tl.load(part_o + ic[:, :, None] * 64 + d[None, None, :], mask=svc[:, None, None], other=0.0,
                        cache_modifier=".cg")
            a += tl.sum(o * w[:, :, None], 0)
    if FOLD:  # RMS(a * vs / lt) = a * rsqrt(mean(a^2) + eps * (lt / vs)^2): one division per row, none per element
        f = lt
        if SCALED:
            f = lt / tl.load(v_scale_p)
        a = a * tl.rsqrt(tl.sum(a * a, 1) / 64.0 + eps * f * f)[:, None]
    else:
        a = a / lt[:, None]  # [R, 64]
        if SCALED:
            a = a * tl.load(v_scale_p)
        a = a * tl.rsqrt(tl.sum(a * a, 1) / 64.0 + eps)[:, None]
    hh = r // L
    j = r % L
    tok = (b * L + j).to(tl.int64)
    head = kb * 16 + hh
    col = head[:, None] * 64 + d[None, :]
    y = a * sg  # sigmoid(gate), loaded by the caller before its PDL wait
    tl.store(out + tok[:, None] * (HQ * 64) + col, y.to(tl.bfloat16))


@triton.jit
def _attn(qkv, k_cache, v_cache, page_table, seq_lens, cache_loc, k_scale_p, v_scale_p,
          part_o, part_m, part_l,
          qkv_stride, pt_stride, row_stride, score_scale, theta, eps,
          NSPLIT: tl.constexpr, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
          PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr, SCALED: tl.constexpr,
          BLOCK_N: tl.constexpr, NB: tl.constexpr, STAGES: tl.constexpr):
    """Triton split-KV attention (used for verify blocks), from 002 with SWAP=0."""
    s = tl.program_id(0)
    b = tl.program_id(1)
    kb = tl.program_id(2)
    KB: tl.constexpr = HKV // 2
    M: tl.constexpr = 16 * L
    seq = tl.load(seq_lens + b)
    hh = tl.arange(0, 16)[:, None, None]
    jq = tl.arange(0, L)[None, :, None]
    c3 = tl.arange(0, 128)[None, None, :]
    d3 = c3 % 64
    valid = (c3 // 64) == (hh // 8)
    qbase = qkv + (b * L + jq).to(tl.int64) * qkv_stride + (kb * 16 + hh) * 64
    x = tl.load(qbase + d3, mask=valid, other=0.0)
    if ROPE:
        xp = tl.load(qbase + (d3 ^ 1), mask=valid, other=0.0)
    jj = tl.arange(0, NB)[:, None, None]
    gg = tl.arange(0, 2)[None, :, None]
    dd = tl.arange(0, 64)[None, None, :]
    vj = jj < L
    tokn = (b * L + jj).to(tl.int64) * qkv_stride
    kp = qkv + tokn + (HQ + kb * 2 + gg) * 64
    xk = tl.load(kp + dd, mask=vj, other=0.0)
    if ROPE:
        xkp = tl.load(kp + (dd ^ 1), mask=vj, other=0.0)
    xv = tl.load(qkv + tokn + (HQ + HKV + kb * 2 + gg) * 64 + dd, mask=vj, other=0.0)
    loc = tl.load(cache_loc + b * L + jj, mask=vj, other=0)
    if SCALED:
        k_scale = tl.load(k_scale_p)
        v_scale = tl.load(v_scale_p)
        score_scale = score_scale * k_scale
    xf = x.to(tl.float32)
    rs = tl.rsqrt(tl.sum(xf * xf, axis=2) / 64.0 + eps)
    xn = xf * rs[:, :, None]
    if ROPE:
        cc = tl.arange(0, 128)
        fi = (((cc % 64) // 2) * 2).to(tl.float32) / 64.0
        inv = tl.math.div_rn(tl.full([128], 1.0, tl.float32), libdevice.pow(tl.full([128], theta, tl.float32), fi))
        pos = (seq + tl.arange(0, L)).to(tl.float32)
        ang = pos[:, None] * inv[None, :]
        sgn = tl.where(cc % 2 == 0, -1.0, 1.0)
        xn = xn * libdevice.cos(ang)[None, :, :] + (xp.to(tl.float32) * rs[:, :, None]) * \
            (libdevice.sin(ang) * sgn[None, :])[None, :, :]
    q8 = tl.reshape(xn, (M, 128)).to(tl.float8e4nv)
    rr = tl.arange(0, M)
    jr = rr % L
    cn = tl.arange(0, 128)
    m_i = tl.full([M], float("-inf"), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, 128], tl.float32)
    if WINDOW > 0:
        lo = tl.maximum(seq - (WINDOW - 1), 0)
    else:
        lo = seq * 0
    n_past = seq - lo
    chunk = tl.cdiv(tl.cdiv(n_past, NSPLIT), BLOCK_N) * BLOCK_N
    start = lo + s * chunk
    end = tl.minimum(start + chunk, seq)
    lim = seq + jr - (WINDOW - 1)
    pt_row = page_table + b * pt_stride
    for t0 in tl.range(start, end, BLOCK_N, num_stages=STAGES):
        t = t0 + tl.arange(0, BLOCK_N)
        tv = t < end
        if PAGE == 1:
            rows = tl.load(pt_row + t, mask=tv, other=0).to(tl.int64)
        else:
            rows = tl.load(pt_row + t // PAGE, mask=tv, other=0).to(tl.int64) * PAGE + t % PAGE
        off = rows[:, None] * row_stride + kb * 128 + cn[None, :]
        k = tl.load(k_cache + off)
        v = tl.load(v_cache + off)
        sc = tl.dot(q8, tl.trans(k)) * score_scale
        msk = tv[None, :]
        if WINDOW > 0 and L > 1:
            msk = msk & (t[None, :] >= lim[:, None])
        sc = tl.where(msk, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_use)
        p = tl.exp2(sc - m_use[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
        m_i = m_new
    xkf = xk.to(tl.float32)
    rk = tl.rsqrt(tl.sum(xkf * xkf, axis=2) / 64.0 + eps)
    kn = xkf * rk[:, :, None]
    if ROPE:
        c64 = tl.arange(0, 64)
        f64 = ((c64 // 2) * 2).to(tl.float32) / 64.0
        inv64 = tl.math.div_rn(tl.full([64], 1.0, tl.float32), libdevice.pow(tl.full([64], theta, tl.float32), f64))
        posk = (seq + tl.arange(0, NB)).to(tl.float32)
        angk = posk[:, None] * inv64[None, :]
        sg64 = tl.where(c64 % 2 == 0, -1.0, 1.0)
        kn = kn * libdevice.cos(angk)[:, None, :] + (xkp.to(tl.float32) * rk[:, :, None]) * \
            (libdevice.sin(angk) * sg64[None, :])[:, None, :]
    xvf = xv.to(tl.float32)
    if SCALED:
        kn = tl.math.div_rn(kn, tl.full([NB, 2, 64], 1.0, tl.float32) * k_scale)
        xvf = tl.math.div_rn(xvf, tl.full([NB, 2, 64], 1.0, tl.float32) * v_scale)
    k8 = kn.to(tl.float8e4nv)
    v8 = xvf.to(tl.float8e4nv)
    first = s == 0
    dst = loc * row_stride + (kb * 2 + gg) * 64 + dd
    tl.store(k_cache + dst, k8, mask=vj & first)
    tl.store(v_cache + dst, v8, mask=vj & first)
    k2 = tl.reshape(k8, (NB, 128))
    v2 = tl.reshape(v8, (NB, 128))
    jc = tl.arange(0, NB)
    sc = tl.dot(q8, tl.trans(k2)) * score_scale
    sc = tl.where((jc[None, :] <= jr[:, None]) & first, sc, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_use)
    p = tl.exp2(sc - m_use[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v2.to(tl.float16))
    m_i = m_new
    base = ((b * KB + kb) * NSPLIT + s) * M
    om = (cn // 64)[None, :] == (rr // (8 * L))[:, None]
    tl.store(part_o + (base + rr)[:, None] * 64 + (cn % 64)[None, :], acc, mask=om)
    tl.store(part_m + base + rr, m_i)
    tl.store(part_l + base + rr, l_i)


@triton.jit
def _combine(part_o, part_m, part_l, qkv, out, v_scale_p, qkv_stride, eps,
             NSPLIT: tl.constexpr, NSP: tl.constexpr, RB: tl.constexpr, SC: tl.constexpr, L: tl.constexpr,
             HQ: tl.constexpr, HKV: tl.constexpr, SCALED: tl.constexpr, PDL: tl.constexpr = 0,
             FOLD: tl.constexpr = 0):
    pid = tl.program_id(0)
    M: tl.constexpr = 16 * L
    KB: tl.constexpr = HKV // 2
    nrb: tl.constexpr = M // RB
    rb = pid % nrb
    bk = pid // nrb
    b = bk // KB
    kb = bk % KB
    r = rb * RB + tl.arange(0, RB)
    # the gate is an input (not written by the attention kernel): load it and take its sigmoid before the wait,
    # so it is off the critical path after the attention grid completes
    d = tl.arange(0, 64)
    tok = (b * L + r % L).to(tl.int64)
    col = (kb * 16 + r // L)[:, None] * 64 + d[None, :]
    sg = tl.sigmoid(tl.load(qkv + tok[:, None] * qkv_stride + (HQ + 2 * HKV) * 64 + col).to(tl.float32))
    if PDL:  # launched as a programmatic dependent: wait until the attention grid is done and visible
        _tec.gdc_wait()
    _merge_rows(part_o, part_m, part_l, qkv, out, v_scale_p, qkv_stride, eps, b, kb, r, sg,
                NSPLIT, NSP, RB, SC, L, HQ, HKV, SCALED, FOLD)


# cu-attn-verify 014: the split combine folds 1 / l and v_scale into the RMS norm's eps (cu-attn-verify 013 #1911:
# the division, v_scale and RMS norm cost 0.2-0.6 us of the sliding verify combine, 0.4-0.9 us on full verify)
FOLD_DEF = 1
SVH_FOLD = 0   # 052: the fold on sliding verify's head1 path (SV_HEAD: B=16 at tp8)
CW26_DEF = 1   # 052: cu-attn-prof 026's split-combine tiles on full decode (<= 16 splits) and full verify (9-16 splits)


def _cdiv(a, b):
    return (a + b - 1) // b


@functools.lru_cache(maxsize=None)
def _num_sms():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _n_max(cfg, data):
    cap = data["page_table"].shape[1] * cfg["page_size"]
    return min(cap, cfg["window"]) if cfg["window"] else cap


HC_FULL1 = 0   # 033: full decode at one (request, KV pair): CTAs per on-chip pre-merge cluster (0: 030's plain splits)
HC_FULLB = 0   # 033: the same at batch x pairs >= 2
HC_ALL = 0     # tests: the two-level merge on every full decode shape, at this cluster size
SLC_DEF = 1    # 033: sliding decode at batch x pairs 2..32 as one 8-CTA cluster per request, merged on chip (031)
VM_DEF = 1     # cu-attn-slide 010: swap-AB decode warp merge through whole-fragment 16-B chunks
DKF_DEF = 1    # cu-attn-slide 012: swap-AB decode gathers each block's K as its own cp.async group before its V
DKF_MAXB = 8   # ... on loops of at most this many blocks per warp (#1650: -0.27 to -0.50 us at 1-5, +0.7% at 39-78)
V5KF_DEF = 0   # cu-attn-slide 012: the same in attn_verify5's producer (#1650: ties at 1-9 blocks, +1% at full 16/32)
DTRIM_DEF = 1  # cu-attn-slide 026: swap-AB decode epilogue trims (no block-0 rescale, m/l as one load, no divides)
# 058: full decode's request slots by length rank, a long request paired with a short one per SM (#3312 x3 alternated,
# us: full decode 32 167.5-167.8 vs slot order 168.6-169.0; full decode 16 87.4-87.6 vs 87.5-88.0)
DORD_DEF = 1
# cu-attn-slide 034: swap-AB decode block math. l by the ones-tile mma (onl) is on; the score-scale fold (scf) and
# the lazy rescale (lzy) lost alone (#3458, us medians off / scf / lzy / onl: sliding decode 1 4.46 / 4.62 / 4.47 /
# 4.39, sliding decode 16 7.20 / 7.46 / 7.34 / 7.18, full decode 1 10.94 / 10.94 / 10.91 / 10.62)
BSCF_DEF = BLZY_DEF = 0
# cu-attn-full 034: attn_verify5's producer stores its FP16 V without the 2-way bank conflict (033p probe #3534: the
# stores alone cost 10 / 19 us at full verify 16 / 32, the raw-V reads nothing). #3545 x6 alternated, mean us on / off:
# full verify 16 100.31 / 102.10, full verify 32 192.02 / 195.95, full verify 1 14.81 / 14.88, sliding verify 16
# 10.51 / 10.63, sliding verify 32 14.25 / 14.38; off at sliding verify with one request x one KV pair (6.15 / 6.07)
V5VCF_DEF = 1
BONL_DEF = 1
DORD_ALL = 0   # tests: DORD on every plain-grid decode shape with 2..32 requests


_KH1_ALL = False  # tests only: every sliding decode step on the one-KV-head cluster path


def default_params(cfg, data):
    batch, length = cfg["batch"], cfg["q_len"]
    kb = cfg["num_kv_heads"] // 2
    if length == 1:
        blocks = _cdiv(_n_max(cfg, data), 32)
        if cfg["window"]:  # ~512 warps of one to four 32-key blocks each
            nsplit = max(1, min(_cdiv(blocks, 4), round(128 / (batch * kb))))
            if batch * kb == 1:  # one request: per KV head 16 CTAs in one (non-portable) cluster, merged on chip
                return {"cuda": 1, "nsplit": 16, "warps": 4, "stages": 3, "pf": 2, "fused": 0, "cluster": 1, "cmax": 16,
                        "kh1": 1}
            if _KH1_ALL:  # tests only: one KV head per CTA, 4-CTA clusters (stages 3) at odd batch, 8 (stages 2) at even
                c = 4 if batch % 2 else 8
                return {"cuda": 1, "nsplit": c, "warps": 4, "stages": 3 if batch % 2 else 2, "pf": 2, "fused": 0,
                        "cluster": 1, "cmax": c, "kh1": 1}
            if SLC_DEF and batch * kb <= 32:  # 031: 2 blocks per warp, no combine (B=16 7.7 vs 8.0, B=32 10.2 vs 10.8 us)
                return {"cuda": 1, "nsplit": 8, "warps": 4, "stages": 2, "pf": 2, "fused": 0, "cluster": 1, "cmax": 8}
            return {"cuda": 1, "nsplit": nsplit, "warps": 4, "stages": 2, "pf": 2, "fused": 0}  # p032
        # full layers: 2 CTAs per SM, at least 4 blocks per warp; if that cap leaves less than two full
        # waves of CTAs, one CTA per SM (157 CTAs on 132 SMs ran 19.0 us at B=1, 132 CTAs 15.8 us)
        # floored, never past the 264 slots: round() went over at batch x pairs 5, 7, 14, 15, 17, 18, 19, 21, 25, ...
        nsplit = 264 // (batch * kb)
        if nsplit > _cdiv(blocks, 16):
            nsplit = 132 // (batch * kb)
        nsplit = max(1, min(_cdiv(blocks, 16), nsplit))
        p = {"cuda": 1, "nsplit": nsplit, "warps": 4, "stages": 2, "pf": 4, "fused": 0, "cluster": CL_ALL}  # p030
        cs = HC_ALL or (HC_FULL1 if batch * kb == 1 else HC_FULLB)
        if cs:
            p.update(cluster=1, cs=cs)
        return p
    nsplit = max(1, min(_cdiv(_n_max(cfg, data), 64), round(264 / (batch * kb))))
    return {"cuda": 0, "nsplit": nsplit, "bn": 64, "warps": 4, "stages": 3}


_COUNTERS = {}


def _counter(dev, n):
    """Split-arrival counters for the fused merge; the last split resets its slot to 0."""
    buf = _COUNTERS.get(dev)
    if buf is None or buf.numel() < n:
        buf = _COUNTERS[dev] = torch.zeros(max(n, 4096), dtype=torch.int32, device=dev)
    return buf


def _ptr(t):
    return np.uint64(t.data_ptr())


def run(data, params):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert d == 64 and hkv % 2 == 0 and hq == 8 * hkv
    kb = hkv // 2
    m = 16 * length
    page = cfg["page_size"]
    use_cuda = params.get("cuda", 0) and length == 1 and (page & (page - 1)) == 0
    cluster = bool(use_cuda and params.get("cluster", 0))
    # PDL measured: -0.3 to -0.6 us on sliding layers and full B=1; 036 (#1237, now that the combine loads its gate
    # before the wait): -0.8 us on full decode 16 and 32 too
    pdl = int(bool(use_cuda and params.get("pdl", 1)))
    cs = 0  # 033: CTAs per cluster when clusters pre-merge into partials for the combine (0: no such clusters)
    if use_cuda:
        nsplit = max(1, min(params["nsplit"], _cdiv(_n_max(cfg, data) + 1, 32)))
        if cluster:
            cs = params.get("cs", 0)  # a power of two that divides the 16 heads
            if cs and nsplit >= 2 * cs:
                nsplit -= nsplit % cs
            else:  # one cluster per request: cluster size = nsplit, a power of two that divides the 16 heads
                cs = 0
                nsplit = 1 << (min(nsplit, params.get("cmax", 8)).bit_length() - 1)
    else:
        nsplit = max(1, min(params["nsplit"], _cdiv(_n_max(cfg, data), params["bn"])))
    ncomb = nsplit // cs if cs else nsplit  # partials per (request, KV pair) the combine merges
    nsp = triton.next_power_of_2(ncomb)
    qkv = data["qkv"].view(batch * length, -1)
    dev = qkv.device
    part_o = torch.empty((batch * kb * ncomb * m, 64), dtype=torch.float32, device=dev)
    part_m = torch.empty((batch * kb * ncomb * m,), dtype=torch.float32, device=dev)
    part_l = torch.empty_like(part_m)
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
    scaled = cfg["kv_scale"] != 1.0
    score = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    theta = float(cfg["rope_theta"] or 1.0)
    if use_cuda:
        fused = params.get("fused", 1)
        counter = _counter(dev, batch * kb)
        defs = {"PDLT": pdl, "FUSED": fused, "CLUSTER": int(cluster), "PUSH": int(cluster and (bool(cs) or params.get("push", 1))),
                "HQ": hq, "HKV": hkv, "PS": page.bit_length() - 1, "WINDOW": cfg["window"],
                "ROPE": int(bool(cfg["rope_theta"])), "SCALED": int(scaled), "STAGES": params["stages"],
                "NWARPS": params["warps"], "NSPLIT": nsplit, "PF": params["pf"],
                # 030: swap-AB decode loop; 017: cache_loc and the RoPE inverse frequency loaded at entry
                "DSW": params.get("dsw", 1), "DCLE": params.get("cle", 1), "DPWE": params.get("pwe", 1),
                # cu-attn-slide 010: the warps' merge on a tile of whole mma fragments (16-B stores and loads)
                "VM": int(params.get("vm", VM_DEF))}
        bpw = _cdiv(_cdiv(_n_max(cfg, data) + 1, 32), nsplit * params["warps"])  # 32-key blocks per warp
        defs["DKF"] = int(params.get("kf", DKF_DEF if bpw <= DKF_MAXB else 0)) if defs["DSW"] else 0
        defs["DTRIM"] = int(params.get("dtrim", DTRIM_DEF)) if defs["DSW"] else 0
        for n, p, d in (("BSCF", "scf", BSCF_DEF), ("BLZY", "lzy", BLZY_DEF), ("BONL", "onl", BONL_DEF)):
            defs[n] = int(params.get(p, d)) if defs["DSW"] else 0
        if cs:
            defs.update({"DCS": cs, "DHCL": 1, "FUSED": 0})
            fused = 0
        # one KV head per CTA (grid z = KV heads): the swap-AB cluster push path with one cluster per request only
        kh1 = int(bool(cluster and not cs and defs["PUSH"] and defs["DSW"] and params.get("kh1", 0)))
        defs["DKH1"] = kh1
        # 058: request slots by length rank on the plain split grid (full layers, one KV pair, 2..32 requests)
        dord = int(params.get("dord", DORD_ALL or (DORD_DEF if not cfg["window"] and kb == 1 else 0)))
        defs["DORD"] = dord if dord and not cluster and not fused and 2 <= batch <= 32 else 0
        pad = params.get("pad", 0)  # extra dynamic smem: caps CTAs per SM
        if pad:
            defs["SMPAD"] = pad
        k = _cuda_kernel(defs)
        smem = params["warps"] * params["stages"] * 2 * 32 * 128 + pad
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            k((nsplit, batch, hkv if kh1 else kb), (32 * params["warps"],),
              (_ptr(qkv), _ptr(data["k_cache"]), _ptr(data["v_cache"]), _ptr(data["page_table"]),
               _ptr(data["seq_lens"]), _ptr(data["cache_loc"]), _ptr(data["k_scale"]), _ptr(data["v_scale"]),
               _ptr(part_o), _ptr(part_m), _ptr(part_l), _ptr(counter), _ptr(out),
               np.int32(qkv.stride(0)), np.int32(data["page_table"].stride(0)), np.float32(score),
               np.float32(theta)),
              shared_mem=smem)
    else:
        _attn[(nsplit, batch, kb)](
            qkv, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["cache_loc"],
            data["k_scale"], data["v_scale"], part_o, part_m, part_l,
            qkv.stride(0), data["page_table"].stride(0), hkv * 64, score, theta, RMS_EPS,
            NSPLIT=nsplit, L=length, HQ=hq, HKV=hkv, PAGE=page, WINDOW=cfg["window"],
            ROPE=bool(cfg["rope_theta"]), SCALED=scaled, BLOCK_N=params["bn"], NB=16, STAGES=params["stages"],
            num_warps=params["warps"])
    if use_cuda and (fused or (cluster and not cs)):
        return out
    rb, cw, csc = params.get("crb", 1), params.get("cw", 2), params.get("csc", 32)
    if ncomb > 64 and "crb" not in params:  # many splits: one wide pass per row
        rb, cw, csc = 1, 8, 256
    elif ncomb <= 16 and cfg["window"] and "crb" not in params:  # 051: 4 rows per program (sliding decode 16/32 -0.2/-0.4 us)
        rb, cw, csc = 4, 4, 32
    elif ncomb <= 16 and "crb" not in params and params.get("cw26", CW26_DEF):
        # cu-attn-prof 026 (#2766, #2775, two nodes): full decode 32 (8 splits) -0.34/-0.40 us, 16 (16 splits) -0.28/-0.57
        rb, cw, csc = (4, 1, 32) if ncomb <= 8 else (2, 1, 32)
    _combine[(batch * kb * m // rb,)](
        part_o, part_m, part_l, qkv, out, data["v_scale"], qkv.stride(0), RMS_EPS,
        NSPLIT=ncomb, NSP=nsp, RB=rb, SC=min(nsp, csc), L=length, HQ=hq, HKV=hkv, SCALED=scaled, num_warps=cw,
        PDL=pdl, FOLD=int(params.get("fold", FOLD_DEF)), launch_pdl=bool(pdl))
    return out


def _rms_t(x, eps=RMS_EPS):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _rope_t(x, pos, theta):
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _torch_step(data):
    """Plain PyTorch step (FP32 scores and probabilities) for shapes the CUDA kernels don't take: page sizes that
    aren't powers of two, q_len other than 1 or 8. Nothing is kept between calls."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)
    q = _rms_t(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = _rms_t(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = _rope_t(q, pos, cfg["rope_theta"]), _rope_t(k, pos, cfg["rope_theta"])
    q = q.to(torch.bfloat16).float()
    table = data["page_table"].long()
    slots = data["cache_loc"].view(batch, length)
    k_cache = data["k_cache"].view(-1, hkv, d)
    v_cache = data["v_cache"].view(-1, hkv, d)
    k_scale, v_scale = data["k_scale"], data["v_scale"]
    k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)
    v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)
    t = torch.arange(table.shape[1] * page, device=q.device)
    out = torch.empty((batch, length, hq, d), dtype=torch.float32, device=q.device)
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = k_cache[rows].float() * k_scale
        vals = v_cache[rows].float() * v_scale
        visible = t[None, :] <= pos[b][:, None]
        if cfg["window"]:
            visible &= t[None, :] > pos[b][:, None] - cfg["window"]
        att = torch.einsum("lkgd,skd->lkgs", q[b].view(length, hkv, hq // hkv, d), keys) * cfg["sm_scale"]
        att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, hq, d)
    out = _rms_t(out.to(torch.bfloat16)) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)


V4 = {"v2": 4, "minb": 2, "defer": 0, "db": 0, "sync": 1, "qss": 1, "pf": 4, "stages": 2, "wg": 1, "mn": 1, "qe": 1,
      "one": 1}  # one barrier per block, double-buffered FP16 V, 2 K/V stages (sweep of 022)


# warp-specialized verify (029-033): producer warps gather K/V and convert V, two consumer warpgroups run
# QK / softmax / PV. p040-p043 on H200 (us, v4 -> v5): full verify 20.3/147.1/291.8 -> 18.5/127.9/244.8,
# sliding verify 10.5/14.1/19.1 -> 9.1/12.5/15.8 (B = 1/16/32)
V5P = {"v2": 5, "sk": 2, "npw": 2, "nv": 3, "pvh": 1, "e2i": 0, "minb": 2, "stages": 2, "pf": 4}
V5W4 = {"npw": 4, "preg": 40, "creg": 96}  # a producer warpgroup (setmaxnreg 40 / consumers 96) at 8+ CTAs per split
V5FU = {"lazy": 8, "uni": 1, "spec": 1, "pvh": 0, "l2": 1}  # 039: spec + one PV per block -1 to -4% on full layers; 052: KV gathers evict_first (p059/p070: -1%)
V5_W4_ALL = False  # tests: the warpgroup producer on every shape
V5_NOMAX_ALL = False  # tests: nomax 7 on every full-layer shape with the warpgroup producer
V5_RAMP_ALL = False  # tests: the ramped split-major launch there too
V5_MINI_ALL = False  # tests: the separate own-key step on every sliding verify shape
V5_MINI_PRE = True  # mini on every sliding verify shape: with expi the last split's own-key prologue no longer
# costs a block (cu-attn-verify 005, #796 same node, us: B=16 11.1/11.3 vs 11.4/11.7; B=32 14.8/14.9 vs 15.6/15.7)
V5_OKR = True  # 010: the own-key norm + RoPE on all 4 warps with the query prologue's angles (#1728 same node, us:
# sliding verify 16 11.1/11.2 vs 11.5/11.5, 32 14.9/14.9 vs 15.2/15.4, 1 tie). Loading the query rows and own keys
# before the entry barrier instead (beside seq) lost: 16 11.5/11.5, 32 15.4/15.6, and with okr 11.5/11.7, 15.4/15.5
V5_FULL = True   # full layers on v5
V5_ALL = True    # every verify shape on v5
V5_HEAD_ALL = False  # tests: one KV head per CTA on every v5 verify shape it is built for (all but nomax 7)
FV1_HEAD = True  # 009: full verify at one (request, pair): head1 at half the splits + the PDL combine
FV1_SQ = True    # 016: full verify head1 reads seq once per CTA (thread 0, through shared memory), not once per warp.
                 # #1916 also timed qe5 (the consumers' query loads before the entry barrier): 15.33-15.47 alone,
                 # nothing on top of sq5; at sliding verify B=1 both are noise to +0.2 us, so that path keeps neither
V5_QE_ALL = False  # tests: qe5 + sq5 wherever head1 runs
V5_SQ_ALL = False  # tests: sq5 on every v5 verify shape (head1 and pair kernels)
SV_HEAD = True   # 020: sliding verify at 2+ (request, pair)s with short splits as head1 (#2156, us: B=16 10.6-10.7 vs
                 # 11.0-11.1; B=32, 8 blocks per CTA, loses: 15.6-15.7 vs 14.9-15.0)
SV_LAZY = True  # 044: sliding verify with the lazy reference (8 log2 units) after the mini step (#2227 + #2239, same node,
                # pooled us: B=1 5.85 vs 6.01, B=16 10.50 vs 10.54, B=32 14.67 vs 14.77)
SV_SPEC = False  # 044: lazy + the full layers' warp-vote max check: B=1 5.9, B=16 10.43, B=32 14.87 (+0.1 over 020)
# nomax 7 on full verify when a CTA has at least this many 64-key blocks: its epilogue costs about what 16 blocks
# save (009, equal splits at 80K: -2.2% at 26-38 blocks per CTA, -0.4 to -0.8% at 19, a loss at 9.5)
NM7_BLK = 20
FV_W1 = True  # 055: full verify in one wave unless 056's ramp takes the two
# 056: on the one-wave full verify (W4, nomax 7, no ramp) the request slot blockIdx.y maps to a request by length rank
# (V5ORD: 1 longest first, 2 long paired with short, 3 interleaved), so the two CTAs an SM holds balance each other
# (#3234 x3 at full verify 16: slot order 106.1-106.3 us, 1: 104.8-105.0, 2: 103.4-103.9; at B=32 the ramp ties 1)
FV_ORD = 2
V5_ORD_ALL = 0  # tests: this order on every v5 verify shape with 2..32 requests and the batch-major grid
# 017: the nomax 7 loop's per-block bookkeeping as loop-carried counters and block-index thresholds (stage and
# parity counters, masked / own-key blocks by index, the fresh test from a flag, acc rescaled inside the two branches
# that move the reference)
V5_TRIM = True
# 018: on that loop, bit 1: the producer's V stage and parities from its unrolled index (no division or modulo by
# SK per block); bit 2: the consumer loop unrolled by SK (ring, mbarrier and descriptor addresses as fixed offsets,
# the parity flipped once per SK blocks); bit 4: the wgmma k-step descriptors as 32-bit adds on the low word.
# #2310, us, full verify 16 / 32: unr 0 105.1-105.6 / 199.6-199.7, unr 1 106.2-106.7 / 201.6-201.7 (spill stores
# 32 -> 48 B), unr 3 123.0-124.3 / 224.4-225.2 (224-232 B): ptxas hoists the per-stage constants into registers.
# #2330 (producer at setmaxnreg 48, no extra spill): unr 1 105.4-105.8 / 200.1-200.5 vs unr 0 106.5 / 201.8-202.7;
# unr 4 106.4-106.7 / 202.8-203.3
V5_UNR = 1
# 025: full-layer head1 grids launch both KV heads of a split back to back (grid x = 2 x splits), so the two
# 64-byte halves of each K/V row are gathered together. Full verify 1, same node x4, median us: #3153 15.02 vs
# 15.25, #3161 14.78 vs 15.30, no overlap either time; head 1's splits rotated by half (heads mixed per SM, halves
# apart in time) 15.30. Sliding head1 keeps the old order: verify 1 6.15 vs 5.99 (#3161), verify 16 a tie.
HORD_DEF = 1
# cu-attn-prof 023: a lone request's sliding verify without okr (#2511: 5.79/5.82/5.92 vs okr 5.95/5.97/5.98 us; at
# verify 16 under SV_HEAD okr ties, 10.48-10.61 vs 10.45-10.58)
SV1_OKR = False
# cu-attn-verify 031: block 0 signals K-full from its copies (V5LZ), on sliding verify at one (request, KV pair) only.
# Same node, means of alternated rows, us, lz 1 vs 0: sliding verify 1 5.77/5.79/6.06/5.99 vs 5.82/5.82/6.08/6.09
# (#3406/#3409/#3416 x3, #3418 x5); full verify 1 14.45 vs 14.59 (#3409), 14.77 vs 14.72 (#3418): noise, so off. At
# B=16/32 block 0 waits on the startup burst's landing, not on block 1's issue, so it ties or loses: sliding 32
# +0.07..+0.25, sliding 16 -0.03..+0.07, full 16 / 32 +0.6 / +1.2 (the trim loop pays for its per-block branches)
LZ_DEF = 1
LZF_DEF = 0


def verify_params(cfg, data):
    p = _verify_params0(cfg, data)
    # 003: a lone request's sliding verify fills 33 of 132 SMs (one block per split), so its splits run one KV head
    # per CTA instead: 66 CTAs, each gathering and converting half the bytes with one consumer warpgroup
    one = bool(cfg["window"]) and cfg["batch"] * (cfg["num_kv_heads"] // 2) == 1
    if p.get("v2") == 5 and not p.get("nomax") and (one or V5_HEAD_ALL):
        p = dict(p, head1=1)
        if one and not SV1_OKR:
            p = dict(p, okr=0)
    elif (SV_HEAD and p.get("v2") == 5 and cfg["window"] and p["nsplit"] >= 8
          and 2 * cfg["batch"] * (cfg["num_kv_heads"] // 2) * p["nsplit"] <= 2 * _num_sms()):
        # at most 4 cached blocks per split and one wave of two CTAs per SM: one KV head per CTA with its own two
        # producer warps beats the pair CTA (one per SM) there
        # 048 #2681: the folded combine costs +0.33 us on this path (sliding verify 16) while it pays on the pair kernel
        p = dict(p, head1=1, npw=2, fold=SVH_FOLD)
    elif FV1_HEAD and p.get("v2") == 5 and not p.get("nomax") and cfg["batch"] * (cfg["num_kv_heads"] // 2) == 1:
        # 009: a lone request's full verify the same way at half the pair splits (the same CTA count, half the FP32
        # partials, a half-width combine) with the combine as a dependent launch, which the pair kernel's CTAs had
        # no room for (#1354, us: 15.7 vs 16.7-16.8; head1 alone 16.9-17.1, sk 3 18.1)
        # 016 (#1916, us): seq read once per CTA through shared memory: 15.14/15.36/14.99 vs 15.97/15.81/15.70
        p = dict(p, head1=1, nsplit=max(1, p["nsplit"] // 2), pdl=1, sq5=int(FV1_SQ))
    if p.get("head1") and V5_QE_ALL:  # tests only: the whole entry chain on every head1 shape
        p = dict(p, qe5=1, sq5=1)
    if V5_SQ_ALL and p.get("v2") == 5:  # tests only: seq through shared memory on every v5 verify shape
        p = dict(p, sq5=1)
    if (SV_LAZY or SV_SPEC) and cfg["window"] and p.get("v2") == 5 and p.get("mini"):
        p = dict(p, lazy=8, spec=int(SV_SPEC))
    if p.get("v2") == 5 and not p.get("ramp") and not p.get("sq5") and 2 <= cfg["batch"] <= 32:
        if V5_ORD_ALL:
            p = dict(p, ord=V5_ORD_ALL)
        elif FV_ORD and not cfg["window"] and p.get("nomax") == 7:
            p = dict(p, ord=FV_ORD)
    return p


def _verify_params0(cfg, data):
    """wgmma verify kernels (v4, v5): 64-key blocks; splits sized for ~2 CTAs per SM."""
    batch = cfg["batch"]
    kb = cfg["num_kv_heads"] // 2
    blocks = _cdiv((_n_max(cfg, data) if data is not None else cfg["window"]) + 8, 64)
    if cfg["window"]:
        nsplit = max(1, min(blocks, round(128 / (batch * kb))))
        if V5_ALL:
            # mini: blocks hold only the cached keys (32 per full window, not 33) and the own keys run as a gather-free
            # 8-key step after the loop. #681 same node: verify 1 (33 one-block splits) 7.2/7.3 vs 7.8/8.3 us, but
            # B=16/32 (5 -> 4, 9 -> 8 blocks per CTA) 12.1/15.9 vs 11.7/15.6: the serial tail costs more than a block
            mini = int(V5_MINI_ALL or V5_MINI_PRE or nsplit >= blocks)
            return dict(V5P, **(V5W4 if batch * kb >= 8 or V5_W4_ALL else {}), nsplit=nsplit, mini=mini,
                        okr=int(V5_OKR))
        return dict(V4, nsplit=nsplit)  # QK issued before the V conversion (qe): -0.2 to -0.6 us here
    else:  # ~528 CTAs (two waves of 2 per SM) at large batch, at least 8 blocks per CTA; else one wave of 264
        # floored, never past the wave: 16 CTAs over 528 run as a third short wave, +16-19% at B=16/32, while 16
        # under cost 1-3% (008); round() went over at B x pairs 5, 9, 10, 13, 14, 19, 23, 27, 28, 30, ...
        nsplit = 528 // (batch * kb)
        if nsplit > _cdiv(blocks, 8):
            nsplit = min(264 // (batch * kb), _cdiv(blocks, 4))
        nsplit = max(1, nsplit)
        # 055 (cc-attn): two waves only where 056's ramp takes them (>= 64 blocks per CTA), else one wave (B=16: 16
        # splits, not 33): the batch-major second wave's tail depends on which requests land in it; one wave was
        # 1.0-2.7 us faster on every request order of the scored lengths (#3179)
        # 057: where 056's order pairs request slot y with y + B/2 on an SM (one KV pair per request, 8..32 requests),
        # one wave beats the ramp at any length: B=32 8 splits 196.0-196.4 vs the ramp's 199.2-200.0 us (#3265 x3)
        fold = FV_ORD and kb == 1 and 8 <= batch <= 32
        if FV_W1 and batch * kb * nsplit > 264 and (blocks < 64 * nsplit or fold):
            nsplit = max(1, 264 // (batch * kb))
    if V5_FULL or V5_ALL:  # full layers: lazy rescale + warp-uniform descriptors (037: -8% at B=16/32; on sliding
        # layers the doubled consumer code is 0.4-1.8 us slower, so they keep the plain loop)
        if batch * kb >= 8 or V5_W4_ALL or V5_ORD_ALL:
            # 055: no block max on long loops (>= 32 blocks per CTA: -3% at B=16/32; +3% at B=1, 19 blocks)
            nm = ({"nomax": 7, "trim": int(V5_TRIM), "unr": V5_UNR}
                  if blocks >= NM7_BLK * nsplit or V5_NOMAX_ALL or V5_ORD_ALL else {})
            if nm.get("unr", 0) & 1:  # 018: the producer's trim spills at setmaxnreg 40 (#2310); 48 fits the CTA exactly
                nm["preg"] = 48
            # 056: long CTAs (>= 64 blocks) in more than one wave: split-major launch with sizes ramping 1.25x ->
            # 0.75x, so the late CTAs are short (-2% at B=32, 78 blocks; +1% at B=16, 37 blocks, so not there)
            if (blocks >= 64 * nsplit and batch * kb * nsplit > 264) or V5_RAMP_ALL:
                nm["ramp"] = 2
            return dict(dict(V5P, **V5W4, sk=3, nsplit=nsplit, **V5FU), **nm)
        return dict(V5P, nsplit=nsplit, **V5FU)
    return dict(V4, nsplit=nsplit, cluster=CL_ALL, qe=0)  # qe: +0 to +1.8 us on full layers


def _v5_smem(sk, nv=3, mini=0):
    # K + V E4M3 stages, FP16 V stages, Q, alignment, mbarriers (+ the own-key tiles 1 KB further on)
    return sk * 16384 + nv * 16384 + 8192 + 1024 + (6144 if mini else 256)


def run_verify(data, params):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    kb = hkv // 2
    m = 16 * length
    page = cfg["page_size"]
    vbs = 64 if params.get("v2") in (3, 4, 5) else (params.get("vb", 32) if params.get("v2") else 32)
    nsplit = max(1, min(params["nsplit"], _cdiv(_n_max(cfg, data) + 8, vbs)))
    cluster = bool(params.get("v2") == 4 and params.get("cluster", 0))
    # 036 (#1237): the full layers' combine as a dependent launch at batch x pairs >= 2 too (full verify 16/32
    # -0.5/-1.5 us); a lone request's full verify keeps the plain launch (#903/#906: PDL 17.2 vs 16.4-16.7 us)
    pdl = int(bool(params.get("v2") in (4, 5) and params.get("pdl", bool(cfg["window"]) or batch * kb > 1)))
    if cluster:  # cluster size = nsplit: a power of two that divides the 128 rows
        nsplit = 1 << (min(nsplit, params.get("cmax", 8)).bit_length() - 1)
    nsp = triton.next_power_of_2(nsplit)
    qkv = data["qkv"].view(batch * length, -1)
    dev = qkv.device
    part_o = torch.empty((batch * kb * nsplit * m, 64), dtype=torch.float32, device=dev)
    part_m = torch.empty((batch * kb * nsplit * m,), dtype=torch.float32, device=dev)
    part_l = torch.empty_like(part_m)
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
    scaled = cfg["kv_scale"] != 1.0
    score = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    theta = float(cfg["rope_theta"] or 1.0)
    defs = {"HQ": hq, "HKV": hkv, "PS": page.bit_length() - 1, "WINDOW": cfg["window"],
            "ROPE": int(bool(cfg["rope_theta"])), "SCALED": int(scaled), "STAGES": params["stages"],
            "NSPLIT": nsplit, "PF": params["pf"], "CLUSTER": int(cluster), "PDLT": pdl}
    v2 = params.get("v2", 0)
    vb = params.get("vb", 32) if v2 else 32
    smem = params["stages"] * 2 * vb * 128
    if v2 == 4:
        vb = 64
        defs.update({"V4": 1, "VMINB": params.get("minb", 2), "V4DEFER": params.get("defer", 1), "V4DB": params.get("db", 1), "ABL": params.get("abl", 0), "V4SYNC": params.get("sync", 0), "V4QSS": params.get("qss", 0), "V4WG": params.get("wg", 0), "V4MN": params.get("mn", 0), "V4QE": params.get("qe", 0),
                     "V4ONE": params.get("one", 0)})
        if params.get("one", 0):  # needs the FP16 V tile double-buffered, QK after the barrier
            defs["V4DB"], defs["V4QE"] = 1, 0
        k = _cuda_kernel(defs, "attn_verify4")
        smem = params["stages"] * 2 * 64 * 128 + (32768 if defs["V4DB"] else 16384) + 16384 + 1024
    elif v2 == 5:
        vb = 64
        npw = params.get("npw", 2)
        assert npw in (1, 2, 4)
        defs.update({"V5": 1, "VMINB": params.get("minb", 2), "SK": params.get("sk", 2), "NPW": npw,
                     "PREG": params.get("preg", 24), "CREG": params.get("creg", 104), "V5E2I": params.get("e2i", 0), "NV": params.get("nv", 3),
                     "V5PVH": params.get("pvh", 1), "V5LAZY": params.get("lazy", 0), "V5UNI": params.get("uni", 0), "V5SPEC": params.get("spec", 0), "V5L2": params.get("l2", 0), "V5NOMAX": params.get("nomax", 0),
                     "V5NMT": params.get("nmt", 32768), "V5CAT": params.get("cat", "1e30f"), "V5RCALL": params.get("rcall", 0), "V5RAMP": params.get("ramp", 0),
                     "V5MINI": params.get("mini", 0), "V5MPRE": params.get("mpre", 1), "V5HEAD": params.get("head1", 0),
                     "V5EXPI": params.get("expi", 1), "V5KF": int(bool(params.get("vkf", V5KF_DEF))),
                     "V5VCF": int(bool(params.get("vcf", V5VCF_DEF and not (cfg["window"] and batch * kb == 1))))})
        defs["V5OKR"] = int(bool(params.get("okr", 0) and params.get("mini", 0) and not params.get("uni", 0)))
        hd1 = bool(params.get("head1", 0))
        defs["V5QE"] = int(hd1 and bool(params.get("qe5", 0)))
        defs["V5SQ"] = int(bool(params.get("sq5", 0)))
        defs["V5TRIM"] = int(bool(params.get("trim", 0) and params.get("nomax", 0) == 7))
        defs["V5UNR"] = int(params.get("unr", 0)) & 7 if defs["V5TRIM"] and defs["SK"] == defs["NV"] else 0
        lz = (LZ_DEF if cfg["window"] else LZF_DEF) and batch * kb == 1
        defs["V5LZ"] = int(bool(params.get("lz", lz)))
        ordv = int(params.get("ord", 0))
        if params.get("ramp") or defs["V5SQ"] or not 2 <= batch <= 32 or 16 * (defs["SK"] + defs["NV"]) > 240:
            ordv = 0
        defs["V5ORD"] = ordv
        hord = HORD_DEF if not cfg["window"] else 0
        defs["V5HORD"] = int(params.get("hord", hord)) if hd1 and not params.get("ramp") and not ordv else 0
        k = _cuda_kernel(defs, "attn_verify5")
        smem = _v5_smem(defs["SK"], defs["NV"], defs["V5MINI"])
    elif v2 == 3:
        vb = 64
        defs.update({"V3": 1, "VMINB": params.get("minb", 2)})
        k = _cuda_kernel(defs, "attn_verify3")
        smem = params["stages"] * 2 * 64 * 128 + 16384 + 1024
    elif v2:
        defs.update({"VB": vb, "VMINB": params.get("minb", 2)})
        k = _cuda_kernel(defs, "attn_verify2")
    else:
        k = _cuda_kernel(defs, "attn_verify")
    args = (_ptr(qkv), _ptr(data["k_cache"]), _ptr(data["v_cache"]), _ptr(data["page_table"]),
            _ptr(data["seq_lens"]), _ptr(data["cache_loc"]), _ptr(data["k_scale"]), _ptr(data["v_scale"]),
            _ptr(part_o), _ptr(part_m), _ptr(part_l),
            np.int32(qkv.stride(0)), np.int32(data["page_table"].stride(0)), np.float32(score), np.float32(theta))
    if v2 in (4, 5):
        args = args + (_ptr(out),)
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        h1 = 2 if v2 == 5 and params.get("head1", 0) else 1  # head1: one CTA per KV head of each pair
        grid = (batch, nsplit, kb * h1) if v2 == 5 and params.get("ramp") else (nsplit, batch, kb * h1)
        if v2 == 5 and defs.get("V5HORD") == 1:
            grid = (2 * nsplit, batch, kb)
        k(grid, ((256 // h1) + 32 * params.get("npw", 2) if v2 == 5 else 256 if v2 else 128,), args, shared_mem=smem)
    if cluster:
        return out
    rb, cw, csc = params.get("crb", 1), params.get("cw", 2), params.get("csc", 32)
    if "crb" not in params:  # rows per program by split count (sweep of 014)
        rb, cw, csc = (8, 4, 8) if nsplit <= 8 else (4, 4, 16) if nsplit <= 16 else (2, 4, 64) if nsplit <= 64 else (1, 8, min(nsp, 512))  # 050/051: every split in one pass (up to 512)
        if not cfg["window"] and 8 < nsplit <= 16 and params.get("cw26", CW26_DEF):
            rb = 8  # cu-attn-prof 026 (#2775; cu-attn-verify 012-comb): full verify 32 -0.5/-0.58 us
    _combine[(batch * kb * m // rb,)](
        part_o, part_m, part_l, qkv, out, data["v_scale"], qkv.stride(0), RMS_EPS,
        NSPLIT=nsplit, NSP=nsp, RB=rb, SC=min(nsp, csc), L=length, HQ=hq, HKV=hkv, SCALED=scaled, num_warps=cw,
        PDL=pdl, FOLD=int(params.get("fold", FOLD_DEF)), launch_pdl=bool(pdl))
    return out


def kernel_fn(data):
    cfg = data["config"]
    page = cfg["page_size"]
    if (page & (page - 1)) != 0 or cfg["q_len"] not in (1, 8):
        return _torch_step(data)
    if cfg["q_len"] == 8:
        return run_verify(data, verify_params(cfg, data))
    return run(data, default_params(cfg, data))


COMBINES = [(1, 2, 32), (1, 4, 64), (1, 8, 128), (1, 8, 256), (2, 4, 32), (4, 4, 16), (4, 8, 32), (8, 8, 16), (8, 4, 8)]


def sweep_space(cfg):
    # 034: conflict-free FP16 V stores in attn_verify5's producer (default) vs 063-stk6's (vcf 0), x6 alternated, on
    # every verify shape
    if cfg["q_len"] != 8:
        return []
    vs = ({"tag": "default"}, {"vcf": 0})
    return [dict(v, rep=r) for r in range(6) for v in vs]


def kernel_fn_variant(data, state, params):
    cfg = data["config"]
    if params.get("tag") == "default":
        return kernel_fn(data)
    if params.get("tag") == "w2":
        return run_verify(data, dict(verify_params(cfg, data), nsplit=528 // cfg["batch"]))
    if cfg["q_len"] == 1:
        return run(data, dict(default_params(cfg, data), **params))
    return run_verify(data, dict(verify_params(cfg, data), **params))
