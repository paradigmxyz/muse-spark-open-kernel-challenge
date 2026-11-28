// Persistent W13/SiLU/W2 over canonical rot4 records.
// Warp 0 produces TMA tiles, warp 1 releases W13 completions, warp 2 loads row metadata;
// NWG consumer warpgroups share the activation/weight stage ring and item ring.
// The rot4 weight encoding and its decode (dec_rot4, scale_pairs) derive from bigboateng's open-kernel-challenge
// solution (https://github.com/operatorstack/open-kernel-challenge-solutions), MIT License:
//
// Copyright (c) 2026 bigboateng
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// experts_decode._cu_source injects NWG, TPW, NMAXR, SK, NS, PREGS, CREGS,
// BPW, MSNB, NBV, MMA specializations and dispatch cases for hidden size 4096.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
struct __align__(64) TMap {
  u64 v[16];
};

#define G (NWG * TPW)  // weight tiles per item
#ifndef CPS
#define CPS 1  // resident CTAs per SM (the launch bound)
#endif
#ifndef W2PIPE
#define W2PIPE 0  // W2 stages wait for their own W13 items' ready bits, not the whole chunk
#endif
#ifndef WFMT
#define WFMT 0  // weights: 0 NVFP4 rot4 records, 1 BF16 checkpoint tiles (tensor maps)
#endif
#define HPS (SK / 128)
#define KCH (SK / 64)
#define NSTG (4096 / SK)
#define WREC 4608
#define WTILE (WFMT ? KCH * 8192 : WREC * HPS)  // one tile's weight bytes per stage
#define WSTAGE (G * WTILE)
#define XTILE (NMAXR * 128)
#define XSTAGE (KCH * XTILE)
#define NI 4
#define NI13 (128 / G)
#define NI2 (64 / G)
#define NCW (NWG * 4)
#define NTHR (128 + NWG * 128)
#define OFF_X 0
#define OFF_W (OFF_X + NS * XSTAGE)
#define OFF_BAR (OFF_W + NS * WSTAGE)
#define NR 4  // W13 completions in flight to the releaser warp
#define OFF_ITEM (OFF_BAR + 8 * (2 * NS + 2 * NI + 2 * NR))
#define ISLOT (32 + 8 * NMAXR)  // item slot: 8 ints, then the chunk's pair indices, then (POOL_NORM) row rstd
#define OFF_DONE (OFF_ITEM + ISLOT * NI)
#define RQ(b) ((b) + OFF_DONE + 4 * NR)  // the row warp's request ring (one per item slot)
#define SMEM_USED (OFF_DONE + 4 * NR + 8 * NI)

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 r;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ void mbar_init(u32 b, u32 c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect(u32 b, u32 tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u32 b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}
// predicated (not branched): a divergent branch inside the wgmma pipeline makes ptxas serialize it (C7512)
__device__ __forceinline__ void mbar_arrive_if(u32 b, u32 pred) {
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; @p mbarrier.arrive.shared::cta.b64 _, [%0]; }" ::"r"(b), "r"(pred)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(u32 b, u32 ph) {
  u32 ok;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok)
                 : "r"(b), "r"(ph)
                 : "memory");
  } while (!ok);
}
__device__ __forceinline__ void
bulk_g2s_h(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {  // with an L2 policy
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
          "r"(dst),
      "l"(src),
      "r"(bytes),
      "r"(bar),
      "l"(pol)
      : "memory");
}
__device__ __forceinline__ void tma3d(u32 dst, const TMap* m, int c0, int c1, int c2, u32 bar, u64 pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3, %4}], [%5], %6;" ::"r"(dst),
      "l"(m),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(bar),
      "l"(pol)
      : "memory");
}
__device__ __forceinline__ void
tma5d(u32 dst, const TMap* m, int c0, int c1, int c2, int c3, int c4, u32 bar, u64 pol) {
  asm volatile(
      "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::"r"(dst),
      "l"(m),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(c3),
      "r"(c4),
      "r"(bar),
      "l"(pol)
      : "memory");
}
struct XMaps {
  TMap m[NMAXR / 8];
};  // box (64 columns, 8 (k + 1) rows, KCH chunks) of a chunk-major [64][P][64] buffer
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a)
               : "memory");
  return v;
}
__device__ __forceinline__ u32 lds32(u32 a) {
  u32 v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void sts32(u32 a, u32 v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
#if W2PIPE && !WFMT && NWG * TPW != 4
#error "W2PIPE on NVFP4: one meta word of ready bits per chunk (32 W13 items)"
#endif
#define RDY(p) (WFMT ? (int*)(p).unused : (p).meta + 2)  // W13 ready bits, NI13 per chunk
#define IPS (SK / 32 / G)                                // W13 items whose inter columns one W2 stage reads
__device__ __forceinline__ void red_release_or(int* p, u32 v) {
  asm volatile("red.release.gpu.global.or.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// K-major, 128-byte swizzle: SBO = 1024 B (8 rows of 128 B), LBO unused (1)
__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ u32 bf2pk(float hi, float lo) {  // [bf16(hi) | bf16(lo)], RN
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float ex2ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
// [bf16(a * g) | bf16(b * h)]; a and b rounded to BF16 before the global scale first, as Marlin writes
__device__ __forceinline__ u32 mpk(float a, float b, float g, float h) {
  const u32 r = bf2pk(a, b);
  a = __uint_as_float(r & 0xffff0000u);
  b = __uint_as_float(r << 16);
  return bf2pk(a * g, b * h);
}

#include "rot4.cuh"
// mma.sync path (small N): B fragments by ldmatrix from the 128-byte-swizzled tile, no warpgroup synchronization
__device__ __forceinline__ void ldsm_x4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void ldsm_x2(u32 a, u32& r0, u32& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a) : "memory");
}
__device__ __forceinline__ void hmma(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int NB>
struct MMA;
__MMA_STRUCTS__

// wgmma.fence ordering the decode's writes of a register set before the wgmmas that read it
__device__ __forceinline__ void pin_a(u32 (&a)[TPW][8 * BPW]) {
#pragma unroll
  for (int u = 0; u < TPW; u++)
#pragma unroll
    for (int q = 0; q < BPW; q++)
      asm volatile(""
                   : "+r"(a[u][8 * q + 0]),
                     "+r"(a[u][8 * q + 1]),
                     "+r"(a[u][8 * q + 2]),
                     "+r"(a[u][8 * q + 3]),
                     "+r"(a[u][8 * q + 4]),
                     "+r"(a[u][8 * q + 5]),
                     "+r"(a[u][8 * q + 6]),
                     "+r"(a[u][8 * q + 7])::"memory");
}
__device__ __forceinline__ void wg_fence(u32 (&a)[TPW][8 * BPW]) {
  pin_a(a);
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
// all but the newest group complete; the older set's registers stay live up to here
__device__ __forceinline__ void wg_wait1(u32 (&a)[TPW][8 * BPW]) {
  asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
  pin_a(a);
}

struct Prm {     // the kernel's parameters, read from the constant bank where used (no registers held for them)
  XMaps xa, xb;  // W13's activations (xs), W2's (inter)
#if WFMT
  TMap w13m, w2m;  // gate_up as [E][I / 8][2][8][H] (5-D), down as [E][H][I] (3-D)
#endif
  const unsigned char* w13;
  const unsigned char* w2;
  const float* gs13;
  const float* gs2;
  const int* chunks;
  int* meta;
  const int* sorted_pairs;
  const float* ssq;
  u16* inter;
  u16* y;
  const void* unused;  // pads eps..cmax to the offsets written by experts_decode._cu_params
  float eps;
  int psq;
  int P;
  int cmax;  // cmax: the W13 phase's chunk order sits at meta[2 + cmax ...]
};
// a consumer thread's ring positions: the stage ring (s, ph) and the releaser ring (dslot, dph)
struct Cs {
  u32 s, ph, dslot, dph;
};

#define FULL(b) ((b) + OFF_BAR)
#define EMPTY(b) ((b) + OFF_BAR + 8 * NS)
#define ITF(b) ((b) + OFF_BAR + 16 * NS)
#define ITE(b) ((b) + OFF_BAR + 16 * NS + 8 * NI)
#define DFULL(b) ((b) + OFF_BAR + 16 * NS + 16 * NI)
#define DEMPTY(b) ((b) + OFF_BAR + 16 * NS + 16 * NI + 8 * NR)

// W13 item done: each consumer warp hands its stores to the releaser warp (mbarrier release / acquire); the releaser
// then fences the generic writes for the async proxy and counts the item on the chunk (release, gpu scope).
__device__ __forceinline__ void done_w13(Cs& cs, u32 base, int chunk) {
  const u32 lane = threadIdx.x & 31, cw = (threadIdx.x >> 5) - 4;
  __syncwarp();
  mbar_wait(DEMPTY(base) + 8 * cs.dslot, cs.dph ^ 1);
  asm volatile(
      "{ .reg .pred p; setp.eq.u32 p, %2, 0; @p st.shared.u32 [%0], %1; }" ::"r"(base + OFF_DONE + 4 * cs.dslot),
      "r"((u32)chunk),
      "r"(lane | cw)
      : "memory");
  mbar_arrive_if(DFULL(base) + 8 * cs.dslot, lane == 0);
  __syncwarp();
  if (++cs.dslot == NR) {
    cs.dslot = 0;
    cs.dph ^= 1;
  }
}

#if WFMT
// BF16 weights: the item's G tiles (64 rows x 64 K each, 128-byte swizzled) and the activation tile both from shared
// memory (SS wgmma); SiLU(gate) * up in FP32 then one rounding, as stock
#else
#endif
template <int NB>
__device__ __forceinline__ void consume(
    const Prm& p,
    Cs& cs,
    const u32 base,
    const int e,
    const int r0,
    const int nr,
#if WFMT
    const int tile0,
    const int is13,
    const int chunk,
    const u32 xt,
    const u32 slot) {
#else
    const int tile0,
    const int is13,
    const int chunk,
    const u32 XT,
    const u32 slot) {
  // XT: one 64-K chunk's activation tile (npad rows of 128 B, as the TMA box lays them out); the wgmma reads 8 NB
  // rows (NB from the compiled set, >= npad / 8): rows past npad are other data and only feed discarded columns
#endif
  constexpr int ND = 4 * NB;
  float acc[TPW][ND];
#if WFMT
  const u32 lane = threadIdx.x & 31, wg = (threadIdx.x - 128) >> 7, wiw = (threadIdx.x >> 5) & 3;
  const u32 lead = lane == 0;
#else
  u32 a[2][TPW][8 * BPW];
  const u32 ctid = threadIdx.x - 128;
  const u32 woff = (ctid & 127) * 16;
  const u32 lead = (threadIdx.x & 31) == 0;
  const u64 xt16 = XT >> 4;  // descriptor units (16 B) per 64-K chunk tile
#endif
  u32 s = cs.s, ph = cs.ph;
#if WFMT
#else
  if constexpr (NB <= MSNB) {  // mma.sync: each warp its own 16-row slabs; B by ldmatrix (rows n = lane-chosen)
#pragma unroll
    for (int u = 0; u < TPW; u++)
#pragma unroll
      for (int i = 0; i < ND; i++)
        acc[u][i] = 0.f;
    const u32 ln = threadIdx.x & 31;
    const u32 nrow = (NB >= 2 ? 8 * (ln >> 4) : 0) + (ln & 7), kh = (ln >> 3) & 1;
    u32 boff[4];  // per k16 position kk8 = 2 x (0..3) in a 64-K chunk: row n's 16-B group (kk8 + kh), swizzled
#pragma unroll
    for (int k = 0; k < 4; k++)
      boff[k] = nrow * 128 + (((2 * k + kh) ^ (nrow & 7)) << 4);
    for (int ks = 0; ks < NSTG; ks++) {
      mbar_wait(FULL(base) + 8 * s, ph);
      const u32 wst = base + OFF_W + s * WSTAGE + (ctid >> 7) * TPW * WREC;
      const u32 xst = base + OFF_X + s * XSTAGE;
      uint4 c0[TPW], c1[TPW];
      u32 se[TPW], so[TPW];
#pragma unroll
      for (int u = 0; u < TPW; u++) {
        const u32 rec = wst + u * WREC;
        c0[u] = lds128(rec + woff);
        c1[u] = lds128(rec + 2048 + woff);
        scale_pairs(lds32(rec + 4096 + (woff >> 2)), se[u], so[u]);
      }
#pragma unroll
      for (int hh = 0; hh < HPS; hh++) {
#pragma unroll
        for (int jj = 0; jj < 4; jj++) {
          u32 av[TPW][8];
#pragma unroll
          for (int u = 0; u < TPW; u++) {
            const u32 w0 = jj == 0 ? c0[u].x : jj == 1 ? c0[u].y : jj == 2 ? c0[u].z : c0[u].w;
            const u32 w8 = jj == 0 ? c1[u].x : jj == 1 ? c1[u].y : jj == 2 ? c1[u].z : c1[u].w;
            dec_rot4(w0, w8, jj < 2 ? se[u] : so[u], av[u]);
          }
          const u32 xc = xst + (2 * hh + (jj >> 1)) * XT;  // the 64-K chunk tile of steps 2jj, 2jj + 1
#pragma unroll
          for (int st = 0; st < 2; st++) {
            const int k16 = (2 * jj + st) & 3;
            u32 bf[NB][2];  // n8 block nb: rows 8 nb..8 nb + 7, k halves; x4 loads two blocks (16 rows)
            if (NB == 1) {
              ldsm_x2(xc + boff[k16], bf[0][0], bf[0][1]);
            } else {
#pragma unroll
              for (int pp = 0; pp < NB / 2; pp++)
                ldsm_x4(xc + pp * 2048 + boff[k16], bf[2 * pp][0], bf[2 * pp][1], bf[2 * pp + 1][0], bf[2 * pp + 1][1]);
            }
            if (hh + 1 < HPS && jj == 3 && st == 1) {
#pragma unroll
              for (int u = 0; u < TPW; u++) {
                const u32 rec = wst + ((hh + 1) * G + u) * WREC;
                c0[u] = lds128(rec + woff);
                c1[u] = lds128(rec + 2048 + woff);
                scale_pairs(lds32(rec + 4096 + (woff >> 2)), se[u], so[u]);
              }
            }
            if (hh + 1 == HPS && jj == 3 && st == 1) mbar_arrive_if(EMPTY(base) + 8 * s, lead);
#pragma unroll
            for (int u = 0; u < TPW; u++)
#pragma unroll
              for (int nb = 0; nb < NB; nb++)
                hmma(
                    &acc[u][4 * nb],
                    av[u][4 * st],
                    av[u][4 * st + 1],
                    av[u][4 * st + 2],
                    av[u][4 * st + 3],
                    bf[nb][0],
                    bf[nb][1]);
          }
        }
      }
      if (++s == NS) {
        s = 0;
        ph ^= 1;
      }
    }
  }
  float g_pre = 0.f;
  int rid_pre[2 * NB];
  if constexpr (NB > MSNB) {
#endif
  for (int ks = 0; ks < NSTG; ks++) {
#if WFMT
    const u32 prev = s == 0 ? NS - 1 : s - 1;
#else
      const u32 prev = s == 0 ? NS - 1 : s - 1;  // the stage before s in ring order
#endif
    mbar_wait(FULL(base) + 8 * s, ph);
#if WFMT
    const u32 wst = base + OFF_W + s * WSTAGE + wg * TPW * WTILE;
    const u32 xst = base + OFF_X + s * XSTAGE;
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#else
      const u32 wst = base + OFF_W + s * WSTAGE + (ctid >> 7) * TPW * WREC;
      const u64 dst = desc_sw128(base + OFF_X + s * XSTAGE);  // the stage's first chunk tile; + 2 per k16 step
      uint4 c0[TPW], c1[TPW];
      u32 se[TPW], so[TPW];
#endif
#pragma unroll
#if WFMT
    for (int kc = 0; kc < KCH; kc++)
#else
      for (int u = 0; u < TPW; u++) {
        const u32 rec = wst + u * WREC;  // stage layout [half][tile][4608]
        c0[u] = lds128(rec + woff);
        c1[u] = lds128(rec + 2048 + woff);
        scale_pairs(lds32(rec + 4096 + (woff >> 2)), se[u], so[u]);
      }
#endif
#pragma unroll
#if WFMT
      for (int k4 = 0; k4 < 4; k4++) {
        const u64 db = desc_sw128(xst + kc * xt) + 2 * k4;
        const u32 acc_on = (ks | kc | k4) != 0;
#else
      for (int hh = 0; hh < HPS; hh++) {
#endif
#pragma unroll
#if WFMT
        for (int u = 0; u < TPW; u++)
          MMA<NB>::mma(acc[u], desc_sw128(wst + (u * KCH + kc) * 8192) + 2 * k4, db, acc_on);
#else
        for (int jb = 0; jb < 4 / BPW; jb++) {  // a batch: BPW word pairs of each tile, 2 BPW k16 steps
          const int b = jb & 1;                 // A register set: the decode fills one while the other's wgmmas run
#pragma unroll
          for (int q = 0; q < BPW; q++) {
            const int jj = jb * BPW + q;
#pragma unroll
            for (int u = 0; u < TPW; u++) {
              const u32 w0 = jj == 0 ? c0[u].x : jj == 1 ? c0[u].y : jj == 2 ? c0[u].z : c0[u].w;
              const u32 w8 = jj == 0 ? c1[u].x : jj == 1 ? c1[u].y : jj == 2 ? c1[u].z : c1[u].w;
              dec_rot4(w0, w8, jj < 2 ? se[u] : so[u], *reinterpret_cast<u32(*)[8]>(&a[b][u][8 * q]));
            }
          }
          if (hh + 1 < HPS && jb + 1 == 4 / BPW) {
#pragma unroll
            for (int u = 0; u < TPW; u++) {
              const u32 rec = wst + ((hh + 1) * G + u) * WREC;
              c0[u] = lds128(rec + woff);
              c1[u] = lds128(rec + 2048 + woff);
              scale_pairs(lds32(rec + 4096 + (woff >> 2)), se[u], so[u]);
            }
          }
          wg_fence(a[b]);
#pragma unroll
          for (int q = 0; q < BPW; q++) {
            const int jj = jb * BPW + q;
            // steps 2jj, 2jj + 1 of the half: chunk 2 hh + jj / 2, byte offset 64 (jj & 1) (+ 32)
            const u64 d0 = dst + (u64)(2 * hh + (jj >> 1)) * xt16 + (u64)((jj & 1) * 4);
            const u32 first = (ks | hh | jj) != 0;
#pragma unroll
            for (int u = 0; u < TPW; u++) {
              u32* const ar = &a[b][u][8 * q];
              MMA<NB>::mma(acc[u], ar[0], ar[1], ar[2], ar[3], d0, first);
              MMA<NB>::mma(acc[u], ar[4], ar[5], ar[6], ar[7], d0 + 2, 1u);
            }
          }
          wg_commit();
          wg_wait1(a[b ^ 1]);
          if (hh == 0 && jb == 0)  // the previous stage's last group has completed: release it
            mbar_arrive_if(EMPTY(base) + 8 * prev, lead & (ks > 0));
#endif
      }
#if WFMT
    asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;" ::: "memory");
    mbar_arrive_if(EMPTY(base) + 8 * prev, lead & (ks > 0));  // the previous stage's group has completed
#else
      }
#endif
    if (++s == NS) {
      s = 0;
      ph ^= 1;
    }
#if WFMT
#else
    }
    if constexpr (NMAXR <= 64) {
      const u32 t4 = threadIdx.x & 3;
      asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(g_pre) : "l"(is13 ? p.gs13 + e : p.gs2 + e) : "memory");
      if (!is13) {
#pragma unroll
        for (int j = 0; j < 2 * NB; j++)
          rid_pre[j] = (int)lds32(slot + 32 + 4 * (8 * (j >> 1) + 2 * t4 + (j & 1)));
      }
#endif
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int u = 0; u < TPW; u++)
    MMA<NB>::pin(acc[u]);
  mbar_arrive_if(EMPTY(base) + 8 * (s == 0 ? NS - 1 : s - 1), lead);
#if WFMT
#else
  }  // wgmma path
#endif
  cs.s = s;
  cs.ph = ph;
  // epilogue: thread (warp wiw, lane 4 i + t4) holds rows 16 wiw + i (+ 8) of each tile, columns 8 nb + 2 t4 (+ 1)
#if WFMT
#else
  const u32 lane = threadIdx.x & 31, wg = (threadIdx.x - 128) >> 7, wiw = (threadIdx.x >> 5) & 3;
#endif
  const u32 i = lane >> 2, t4 = lane & 3;
#if WFMT
  if (is13) {  // rows 16 wiw + i / + 8: gate / up of inter column 32 tile + 8 wiw + i
    const int col0 = 32 * (tile0 + wg * TPW) + 8 * wiw + i;
#else
  if (is13) {
    float g_msnb;
    if constexpr (NB <= MSNB || NMAXR > 64)
      asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(g_msnb) : "l"(p.gs13 + e) : "memory");
    const int col0 = 32 * (tile0 + wg * TPW) + 8 * wiw + i;  // W2's logical K position of tile u: + 32 u
#endif
    u16* ib[TPW];  // chunk-major inter: column L of row R at ((L / 64) P + R) 64 + L % 64
#pragma unroll
    for (int u = 0; u < TPW; u++)
      ib[u] = p.inter + ((size_t)((col0 + 32 * u) >> 6) * p.P + r0) * 64 + ((col0 + 32 * u) & 63);
#if WFMT
#else
    const float g = (NB > MSNB && NMAXR <= 64 ? g_pre : g_msnb) * 128.f;
    // every row scale loaded first, then branch-free math (independent chains per row) and predicated stores
    float rsv[2 * NB];
#pragma unroll
    for (int j = 0; j < 2 * NB; j++)
      rsv[j] = g;
#endif
#pragma unroll
    for (int nb = 0; nb < NB; nb++)
#pragma unroll
      for (int u = 0; u < TPW; u++) {
#if WFMT
        const u32 h0 = bf2pk(acc[u][4 * nb], acc[u][4 * nb + 2]);  // rows n, n + 1: [gate | up] in bf16
        const u32 h1 = bf2pk(acc[u][4 * nb + 1], acc[u][4 * nb + 3]);
        const float g0 = __uint_as_float(h0 & 0xffff0000u), u0 = __uint_as_float(h0 << 16);
        const float g1 = __uint_as_float(h1 & 0xffff0000u), u1 = __uint_as_float(h1 << 16);
        const u32 vv = bf2pk(g0 / (1.f + __expf(-g0)) * u0, g1 / (1.f + __expf(-g1)) * u1);
#else
        // bf16 pairs [hi | lo] by one cvt each: the same RN rounding as bf16r / f2bf, bit for bit
        const u32 h0 = mpk(acc[u][4 * nb], acc[u][4 * nb + 2], rsv[2 * nb], rsv[2 * nb]);
        const u32 h1 = mpk(acc[u][4 * nb + 1], acc[u][4 * nb + 3], rsv[2 * nb + 1], rsv[2 * nb + 1]);
        const float hg0 = __uint_as_float(h0 & 0xffff0000u), hu0 = __uint_as_float(h0 << 16);
        const float hg1 = __uint_as_float(h1 & 0xffff0000u), hu1 = __uint_as_float(h1 << 16);
        // 1 + 2^x: ex2's denormal results (x < -126) add as 0 either way, so ftz changes no bit of it
        const float s0 = __fdividef(hg0, 1.f + ex2ftz(hg0 * -1.44269504f));
        const float s1 = __fdividef(hg1, 1.f + ex2ftz(hg1 * -1.44269504f));
        // silu(g) * u rounded once, as stock's silu_and_mul
        const u32 vv = bf2pk(s0 * hu0, s1 * hu1);
#endif
        const int n = 8 * nb + 2 * t4;
        if (n < nr) ib[u][n * 64] = (u16)(vv >> 16);
        if (n + 1 < nr) ib[u][n * 64 + 64] = (u16)vv;
      }
#if WFMT
    done_w13(cs, base, W2PIPE ? chunk * NI13 + tile0 / G : chunk);
#else
#if W2PIPE
    done_w13(cs, base, chunk * NI13 + tile0 / G);  // the releaser sets the item's ready bit on its chunk
#else
    done_w13(cs, base, chunk);  // the releaser warp counts it on the chunk once every warp's stores are in
#endif
#endif
  } else {
#if WFMT
#else
    float g_msnb;
    if constexpr (NB <= MSNB || NMAXR > 64)
      asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(g_msnb) : "l"(p.gs2 + e) : "memory");
    const float g = (NB > MSNB && NMAXR <= 64 ? g_pre : g_msnb) * 128.f;
#endif
    const int h0 = 64 * (tile0 + wg * TPW) + 16 * wiw + i;
#if WFMT
#else
    // every row id loaded first, then one cvt per value pair and predicated stores
#endif
    int rid[2 * NB];
#pragma unroll
#if WFMT
    for (int j = 0; j < 2 * NB; j++)
      rid[j] = (int)lds32(slot + 32 + 4 * (8 * (j >> 1) + 2 * t4 + (j & 1)));
#else
    for (int j = 0; j < 2 * NB; j++)
      rid[j] = NB > MSNB && NMAXR <= 64 ? rid_pre[j] : (int)lds32(slot + 32 + 4 * (8 * (j >> 1) + 2 * t4 + (j & 1)));
#endif
#pragma unroll
    for (int nb = 0; nb < NB; nb++)
#pragma unroll
      for (int b0 = 0; b0 < 2; b0++) {
        const int n = 8 * nb + 2 * t4 + b0;
        u16* yr = p.y + (size_t)rid[2 * nb + b0] * 4096 + h0;
#pragma unroll
        for (int u = 0; u < TPW; u++) {
#if WFMT
          const u32 vv = bf2pk(acc[u][4 * nb + b0], acc[u][4 * nb + 2 + b0]);
#else
          const u32 vv = mpk(acc[u][4 * nb + b0], acc[u][4 * nb + 2 + b0], g, g);
#endif
          if (n < nr) {
            yr[64 * u] = (u16)(vv >> 16);
            yr[64 * u + 8] = (u16)vv;
          }
        }
      }
  }
}

extern "C" __global__ void __launch_bounds__(NTHR, CPS) moe_cuda(const __grid_constant__ Prm p) {
  extern __shared__ unsigned char dsm[];
  const u32 base = (smem_u32(dsm) + 1023u) & ~1023u;
  const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; i++) {
      mbar_init(FULL(base) + 8 * i, 1);
      mbar_init(EMPTY(base) + 8 * i, NCW);
    }
    for (int i = 0; i < NI; i++) {
      mbar_init(ITF(base) + 8 * i, 1);
      mbar_init(ITE(base) + 8 * i, NCW);
    }
    for (int i = 0; i < NR; i++) {
      mbar_init(DFULL(base) + 8 * i, NCW);
      mbar_init(DEMPTY(base) + 8 * i, 1);
    }
    for (int i = 0; i < NI; i++)
      mbar_init(RQ(base) + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PREGS));
    if (warp == 1 && lane == 0) {  // the releaser: counts finished W13 items on their chunks
      u32 ds = 0, dp = 0;
      while (true) {
        mbar_wait(DFULL(base) + 8 * ds, dp);
        const int ch = (int)lds32(base + OFF_DONE + 4 * ds);
        if (ch < 0) break;
        asm volatile("fence.proxy.async.global;" ::: "memory");  // the consumers' writes, for other CTAs' TMA
#if W2PIPE
        red_release_or(RDY(p) + (ch >> 5), 1u << (ch & 31));
#else
        red_release_add(p.meta + 2 + ch, 1);
#endif
        mbar_arrive(DEMPTY(base) + 8 * ds);
        if (++ds == NR) {
          ds = 0;
          dp ^= 1;
        }
      }
      return;
    }
    if (warp == 2) {  // the row warp loads each item's row data (32 lanes at once) and publishes its slot
      u32 ri = 0, rph = 0;
      while (true) {
        mbar_wait(RQ(base) + 8 * ri, rph);
        const u32 slot = base + OFF_ITEM + ISLOT * ri;
        const int it = (int)lds32(slot), r0 = (int)lds32(slot + 8), nr = (int)lds32(slot + 12);
        const int is13 = (int)lds32(slot + 24);
        if (it >= 0 && !is13) {
          constexpr int RPL = (NMAXR + 31) / 32;  // rows per lane
          int pr[RPL];
#pragma unroll
          for (int j = 0; j < RPL; j++)
            pr[j] = lane + 32 * j < nr ? p.sorted_pairs[r0 + lane + 32 * j] : 0;
#pragma unroll
          for (int j = 0; j < RPL; j++) {
            const int n = lane + 32 * j;
            if (n < nr) sts32(slot + 32 + 4 * n, (u32)pr[j]);
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(ITF(base) + 8 * ri);  // the warp's slot stores, released by lane 0's arrive
        if (++ri == NI) {
          ri = 0;
          rph ^= 1;
        }
        if (it < 0) return;
      }
    }
    if (warp != 0 || lane != 0) return;
    const int nch = p.meta[0];
    const int tot13 = nch * NI13, tot = tot13 + nch * NI2;
    u32 s = 0, ph = 0, ii = 0, iph = 0;
    // L2 policies: the weight stream (read once per chunk) evict-first, so it doesn't flush the kernel's code, the
    // packed rows and inter; the activation boxes (xs for W13, inter for W2, re-read by every item) evict-last
    u64 wpol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
    u64 xpol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(xpol));
    asm volatile("griddepcontrol.wait;" ::: "memory");  // pack completion before reading xs
    while (true) {
      const int it = atomicAdd(p.meta + 1, 1);
      int is13 = 0, chunk = 0, m = 0, e = 0, r0 = 0, nr = 0;
      if (it < tot13) {
        is13 = 1;
        chunk = p.meta[2 + p.cmax + it / NI13];
        m = it % NI13;
      } else if (it < tot) {
        chunk = (it - tot13) / NI2;
        m = (it - tot13) % NI2;
      }
      if (it < tot) {
        e = p.chunks[4 * chunk];
        r0 = p.chunks[4 * chunk + 1];
        nr = p.chunks[4 * chunk + 2] - r0;
      }
      const int npad = (nr + 7) & ~7;
      mbar_wait(ITE(base) + 8 * ii, iph ^ 1);
      const u32 slot = base + OFF_ITEM + ISLOT * ii;
      sts32(slot + 0, it < tot ? it : -1);
      sts32(slot + 4, e);
      sts32(slot + 8, r0);
      sts32(slot + 12, nr);
      sts32(slot + 16, m * G);
      sts32(slot + 20, chunk);
      sts32(slot + 24, is13);
      sts32(slot + 28, npad);
      mbar_arrive(RQ(base) + 8 * ii);  // the row warp writes the row data and arrives on ITF
      if (++ii == NI) {
        ii = 0;
        iph ^= 1;
      }
      if (it >= tot) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        break;
      }
      // records [e][tile / 4][kb][half][tile % 4][4608]: the item's G tiles of one half K block are contiguous
      const int tile0 = m * G;
      const unsigned char* wsrc = (is13 ? p.w13 + (size_t)(e * 32 + tile0 / 4) * 16 * 8 * WREC
                                        : p.w2 + (size_t)(e * 16 + tile0 / 4) * 16 * 8 * WREC) +
                                  (tile0 % 4) * WREC;
      const TMap* xm = is13 ? &p.xa.m[(npad >> 3) - 1] : &p.xb.m[(npad >> 3) - 1];
#if !W2PIPE
      if (!is13) {
        while (ld_acquire(p.meta + 2 + chunk) < NI13) {
        }  // the chunk's inter rows (W13 items claimed earlier)
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
#endif
      const u32 tx = WSTAGE + KCH * npad * 128;
      u32 seen = 0;  // W2PIPE: the ready bits last acquired
      for (int ks = 0; ks < NSTG; ks++) {
        mbar_wait(EMPTY(base) + 8 * s, ph ^ 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        const u32 fb = FULL(base) + 8 * s;
        mbar_expect(fb, tx);
        const u32 wd = base + OFF_W + s * WSTAGE;
#if WFMT
#pragma unroll
        for (int u = 0; u < G; u++)
#pragma unroll
          for (int kc = 0; kc < KCH; kc++) {
            const int k0 = ks * SK + kc * 64;
            if (is13)
              tma5d(wd + (u * KCH + kc) * 8192, &p.w13m, k0, 0, 0, 4 * (tile0 + u), e, fb, wpol);
            else
              tma3d(wd + (u * KCH + kc) * 8192, &p.w2m, k0, 64 * (tile0 + u), e, fb, wpol);
          }
#else
        const unsigned char* src = wsrc + (size_t)ks * HPS * 4 * WREC;  // half index 2 kb + h = ks * HPS + hh
        if (G == 4 && HPS == 2) {                                       // both halves' 4 records are one contiguous run
          bulk_g2s_h(wd, src, 8 * WREC, fb, wpol);
        } else {  // G=2, HPS=1 above 256 tokens uses this loop.
          // Keep the non-constexpr if: folding changes G=4 ptxas register allocation,
          // which _cu_function checks at load.
          for (int hh = 0; hh < HPS; hh++)
            bulk_g2s_h(wd + hh * G * WREC, src + hh * 4 * WREC, G * WREC, fb, wpol);
        }
#endif
#if W2PIPE
        const int b = chunk * NI13 + IPS * ks;  // this stage's inter columns: W13 items b .. b + IPS - 1
        const u32 need = ((2u << (IPS - 1)) - 1) << (b & 31);
        if (!is13 && (!(b & 31) || (seen & need) != need)) {  // acquire + fence only for new bits
          while (((seen = (u32)ld_acquire(RDY(p) + (b >> 5))) & need) != need) {
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
#endif
        tma3d(base + OFF_X + s * XSTAGE, xm, 0, r0, ks * KCH, fb, xpol);  // KCH chunks x npad rows
        if (++s == NS) {
          s = 0;
          ph ^= 1;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CREGS));
  Cs cs;
  cs.s = 0;
  cs.ph = 0;
  cs.dslot = 0;
  cs.dph = 0;
  u32 ii = 0, iph = 0;
  while (true) {
    mbar_wait(ITF(base) + 8 * ii, iph);
    const u32 slot = base + OFF_ITEM + ISLOT * ii;
    const int it = __shfl_sync(0xffffffffu, (int)lds32(slot), 0), e = (int)lds32(slot + 4), r0 = (int)lds32(slot + 8),
              nr = (int)lds32(slot + 12);
    const int tile0 = (int)lds32(slot + 16), chunk = (int)lds32(slot + 20), is13 = (int)lds32(slot + 24);
    const int npad = (int)lds32(slot + 28);
    const int nbv = NBV(npad >> 3);  // the compiled variant for npad / 8
    const u32 islot = ii;
    if (++ii == NI) {
      ii = 0;
      iph ^= 1;
    }
    if (it < 0) {
      done_w13(cs, base, -1);
      break;
    }  // and stop the releaser
    const u32 xt = (u32)npad * 128;
    switch (nbv) {
      __DISPATCH__
      default:
        break;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(ITE(base) + 8 * islot);  // the slot (and its row data) is free again
  }
}
