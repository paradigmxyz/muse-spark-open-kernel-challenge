"""Large-batch (prefill) path for the Muse Spark NVFP4 W4A16 experts on Hopper (SM90).

``muse_spark_w4a16.W4A16Experts`` streams each weight tile once per <= 64-token item,
which is the right trade for decode and verify. Prefill chunks put hundreds of tokens
on every expert, so this path instead runs one persistent kernel whose CTAs hold a
256-row weight tile pair x up to 256 tokens: per k element it does twice the work for
the same weight bytes, and the weight dequantization happens straight into wgmma's
register A operand (RS), so no BF16 weight tile is ever written to shared memory.

It reads the SAME packed weights as ``W4A16Experts`` (2 consumer warpgroups = 2 tiles
per stage, 4 k-steps per stage), so it costs no extra memory. Four kernels per call:
  moe_plan    one CTA: per-expert counts -> item table (heavy and light experts
              interleaved), zeroed queue counters
  moe_route4  one warp per (token, slot): sorted position and the copy of the token
              row into its item's 128B-swizzled activation tile
  moe_wg4     persistent: producer warpgroup streams weight + activation stages with
              1-D TMA; two consumer warpgroups dequantize in registers and issue
              wgmma m64nNk16; gate/up epilogue writes SiLU(gate) * up, down epilogue
              writes y and each row's sum of squares; down units wait on per-item
              gate/up counters
  moe_final2  per token: norm and the weighted sum over its local slots
No host synchronization, so it is CUDA-graph safe. Batches larger than
``CHUNK_TOKENS`` run as several calls to bound the temporaries.
"""

from __future__ import annotations

import torch

from sglang.kernels.ops.moe import muse_spark_w4a16 as base

H, I, TOPK, NLOC = base.H, base.I, base.TOPK, base.NLOC
MIN_TOKENS = 2048  # below this the decode/verify kernel is faster
CHUNK_TOKENS = 16384  # temporaries: 3 x CHUNK_TOKENS * TOPK rows x 8 KB (3.2 GB), freed per call
# 2 consumer warpgroups x 1 m64 tile each (= the packing's 2 tiles per stage), up to
# 256 tokens per item (wgmma N), 5 stages of weights + activations in shared memory.
CFG = dict(C=2, R=1, G=2, MAXN=256, NST=5, KG=2, PT=128, IG=2, PRE=0, RP=40, RC=232, QKK=0)
BUCKETS = (32, 64, 96, 128, 160, 192, 224, 256)
THREADS = 128 * CFG["C"] + CFG["PT"]

COMMON = r"""
typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u32 a, u32 c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c)); }
__device__ __forceinline__ void mbar_expect_tx(u32 a, u32 b) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 a, u32 parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 mbar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
__device__ __forceinline__ u32 bmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
// prepare() places each FP4 code's 3 magnitude bits and sign so that a shift + mask lands them at
// bf16 bits 6-8 and 15 (and +16): two bf16 equal to e2m1 * 2^-126 (subnormal for the 0.5 code).
#define FP4M 0x81C081C0u
__device__ __forceinline__ void unp4(u32 q, u32& a0, u32& a1, u32& a2, u32& a3) {
  a0 = q & FP4M;
  a1 = (q << 3) & FP4M;
  a2 = (q << 6) & FP4M;
  a3 = ((q >> 4) & 0x00C000C0u) | ((q >> 5) & 0x01000100u) | ((q << 1) & 0x80008000u);
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ float bf2f(u16 v) { return __uint_as_float(((u32)v) << 16); }
__device__ __forceinline__ u16 f2bf(float f) {  // round to nearest even
  u32 u = __float_as_uint(f); u += 0x7FFFu + ((u >> 16) & 1u); return (u16)(u >> 16);
}
"""

BODY = r"""
#define SKS 4
#define NSTGK 64
#define TB_W (G * 2048)
#define CH (G * (2048 + 256))
#define ACT_BYTES (MAXN * 128)
#define STG ((ACT_BYTES + CH + 1023) & ~1023)
#define TPE1 (128 / G)
#define TPE2 (64 / G)
#ifndef IG
#define IG 1000000
#endif
#ifndef QKK
#define QKK 0
#endif
#ifndef KSTAGGER
#define KSTAGGER 1
#endif

/*WGMMA_FNS*/

__device__ __forceinline__ unsigned long long bdesc(u32 addr) {
  return (unsigned long long)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ void fence_r(u32& r) { asm volatile("" : "+r"(r) :: "memory"); }
__device__ __forceinline__ void fence_f(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ int ld_acq(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ void decode_unit(int u, int nI, int& mode, int& item, int& tile) {
  const int total1 = nI * TPE1;
  mode = u < total1 ? 1 : 2;
  const int uu = mode == 1 ? u : u - total1;
  const int tpe = mode == 1 ? TPE1 : TPE2;
  const int grp = uu / (IG * tpe), w = uu - grp * IG * tpe;
  const int i0 = grp * IG, ni = min(IG, nI - i0);   // the last group may be short
  item = i0 + w % ni; tile = w / ni;
}

struct UnitArgs {
  const unsigned char* sgen;
  u32 sbase, bars;
  int* st; int* ph;
  int j, w, lane, mode, e, ps, n, tile, item;
  const float* gsc; u16* out; const u16* normw; float* ss; int* ctr;
};

// one k16 step of one 64-row tile: thread's u32 of 8 FP4 codes -> 4 bf16x2 A regs
__device__ __forceinline__ void dq1(u32 q, u32 sg, u32 sg8, int kk, u32* a) {
#ifdef NODQ
  a[0] = q & 0x3F3F3F3Fu; a[1] = (q ^ sg) & 0x3F3F3F3Fu; a[2] = (q ^ sg8) & 0x3F3F3F3Fu; a[3] = (q >> 1) & 0x3F3F3F3Fu;
  return;
#endif
  const u32 sel = 0x4040u + kk * 0x101u;
  const u32 S0 = prmt(sg, 0, sel) * 16u + 0x77807780u;
  const u32 S1 = prmt(sg8, 0, sel) * 16u + 0x77807780u;
  u32 a0, a1, a2, a3;
  unp4(q, a0, a1, a2, a3);
  a[0] = bmul2(a0, S0); a[1] = bmul2(a1, S1); a[2] = bmul2(a2, S0); a[3] = bmul2(a3, S1);
}
__device__ __forceinline__ u32 comp(const uint4& q, int kk) { return kk == 0 ? q.x : kk == 1 ? q.y : kk == 2 ? q.z : q.w; }

template <int N> __device__ __forceinline__ void wg_mma(float* d, const u32* a, unsigned long long desc);
/*MMA_SPECS*/

template <int N>
__device__ __forceinline__ void epi(const UnitArgs& U, const float* acc, int v) {
  const int g = U.lane >> 2, t = U.lane & 3;
  // gate/up GEMM: separate gate and up global scales ([E, 2]); down GEMM: one per expert
  const float gs = U.mode == 1 ? U.gsc[2 * U.e] : U.gsc[U.e];
  const float gsu = U.mode == 1 ? U.gsc[2 * U.e + 1] : gs;
  const int wt = (U.tile * G + v) * 4 + U.w;
  const int ps = U.ps, n = U.n;
  if (U.mode == 1) {
    const int col = 8 * wt + g;
    #pragma unroll
    for (int jb = 0; jb < N / 8; ++jb) {
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tok = 8 * jb + 2 * t + h;
        if (tok < n) {
          const float gt = acc[4 * jb + h] * gs, up = acc[4 * jb + 2 + h] * gsu;
          *(u16*)((unsigned char*)U.out + (size_t)ps * 8192 + (size_t)(col >> 6) * n * 128 + tok * 128 +
                  ((((col >> 3) & 7) ^ (tok & 7)) << 4) + (col & 7) * 2) = f2bf(gt / (1.f + __expf(-gt)) * up);
        }
      }
    }
  } else {
    const int r0 = 16 * wt + g;
#if WF  // rms_norm(w * y): the weight goes in before the sum of squares
    const float w0 = bf2f(U.normw[r0]), w1 = bf2f(U.normw[r0 + 8]);
#else    // rms_norm(y) * w: moe_final applies the weight
    const float w0 = 1.f, w1 = 1.f;
#endif
    #pragma unroll
    for (int jb = 0; jb < N / 8; ++jb) {
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tok = 8 * jb + 2 * t + h;
        const u16 y0 = f2bf(acc[4 * jb + h] * gs * w0), y1 = f2bf(acc[4 * jb + 2 + h] * gs * w1);
        float sq = bf2f(y0) * bf2f(y0) + bf2f(y1) * bf2f(y1);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (tok < n) {
          U.out[(size_t)(ps + tok) * 4096 + r0] = y0;
          U.out[(size_t)(ps + tok) * 4096 + r0 + 8] = y1;
          if (g == 0) atomicAdd(&U.ss[ps + tok], sq);
        }
      }
    }
  }
}

template <int N>
__device__ __forceinline__ void wg_unit(const UnitArgs& U) {
  float acc[R][N / 2];
  #pragma unroll
  for (int r = 0; r < R; ++r)
    #pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[r][i] = 0.f;
  const int g = U.lane >> 2;
  u32 a_off[R], s_off[R];
  #pragma unroll
  for (int r = 0; r < R; ++r) {
    const int v = U.j * R + r;
    a_off[r] = ACT_BYTES + v * 2048 + U.w * 512 + U.lane * 16;
    s_off[r] = ACT_BYTES + TB_W + v * 256 + U.w * 64;
  }
  int st = *U.st, ph = *U.ph;
  int prev = -1;
  u32 aX[4 * R * KG], aY[4 * R * KG];
  #pragma unroll 1
  for (int k = 0; k < NSTGK; k += 2) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      mbar_wait(U.bars + 8 * st, ph);
      const int cur = st;
      if (++st == NST) { st = 0; ph ^= 1; }
      const unsigned char* sp = U.sgen + cur * STG;
#if QKK
      u32 sg[R], sg8[R];
      #pragma unroll
      for (int r = 0; r < R; ++r) {
        sg[r] = *(const u32*)(sp + s_off[r] + g * 4);
        sg8[r] = *(const u32*)(sp + s_off[r] + (g + 8) * 4);
      }
#else
      uint4 q[R];
      u32 sg[R], sg8[R];
      #pragma unroll
      for (int r = 0; r < R; ++r) {
        q[r] = *(const uint4*)(sp + a_off[r]);
        sg[r] = *(const u32*)(sp + s_off[r] + g * 4);
        sg8[r] = *(const u32*)(sp + s_off[r] + (g + 8) * 4);
      }
#endif
      const u32 bb = U.sbase + cur * STG;
      #pragma unroll
      for (int kg = 0; kg < 4 / KG; ++kg) {
        const int gi = h * (4 / KG) + kg;
        u32* a = (gi & 1) ? aY : aX;
        u32* ao = (gi & 1) ? aX : aY;
        #pragma unroll
        for (int kq = 0; kq < KG; ++kq)
          #pragma unroll
          for (int r = 0; r < R; ++r) {
#if QKK
            const u32 qv = *(const u32*)(sp + a_off[r] + 4 * (kg * KG + kq));
#else
            const u32 qv = comp(q[r], kg * KG + kq);
#endif
            dq1(qv, sg[r], sg8[r], kg * KG + kq, a + 4 * (kq * R + r));
          }
        wg_fence();
        #pragma unroll
        for (int kq = 0; kq < KG; ++kq)
          #pragma unroll
          for (int r = 0; r < R; ++r) wg_mma<N>(acc[r], a + 4 * (kq * R + r), bdesc(bb + (kg * KG + kq) * 32));
        wg_commit();
        wg_wait<1>();
        #pragma unroll
        for (int i = 0; i < 4 * R * KG; ++i) fence_r(ao[i]);
        if (kg == 0 && prev >= 0 && U.lane == 0) mbar_arrive(U.bars + 8 * (NST + prev));
      }
      prev = cur;
    }
  }
  wg_wait<0>();
  #pragma unroll
  for (int r = 0; r < R; ++r)
    #pragma unroll
    for (int i = 0; i < N / 2; ++i) fence_f(acc[r][i]);
  if (U.lane == 0 && prev >= 0) mbar_arrive(U.bars + 8 * (NST + prev));
  *U.st = st; *U.ph = ph;

  #pragma unroll
  for (int r = 0; r < R; ++r) epi<N>(U, acc[r], U.j * R + r);
  if (U.mode == 1) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __threadfence();
    nbar(2 + U.j, 128);
    if (U.w == 0 && U.lane == 0) atomicAdd(&U.ctr[1 + U.item], 1);
  }
}

extern "C" __global__ void __launch_bounds__(128 * C + PT, 1) moe_wg4(
    const unsigned char* __restrict__ w1c, const float* __restrict__ g1,
    const unsigned char* __restrict__ w2c, const float* __restrict__ g2,
    const u16* __restrict__ x, u16* __restrict__ xs, u16* __restrict__ inter, u16* __restrict__ yw,
    const int* __restrict__ sorted_tok, const int* __restrict__ pitem, const int* __restrict__ items,
    const int* __restrict__ n_items, const u16* __restrict__ normw, float* __restrict__ ss, int* __restrict__ ctr,
    int gidx
#ifdef TRACE
    , long long* __restrict__ trace
#endif
    ) {
  extern __shared__ unsigned char smem_raw[];
  __shared__ __align__(8) unsigned long long bars[2 * NST];
  __shared__ int hdr[NST][8];
  const u32 raw = smem_u32(smem_raw);
  const u32 sbase = (raw + 1023u) & ~1023u;
  const unsigned char* sgen = smem_raw + (sbase - raw);
  const u32 fb0 = smem_u32(&bars[0]);
  if (threadIdx.x == 0) {
    for (int s = 0; s < NST; ++s) { mbar_init(fb0 + 8 * s, 1); mbar_init(fb0 + 8 * (NST + s), 4 * C); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int nI = n_items[0], nR = n_items[1];
  const int total = nI * (TPE1 + TPE2);
#if PRE
  for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < nR * 512; q += gridDim.x * blockDim.x) {
    const int p = q >> 9, k = (q >> 3) & 63, c = q & 7;
    const int item = pitem[p];
    const int ps = items[3 * item + 1], n = items[3 * item + 2], r = p - ps;
    const uint4 v = *(const uint4*)(x + (size_t)sorted_tok[p] * 4096 + k * 64 + c * 8);
    *(uint4*)((unsigned char*)xs + (size_t)ps * 8192 + (size_t)k * n * 128 + r * 128 + ((c ^ (r & 7)) << 4)) = v;
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(&ctr[gidx], 1);
#else
  __syncthreads();
#endif
  const int wg = threadIdx.x >> 7;

  if (wg == C) {  // producer warpgroup: one lane issues 2 bulk copies per stage
#if PT == 128
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(RP));
#endif
    if (threadIdx.x != 128 * C) return;
    int st = 0, ph = 0, it = 0, gready = 0;
    int u = atomicAdd(&ctr[0], 1);
    int mode = 0, item = 0, tile = 0, e = 0, ps = 0, n = 0;
    if (u < total) {
      decode_unit(u, nI, mode, item, tile);
      e = items[3 * item]; ps = items[3 * item + 1]; n = items[3 * item + 2];
    }
    for (;;) {
      if (u >= total) {
        if (it >= NST) mbar_wait(fb0 + 8 * (NST + st), ph ^ 1);
        hdr[st][0] = -1;
        mbar_arrive(fb0 + 8 * st);
        break;
      }
      if (PRE && mode == 1 && !gready) {
        while (ld_acq(&ctr[gidx]) < (int)gridDim.x) __nanosleep(32);
        gready = 1;
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      if (mode == 2) {
        while (ld_acq(&ctr[1 + item]) < TPE1 * C) __nanosleep(32);
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      const unsigned char* asrc = (const unsigned char*)(mode == 1 ? xs : inter) + (size_t)ps * 8192;
      const int TPE = mode == 1 ? TPE1 : TPE2;
      const unsigned char* wb0 = (mode == 1 ? w1c : w2c) + (size_t)(e * TPE + tile) * NSTGK * CH;
      const u32 abytes = n * 128;
#if KSTAGGER
      const int koff = (u * 23) & (NSTGK - 1);
#else
      const int koff = 0;
#endif
      int nxt = total, mode2 = 0, item2 = 0, tile2 = 0, e2 = 0, ps2 = 0, n2 = 0;
      for (int k = 0; k < NSTGK; ++k) {
        if (k == 0) nxt = atomicAdd(&ctr[0], 1);
        if (k == 24 && nxt < total) {
          decode_unit(nxt, nI, mode2, item2, tile2);
          e2 = items[3 * item2]; ps2 = items[3 * item2 + 1]; n2 = items[3 * item2 + 2];
        }
        if (it >= NST) mbar_wait(fb0 + 8 * (NST + st), ph ^ 1);
        const u32 sp = sbase + st * STG;
        const u32 fb = fb0 + 8 * st;
        if (k == 0) {
          hdr[st][0] = u; hdr[st][1] = mode; hdr[st][2] = item; hdr[st][3] = tile;
          hdr[st][4] = e; hdr[st][5] = ps; hdr[st][6] = n;
        }
        const int kk = (k + koff) & (NSTGK - 1);
#if defined(NOACT)
        mbar_expect_tx(fb, CH);
        bulk_g2s(sp + ACT_BYTES, wb0 + (size_t)kk * CH, CH, fb);
#elif defined(NOW)
        mbar_expect_tx(fb, abytes);
        bulk_g2s(sp, asrc + (size_t)kk * abytes, abytes, fb);
#else
        mbar_expect_tx(fb, CH + abytes);
        bulk_g2s(sp + ACT_BYTES, wb0 + (size_t)kk * CH, CH, fb);
        bulk_g2s(sp, asrc + (size_t)kk * abytes, abytes, fb);
#endif
        ++it;
        if (++st == NST) { st = 0; ph ^= 1; }
      }
      u = nxt; mode = mode2; item = item2; tile = tile2; e = e2; ps = ps2; n = n2;
    }
    return;
  }

#if PT == 128
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RC));
#endif
  int st = 0, ph = 0;
  UnitArgs U;
  U.sgen = sgen; U.sbase = sbase; U.bars = fb0; U.st = &st; U.ph = &ph;
  U.j = wg; U.w = (threadIdx.x >> 5) & 3; U.lane = threadIdx.x & 31;
  U.normw = normw; U.ss = ss; U.ctr = ctr;
#ifdef TRACE
  int tn = 0;
  long long t_prev;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_prev));
  if (threadIdx.x == 0) trace[(size_t)blockIdx.x * 256 * 4] = t_prev;
#endif
  for (;;) {
    mbar_wait(fb0 + 8 * st, ph);
#ifdef TRACE
    long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    const int hu = hdr[st][0], hm = hdr[st][1], hn = hdr[st][6];
#endif
    if (hdr[st][0] < 0) break;
    const int mode = hdr[st][1];
    U.mode = mode; U.item = hdr[st][2]; U.tile = hdr[st][3]; U.e = hdr[st][4]; U.ps = hdr[st][5];
    const int n = hdr[st][6];
    U.n = n;
    U.gsc = mode == 1 ? g1 : g2;
    U.out = mode == 1 ? inter : yw;
/*DISPATCH*/
#ifdef TRACE
    long long t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    if (threadIdx.x == 0 && tn < 255) {
      long long* tr = trace + ((size_t)blockIdx.x * 256 + 1 + tn) * 4;
      tr[0] = t0; tr[1] = t1; tr[2] = hu; tr[3] = hm * 1000 + hn;
      ++tn;
    }
#endif
  }
}
"""

PLAN_SRC = r"""
// one CTA: per-expert offsets, chunk sizes and item offsets (item order: by rank, heaviest first; with ILV,
// heavy and light alternate), the item table, and zeroed counters. plan = [cnt | off | csz | ioff] x 32.
extern "C" __global__ void __launch_bounds__(256) moe_plan(const int* __restrict__ cnt, int MAXC, int* __restrict__ plan,
    int* __restrict__ items, int* __restrict__ n_items, int* __restrict__ cur, int* __restrict__ ctr, int nctr) {
  __shared__ int c[32], rk[32];
  const int tid = threadIdx.x;
  for (int i = tid; i < nctr; i += blockDim.x) ctr[i] = 0;
  if (tid < 32) { c[tid] = cnt[tid]; cur[tid] = 0; }
  __syncthreads();
  if (tid < 32) {
    const int my = c[tid];
    int r = 0;
    for (int f = 0; f < 32; ++f) r += (c[f] > my) || (c[f] == my && f < tid);
    rk[tid] = r;
  }
  __syncthreads();
  if (tid < 32) {
    const int my = c[tid];
    int ne = 0, off = 0, io = 0;
    for (int f = 0; f < 32; ++f) { ne += c[f] > 0; if (f < tid) off += c[f]; }
#if ILV
    const int sm = rk[tid] < (ne + 1) / 2 ? 2 * rk[tid] : 2 * (ne - 1 - rk[tid]) + 1;
#endif
    for (int f = 0; f < 32; ++f) {
#if ILV
      const int sf = rk[f] < (ne + 1) / 2 ? 2 * rk[f] : 2 * (ne - 1 - rk[f]) + 1;
      if (c[f] > 0 && sf < sm) io += (c[f] + MAXC - 1) / MAXC;
#else
      if (rk[f] < rk[tid]) io += (c[f] + MAXC - 1) / MAXC;
#endif
    }
    const int nc = (my + MAXC - 1) / MAXC;
    const int cs = nc > 0 ? (my + nc - 1) / nc : 1;
    plan[tid] = my; plan[32 + tid] = off; plan[64 + tid] = cs; plan[96 + tid] = io;
    for (int b = 0; b * cs < my; ++b) {
      const int it = io + b;
      items[3 * it] = tid; items[3 * it + 1] = off + b * cs; items[3 * it + 2] = min(cs, my - b * cs);
    }
    int ni = 0, nr = 0;
    for (int f = 0; f < 32; ++f) { ni += (c[f] + MAXC - 1) / MAXC; nr += c[f]; }
    if (tid == 0) { n_items[0] = ni; n_items[1] = nr; }
  }
}

// one warp per (token, slot) pair: sorted position (global atomic per expert) and the copy of the token's
// row into its item's 128B-swizzled activation tile
extern "C" __global__ void __launch_bounds__(512) moe_route4(const int* __restrict__ ids, const int* __restrict__ plan,
    int P, const u16* __restrict__ x, u16* __restrict__ xs, int* __restrict__ cur, int* __restrict__ pos_of,
    float* __restrict__ ss) {
  __shared__ int s_plan[128];
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 128) s_plan[tid] = plan[tid];
  __syncthreads();
  const int i = blockIdx.x * (blockDim.x >> 5) + (tid >> 5);
  if (i >= P) return;
  const int e = ids[i];
  if (e < 0 || e >= 32) { if (lane == 0) pos_of[i] = -1; return; }
  int q = 0;
  if (lane == 0) q = atomicAdd(&cur[e], 1);
  q = __shfl_sync(0xffffffffu, q, 0);
  const int cnt_e = s_plan[e], off = s_plan[32 + e], cs = s_plan[64 + e];
  const int p = off + q, b = q / cs, r = q - b * cs;
  const int ps = off + b * cs, n = min(cs, cnt_e - b * cs);
  if (lane == 0) { pos_of[i] = p; ss[p] = 0.f; }
  const uint4* src = (const uint4*)(x + (size_t)(i >> 3) * 4096);
  unsigned char* dst = (unsigned char*)xs + (size_t)ps * 8192 + r * 128;
  uint4 v[16];
  #pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = src[j * 32 + lane];
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int ch = j * 32 + lane, k = ch >> 3, c = ch & 7;
    *(uint4*)(dst + (size_t)k * n * 128 + ((c ^ (r & 7)) << 4)) = v[j];
  }
}

// per token: sum over its local slots of weight * yw * rsqrt(ss / H + eps); all loads issued up front
extern "C" __global__ void __launch_bounds__(512) moe_final2(const u16* __restrict__ yw, const float* __restrict__ ss,
    const int* __restrict__ pos_of, const float* __restrict__ tw, const u16* __restrict__ normw, float eps,
    u16* __restrict__ out) {
  const int t = blockIdx.x, c = threadIdx.x * 8;
  const int4 pa = *(const int4*)(pos_of + t * 8), pb = *(const int4*)(pos_of + t * 8 + 4);
  const int p[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
  uint4 v[8];
  float r[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (p[s] >= 0) { v[s] = *(const uint4*)(yw + (size_t)p[s] * 4096 + c); r[s] = ss[p[s]]; }
    else { v[s] = make_uint4(0, 0, 0, 0); r[s] = 0.f; }
  }
  float acc[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    const float w = p[s] >= 0 ? rsqrtf(r[s] * (1.0f / 4096.0f) + eps) * tw[t * 8 + s] : 0.f;
    const u32 w4[4] = {v[s].x, v[s].y, v[s].z, v[s].w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[2 * j] += w * __uint_as_float(w4[j] << 16);
      acc[2 * j + 1] += w * __uint_as_float(w4[j] & 0xFFFF0000u);
    }
  }
#if !WF
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] *= bf2f(normw[c + j]);
#endif
  uint4 o;
  o.x = f2bf(acc[0]) | ((u32)f2bf(acc[1]) << 16);
  o.y = f2bf(acc[2]) | ((u32)f2bf(acc[3]) << 16);
  o.z = f2bf(acc[4]) | ((u32)f2bf(acc[5]) << 16);
  o.w = f2bf(acc[6]) | ((u32)f2bf(acc[7]) << 16);
  *(uint4*)(out + (size_t)t * 4096 + c) = o;
}
"""


def _src() -> str:
    fns = []
    for n in BUCKETS:
        na = n // 2
        acc = ",".join(f"%{i}" for i in range(na))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(na))
        fns.append(
            f"__device__ __forceinline__ void wgmma_n{n}(float* d, u32 a0, u32 a1, u32 a2, u32 a3, "
            f"unsigned long long desc) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{acc}}}, '
            f'{{%{na},%{na + 1},%{na + 2},%{na + 3}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f"    : {outs}\n"
            f'    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n}}\n'
        )
    disp = [f"    {'if' if i == 0 else 'else if'} (n <= {n}) wg_unit<{n}>(U);" for i, n in enumerate(BUCKETS)]
    specs = "".join(
        f"template <> __device__ __forceinline__ void wg_mma<{n}>(float* d, const u32* a, unsigned long long desc) "
        f"{{ wgmma_n{n}(d, a[0], a[1], a[2], a[3], desc); }}\n"
        for n in BUCKETS
    )
    return COMMON + BODY.replace("/*WGMMA_FNS*/", "".join(fns)).replace("/*MMA_SPECS*/", specs).replace(
        "/*DISPATCH*/", "\n".join(disp)
    )


def _stage_bytes() -> int:
    return (CFG["MAXN"] * 128 + CFG["G"] * (2048 + 256) + 1023) // 1024 * 1024


def _wg4(weight_first: bool) -> base._Kernel:
    k = base._compile(_src, "moe_wg4", dict(CFG, WF=int(weight_first)))
    k.set_smem(1024 + CFG["NST"] * _stage_bytes())
    return k


def _aux(name: str, weight_first: bool) -> base._Kernel:
    return base._compile(lambda: COMMON + PLAN_SRC, name, dict(ILV=1, WF=int(weight_first)))


_DISABLED = []


def enabled() -> bool:
    return not _DISABLED


def disable(reason: str) -> None:
    if not _DISABLED:
        base.logger.error("W4A16 MoE prefill path disabled: %s", reason)
        _DISABLED.append(reason)


def precompile(weight_first: bool) -> None:
    """Compile outside CUDA graph capture."""
    _wg4(weight_first)
    for name in ("moe_plan", "moe_route4", "moe_final2"):
        _aux(name, weight_first)


def forward(experts, x, topk_ids, topk_weights, norm_weight, eps: float, weight_first: bool,
            local_start: int, out: torch.Tensor) -> torch.Tensor:
    """Same contract as ``W4A16Experts.forward``; ``out`` is bf16 [M, H]."""
    m = x.shape[0]
    dev = x.device
    wg4 = _wg4(weight_first)
    plan_k, route_k, final_k = (_aux(n, weight_first) for n in ("moe_plan", "moe_route4", "moe_final2"))
    n_chunks = -(-m // CHUNK_TOKENS)
    mc = -(-m // n_chunks)  # balanced chunks
    p = mc * TOPK
    maxi = min(NLOC, p) + p // CFG["MAXN"] + 1
    xs = torch.empty((p, H), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((p, I), dtype=torch.bfloat16, device=dev)
    yw = torch.empty((p, H), dtype=torch.bfloat16, device=dev)
    pos_of = torch.empty(p, dtype=torch.int32, device=dev)
    ss = torch.empty(p, dtype=torch.float32, device=dev)
    items = torch.empty(3 * maxi, dtype=torch.int32, device=dev)
    n_items = torch.empty(2, dtype=torch.int32, device=dev)
    ctr = torch.empty(2 + maxi, dtype=torch.int32, device=dev)
    cur = torch.empty(NLOC, dtype=torch.int32, device=dev)
    plan = torch.empty(128, dtype=torch.int32, device=dev)
    ones = torch.ones(p, dtype=torch.int32, device=dev)
    nsm = experts.num_sms
    for c0 in range(0, m, mc):
        c1 = min(m, c0 + mc)
        pc = (c1 - c0) * TOPK
        # local expert ids: anything outside [0, NLOC) (other ranks, -1) is skipped by route4
        loc = (topk_ids[c0:c1] - local_start).to(torch.int32).contiguous()
        key = torch.where((loc >= 0) & (loc < NLOC), loc, NLOC).view(-1).long()
        cnt = torch.zeros(NLOC + 1, dtype=torch.int32, device=dev).index_add_(0, key, ones[:pc])
        plan_k((1, 1, 1), (256, 1, 1), (cnt, CFG["MAXN"], plan, items, n_items, cur, ctr, 2 + maxi))
        route_k(((pc + 15) // 16, 1, 1), (512, 1, 1), (loc, plan, pc, x[c0:c1], xs, cur, pos_of, ss))
        wg4(
            (nsm, 1, 1), (THREADS, 1, 1),
            (experts.w1, experts.g1, experts.w2, experts.g2, x[c0:c1], xs, inter, yw, pos_of, pos_of, items,
             n_items, norm_weight, ss, ctr, 1 + maxi),
            shared_mem=wg4.smem,
        )
        final_k((c1 - c0, 1, 1), (512, 1, 1), (yw, ss, pos_of, topk_weights[c0:c1], norm_weight, float(eps),
                                               out[c0:c1]))
    return out
