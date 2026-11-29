"""Full-attention target verify on sm_90a: 8-token blocks of 4-32 requests, 16 query / 2 KV heads x 64 per rank,
FP8 E4M3 q and paged KV (page size 1). Numerics are FA3's or finer: E4M3 Q.K^T and P.V with FP32 sums, P = 2^(s - m + 8) over the exact
running max as E4M3 hi + lo, row sums of the FP32 P, FP32 split partials and merge; the block's own keys come from
the cache under the causal mask."""

import math
import struct

import torch

from sglang.srt.layers.muse_spark.muse_spark_sm90_launch import Kernels

# fmt: off

TOKENS, KV_HEADS, Q_HEADS, HEAD_DIM = 8, 2, 16, 64
# Validated at 4-32 requests; FA3 is faster at 1-2 (256 // B splits over-split them).
# The balanced split takes one warp lane a request.
MIN_REQUESTS, MAX_REQUESTS = 4, 32
_ROWS = 2 * TOKENS * Q_HEADS // KV_HEADS
_SLOTS = 5
_LOG2E = 1.4426950408889634

_SRC = r"""
#define DEV __device__ __forceinline__
#define NEG_INF __int_as_float(0xff800000)
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#define RW1 150
#define RW1_LO 140
#define RW2 100
// P = 2^(s - m + 8) over the exact running max m, as FA3 (P <= 256), stored as hi + lo in E4M3
constexpr float P8_SHIFT = 8.f, P8_UNIT = 1.f / 256.f;
constexpr int BN = 64, TILE = BN * 256;

DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void cp16(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
DEV void cp4(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
DEV void cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
DEV void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void mbar_init(uint32_t a, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory");
}
DEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
DEV void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}\n" ::"r"(a),
               "r"(parity)
               : "memory");
}
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
DEV void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3)
               : "memory");
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
DEV float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEV uint32_t e4m3x4(float a, float b, float c, float e) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(e));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV int sw64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }
DEV int sw128(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }

// wgmma descriptors: 128-byte swizzle (leading / stride offsets), 64-byte swizzle (K-major)
DEV uint64_t gdesc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (1ull << 62);
}
DEV uint64_t gdesc64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62);
}
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
#define WG_ACC(d) \
  "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), \
      "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), \
      "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), \
      "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), \
      "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
#define WG_D32 \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
// a wgmma batch is one asm statement (else ptxas serializes the wgmmas)
// S[64x64] = Q K^T in E4M3
DEV void wg_qk(float (&d)[8][4], uint64_t da0, uint64_t da1, uint64_t db0, uint64_t db1) {
  asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, %36, 0;\nsetp.eq.b32 p1, %36, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", %32, %34, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", %33, %35, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : WG_ACC(d)
               : "l"(da0), "l"(da1), "l"(db0), "l"(db1), "r"(0)
               : "memory");
}
// O[64x64] += (P_hi + P_lo) V in E4M3
DEV void wg_pv(float (&d)[8][4], const uint32_t (&a)[2][4], const uint32_t (&b)[2][4], uint64_t db0, uint64_t db1) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %50, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", {%32,%33,%34,%35}, %48, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", {%36,%37,%38,%39}, %49, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", {%40,%41,%42,%43}, %48, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", {%44,%45,%46,%47}, %49, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : WG_ACC(d)
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
                 "r"(a[1][3]), "r"(b[0][0]), "r"(b[0][1]), "r"(b[0][2]), "r"(b[0][3]), "r"(b[1][0]), "r"(b[1][1]),
                 "r"(b[1][2]), "r"(b[1][3]), "l"(db0), "l"(db1), "r"(0)
               : "memory");
}
// P_lo: a..e less their E4M3 hi (decoded exactly via FP16), in E4M3
DEV uint32_t e4m3x4_lo(uint32_t hi, float a, float b, float c, float e) {
  uint32_t h01, h23;
  float f0, f1, f2, f3;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"((uint16_t)(hi & 0xffffu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"((uint16_t)(hi >> 16)));
  asm("{.reg .f16 l, h;\nmov.b32 {l, h}, %2;\ncvt.f32.f16 %0, l;\ncvt.f32.f16 %1, h;\n}" : "=f"(f0), "=f"(f1) : "r"(h01));
  asm("{.reg .f16 l, h;\nmov.b32 {l, h}, %2;\ncvt.f32.f16 %0, l;\ncvt.f32.f16 %1, h;\n}" : "=f"(f2), "=f"(f3) : "r"(h23));
  return e4m3x4(a - f0, b - f1, c - f2, e - f3);
}
// pin wgmma operands at a wait (else ptxas serializes the wgmmas)
DEV void reg_fence(float (&r)[8][4]) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(r[i][e])::"memory");
}
DEV void reg_fence(uint32_t (&r)[2][4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(r[i][e])::"memory");
}

// Grid (nsplit, B): warpgroups 0-1 = KV heads, warps 8-9 gather, 10-11 transpose V; RCH: page-table rows in halves.
template <int S, bool RCH>
__global__ void __launch_bounds__(384, 2) vq_attn(const uint8_t* __restrict__ q8, const int* __restrict__ seq_lens,
    const int* __restrict__ pt, int pts, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    float* __restrict__ ws_acc, float* __restrict__ ws_m, float* __restrict__ ws_l, int HQ, int scale_bits) {
  constexpr int PREG = 48, CREG = 96;  // 128 x 48 + 256 x 96 = 384 x 80 registers
  // ring [S][K | V] (K becomes V^T) | queries | mbarriers (5 a slot; +224 row halves; +240 b, s) | page-table rows
  constexpr int OFF_Q = S * TILE, OFF_BAR = OFF_Q + 2 * 64 * 64, OFF_IDX = OFF_BAR + 256;
  static_assert(5 * 8 * S <= 224, "barrier area");
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);  // 1024-aligned
  const uint32_t ring0 = su32(sm);
  int* idx = (int*)(sm + OFF_IDX);
  const uint32_t landed0 = ring0 + OFF_BAR, kfree0 = landed0 + S * 8, vready0 = kfree0 + S * 8, empty0 = vready0 + S * 8;
  const uint32_t kready0 = empty0 + S * 8;
  const int rw1 = (int)gridDim.x < 16 ? RW1_LO : RW1;
  int b = blockIdx.y, s = blockIdx.x, fr = -1;
  {
    const int units = gridDim.y, ncta = gridDim.x * units, ln = threadIdx.x & 31, ns = gridDim.x;
    const int lin = blockIdx.x + gridDim.x * blockIdx.y;
    if (ncta > NSM && ncta <= 2 * NSM && units <= 32) {
      const int tu = ln < units ? (seq_lens[ln] + 63) / 64 : 0;
      int T = tu;
#pragma unroll
      for (int o = 16; o; o >>= 1) T += __shfl_xor_sync(0xffffffffu, T, o);
      float rT;
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rT) : "f"((float)T));
      const float W = (float)(NSM * rw1 + (ncta - NSM) * RW2);
      float c = ln < units ? (W * (float)tu * rT - (float)(ns * RW2)) * (1.f / (float)(rw1 - RW2)) : 0.f;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, c, o);
        if (ln >= o) c += y;
      }
      const bool okc = T > 0 && c > -0.5f && c < 4096.f;
      const int fn = okc ? (int)floorf(c + 0.5f) : 0;
      const int fu = __shfl_up_sync(0xffffffffu, fn, 1), fp = ln ? fu : 0, f = fn - fp;
      const int sp = ln * ns - fp, sn = (ln + 1) * ns - fn;
      const bool okl = ln >= units || (okc && f >= 0 && f <= ns && (f < ns || (ns & 1) == 0));
      const bool mine = ln < units && (lin < NSM ? lin >= fp && lin < fn : lin - NSM >= sp && lin - NSM < sn);
      const unsigned okm = __ballot_sync(0xffffffffu, okl), mm = __ballot_sync(0xffffffffu, mine);
      const int ftot = __shfl_sync(0xffffffffu, fn, units - 1);
      if (okm == 0xffffffffu && ftot == NSM && __popc(mm) == 1) {
        const int w = __ffs(mm) - 1;
        const int fw = __shfl_sync(0xffffffffu, f, w), fpw = __shfl_sync(0xffffffffu, fp, w);
        const int spw = __shfl_sync(0xffffffffu, sp, w);
        const int j = lin < NSM ? lin - fpw : fw + (lin - NSM - spw), hf = fw >> 1, od = fw & 1, cl = (ns >> 1) - 1;
        b = w;
        if (j < 2 * hf) s = (j & 1) ? ns - 1 - (j >> 1) : (j >> 1);
        else if (j < fw) s = cl;
        else s = hf + (j - fw) + (od && hf + (j - fw) >= cl ? 1 : 0);
        fr = fw;
      }
    }
  }
  const int nsplit = gridDim.x, tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int seq = seq_lens[b];
  int start, n;
  if (fr < 0) {
    const int chunk = ((seq + nsplit - 1) / nsplit + BN - 1) / BN * BN;
    start = s * chunk;
    n = max(0, min(start + chunk, seq) - start);
  } else {
    const int ntl = (seq + BN - 1) / BN, hf = fr >> 1, cl = (nsplit >> 1) - 1;
    auto wpre = [&](int k) {
      return (min(k, hf) + max(0, k - (nsplit - hf))) * rw1 + max(0, min(k, nsplit - hf) - hf) * RW2 +
             ((fr & 1) && k > cl ? rw1 - RW2 : 0);
    };
    const int wt = wpre(nsplit);
    start = (ntl * wpre(s) + wt / 2) / wt * BN;
    n = max(0, min((ntl * wpre(s + 1) + wt / 2) / wt * BN, seq) - start);
  }
  const int ntiles = (n + BN - 1) / BN;
  if (tid == 0) {
    *(int2*)(sm + OFF_BAR + 240) = make_int2(b, s);
    for (int i = 0; i < S; ++i) {
      mbar_init(landed0 + i * 8, 64);
      mbar_init(kfree0 + i * 8, 256);
      mbar_init(vready0 + i * 8, 64);
      mbar_init(empty0 + i * 8, 256);
      mbar_init(kready0 + i * 8, 64);
    }
    if constexpr (RCH) {
      mbar_init(ring0 + OFF_BAR + 224, 64);
      mbar_init(ring0 + OFF_BAR + 232, 64);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // the split's cache rows (0 past n); with RCH, rcap rows in two halves
  int rcap = ntiles * BN;
  if constexpr (RCH) {
    uint32_t dyn;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
    rcap = min(rcap, ((int)(dyn - 1024u - OFF_IDX) / 4) & ~127);
  }
  {
    const int* ptb = pt + (int64_t)b * pts + start;
    for (int i = tid; i < rcap; i += 384) cp4(su32(idx + i), ptb + i, i < n ? 4 : 0);
    cp_commit();
  }
  if (warp < 8) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int i = tid + 256 * k, row = i >> 2, ch = i & 3, hh = row >> 6, r = row & 63;
      const uint4 v = *(const uint4*)(q8 + ((int64_t)(b * 8 + (r >> 3)) * HQ + hh * 8 + (r & 7)) * 64 + ch * 16);
      *(uint4*)(sm + OFF_Q + hh * 64 * 64 + sw64(r, ch)) = v;
    }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  fence_async_smem();
  __syncthreads();

  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PREG));
    const int ptid = tid - 256;
    if (ptid < 64) {
      const int ch = ptid & 7, tw = ptid >> 3;
      const uint8_t* kb = kc + ch * 16;
      const uint8_t* vb = vc + ch * 16;
      int roff = 0, rnext = RCH ? rcap / 2 : 0;
      const int rh = rcap / 2;
      const uint32_t rowbar0 = ring0 + OFF_BAR + 224;
      const uint32_t dsto = tw * 128 + ((ch ^ tw) << 4);
      auto issue = [&](int u, int sl) {
        const uint32_t sb = ring0 + sl * TILE + dsto;
        const int j0 = u * BN + tw;
        const int* ip = idx + (j0 - roff);
#pragma unroll 1
        for (int i0 = 0; i0 < 8; i0 += 4) {  // 4 tokens a pass (producer registers)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int ii = i0 + i;
            const uint64_t off = (uint64_t)(uint32_t)ip[8 * ii] * 128u;
            const int z = j0 + 8 * ii < n ? 16 : 0;
            cp16(sb + ii * 1024, kb + off, z);
            cp16(sb + BN * 128 + ii * 1024, vb + off, z);
          }
        }
        cp_arrive(landed0 + sl * 8);
      };
      for (int u = 0; u < S && u < ntiles; ++u) issue(u, u);
      int ps = 0;
      uint32_t pph = 0;
      for (int t = 1; t + S - 1 < ntiles; ++t) {
        mbar_wait(empty0 + ps * 8, pph);
        if constexpr (RCH) {  // chunk k sits in half k & 1; at its first tile chunk k + 1 loads into k - 1's half
          const int j0 = (t + S - 1) * BN;
          if (j0 >= rnext) {
            const int k = j0 / rh;
            if (k >= 2) mbar_wait(rowbar0 + (k & 1) * 8, ((k - 2) >> 1) & 1);
            roff = (k - (k & 1)) * rh;
            const int c0 = (k + 1) * rh, c1 = min(c0 + rh, ntiles * BN);
            if (c0 < c1) {
              asm volatile("bar.sync 1, 64;" ::: "memory");
              int* dst = idx + ((k + 1) & 1) * rh - c0;
              const int* ptb = pt + (int64_t)b * pts + start;
              for (int i = c0 + ptid; i < c1; i += 64) cp4(su32(dst + i), ptb + i, i < n ? 4 : 0);
              cp_arrive(rowbar0 + ((k + 1) & 1) * 8);
            }
            rnext += rh;
          }
        }
        issue(t + S - 1, ps);
        if (++ps == S) {
          ps = 0;
          pph ^= 1;
        }
      }
      cp_wait_all();
      return;
    }
    // transpose V -> V^T once K is consumed; keys in P's lane order
    const int xt = ptid - 64, xw = xt >> 5, pj = (xt >> 3) & 3, pi = xt & 7;
    const uint32_t loff0 = BN * 128 + sw128(16 * xw + pi + 8 * (pj & 1), pj >> 1);
    const uint32_t soff0 = sw64(2 * pi + (pj & 1) + 16 * (pj >> 1), xw);
    int slot = 0;
    uint32_t phase = 0;
    for (int t = 0; t < ntiles; ++t) {
      const uint32_t sb = ring0 + slot * TILE;
      mbar_wait(landed0 + slot * 8, phase);
      fence_async_smem();  // landed K -> Q.K^T wgmma (async proxy)
      mbar_arrive(kready0 + slot * 8);
      uint32_t r[8][4];
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const int u = v & 3, blk = v >> 2;
        ldsm4t(sb + (loff0 ^ (u << 5)) + blk * 4096, r[v][0], r[v][1], r[v][2], r[v][3]);
      }
      mbar_wait(kfree0 + slot * 8, phase);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const int u = v & 3, blk = v >> 2;
        stsm4(sb + (blk ? soff0 ^ 32 : soff0) + 2048 * u, prmt(r[v][0], r[v][1], 0x6420), prmt(r[v][0], r[v][1], 0x7531),
              prmt(r[v][2], r[v][3], 0x6420), prmt(r[v][2], r[v][3], 0x7531));
      }
      fence_async_smem();  // V^T -> P.V wgmma
      mbar_arrive(vready0 + slot * 8);
      if (++slot == S) {
        slot = 0;
        phase ^= 1;
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CREG));
  const int h = warp >> 2, mt = warp & 3;
  const uint32_t qaddr = ring0 + OFF_Q + h * 64 * 64;
  const float scale = __int_as_float(scale_bits);
  // causal: token 2 mt + (e >> 1) sees key c iff c <= cz + 2 mt + (e >> 1)
  const int cz0 = seq - 8 - start;
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  uint64_t kdesc = gdesc(ring0 + h * 64, 16, 1024), vtdesc = gdesc64(ring0 + h * 4096);
  uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
  // opaque: built once, not every tile
  asm volatile("" : "+l"(kdesc), "+l"(vtdesc), "+l"(qd0), "+l"(qd1));
  float mu[2] = {-P8_SHIFT, -P8_SHIFT};  // m - 8: P = 2^(s scale - mu)
  uint32_t pa[2][4], pl[2][4];  // P = hi + lo in E4M3
  int slot = 0;
  uint32_t phase = 0;
  for (int t = 0; t < ntiles; ++t) {
    const uint64_t kd0 = kdesc + (uint64_t)(slot * (TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vt0 = vtdesc + (uint64_t)(slot * (TILE >> 4)), vt1 = vt0 + 2;
    mbar_wait(kready0 + slot * 8, phase);
    float sc[8][4];
    wg_qk(sc, qd0, qd1, kd0, kd1);
    wg_wait<0>();
    reg_fence(sc);
    reg_fence(o);
    reg_fence(pa);
    reg_fence(pl);
    mbar_arrive(kfree0 + slot * 8);
    const int nv = n - t * BN, cz = cz0 - t * BN;
    if (nv < BN || cz < BN - 1) {  // the split's end, or the block's own keys
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int c = nt * 8 + (lane & 3) * 2 + (e & 1);
          if (c >= nv || c > cz + 2 * mt + (e >> 1)) sc[nt][e] = NEG_INF;
        }
    }
    {
      float r[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float q[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) q[nt] = fmaxf(sc[nt][2 * e], sc[nt][2 * e + 1]);
        r[e] = fmaxf(fmaxf(fmaxf(q[0], q[1]), fmaxf(q[2], q[3])), fmaxf(fmaxf(q[4], q[5]), fmaxf(q[6], q[7])));
      }
      if (__any_sync(0xffffffffu, r[0] * scale > m[0] || r[1] * scale > m[1])) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));
          r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));
        }
        const float t0 = r[0] * scale, t1 = r[1] * scale;
        const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
        const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;
        const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
        m[0] = mn0;
        m[1] = mn1;
        mu[0] = g0 - P8_SHIFT;
        mu[1] = g1 - P8_SHIFT;
        l[0] *= a0;
        l[1] *= a1;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
          o[dn][0] *= a0;
          o[dn][1] *= a0;
          o[dn][2] *= a1;
          o[dn][3] *= a1;
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu[e >> 1]));
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {  // row sums of the FP32 P (as FA3)
        l[0] += sc[nt][0] + sc[nt][1];
        l[1] += sc[nt][2] + sc[nt][3];
      }
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        pa[kc][0] = e4m3x4(sc[4 * kc][0], sc[4 * kc][1], sc[4 * kc + 1][0], sc[4 * kc + 1][1]);
        pa[kc][1] = e4m3x4(sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);
        pa[kc][2] = e4m3x4(sc[4 * kc + 2][0], sc[4 * kc + 2][1], sc[4 * kc + 3][0], sc[4 * kc + 3][1]);
        pa[kc][3] = e4m3x4(sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);
        pl[kc][0] = e4m3x4_lo(pa[kc][0], sc[4 * kc][0], sc[4 * kc][1], sc[4 * kc + 1][0], sc[4 * kc + 1][1]);
        pl[kc][1] = e4m3x4_lo(pa[kc][1], sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);
        pl[kc][2] = e4m3x4_lo(pa[kc][2], sc[4 * kc + 2][0], sc[4 * kc + 2][1], sc[4 * kc + 3][0], sc[4 * kc + 3][1]);
        pl[kc][3] = e4m3x4_lo(pa[kc][3], sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);
      }
    }
    mbar_wait(vready0 + slot * 8, phase);
    wg_pv(o, pa, pl, vt0, vt1);
    wg_wait<0>();
    reg_fence(o);
    reg_fence(pa);
    reg_fence(pl);
    mbar_arrive(empty0 + slot * 8);
    if (++slot == S) {
      slot = 0;
      phase ^= 1;
    }
  }
  {  // the schedule's (b, s) back (fewer live registers in the loop)
    const int2 bs = *(const int2*)(sm + OFF_BAR + 240);
    b = bs.x;
    s = bs.y;
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // P = 2^(s - m + P8_SHIFT): O and l back to units of 2^(s - m)
#pragma unroll
  for (int dn = 0; dn < 8; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dn][e] *= P8_UNIT;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    l[e] += __shfl_xor_sync(0xffffffffu, l[e], 1);
    l[e] += __shfl_xor_sync(0xffffffffu, l[e], 2);
  }
  const float l0 = l[0] * P8_UNIT, l1 = l[1] * P8_UNIT;
  const int r0 = mt * 16 + (lane >> 2), c0 = (lane & 3) * 2;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int64_t w = (int64_t)(b * nsplit + s) * 128 + h * 64 + r0 + hf * 8;
    if ((lane & 3) == 0) {
      ws_m[w] = m[hf];
      ws_l[w] = hf ? l1 : l0;
    }
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) *(float2*)(ws_acc + w * 64 + dn * 8 + c0) = make_float2(o[dn][hf * 2], o[dn][hf * 2 + 1]);
  }
}

// out (BF16) = sum_s 2^(m_s - M) acc_s / sum_s 2^(m_s - M) l_s in FP32; a CTA a token, a PDL dependent of vq_attn
__global__ void __launch_bounds__(256) vq_merge(const float* __restrict__ ws_acc, const float* __restrict__ ws_m,
                                                const float* __restrict__ ws_l, uint16_t* __restrict__ out, int nsplit,
                                                int HQ) {
  const int t = blockIdx.x, b = t >> 3, hq = threadIdx.x >> 4, ln = threadIdx.x & 15;
  const int64_t r = (int64_t)b * nsplit * 128 + (hq >> 3) * 64 + (t & 7) * 8 + (hq & 7);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float mx = NEG_INF;
  for (int s0 = ln; s0 < nsplit; s0 += 64)  // 4 loads in flight; past the end the last split's (max: idempotent)
#pragma unroll
    for (int s = s0; s < s0 + 64; s += 16) mx = fmaxf(mx, ws_m[r + 128 * min(s, nsplit - 1)]);
#pragma unroll
  for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, den = 0.f;
  for (int s0 = 0; s0 < nsplit; s0 += 16) {
    float ms[16], l[16];
    float4 a[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {  // 16 splits' loads in flight; past the end the last one's, unused
      const int c = min(s0 + j, nsplit - 1);
      ms[j] = ws_m[r + 128 * c];
      l[j] = ws_l[r + 128 * c];
      a[j] = *(const float4*)(ws_acc + (r + 128 * c) * 64 + 4 * ln);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j)
      if (s0 + j < nsplit) {
        const float w = ms[j] == NEG_INF ? 0.f : ex2(ms[j] - mx);
        den = fmaf(w, l[j], den);
        a0 = fmaf(w, a[j].x, a0);
        a1 = fmaf(w, a[j].y, a1);
        a2 = fmaf(w, a[j].z, a2);
        a3 = fmaf(w, a[j].w, a3);
      }
  }
  const float inv = den > 0.f ? 1.f / den : 0.f;  // no key (a padded request): 0
  uint32_t lo, hi;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(a1 * inv), "f"(a0 * inv));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(a3 * inv), "f"(a2 * inv));
  *(uint2*)(out + ((int64_t)t * HQ + hq) * 64 + 4 * ln) = make_uint2(lo, hi);
}
"""

class VerifyAttention:
  """The verify kernel for one device; partials for one wave of CTAs are allocated once."""

  def __init__(self, device: torch.device):
    props = torch.cuda.get_device_properties(device)
    self.num_sm = props.multi_processor_count
    # shared memory of a CTA at two per SM (1 KB each is reserved)
    self.smem_cap = (props.shared_memory_per_multiprocessor - 2 * 1024) // 2
    src = f"#define NSM {self.num_sm}\n" + _SRC
    self.kernels = Kernels(
      "verify_attention_sm90", lambda name: (src, {"compute_capability": "90a"})
    )
    # compiled here, at the shared-memory cap (any page-table width)
    self.names = {rch: f"vq_attn<{_SLOTS}, {'true' if rch else 'false'}>" for rch in (False, True)}
    for name in self.names.values():
      self.kernels.get(name, self.smem_cap)
    self.kernels.get("vq_merge")
    ctas = 2 * self.num_sm
    self.ws_acc = torch.empty(ctas * _ROWS * HEAD_DIM, dtype=torch.float32, device=device)
    self.ws_m = torch.empty(ctas * _ROWS, dtype=torch.float32, device=device)
    self.ws_l = torch.empty_like(self.ws_m)

  @staticmethod
  def supports_heads(num_q_heads: int, num_kv_heads: int, head_dim: int) -> bool:
    return (num_q_heads, num_kv_heads, head_dim) == (Q_HEADS, KV_HEADS, HEAD_DIM)

  @staticmethod
  def supports(batch: int, num_q_heads: int, num_kv_heads: int, head_dim: int) -> bool:
    return MIN_REQUESTS <= batch <= MAX_REQUESTS and VerifyAttention.supports_heads(num_q_heads, num_kv_heads, head_dim)

  def __call__(self, q, k_cache, v_cache, page_table, cache_seqlens, softmax_scale: float, out, nsplit: int = 0):
    """q [B * 8, 16, 64] E4M3; k / v cache rows of 2 x 64 E4M3; page_table [B, width] int32 (page size 1); cache_seqlens [B] int32 (keys incl. the block's 8); out [B * 8, 16, 64] BF16."""
    b = cache_seqlens.shape[0]
    # one wave of 2 CTAs a SM, <= 256 CTAs (264: 10-20% slower at 4 / 8 requests)
    nsplit = nsplit or min(256, 2 * self.num_sm) // b
    # page-table rows of the longest split (fast weight <= 1.5 x the mean)
    rows = (math.ceil(page_table.shape[1] * 3 / (2 * nsplit * 64)) + 1) * 64
    fixed = 1024 + _SLOTS * 64 * 256 + 2 * 64 * 64 + 256
    rch = fixed + rows * 4 > self.smem_cap
    smem = fixed + (rows * 4 if not rch else (self.smem_cap - fixed) // 512 * 512)
    scale_bits = struct.unpack("<i", struct.pack("<f", softmax_scale * _LOG2E))[0]
    self.kernels.launch(
      self.names[rch],
      (nsplit, b, 1),
      (384, 1, 1),
      [q, cache_seqlens, page_table, page_table.stride(0), k_cache, v_cache,
      self.ws_acc, self.ws_m, self.ws_l, Q_HEADS, scale_bits],
      smem,
    )  # fmt: skip
    self.kernels.launch(
      "vq_merge", (b * TOKENS, 1, 1), (256, 1, 1),
      [self.ws_acc, self.ws_m, self.ws_l, out, nsplit, Q_HEADS], 0, pdl=True,
    )  # fmt: skip
    return out
