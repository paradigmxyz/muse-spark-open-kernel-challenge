# okc: problem=muse_bf16_proj
"""Dense projections as one pass over losslessly compressed weights (H200, sm_90a).

Up to 32 tokens these projections are bound by the weight bytes, so prepare() stores every weight in 12
bits, losslessly, and the kernel streams those bytes once. A BF16 value is a sign, an 8-bit exponent and a
7-bit mantissa; random-normal weights use only a narrow band of exponents (2.5 bits of entropy). Each
matrix is scaled by a power of two (exact, undone on the FP32 output) so that its 16 most populated
exponents land on [112, 127]. A weight is then its low byte (exponent bit 0 + mantissa, stored as is) and
a nibble: the sign plus exponent bits 1..3, the rest being the constant 0111. The ~1e-4 of weights outside
the window are stored as a nearby in-window value plus an exact FP32 correction applied in the epilogue.

Layout: weights are the B operand of mma.sync m16n8k16 (8 weight rows x k16; the tokens are the 16-row A
operand, read with ldmatrix from a TMA-loaded, 128B-swizzled x tile). For each 8-row tile and 128
columns, lane (g, t) owns 4 records of 8 values (two k16 steps of row g): three 16-byte planes hold their
low bytes (2 words) and nibbles (1 word). Nibbles sit where a rotate by 0/4/8/12 and one mask put each
register's sign and exponent bits in place; a byte-permute merges the low bytes and the constant bits.
A partial tile (v < 8 rows) is the first 4v lanes of a full one, so rows split across clusters with no
padding.

Work split: clusters of S CTAs; cluster g owns an exact 1/G of the rows, CTA s of the cluster a 1/S of k.
Each CTA streams its block (contiguous, stage-major) with one TMA bulk copy per stage plus one 2D tensor
copy per 64 columns of x. Partial sums meet in shared memory and are reduced across the cluster through
distributed shared memory. S grows with the tokens to keep x's re-reads from L2 small. The FP32 router
runs as BF16 hi + lo rows (each with its own window), summed in FP32. Above 32 tokens: cuBLAS.
"""

import os
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

constexpr int NCW = 16;                    // consumer warps (warps 1..16)
constexpr int W_P = 0;                     // producer warp: launched first, so the copies start earliest
constexpr int THREADS = (NCW + 1) * 32;
constexpr int SMEM_MAX = 227 * 1024;

struct Params {
  const uint8_t* w;         // packed blocks in CTA order
  const int* corr;          // per CTA, corr_ints ints: row offsets [R + 1], then (column, delta bits) pairs by row
  const __nv_bfloat16* x;   // [m][k]
  void* out;                // [m][rows] bf16, router [m][rows / 2] f32
  int m, k, nrows, S, G, kc, nstage, stage_bytes, xbytes, wk, corr_ints, own_max;
  int lg_s, kp, nk;           // log2 S, k / S, kp / kc
  unsigned int g_magic;       // floor(a / G) = umulhi(a, g_magic) for a < 2^20
  float scale0, scale1;     // 2^-shift of even / odd rows (they differ only for the router's hi / lo)
  unsigned long long* trace;  // optional [grid][16] globaltimer stamps (harness/proj_trace.py)
  int pdl;                  // host side: launched with programmatic stream serialization
};

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define PSTAMP(k) do { if (P.trace) P.trace[blockIdx.x * 16 + (k)] = gtime(); } while (0)

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n"
               "WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
               "@!p bra WAIT_%=;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* map, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(map), "r"(0), "r"(0), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(addr), "r"(rank));
  return remote;
}
// bytes of this CTA's shared memory into a peer's, completing on the peer's mbarrier
__device__ __forceinline__ void bulk_s2peer(uint32_t remote_dst, uint32_t src, uint32_t bytes, uint32_t remote_bar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(remote_dst), "r"(src), "r"(bytes), "r"(remote_bar) : "memory");
}

__device__ __forceinline__ uint2 lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr));
  return v;
}
// One record (8 BF16 values = the B fragments of two k16 steps) from its low-byte words a (values 0-3),
// b (values 4-7) and nibble word c. Value v's sign / exponent code sit in the byte window starting at bit
// 4w of c (w = 0,2,4,6,1,3,5,7 for v = 0..7): bytes of c and of c rotated by 4 are those windows.
// (p & mask) | bits in one LOP3: mask and bits come in as registers (two immediates would split it in two)
__device__ __forceinline__ uint32_t lop_and_or(uint32_t p, uint32_t mask, uint32_t bits) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(p), "r"(mask), "r"(bits));
  return r;
}
__device__ __forceinline__ uint32_t opaque(uint32_t v) {
  uint32_t r;
  asm("mov.b32 %0, %1;" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ void dec_record(uint32_t a, uint32_t b, uint32_t c, uint32_t mask, uint32_t bits,
                                           uint32_t (&o)[4]) {
  const uint32_t rc = __funnelshift_r(c, c, 4);
  o[0] = lop_and_or(__byte_perm(a, c, 0x5140u), mask, bits);
  o[1] = lop_and_or(__byte_perm(a, c, 0x7362u), mask, bits);
  o[2] = lop_and_or(__byte_perm(b, rc, 0x5140u), mask, bits);
  o[3] = lop_and_or(__byte_perm(b, rc, 0x7362u), mask, bits);
}

// Sum the WK slices [WK][R][RS] into slice 0 and add each row's corrections (x * delta; x from the x tiles,
// swizzled unless m == 1). Only the float4 columns holding tokens < m are touched.
template <int WK, int NA>
__device__ __forceinline__ void reduce_slices(float* part, const int* cs, const uint8_t* sm, int R, int m, int tid) {
  constexpr int RS4 = (16 * NA + 4) / 4;
  const int lc = m <= 4 ? 0 : m <= 8 ? 1 : m <= 16 ? 2 : 3, n4 = R << lc;
  float4* p4 = reinterpret_cast<float4*>(part);
  for (int i = tid; i < n4; i += THREADS) {
    const int r = i >> lc, c = i & ((1 << lc) - 1), f = r * RS4 + c;
    float4 v = p4[f];
#pragma unroll
    for (int p = 1; p < WK; ++p) {
      const float4 w = p4[p * R * RS4 + f];
      v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
    }
    for (int e = cs[r]; e < cs[r + 1]; ++e) {
      const int kk = cs[R + 1 + 2 * e], T = kk >> 6, col = kk & 63;
      const float d = __int_as_float(cs[R + 2 + 2 * e]);
      float xv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int t = 4 * c + j, line = T * m + t, sw = m == 1 ? 0 : line & 7;
        xv[j] = t < m ? __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                            sm + line * 128 + (((col >> 3) ^ sw) << 4) + (col & 7) * 2)) : 0.f;
      }
      v.x += xv[0] * d; v.y += xv[1] * d; v.z += xv[2] * d; v.w += xv[3] * d;
    }
    p4[f] = v;
  }
}

// NA: 16-token A tiles (1 up to 16 tokens, 2 up to 32); TPW: 8-row tiles per warp; ROUTER: rows are hi/lo pairs;
// XB (m <= 8): x is the n8 B operand and pairs of decoded 8-row tiles form the 16-row A operand, halving the MMAs.
// x (this CTA's k range, all tokens) is loaded once; weights stream through the ring, one bulk copy per stage.
// Consumers: WK warps share each group of tiles {tg, tg + TG, ...} (TG = 16 / WK) and take every WK-th pair of
// records (64 columns = one x tile) of every stage; each pair feeds TPW independent accumulator chains.
template <int NA, int TPW, bool ROUTER, bool XB>
__global__ void __launch_bounds__(THREADS, 1) gemv_kernel(const __grid_constant__ CUtensorMap tmap, const Params P) {
  extern __shared__ uint8_t smem_raw[];
  if (threadIdx.x == 0) PSTAMP(0);
  // programmatic dependent launch: the next kernel may start now (it waits for this grid before reading)
  if (threadIdx.x == 0) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmap) : "memory");
  }
  const uint32_t raw = su32(smem_raw), base = (raw + 1023) & ~1023u;
  uint8_t* sm = smem_raw + (base - raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // no divisions on the way to the first copy: S is a power of two, / G is a multiply-high
  const int S = P.S, cta = blockIdx.x, g = cta >> P.lg_s, s = cta & (S - 1);
  const int half = ROUTER ? P.nrows >> 1 : P.nrows, mul = ROUTER ? 2 : 1;
  const int r0 = mul * (int)__umulhi((unsigned)(half * g), P.g_magic);
  const int r1 = mul * (int)__umulhi((unsigned)(half * (g + 1)), P.g_magic);
  const int R = r1 - r0, T8 = (R + 7) >> 3, m = P.m;   // R is the same on every rank of a cluster
  const int kp = P.kp, k0 = s * kp, KC = P.kc, nk = P.nk, NST = P.nstage, PPS = KC >> 6;
  const int wbytes = R * KC * 3 / 2;
  const int SB = P.stage_bytes;
  const uint32_t xs = base, ring = base + P.xbytes;
  const uint32_t bar_x = ring + NST * SB, bar_full = bar_x + 8, bar_empty = bar_full + 8 * NST;
  const uint32_t bar_recv = bar_empty + 8 * NST, zrow = (bar_recv + 8 + 15) & ~15u;
  const int* cs = reinterpret_cast<const int*>(sm + (zrow - base) + 16);  // this CTA's corrections (bulk-copied)
  float* recv = reinterpret_cast<float*>(sm + (zrow - base) + 16 + 4 * P.corr_ints);  // [S - 1][own][16 NA + 4]
  if (warp == W_P) {
    if (lane < NST) { mbar_init(bar_full + 8 * lane, 1); mbar_init(bar_empty + 8 * lane, NCW); }
    if (lane == 31) {
      mbar_init(bar_x, 1);
      mbar_init(bar_recv, 1);
    }
    if (lane < NST || lane == 31) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncwarp();
    if (lane == 0) {
      // stage 0 goes out before anything else (cluster barrier, accumulators), then x, then the other stages
      // (all at once they would land together, x behind them)
      const uint8_t* src = P.w + ((long)r0 * P.k + (long)s * R * kp) * 3 / 2;
      PSTAMP(8);
      mbar_expect_tx(bar_full, wbytes);
      bulk_g2s(ring, src, wbytes, bar_full);
      // x is the previous kernel's output: the weights above are already on their way
      asm volatile("griddepcontrol.wait;" ::: "memory");
      PSTAMP(10);
      mbar_expect_tx(bar_x, m * kp * 2 + 4 * P.corr_ints);
      tma_3d(xs, &tmap, k0 / 64, bar_x);
      bulk_g2s(zrow + 16, P.corr + (long)cta * P.corr_ints, 4 * P.corr_ints, bar_x);
      const int n0 = nk < NST ? nk : NST;
      for (int i = 1; i < n0; ++i) {
        mbar_expect_tx(bar_full + 8 * i, wbytes);
        bulk_g2s(ring + i * SB, src + (long)i * wbytes, wbytes, bar_full + 8 * i);
      }
      PSTAMP(1);
      // the S - 1 peers each send this rank's rows of their partial sums
      if (S > 1) {
        const int U_ = ROUTER ? 2 : 1, UN_ = R / U_;
        const int own_ = (((UN_ * (s + 1)) >> P.lg_s) - ((UN_ * s) >> P.lg_s)) * U_;
        mbar_expect_tx(bar_recv, (S - 1) * own_ * (16 * NA + 4) * 4);
      }
    }
    asm volatile("bar.arrive 1, %0;" :: "n"(THREADS) : "memory");   // barriers ready for the consumers
  } else {
    if (tid < 36) reinterpret_cast<uint32_t*>(sm + (zrow - base))[tid - 32] = 0u;
    asm volatile("bar.sync 1, %0;" :: "n"(THREADS) : "memory");
  }
  // peers may send into this CTA only after its barriers exist: arrive now, wait before the first remote access
  // (relaxed: the barrier inits are already released cluster-wide, and a release here would wait for the copies)
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  const int cw = warp - 1, ctid = tid - 32;   // consumer warp / thread index
  const int WK = P.wk, TG = NCW / WK, phase = cw & (WK - 1), tg = cw >> (31 - __clz(WK));
  float acc[TPW][NA][4];
#pragma unroll
  for (int u = 0; u < TPW; ++u)
#pragma unroll
    for (int a = 0; a < NA; ++a) acc[u][a][0] = acc[u][a][1] = acc[u][a][2] = acc[u][a][3] = 0.f;

  if (warp == W_P) {
    if (lane == 0) {
      const uint8_t* src = P.w + ((long)r0 * P.k + (long)s * R * kp) * 3 / 2;
      // the rest of the stages (the first NST went out above); ring slot and its phase parity, advanced per stage
      // (NST is a runtime value: no division per stage)
      for (int i = NST, slot = 0, par = 1; i < nk; ++i, slot = slot == NST - 1 ? (par ^= 1, 0) : slot + 1) {
        mbar_wait(bar_empty + 8 * slot, par ^ 1);
        const uint32_t bar = bar_full + 8 * slot;
        mbar_expect_tx(bar, wbytes);
        bulk_g2s(ring + slot * SB, src + (long)i * wbytes, wbytes, bar);
      }
    }
  } else {
    // every warp runs TPW tiles; a tile past T8 re-reads tile tg (its results are never stored)
    uint32_t toff[TPW];
#pragma unroll
    for (int u = 0; u < TPW; ++u) toff[u] = (tg + u * TG < T8 ? tg + u * TG : tg) * 768 + lane * 24;
    const uint32_t kmask = opaque(0x87FF87FFu), kbits = opaque(0x38003800u);
    // x fragment offsets within a column tile (rows of 128 B): token row, 16-byte chunk (swizzled unless m == 1)
    const bool XFAST = m == 1 || (m & 7) == 0;
    int xo[4][NA];
#pragma unroll
    for (int a = 0; a < NA; ++a) {
      const int tok = 16 * a + ((NA == 1 && m <= 8) ? (lane & 7) : (lane & 15));
      const int hi = (NA == 1 && m <= 8) ? ((lane >> 3) & 1) : (lane >> 4);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const int c = 2 * st + hi;
        xo[st][a] = tok >= m ? -1 : m == 1 ? c * 16 : tok * 128 + ((c ^ (tok & 7)) << 4);
      }
    }
    mbar_wait(bar_x, 0);
    if (ctid == 0) PSTAMP(2);
    for (int i = 0, slot = 0, par = 0; i < nk; ++i, slot = slot == NST - 1 ? (par ^= 1, 0) : slot + 1) {
      mbar_wait(bar_full + 8 * slot, par);
      if (ctid == 0 && i == 0) PSTAMP(3);
      const uint32_t ws = ring + slot * SB;
      for (int p = (phase - i * PPS) & (WK - 1); p < PPS; p += WK) {
        const int T = i * PPS + p;  // x column tile of this pair
        uint32_t xa[4][NA][4];
        if (XFAST) {
          const uint32_t xt = xs + T * m * 128;
#pragma unroll
          for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int a = 0; a < NA; ++a) {
              if (NA == 1 && m <= 8) {  // tokens 8..15 are zero rows
                ldsm_x2(xa[st][a][0], xa[st][a][2], xo[st][a] < 0 ? zrow : xt + xo[st][a]);
                xa[st][a][1] = xa[st][a][3] = 0u;
              } else {
                ldsm_x4(xa[st][a], xo[st][a] < 0 ? zrow : xt + xo[st][a]);
              }
            }
        } else {
#pragma unroll
          for (int a = 0; a < NA; ++a) {
            const int tok = 16 * a + (lane & 15);
            const int line = T * m + tok, sw = line & 7;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
              const int c = 2 * st + (lane >> 4);
              ldsm_x4(xa[st][a], tok < m ? xs + line * 128 + ((c ^ sw) << 4) : zrow);
            }
          }
        }
        const uint32_t pb = ws + p * R * 96;
        // all tiles' words first (one latency), then decode, then the MMAs of independent tiles interleaved
        uint2 w[TPW][3];
#pragma unroll
        for (int u = 0; u < TPW; ++u) {
          w[u][0] = lds64(pb + toff[u]);
          w[u][1] = lds64(pb + toff[u] + 8);
          w[u][2] = lds64(pb + toff[u] + 16);
        }
        uint32_t b[TPW][2][4];
#pragma unroll
        for (int u = 0; u < TPW; ++u) {
          dec_record(w[u][0].x, w[u][0].y, w[u][1].x, kmask, kbits, b[u][0]);
          dec_record(w[u][1].y, w[u][2].x, w[u][2].y, kmask, kbits, b[u][1]);
        }
        if (XB) {
          // A = tiles (2v, 2v + 1) of this warp (rows g and g + 8), B = x (tokens 0..7); accumulate in acc[2v][0]
#pragma unroll
          for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int v = 0; v < (TPW + 1) / 2; ++v) {
              uint32_t af[4];
              af[0] = b[2 * v][st >> 1][2 * (st & 1)];
              af[2] = b[2 * v][st >> 1][2 * (st & 1) + 1];
              af[1] = 2 * v + 1 < TPW ? b[2 * v + 1][st >> 1][2 * (st & 1)] : 0u;
              af[3] = 2 * v + 1 < TPW ? b[2 * v + 1][st >> 1][2 * (st & 1) + 1] : 0u;
              mma16816(acc[2 * v][0], af, xa[st][0][0], xa[st][0][2]);
            }
        } else {
#pragma unroll
          for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int u = 0; u < TPW; ++u)
#pragma unroll
              for (int a = 0; a < NA; ++a)
                mma16816(acc[u][a], xa[st][a], b[u][st >> 1][2 * (st & 1)], b[u][st >> 1][2 * (st & 1) + 1]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_empty + 8 * slot);
    }
    if (ctid == 0) PSTAMP(4);
  }

  // ---- epilogue: partial sums [16 NA tokens][R rows] in the (now idle) ring, corrections, cluster reduction ----
  __syncthreads();
  // each warp stores its accumulators in its phase's slice [WK][R rows][RS] (rows padded to RS floats: 16-byte
  // multiples, conflict-free fragment stores); one pass then sums the slices and adds the row's corrections
  constexpr int TOK = 16 * NA, RS = TOK + 4;
  float* part = reinterpret_cast<float*>(sm + (ring - base));
  if (warp != W_P && XB) {
    // C of A-tile v: rows gq of tiles 2v (c0, c1) and 2v + 1 (c2, c3), tokens 2tq, 2tq + 1
    const int gq = lane >> 2, tq = lane & 3;
    float* sl = part + phase * R * RS;
#pragma unroll
    for (int v = 0; v < (TPW + 1) / 2; ++v) {
      const int j0 = tg + 2 * v * TG, j1 = j0 + TG, row0 = 8 * j0 + gq, row1 = 8 * j1 + gq;
      if (j0 < T8 && row0 < R) { sl[row0 * RS + 2 * tq] = acc[2 * v][0][0]; sl[row0 * RS + 2 * tq + 1] = acc[2 * v][0][1]; }
      if (2 * v + 1 < TPW && j1 < T8 && row1 < R) {
        sl[row1 * RS + 2 * tq] = acc[2 * v][0][2];
        sl[row1 * RS + 2 * tq + 1] = acc[2 * v][0][3];
      }
    }
  } else if (warp != W_P) {
    const int gq = lane >> 2, tq = lane & 3;
    float* sl = part + phase * R * RS;
#pragma unroll
    for (int u = 0; u < TPW; ++u) {
      const int j = tg + u * TG;
      if (j >= T8) break;
      const int row = 8 * j + 2 * tq;
#pragma unroll
      for (int a = 0; a < NA; ++a) {
        const int t0 = 16 * a + gq;
        if (row < R) { sl[row * RS + t0] = acc[u][a][0]; sl[row * RS + t0 + 8] = acc[u][a][2]; }
        if (row + 1 < R) { sl[(row + 1) * RS + t0] = acc[u][a][1]; sl[(row + 1) * RS + t0 + 8] = acc[u][a][3]; }
      }
    }
  }
  __syncthreads();
  if (WK > 1 || cs[R] > 0) {
    switch (WK) {
      case 1: reduce_slices<1, NA>(part, cs, sm, R, m, tid); break;
      case 2: reduce_slices<2, NA>(part, cs, sm, R, m, tid); break;
      case 4: reduce_slices<4, NA>(part, cs, sm, R, m, tid); break;
      case 8: reduce_slices<8, NA>(part, cs, sm, R, m, tid); break;
      default: reduce_slices<16, NA>(part, cs, sm, R, m, tid); break;
    }
    __syncthreads();
  }
  if (tid == 0) PSTAMP(5);
  // rows are reduced in units (router: hi/lo row pairs); rank q owns units [UN q / S, UN (q + 1) / S). Every
  // rank sends each peer that peer's rows with one bulk copy into the peer's receive slot.
  const int U = ROUTER ? 2 : 1, UN = R / U, own_max = P.own_max;
  const int lo = ((UN * s) >> P.lg_s) * U, own = ((UN * (s + 1)) >> P.lg_s) * U - lo;
  if (S > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (tid == 0) {
      const uint32_t rbase = su32(recv), pbase = su32(part);
      for (int q = 1; q < S; ++q) {
        const int peer = (s + q) & (S - 1), plo = ((UN * peer) >> P.lg_s) * U;
        const int pown = ((UN * (peer + 1)) >> P.lg_s) * U - plo;
        const int slot = s < peer ? s : s - 1;
        bulk_s2peer(mapa(rbase + 4 * slot * own_max * RS, peer), pbase + 4 * plo * RS, 4 * pown * RS,
                    mapa(bar_recv, peer));
      }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
    mbar_wait(bar_recv, 0);
  }
  if (tid == 0) PSTAMP(6);
  const int on = own / U;
  for (int idx = tid; idx < m * on; idx += THREADS) {
    const int t = idx / on, rr = U * (idx - t * on);
    float v0 = part[(lo + rr) * RS + t], v1 = ROUTER ? part[(lo + rr + 1) * RS + t] : 0.f;
#pragma unroll
    for (int q = 0; q < 7; ++q)
      if (q < S - 1) {
        v0 += recv[(q * own_max + rr) * RS + t];
        if (ROUTER) v1 += recv[(q * own_max + rr + 1) * RS + t];
      }
    if (ROUTER)
      reinterpret_cast<float*>(P.out)[(long)t * (P.nrows >> 1) + ((r0 + lo + rr) >> 1)] = v0 * P.scale0 + v1 * P.scale1;
    else
      reinterpret_cast<__nv_bfloat16*>(P.out)[(long)t * P.nrows + r0 + lo + rr] = __float2bfloat16_rn(v0 * P.scale0);
  }
  // our outgoing copies must finish reading this CTA's shared memory before it exits
  if (S > 1 && tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  if (tid == 0) PSTAMP(7);
}

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

template <int NA, int TPW, bool ROUTER, bool XB>
void launch(const CUtensorMap& tmap, const Params& P, int grid, int smem) {
  auto kern = gemv_kernel<NA, TPW, ROUTER, XB>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(THREADS, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (P.pdl) {   // may start before the previous kernel ends
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na++].val.programmaticStreamSerializationAllowed = 1;
  }
  if (P.S > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = P.S;
    at[na].val.clusterDim.y = 1;
    at[na++].val.clusterDim.z = 1;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmap, P));
}

template <int NA, bool ROUTER, bool XB>
void launch_tpw(int tpw, const CUtensorMap& tmap, const Params& P, int grid, int smem) {
  if (tpw == 1) launch<NA, 1, ROUTER, XB>(tmap, P, grid, smem);
  else if (tpw == 2) launch<NA, 2, ROUTER, XB>(tmap, P, grid, smem);
  else launch<NA, 3, ROUTER, XB>(tmap, P, grid, smem);
}

}  // namespace

int64_t max_clusters(int64_t S) {
  auto kern = gemv_kernel<1, 1, false, false>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S * 64, 1, 1);
  cfg.blockDim = dim3(THREADS, 1, 1);
  cfg.dynamicSmemBytes = SMEM_MAX;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, kern, &cfg));
  return n;
}

static unsigned long long* g_trace = nullptr;
// harness only: stamp every following launch into trace [grid][16] (an empty tensor turns it off)
void gemv_trace(torch::Tensor trace) {
  g_trace = trace.numel() ? reinterpret_cast<unsigned long long*>(trace.data_ptr<int64_t>()) : nullptr;
}

// x [m <= 32, k] bf16; w, corr from prepare(); nrows: output rows (router: 2 x 256 hi/lo rows)
torch::Tensor gemv(torch::Tensor x, torch::Tensor w, torch::Tensor corr, int64_t nrows, int64_t S, int64_t G,
                   int64_t kc, int64_t router, double scale0, double scale1, int64_t pdl) {
  const int m = x.size(0), k = x.size(1);
  TORCH_CHECK(m >= 1 && m <= 32 && x.is_contiguous(), "gemv: 1..32 contiguous tokens");
  const int NA = m <= 16 ? 1 : 2;
  const int rmax = router ? 2 * (int)((nrows / 2 + G - 1) / G) : (int)((nrows + G - 1) / G);
  const int t8 = (rmax + 7) / 8;
  int tg = 1;
  while (tg < 16 && (t8 + tg - 1) / tg > 3) tg *= 2;
  const int tpw = (t8 + tg - 1) / tg;
  TORCH_CHECK(tpw <= 3, "gemv: too many rows per cluster");
  const int kp = (int)(k / S), nk = (int)(kp / kc);
  const int xbytes = (m * kp * 2 + 1023) / 1024 * 1024;
  const int stage = (rmax * (int)kc * 3 / 2 + 127) / 128 * 128;
  // rows each rank of a cluster reduces (router: whole hi/lo pairs), and the buffer its peers push them into
  const int units = router ? rmax / 2 : rmax, own_max = (router ? 2 : 1) * ((units + (int)S - 1) / (int)S);
  // alignment, x, barriers + zero row + corrections + receive buffer (+ partial-tile over-read slack)
  const int RS = 16 * NA + 4;
  const int corr_ints = (int)corr.size(1);
  const int extra = 1024 + xbytes + 16 * (2 * 8 + 2) + 32 + 4 * corr_ints +
                    4 * ((int)S - 1) * own_max * RS + 768;
  int nst = (SMEM_MAX - extra) / stage;
  nst = nst > 8 ? 8 : nst;
  nst = nst > nk ? nk : nst;
  TORCH_CHECK(nst >= 1 && (16 / tg) * (16 * NA + 4) * rmax * 4 <= nst * stage, "gemv: stage too large");
  const int smem = extra + nst * stage;
  auto out = torch::empty({m, router ? nrows / 2 : nrows}, x.options().dtype(router ? torch::kFloat32 : torch::kBFloat16));

  // x as [k / 64][m][64]: one copy lands this CTA's kp / 64 column tiles, each m rows x 128 B (128B-swizzled
  // unless m == 1)
  CUtensorMap tmap;
  cuuint64_t dims[3] = {64, (cuuint64_t)m, (cuuint64_t)(k / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)k * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)m, (cuuint32_t)(kp / 64)};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = encode_fn()(&tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, m == 1 ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "gemv: tensor map encode failed");

  Params P;
  P.w = w.data_ptr<uint8_t>();
  P.corr = corr.data_ptr<int>();
  P.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  P.out = out.data_ptr();
  P.m = m; P.k = k; P.nrows = (int)nrows; P.S = (int)S; P.G = (int)G; P.kc = (int)kc; P.nstage = nst;
  P.stage_bytes = stage; P.xbytes = xbytes; P.wk = 16 / tg; P.corr_ints = corr_ints; P.own_max = own_max;
  P.scale0 = (float)scale0; P.scale1 = (float)scale1;
  P.trace = g_trace;
  P.pdl = (int)pdl;
  TORCH_CHECK((S & (S - 1)) == 0 && S <= 8, "gemv: cluster size must be 1, 2, 4 or 8");
  P.lg_s = S == 1 ? 0 : S == 2 ? 1 : S == 4 ? 2 : 3;
  P.kp = kp; P.nk = nk;
  P.g_magic = (unsigned)((0x100000000ull + G - 1) / G);   // exact for numerators below 2^32 / G
  const int grid = (int)(G * S);
  const bool xb = m <= 8;
  if (router) {
    if (xb) launch_tpw<1, true, true>(tpw, tmap, P, grid, smem);
    else if (NA == 1) launch_tpw<1, true, false>(tpw, tmap, P, grid, smem);
    else launch_tpw<2, true, false>(tpw, tmap, P, grid, smem);
  } else {
    if (xb) launch_tpw<1, false, true>(tpw, tmap, P, grid, smem);
    else if (NA == 1) launch_tpw<1, false, false>(tpw, tmap, P, grid, smem);
    else launch_tpw<2, false, false>(tpw, tmap, P, grid, smem);
  }
  return out;
}
"""

CPP_SRC = """
int64_t max_clusters(int64_t S);
void gemv_trace(torch::Tensor trace);
torch::Tensor gemv(torch::Tensor x, torch::Tensor w, torch::Tensor corr, int64_t nrows, int64_t S, int64_t G,
                   int64_t kc, int64_t router, double scale0, double scale1, int64_t pdl);
torch::Tensor skv(torch::Tensor x, torch::Tensor w, torch::Tensor esc, int64_t N, int64_t pmax, int64_t base4, int64_t cfg,
                  int64_t pdl, int64_t out_cols, int64_t prew);
"""

# Skinny projections, m <= 32 (skv): every CTA owns R rows over all of k, so there is no cross-CTA reduction.
# Design after the sk2 kernel of github.com/vjeux/okc-2026 (Apache-2.0): the x tile is the mma.m16n8k16 A
# operand (16 tokens x 16 k, ldmatrix from a 128B-swizzled TMA box), the weights the B operand (8 rows x 16 k)
# decoded into registers from the 12-bit stream (low byte + sign / exponent-offset nibble per weight); the stream
# is stage-major ([stage][cta][...]: at any moment every CTA reads one contiguous region); the weight copies of
# the first stages go out before the dependency wait (they do not depend on the previous kernel). Weights whose
# exponent falls outside the matrix's 16-exponent window are exact-corrected (x * (true - decoded), FP32).
SKV_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace skvk {

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n"
               "WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
               "@!p bra WAIT_%=;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* map, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(map), "r"(0), "r"(0), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void named_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}

// One (8-row tile, 64-k unit) for this lane: 16 low bytes (k-steps j = 0..3, values k = 16j + 2t + {0, 1, 8, 9})
// and 16 four-bit codes (sign << 3 | exponent offset); cw.x holds steps 0 (low nibbles) and 1 (high nibbles),
// cw.y steps 2 and 3. Rebuilds the exact BF16 pairs of the B fragments: b[2j] = (k, k + 1), b[2j + 1] = (k + 8, k + 9).
__device__ __forceinline__ void decode16(const uint4 lw, const uint2 cw, uint32_t base4, uint32_t* b) {
  const uint32_t h0 = ((cw.x << 4) & 0x80808080u) | ((cw.x & 0x07070707u) + base4);
  const uint32_t h1 = (cw.x & 0x80808080u) | (((cw.x >> 4) & 0x07070707u) + base4);
  const uint32_t h2 = ((cw.y << 4) & 0x80808080u) | ((cw.y & 0x07070707u) + base4);
  const uint32_t h3 = (cw.y & 0x80808080u) | (((cw.y >> 4) & 0x07070707u) + base4);
  b[0] = __byte_perm(lw.x, h0, 0x5140); b[1] = __byte_perm(lw.x, h0, 0x7362);
  b[2] = __byte_perm(lw.y, h1, 0x5140); b[3] = __byte_perm(lw.y, h1, 0x7362);
  b[4] = __byte_perm(lw.z, h2, 0x5140); b[5] = __byte_perm(lw.z, h2, 0x7362);
  b[6] = __byte_perm(lw.w, h3, 0x5140); b[7] = __byte_perm(lw.w, h3, 0x7362);
}

struct SkvParams {
  const uint8_t* w;     // stage-major [nst][grid][NW][UPW][NT][768]
  const int2* esc;      // [grid][pmax]: [0] = (count, 0), then ((row << 16) | col, (true bits << 16) | decoded bits) by col
  __nv_bfloat16* out;   // [M][ldo]: columns [0, N) computed, [N, ldo) zero-filled
  const __nv_bfloat16* x;  // [M][K] (escape corrections)
  int M, N, K, nst, pmax, ldo;
  int prew;             // weight stages copied before the dependency wait (the rest of the first ring after it)
  uint32_t base4;
};

constexpr int TU = 768;

template <int R> struct Pitch { static constexpr int RP = R + ((40 - (R % 32)) % 32); };

template <int MT, int NT, int NWR, int WSK, int UPW, int NSTAGE>
__global__ void __launch_bounds__((NWR * WSK + 2) * 32, 1) skv_kernel(const __grid_constant__ CUtensorMap xmap, const SkvParams P) {
  constexpr int NW = NWR * WSK, R = NWR * NT * 8, UPS = WSK * UPW;
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = Pitch<R>::RP, CP = R + 1;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = su32(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gb = smem_raw + (sbase - sraw);
  const int M = P.M;
  const uint32_t XU = (uint32_t)M * 128u, XBY = UPS * XU;
  const uint32_t SST = (XBY + WBY + 1023u) & ~1023u;
  const uint32_t full0 = sbase + NSTAGE * SST, empty0 = full0 + 8 * NSTAGE, tbar = full0 + 16 * NSTAGE;
  const uint32_t zrow = tbar + 16;                                                    // 128 zero bytes
  float* corr = reinterpret_cast<float*>(gb + NSTAGE * SST + 16 * NSTAGE + 16 + 128);  // [TOKS][CP]
  float* red = corr + TOKS * CP;                                                        // [WSK][TOKS][RP]
  int2* etab = reinterpret_cast<int2*>(red + WSK * TOKS * RP);                         // [pmax]
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int cta = blockIdx.x, nst = P.nst;
  const uint8_t* wsrc = P.w + (size_t)cta * WBY;
  const size_t wstride = (size_t)gridDim.x * WBY;
  const int pre = nst < NSTAGE ? nst : NSTAGE;
  // escapes from the ring's x tiles (the escape warp then hands every slot back too), except for one token, where
  // reading x from global memory off the ring keeps the escape warp out of the slots' release (measured faster)
  const bool ering = M > 1;

  if (tid == 0) {
    // the weight copies first: they need only their barriers, not the previous kernel's output
    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, ering ? NW + 1 : NW); }
    mbar_init(tbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < pre; ++s) {
      mbar_expect_tx(full0 + 8 * s, XBY + WBY);
      if (s < P.prew) bulk_g2s(sbase + s * SST + XBY, wsrc + (size_t)s * wstride, WBY, full0 + 8 * s);
    }
    // this CTA's escape table, landing with the first stages
    mbar_expect_tx(tbar, P.pmax * 8);
    bulk_g2s(su32(etab), P.esc + (size_t)cta * P.pmax, P.pmax * 8, tbar);
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
  }
  if (warp == NW + 1) reinterpret_cast<uint32_t*>(gb + NSTAGE * SST + 16 * NSTAGE + 16)[lane] = 0u;
  for (int i = tid; i < TOKS * CP; i += blockDim.x) corr[i] = 0.f;
  __syncthreads();

  if (warp == NW) {
    // producer: x of the prefetched stages once the previous kernel is done, then the rest of the ring
    if (lane == 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int s = 0; s < pre; ++s) {
        if (s >= P.prew) bulk_g2s(sbase + s * SST + XBY, wsrc + (size_t)s * wstride, WBY, full0 + 8 * s);
        tma_3d(sbase + s * SST, &xmap, s * UPS, full0 + 8 * s);
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      for (int s = pre; s < nst; ++s) {
        const int slot = s % NSTAGE;
        mbar_wait(empty0 + 8 * slot, ((s / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, XBY + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)s * wstride, WBY, full0 + 8 * slot);
        tma_3d(s0, &xmap, s * UPS, full0 + 8 * slot);
      }
    }
    return;
  }

  if (warp == NW + 1) {
    // escapes: lane t owns token t; the table (k order, bulk-copied at the start) is walked stage by stage as each
    // lands, x read from the stage's tile in the ring, then the slot is handed back with the consumers'
    mbar_wait(tbar, 0);
    const int cnt = etab[0].x;
    if (!ering) {
      // one token: lane e takes escapes e, e + 32, ... with x from global memory once the previous kernel is done
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const __nv_bfloat16* __restrict__ xg = P.x;
      for (int p = 1 + lane; p <= cnt; p += 32) {
        const int2 e = etab[p];
        const float xf = __bfloat162float(__ldg(xg + (e.x & 0xFFFF)));
        atomicAdd(corr + (e.x >> 16), fmaf(xf, __uint_as_float((uint32_t)e.y & 0xFFFF0000u),
                                           -xf * __uint_as_float((uint32_t)e.y << 16)));
      }
      named_sync(1, (NW + 1) * 32);
      return;
    }
    constexpr int KST = UPS * 64;
    int pe = 1;
    for (int st = 0; st < nst; ++st) {
      const int slot = st % NSTAGE;
      mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
      const int kbeg = st * KST, kend = kbeg + KST;
      const uint32_t xs = sbase + slot * SST;
      for (; pe <= cnt; ++pe) {
        const int2 e = etab[pe];
        const int kk = e.x & 0xFFFF;
        if (kk >= kend) break;
        if (lane < M) {
          const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
          const uint32_t addr = xs + u * XU + lane * 128 + ((((kc >> 3) ^ ((u * M + lane) & 7))) << 4) + (kc & 7) * 2;
          unsigned short xv;
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xv) : "r"(addr));
          const float xf = __uint_as_float((uint32_t)xv << 16);
          float* c = corr + lane * CP + (e.x >> 16);
          *c = fmaf(xf, __uint_as_float((uint32_t)e.y & 0xFFFF0000u), fmaf(-xf, __uint_as_float((uint32_t)e.y << 16), *c));
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
    named_sync(1, (NW + 1) * 32);
    return;
  }

  // ---- consumers: warp (wr, wk) owns rows [(wr NT) 8, +NT 8) and units [wk UPW, +UPW) of every stage
  const int wr = warp / WSK, wk = warp - wr * WSK;
  const int g = lane >> 2, t4 = lane & 3, q = lane >> 3, chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = mt * 16 + (lane & 7) + 8 * (q & 1);
  float acc[2][MT][NT][4];   // two accumulator sets (even / odd k-steps): shorter MMA dependency chains
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
  const uint32_t base4 = P.base4;

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (uint32_t)((warp * UPW + uu) * NT) * TU;
      uint4 lw[NT];
      uint2 cw[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
      }
      uint32_t a[4][MT][4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t addr = trow[mt] < M ? xt + trow[mt] * 128 + ((((2 * j + chi) ^ ((ui * M + trow[mt]) & 7))) << 4) : zrow;
          ldsm_x4(addr, a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
        }
      if (uu == UPW - 1) {   // the stage is in registers: hand the slot back before decoding and multiplying
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      uint32_t b[NT][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) decode16(lw[nt], cw[nt], base4, b[nt]);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[j & 1][mt][nt], a[j][mt], b[nt][2 * j], b[nt][2 * j + 1]);
    }
  }

  // ---- epilogue: k-warps' partials [wk][token][row] in shared memory, then sums + corrections to BF16
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4, tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      *reinterpret_cast<float2*>(r0) = make_float2(acc[0][mt][nt][0] + acc[1][mt][nt][0], acc[0][mt][nt][1] + acc[1][mt][nt][1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(acc[0][mt][nt][2] + acc[1][mt][nt][2], acc[0][mt][nt][3] + acc[1][mt][nt][3]);
    }
  named_sync(1, (NW + 1) * 32);
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < M * R4; idx += NW * 32) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    const float* cr = corr + tt * CP + row;
    float v0 = cr[0], v1 = cr[1], v2 = cr[2], v3 = cr[3];
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
    }
    __nv_bfloat162 lo = __floats2bfloat162_rn(v0, v1), hi = __floats2bfloat162_rn(v2, v3);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(P.out + (size_t)tt * P.ldo + cta * R + row) = pk;
  }
  // a wider output (the unpooler's slice inside the full hidden row): the grid zero-fills columns [N, ldo)
  const int z8 = (P.ldo - P.N) >> 3;
  for (int idx = cta * (NW * 32) + tid; idx < M * z8; idx += gridDim.x * (NW * 32)) {
    const int tt = idx / z8, c8 = idx - tt * z8;
    *reinterpret_cast<uint4*>(P.out + (size_t)tt * P.ldo + P.N + 8 * c8) = make_uint4(0u, 0u, 0u, 0u);
  }
}

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

template <int MT, int NT, int NWR, int WSK, int UPW, int NSTAGE>
void skv_launch(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& esc, torch::Tensor& out,
                int N, int pmax, uint32_t base4, bool pdl, int prew) {
  constexpr int NW = NWR * WSK, R = NWR * NT * 8, UPS = WSK * UPW, WBY = NW * UPW * NT * TU, TOKS = 16 * MT;
  const int M = x.size(0), K = x.size(1);
  TORCH_CHECK(N % R == 0 && K % (UPS * 64) == 0, "skv: shape does not fit the config");
  const int XBY = UPS * M * 128, SST = (XBY + WBY + 1023) & ~1023;
  const int smem = 1024 + NSTAGE * SST + 16 * NSTAGE + 16 + 128 + TOKS * (R + 1) * 4 + WSK * TOKS * Pitch<R>::RP * 4 + pmax * 8;
  TORCH_CHECK(smem <= 227 * 1024, "skv: shared memory");
  CUtensorMap tmap;
  cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)M, (cuuint32_t)UPS};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = encode_fn()(&tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "skv: tensor map encode failed");
  SkvParams P;
  P.w = w.data_ptr<uint8_t>();
  P.esc = reinterpret_cast<const int2*>(esc.data_ptr<int>());
  P.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  P.M = M; P.N = N; P.K = K; P.nst = K / (UPS * 64); P.pmax = pmax; P.base4 = base4; P.ldo = (int)out.size(1);
  P.prew = prew < 0 ? NSTAGE : prew;
  P.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto kern = skv_kernel<MT, NT, NWR, WSK, UPW, NSTAGE>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / R);
  cfg.blockDim = dim3((NW + 2) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  // pdl off for the first kernel of a forked stream: a programmatic edge from the other branch hangs graph replays
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmap, P));
}

}  // namespace skvk

torch::Tensor skv(torch::Tensor x, torch::Tensor w, torch::Tensor esc, int64_t N, int64_t pmax, int64_t base4, int64_t cfg,
                  int64_t pdl, int64_t out_cols, int64_t prew) {
  const int M = x.size(0);
  TORCH_CHECK(M >= 1 && M <= 32 && x.is_contiguous(), "skv: 1..32 contiguous tokens");
  TORCH_CHECK(out_cols >= N && (out_cols - N) % 8 == 0, "skv: out_cols");
  auto out = torch::empty({M, out_cols}, x.options());
  const bool two = M > 16;
  switch (cfg) {
@@DISPATCH@@
    default: TORCH_CHECK(false, "skv: unknown config");
  }
  return out;
}
"""


def skv_dispatch(cfgs):
    lines = []
    for i, (nt, nwr, wsk, upw, ns) in enumerate(cfgs):
        args = f"{nt}, {nwr}, {wsk}, {upw}, {ns}"
        lines.append(f"    case {i}: if (two) skvk::skv_launch<2, {args}>(x, w, esc, out, N, pmax, base4, pdl, prew); "
                     f"else skvk::skv_launch<1, {args}>(x, w, esc, out, N, pmax, base4, pdl, prew); break;")
    return "\n".join(lines)


def skv_pack(w, cfg):
    """W [N, K] bf16 -> (stage-major stream uint8, escape table int32 [G, pmax, 2], pmax, base4)."""
    nt_, nwr, wsk, upw, _ = cfg
    N, K = w.shape
    R, UPS = nwr * nt_ * 8, wsk * upw
    assert N % R == 0 and K % (UPS * 64) == 0, (N, K, cfg)
    dev = w.device
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    sgn, low, hi7 = bits >> 15, bits & 0xFF, (bits >> 8) & 0x7F
    hist = torch.bincount(hi7.flatten(), minlength=128)
    base = int(hist.unfold(0, 8, 1).sum(1).argmax())
    o = hi7 - base
    esc = (o < 0) | (o > 7)
    o = torch.where(esc, torch.zeros_like(o), o)
    code = (sgn << 3) | o
    dec = (sgn << 15) | ((base + o) << 8) | low

    def tiles(t):   # [N, K] -> [N/8, K/64, 32 lanes, 4 k-steps, 4 values]: k = 64u + 16j + 8h + 2t + p, value 2h + p
        return t.view(N // 8, 8, K // 64, 4, 2, 4, 2).permute(0, 2, 1, 5, 3, 4, 6).reshape(N // 8, K // 64, 32, 4, 4)

    T, U = N // 8, K // 64
    lo = tiles(low).to(torch.uint8).reshape(T, U, 512)
    cc = tiles(code)
    codes = torch.stack([cc[..., 0, :] | (cc[..., 1, :] << 4), cc[..., 2, :] | (cc[..., 3, :] << 4)], dim=3)
    tub = torch.cat([lo, codes.to(torch.uint8).reshape(T, U, 256)], dim=-1)          # [T, U, 768]
    G, NST = N // R, U // UPS
    ar = lambda v, at: torch.arange(v, device=dev).view([v if i == at else 1 for i in range(6)])
    st, c, wr, wk, uu, nt = (ar(NST, 0), ar(G, 1), ar(nwr, 2), ar(wsk, 3), ar(upw, 4), ar(nt_, 5))
    tile = c * (R // 8) + wr * nt_ + nt
    unit = st * UPS + wk * upw + uu
    stream = tub[tile, unit].contiguous().view(-1)
    n_, k_ = esc.nonzero(as_tuple=True)
    cta = n_ // R
    order = torch.argsort(cta * K + k_)
    n_, k_, cta = n_[order], k_[order], cta[order]
    counts = torch.bincount(cta, minlength=G)
    pmax = (int(counts.max()) + 2) // 2 * 2 if n_.numel() else 2   # header + entries, even (16-byte table rows)
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(n_.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(G, pmax, 2, dtype=torch.int64, device=dev)
    tab[:, 0, 0] = counts
    tab[cta, pos, 0] = ((n_ - cta * R) << 16) | k_
    tab[cta, pos, 1] = (bits[n_, k_] << 16) | dec[n_, k_]
    tab = torch.where(tab >= 1 << 31, tab - (1 << 32), tab).to(torch.int32).contiguous()
    return stream, tab, pmax, base * 0x01010101, int(n_.numel())


# skv configs (NT, NWR, WSK, UPW, NSTAGE): R = NWR NT 8 rows per CTA, WSK x UPW 64-k units per stage. Measured on
# H100 (graph replays, cold L2), m = 1 / 8 / 16 / 32, us: qkv 10.3 / 11.9 / 11.7 / 12.6 (cuBLAS 15.2-16.2), pooler
# 17.3 / 18.3 / 18.5 / 19.0 (24.6-25.1), o 5.3 / 6.2 / 6.2 / 6.3 (6.2-6.8), unpooler slice 3.5 / 4.3 (6.0 / 7.0),
# unpooler 18.1 / 19.1 at 16 / 32 (22.4 / 22.9).
SKV_CONFIGS = [
    (3, 1, 4, 2, 3),   # qkv_gate: 24 rows, 96 CTAs
    (2, 2, 2, 1, 4),   # o: 32 rows, 256 CTAs
    (2, 1, 4, 2, 3),   # pooler up to 8 tokens: 16 rows, 256 CTAs
    (4, 1, 4, 1, 4),   # pooler 9-32 tokens: 32 rows, 128 CTAs
    (2, 2, 2, 2, 3),   # unpooler 9-32 tokens: 32 rows, 256 CTAs
    (1, 1, 4, 2, 3),   # unpooler slice (up to 8 tokens): 8 rows, 128 CTAs
]
# (matrix, token class) -> config index; token class 8 covers 1-8 tokens, 32 covers 9-32
SKV_ROUTES = {("qkv_gate", 8): 0, ("qkv_gate", 32): 0, ("o", 8): 1, ("o", 32): 1, ("pooler", 8): 2,
              ("pooler", 32): 3, ("unpooler", 32): 4, ("unpooler_slice", 8): 5}

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline(name="okc_proj_gemv_v7", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC + SKV_SRC.replace(
                               "@@DISPATCH@@", skv_dispatch(SKV_CONFIGS)),
                           functions=["max_clusters", "gemv", "gemv_trace", "skv"], verbose=False,
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _EXT


# The FP32 router (as BF16 hi + lo rows) on the cluster split-k kernel, per token class (1, up to 8, 16, 32 tokens)
# with its cluster size (k split); x is re-read from L2 once per cluster, so more tokens want larger clusters.
# The four BF16 projections run on skv up to 32 tokens, everything else on cuBLAS.
SPLITS = {
    "router": {1: 1, 8: 4, 16: 8, 32: 8},
}
STAGE_TARGET = 40 << 10


def _window_shift(v: torch.Tensor) -> int:
    """Power-of-two shift that moves the 16 most populated exponents (even start) onto [112, 127]."""
    e = ((v.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF) >> 7) & 0xFF
    c = torch.cumsum(torch.bincount(e.flatten(), minlength=256), 0).tolist()
    best = max(range(0, 241, 2), key=lambda s: c[s + 15] - (c[s - 1] if s else 0))
    return 112 - best


def _compress(v: torch.Tensor, shift: torch.Tensor):
    """v [rows, k] bf16, shift [rows] int. Returns low bytes, signs, exponent codes (int64), escape mask and
    the FP32 correction (scaled true value minus the in-window stand-in) at escapes."""
    bits = v.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    sgn = bits >> 15
    mant = bits & 0x7F
    est = ((bits >> 7) & 0xFF) + shift[:, None]
    esc = (est < 112) | (est > 127)
    est = torch.where(esc, torch.full_like(est, 112), est)
    lob = ((est & 1) << 7) | mant
    c3 = (est >> 1) - 56
    main_bits = (sgn << 15) | (est << 7) | mant
    main = (main_bits - ((main_bits & 0x8000) << 1)).to(torch.int16).view(torch.bfloat16).double()
    true = v.double() * torch.exp2(shift.double())[:, None]
    delta = torch.where(esc, true - main, torch.zeros_like(main)).float()
    return lob, sgn, c3, esc, delta


# value v of a record -> start bit of its byte window in the nibble word (sign at +7, exponent code at +0..2)
WINDOW = (0, 8, 16, 24, 4, 12, 20, 28)


def _pack_block(lob, sgn, c3, r0, r1, k0, kp):
    """One CTA's rows [r0, r1) x columns [k0, k0 + kp), pair-major: per 64 columns, per 8-row tile, per lane
    the six words (low bytes 0-3, low bytes 4-7, nibbles) of its two records; a partial tile keeps 4v lanes."""
    R = r1 - r0
    T8 = -(-R // 8)
    nq = kp // 128

    def arrange(t):
        b = torch.zeros((8 * T8, kp), dtype=torch.int64, device=t.device)
        b[:R] = t[r0:r1, k0:k0 + kp]
        # column = 128 Q + 32 p + 8 vh + 2 t + vl; value index within a record = 2 vh + vl
        return b.view(T8, 8, nq, 4, 4, 4, 2).permute(2, 0, 1, 5, 3, 4, 6).reshape(nq, T8, 32, 4, 8)

    lo, sg, cc = arrange(lob), arrange(sgn), arrange(c3)
    sh8 = torch.arange(4, device=lob.device) * 8
    wa = (lo[..., :4] << sh8).sum(-1)
    wb = (lo[..., 4:] << sh8).sum(-1)
    wc = torch.zeros_like(wa)
    for v, w0 in enumerate(WINDOW):
        wc |= (cc[..., v] << w0) | (sg[..., v] << ((w0 + 7) % 32))
    words = torch.stack([wa, wb, wc], dim=-1)                          # [nq, T8, 32, 4 records, 3]
    words = words.view(nq, T8, 32, 2, 2, 3).permute(0, 3, 1, 2, 4, 5)  # [nq, 2 pairs, T8, 32, 2, 3]
    words = words.reshape(2 * nq, T8, 32, 6)
    words = torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32)
    v_last = R - 8 * (T8 - 1)
    full = words[:, :T8 - 1].reshape(2 * nq, -1)
    part = words[:, T8 - 1:, :4 * v_last].reshape(2 * nq, -1)
    return torch.cat([full, part], 1).reshape(-1).view(torch.uint8)


def _pack(comp, nrows, k, S, G, router):
    """Packed weights (CTA order) and the corrections table: per CTA a fixed-size int32 row of row offsets
    [R + 1] (corrections sorted by row) followed by (column in the CTA's k range, delta bits) pairs."""
    lob, sgn, c3, esc, delta = comp
    kp = k // S
    blocks, tables = [], []
    for g in range(G):
        if router:
            r0, r1 = 2 * (nrows // 2 * g // G), 2 * (nrows // 2 * (g + 1) // G)
        else:
            r0, r1 = nrows * g // G, nrows * (g + 1) // G
        for s in range(S):
            k0 = s * kp
            blocks.append(_pack_block(lob, sgn, c3, r0, r1, k0, kp))
            e = esc[r0:r1, k0:k0 + kp].nonzero()                     # row-major order: sorted by row
            d = delta[r0 + e[:, 0], k0 + e[:, 1]]
            rowptr = torch.zeros(r1 - r0 + 1, dtype=torch.int64, device=lob.device)
            rowptr[1:] = torch.bincount(e[:, 0], minlength=r1 - r0).cumsum(0)
            pairs = torch.stack([e[:, 1].to(torch.int32), d.view(torch.int32)], 1).reshape(-1)
            tables.append(torch.cat([rowptr.to(torch.int32), pairs]))
    w = torch.cat(blocks)
    width = -(-max(t.numel() for t in tables) // 4) * 4                # 16-byte rows for the bulk copy
    corr = torch.zeros((len(tables), width), dtype=torch.int32, device=lob.device)
    for i, t in enumerate(tables):
        corr[i, :t.numel()] = t
    return w, corr


def _pick_kc(rmax, kp):
    """Stage width: the largest power-of-two multiple of 128 columns dividing kp with a stage of at most
    STAGE_TARGET bytes of weights."""
    kc = 128
    while kp % (2 * kc) == 0 and rmax * 2 * kc * 3 // 2 <= STAGE_TARGET:
        kc *= 2
    return kc


def prepare(weights: Weights, splits=None):
    """splits: per weight, cluster size by token class (default SPLITS, this problem's measured choice)."""
    ext = _ext()
    state = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # router above 32 tokens: hi | lo as 512 output columns of one GEMM (more output tiles than two N = 256
    # GEMMs, which leave most SMs idle), then the halves summed
    state["router_cat_t"] = torch.cat([hi, lo], 0).t().contiguous()
    clusters = {S: ext.max_clusters(S) for S in (1, 2, 4, 8)}
    plans = {}
    for name, by_m in (SPLITS if splits is None else splits).items():
        if name == "router":
            v = torch.stack([hi, lo], 1).reshape(-1, hi.shape[1])
            sh_hi, sh_lo = _window_shift(hi), _window_shift(lo)
            shift = torch.tensor([sh_hi, sh_lo], device=v.device).repeat(hi.shape[0])
            scales = (2.0 ** -sh_hi, 2.0 ** -sh_lo)
        else:
            v = state["unpooler"][:1024] if name == "unpooler_slice" else state[name]
            sh = _window_shift(v)
            shift = torch.full((v.shape[0],), sh, device=v.device)
            scales = (2.0 ** -sh, 2.0 ** -sh)
        nrows, k = v.shape
        comp = _compress(v, shift)
        packed = {}
        plans[name] = {}
        for mc, S in by_m.items():
            G = clusters[S]
            if S not in packed:
                packed[S] = _pack(comp, nrows, k, S, G, name == "router")
            w, corr = packed[S]
            rmax = 2 * -(-(nrows // 2) // G) if name == "router" else -(-nrows // G)
            kc = _pick_kc(rmax, k // S)
            plans[name][mc] = (w, corr, nrows, S, G, kc, int(name == "router"), scales[0], scales[1])
        del comp
    state["plans"] = plans
    # skv: one packing per (matrix, config)
    state["skv"] = {}
    packs = {}
    for (key, cls), ci in SKV_ROUTES.items():
        if (key, ci) not in packs:
            v = state["unpooler"][:1024].contiguous() if key == "unpooler_slice" else state[key]
            stream, tab, pmax, base4, _ = skv_pack(v, SKV_CONFIGS[ci])
            packs[(key, ci)] = (stream, tab, v.shape[0], pmax, base4, ci)
        state["skv"][(key, cls)] = packs[(key, ci)]
    torch.cuda.synchronize()
    return state


_SKV_OFF = set(filter(None, os.environ.get("OKC_SKV_OFF", "").split(",")))   # (debug: layers kept off skv)
# weight stages each skv CTA copies before its dependency wait (the rest of its first ring after it): early copies
# compete for HBM with the latency-bound kernel before; 1 measured best in the layer (1.734x all, 1.740x 2, 1.741x 1,
# 1.732x 0); -1 copies the whole ring early
_SKV_PREW = int(os.environ.get("OKC_SKV_PREW", "1"))


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    x, layer, n = data["x"], cfg["layer"], cfg["n"]
    m = x.shape[0]
    if m <= 32 and layer not in _SKV_OFF:
        key = "unpooler_slice" if layer == "unpooler" and n == 1024 else layer
        sk = state["skv"].get((key, 8 if m <= 8 else 32))
        if sk is not None:
            return _ext().skv(x, *sk, int(cfg.get("pdl", True)), int(cfg.get("out_cols", n)),
                              int(cfg.get("prew", _SKV_PREW)))
        mc = 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32
        plan = state["plans"].get(key, {}).get(mc)
        if plan is not None:
            return _ext().gemv(x, *plan, int(cfg.get("pdl", True)))
    if layer == "router":
        y = torch.mm(x, state["router_cat_t"], out_dtype=torch.float32)
        return y[:, :256] + y[:, 256:]
    return x @ state[layer][:n].t()
