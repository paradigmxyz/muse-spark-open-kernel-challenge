"""Small-M BF16 GEMMs (out = x @ W.T, 1 <= T <= 16 tokens) for Muse Spark's dense projections on Hopper (sm_90).

Weights stream from HBM straight into registers as mma.m16n8k16 A fragments (ld.global.nc.L1::no_allocate), tokens
sit on the MMA N side (swap-AB), FP32 accumulation, RNE to BF16. K is split across the warps of a CTA (reduced in
shared memory) and, for some shapes, across a thread-block cluster (partials pushed with st.async to the CTA that
owns the rows, summed there in a fixed order: deterministic, no workspace, one launch). The loaded row-major weight
is read in place (no repack): lane (g, t) loads W[row g][32 kt + 8 t .. +8] and W[row g + 8][same] (two 16 B loads)
and assembles the A fragments of two k steps from them.

Opt-in per layer: the Muse Spark and DFlash models set ``muse_skinny_gemm`` on their own linear layers (checked in
UnquantizedLinearMethod.apply), and Muse Spark calls skinny_linear directly for its pooler / unpooler (row slices
of the weight carry no attributes). Configs are tuned per (N, K) at the TP8 per-rank shapes in CFG; any other shape,
GPU or T, and batch-invariant mode, return None and the caller's GEMM runs. Kill switches:
SGLANG_MUSE_SKINNY_DENSE=0 (all), SGLANG_MUSE_SKINNY_DRAFTER=0 (drafter shapes only). Compiled with NVRTC on first
use outside graph capture, each config self-checked against an FP32 reference; any failure keeps cuBLAS.
"""

import logging
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# (N, K) -> [(max_m, nt, rb, wr, wk, ks, p, minb, xsplit)], the first entry with T <= max_m serves. nt: 8-token MMA
# tiles (max_m <= 8 nt); rb x wr: 16-row blocks per warp x row warps; wk / ks: K split over warps / cluster CTAs;
# p: k steps per load batch; minb: __launch_bounds__ min blocks; xsplit > 0: x staged in smem in that many cp.async
# groups. Every entry was measured on H200 against cuBLAS at its shape and T range; T ranges without an entry stay on
# cuBLAS. The lead shrinks as T grows (T 1 -> 16: qkv 1.17x -> 1.05x, o_proj 1.10x -> 0.99x, replicated pooler
# 1.16x -> 1.09x); nt = 4 (T 17-32) configs lost inside the layer (qkv +1.0-1.3 us, best o_proj 0.89x cuBLAS).
CFG = {
    (2304, 8192): [(4, 1, 1, 1, 8, 1, 4, 1, 0), (8, 1, 1, 4, 1, 8, 4, 2, 0), (16, 2, 1, 4, 1, 8, 4, 3, 0)],  # qkv_gate
    (8192, 1024): [(8, 1, 1, 1, 8, 1, 4, 2, 0)],  # o_proj; T 9-16: 0.99x cuBLAS, left to cuBLAS
    (4096, 8192): [(8, 1, 1, 1, 8, 1, 4, 2, 0), (16, 2, 2, 1, 8, 1, 4, 1, 0)],  # replicated pooler
    (512, 8192): [(8, 1, 1, 1, 8, 8, 4, 1, 0), (16, 2, 1, 1, 8, 8, 4, 1, 0)],  # pooler TP8 row slice
    (1024, 4096): [(8, 1, 1, 1, 8, 2, 4, 2, 0), (16, 2, 1, 1, 8, 2, 4, 2, 0)],  # unpooler TP8 row slice
}
# DFlash drafter of Muse Spark, TP8 per rank.
DRAFTER_CFG = {
    (7168, 8192): [(8, 1, 1, 1, 8, 1, 4, 2, 0)],  # MLP gate_up, 1.025x cuBLAS; T 9-16: 0.98x, left to cuBLAS
    (1280, 8192): [(8, 1, 1, 1, 8, 2, 4, 2, 0), (16, 2, 1, 2, 4, 4, 4, 2, 0)],  # qkv, 1.18x / 1.17x cuBLAS
}  # MLP down (8192, 3584): no config beats cuBLAS (1.000x at T <= 8, 0.988x at T 9-16)
if envs.SGLANG_MUSE_SKINNY_DRAFTER.get():
    CFG.update(DRAFTER_CFG)
MAX_M = max(c[0] for cfgs in CFG.values() for c in cfgs)  # largest T any config serves
# PDL (nt == 1 configs, one 8-token MMA tile): launched with programmatic stream serialization; x is read only after
# griddepcontrol.wait, and dependents may launch right after it (they wait for this grid before reading out).
# Measured on H200 at T = 8: -6.3 us per attention layer, bitwise equal. nt > 1 configs keep plain launches
# (a PDL nt = 4 qkv config measured 3.4-5.6 us slower per layer: its CTAs hold SMs while they wait).
PDL = envs.SGLANG_MUSE_SPARK_SMALL_BATCH_PDL.get()
_PRE_PDL = '  asm volatile("griddepcontrol.wait;" ::: "memory");\n  asm volatile("griddepcontrol.launch_dependents;");\n'


def _pdl(c) -> bool:
    return PDL and c[1] == 1


_SRC = r"""
// header-free (NVRTC): raw PTX for cluster barrier / DSMEM, manual RNE bf16 store

constexpr int NT = %(NT)d, RB = %(RB)d, WR = %(WR)d, WK = %(WK)d, KS = %(KS)d, SPW = %(SPW)d, P = %(P)d;
constexpr int KT = %(KT)d;
constexpr int NWARP = WR * WK, R = WR * RB * 16, MP = NT * 8, NCH = SPW / P, RS = R / KS;
constexpr bool XSMEM = %(XSMEM)d;
constexpr int EPI = KS > 1 ? (WK == 1 ? 3 : 4) : 0;  // split-K epilogue: 3 = per-warp push, 4 = CTA-reduced push
constexpr int XSPLIT = %(XSPLIT)d;          // x chunk arrives in XSPLIT cp.async groups; compute starts after the first
constexpr int KC = KT * 32 / KS;           // k per CTA
constexpr int XSTR = KC / 8 + 4;           // smem row stride in uint4 (+64 B pad: conflict-free 16 B lane reads)
constexpr int SRP = RB * 16 + 4;           // EPI 3 staging row stride (floats): conflict-free fragment stores
constexpr int EVEC = (RS %% 4 == 0) ? 4 : ((RS %% 2 == 0) ? 2 : 1);
constexpr int STG_OFF = XSMEM ? MP * XSTR * 16 : 0;
constexpr int RCV_OFF = STG_OFF + NWARP * MP * SRP * 4;
constexpr int BAR_OFF = RCV_OFF + KS * WK * MP * RS * 4;
constexpr int RCV4_OFF = STG_OFF + WK * MP * (R + 4) * 4;   // EPI 4: red[WK][MP][R+4] then receive slots [KS][MP][RS]
constexpr int BAR4_OFF = RCV4_OFF + KS * MP * RS * 4;
constexpr int RBAR = EPI == 4 ? BAR4_OFF : BAR_OFF;
constexpr int RBYTES = EPI == 4 ? KS * RS * 4 : KS * WK * RS * 4;  // per valid token
static_assert(SPW %% P == 0, "SPW mod P");
static_assert(R %% KS == 0, "R mod KS");

__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%%0,%%1,%%2,%%3}, [%%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

__device__ __forceinline__ void mma16816(float* c, const uint4& a, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ld_x(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%%0,%%1,%%2,%%3}, [%%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

__device__ __forceinline__ void cp_async16(unsigned dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%%0], [%%1], 16, %%2;" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0));
}

__device__ __forceinline__ uint4 lds128(unsigned a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%%0,%%1,%%2,%%3}, [%%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
  unsigned r;
  asm("{ .reg .u64 a; cvta.to.shared.u64 a, %%1; cvt.u32.u64 %%0, a; }" : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ void mbar_init(unsigned bar, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%%0], %%1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect(unsigned bar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%%0], %%1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ unsigned mbar_try(unsigned bar, unsigned parity) {
  unsigned ok;
  asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%%1], %%2;\n\tselp.u32 %%0, 1, 0, p;\n\t}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %%0, %%%%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void mbar_wait(unsigned bar, unsigned parity) {
  if (mbar_try(bar, parity)) return;
  const unsigned long long t0 = gtimer();
  while (!mbar_try(bar, parity))
    if (gtimer() - t0 > 2000000000ull) asm volatile("trap;");  // a lost transfer must fail loudly, never hang
}
__device__ __forceinline__ unsigned mapa(unsigned addr, unsigned rank) {
  unsigned r;
  asm volatile("mapa.shared::cluster.u32 %%0, %%1, %%2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async4(unsigned addr, float4 v, unsigned bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%%0], {%%1, %%2, %%3, %%4}, [%%5];"
               :: "r"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_async2(unsigned addr, float2 v, unsigned bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%%0], {%%1, %%2}, [%%3];"
               :: "r"(addr), "f"(v.x), "f"(v.y), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_async1(unsigned addr, float v, unsigned bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%%0], %%1, [%%2];"
               :: "r"(addr), "f"(v), "r"(bar) : "memory");
}
__device__ __forceinline__ unsigned short f2bf(float f) {
  unsigned u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (unsigned short)(u >> 16);
}

// w: the row-major [N, K] BF16 weight as loaded (read in place); x: [M, K] BF16 row-major; out: [M, N] BF16.
extern "C" __global__ void %(CLUSTER)s __launch_bounds__(NWARP * 32, %(MINB)d)
%(NAME)s(const uint4* __restrict__ w, const unsigned short* __restrict__ x, unsigned short* __restrict__ out, int M, int N) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int wr = warp %% WR, wk = warp / WR;
  const int g = lane >> 2, t = lane & 3;
  const int ks = blockIdx.x, rg = blockIdx.y;
  constexpr int K = KT * 32;
  const int rb0 = (rg * WR + wr) * RB;
  const int kt0 = (ks * WK + wk) * SPW;

  float acc[RB][NT][4];
#pragma unroll
  for (int i = 0; i < RB; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;

  const uint4* xp[NT];
  bool xok[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    const int tok = n * 8 + g;
    xok[n] = tok < M;
    xp[n] = reinterpret_cast<const uint4*>(x + (size_t)(xok[n] ? tok : 0) * K) + kt0 * 4 + t;
  }
  // rows g and g + 8 of 16-row block rb, k = 32 kt0 + 8 t: 16 B per row per 32-k step (uint4 = 8 bf16, K / 8 per row)
  const uint4* wb[RB];
#pragma unroll
  for (int i = 0; i < RB; ++i) wb[i] = w + ((size_t)(rb0 + i) * 16 + g) * (K / 8) + kt0 * 4 + t;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* red = reinterpret_cast<float*>(smem_raw + (XSMEM ? MP * XSTR * 16 : 0));
  const unsigned xs_base = smem_addr(smem_raw);
#if %(KS)d > 1
  if (EPI >= 3) {
    if (threadIdx.x == 0) {
      mbar_init(xs_base + RBAR, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect(xs_base + RBAR, RBYTES * (M < MP ? M : MP));
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  }
#endif
  uint4 wa[2][P][RB][2];
  uint4 xa[2][P][NT];
  const uint4 z = make_uint4(0, 0, 0, 0);

  // A fragments of k steps j = 0, 1 (k = 32 kt + 8 t + 4 j .. +4): {W[g][c:c+2], W[g+8][c:c+2], W[g][c+2:c+4],
  // W[g+8][c+2:c+4]}, the mma.m16n8k16 A fragment layout.
#define LOAD_CHUNK(c, b)                                                        \
  _Pragma("unroll") for (int s = 0; s < P; ++s) {                                \
    const int kr = (c) * P + s;                                                  \
    _Pragma("unroll") for (int i = 0; i < RB; ++i) {                             \
      const uint4 r0 = ld_stream(wb[i] + kr * 4);                                \
      const uint4 r1 = ld_stream(wb[i] + kr * 4 + K);                            \
      wa[b][s][i][0] = make_uint4(r0.x, r1.x, r0.y, r1.y);                       \
      wa[b][s][i][1] = make_uint4(r0.z, r1.z, r0.w, r1.w);                       \
    }                                                                            \
    if (!XSMEM) {                                                                \
      _Pragma("unroll") for (int n = 0; n < NT; ++n)                             \
        xa[b][s][n] = xok[n] ? ld_x(xp[n] + kr * 4) : z;                        \
    }                                                                            \
  }

%(PRE)s  LOAD_CHUNK(0, 0)
  constexpr int XPART = (KC / 8) / XSPLIT;  // uint4 columns per x part
  static_assert(!XSMEM || XSPLIT == 1 || (WK == 1 && ((KC / 32) / XSPLIT) %% P == 0), "XSPLIT layout");
  if (XSMEM) {  // x[0:MP, ks*KC : ks*KC+KC] -> smem rows (zero-filled past M), once per CTA
    const int ktc = ks * (KC / 32);
#pragma unroll
    for (int part = 0; part < XSPLIT; ++part) {
      for (int i = threadIdx.x; i < MP * XPART; i += NWARP * 32) {
        const int tok = i / XPART, c = part * XPART + i %% XPART;
        const bool ok = tok < M;
        cp_async16(xs_base + (tok * XSTR + c) * 16, x + (size_t)(ok ? tok : 0) * K + ktc * 32 + c * 8, ok);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    const int cur = c & 1;
    if (XSMEM && (c * P) %% ((KC / 32) / XSPLIT) == 0) {  // first chunk of x part q: wait for its cp.async group
      const int q = (c * P) / ((KC / 32) / XSPLIT);
      if (XSPLIT - 1 - q >= 3) asm volatile("cp.async.wait_group 3;" ::: "memory");
      else if (XSPLIT - 1 - q == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
      else if (XSPLIT - 1 - q == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
      else asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    }
    if (c + 1 < NCH) { LOAD_CHUNK(c + 1, cur ^ 1) }
#pragma unroll
    for (int s = 0; s < P; ++s) {
      if (XSMEM) {  // B fragment: token n*8+g, k = 32*(super-tile) + 8t .. +8 within the CTA chunk
#pragma unroll
        for (int n = 0; n < NT; ++n)
          xa[cur][s][n] = lds128(xs_base + ((n * 8 + g) * XSTR + ((wk * SPW + c * P + s) * 4 + t)) * 16);
      }
#pragma unroll
      for (int i = 0; i < RB; ++i)
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          mma16816(acc[i][n], wa[cur][s][i][0], xa[cur][s][n].x, xa[cur][s][n].y);
          mma16816(acc[i][n], wa[cur][s][i][1], xa[cur][s][n].z, xa[cur][s][n].w);
        }
    }
  }

#if %(KS)d > 1
  if (EPI == 4) {  // sum the WK k-slices locally, then push one slice per rank
    const int mv = M < MP ? M : MP;
    constexpr int RP4 = R + 4;
    float* red4 = reinterpret_cast<float*>(smem_raw + STG_OFF);
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const int row = (wr * RB + i) * 16 + g, tok = n * 8 + 2 * t;
        float* r0 = red4 + (wk * MP + tok) * RP4 + row;
        r0[0] = acc[i][n][0];
        r0[RP4] = acc[i][n][1];
        r0[8] = acc[i][n][2];
        r0[RP4 + 8] = acc[i][n][3];
      }
    __syncthreads();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every rank's receive barrier is live
    constexpr int GPR = R / EVEC;
    for (int idx = threadIdx.x; idx < GPR * mv; idx += NWARP * 32) {
      const int tok = idx / GPR, rr = (idx %% GPR) * EVEC;
      float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < WK; ++w) {
        const float* p = red4 + (w * MP + tok) * RP4 + rr;
        if (EVEC == 4) { const float4 v = *reinterpret_cast<const float4*>(p); a[0] += v.x; a[1] += v.y; a[2] += v.z; a[3] += v.w; }
        else if (EVEC == 2) { const float2 v = *reinterpret_cast<const float2*>(p); a[0] += v.x; a[1] += v.y; }
        else a[0] += p[0];
      }
      const unsigned owner = rr / RS;
      const unsigned dst = mapa(xs_base + RCV4_OFF + ((ks * MP + tok) * RS + rr %% RS) * 4, owner);
      const unsigned bar = mapa(xs_base + BAR4_OFF, owner);
      if (EVEC == 4) st_async4(dst, make_float4(a[0], a[1], a[2], a[3]), bar);
      else if (EVEC == 2) st_async2(dst, make_float2(a[0], a[1]), bar);
      else st_async1(dst, a[0], bar);
    }
    mbar_wait(xs_base + BAR4_OFF, 0);
    const float* rcv = reinterpret_cast<const float*>(smem_raw + RCV4_OFF);
    constexpr int RQ4 = RS / EVEC;
    for (int idx = threadIdx.x; idx < RQ4 * mv; idx += NWARP * 32) {
      const int tok = idx / RQ4, r4 = (idx %% RQ4) * EVEC;
      float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int q = 0; q < KS; ++q) {  // fixed order: deterministic
        const float* p = rcv + (q * MP + tok) * RS + r4;
        if (EVEC == 4) { const float4 v = *reinterpret_cast<const float4*>(p); a[0] += v.x; a[1] += v.y; a[2] += v.z; a[3] += v.w; }
        else if (EVEC == 2) { const float2 v = *reinterpret_cast<const float2*>(p); a[0] += v.x; a[1] += v.y; }
        else a[0] += p[0];
      }
      unsigned short* ob = out + (size_t)tok * N + rg * R + ks * RS + r4;
      if (EVEC == 4) *reinterpret_cast<uint2*>(ob) = make_uint2(f2bf(a[0]) | ((unsigned)f2bf(a[1]) << 16),
                                                           f2bf(a[2]) | ((unsigned)f2bf(a[3]) << 16));
      else if (EVEC == 2) *reinterpret_cast<unsigned*>(ob) = f2bf(a[0]) | ((unsigned)f2bf(a[1]) << 16);
      else ob[0] = f2bf(a[0]);
    }
    return;
  }
  if (EPI == 3) {
    const int mv = M < MP ? M : MP;
    float* stg = reinterpret_cast<float*>(smem_raw + STG_OFF) + warp * (MP * SRP);  // this warp's [MP][SRP]
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        float* r0 = stg + (n * 8 + 2 * t) * SRP + i * 16 + g;
        r0[0] = acc[i][n][0];
        r0[SRP] = acc[i][n][1];
        r0[8] = acc[i][n][2];
        r0[SRP + 8] = acc[i][n][3];
      }
    __syncwarp();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every rank's receive barrier is live
    constexpr int GPT = RB * 16 / EVEC;  // EVEC-row groups per token in this warp
    const int slot = ks * WK + wk;
    for (int idx = lane; idx < GPT * mv; idx += 32) {
      const int tok = idx / GPT, rl = (idx %% GPT) * EVEC;
      const int rr = wr * RB * 16 + rl;  // row within the CTA tile
      const unsigned owner = rr / RS;
      const unsigned dst = mapa(xs_base + RCV_OFF + ((slot * MP + tok) * RS + rr %% RS) * 4, owner);
      const unsigned bar = mapa(xs_base + BAR_OFF, owner);
      const float* src = stg + tok * SRP + rl;
      if (EVEC == 4) st_async4(dst, *reinterpret_cast<const float4*>(src), bar);
      else if (EVEC == 2) st_async2(dst, *reinterpret_cast<const float2*>(src), bar);
      else st_async1(dst, src[0], bar);
    }
    mbar_wait(xs_base + BAR_OFF, 0);  // all KS*WK slices of my rows have landed
    const float* rcv = reinterpret_cast<const float*>(smem_raw + RCV_OFF);
    constexpr int RQ3 = RS / EVEC;
    for (int idx = threadIdx.x; idx < RQ3 * mv; idx += NWARP * 32) {
      const int tok = idx / RQ3, r4 = (idx %% RQ3) * EVEC;
      float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int q = 0; q < KS * WK; ++q) {  // fixed order: deterministic
        const float* p = rcv + (q * MP + tok) * RS + r4;
        if (EVEC == 4) { const float4 v = *reinterpret_cast<const float4*>(p); a[0] += v.x; a[1] += v.y; a[2] += v.z; a[3] += v.w; }
        else if (EVEC == 2) { const float2 v = *reinterpret_cast<const float2*>(p); a[0] += v.x; a[1] += v.y; }
        else a[0] += p[0];
      }
      unsigned short* ob = out + (size_t)tok * N + rg * R + ks * RS + r4;
      if (EVEC == 4) *reinterpret_cast<uint2*>(ob) = make_uint2(f2bf(a[0]) | ((unsigned)f2bf(a[1]) << 16),
                                                           f2bf(a[2]) | ((unsigned)f2bf(a[3]) << 16));
      else if (EVEC == 2) *reinterpret_cast<unsigned*>(ob) = f2bf(a[0]) | ((unsigned)f2bf(a[1]) << 16);
      else ob[0] = f2bf(a[0]);
    }
    return;
  }
#endif
  // partials: red[WK][MP][RP] (row contiguous, +4 pad: conflict-free fragment stores, 16 B aligned rows)
  constexpr int RP = R + 4;
#pragma unroll
  for (int i = 0; i < RB; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int row = (wr * RB + i) * 16 + g, tok = n * 8 + 2 * t;
      float* r0 = red + (wk * MP + tok) * RP + row;
      r0[0] = acc[i][n][0];
      r0[RP] = acc[i][n][1];
      r0[8] = acc[i][n][2];
      r0[RP + 8] = acc[i][n][3];
    }
  const int mv = M < MP ? M : MP;
  if (WK > 1) {  // sum the WK k-slices locally first
    __syncthreads();
    for (int i = threadIdx.x; i < mv * (R / 4); i += NWARP * 32) {
      float* d = red + (i / (R / 4)) * RP + (i %% (R / 4)) * 4;
      float4 a = *reinterpret_cast<float4*>(d);
#pragma unroll
      for (int w = 1; w < WK; ++w) {
        const float4 b = *reinterpret_cast<const float4*>(d + w * MP * RP);
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
      }
      *reinterpret_cast<float4*>(d) = a;
    }
  }
  __syncthreads();  // KS == 1 here: split-K geometries returned through the push epilogue above
  constexpr int VEC = RS >= 4 ? 4 : RS;
  constexpr int RQ = RS / VEC;
  for (int idx = threadIdx.x; idx < RQ * mv; idx += NWARP * 32) {
    const int row = ks * RS + (idx %% RQ) * VEC, tok = idx / RQ;
    float a[VEC];
#pragma unroll
    for (int e = 0; e < VEC; ++e) a[e] = 0.f;
    float4 v4[KS];
    float2 v2[KS];
    float v1[KS];
#pragma unroll
    for (int q = 0; q < KS; ++q) {
        const float* src = red + tok * RP + row;
        const int u = q;
        if (VEC == 4) v4[u] = *reinterpret_cast<const float4*>(src);
        else if (VEC == 2) v2[u] = *reinterpret_cast<const float2*>(src);
        else v1[u] = *src;
      }
#pragma unroll
    for (int u = 0; u < KS; ++u) {  // fixed order: deterministic
      if (VEC == 4) { a[0] += v4[u].x; a[1] += v4[u].y; a[2] += v4[u].z; a[3] += v4[u].w; }
      else if (VEC == 2) { a[0] += v2[u].x; a[1 %% VEC] += v2[u].y; }
      else a[0] += v1[u];
    }
    unsigned short* ob = out + (size_t)tok * N + rg * R + row;
    if (VEC == 4) *reinterpret_cast<uint2*>(ob) = make_uint2(f2bf(a[0]) | ((unsigned)f2bf(a[1 %% VEC]) << 16),
                                                         f2bf(a[2 %% VEC]) | ((unsigned)f2bf(a[3 %% VEC]) << 16));
    else if (VEC == 2) *reinterpret_cast<unsigned*>(ob) = f2bf(a[0]) | ((unsigned)f2bf(a[1 %% VEC]) << 16);
    else ob[0] = f2bf(a[0]);
  }
}
"""


def smem_bytes(nt, rb, wr, wk, ks, kt, xsmem):
    epi = 0 if ks == 1 else (3 if wk == 1 else 4)
    kc = kt * 32 // ks
    xb = nt * 8 * (kc // 8 + 4) * 16 if xsmem else 0
    r, mp = wr * rb * 16, nt * 8
    if epi == 4:  # red[WK][MP][R+4] + receive slots [KS][MP][RS] + barrier
        return xb + wk * mp * (r + 4) * 4 + ks * mp * (r // ks) * 4 + 8
    if epi == 3:  # staging + receive slots + barrier
        return max(xb + wr * wk * mp * (rb * 16 + 4) * 4 + ks * wk * mp * (r // ks) * 4 + 8, xb + wk * (r + 4) * mp * 4)
    return xb + wk * (r + 4) * mp * 4


def source(cfg, k):
    """(kernel name, CUDA source) of one CFG entry for reduction length k."""
    _, nt, rb, wr, wk, ks, p, minb, xs = cfg
    kt = k // 32
    assert k % 32 == 0 and kt % (ks * wk) == 0, (cfg, k)
    spw = kt // (ks * wk)
    name = f"skd_nt{nt}_rb{rb}_wr{wr}_wk{wk}_ks{ks}_p{p}_kt{kt}_b{minb}_x{xs}" + ("_pdl" if _pdl(cfg) else "")
    pre = _PRE_PDL if _pdl(cfg) else ""
    src = _SRC % dict(NT=nt, RB=rb, WR=wr, WK=wk, KS=ks, SPW=spw, P=p, KT=kt, MINB=minb, NAME=name, PRE=pre,
                      CLUSTER=f"__cluster_dims__({ks}, 1, 1)" if ks > 1 else "", XSMEM=int(xs > 0), XSPLIT=max(xs, 1))
    return name, src


_K = {}  # device index -> {(n, k, max_m): (function, smem)}; {} = stock serves


def _build(dev):
    from sglang.srt.layers.muse_spark.muse_spark_w4a16_moe import _check, driver, nvrtc

    major, minor = torch.cuda.get_device_capability(dev)
    attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    out = {}
    for (n, k), cfgs in CFG.items():
        for c in cfgs:
            name, src = source(c, k)
            prog = _check(nvrtc.nvrtcCreateProgram(src.encode(), f"{name}.cu".encode(), 0, [], []), "nvrtcCreateProgram")
            opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"--std=c++17"]
            if int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) != 0:
                log = b" " * _check(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
                nvrtc.nvrtcGetProgramLog(prog, log)
                raise RuntimeError(f"NVRTC {name}:\n" + log.decode(errors="replace")[-3000:])
            cubin = b" " * _check(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
            _check(nvrtc.nvrtcGetCUBIN(prog, cubin), "get cubin")
            fn = _check(driver.cuModuleGetFunction(_check(driver.cuModuleLoadData(cubin), "load"), name.encode()), name)
            smem = smem_bytes(*c[1:6], k // 32, c[8] > 0)
            if smem >= 48 * 1024:
                _check(driver.cuFuncSetAttribute(fn, attr, smem), "set smem")
            out[(n, k, c[0])] = (fn, smem)
    gen = torch.Generator(device=dev).manual_seed(0)
    for (n, k), cfgs in CFG.items():  # load-time self-check of every config on random data of its real shape
        w = torch.randn(n, k, device=dev, generator=gen).to(torch.bfloat16)
        for c in cfgs:
            x = torch.randn(c[0], k, device=dev, generator=gen).to(torch.bfloat16)
            got, ref = _run(out, x, w, c, pdl=True).float(), x.float() @ w.float().T
            err = ((got - ref).norm() / ref.norm()).item()
            if not err < 4e-3:  # BF16 output rounding alone is ~2e-3
                raise RuntimeError(f"self-check ({n}, {k}) m{c[0]}: rel err {err:.2e}")
    torch.cuda.synchronize(dev)
    del w, x, got, ref
    torch.cuda.empty_cache()  # the self-check peaks at ~0.6 GB (FP32 gate_up copies); don't keep it cached
    return out


def _run(ks, x, w, c, pdl):
    from sglang.srt.layers.muse_spark.muse_spark_w4a16_moe import INT, P, _launch

    m, (n, k) = x.shape[0], w.shape
    fn, smem = ks[(n, k, c[0])]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    args = [(w.data_ptr(), P), (x.data_ptr(), P), (out.data_ptr(), P), (m, INT), (n, INT)]
    # PDL only when the kernel was built with its griddepcontrol.wait (_PRE_PDL)
    pdl = pdl and _pdl(c)
    _launch("f", (c[5], n // (c[3] * c[2] * 16), 1), c[3] * c[4] * 32, smem, args, ks={"f": fn}, pdl=pdl)
    return out


def _kernels(dev) -> Optional[dict]:
    ks = _K.get(dev)
    if ks is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # never compile under capture; warmup runs before capture build it
        ks = {}
        try:
            if torch.version.hip is None and torch.cuda.get_device_capability(dev) == (9, 0):
                ks = _build(dev)
                logger.info("muse skinny dense GEMMs: %d kernels ready on cuda:%d", len(ks), dev)
        except Exception as e:  # never take the server down: cuBLAS serves instead
            logger.warning("muse skinny dense GEMMs disabled: %s: %s", type(e).__name__, e)
        _K[dev] = ks
    return ks


def skinny_linear(x: torch.Tensor, w: torch.Tensor, pdl: bool = True) -> Optional[torch.Tensor]:
    """x @ w.T for 1 <= T <= MAX_M BF16 tokens on a CFG shape; None: the caller runs its own GEMM.

    Only for layers that opted in (see the module docstring). ``pdl=False``: launch without programmatic
    dependent launch, so its CTAs take no SMs before the preceding kernel finishes.
    """
    if x.dim() != 2 or not 0 < x.shape[0] <= MAX_M or tuple(w.shape) not in CFG:
        return None
    if not (
        x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == w.device
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and not w.requires_grad
        and not torch.compiler.is_compiling()
        and envs.SGLANG_MUSE_SKINNY_DENSE.get()
    ):
        return None
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if is_batch_invariant_mode_enabled():  # configs are picked per T: not batch invariant
        return None
    c = next((c for c in CFG[tuple(w.shape)] if x.shape[0] <= c[0]), None)  # None: no entry for this T, stock serves
    ks = _kernels(x.device.index) if c is not None else None
    if not ks:
        return None
    return _run(ks, x, w, c, pdl)
