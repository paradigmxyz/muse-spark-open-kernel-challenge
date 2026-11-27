"""Routed NVFP4 experts on Hopper (SM90): one persistent CUDA kernel per call (W4A16), 6-bit block scales.

E2M1 codes are permuted into the order the kernel's copies and MMA fragments read them; E4M3 block scales are 6-bit
fields (byte - 0x40; see W4A16Experts.supports_scales). Weights decode to BF16 exactly, FP32 accumulation. One NVRTC
program per config (_CFGS, by M up to 512); the counter workspace needs no reset, so a call is graph capturable.
M > LARGE_M (prefill) takes PREFILL_SRC's grouped GEMMs over the same weights, with the same numerics.
CUDA_SRC's code shape is tuned to NVRTC 13.0's output: restructuring it changes the generated code.
"""

import ctypes
import logging

import torch

from sglang.kernels.jit.utils.nvrtc import NvrtcModule, nvrtc_supported

logger = logging.getLogger(__name__)

H = 4096
I = 4096
TOPK = 8
NLOCAL = 32
MAX_M = 512  # larger batches run as MAX_M-token slices, up to LARGE_M
# Above: PREFILL_SRC (H200, its first version: slices 354 us vs 369 at 520 tokens, 378 vs 337 at 528); safe to re-tune.
LARGE_M = MAX_M + 8
SMEM_MAX = 232448  # dynamic shared memory per block on SM90
PAR_OFF = 65536  # workspace words per counter set (the kernel's PAR_OFF); the parity words follow both sets
CTR_WORDS = PAR_OFF + 16384 + 64
POST_NORM_EPS = 1e-8  # baked into the kernel's combine

_COMMON_SRC = r"""// Shared by CUDA_SRC and PREFILL_SRC.
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define DEVI __device__ __forceinline__
DEVI float u2f(u32 x) {
  float f;
  asm("mov.b32 %0, %1;" : "=f"(f) : "r"(x));
  return f;
}
DEVI void mbar_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEVI void mbar_arrive_tx(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
DEVI bool mbar_try(u32 bar, u32 parity) {
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
DEVI void mbar_wait(u32 bar, u32 parity) {
  while (!mbar_try(bar, parity)) {}
}
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
DEVI u32 rotl(u32 x, u32 r) {
  u32 d;
  asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(r));
  return d;
}
DEVI u64 wg_desc(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int H>
DEVI u32 bmul2s(u32 a, u32 b) {  // a * (b.H, b.H)
  u32 d;
  if constexpr (H == 0)
    asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }"
        : "=r"(d)
        : "r"(a), "r"(b));
  else
    asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }"
        : "=r"(d)
        : "r"(a), "r"(b));
  return d;
}
// 6-bit block scales: a lane's 3 words -> R[rg * 4 + kk] (low half row g, high half row g + 8), each BF16 s * 2^112;
// m = {16, 256, 64} and C = 0x78007800 are from the caller's constant memory.
DEVI void s6o_bf(u32 w0, u32 w1, u32 w2, u32 (&R)[8], const u32* m, u32 C) {
  constexpr u32 M6 = 0x03F003F0u, NB = 0x00F000F0u;
  R[0] = (w0 & M6) | C;
  R[4] = ((w0 >> 6) & M6) | C;
  R[1] = (w1 & M6) | C;
  R[5] = ((w1 >> 6) & M6) | C;
  R[2] = (w2 & M6) | C;
  R[6] = ((w2 >> 6) & M6) | C;
  const u32 vg = ((w0 * m[0]) & NB) | ((w2 * m[1]) & ~NB);
  R[3] = (vg & M6) | C;
  const u32 vh = ((w1 * m[0]) & NB) | ((w2 * m[2]) & ~NB);
  R[7] = (vh & M6) | C;
}
"""

CUDA_SRC = (
    _COMMON_SRC
    + r"""// Kernel moe_<RW>_<NT>_<KS2>_<NS>_<MW> = MoeKernel<RW, NT, KS2, NS, MW>::run, one CTA per SM, 384 threads:
// warps 0-7 consume (decode, MMA), 8 produces (bulk copies into the ring of NS slots), 9 signals finished items,
// 10-11 run item epilogues. Item: (token tile, row block, k range) of gate/up (phase 1) or down (phase 2). Stage:
// KST of an item's k in one ring slot = WB weight, SB scale and XB activation bytes. Shapes:
//   RW  consumer warps along the rows (4 or 8), 32 rows each of a row block (RB); KW = 8 / RW along k
//   NT  8-token groups per token tile (T tokens); KS2  k-split of down items (1 in every config)
//   NS  ring stages (slots); MW  32-token words of the routing bitmaps: M <= 32 MW
// The per-config switches are MoeKernel's enum members. Per-program switches (_program()): MOE_SRCMAP 1|2 (see
// src_slot); MOE_PAR1 (bs 9-16): one start counter flips both parity words, and the combine loads the post-norm
// weights only for split slots. Each switch was its bucket's fastest variant in an H200 benchmark of this layer
// alone (+0.1% to +1.2%; identical code moved up to 0.9% in the same runs; the MOE_SRCMAP forms compute the same
// map), as was the 9-16 program's ptxas option (+0.4% at 16 tokens: another instruction schedule).
// Compiler-dependent: re-measure on another NVRTC.
DEVI int popc_below(u32 word, int bit) { return __popc(word & ((1u << bit) - 1u)); }  // set bits below bit
#if MOE_SRCMAP == 2
__device__ __constant__ __align__(128) u32 nb1_srcmap_lut[256] = {MOE_SRCMAP_LUT};
#endif
// Source lane of compacted slot `lane` (lanes < n, else 0): position of the (lane + 1)-th set bit of 8-bit mask vm.
DEVI int src_slot(u32 vm, int n, int lane) {
#if MOE_SRCMAP == 2
  const u32 src_map = nb1_srcmap_lut[vm];
  return lane < n ? (int)((src_map >> (3 * lane)) & 7u) : 0;
#elif MOE_SRCMAP == 1
  const int src_rank = popc_below(vm, lane);
  const u32 src_map = __reduce_or_sync(0xffffffffu, ((vm >> lane) & 1u) ? (u32)lane << (3 * src_rank) : 0u);
  return lane < n ? (int)((src_map >> (3 * lane)) & 7u) : 0;
#else
  return lane < n ? (int)__fns(vm, 0, lane + 1) : 0;
#endif
}

struct __align__(16) StageInfo {
  int item, phase, tile, rb, ks, st, last, n, p0, e, pad0, pad1;
};

DEVI u32 smem_addr(const void* p) {
  u32 r;
  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
  return r;
}
DEVI void mbar_arrive_n(u32 bar, u32 n) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
DEVI bool mbar_test(u32 bar, u32 parity) {
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
DEVI bool mbar_try_s(u32 bar, u32 parity) {
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok)
               : "r"(bar), "r"(parity), "n"(1000000)
               : "memory");
  return ok != 0;
}
DEVI void mbar_sleep(u32 bar, u32 parity) {
  while (!mbar_try_s(bar, parity)) {}
}
template <int HINT>
DEVI void mbar_sleep_h(u32 bar, u32 parity) {
  u32 ok = 0;
  while (!ok)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok)
                 : "r"(bar), "r"(parity), "n"(HINT)
                 : "memory");
}
DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
          "r"(dst),
      "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}
DEVI u64 policy_evict_first() {
  u64 p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI u64 policy_evict_last() {
  u64 p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DEVI u32 gtimer() {
  u32 t;
  asm volatile("mov.u32 %0, %globaltimer_lo;" : "=r"(t));
  return t;
}
DEVI void nb_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI void nb_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
template <bool B, class T, class F>
struct type_if {  // std::conditional
  using type = T;
};
template <class T, class F>
struct type_if<false, T, F> {
  using type = F;
};
DEVI void group_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI u16 f2bf(float f) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}
DEVI void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Shifts as multiplies (they run on the FMA pipe). c_pad0 / c_pad1 are unused: they keep the constant-bank offsets
// of the benchmarked build.
__constant__ u32 c_pad0[2];
__constant__ u32 c_shl[2] = {16u, 64u};
__constant__ u32 c_pad1[17];

// ---- wgmma (m64nNk16, A from registers, B from 128B-swizzled K-major shared memory) ----
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
//WGMMA_DECODE
__constant__ u32 c_s6o[7] = {16u, 256u, 64u, 8u, 128u, 2048u, 512u};
__constant__ u32 c_s6oc[2] = {0x78007800u, 0x40004000u};
// One packed word = 8 E2M1 codes = one m16n8k16 A fragment.
DEVI void dequant_o(u32 q, u32 R, u32* a) {
  constexpr u32 M_BF = 0x81C081C0u;
  const u32 o0 = q & M_BF;
  const u32 o1 = (q * c_shl[0]) & M_BF;
  const u32 o2 = rotl(q, 10) & M_BF;
  const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
  a[0] = bmul2s<0>(o0, R);
  a[1] = bmul2s<1>(o1, R);
  a[2] = bmul2s<0>(o2, R);
  a[3] = bmul2s<1>(o3, R);
}
template <int NT>
DEVI void pin_acc(float (&acc)[2][NT][4]) {
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) asm volatile("" : "+f"(acc[a][b][c])::"memory");
}

// A stage's weight words of this lane (2 row groups x 4 k steps) and its 6-bit scales as BF16 multipliers.
DEVI void load_stage(uint4 (&qw)[2][4], u32 (&R6)[8], const unsigned char* wbase, const unsigned char* sclb) {
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
  s6w0 = *reinterpret_cast<const u32*>(sclb);
  s6w1 = *reinterpret_cast<const u32*>(sclb + 4);
  s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
  s6o_bf(s6w0, s6w1, s6w2, R6, c_s6o, c_s6oc[0]);
}

// Word j of q (j a compile-time constant after unrolling).
DEVI u32 ds_wd(const uint4& q, int j) { return j == 0 ? q.x : (j == 1 ? q.y : (j == 2 ? q.z : q.w)); }

template <int NT, int NTL>
DEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb, u32 xaddr,
                           int T) {
  uint4 qw[2][4];
  u32 R6[8];
  load_stage(qw, R6, wbase, sclb);
  u32 A[2][2][4][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    u32(&Ab)[2][4][4] = A[kk & 1];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int j = 0; j < 4; ++j) dequant_o(ds_wd(qw[r][kk], j), R6[4 * r + kk], Ab[r][j]);
    wg_fence();
    const u64 d0 = wg_desc(xaddr + kk * T * 128);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        if constexpr (NTL == 3)
          wgmma_n24<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
        else if constexpr (NTL == 4)
          wgmma_n32<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
        else if constexpr (NTL == 5)
          wgmma_n40<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
        else if constexpr (NTL == 6)
          wgmma_n48<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
        else if constexpr (NTL == 7)
          wgmma_n56<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
        else
          wgmma_n64<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
      }
    }
    wg_commit();
    wg_wait<1>();
  }
  wg_wait<0>();
  pin_acc<NT>(acc);
}

// One stage of one consumer warp: 2 row groups x 256 k of weights against NTL token tiles.
template <int NT, int NTL>
DEVI void stage_compute(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase,
                        const unsigned char* sclb, const unsigned char* xbase, int XP) {
  uint4 qw[2][4];
  u32 R6[8];
  load_stage(qw, R6, wbase, sclb);
  uint4 bx[2][NTL][2];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    const unsigned char* xp = xbase + nt * 8 * XP;
    bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);
    bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
  }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    if (kk < 3) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
        const unsigned char* xp = xbase + nt * 8 * XP + (kk + 1) * 128;
        bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4*>(xp);
        bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
      }
    }
    u32 A[2][4][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int j = 0; j < 4; ++j) dequant_o(ds_wd(qw[r][kk], j), R6[4 * r + kk], A[r][j]);
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];
      const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          mma16816(acc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
    }
  }
}

template <int NTL>
struct DsCarry {
  u32 A[2][4][4];
  uint4 b[NTL][2];
};
template <int NTL>
DEVI void ds_czero(DsCarry<NTL>& c) {
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) c.A[r][j][e] = 0u;
#pragma unroll
  for (int n = 0; n < NTL; ++n) {
    c.b[n][0] = make_uint4(0u, 0u, 0u, 0u);
    c.b[n][1] = make_uint4(0u, 0u, 0u, 0u);
  }
}
template <bool SPL, int NT, int NTL>
DEVI void ds_cmma(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const DsCarry<NTL>& c) {
  auto m1 = [&](int r, int jj, int nt) {
    const uint4 b0 = c.b[nt][0], b1 = c.b[nt][1];
    const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    if (SPL && (jj & 1))
      mma16816(acc2[r][nt], c.A[r][jj][0], c.A[r][jj][1], c.A[r][jj][2], c.A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
    else
      mma16816(acc[r][nt], c.A[r][jj][0], c.A[r][jj][1], c.A[r][jj][2], c.A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
  };
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
    for (int jj = 2; jj < 4; ++jj)
#pragma unroll
      for (int r = 0; r < 2; ++r) m1(r, jj, nt);
}
template <bool SPL, int NT, int NTL>
DEVI void stage_ds(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase,
                   const unsigned char* sclb, const unsigned char* xbase, int XP, DsCarry<NTL>& cr) {
  uint4 qw[2][4];
  u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  u32 R6[8];
  {
    s6w0 = *reinterpret_cast<const u32*>(sclb);
    s6w1 = *reinterpret_cast<const u32*>(sclb + 4);
    s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
  }
  s6o_bf(s6w0, s6w1, s6w2, R6, c_s6o, c_s6oc[0]);
  uint4 bx[4][NTL][2];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    bx[0][nt][0] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP);
    bx[0][nt][1] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + 16);
  }
  ds_cmma<SPL, NT, NTL>(acc, acc2, cr);
  u32 A[4][2][4][4];
  auto mma1 = [&](int kk, int rg, int jj, int nt) {
    if (kk == 3 && jj >= 2) return;
    const uint4 b0 = bx[kk][nt][0], b1 = bx[kk][nt][1];
    const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    if (SPL && (jj & 1))
      mma16816(acc2[rg][nt], A[kk][rg][jj][0], A[kk][rg][jj][1], A[kk][rg][jj][2], A[kk][rg][jj][3], B[2 * jj],
               B[2 * jj + 1]);
    else
      mma16816(acc[rg][nt], A[kk][rg][jj][0], A[kk][rg][jj][1], A[kk][rg][jj][2], A[kk][rg][jj][3], B[2 * jj],
               B[2 * jj + 1]);
  };
  auto mmas = [&](int kk) {
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int r = 0; r < 2; ++r) mma1(kk, r, jj, nt);
  };
  auto dec = [&](int kk, int rg, int jj) { dequant_o(ds_wd(qw[rg][kk], jj), R6[rg * 4 + kk], A[kk][rg][jj]); };
  auto decall = [&](int kk) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) dec(kk, r, jj);
  };
  auto pre = [&](int kk) {
    const int xn = kk + 1;
    if (xn < 4) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
        bx[xn][nt][0] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + xn * 128);
        bx[xn][nt][1] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + xn * 128 + 16);
      }
    }
  };
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    pre(kk);
    decall(kk);
    mmas(kk);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) cr.A[r][j][e] = A[3][r][j][e];
#pragma unroll
  for (int n = 0; n < NTL; ++n) {
    cr.b[n][0] = bx[3][n][0];
    cr.b[n][1] = bx[3][n][1];
  }
}

// How a tile of k token groups runs on mma.sync: 0 stage_compute, 1 stage_ds, 2 stage_ds on alternating accumulators.
__host__ __device__ constexpr int ds_code(int rw, int kw, int nt, int k, int mw) {
  return (rw != 8 || kw != 1)
             ? 0
             : (mw == 1
                    ? (nt == 4 ? (k == 1 ? 0 : (k == 2 ? 2 : 0)) : 0)
                    : (nt == 4 ? (k == 1 ? 1 : (k == 2 ? 2 : 0)) : (nt == 8 ? (k == 1 ? 1 : (k == 2 ? 2 : 0)) : 0)));
}
template <bool SPL, int NT, int NTL>
DEVI void ds_flush(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const DsCarry<NTL>& cr) {
  ds_cmma<SPL, NT, NTL>(acc, acc2, cr);
  if constexpr (SPL) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NTL; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          acc[a][b][c] += acc2[a][b][c];
          acc2[a][b][c] = 0.f;
        }
  }
}

// Down items of tiles from tsplit on split KSX ways in k, not KS2: a short last wave, so CTAs finish together.
DEVI void decode_item(int item, int ntiles, int tsplit, int NRB1, int NRB2, int KS2, int KSX, int& phase, int& tile,
                       int& rb, int& ks, int& kss) {
  const int n1 = ntiles * NRB1;
  if (item < n1) {
    phase = 1;
    tile = item / NRB1;
    rb = item - tile * NRB1;
    ks = 0;
    kss = 1;
    return;
  }
  phase = 2;
  int j = item - n1;
  const int na = tsplit * NRB2 * KS2;
  if (j < na) {
    kss = KS2;
    tile = j / (NRB2 * KS2);
    j -= tile * NRB2 * KS2;
    rb = j / KS2;
    ks = j - rb * KS2;
  } else {
    kss = KSX;
    j -= na;
    const int t2 = j / (NRB2 * KSX);
    j -= t2 * NRB2 * KSX;
    tile = tsplit + t2;
    rb = j / KSX;
    ks = j - rb * KSX;
  }
}

struct Params {
  const u16* x;
  const int* ids;
  const float* topk_w;
  int M;
  int local_start;
  const u32* w13;
  const unsigned char* s13;
  const float* gs13;
  const u32* w2;
  const unsigned char* s2;
  const float* gs2;
  const float* nw1;
  u16* inter;
  float* ypart;
  u16* out;
  int* ctr;
  int pmax;
  u16* xs;
  float* ssq;
  // Unread slots keep the later fields' offsets; w2h: one-k-warp kernels' epilogue bulk-store scratch, 64 x 1040 B/CTA.
  const void* unused0;
  u16* yh;
  const void* unused1[4];
  const u32* w13h;
  const u32* w2h;
  const void* unused2[2];
};
DEVI void st_bf4(u16* p, float4 v) {
  const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16), hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
  *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
}
DEVI float4 ld_bf4(const u16* p) {
  const uint2 u = __ldcg(reinterpret_cast<const uint2*>(p));
  return make_float4(u2f(u.x << 16), u2f(u.x & 0xFFFF0000u), u2f(u.y << 16), u2f(u.y & 0xFFFF0000u));
}
DEVI float4 bf_round4(float4 v) {
  return make_float4(u2f((u32)f2bf(v.x) << 16), u2f((u32)f2bf(v.y) << 16), u2f((u32)f2bf(v.z) << 16),
                     u2f((u32)f2bf(v.w) << 16));
}
DEVI float4 bf_round4p(float4 v) {
  u32 lo, hi;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(v.y), "f"(v.x));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(v.w), "f"(v.z));
  return make_float4(u2f(lo << 16), u2f(lo & 0xFFFF0000u), u2f(hi << 16), u2f(hi & 0xFFFF0000u));
}

// BITMAP_START: the producer's first ns stages of its first gate/up item, from the routing bitmaps before the
// tile list exists. Its expert is the one the tile list will rank item / nrb1 (largest first, ties to the lower
// expert), if one tile of at most cmax pairs; its rows are the bitmap's tokens.
__device__ __noinline__ void issue_first_stages(const u32* bm, const u32* w13, const unsigned char* s13, const u16* x,
                                                int M, unsigned char* info, u32 st0, u32 b0, int item, int nrb1, int ns,
                                                int stage, int wb, int sb, int srg, int rgs, int xp, int cmax) {
  const int lane = threadIdx.x & 31;
  const u32 bml = bm[lane];
  const int c = __popc(bml);
  const int tile0 = item / nrb1, rb0 = item - tile0 * nrb1;
  int key = c > 0 ? (c << 5) | (31 - lane) : -1;
  int p0 = 0, mx = -1;
#pragma unroll 1
  for (int k = 0; k <= tile0; ++k) {
    mx = __reduce_max_sync(0xffffffffu, key);
    if (mx < 0) break;
    if (k < tile0) {
      p0 += mx >> 5;
      if (lane == 31 - (mx & 31)) key = -1;
    }
  }
  if (mx < 0 || (mx >> 5) > cmax) return;
  const int e0 = 31 - (mx & 31);
  const u32 bme = __shfl_sync(0xffffffffu, bml, e0);
  const int n = __popc(bme);
  const int r = (lane < M && ((bme >> lane) & 1u)) ? popc_below(bme, lane) : -1;
  const u32 xbytes = n * 512;
  const u64 polw = policy_evict_first(), polx = policy_evict_last();
  const unsigned char* wsrc =
      reinterpret_cast<const unsigned char*>(w13 + (size_t)e0 * (8192 * 512)) + (size_t)rb0 * rgs * 2048;
  const unsigned char* ssrc = s13 + (size_t)e0 * (8192 * srg) + (size_t)rb0 * rgs * srg;
#pragma unroll 1
  for (int st = 0; st < ns; ++st) {
    const u32 full = b0 + st * 8;
    if (lane == 0) {
      int4* fi = reinterpret_cast<int4*>(info + st * 48);
      fi[0] = make_int4(item, 1, tile0, rb0);
      fi[1] = make_int4(0, st, 0, n);
      fi[2] = make_int4(p0, e0, 0, 0);
      mbar_arrive_tx(full, wb + sb + xbytes);
      bulk_g2s(st0 + st * stage, wsrc + (size_t)st * 512 * 2048, rgs * 2048, full, polw);
      bulk_g2s(st0 + st * stage + wb, ssrc + (size_t)st * 512 * srg, rgs * srg, full, polw);
    }
    __syncwarp();
    if (r >= 0) bulk_g2s(st0 + st * stage + wb + sb + r * xp, x + (size_t)lane * 4096 + st * 256, 512, full, polx);
  }
  __syncwarp();
}

// Adds v to the 4 floats at p in global memory (no return value, relaxed: summed by the combine later).
DEVI void red_add_f32x4(float* p, float4 v) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w)
               : "memory");
}
DEVI void fence_async_shared() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI void fence_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEVI float4 scale4(float4 v, float s) { return make_float4(v.x * s, v.y * s, v.z * s, v.w * s); }
// SwiGLU of two tokens' (gate, up) pairs times gsc: two BF16 in a u32. Stock's SiLU (activation.cuh, built
// with fast math) in its order: ex2.approx.ftz, then div.approx.ftz, which is MUFU.RCP + FMUL in SASS as here.
DEVI u32 swiglu2_fast(float2 gv, float2 uv, float gsc) {
  const float g0 = gv.x * gsc, g1 = gv.y * gsc, u0 = uv.x * gsc, u1 = uv.y * gsc;
  float e0, e1, r0, r1;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(g0 * -1.4426950408889634f));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(g1 * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(1.f + e0));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(1.f + e1));
  return (u32)f2bf((g0 * r0) * u0) | ((u32)f2bf((g1 * r1) * u1) << 16);
}
// Zeroes token groups K.. of both accumulator sets (an item of K groups leaves them unwritten).
template <int K, int NT>
DEVI void zero_groups_from(float (&acc)[2][NT][4], float (&acc2)[2][NT][4]) {
  if constexpr (K < NT) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = K; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          acc[a][b][c] = 0.f;
          acc2[a][b][c] = 0.f;
        }
  }
}

// 16 bytes to shared address addr + 16 i (i a compile-time constant after unrolling).
DEVI void st_shared_v4(u32 addr, int i, int4 v) {
  if (i == 0)
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
  else if (i == 1)
    asm volatile("st.shared.v4.b32 [%0 + 16], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
  else
    asm volatile("st.shared.v4.b32 [%0 + 32], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}
extern __shared__ __align__(128) unsigned char smem[];
template <class T> DEVI T* smem_at(int offset) { return reinterpret_cast<T*>(smem + offset); }
template <int RW, int NT, int KS2, int NS, int MW>
struct MoeKernel {
  enum : int {
    KW = 8 / RW,
    RB = 32 * RW,
    RGS = RB / 16,  // 16-row groups of a row block
    KST = 256 * KW,
    T = 8 * NT,
    XP = KST * 2 + 16,  // activation row bytes of a stage (BF16, 16 bytes of padding)
    WB = RGS * 2048 * KW,
    // Tiles of WGMIN+ token groups run on wgmma (KW = 1: swizzled K-major activations), smaller ones on mma.sync.
    WGMIN = (KW == 1 && NT >= 4) ? 3 : 99,
    SRG = 192,  // 6-bit scale bytes of a 16-row group and 256 k
    SB = RGS * SRG * KW,
    XB = T * XP,
    NRB1 = 8192 / RB,  // row blocks of gate/up (8192 rows: per 16-row group 8 gate, then 8 up rows) and of down
    NRB2 = 4096 / RB,
    ST1 = 16 / KW,  // stages of a gate/up item
    MAXP = MW * 32 * 8,  // (token, slot) pairs, at most
    MAXT = 32 + MAXP / T,  // token tiles, at most
    UP_PER_KCHUNK = 512 / RB,  // gate/up items writing one 256-wide k chunk of the intermediate
    // k-split of the queue's last down items (decode_item), so the CTAs finish together.
    KSX = KW == 1 ? 4 : ((NT == 1 ? 4 : 2) > KS2 ? (NT == 1 ? 4 : 2) : KS2),
    // SEP_EPI's staging buffers: count, row stride (floats), bytes of each, offset of its StageInfo copy.
    SEP_BUFS = NT == 1 ? 2 : 1,
    SEP_STRIDE = NT == 1 ? RB + 4 : RB,
    SEP_BYTES = NT == 1 ? (KW * T * (RB + 4) * 4 + 48 + 127) / 128 * 128 : 0,
    SEP_INFO = NT == 1 ? KW * T * (RB + 4) * 4 : -256,
    NSIG = 4,  // signal slots from the epilogue warps to the signaler
    SLOT_BAR0 = 4,  // named barrier of ring slot s: SLOT_BAR0 + s (BAR_SLOTS)
    EPI_BAR = 15,  // named barrier of the two epilogue warps
    EPI_SCRATCH = 64 * 1040,  // global scratch per CTA (EPI_SPILL)
    ROUTE_BYTES = (32 * MW * 8 + MAXT * 16 + MAXP * 3 + 127) / 128 * 128,
    RPAD = (KW - 1) * RW * 1024 * NT,
    PAR_OFF = 65536,  // workspace words per counter set; the parity words follow both sets
    PAR_WORD = PAR_OFF + 16384,
    // Stages the producer of an EARLY kernel issues before the routing tables exist.
    EARLY_STAGES = 2,
    // Spin (ns) of the (4,1) kernel's warps 9-11 before their roles: +0.3% at 8 tokens, not replicated; safe to drop.
    LATE_START_NS = 1500,
    // Accumulators of small items staged behind the first 8 / 16 activation rows of their slot.
    STG8_OFF = WB + SB + 8 * XP,
    STG16_OFF = WB + SB + 16 * XP,
  };
  enum : bool {
    // Two empty asm statements (NVVM's order only) for moe_8_4_1_4_1: +0.4-0.5% at 32 tokens; re-measure elsewhere.
    SCHED_TWEAK = RW == 8 && NT == 4 && KS2 == 1 && MW == 1,
    // The producer first posts a one-stage item -2 without copies: the consumers run its MMA (results dropped).
    WARMUP = NT >= (MW < 8 ? 9 : 5),
    // Item epilogues run on warps 10-11 from the accumulators left in the item's held last slot.
    ASYNC_EPI = (KW == 1) && NT >= 4,
    NT8_ASYNC = ASYNC_EPI && KW == 1 && NT == 8,
    HAS_WGMMA = WGMIN < 99,
    // Items of up to 2 token groups stage their accumulators behind 16 activation rows (no consumer sync first).
    STG16 = NT8_ASYNC && MW <= 8 && HAS_WGMMA && WGMIN == 3,
    // Down items over the whole k leave each token's sums of squares: the combine needs no row reduction.
    DOWN_SUMSQ = (NT <= 1 || (KW == 2 && NT <= 2)) && KS2 == 1,
    // Consumers stage an item's accumulators in separate buffers (SEP_BUFS), not in the ring.
    SEP_EPI = KW == 2 && RW == 4 && NT <= 2 && MW == 1 && !ASYNC_EPI && DOWN_SUMSQ && ((3 >> (NT - 1)) & 1),
    // Ring slots are released by named barriers SLOT_BAR0 + slot, not mbarrier polls.
    BAR_SLOTS = ASYNC_EPI && KW == 1 && !SEP_EPI && !(NT == 4 && MW == 1),
    // The epilogue's store loops step pointers instead of recomputing their addresses.
    EPI_PTR_LOOPS = RW == 8 && NT == 8 && MW == 8,
    // Routing runs on warps 0-7; the producer issues EARLY_STAGES stages from its own bitmap before the tables exist.
    EARLY = (NT == 1 || (NT == 2 && KW == 2)) && MW == 1,
    // k-split down pieces add into one FP32 row per pair of a double buffer; each call zeroes the other half.
    YPART_PARITY = SEP_EPI && KSX > KS2,
    // The producer's first stages come from issue_first_stages (the bitmaps, before the tile list).
    BITMAP_START = KW == 1 && NT == 4 && MW == 1,
    // Activation rows are first gathered into xs (a share of the pairs per CTA), in the stages' layout.
    GATHER_X = NT >= 4,
    // A CTA's first item copies its rows straight from x; X_DIRECT_WAIT: its first stage waits for the signaler's eis.
    X_DIRECT = KW == 1 && NT == 4,
    X_DIRECT_WAIT = X_DIRECT && MW > 1,
    // The gather runs on warps 9-11 with cp.async.
    GATHER_CP = GATHER_X && NT >= 8,
    NT4_MW1 = KW == 1 && NT == 4 && MW == 1,
    // The global scales' x256 is applied after the routing barrier (placement only).
    GS_SCALE_LATE = RW == 8 && NT == 4 && MW == 1,
    // The signaler flips the counter-set parity (else the routing does).
    SIG_PARITY = RW == 4 && (NT == 1 || NT == 2),
    // The consumers stay in one specialized path while consecutive items have the same token-group count.
    SAME_SHAPE_RUNS = STG16 && BAR_SLOTS && !SEP_EPI && (((2 >> (MW / 8)) & 1) != 0),
    // The combine takes a token's pairs in rounds, as their tiles finish.
    COMBINE_ROUNDS = KW == 1 && !DOWN_SUMSQ && MW <= 1,
    // Epilogue rows beyond EPI_BUF_ROWS go through global scratch (P.w2h).
    EPI_SPILL = MW >= 4,
  };
  enum : int {
    // Ring slot bytes (1 KB aligned for wgmma's swizzled operands).
    STAGE = HAS_WGMMA ? (WB + SB + XB + 1023) / 1024 * 1024 : (WB + SB + XB + 127) / 128 * 128,
    Y_PIECES = ASYNC_EPI ? 1 : KSX,  // FP32 k-split pieces of a pair's down output the combine adds, at most
    // The epilogue warps' copy buffer after the ring and its rows (last 16 bytes: the copy's mbarrier).
    EPI_BUF = (ASYNC_EPI && KW == 1 && RW == 8)
                        ? (NT == 4 ? (MW == 1 ? 16384 : (MW == 2 ? 15360 : (MW <= 4 ? 13312 : 0)))
                                   : ((NT == 8 && MW <= 8) ? 13312 : 0))
                        : 0,
    EPI_BUF_ROWS = (EPI_BUF - 16) / ((RB + 4) * 4),
  };
  enum : bool {
    STG8 = NT4_MW1 && HAS_WGMMA && WGMIN == 3 && EPI_BUF > 0,  // items of 1 token group, behind 8 rows
    // The 6-bit scales' x64 is applied once in the epilogue, not per accumulator.
    SCALE64_IN_EPI = (NT8_ASYNC || NT4_MW1) && MW <= 8 && EPI_BUF > 0,
    // The item end tests the staging buffer's barrier before it releases the slot.
    EPI_TEST_FIRST = SEP_EPI && NT != 1,
  };
  // Shared memory (bytes): barriers and per-CTA words (the first 1 KB), the routing tables, then the NS ring slots.
  enum : int {
    SM_BARS = 0, SM_EPI = 64, SM_SFREE = 96, SM_INFO = 128, SM_SINFO = 320, SM_SCAL = 352, SM_FTILE = 416, SM_OFF = 544,
    SM_RDY = 672, SM_RTD = 688, SM_EIS = 696, SM_AQ_FULL = 704, SM_AQ_SLOT = 736, SM_PLR = 752, SM_GSM = 768,
    SM_BM = 1024, SM_WPRE = SM_BM + 4 * 32 * MW, SM_TILES = SM_WPRE + 4 * 32 * MW, SM_PAIR_TOK = SM_TILES + 16 * MAXT,
    SM_LID = SM_PAIR_TOK + 2 * MAXP,
    SM_STAGES = (1024 + ROUTE_BYTES + (2 * RPAD + 127) / 128 * 128 + 1023) / 1024 * 1024,
  };

  // An item's staged row (tok, columns 4 r4 .. 4 r4 + 3) summed over the k-warps' copies, times the global scale.
  DEVI static float4 staged_row(const float* stg, int sp, int tok, int r4, float gsc) {
    float4 v = *reinterpret_cast<const float4*>(stg + tok * sp + 4 * r4);
#pragma unroll
    for (int k2 = 1; k2 < KW; ++k2) {
      const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * sp + 4 * r4);
      v.x += w.x;
      v.y += w.y;
      v.z += w.z;
      v.w += w.w;
    }
    v.x *= gsc;
    v.y *= gsc;
    v.z *= gsc;
    v.w *= gsc;
    return v;
  }

  // ---- signaler (warp 9)
  DEVI static void signaler(const Params& P, int* CB, int* cnt1, int* cnt2) {
    u64* epi = smem_at<u64>(SM_EPI);
    u64* sfree = smem_at<u64>(SM_SFREE);
    int2* sinfo = smem_at<int2>(SM_SINFO);
    int* scal = smem_at<int>(SM_SCAL);
    u64* rdy = smem_at<u64>(SM_RDY);
    u64* rtd = smem_at<u64>(SM_RTD);
    u64* eis = smem_at<u64>(SM_EIS);
    const int lane = threadIdx.x & 31;
    if constexpr (SCHED_TWEAK) asm volatile("" ::: "memory");
    // Publishes finished items (gate/up: per tile; down: total) once stored, off the consumers' critical path.
    if constexpr (EARLY) {
      if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
      __syncwarp();
      CB = P.ctr + scal[14] * PAR_OFF;
      cnt1 = CB + 8;
      cnt2 = CB + 8192;
    }
    if constexpr (X_DIRECT) {
      if (lane == 0) {
        mbar_sleep(smem_addr(rdy), 0);
        red_release_add(CB + 3, 1);
        if (X_DIRECT_WAIT) mbar_arrive(smem_addr(eis));
      }
    }
    if constexpr (SIG_PARITY) {
#ifdef MOE_PAR1
      if (lane == 0) {
        if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) {
          atomicExch(P.ctr + PAR_WORD, 1 - scal[14]);
          atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]);
        }
      }
#else
      if (lane == 0) {
        if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - scal[14]);
      }
      if (lane == 1) {
        if (atomicAdd(CB + 7, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]);
      }
#endif
    }
    if (lane == 0) {
      for (int q = 0;; ++q) {
        const int j = q % NSIG;
        mbar_sleep_h<200>(smem_addr(&epi[j]), (q / NSIG) & 1);
        const int2 si = sinfo[j];
        mbar_arrive(smem_addr(&sfree[j]));
        if (si.x < 0) break;
        // Cumulative release: the consumers' stores, seen via the CTA-scope barrier above, reach the counter's
        // acquirer.
        red_release_add(si.x == 1 ? &cnt1[si.y] : (&cnt2[si.y]), 1);
      }
    }
  }

  // Staged epilogue stores of an item, thread t0 of nthr: SwiGLU into the intermediate (gate/up) or y / FP32
  // partials (down).
  DEVI static void store_staged(const Params& P, const StageInfo& f, const float* stg, int t0, int nthr, int tsplit,
                                int e2yp) {
    const float* gsm = smem_at<float>(SM_GSM);
    const int lane = threadIdx.x & 31;
    constexpr int SP = SEP_EPI ? SEP_STRIDE : RB + 4;
    const int ntl = (f.n + 7) >> 3;
    const int nn = f.n;
    if (f.phase == 1) {
      const float gsc = gsm[f.e];
      auto swiglu2 = [&](int tok, int row) -> u32 {
        float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
        constexpr int K2A = ASYNC_EPI ? 1 : 0;
#pragma unroll
        for (int k2 = K2A; k2 < KW; ++k2) {
          const float* r = stg + (k2 * T + tok) * SP + row;
          const float2 gv = *reinterpret_cast<const float2*>(r), uv = *reinterpret_cast<const float2*>(r + 8);
          g0 += gv.x;
          g1 += gv.y;
          u0 += uv.x;
          u1 += uv.y;
        }
        if constexpr (ASYNC_EPI) {
          const float* rr = stg + tok * SP + row;
          return swiglu2_fast(*reinterpret_cast<const float2*>(rr), *reinterpret_cast<const float2*>(rr + 8), gsc);
        }
        g0 *= gsc;
        g1 *= gsc;
        u0 *= gsc;
        u1 *= gsc;
        return (u32)f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0) |
               ((u32)f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1) << 16);
      };
      if (HAS_WGMMA && ntl >= WGMIN) {
        u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
        const int nr = nn;
        const int pc = t0 & 7, rst = nthr >> 3;
        int c64l = (t0 >> 3) / nr, tok = (t0 >> 3) - ((t0 >> 3) / nr) * nr;
        // Thread t0 walks (64-row chunk c64l, token tok) in steps of rst tokens, wrapping into the next chunk.
        while (c64l < RB / 128) {
          const int lc = pc ^ (tok & 7);
          u32 h[4] = {0u, 0u, 0u, 0u};
#pragma unroll
          for (int e2 = 0; e2 < 4; ++e2) {
            const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
            h[e2] = swiglu2(tok, 16 * (il >> 3) + (il & 7));
          }
          const int c64g = (RB / 128) * f.rb + c64l;
          *reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);
          tok += rst;
          c64l += tok >= nr ? 1 : 0;
          tok -= tok >= nr ? nr : 0;
        }
      } else {
        for (int o = t0; o < nn * (RB / 16); o += nthr) {
          const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
          u32 h[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) h[q] = swiglu2(tok, 16 * j8 + 2 * q);
          const int ig = (RB / 2) * f.rb + 8 * j8;
          *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +
                                    (((size_t)f.tile * (16 / KW) + ig / KST) * T + tok) * XP + (ig % KST) * 2) =
              make_uint4(h[0], h[1], h[2], h[3]);
        }
      }
    } else {
      const float gsc = gsm[32 + f.e];
      if constexpr (DOWN_SUMSQ) {
        // An item over the whole k range holds its rows' final y: it also leaves, per token and
        // 64-row slot, the sum of squares of y * (1 + w) (DOWN_SUMSQ).
        const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;
        const int lim = nn * (RB / 4);
        for (int o0 = 0; o0 < lim; o0 += nthr) {
          const int o = o0 + t0;
          const bool live = o < lim;
          const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
          float sq = 0.f;
          if (live) {
            float4 v = staged_row(stg, SP, tok, r4, gsc);
            if (full_k) {
              v = bf_round4(v);
              st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
            } else {
              red_add_f32x4(P.ypart + ((size_t)e2yp * MAXP + f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
            }
            if (full_k) {
              const float4 w = NT == 2 ? __ldg(reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4))
                                       : *reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4);
              const float a = v.x * w.x, b = v.y * w.y, c = v.z * w.z, d = v.w * w.w;
              sq = a * a + b * b + c * c + d * d;
            }
          }
          if (full_k) {
#pragma unroll
            for (int s2 = 8; s2 > 0; s2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s2);
            if (live && (lane & 15) == 0) P.ssq[(size_t)(f.p0 + tok) * 64 + (f.rb * RB + 4 * r4) / 64] = sq;
          }
        }
      } else {
        const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;
        if (full_k) {
          for (int o = t0; o < nn * (RB / 4); o += nthr) {
            const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
            float4 v = staged_row(stg, SP, tok, r4, gsc);
            st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
          }
        } else
          for (int o = t0; o < nn * (RB / 4); o += nthr) {
            const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
            float4 v = staged_row(stg, SP, tok, r4, gsc);
            red_add_f32x4(P.ypart + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
          }
      }
    }
  }

  // EPI_BUF path, gate/up: SwiGLU of staged tokens tlo .. thi - 1 (rows of src) into the intermediate.
  DEVI static void store_up_rows(const Params& P, const StageInfo& f, const float* src, int tlo, int thi, int et) {
    const float* gsm = smem_at<float>(SM_GSM);
    constexpr int SP = RB + 4;
    const int nn = f.n, ntl = (nn + 7) >> 3;
    if constexpr (EPI_PTR_LOOPS) {
      const float gsc = gsm[f.e] * (SCALE64_IN_EPI ? 64.f : 1.f);
      auto sw2 = [&](const float* rr) -> u32 {
        return swiglu2_fast(*reinterpret_cast<const float2*>(rr), *reinterpret_cast<const float2*>(rr + 8), gsc);
      };
      if (HAS_WGMMA && ntl >= WGMIN) {
        u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
        const int nr = nn;
        const int th = min(thi, nr);
        const int pc = et & 7, tk0 = tlo + (et >> 3);
        const int lc = pc ^ (tk0 & 7);
        const int rb0 = 16 * (lc >> 2) + ((2 * lc) & 7);
#pragma unroll 1
        for (int c64l = 0; c64l < 2; ++c64l) {
          const float* s = src + tk0 * SP + 128 * c64l + rb0;
          uint4* d = reinterpret_cast<uint4*>(dt + ((size_t)((RB / 128) * f.rb + c64l) * T + tk0) * 64 + pc * 8);
          for (int tok = tk0; tok < th; tok += 8, s += 8 * SP, d += 64) {
            u32 h[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int e2 = 0; e2 < 4; ++e2) h[e2] = sw2(s + 32 * e2);
            *d = make_uint4(h[0], h[1], h[2], h[3]);
          }
        }
      } else {
        const int te = min(thi, nn);
        const int j8 = et & 15, tk0 = tlo + (et >> 4);
        const int ig = (RB / 2) * f.rb + 8 * j8;
        const float* s = src + tk0 * SP + 16 * j8;
        unsigned char* d = reinterpret_cast<unsigned char*>(P.inter) +
                           (((size_t)f.tile * (16 / KW) + ig / KST) * T + tk0) * XP + (ig % KST) * 2;
        for (int tok = tk0; tok < te; tok += 4, s += 4 * SP, d += 4 * XP) {
          u32 h[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) h[q] = sw2(s + 2 * q);
          *reinterpret_cast<uint4*>(d) = make_uint4(h[0], h[1], h[2], h[3]);
        }
      }
      return;
    }
    const float gsc = gsm[f.e] * (SCALE64_IN_EPI ? 64.f : 1.f);
    auto ld2 = [&](int tok, int row) -> u32 {
      const float* rr = src + tok * SP + row;
      return swiglu2_fast(*reinterpret_cast<const float2*>(rr), *reinterpret_cast<const float2*>(rr + 8), gsc);
    };
    if (HAS_WGMMA && ntl >= WGMIN) {
      u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
      const int nr = nn;
      const int len = min(thi, nr) - tlo;
      const int pc = et & 7;
      for (int o = et; o < len * (RB / 16); o += 64) {
        const int rest = o >> 3, c64l = rest >= len ? 1 : 0, tok = tlo + rest - (c64l ? len : 0);
        const int lc = pc ^ (tok & 7);
        u32 h[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) {
          const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
          h[e2] = ld2(tok, 16 * (il >> 3) + (il & 7));
        }
        const int c64g = (RB / 128) * f.rb + c64l;
        *reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);
      }
    } else {
      const int te = min(thi, nn);
      for (int o = et + tlo * (RB / 16); o < te * (RB / 16); o += 64) {
        const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
        u32 h[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) h[q] = ld2(tok, 16 * j8 + 2 * q);
        const int ig = (RB / 2) * f.rb + 8 * j8;
        *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +
                                  (((size_t)f.tile * (16 / KW) + ig / KST) * T + tok) * XP + (ig % KST) * 2) =
            make_uint4(h[0], h[1], h[2], h[3]);
      }
    }
  }

  // EPI_BUF path, down: staged tokens tlo .. thi - 1 (rows of src) into y or the FP32 k-split partials.
  DEVI static void store_down_rows(const Params& P, const StageInfo& f, const float* src, int tlo, int thi, int et,
                                   int tsplit) {
    const float* gsm = smem_at<float>(SM_GSM);
    constexpr int SP = RB + 4;
    const float gsc = gsm[32 + f.e] * (SCALE64_IN_EPI ? 64.f : 1.f);
    const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;
    const int te = min(thi, f.n);
    if constexpr (EPI_PTR_LOOPS) {
      const float* s = src + tlo * SP + 4 * et;
      if (full_k) {
        u16* d = P.yh + (size_t)(f.p0 + tlo) * 4096 + f.rb * RB + 4 * et;
        for (int tok = tlo; tok < te; ++tok, s += SP, d += 4096) {
          float4 v = *reinterpret_cast<const float4*>(s);
          v = scale4(v, gsc);
          const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16), hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
          asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(d), "r"(lo), "r"(hi) : "memory");
        }
      } else {
        float* yr = P.ypart + (size_t)(f.p0 + tlo) * 4096 + f.rb * RB + 4 * et;
        for (int tok = tlo; tok < te; ++tok, s += SP, yr += 4096) {
          float4 v = *reinterpret_cast<const float4*>(s);
          v = scale4(v, gsc);
          red_add_f32x4(yr, v);
        }
      }
      return;
    }
    if (full_k) {
      for (int o = et + tlo * (RB / 4); o < te * (RB / 4); o += 64) {
        const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
        float4 v = *reinterpret_cast<const float4*>(src + tok * SP + 4 * r4);
        v = scale4(v, gsc);
        st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
      }
    } else
      for (int o = et + tlo * (RB / 4); o < te * (RB / 4); o += 64) {
        const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
        float4 v = *reinterpret_cast<const float4*>(src + tok * SP + 4 * r4);
        v = scale4(v, gsc);
        red_add_f32x4(P.ypart + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
      }
  }

  // ---- epilogue warps (10, 11)
  DEVI static void epilogue_warps(const Params& P, int tsplit) {
    u64* bars = smem_at<u64>(SM_BARS);
    u64* epi = smem_at<u64>(SM_EPI);
    u64* sfree = smem_at<u64>(SM_SFREE);
    StageInfo* info = smem_at<StageInfo>(SM_INFO);
    int2* sinfo = smem_at<int2>(SM_SINFO);
    int* scal = smem_at<int>(SM_SCAL);
    u64* rtd = smem_at<u64>(SM_RTD);
    float* gsm = smem_at<float>(SM_GSM);
    u64* aq_full = smem_at<u64>(SM_AQ_FULL);
    int* aq_slot = smem_at<int>(SM_AQ_SLOT);
    unsigned char* stages = smem + SM_STAGES;
    const int tid = threadIdx.x, lane = tid & 31;
    const int et = tid - 320;
    int e2yp = 0;
    if constexpr (SEP_EPI) {
      if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
      __syncwarp();
      tsplit = scal[4];
      {
        e2yp = scal[11];
        const int r0 = __ldcg(P.ctr + PAR_WORD + 2 + 2 * (1 - e2yp)),
                  r1 = __ldcg(P.ctr + PAR_WORD + 3 + 2 * (1 - e2yp));
        if (r1 > r0) {
          float4* z = reinterpret_cast<float4*>(P.ypart + ((size_t)(1 - e2yp) * MAXP + r0) * 4096);
          const int nz = (r1 - r0) * 1024;
          const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;
          for (int i = zb + et; i < ze; i += 64) z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      unsigned char* sepi0 = NT == 1 ? stages + NS * STAGE + 16384 : stages - 16384;
      for (int qe = 0;; ++qe) {
        const int b = qe % SEP_BUFS;
        const unsigned char* sb = sepi0 + b * SEP_BYTES;
        mbar_sleep_h<200>(smem_addr(&aq_full[b]), (qe / SEP_BUFS) & 1);
        const StageInfo f = *reinterpret_cast<const StageInfo*>(sb + SEP_INFO);
        const int j = qe % NSIG;
        if (f.item >= 0) {
          store_staged(P, f, reinterpret_cast<const float*>(sb), et, 64, tsplit, e2yp);
          __syncwarp();
          if (lane == 0) mbar_arrive(smem_addr(&aq_full[2 + b]));
          if (et == 0) {
            mbar_sleep(smem_addr(&sfree[j]), ((qe / NSIG) & 1) ^ 1);
            sinfo[j] = make_int2(f.phase, f.phase == 1 ? f.tile * 16 + f.rb * RB / 512 : f.tile);
          }
        } else if (et == 0) {
          mbar_sleep(smem_addr(&sfree[j]), ((qe / NSIG) & 1) ^ 1);
          sinfo[j] = make_int2(-1, 0);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive_n(smem_addr(&epi[j]), 4);
        if (f.item < 0) break;
      }
      return;
    }
    int q_sig = 0;
    u32 tmc_ph = 0u;
    for (int qe = 0;; ++qe) {
      mbar_sleep(smem_addr(&aq_full[qe % NS]), (qe / NS) & 1);
      const int sl = aq_slot[qe % NS];
      const int j = q_sig % NSIG;
      if (sl >= 0) {
        const StageInfo f = info[sl];
        if constexpr (EPI_BUF > 0) {
          unsigned char* const wbuf = stages + NS * STAGE;
          constexpr int SP = RB + 4;
          const float* const stg = reinterpret_cast<const float*>(stages + sl * STAGE +
                                                                  (STG16 && f.n <= 16 ? STG16_OFF : 0) +
                                                                  (STG8 && f.n <= 8 ? STG8_OFF : 0));
          int nn = f.n;
          const int nb = min(nn, (int)(EPI_BUF_ROWS));
          const u32 bytes = (u32)(nb * (SP * 4));
          const u32 cb = smem_addr(wbuf + EPI_BUF - 16);
          group_sync(EPI_BAR, 64);
          [[maybe_unused]] float* gscr =
              reinterpret_cast<float*>(const_cast<u32*>(P.w2h)) + (size_t)blockIdx.x * (EPI_SCRATCH / 4);
          if (et == 0) {
            mbar_arrive_tx(cb, bytes);
            asm volatile(
                "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                    smem_addr(wbuf)),
                "r"(smem_addr(stg)), "r"(bytes), "r"(cb)
                : "memory");
            if (EPI_SPILL && nn > nb) {
              for (int t0 = nb; t0 < nn; t0 += nb) {
                const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
                asm volatile(
                    "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(gscr + (size_t)(t0 - nb) * SP),
                    "r"(smem_addr(stg + t0 * SP)), "r"(cbytes)
                    : "memory");
              }
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          }
          if constexpr (EPI_SPILL) {
            if (nn > nb) group_sync(EPI_BAR, 64);
          } else {
            if (nn > nb) {
              if (f.phase == 1)
                store_up_rows(P, f, stg, nb, 1 << 20, et);
              else
                store_down_rows(P, f, stg, nb, 1 << 20, et, tsplit);
            }
          }
          mbar_wait(cb, tmc_ph);
          tmc_ph ^= 1u;
          __syncwarp();
          if constexpr (BAR_SLOTS)
            nb_arrive(SLOT_BAR0 + sl, 96);
          else if (lane == 0)
            mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);
          const float* cpy = reinterpret_cast<const float*>(wbuf);
          if (f.phase == 1)
            store_up_rows(P, f, cpy, 0, nb, et);
          else
            store_down_rows(P, f, cpy, 0, nb, et, tsplit);
          if constexpr (EPI_SPILL)
            if (nn > nb) {
              if (et == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
              for (int t0 = nb; t0 < nn; t0 += nb) {
                const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
                group_sync(EPI_BAR, 64);
                if (et == 0) {
                  mbar_arrive_tx(cb, cbytes);
                  asm volatile(
                      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                          smem_addr(wbuf)),
                      "l"(gscr + (size_t)(t0 - nb) * SP), "r"(cbytes), "r"(cb)
                      : "memory");
                }
                mbar_sleep(cb, tmc_ph);
                tmc_ph ^= 1u;
                const float* ck = cpy - (size_t)t0 * SP;
                if (f.phase == 1)
                  store_up_rows(P, f, ck, t0, t0 + nb, et);
                else
                  store_down_rows(P, f, ck, t0, t0 + nb, et, tsplit);
              }
            }
        } else {
          store_staged(P, f, reinterpret_cast<const float*>(stages + sl * STAGE), et, 64, tsplit, e2yp);
          __syncwarp();
          if constexpr (BAR_SLOTS)
            nb_arrive(SLOT_BAR0 + sl, 96);
          else if (lane == 0)
            mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);
        }
        if (et == 0) {
          mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
          sinfo[j] = make_int2(f.phase, f.phase == 1 ? f.tile * 16 + f.rb * RB / 512 : f.tile);
        }
      } else if (et == 0) {
        mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
        sinfo[j] = make_int2(-1, 0);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive_n(smem_addr(&epi[j]), 4);
      ++q_sig;
      if (sl < 0) break;
    }
  }

  // EARLY: the first stages of the producer's first item, from its own bitmap of the first 32 tokens
  // before the routing tables exist; returns their count (0 if the item is not a gate/up one).
  DEVI static int issue_early_stages(const Params& P, u32 stage0, u32 bars0, u64 pol_w, u64 pol_x) {
    const int M = P.M;
    const int item = blockIdx.x;
    StageInfo* info = smem_at<StageInfo>(SM_INFO);
    const int lane = threadIdx.x & 31;
    int early = 0;
    u32 em = 0;
    if (lane < M) {
      const int4 v0 = reinterpret_cast<const int4*>(P.ids)[lane * 2],
                 v1 = reinterpret_cast<const int4*>(P.ids)[lane * 2 + 1];
      const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int e = ev[j] - P.local_start;
        em |= (unsigned)e < 32u ? 1u << e : 0u;
      }
    }
    u32 mybm = 0;
#pragma unroll
    for (int e = 0; e < 32; ++e) {
      const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);
      if (lane == e) mybm = b;
    }
    const int c = __popc(mybm), ntl = (c + T - 1) / T;
    int sc = c, stt = ntl;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, stt, d);
      if (lane >= d) {
        sc += a;
        stt += b;
      }
    }
    const int tot_t = __shfl_sync(0xffffffffu, stt, 31);
    const int ft_e = stt - ntl, off_e = sc - c;
    if (item < NRB1 * tot_t) {
      const int tile = item / NRB1, rb = item - tile * NRB1;
      const u32 own = __ballot_sync(0xffffffffu, ntl > 0 && ft_e <= tile && tile < ft_e + ntl);
      const int e = __ffs(own) - 1;
      const int c_e = __shfl_sync(0xffffffffu, c, e), ft = __shfl_sync(0xffffffffu, ft_e, e);
      const int p0 = __shfl_sync(0xffffffffu, off_e, e) + (tile - ft) * T;
      const u32 bme = __shfl_sync(0xffffffffu, mybm, e);
      const int kt = tile - ft, n = min(T, c_e - kt * T);
      const int r = (lane < M && ((bme >> lane) & 1u)) ? popc_below(bme, lane) - kt * T : -1;
      early = min(min(NS, ST1), EARLY_STAGES);
      const unsigned char* esrc = reinterpret_cast<const unsigned char*>(P.w13 + (size_t)e * (8192 * 512));
      const unsigned char* essrc = P.s13 + (size_t)e * (8192 * SRG);
      for (int st = 0; st < early; ++st) {
        const u32 full = bars0 + st * 8;
        if (lane == 0) {
          int4* fi = reinterpret_cast<int4*>(&info[st]);
          fi[0] = make_int4(item, 1, tile, rb);
          fi[1] = make_int4(0, st, st == ST1 - 1, n);
          fi[2] = make_int4(p0, e, 0, 0);
          mbar_arrive_tx(full, WB + SB + n * KST * 2);
        }
        __syncwarp();
        if (lane < KW * 2) {
          const int kw = lane >> 1;
          const size_t blk = (size_t)(st * KW + kw) * 512 + rb * RGS;
          if (lane & 1)
            bulk_g2s(stage0 + st * STAGE + WB + kw * RGS * SRG, essrc + blk * SRG, RGS * SRG, full, pol_w);
          else
            bulk_g2s(stage0 + st * STAGE + kw * RGS * 2048, esrc + blk * 2048, RGS * 2048, full, pol_w);
        }
        if (r >= 0 && r < n)
          bulk_g2s(stage0 + st * STAGE + WB + SB + r * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full,
                   pol_x);
      }
    }
    return early;
  }

  // ---- producer (warp 8)
  DEVI static void producer(const Params& P, int* CB, int* head, int* cnt1, int* cnt2, int ntiles, int total,
                            int tsplit, int psplit) {
    u64* bars = smem_at<u64>(SM_BARS);
    StageInfo* info = smem_at<StageInfo>(SM_INFO);
    int* scal = smem_at<int>(SM_SCAL);
    u64* rdy = smem_at<u64>(SM_RDY);
    u64* rtd = smem_at<u64>(SM_RTD);
    u64* plr = smem_at<u64>(SM_PLR);
    u64* eis = smem_at<u64>(SM_EIS);
    u32* bm = smem_at<u32>(SM_BM);
    int* wpre = smem_at<int>(SM_WPRE);
    int4* tiles = smem_at<int4>(SM_TILES);
    u16* pair_tok = smem_at<u16>(SM_PAIR_TOK);
    unsigned char* stages = smem + SM_STAGES;
    const int lane = threadIdx.x & 31;
    const u64 pol_w = policy_evict_first();
    const u64 pol_x = policy_evict_last();
    const u32 stage0 = smem_addr(stages), bars0 = smem_addr(bars);
    int it = 0;
    int item = 0;
    bool gathered = false, routed = false;
    // The first wave is static (CTA b takes item b); the queue hands out items from gridDim on.
    item = blockIdx.x;
    int early = 0;
    int nb_le = -1000;
    if constexpr (EARLY && !GATHER_X && !HAS_WGMMA)
      early = issue_early_stages(P, stage0, bars0, pol_w, pol_x);
    if constexpr (EARLY) {
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(eis));
    }
    if constexpr (EARLY) {
      if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
      __syncwarp();
      ntiles = scal[0];
      total = scal[2];
      tsplit = scal[4];
      psplit = scal[5];
      {
        CB = P.ctr + scal[14] * PAR_OFF;
        head = CB;
        cnt1 = CB + 8;
        cnt2 = CB + 8192;
      }
    }
    if constexpr (WARMUP) {
      if (item < total && early == 0) {
        int ph2, tl2, rb2, ks2, kss2;
        decode_item(item, ntiles, tsplit, NRB1, NRB2, KS2, KSX, ph2, tl2, rb2, ks2, kss2);
        if (lane == 0) {
          int4* fi = reinterpret_cast<int4*>(&info[0]);
          fi[0] = make_int4(-2, 1, tl2, 0);
          fi[1] = make_int4(0, 0, 1, tiles[tl2].z);
          fi[2] = make_int4(0, 0, 0, 0);
          mbar_arrive(smem_addr(&bars[0]));
        }
        __syncwarp();
        it = 1;
      }
    }
    for (;;) {
      if (item >= total) {
        const int s = it % NS;
        const u32 ph = (it / NS) & 1;
        if constexpr (BAR_SLOTS) {
          if (it >= NS) nb_sync(SLOT_BAR0 + s, it - NS == nb_le ? 96 : 288);
        }
        if (lane == 0) {
          if constexpr (!BAR_SLOTS) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
          info[s].item = -1;
          mbar_arrive(smem_addr(&bars[s]));
        }
        break;
      }
      int next;
      // The next item, claimed ahead so its latency hides behind this item.
      {
        if constexpr (KW == 2) {
          asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }"
                       : "=r"(next)
                       : "r"(lane), "l"(head)
                       : "memory");
        } else
          asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }"
                       : "=r"(next)
                       : "r"(lane), "l"(head)
                       : "memory");
      }
      int phase, tile, rb, ks, kss;
      decode_item(item, ntiles, tsplit, NRB1, NRB2, KS2, KSX, phase, tile, rb, ks, kss);
      const int nst = phase == 1 ? ST1 : ((kss == KSX ? 16 / (KW * KSX) : 16 / (KW * KS2)));
      const int4 tl = tiles[tile];
      const int e = tl.x, p0 = tl.y, n = tl.z;
      const int nrg_tot = phase == 1 ? 512 : 256;
      const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(phase == 1 ? P.w13 + (size_t)e * (8192 * 512)
                                                                                    : P.w2 + (size_t)e * (4096 * 512));
      const unsigned char* ssrc = phase == 1 ? P.s13 + (size_t)e * (8192 * SRG) : P.s2 + (size_t)e * (4096 * SRG);
      const int kc_item = phase == 1 ? 0 : ks * (kss == KSX ? 16 / KSX : 16 / KS2);
      const u16* xrow0 = nullptr;
      const u16* xrow1 = nullptr;
      u32 rmask = 0;
      // This lane's piece of every stage (the weights or scales of k chunk lane / 2): a source
      // advanced by one stage's k per stage and a fixed offset in the slot.
      const int pkw = lane >> 1;
      const bool pscl = lane & 1;
      const int crg = RGS, ckw = KW, crb = rb * RGS;
      const unsigned char* csrc = pscl ? ssrc + ((size_t)(kc_item + pkw) * nrg_tot + crb) * SRG
                                       : wsrc + ((size_t)(kc_item + pkw) * nrg_tot + crb) * 2048;
      using Step = typename type_if<BAR_SLOTS, u32, size_t>::type;
      Step cstep = (Step)ckw * nrg_tot * (pscl ? SRG : 2048);
      u32 cdst = pscl ? WB + pkw * crg * SRG : pkw * crg * 2048;
      u32 cbytes = pscl ? crg * SRG : crg * 2048;
      constexpr int LX0 = 2;  // lanes copying the weights and scales; lanes LX0.. the activations
      u32 ltx = 0;
      int lnl = 0;
      u32 lrdy = 0;
      if constexpr (BAR_SLOTS) {
        const bool wgl = HAS_WGMMA && (n + 7) / 8 >= WGMIN;
        lnl = LX0 + (wgl ? 4 : 1);
        ltx = WB + SB + (wgl ? 4 * ((n + 7) & ~7) * 128 : n * XP);
        if (lane >= LX0) {
          const int c = (lane - LX0) & 3;
          const unsigned char* xb =
              reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) + (size_t)tile * (16 / KW) * T * XP;
          if (wgl) {
            csrc = xb + ((size_t)(kc_item * 4 + c) * T) * 128;
            cstep = KW * 4 * T * 128;
            cdst = WB + SB + c * T * 128;
            cbytes = ((n + 7) & ~7) * 128;
          } else {
            csrc = xb + (size_t)(kc_item / KW) * T * XP;
            cstep = T * XP;
            cdst = WB + SB;
            cbytes = n * XP;
          }
        }
      }
      const bool xdir = X_DIRECT && item == (int)blockIdx.x && phase == 1 && !(HAS_WGMMA && (n + 7) / 8 >= WGMIN);
      if (xdir) {
        if (lane == 0) mbar_sleep(smem_addr(plr), 0);
        __syncwarp();
        if (lane < n) xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
      }
      if constexpr (BAR_SLOTS) lrdy = phase == 1 && gathered && !xdir ? 0xffffffffu : 0u;
      int st_first = 0;
      if (BITMAP_START && X_DIRECT && item == (int)blockIdx.x && phase == 1) {
        if (xdir) {
          st_first = NS;
          it += NS;
          csrc += NS * cstep;
        }
      }
      for (int st = st_first; st < nst; ++st, ++it) {
        u32 nb_was = 0;
        if constexpr (BAR_SLOTS) {
          nb_was = it - NS == nb_le;
          if (st == nst - 1) nb_le = it;
        }
        if (it < early) {
          if constexpr (GATHER_X) {
            if (!gathered) {
              if (lane == 0) {
                while (ld_acquire(CB + 3) < (int)gridDim.x) {}
                fence_async_global();
              }
              __syncwarp();
              gathered = true;
            }
            const int se = it % NS;
            const u32 fulle = bars0 + se * 8, sbe = stage0 + se * STAGE;
            const unsigned char* xre = reinterpret_cast<const unsigned char*>(P.xs) + (size_t)tile * (16 / KW) * T * XP;
            if (HAS_WGMMA && (n + 7) / 8 >= WGMIN) {
              if (lane < 4)
                bulk_g2s(sbe + WB + SB + lane * T * 128, xre + ((size_t)(st * KW * 4 + lane) * T) * 128,
                         ((n + 7) & ~7) * 128, fulle, pol_x);
            } else if (lane == 0) {
              bulk_g2s(sbe + WB + SB, xre + (size_t)st * T * XP, n * XP, fulle, pol_x);
            }
          }
          csrc += cstep;
          continue;
        }
        const int s = it % NS;
        const u32 ph = (it / NS) & 1;
        unsigned char* sbase = stages + s * STAGE;
        const u32 full = bars0 + s * 8;
        const int kc0 = kc_item + st * KW;
        if constexpr (BAR_SLOTS) {
          if ((lrdy >> kc0) & 1) {
            if (it >= NS) nb_sync(SLOT_BAR0 + s, nb_was ? 96 : 288);
            if (lane == 0) {
              if (st == 0 || st == nst - 1) {
                int4* fi = reinterpret_cast<int4*>(&info[s]);
                fi[0] = make_int4(item, phase, tile, rb);
                fi[1] = make_int4(ks, st, st == nst - 1, n);
                fi[2] = make_int4(p0, e, 0, 0);
              }
              mbar_arrive_tx(full, ltx);
            }
            __syncwarp();
            if (lane < LX0)
              bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_w);
            else if (lane < lnl)
              bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_x);
            csrc += cstep;
            continue;
          }
        }
        if constexpr (BAR_SLOTS) {
          if (it >= NS) nb_sync(SLOT_BAR0 + s, nb_was ? 96 : 288);
        }
        constexpr bool ALL_LANES_WAIT = RW != 4 && NT == 4;
        if constexpr (!BAR_SLOTS && ALL_LANES_WAIT) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
        if (lane == 0) {
          if constexpr (!BAR_SLOTS && !ALL_LANES_WAIT) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
          if (X_DIRECT_WAIT && it == 0) mbar_sleep(smem_addr(eis), 0);
          {
            int4* fi = reinterpret_cast<int4*>(&info[s]);
            fi[0] = make_int4(item, phase, tile, rb);
            fi[1] = make_int4(ks, st, st == nst - 1, n);
            fi[2] = make_int4(p0, e, 0, 0);
          }
          const bool wgt = HAS_WGMMA && (n + 7) / 8 >= WGMIN;
          mbar_arrive_tx(
              full,
              WB + SB + (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || (GATHER_X && !xdir) ? n * XP : n * KST * 2)));
        }
        __syncwarp();
        if (lane < ckw * 2) bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_w);
        csrc += cstep;
        if (phase == 2) {
          u32 need = ((1u << KW) - 1u) << kc0;
          if ((rmask & need) != need) {
            const bool ok = lane < 16 && ld_acquire(&cnt1[tile * 16 + lane]) >= UP_PER_KCHUNK;
            rmask = __ballot_sync(0xffffffffu, ok);
            if constexpr (BAR_SLOTS) lrdy = rmask;
            if (lane == 0) fence_async_global();
          }
          if (lane == 0 && (rmask & need) != need) {
            for (int kw = 0; kw < KW; ++kw)
              while (ld_acquire(&cnt1[tile * 16 + kc0 + kw]) < UP_PER_KCHUNK) {}
            fence_async_global();
          }
          __syncwarp();
        }
        if (xdir) {
          if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);
        } else if (phase == 2 || GATHER_X) {
          if (phase == 1 && !gathered) {
            if constexpr (RW != 4 && NT == 4) {
              while (!__all_sync(0xffffffffu, ld_acquire(CB + 3) >= (int)gridDim.x)) {}
              if (lane == 0) {
                fence_async_global();
              }
              __syncwarp();
            } else {
              if (lane == 0) {
                while (ld_acquire(CB + 3) < (int)gridDim.x) {}
                fence_async_global();
              }
              __syncwarp();
            }
            gathered = true;
            if constexpr (BAR_SLOTS) lrdy = 0xffffffffu;
          }
          const unsigned char* xreg =
              reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) + (size_t)tile * (16 / KW) * T * XP;
          if (HAS_WGMMA && (n + 7) / 8 >= WGMIN) {
            if (lane < 4)
              bulk_g2s(smem_addr(sbase + WB + SB + lane * T * 128), xreg + ((size_t)(kc0 * 4 + lane) * T) * 128,
                       ((n + 7) & ~7) * 128, full, pol_x);
          } else if (lane == 0) {
            bulk_g2s(smem_addr(sbase + WB + SB), xreg + (size_t)(kc0 / KW) * T * XP, n * XP, full, pol_x);
          }
        } else {
          if (st == 0 || (early > 0 && it == early)) {
            if (!routed) {
              if (lane == 0) mbar_sleep(smem_addr(rdy), 0);
              __syncwarp();
              routed = true;
            }
            if (lane < n) xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
            if (lane + 32 < n) xrow1 = P.x + (size_t)pair_tok[p0 + lane + 32] * 4096;
          }
          if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);
          if (xrow1) bulk_g2s(smem_addr(sbase + WB + SB + (lane + 32) * XP), xrow1 + kc0 * 256, KST * 2, full, pol_x);
        }
      }
      item = (int)gridDim.x + __shfl_sync(0xffffffffu, next, 0);
    }
  }

  // The ring's, signal and epilogue queue mbarriers (one thread).
  DEVI static void init_barriers() {
    u64* bars = smem_at<u64>(SM_BARS);
    u64* epi = smem_at<u64>(SM_EPI);
    u64* sfree = smem_at<u64>(SM_SFREE);
    u64* rdy = smem_at<u64>(SM_RDY);
    u64* rtd = smem_at<u64>(SM_RTD);
    u64* plr = smem_at<u64>(SM_PLR);
    u64* eis = smem_at<u64>(SM_EIS);
    u64* aq_full = smem_at<u64>(SM_AQ_FULL);
    unsigned char* stages = smem_at<unsigned char>(SM_STAGES);
    for (int s = 0; s < NS; ++s) {
      mbar_init(smem_addr(&bars[s]), 1);
      mbar_init(smem_addr(&bars[NS + s]), 8);
    }
    for (int s = 0; s < NSIG; ++s) {
      mbar_init(smem_addr(&epi[s]), 8);
      mbar_init(smem_addr(&sfree[s]), 1);
    }
    if constexpr (ASYNC_EPI)
      for (int s = 0; s < NS; ++s) mbar_init(smem_addr(&aq_full[s]), 8);
    if constexpr (EPI_BUF > 0) mbar_init(smem_addr(stages + NS * STAGE + 0 + EPI_BUF - 16), 1);
    if constexpr (SEP_EPI) {
      mbar_init(smem_addr(&aq_full[0]), 8);
      mbar_init(smem_addr(&aq_full[1]), 8);
      mbar_init(smem_addr(&aq_full[2]), 2);
      mbar_init(smem_addr(&aq_full[3]), 2);
    }
    mbar_init(smem_addr(rdy), 1);
    mbar_init(smem_addr(rtd), 1);
    mbar_init(smem_addr(eis), 1);
    mbar_init(smem_addr(plr), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    fence_async_shared();
  }
};

template <int RW, int NT, int KS2, int NS, int MW>
DEVI void moe_body(const Params& P) {
  // constexpr copies of the switches: NVRTC 13.0 emits different code for this body without them.
  using C = MoeKernel<RW, NT, KS2, NS, MW>;
  constexpr int KW = C::KW, RB = C::RB, RGS = C::RGS, KST = C::KST, T = C::T, XP = C::XP, WB = C::WB, WGMIN = C::WGMIN,
      SRG = C::SRG, SB = C::SB, XB = C::XB, STAGE = C::STAGE, STG16_OFF = C::STG16_OFF, NRB1 = C::NRB1,
      NRB2 = C::NRB2, ST1 = C::ST1, MAXP = C::MAXP, MAXT = C::MAXT, KSX = C::KSX, SEP_BUFS = C::SEP_BUFS,
      SEP_STRIDE = C::SEP_STRIDE, SEP_BYTES = C::SEP_BYTES, SEP_INFO = C::SEP_INFO, NSIG = C::NSIG,
      ROUTE_BYTES = C::ROUTE_BYTES, RPAD = C::RPAD, PAR_OFF = C::PAR_OFF, PAR_WORD = C::PAR_WORD;
  constexpr bool SCHED_TWEAK = C::SCHED_TWEAK;
  constexpr bool WARMUP = C::WARMUP, ASYNC_EPI = C::ASYNC_EPI, NT8_ASYNC = C::NT8_ASYNC,
      HAS_WGMMA = C::HAS_WGMMA, STG16 = C::STG16, DOWN_SUMSQ = C::DOWN_SUMSQ, SEP_EPI = C::SEP_EPI,
      EARLY = C::EARLY, GATHER_X = C::GATHER_X, GATHER_CP = C::GATHER_CP;

  u64* bars = reinterpret_cast<u64*>(smem);
  u64* epi = reinterpret_cast<u64*>(smem + 64);
  u64* sfree = reinterpret_cast<u64*>(smem + 96);
  StageInfo* info = reinterpret_cast<StageInfo*>(smem + 128);
  int2* sinfo = reinterpret_cast<int2*>(smem + 320);
  int* scal = reinterpret_cast<int*>(smem + 352);
  int* ftile = reinterpret_cast<int*>(smem + 416);
  int* off = reinterpret_cast<int*>(smem + 544);
  u64* rdy = reinterpret_cast<u64*>(smem + 672);
  u64* rtd = reinterpret_cast<u64*>(smem + 688);
  u64* plr = reinterpret_cast<u64*>(smem + 752);
  u64* eis = reinterpret_cast<u64*>(smem + 696);
  float* gsm = reinterpret_cast<float*>(smem + 768);
  u64* aq_full = reinterpret_cast<u64*>(smem + 704);
  int* aq_slot = reinterpret_cast<int*>(smem + 736);
  u32* bm = reinterpret_cast<u32*>(smem + 1024);
  int* wpre = reinterpret_cast<int*>(bm + 32 * MW);
  int4* tiles = reinterpret_cast<int4*>(wpre + 32 * MW);
  u16* pair_tok = reinterpret_cast<u16*>(tiles + MAXT);
  signed char* lid = reinterpret_cast<signed char*>(pair_tok + MAXP);
  unsigned char* stages = smem + (1024 + ROUTE_BYTES + (2 * RPAD + 127) / 128 * 128 + 1023) / 1024 * 1024;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int M = P.M;

  // ---- routing (every CTA)
  int par_r = 0;
  if (tid == 0) par_r = __ldcg(P.ctr + PAR_WORD);
  int ypar_r = 0;
  if (C::YPART_PARITY && tid == 0) ypar_r = __ldcg(P.ctr + PAR_WORD + 1);
  int* CB = P.ctr;
  // The routing ids (this thread's first token) and global scales load before the barriers below, so the two cold
  // HBM round trips overlap; the scales reach shared memory after the bitmaps (first read in an epilogue, us later).
  int4 hv0 = make_int4(0, 0, 0, 0), hv1 = hv0;
  {
    const int t = warp * 32 + lane;
    if (t < M && (warp < 8 || !EARLY)) {
      hv0 = reinterpret_cast<const int4*>(P.ids)[t * 2];
      hv1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1];
    }
  }
  const float hgs = tid < 64 ? (tid < 32 ? P.gs13[tid] : P.gs2[tid - 32]) * (C::GS_SCALE_LATE ? 1.f : 256.f) : 0.f;
  for (int i = tid; i < 32 * MW; i += blockDim.x) bm[i] = 0u;
  if (tid == (KW == 1 ? 352 : 0)) {
    C::init_barriers();
  }
  __syncthreads();
  // EARLY (bs 1): routing runs on warps 0-7 (named barriers), not awaited by the producer warpgroup; else
  // every warp.
  if (warp < 8 || !EARLY) {
    // Per-expert token bitmaps without atomics: a warp per 32 tokens (one word), a lane's expert mask, 32 ballots.
    for (int t0 = warp * 32; t0 < MW * 32; t0 += (EARLY ? 8 : 12) * 32) {
      const int t = t0 + lane;
      u32 em = 0;
      if (t < M) {
        int4 v0 = hv0, v1 = hv1;
        if (t0 != warp * 32) {
          v0 = reinterpret_cast<const int4*>(P.ids)[t * 2];
          v1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1];
        }
        const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int e = ev[j] - P.local_start;
          const bool loc = (unsigned)e < 32u;
          lid[t * 8 + j] = loc ? (signed char)e : (signed char)-1;
          em |= loc ? 1u << e : 0u;
        }
      }
      u32 mine = 0;
      {
        u32 x = em;
#pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
          const u32 m = j == 16
                            ? 0x0000ffffu
                            : (j == 8 ? 0x00ff00ffu : (j == 4 ? 0x0f0f0f0fu : (j == 2 ? 0x33333333u : 0x55555555u)));
          const u32 y = __shfl_xor_sync(0xffffffffu, x, j);
          x = (lane & j) ? ((x & ~m) | ((y >> j) & m)) : ((x & m) | ((y & m) << j));
        }
        mine = x;
      }
      bm[lane * MW + (t0 >> 5)] = mine;
    }
    if (tid < 64) gsm[tid] = C::GS_SCALE_LATE ? hgs * 256.f : hgs;
    if (tid == 0) scal[14] = par_r;
    if (C::YPART_PARITY && tid == 0) scal[11] = ypar_r;
    if constexpr (EARLY)
      consumer_sync();
    else
      __syncthreads();
    {
      const int par = scal[14];
      CB = P.ctr + par * PAR_OFF;
      int* OB = P.ctr + (1 - par) * PAR_OFF;
      for (int i = blockIdx.x * (EARLY ? 256 : (int)blockDim.x) + tid; i < 8192 + 256;
           i += (int)gridDim.x * (EARLY ? 256 : (int)blockDim.x))
        OB[i] = 0;
      if (!C::SIG_PARITY && (EARLY ? tid == 32 : (warp == 9 && lane == 0))) {
        if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - par);
      }
    }
    if constexpr (C::BITMAP_START) {
      if (warp == 8) {
        asm volatile("bar.arrive 2, 384;" ::: "memory");
        issue_first_stages(bm, P.w13, P.s13, P.x, M, reinterpret_cast<unsigned char*>(info), smem_addr(stages),
                           smem_addr(bars), (int)blockIdx.x, NRB1, NS, STAGE, WB, SB, SRG, RGS, XP,
                           HAS_WGMMA ? 8 * (WGMIN - 1) : 32);
      }
    }
    if (warp == 0) {
      int c = 0;
      for (int w = 0; w < MW; ++w) {
        wpre[lane * MW + w] = c;
        c += __popc(bm[lane * MW + w]);
      }
      const int nt = (c + T - 1) / T;
      // Largest experts first (load balance), except single-group tiles: about equal, index order saves ranking
      // latency.
      int rank = lane;
      if constexpr (NT > 1 && !EARLY) {
        {
          u32 gtm = 0u, eqm = 0xffffffffu;
#pragma unroll
          for (int b = 9; b >= 0; --b) {
            const bool one = (c >> b) & 1;
            const u32 B = __ballot_sync(0xffffffffu, one);
            if (one)
              eqm &= B;
            else {
              gtm |= eqm & B;
              eqm &= ~B;
            }
          }
          rank = __popc(gtm) + popc_below(eqm, lane);
        }
        if constexpr (NT >= 8 && MW <= 8) {
          const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
          {
            const int m = nz - min((int)(5), nz);
            if (rank < m) rank = rank < (m + 1) / 2 ? 2 * rank : 2 * (m - 1 - rank) + 1;
          }
        }
      }
      int2* rk = reinterpret_cast<int2*>(tiles);
      rk[rank] = make_int2(c, nt);
      __syncwarp();
      const int2 mine = rk[lane];
      int sc = mine.x, st = mine.y;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, st, d);
        if (lane >= d) {
          sc += a;
          st += b;
        }
      }
      __syncwarp();
      rk[lane] = make_int2(sc - mine.x, st - mine.y);
      __syncwarp();
      const int2 ex = rk[rank];
      const int o = ex.x, to = ex.y;
      __syncwarp();
      ftile[lane] = to;
      off[lane] = o;
      for (int k = 0; k < nt; ++k)
        tiles[to + k] =
            make_int4(lane, o + k * T, min(T, c - k * T), C::YPART_PARITY ? o + k * T + scal[11] * MAXP : 0);
      int tot_t = nt, tot_p = c;
      for (int s = 16; s > 0; s >>= 1) {
        tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);
        tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);
      }
      __syncwarp();
      if (lane == 0) {
        // The queue's last down items, rounded up to tiles: 0.75 / 1.0 / 0.6 (NT = 8) x gridDim.x, split KSX ways in k
        // so the CTAs finish together. Layer benchmark: 0.75 +0.5% at 8 tokens; 1.5 no better than 1.0 at 32; for
        // NT = 8, 0.75 measured 0.1-0.2% above 0.6 at 32-256 tokens in one job. Safe to re-tune.
        const int nspl = min(tot_t, (int)ceilf((NT >= 8 ? 0.6f : (KW > 1 ? 0.75f : 1.0f)) * gridDim.x / (NRB2 * KS2)));
        const int tsplit = tot_t - nspl;
        scal[0] = tot_t;
        scal[1] = NRB1 * tot_t;
        scal[2] = NRB1 * tot_t + NRB2 * KS2 * tsplit + NRB2 * KSX * nspl;
        scal[3] = tot_p;
        scal[4] = tsplit;
        scal[5] = nspl > 0 ? tiles[tsplit].y : tot_p;
        if (C::YPART_PARITY && blockIdx.x == 0) {
          P.ctr[PAR_WORD + 2 + 2 * scal[11]] = scal[5];
          P.ctr[PAR_WORD + 3 + 2 * scal[11]] = tot_p;
        }
      }
    }
    if constexpr (C::BITMAP_START) {
      if (warp != 8) asm volatile("bar.sync 2, 384;" ::: "memory");
    } else if constexpr (EARLY)
      consumer_sync();
    else
      __syncthreads();
    if (tid == 0) mbar_arrive(smem_addr(rtd));
  }
  // The rest of routing (pair list, gather) runs on the consumer warps: the producer warpgroup
  // leaves now, so the first item's weights stream meanwhile; rdy releases the activation copies.
  if (warp < 8) {
    if constexpr (KW == 1) {
#pragma unroll 1
      for (int i0 = tid; i0 < M * 8; i0 += 1024) {
        int ev[4], pv[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) ev[u] = i0 + 256 * u < M * 8 ? (int)lid[i0 + 256 * u] : -1;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int t = (i0 + 256 * u) >> 3;
          pv[u] = 0;
          if (ev[u] >= 0) {
            const u32 word = bm[ev[u] * MW + (t >> 5)];
            pv[u] = off[ev[u]] + wpre[ev[u] * MW + (t >> 5)] + popc_below(word, t & 31);
          }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
          if (ev[u] >= 0) pair_tok[pv[u]] = (u16)((i0 + 256 * u) >> 3);
      }
    } else
      for (int i = tid; i < M * 8; i += 256) {
        const int e = lid[i];
        if (e >= 0) {
          const int t = i >> 3;
          const u32 word = bm[e * MW + (t >> 5)];
          const int p = off[e] + wpre[e * MW + (t >> 5)] + popc_below(word, t & 31);
          pair_tok[p] = (u16)t;
        }
      }
    consumer_sync();
    if constexpr (GATHER_CP) {
      if (tid == 0) mbar_arrive(smem_addr(plr));
    } else if constexpr (GATHER_X) {
      if (C::X_DIRECT && tid == 0) mbar_arrive(smem_addr(plr));
      {
        const int nz = (scal[3] - scal[5]) * 1024;
        const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;
        float4* yz = reinterpret_cast<float4*>(P.ypart + (size_t)scal[5] * 4096);
        for (int i = zb + tid; i < ze; i += 256) yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      // This CTA's share of the pairs: their activation rows, gathered into the gate/up GEMM's
      // stage-major layout [tile][stage][T rows][XP bytes]; then count this CTA done.
      const int np_all = scal[3];
      const int pb = np_all * (int)blockIdx.x / (int)gridDim.x;
      const int pe = np_all * ((int)blockIdx.x + 1) / (int)gridDim.x;
      // Rows in groups of 4: every load of the group is issued before any store, so the rows'
      // HBM latencies overlap (the compiler cannot reorder loads of x past stores to xs).
      int tile = 0;
      for (int pg = pb; pg < pe; pg += 4) {
        uint4 val[4][2];
        int tl[4], ri[4];
        bool wg[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int p = pg + r;
          tl[r] = 0;
          ri[r] = 0;
          wg[r] = false;
          if (p < pe) {
            while (tile + 1 < scal[0] && tiles[tile + 1].y <= p) ++tile;
            tl[r] = tile;
            ri[r] = p - tiles[tile].y;
            wg[r] = HAS_WGMMA && (tiles[tile].z + 7) / 8 >= WGMIN;
            const u16* srow = P.x + (size_t)pair_tok[p] * 4096;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int ch = tid + 256 * h;
              if (wg[r]) {
                const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri[r] & 7);
                u32 v[4];
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2) {
                  const int qp = lc * 8 + e2 * 2;
                  const int jj = qp >> 4, pp = qp & 15;
                  const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);
                  v[e2] = __ldg(reinterpret_cast<const unsigned int*>(srow + k));
                }
                val[r][h] = make_uint4(v[0], v[1], v[2], v[3]);
              } else {
                val[r][h] = __ldg(reinterpret_cast<const uint4*>(srow) + ch);
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          if (pg + r < pe) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int ch = tid + 256 * h;
              if (wg[r]) {
                const int c64 = ch >> 3, pc = ch & 7;
                u16* dtile = P.xs + (size_t)tl[r] * (16 / KW) * T * XP / 2;
                uint4 vv = val[r][h];
                *reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri[r]) * 64 + pc * 8) = vv;
              } else {
                unsigned char* dst =
                    reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tl[r] * (16 / KW) * T + ri[r]) * XP;
                const int st = ch / (KST / 8), w = ch - st * (KST / 8);
                uint4 vv = val[r][h];
                *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = vv;
              }
            }
          }
        }
      }
      consumer_sync();
    }
    if (tid == 0) mbar_arrive(smem_addr(rdy));
  }
  int ntiles = 0, total = 0, tsplit = 0, psplit = 0;
  if constexpr (C::BITMAP_START) {
    if (warp == 8) {
      if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
      __syncwarp();
    }
  }
  if (warp < 8 || !EARLY) {
    ntiles = scal[0];
    total = scal[2];
    tsplit = scal[4];
    psplit = scal[5];
  }
  int* head = CB;
  int* cnt1 = CB + 8;
  int* cnt2 = CB + 8192;
  // Registers move from the producer warpgroup (warps 8-11) to the two consumer warpgroups.
  if (warp >= 8) {
    // The launch gives 168 registers per thread (384 threads), so the producer warpgroup's release must cover the
    // consumers' increase: 128 (168 - 72) >= 256 (216 - 168).
    asm volatile("setmaxnreg.dec.sync.aligned.u32 72;" ::: "memory");
    // The late start of LATE_START_NS: %globaltimer_lo, nominally in ns.
    if (RW == 4 && NT == 1 && warp >= 9) {
      const u32 t0 = gtimer();
      while ((int)(gtimer() - t0) < (C::LATE_START_NS)) {}
    }
    if constexpr (GATHER_CP) {
      if (warp >= 9) {
        // This CTA's share of the pairs' activation rows: cp.async (16 B per thread and chunk, no registers held)
        // into the x regions of slots 1..NS-1 (RPS rows of 8 KB each), then per row the stage-major layout
        // (wgmma tiles: swizzled K-major BF16) stored from shared memory; then the CTA counts itself gathered.
        constexpr int RPS = XB / 8192, CAP = RPS * (NS - 1);
        const int gt = tid - 288;
        if (lane == 0) mbar_sleep(smem_addr(plr), 0);
        __syncwarp();
        const int np_all = scal[3];
        const int pb = np_all * (int)blockIdx.x / (int)gridDim.x;
        const int pe = np_all * ((int)blockIdx.x + 1) / (int)gridDim.x;
        const int ntl_all = scal[0];
        int tile = 0;
        for (int q0 = pb; q0 < pe; q0 += CAP) {
          const int nr = min(CAP, pe - q0);
          for (int i = gt; i < nr * 512; i += 96) {
            const int r = i >> 9, ch = i & 511;
            const u32 dst = smem_addr(stages + (1 + r / RPS) * STAGE + WB + SB + (r % RPS) * 8192 + ch * 16);
            const u16* src = P.x + (size_t)pair_tok[q0 + r] * 4096 + ch * 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
          }
          asm volatile("cp.async.commit_group;" ::: "memory");
          asm volatile("cp.async.wait_group 0;" ::: "memory");
          group_sync(3, 96);
          for (int r = 0; r < nr; ++r) {
            const int p = q0 + r;
            while (tile + 1 < ntl_all && tiles[tile + 1].y <= p) ++tile;
            const int ri = p - tiles[tile].y;
            const bool wg = HAS_WGMMA && (tiles[tile].z + 7) / 8 >= WGMIN;
            const unsigned char* srow = stages + (1 + r / RPS) * STAGE + WB + SB + (r % RPS) * 8192;
            for (int ch = gt; ch < 512; ch += 96) {
              if (wg) {
                if constexpr (RW == 8 && KW == 1 && NT == 8 && MW == 8) {
                  uint4 vv = *reinterpret_cast<const uint4*>(srow + ch * 16);
                  const int c64 = ch >> 3, pc = ch & 7;
                  u16* dtile = P.xs + (size_t)tile * (16 / KW) * T * XP / 2;
                  u32* drow = reinterpret_cast<u32*>(dtile + ((size_t)c64 * T + ri) * 64);
                  const u32 v[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
                  for (int j = 0; j < 4; ++j)
                    drow[(((4 * (pc & 1) + j) ^ (ri & 7)) * 4) + (pc >> 1)] = v[j];
                } else {
                const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri & 7);
                u32 v[4];
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2) {
                  const int qp = lc * 8 + e2 * 2;
                  const int jj = qp >> 4, pp = qp & 15;
                  const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);
                  v[e2] = *reinterpret_cast<const u32*>(srow + k * 2);
                }
                u16* dtile = P.xs + (size_t)tile * (16 / KW) * T * XP / 2;
                *reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri) * 64 + pc * 8) =
                    make_uint4(v[0], v[1], v[2], v[3]);
                }
              } else {
                unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tile * (16 / KW) * T + ri) * XP;
                const int st = ch / (KST / 8), w = ch - st * (KST / 8);
                uint4 vv = *reinterpret_cast<const uint4*>(srow + ch * 16);
                *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = vv;
              }
            }
          }
          group_sync(3, 96);
        }
        {
          const int nz = (scal[3] - scal[5]) * 1024;
          const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;
          float4* yz = reinterpret_cast<float4*>(P.ypart + (size_t)scal[5] * 4096);
          for (int i = zb + gt; i < ze; i += 96) yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
          group_sync(3, 96);
        }
        fence_async_shared();
        if (gt == 0) {
          red_release_add(CB + 3, 1);
        }
      }
    }
    if (warp >= 10) {
      C::epilogue_warps(P, tsplit);
      return;
    }
  if (warp == 8) {
    C::producer(P, CB, head, cnt1, cnt2, ntiles, total, tsplit, psplit);
    return;
  }

  if (warp == 9) {
    C::signaler(P, CB, cnt1, cnt2);
    return;
  }
  return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");
  if constexpr (EARLY) mbar_wait(smem_addr(eis), 0);

  // ---- consumers
  const int kw = warp % KW, rw = warp / KW;
  int q_epi = 0;
  const int g = lane >> 2, tig = lane & 3;
  // Staging index (floats, row stride sp) of accumulator [a][b][c]: token kw * T + 8 b + 2 tig + (c & 1), row
  // 16 (2 rw + a) + g + 8 (c >> 1) of the warp's row-group pair.
  auto acc_at = [&](int a, int b, int c, int sp) {
    return (kw * T + b * 8 + 2 * tig + (c & 1)) * sp + 16 * (2 * rw + a) + g + 8 * (c >> 1);
  };
  float acc[2][NT][4], acc2[2][NT][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc[a][b][c] = 0.f;
        acc2[a][b][c] = 0.f;
      }
  if constexpr (DOWN_SUMSQ && NT == 1) {
    float4* nw1s4 = reinterpret_cast<float4*>(stages + NS * STAGE);
    for (int i = tid; i < 1024; i += 256) nw1s4[i] = reinterpret_cast<const float4*>(P.nw1)[i];
  }
  int it = 0;
  if constexpr (C::SAME_SHAPE_RUNS) {
    int s = 0, qm = 0;
    u32 ph = 0;
    StageInfo f;
    mbar_wait(smem_addr(&bars[0]), 0);
    f = info[0];
    int nst = (WARMUP && f.item == -2)
                  ? 1
                  : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / (KW * KSX) : 16 / (KW * KS2)));
// SAME_SHAPE_RUNS: macros instantiated per token-group count K (100 + groups for wgmma items), textual because
// as template functions they compile to different code. IL_STAGES: the item's stages; IL_END: its accumulators into
// its held slot, queued for the epilogue warps; IL_ZERO: clear them; IL_NEXT: the next slot's record; IL_PATH:
// items while they keep K groups.
#define IL_STAGES(K) \
    DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr; \
    if constexpr ((K) < 100) ds_czero(ds_cr); \
    for (int st = 0; st < nst; ++st) { \
      if (st > 0) {  /* the previous stage's release and this stage's wait */ \
        nb_arrive(C::SLOT_BAR0 + s, 288); \
        if (++s == NS) { s = 0; ph ^= 1; } \
        mbar_wait(smem_addr(&bars[s]), ph); \
      } \
      const unsigned char* sbase = stages + s * STAGE; \
      const unsigned char* wbase = sbase + ((kw * RGS + rw * 2) * 2048 + lane * 16); \
      const unsigned char* sclb = sbase + (WB + (kw * RGS + rw * 2) * SRG + lane * 12); \
      if constexpr ((K) >= 100) stage_compute_wg<NT, (K) - 100>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T); \
      else stage_ds<ds_code(RW, KW, NT, (K), MW) == 2, NT, (K)>( \
          acc, acc2, wbase, sclb, sbase + (WB + SB + g * XP + kw * 512 + tig * 32), XP, ds_cr); \
      __syncwarp(); \
    } \
    if constexpr ((K) < 100) ds_flush<ds_code(RW, KW, NT, (K), MW) == 2, NT, (K)>(acc, acc2, ds_cr);
#define IL_ZERO(KN)  /* all NT groups: the wgmma stages pin every group (pin_acc) */ \
    _Pragma("unroll") for (int a = 0; a < 2; ++a) \
      _Pragma("unroll") for (int b = 0; b < NT; ++b) \
        _Pragma("unroll") for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
#define IL_END(KN) \
    { \
      constexpr int SP = RB + 4; \
      float* stg = reinterpret_cast<float*>(stages + s * STAGE + ((KN) <= 2 ? STG16_OFF : 0)); \
      if constexpr ((KN) > 2) consumer_sync();  /* every warp is done reading the slot */ \
      _Pragma("unroll") for (int b = 0; b < (KN); ++b) \
        _Pragma("unroll") for (int a = 0; a < 2; ++a) \
          _Pragma("unroll") for (int c = 0; c < 4; ++c) \
            stg[acc_at(a, b, c, SP)] = acc[a][b][c]; \
      fence_async_shared(); \
      __syncwarp(); \
      if (warp == 0 && lane == 0) aq_slot[qm] = s; \
      if (lane == 0) mbar_arrive(smem_addr(&aq_full[qm])); \
      { if (++qm == NS) qm = 0; } \
    }
#define IL_NST() (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / (KW * KSX) : 16 / (KW * KS2)))
#define IL_SAME(KN) ((f.item >= 0 && ((f.n + 7) >> 3) == (KN)))
#define IL_NEXT() \
      if (++s == NS) { s = 0; ph ^= 1; } \
      mbar_wait(smem_addr(&bars[s]), ph); \
      f = info[s];
#define IL_PATH(K) \
    { \
      constexpr int KN = (K) >= 100 ? (K) - 100 : (K); \
      bool wm = warm; \
      for (;;) { \
        IL_STAGES(K) \
        if (wm) {  /* warm-up stage: results dropped (its slot was released at the top) */ \
          _Pragma("unroll") for (int a = 0; a < 2; ++a) \
            _Pragma("unroll") for (int b = 0; b < NT; ++b) \
              _Pragma("unroll") for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; } \
          __syncwarp(); \
          IL_NEXT() \
        } else {  /* the next record first, then the held slot's item end */ \
          int sn = s + 1; \
          u32 phn = ph; \
          if (sn == NS) { sn = 0; phn ^= 1; } \
          StageInfo fn; \
          bool rd = true; \
          rd = mbar_test(smem_addr(&bars[sn]), phn); \
          if (rd) fn = info[sn]; \
          IL_END(KN) \
          IL_ZERO(KN) \
          { if (!rd) { mbar_wait(smem_addr(&bars[sn]), phn); fn = info[sn]; } } \
          s = sn; ph = phn; f = fn; \
        } \
        wm = false; \
        nst = IL_NST(); \
        if (!IL_SAME(KN)) break; \
      } \
    }
    for (;;) {
      const bool warm = WARMUP && f.item == -2;
      if (f.item < 0 && !warm) {
        __syncwarp();
        if (warp == 0 && lane == 0) aq_slot[qm] = -1;
        if (lane == 0) mbar_arrive(smem_addr(&aq_full[qm]));
        break;
      }
      if (warm) nb_arrive(C::SLOT_BAR0 + s, 288);
      const int ntl = (f.n + 7) >> 3;
      if (ntl >= WGMIN) {
        switch (ntl) {
          case 3: IL_PATH(103) break;
          case 4: IL_PATH(104) break;
          case 5: IL_PATH(105) break;
          case 6: IL_PATH(106) break;
          case 7: IL_PATH(107) break;
          default: IL_PATH(108) break;
        }
      } else {
        switch (ntl) {
          case 1: IL_PATH(1) break;
          default: IL_PATH(2) break;
        }
      }
    }
  } else
  for (;;) {
    int s, ntl;
    u32 ph;
    StageInfo f;
    // Stage info read and dispatched once per item, except KW = 1 with a k split (the per-stage loop measures faster).
    {
      s = it % NS;
      ph = (it / NS) & 1;
      mbar_wait(smem_addr(&bars[s]), ph);
      f = info[s];
      const bool warm = WARMUP && f.item == -2;
      if (f.item < 0 && !warm) {
        if constexpr (SEP_EPI) {
          const int b = q_epi % SEP_BUFS;
          unsigned char* sb = (NT == 1 ? stages + NS * STAGE + 16384 : stages - 16384) + b * SEP_BYTES;
          mbar_wait(smem_addr(&aq_full[2 + b]), ((q_epi / SEP_BUFS) & 1) ^ 1);
          if (warp == 0 && lane == 0) (reinterpret_cast<StageInfo*>(sb + SEP_INFO))->item = -1;
          __syncwarp();
          if (lane == 0) mbar_arrive(smem_addr(&aq_full[b]));
        } else {
          __syncwarp();
          if (warp == 0 && lane == 0) aq_slot[q_epi % NS] = -1;
          if (lane == 0) mbar_arrive(smem_addr(&aq_full[q_epi % NS]));
        }
        break;
      }
      if constexpr (C::BAR_SLOTS) {
        if (warm) nb_arrive(C::SLOT_BAR0 + s, 288);
      } else if (warm && lane == 0)
        mbar_arrive(smem_addr(&bars[NS + s]));
      ntl = (f.n + 7) >> 3;
      const int nst = warm ? 1 : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / (KW * KSX) : 16 / (KW * KS2)));
      // All of the item's stages with the token-group count fixed at compile time (macros, as IL_STAGES above).
#define MOE_DSKV(K) ((K) < 100 && ds_code(RW, KW, NT, (K), MW) != 0)
#define MOE_RUN_ITEM(K) \
  if constexpr (NT == 1) { \
    MOE_RUN_ITEM_BOT(K) \
  } else { \
    MOE_RUN_ITEM_TOP(K) \
  }
// one stage of an item with K token groups (K = 100 + groups on wgmma), then the warp's sync
#define MOE_STAGE_MMA(K) \
  const unsigned char* sbase = stages + s * STAGE; \
  const unsigned char* wbase = sbase + ((kw * RGS + rw * 2) * 2048 + lane * 16); \
  const unsigned char* sclb = sbase + (WB + (kw * RGS + rw * 2) * SRG + lane * 12); \
  if constexpr ((K) >= 100) { \
    if constexpr (HAS_WGMMA) stage_compute_wg<NT, (K) - 100>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T); \
  } else { \
    if constexpr (MOE_DSKV(K)) \
      stage_ds<ds_code(RW, KW, NT, (K), MW) == 2, NT, (K)>( \
          acc, acc2, wbase, sclb, sbase + (WB + SB + g * XP + kw * 512 + tig * 32), XP, ds_cr); \
    else \
      stage_compute<NT, (K)>(acc, acc2, wbase, sclb, sbase + (WB + SB + g * XP + kw * 512 + tig * 32), XP); \
  } \
  __syncwarp()
#define MOE_RUN_ITEM_BOT(K) \
  DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr; \
  for (int st = 0;;) { \
    MOE_STAGE_MMA(K); \
    if (++st == nst) break; \
    if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s])); \
    if (++s == NS) { \
      s = 0; \
      ph ^= 1; \
    } \
    mbar_wait(smem_addr(&bars[s]), ph); \
  }
#define MOE_RUN_ITEM_TOP(K) \
  DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr; \
  if constexpr (MOE_DSKV(K)) ds_czero(ds_cr); \
  for (int st = 0; st < nst; ++st) { \
    if (st > 0) { /* the previous stage's release and this stage's wait */ \
      if constexpr (C::BAR_SLOTS) \
        nb_arrive(C::SLOT_BAR0 + s, 288); \
      else if (lane == 0) \
        mbar_arrive(smem_addr(&bars[NS + s])); \
      if (++s == NS) { \
        s = 0; \
        ph ^= 1; \
      } \
      mbar_wait(smem_addr(&bars[s]), ph); \
    } \
    MOE_STAGE_MMA(K); \
  } \
  if constexpr (MOE_DSKV(K)) \
    ds_flush<ds_code(RW, KW, NT, (K), MW) == 2, NT, ((K) >= 1 && (K) <= 4) ? (K) : 1>(acc, acc2, ds_cr);
      if constexpr (SCHED_TWEAK) asm volatile("" : "+r"(ntl));
      if (HAS_WGMMA && ntl >= WGMIN) {
        switch (ntl) {
          case 2:
            break;
          case 3: {
            MOE_RUN_ITEM(103)
          } break;
          case 4: {
            MOE_RUN_ITEM(104)
          } break;
          case 5:
            if constexpr (NT >= 5) {
              MOE_RUN_ITEM(105)
            }
            break;
          case 6:
            if constexpr (NT >= 6) {
              MOE_RUN_ITEM(106)
            }
            break;
          case 7:
            if constexpr (NT >= 7) {
              MOE_RUN_ITEM(107)
            }
            break;
          default:
            if constexpr (NT >= 8) {
              MOE_RUN_ITEM(108)
            }
            break;
        }
      } else {
        switch (ntl) {
          case 1:
            MOE_RUN_ITEM(1)
            zero_groups_from<1>(acc, acc2);
            break;
          case 2:
            if constexpr (NT >= 2) {
              MOE_RUN_ITEM(2)
              zero_groups_from<2>(acc, acc2);
            }
            break;
        }
      }
      it += nst;
      if constexpr (!C::SCALE64_IN_EPI) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] *= 64.f;
      }
      if (warm) {
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              acc[a][b][c] = 0.f;
              acc2[a][b][c] = 0.f;
            }
        __syncwarp();
        continue;
      }
    }

    // ---- item epilogue
    // The item's last stage slot stays held.
    if constexpr (SEP_EPI) {
      const int b = q_epi % SEP_BUFS;
      unsigned char* sb = (NT == 1 ? stages + NS * STAGE + 16384 : stages - 16384) + b * SEP_BYTES;
      if constexpr (C::EPI_TEST_FIRST) {
        const u32 wb = smem_addr(&aq_full[2 + b]);
        const u32 wp = ((q_epi / SEP_BUFS) & 1) ^ 1;
        bool fr = mbar_try(wb, wp);
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));
        if (!fr) mbar_wait(wb, wp);
      } else {
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));
        mbar_wait(smem_addr(&aq_full[2 + b]), ((q_epi / SEP_BUFS) & 1) ^ 1);
      }
      {
        float* stg = reinterpret_cast<float*>(sb);
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b2 = 0; b2 < NT; ++b2)
            if (b2 == 0 || b2 < ntl)
#pragma unroll
              for (int c = 0; c < 4; ++c) stg[acc_at(a, b2, c, SEP_STRIDE)] = acc[a][b2][c];
      }
      if (warp == 0 && lane == 0) {
        if constexpr (C::EPI_TEST_FIRST) {
          const u32 ra = (u32)__cvta_generic_to_shared(sb + SEP_INFO);
          const int4* fp = reinterpret_cast<const int4*>(&f);
#pragma unroll
          for (int i = 0; i < 3; ++i) st_shared_v4(ra, i, fp[i]);
        } else
          *reinterpret_cast<StageInfo*>(sb + SEP_INFO) = f;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(&aq_full[b]));
      ++q_epi;
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b2 = 0; b2 < NT; ++b2)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[a][b2][c] = 0.f;
      continue;
    }
    {
      {
        constexpr int SP = RB + 4;
        const bool itxs = STG16 && ntl <= 2;
        const bool it2xs = C::STG8 && ntl == 1;
        float* stg = reinterpret_cast<float*>(stages + s * STAGE + (itxs ? STG16_OFF : 0) +
                                              (it2xs ? C::STG8_OFF : 0));
        {
          if (!(itxs || it2xs)) consumer_sync();
        }
        if constexpr (STG16 || C::STG8) {
          constexpr int XG = STG16 ? 2 : 1;
#pragma unroll
          for (int b = 0; b < XG; ++b)
            if (b < ntl)
#pragma unroll
              for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int c = 0; c < 4; ++c) stg[acc_at(a, b, c, SP)] = acc[a][b][c];
          if (!(itxs || it2xs)) {
#pragma unroll
            for (int b = XG; b < NT; ++b)
              if (b < ntl)
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                  for (int c = 0; c < 4; ++c) stg[acc_at(a, b, c, SP)] = acc[a][b][c];
          }
        } else
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < NT; ++b)
              if (NT == 1 || b < ntl)
#pragma unroll
                for (int c = 0; c < 4; ++c) stg[acc_at(a, b, c, SP)] = acc[a][b][c];
        if constexpr (ASYNC_EPI) {
          if constexpr (C::EPI_BUF > 0) fence_async_shared();
          __syncwarp();
          if (warp == 0 && lane == 0) aq_slot[q_epi % NS] = s;
          if (lane == 0) mbar_arrive(smem_addr(&aq_full[q_epi % NS]));
          ++q_epi;
        }
      }
    }
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  }

  // ---- combine
  {
  float* rbuf = reinterpret_cast<float*>(
      stages + (ASYNC_EPI ? ((NS - 1) * STAGE) + (KW * T * (RB + 4) * 4 + 127) / 128 * 128 : 0));
  // Combine work is claimed from a counter (tokens here; units below): the CTAs that finish their items first take
  // it, and each token is combined as soon as its tiles are done.
  auto claim = [&](int* ctr_word, int static_first, int static_step, int& prev) -> int {
    if constexpr (DOWN_SUMSQ) {
      prev = prev < 0 ? static_first : prev + static_step;
      return prev;
    }
    if (tid == 0) scal[8] = atomicAdd(ctr_word, 1);
    consumer_sync();
    const int v = scal[8];
    consumer_sync();
    return v;
  };
  int tprev = -1;
  if constexpr (!DOWN_SUMSQ) {
  float4 w4s[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) w4s[k] = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);
  int* cbl = CB;
  int* const cnt2l = cbl + 8192;
  int ci = DOWN_SUMSQ ? blockIdx.x : claim(cbl + 4, blockIdx.x, gridDim.x, tprev);
  for (int epar = 0; ci < M; epar ^= 1) {
    const int t = ci;
    int np, pl = 0, tlq = -1;
    float wq = 0.f;
    {
      const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
      const u32 vm = __ballot_sync(0xffffffffu, e >= 0);
      np = __popc(vm);
      int pv = 0, tv = -1;
      float wv = 0.f;
      if (e >= 0) {
        const u32 word = bm[e * MW + (t >> 5)];
        const int pr = wpre[e * MW + (t >> 5)] + popc_below(word, t & 31);
        pv = off[e] + pr;
        wv = P.topk_w[t * 8 + lane];
        tv = ftile[e] + pr / T;
      }
      const int src = src_slot(vm, np, lane);
      pl = __shfl_sync(0xffffffffu, pv, src);
      wq = __shfl_sync(0xffffffffu, wv, src);
      tlq = __shfl_sync(0xffffffffu, tv, src);
      if (lane >= np) tlq = -1;
    }
    if (!C::COMBINE_ROUNDS && warp == 0 && tlq >= 0) {
      const int want = NRB2 * (tlq >= tsplit ? KSX : KS2);
      while (ld_relaxed(&cnt2l[tlq]) < want) {}
      (void)ld_acquire(&cnt2l[tlq]);
    }
    if constexpr (!C::COMBINE_ROUNDS) consumer_sync();
    int enext = M;
    if (!DOWN_SUMSQ && !C::COMBINE_ROUNDS && tid == 0) enext = atomicAdd(cbl + 4, 1);
    float accv[16];
    for (int k = 0; k < 16; ++k) accv[k] = 0.f;
    if constexpr (C::COMBINE_ROUNDS) {
      u32 left = (1u << np) - 1u;
      int rnd = 0;
      if (np == 0 && tid == 0) enext = atomicAdd(cbl + 4, 1);
      int lnr = lane;
      int tidr = tid;
      for (;;) {
        if (warp == 0) {
          const bool mine = ((left >> lnr) & 1u) != 0u;
          const int want = NRB2 * (tlq >= tsplit ? KSX : KS2);
          const int* pa = &cnt2l[tlq];
          u32 rm;
          do {
            rm = __ballot_sync(0xffffffffu, mine && ld_relaxed(pa) >= want);
          } while (rm == 0u && left != 0u);
          if (((rm >> lnr) & 1u) != 0u) (void)ld_acquire(pa);
          if (lane == 0) scal[15] = (int)rm;
        }
        consumer_sync();
        u32 rmask = (u32)scal[15];
        left &= ~rmask;
        if (left == 0u && rmask != 0u && tid == 0) enext = atomicAdd(cbl + 4, 1);
        u32 mq = rmask;
        while (mq != 0u) {
          int qv[2];
          qv[0] = __ffs(mq) - 1;
          mq &= mq - 1u;
          qv[1] = mq != 0u ? __ffs(mq) - 1 : -1;
          if (mq != 0u) mq &= mq - 1u;
          float v[2][16];
          float ss[2];
#pragma unroll
          for (int gq = 0; gq < 2; ++gq) {
            ss[gq] = 0.f;
            const bool live = qv[gq] >= 0;
            const int p = __shfl_sync(0xffffffffu, pl, live ? qv[gq] : 0);
            const int kp = p >= psplit ? KSX : KS2;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int n = (tidr + 256 * k) * 4;
              // y: pair p's down output at columns n..n+3 (its BF16 full-k row, else its FP32 k-split pieces summed)
              float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
              if (live && kp == 1) y = ld_bf4(P.yh + (size_t)p * 4096 + n);
#pragma unroll
              for (int k2 = 0; k2 < C::Y_PIECES; ++k2)
                if (live && kp > 1 && k2 < kp) {
                  const float4 u =
                      __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n));
                  y.x += u.x;
                  y.y += u.y;
                  y.z += u.z;
                  y.w += u.w;
                }
              const float4 w = *reinterpret_cast<const float4*>(P.nw1 + n);
              v[gq][4 * k] = y.x * w.x;
              v[gq][4 * k + 1] = y.y * w.y;
              v[gq][4 * k + 2] = y.z * w.z;
              v[gq][4 * k + 3] = y.w * w.w;
              ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
                        v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
            }
          }
#pragma unroll
          for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
            for (int gq = 0; gq < 2; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
          if (lane == 0)
#pragma unroll
            for (int gq = 0; gq < 2; ++gq) rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
          consumer_sync();
#pragma unroll
          for (int gq = 0; gq < 2; ++gq) {
            if (qv[gq] >= 0) {
              float tot = 0.f;
#pragma unroll
              for (int w = 0; w < 8; ++w) tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
              const float gw = __shfl_sync(0xffffffffu, wq, qv[gq]);
              float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
#pragma unroll
              for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];
            }
          }
          ++rnd;
        }
        { if (left == 0u) break; }
      }
    } else
    {
    // Pairs in groups of CG: loads fly together, one barrier reduces their sums of squares (rbuf [2][4][8],
    // alternating).
    constexpr int CG = (KSX > 2 || KW == 1) ? 2 : 4;
    int rnd = 0;
    for (int q0 = 0; q0 < np; q0 += CG, ++rnd) {
      float v[CG][16];
      float ss[CG];
      int tidn = tid;
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
        ss[gq] = 0.f;
        const int p = __shfl_sync(0xffffffffu, pl, (q0 + gq) & 31);
        const bool live = q0 + gq < np;
        const int kp = p >= psplit ? KSX : KS2;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int n = (tidn + 256 * k) * 4;
          float4 y = make_float4(0.f, 0.f, 0.f, 0.f);  // as above
          if (live && kp == 1) y = ld_bf4(P.yh + (size_t)p * 4096 + n);
#pragma unroll
          for (int k2 = 0; k2 < C::Y_PIECES; ++k2)
            if (live && kp > 1 && k2 < kp) {
              const float4 u = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n));
              y.x += u.x;
              y.y += u.y;
              y.z += u.z;
              y.w += u.w;
            }
          const float4 w = w4s[k];
          v[gq][4 * k] = y.x * w.x;
          v[gq][4 * k + 1] = y.y * w.y;
          v[gq][4 * k + 2] = y.z * w.z;
          v[gq][4 * k + 3] = y.w * w.w;
          ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
                    v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
        }
      }
#pragma unroll
      for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
      if (lane == 0)
#pragma unroll
        for (int gq = 0; gq < CG; ++gq) rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
      consumer_sync();
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
        if (q0 + gq < np) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
          const float gw = __shfl_sync(0xffffffffu, wq, (q0 + gq) & 31);
          float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
#pragma unroll
          for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];
        }
      }
    }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int n = (tid + 256 * k) * 4;
      const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);
      const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);
      *reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
    }
    if (tid == 0) scal[12 + epar] = enext;
    consumer_sync();
    ci = scal[12 + epar];
  }
  }
  if constexpr (DOWN_SUMSQ) {
  // Fast tokens: an elementwise pass in (token, 1024-column) units spread over every CTA.
  int uprev = -1;
  for (int u = claim(CB + 5, blockIdx.x, gridDim.x, uprev); u < M * 4;
       u = claim(CB + 5, blockIdx.x, gridDim.x, uprev)) {
    const int t = u >> 2, c = u & 3;
    int pp[8];
    float ww[8];
    int tl_l = -1;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
    const int e = lid[t * 8 + sl];
    pp[sl] = -1;
    ww[sl] = 0.f;
    if (e >= 0) {
      const u32 word = bm[e * MW + (t >> 5)];
      const int pr = wpre[e * MW + (t >> 5)] + popc_below(word, t & 31);
      const int tls = ftile[e] + pr / T;
      if (tls < tsplit) {
        pp[sl] = off[e] + pr;
        ww[sl] = P.topk_w[t * 8 + sl];
      }
      if (lane == sl) tl_l = tls;
    }
    }
      int ns = 0, spl_p = 0;
      float spl_w = 0.f;
      float4 wf[4];
      {
        const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
        int pv = 0, ok = 0;
        float wv = 0.f;
        if (e >= 0) {
          const u32 word = bm[e * MW + (t >> 5)];
          const int pr = wpre[e * MW + (t >> 5)] + popc_below(word, t & 31);
          if (ftile[e] + pr / T >= tsplit) {
            ok = 1;
            pv = tiles[ftile[e] + pr / T].w + pr % T;
            wv = P.topk_w[t * 8 + lane];
          }
        }
        const u32 vm = __ballot_sync(0xffffffffu, ok);
        ns = __popc(vm);
        const int src = src_slot(vm, ns, lane);
        spl_p = __shfl_sync(0xffffffffu, pv, src);
        spl_w = __shfl_sync(0xffffffffu, wv, src);
#ifdef MOE_PAR1
      if (ns > 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) wf[k] = *reinterpret_cast<const float4*>(P.nw1 + k * 1024 + tid * 4);
      }
#else
#pragma unroll
        for (int k = 0; k < 4; ++k)
          wf[k] = *reinterpret_cast<const float4*>(
              (NT == 1 ? reinterpret_cast<const float*>(stages + NS * STAGE) : P.nw1) + k * 1024 + tid * 4);
#endif
      }
    if constexpr (RW == 4 && KW == 2 && MW == 1 && NT == 1) {
      if (warp == 0) {
        const int* const ecpc = &cnt2[tl_l >= 0 ? tl_l : 0];
        const int want = tl_l >= 0 ? NRB2 * (tl_l >= tsplit ? KSX : KS2) : 0;
        while (!__all_sync(0xffffffffu, ld_relaxed(ecpc) >= want)) {}
        (void)ld_acquire(ecpc);
      }
    } else
    if (warp == 0 && tl_l >= 0) {
      const int want = NRB2 * (tl_l >= tsplit ? KSX : KS2);
      while (ld_relaxed(&cnt2[tl_l]) < want) {}
      (void)ld_acquire(&cnt2[tl_l]);
    }
    consumer_sync();
    const int n = c * 1024 + tid * 4;
    float4 ya[4], yb[4];
    {
      const int sp0 = __shfl_sync(0xffffffffu, spl_p, 0), sp1 = __shfl_sync(0xffffffffu, spl_p, 1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        ya[k] = ns > 0 ? __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)sp0 * 4096 + k * 1024 + tid * 4))
                       : make_float4(0.f, 0.f, 0.f, 0.f);
        yb[k] = ns > 1 ? __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)sp1 * 4096 + k * 1024 + tid * 4))
                       : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    uint2 yv[8];
    float sv[8], sv2[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      yv[sl] = make_uint2(0u, 0u);
      sv[sl] = 0.f;
      sv2[sl] = 0.f;
      if (pp[sl] >= 0) {
        yv[sl] = __ldcg(reinterpret_cast<const uint2*>(P.yh + (size_t)pp[sl] * 4096 + n));
        sv[sl] = __ldca(P.ssq + (size_t)pp[sl] * 64 + lane);
        sv2[sl] = __ldca(P.ssq + (size_t)pp[sl] * 64 + 32 + lane);
      }
    }
    float4 w;
    if constexpr (NT == 1) w = c == 0 ? wf[0] : (c == 1 ? wf[1] : (c == 2 ? wf[2] : wf[3]));
    else
      w = *reinterpret_cast<const float4*>((NT == 1 ? reinterpret_cast<const float*>(stages + NS * STAGE) : P.nw1) + n);
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) sv[sl] += sv2[sl];
#pragma unroll
    for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) sv[sl] += __shfl_xor_sync(0xffffffffu, sv[sl], s2);
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float rr[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      float q;
      // Stock's Triton post-expert norm compiles tl.rsqrt to this instruction (checked with Triton 3.1.0).
      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(sv[sl] * (1.f / 4096.f) + 1e-8f));
      rr[sl] = pp[sl] >= 0 ? q * ww[sl] : 0.f;
    }
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const float r = rr[sl];
      a.x += r * (u2f(yv[sl].x << 16) * w.x);
      a.y += r * (u2f(yv[sl].x & 0xFFFF0000u) * w.y);
      a.z += r * (u2f(yv[sl].y << 16) * w.z);
      a.w += r * (u2f(yv[sl].y & 0xFFFF0000u) * w.w);
    }
    if (ns > 0) {
      float* rb2 = reinterpret_cast<float*>(stages);
      float4* yb4 = reinterpret_cast<float4*>(stages + 1024);
      {
        float ssa = 0.f, ssb = 0.f;
        float4 yca = ya[0], ycb = yb[0];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float4 y = bf_round4p(ya[k]), z = bf_round4p(yb[k]);
          if (k == c) {
            yca = y;
            ycb = z;
          }
          const float a0 = y.x * wf[k].x, a1 = y.y * wf[k].y, a2 = y.z * wf[k].z, a3 = y.w * wf[k].w;
          ssa += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
          const float b0 = z.x * wf[k].x, b1 = z.y * wf[k].y, b2 = z.z * wf[k].z, b3 = z.w * wf[k].w;
          ssb += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
        }
        yb4[tid] = yca;
        yb4[256 + tid] = ycb;
#pragma unroll
        for (int s2 = 16; s2 > 0; s2 >>= 1) {
          ssa += __shfl_xor_sync(0xffffffffu, ssa, s2);
          ssb += __shfl_xor_sync(0xffffffffu, ssb, s2);
        }
        if (lane == 0) {
          rb2[warp] = ssa;
          rb2[8 + warp] = ssb;
        }
      }
#pragma unroll 1
      for (int q = 2; q < ns; ++q) {
        const int p = __shfl_sync(0xffffffffu, spl_p, q);
        float4 yk[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
          yk[k] = __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)p * 4096 + k * 1024 + tid * 4));
        float ssp = 0.f;
        float4 yc = yk[0];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float4 y = bf_round4p(yk[k]);
          if (k == c) yc = y;
          const float a0 = y.x * wf[k].x, a1 = y.y * wf[k].y, a2 = y.z * wf[k].z, a3 = y.w * wf[k].w;
          ssp += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        }
        yb4[q * 256 + tid] = yc;
#pragma unroll
        for (int s2 = 16; s2 > 0; s2 >>= 1) ssp += __shfl_xor_sync(0xffffffffu, ssp, s2);
        if (lane == 0) rb2[q * 8 + warp] = ssp;
      }
      consumer_sync();
#pragma unroll 1
      for (int q = 0; q < ns; ++q) {
        float tot = 0.f;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) tot += rb2[q * 8 + w2];
        const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * __shfl_sync(0xffffffffu, spl_w, q);
        const float4 y = yb4[q * 256 + tid];
        a.x += r * (y.x * w.x);
        a.y += r * (y.y * w.y);
        a.z += r * (y.z * w.z);
        a.w += r * (y.w * w.w);
      }
    }
    const u32 lo = (u32)f2bf(a.x) | ((u32)f2bf(a.y) << 16);
    const u32 hi = (u32)f2bf(a.z) | ((u32)f2bf(a.w) << 16);
    *reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
  }
  }
  }
}

#define MOE_CLU_8 __cluster_dims__(1, 1, 1)  // (1-CTA clusters, for the bulk smem -> smem copy)
#define MOE_CLU_4
#define INST(RW, NT, KS2, NS, MW) \
  extern "C" __global__ void __launch_bounds__(384, 1) MOE_CLU_##RW moe_##RW##_##NT##_##KS2##_##NS##_##MW(Params p) { \
    moe_body<RW, NT, KS2, NS, MW>(p); \
  }
"""
)


def _wgmma_src(n, decode=False):
    """wgmma m64n{n}k16, BF16 A fragments from registers and B by descriptor, FP32 accumulators: CUDA_SRC's
    wgmma_n{n}<NT> (acc[NT][4]) or PREFILL_SRC's wgmma<n> (d[n / 2])."""
    regs, sep = n // 2, "," if decode else ", "
    if decode:
        head = f"template <int NT> DEVI void wgmma_n{n}(float (&acc)[NT][4], const u32* a, u64 desc)"
        accs = ", ".join('"+f"(acc[%d][%d])' % (i // 4, i % 4) for i in range(regs))
    else:
        head = f"template <> DEVI void wgmma<{n}>(float (&d)[{regs}], const u32 (&a)[4], u64 desc)"
        accs = ", ".join('"+f"(d[%d])' % i for i in range(regs))
    outs, ins = (
        sep.join("%%%d" % i for i in range(regs)),
        sep.join("%%%d" % (regs + i) for i in range(4)),
    )
    return (
        f"{head} {{\n"
        f'  asm volatile("{{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "\n'
        f'               "{{{outs}}}, {{{ins}}}, %{regs + 4}, p, 1, 1, 0; }}"\n'
        f"               : {accs}\n"
        '               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\n'
    )


CUDA_SRC = CUDA_SRC.replace(
    "//WGMMA_DECODE\n", "".join(_wgmma_src(n, True) for n in range(24, 65, 8))
)


# Kernel configs by batch size: (largest M, (RW row warps, NT 8-token groups per tile, KS2, NS ring stages, MW
# routing-table class), dynamic shared memory).
_CFGS = [
    (8, (4, 1, 1, 4, 1), 221440),
    (16, (4, 2, 1, 4, 1), 229376),
    (32, (8, 4, 1, 4, 1), 232448),
    (64, (8, 4, 1, 4, 2), 232448),
    (128, (8, 8, 1, 3, 4), 228352),
    (256, (8, 8, 1, 3, 8), 232448),
    (MAX_M, (8, 8, 1, 3, 16), 228352),
]
_SMEM = {c: smem for _, c, smem in _CFGS}


# The largest decode batch whose pairs of one expert always fit one tile (8 * NT pairs), i.e. in which every
# routed expert streams its weights exactly once.
SINGLE_PASS_M = max(bound for bound, cfg, _ in _CFGS if bound <= 8 * cfg[1])


def _kernel_cfg(M):
    return next(c for bound, c, _ in _CFGS if M <= bound)


def _all_cfgs():
    return sorted(_SMEM)


def _name(cfg):
    return "moe_" + "_".join(str(v) for v in cfg)


def _program(cfg):
    """(NVRTC source, extra options) of one kernel: the source switches and ptxas options it was tuned with."""
    rw, nt, ks2, ns, mw = cfg
    defs, opts = [], []
    if (rw, nt) == (
        4,
        1,
    ):  # bs 1-8: src_slot's table, each 8-bit mask's set-bit lanes as 3-bit fields
        lut = [
            sum(
                lane << 3 * r
                for r, lane in enumerate(b for b in range(8) if vm >> b & 1)
            )
            for vm in range(256)
        ]
        defs = [
            "MOE_SRCMAP 2",
            "MOE_SRCMAP_LUT " + " ".join("0x%08xu," % v for v in lut),
        ]
    elif (rw, nt) == (4, 2):  # bs 9-16
        defs, opts = (
            ["MOE_SRCMAP 1", "MOE_PAR1"],
            ["--ptxas-options=--register-usage-level=7"],
        )
    elif nt == 8 and mw in (4, 8):  # bs 65-256
        defs = ["MOE_SRCMAP 1"]
    return "".join(
        "#define %s\n" % d for d in defs
    ) + CUDA_SRC + "INST(%d, %d, %d, %d, %d)\n" % cfg, opts


_MODULE = []


def _module() -> NvrtcModule:
    if not _MODULE:
        _MODULE.append(
            NvrtcModule([_program(c) + ({_name(c): _SMEM[c]},) for c in _all_cfgs()])
        )
    return _MODULE[0]


class _ParamsC(ctypes.Structure):  # the kernel's Params
    _fields_ = [
        (n, ctypes.c_int if n in ("M", "local_start", "pmax") else ctypes.c_void_p)
        for n in (
            "x ids topk_w M local_start w13 s13 gs13 w2 s2 gs2 nw1 inter ypart out ctr pmax xs ssq unused0 yh".split()
        )
    ] + [
        ("unused1", ctypes.c_void_p * 4),
        ("w13h", ctypes.c_void_p),
        ("w2h", ctypes.c_void_p),
        ("unused2", ctypes.c_void_p * 2),
    ]


# ------------------------------------------------------------------ large batches ------------------------------------
PREFILL_SRC = (
    _COMMON_SRC
    + r"""// Large-batch path (M > LARGE_M), same repacked weights; expert weights stream once per token tile. Every rank
// holds the same x and ids (replicated or all-gathered), so with `share` the ranks split the routed pairs evenly:
//   moe_pf_count    pairs per (expert, slab) unit, a slab being the tokens [s * rows, (s + 1) * rows)
//   moe_pf_plan     the same plan on every rank: ranks above the mean pair count give units of their hottest
//                   experts to ranks below it; this rank's segments = its experts minus what it gave, plus the
//                   experts it received units of (their weights are staged from the owner by moe_pf_up)
//   moe_pf_scatter  each (token, slot) computed here gets a row of its segment (segments padded to 8 rows); the
//                   token's activations are copied there in the wgmma operand order
//   moe_pf_up       gate/up grouped GEMM: items (segment, 256 weight rows, token tile) from an atomic queue;
//                   SwiGLU into the intermediate, in the same operand order
//   moe_pf_down     down grouped GEMM into y (BF16, over the activations' buffer); with `push`, y goes straight to
//                   the token owner's receive buffer [rows][8 slots][4096] and each CTA signals the owner at exit
//   moe_pf_combine  per token: RMSNorm (weight first) of each expert output computed here, weighted sum; with
//                   `push`, per owned token over its 8 received slots (the whole sum, one rounding)

namespace pf {
constexpr int TILE_N = 128;                       // pairs per token tile (wgmma N <= 128)
constexpr int TILE_G = 16;                        // token tiles per item group (their activations stay in L2)
constexpr int A_SLOT = TILE_N * 128;              // activation ring slot: 64 k of a tile, 128B-swizzled rows
constexpr int SBR = 12;                           // 6-bit scale bytes per weight row and 256 k
constexpr int W_SLOT = 16 * 2048 + 256 * SBR;     // weight ring slot: 256 rows x 256 k of codes, then their scales
constexpr float GSCALE = 16384.f;                 // the decode leaves E2M1 * s * 2^-14
constexpr int SMEM_MAX = 232448;
constexpr int NW = 2;                             // weight ring slots
constexpr int NR = 8;                             // ranks (slabs), at most: one node, 256 experts at 32 each
constexpr int NE = NR * 32;                       // experts, at most
constexpr int NSEG = 64;                          // segments of one rank's GEMMs: 32 own, then received ones
constexpr int YROW = 80;                          // push staging: a token's 32 dims of one warp (64 B, padded)
constexpr int NSTAGE = 4;                         // received experts per rank, at most (staged in local memory)
constexpr int CH = 262144, NCH = 105;             // staging chunk; chunks per expert: w13 64, s13 6, w2 32, s2 3
constexpr int M_CUR = NE * NR, M_Q = M_CUR + NSEG, M_ASG = M_Q + 64, M_RDY = M_ASG + NE * NR;  // meta (see PfArgs)
constexpr int M_FQ = M_Q + 5, M_TR = M_RDY + NSEG;  // push: the row fetch's cursor; fetched rows per token tile
template <bool DOWN> struct Cfg {
  static constexpr int R = DOWN ? 4096 : 8192;    // weight rows
  static constexpr int NRB = R / 256;             // 256-row blocks
  static constexpr int STG_B = DOWN ? 8 * 16 * YROW : 2 * TILE_N * 128;  // epilogue staging
  static constexpr int NA = (SMEM_MAX - 2048 - STG_B - NW * W_SLOT) / A_SLOT;  // activation ring slots
};
}  // namespace pf

struct PfSeg {                // one segment: an expert's pairs computed by this rank (written by moe_pf_plan)
  const unsigned char* w13; const unsigned char* s13; const unsigned char* w2; const unsigned char* s2;
  float gs13, gs2;
  int pairs, expert;
};

struct PfArgs {
  const u16* x;               // [M][4096] BF16 (without push)
  const int* ids;             // [M][8] global (physical) expert ids
  const float* tw;            // [M][8] routing weights
  const float* nw;            // [4096] post-expert norm weight
  const u64* experts;         // [nranks][6] w13, s13, gs13, w2, s2, gs2 of every rank (peers' mapped by CUDA IPC)
  u16* xs;                    // [64][pcap][64] gathered activations, then y [16][pcap][256]
  u16* hb;                    // [64][pcap][64] SwiGLU output
  u16* out;                   // [M][4096] BF16 ([rows][4096] with push)
  int* meta;                  // zeroed: unit pairs [NE][NR], segment cursors, item queues + staging chunk counter;
                              // unit segments (plan); staged chunks per segment; fetched rows per token tile
  unsigned char* stage;       // [NSTAGE][NCH * CH]: received experts' w13, s13, w2, s2, copied by moe_pf_up
  int* pidx;                  // [M][8] row of each (token, slot), -1 if not computed here
  PfSeg* seg;                 // [NSEG]
  int* rowtk;                 // [pcap] each row's owner rank << 24 | (its token there * 8 + slot) (push)
  const u16* xsrc[pf::NR];    // push: every rank's expert input rows [rows][4096] (x unused)
  u16* recv[pf::NR];          // push: every rank's receive buffer [rows][8][4096]
  int* arrive[pf::NR];        // push: every rank's arrival counter (CTAs of the down kernels that finished)
  int M, rank, nranks, pcap, rows, share, push, ngrid;
};

DEVI u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEVI u32 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
DEVI void bulk_s2g(void* dst, u32 src, u32 bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

// ---- NVFP4 -> BF16 A fragments, exactly as CUDA_SRC decodes them (s6o_bf, dequant_o) ----
__constant__ u32 pf_mul[2] = {16u, 64u};          // shifts as multiplies: they run on the FMA pipe
__constant__ u32 pf_s6m[3] = {16u, 256u, 64u};
__constant__ u32 pf_s6c = 0x78007800u;
// One repacked word = 8 E2M1 codes = one m16n8k16 A fragment: BF16 values E2M1 * 2^-126 (0.5 subnormal).
DEVI void codes(u32 q, u32 (&o)[4]) {
  o[0] = q & 0x81C081C0u;
  o[1] = (q * pf_mul[0]) & 0x81C081C0u;
  o[2] = rotl(q, 10) & 0x81C081C0u;
  o[3] = ((q * pf_mul[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
}

// ---- wgmma: m64nNk16, A (decoded weights) from registers, B (activations) 128B-swizzled K-major ----
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
DEVI void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
template <int N> DEVI void wgmma(float (&d)[N / 2], const u32 (&a)[4], u64 desc);
template <int N> DEVI void pin(float (&d)[N / 2]) {
#pragma unroll
  for (int i = 0; i < N / 2; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
//WGMMA_SPECIALIZATIONS

// ---- routing ----
DEVI int pf_slab(const PfArgs& a, int t) { return min(t / a.rows, pf::NR - 1); }

// Each CTA histograms a contiguous token range (mostly one slab) into the (expert, slab) unit counts.
extern "C" __global__ void __launch_bounds__(256) moe_pf_count(const PfArgs a) {
  __shared__ int hist[pf::NE * pf::NR];
  for (int i = threadIdx.x; i < pf::NE * pf::NR; i += 256) hist[i] = 0;
  __syncthreads();
  const int per = (a.M + gridDim.x - 1) / gridDim.x, t1 = min(a.M, (blockIdx.x + 1) * per);
  for (int i = blockIdx.x * per * 8 + threadIdx.x; i < t1 * 8; i += 256) {
    const int e = a.ids[i];
    if ((unsigned)e < (unsigned)(32 * a.nranks)) atomicAdd(&hist[e * pf::NR + pf_slab(a, i >> 3)], 1);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < pf::NE * pf::NR; i += 256)
    if (hist[i]) atomicAdd(&a.meta[i], hist[i]);
}

DEVI int warp_max(int v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = max(v, __shfl_xor_sync(~0u, v, o));
  return v;
}

// One CTA, the same result on every rank. Without `share` every unit stays with its expert's rank.
extern "C" __global__ void __launch_bounds__(256) moe_pf_plan(const PfArgs a) {
  using namespace pf;
  __shared__ int cnt[NE * NR], tot[NE], mine[NE], sego[NE], load[NR], segx[NSEG], nseg, nrx[NE / 32];
  __shared__ signed char asg[NE * NR];  // rank computing each unit
  const int tid = threadIdx.x, lane = tid & 31, nr = a.nranks, ne = 32 * nr;
  for (int i = tid; i < NE * NR; i += 256) {
    cnt[i] = i < ne * NR ? a.meta[i] : 0;
    asg[i] = (signed char)(i / (32 * NR));
  }
  __syncthreads();
  int s = 0;
  for (int j = 0; j < NR; ++j) s += cnt[tid * NR + j];
  tot[tid] = s;
  __syncthreads();
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if (lane == 0) load[tid >> 5] = s;
  __syncthreads();
  if (a.share && tid < 32) {
    // Greedy, at most NSTAGE received experts per rank: the heaviest rank gives units of its fullest expert, largest
    // first, to the lightest rank that can still stage an expert, up to half their gap (a unit goes if at most half
    // of it overflows); staging an expert is costed as a tile of pairs. Stops when the gap is under 3 tiles.
    // Warp 0 runs it: lane r holds rank r's load and received experts; the lanes hold the 32 experts, then the 8
    // units, to compare. Heaviest and lightest rank in one reduction each, ties to the lowest rank.
    int ld = lane < nr ? load[lane] : 0, nx = 0;
    for (int it = 0; it < 64; ++it) {
      // Keys load * 8 + rank (3 bits): the heaviest rank (kd, its low bits 7 - rank: ties to the lowest rank) and the
      // lightest rank that can still stage an expert (kq), each found by one warp reduction.
      int kd = lane < nr ? ld * 8 + 7 - lane : -1;
      int kq = lane < nr && nx < NSTAGE ? ld * 8 + lane : 0x7FFFFFFF;
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        kd = max(kd, __shfl_xor_sync(~0u, kd, o));
        kq = min(kq, __shfl_xor_sync(~0u, kq, o));
      }
      const int d = 7 - (kd & 7), q = kq == 0x7FFFFFFF ? -1 : kq & 7, hi = kd >> 3, lo = kq >> 3;
      if (q < 0 || hi - lo < 3 * TILE_N) break;
      const int key = warp_max(tot[32 * d + lane] * 32 + 31 - lane), p = 32 * d + 31 - (key & 31);
      if (key < 32) break;
      const int budget = hi - lo - TILE_N;  // twice the pairs to move
      int moved = 0, c = lane < NR && asg[p * NR + lane] == d ? cnt[p * NR + lane] : 0;
      for (int k; (k = warp_max(c && 2 * moved + c <= budget ? c * 8 + 7 - lane : 0)) != 0;) {
        moved += k >> 3;
        if (lane == 7 - (k & 7)) {
          asg[p * NR + lane] = (signed char)q;
          c = 0;
        }
      }
      if (lane == 0) tot[p] = moved ? tot[p] - moved : 0;  // (an expert none of whose units fit is not tried again)
      if (moved && lane == d) ld -= moved;
      if (moved && lane == q) {
        ld += moved + TILE_N;
        ++nx;
      }
      __syncwarp();
    }
  }
  __syncthreads();
  int m = 0;
  for (int j = 0; j < NR; ++j) m += asg[tid * NR + j] == a.rank ? cnt[tid * NR + j] : 0;
  mine[tid] = m;
  __syncthreads();
  // this rank's 32 experts, then the experts it received units of, in expert order (a ballot per warp of 32)
  const bool rx = tid < ne && tid >> 5 != a.rank && mine[tid] > 0;
  const u32 bal = __ballot_sync(~0u, rx);
  if (lane == 0) nrx[tid >> 5] = __popc(bal);
  __syncthreads();
  int ns = 32;
  for (int w = 0; w < tid >> 5; ++w) ns += nrx[w];
  if (rx) segx[ns + __popc(bal & ((1u << lane) - 1))] = tid;
  if (tid == 255) nseg = ns + __popc(bal);
  if (tid < 32) segx[tid] = 32 * a.rank + tid;
  __syncthreads();
  if (tid < NSEG) {
    PfSeg g = {};
    if (tid < nseg) {
      const int p = segx[tid], le = p & 31;
      const u64* x = a.experts + 6 * (p >> 5);
      const unsigned char* st = tid < 32 ? nullptr : a.stage + (size_t)(tid - 32) * NCH * CH;  // (staged copies)
      g.w13 = tid < 32 ? reinterpret_cast<const unsigned char*>(x[0]) + (size_t)le * 64 * CH : st;
      g.s13 = tid < 32 ? reinterpret_cast<const unsigned char*>(x[1]) + (size_t)le * 6 * CH : st + 64 * CH;
      g.gs13 = reinterpret_cast<const float*>(x[2])[le];
      g.w2 = tid < 32 ? reinterpret_cast<const unsigned char*>(x[3]) + (size_t)le * 32 * CH : st + 70 * CH;
      g.s2 = tid < 32 ? reinterpret_cast<const unsigned char*>(x[4]) + (size_t)le * 3 * CH : st + 102 * CH;
      g.gs2 = reinterpret_cast<const float*>(x[5])[le];
      g.pairs = mine[p];
      g.expert = p;
      sego[p] = tid;
    }
    a.seg[tid] = g;
  }
  __syncthreads();
  for (int i = tid; i < NE * NR; i += 256) a.meta[M_ASG + i] = i < ne * NR && asg[i] == a.rank ? sego[i / NR] : -1;
}

DEVI int pf_count(const PfArgs& a, int i) {  // a count the kernel's other CTAs add to: staged chunks, fetched rows
  int c;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(a.meta + i) : "memory");
  return c;
}
DEVI void pf_wait(const PfArgs& a, int i, int need) {  // until it reaches `need`
  for (int spins = 0; pf_count(a, i) < need; ++spins) {
    __nanosleep(64);
    if (spins >> 29) __trap();  // (at least 34 s) it never arrived: fail instead of hanging
  }
}

DEVI int nseg_of(const int* toff) {  // received segments are the last ones with pairs: count up to the last
  int n = 32;
  for (int s = 32; s < pf::NSEG; ++s) n = toff[s + 1] > toff[s] ? s + 1 : n;
  return n;
}

// Segment s's rows start at off[s] (pair counts rounded up to 8 rows, prefix summed); off[NSEG] is the total.
DEVI void pf_offsets(const PfSeg* seg, int* off, int* tiles) {
  const int lane = threadIdx.x & 31;
  int ip[2], it[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int c = seg[32 * h + lane].pairs;
    ip[h] = (c + 7) & ~7;
    it[h] = (c + pf::TILE_N - 1) / pf::TILE_N;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(~0u, ip[h], o), v = __shfl_up_sync(~0u, it[h], o);
      if (lane >= o) { ip[h] += u; it[h] += v; }
    }
  }
  const int p31 = __shfl_sync(~0u, ip[0], 31), t31 = __shfl_sync(~0u, it[0], 31);
  off[lane + 1] = ip[0];
  off[lane + 33] = p31 + ip[1];
  if (tiles) {
    tiles[lane + 1] = it[0];
    tiles[lane + 33] = t31 + it[1];
  }
  if (lane == 0) { off[0] = 0; if (tiles) tiles[0] = 0; }
}

// A row of x into the wgmma operand order: per 64-k chunk c, the 16-byte group q holds the k pairs
// 16 i + 2 q + {0, 1} (i = 0..3), stored at group q ^ (row % 8) of the row's 128 bytes in chunk c.
extern "C" __global__ void __launch_bounds__(256) moe_pf_scatter(const PfArgs a) {
  __shared__ int off[pf::NSEG + 1];
  __shared__ uint4 srow[8][256];  // per warp: half a row of x
  if (threadIdx.x < 32) pf_offsets(a.seg, off, nullptr);
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * 8 + (threadIdx.x >> 5), nwarps = gridDim.x * 8;
  unsigned char* xs = reinterpret_cast<unsigned char*>(a.xs);
  if (gw < pf::NSEG)  // segment padding rows: zero (their outputs are never read)
    for (int r = off[gw] + a.seg[gw].pairs; r < off[gw + 1]; ++r)
      for (int u = lane; u < 512; u += 32)
        *reinterpret_cast<uint4*>(xs + ((size_t)(u >> 3) * a.pcap + r) * 128 + (u & 7) * 16) = make_uint4(0, 0, 0, 0);
  // A block reserves its rows of each segment with one atomic (the order of rows in a segment is free); pidx holds
  // (segment, place in the block's rows) in between.
  __shared__ int bcnt[pf::NSEG], bbase[pf::NSEG];
  for (int i = threadIdx.x; i < pf::NSEG; i += 256) bcnt[i] = 0;
  __syncthreads();
  for (int t = gw; t < a.M; t += nwarps)
    if (lane < 8) {
      const int e = a.ids[t * 8 + lane];
      const int s = (unsigned)e < (unsigned)(32 * a.nranks) ? a.meta[pf::M_ASG + e * pf::NR + pf_slab(a, t)] : -1;
      a.pidx[t * 8 + lane] = s < 0 ? -1 : s << 24 | atomicAdd(&bcnt[s], 1);
    }
  __syncthreads();
  for (int i = threadIdx.x; i < pf::NSEG; i += 256)
    if (bcnt[i]) bbase[i] = off[i] + atomicAdd(&a.meta[pf::M_CUR + i], bcnt[i]);
  __syncthreads();
  for (int t = gw; t < a.M; t += nwarps) {
    const int ow = a.push ? t / a.rows : 0;  // push: the token's row is at its owner
    int row = -1;
    if (lane < 8) {
      const int v = a.pidx[t * 8 + lane];
      if (v >= 0) {
        row = bbase[v >> 24] + (v & 0xFFFFFF);
        if (a.push) a.rowtk[row] = ow << 24 | ((t - ow * a.rows) * 8 + lane);
      }
      a.pidx[t * 8 + lane] = row;
    }
    u32 live = __ballot_sync(~0u, row >= 0);
    if (!live || a.push) continue;  // (push: moe_pf_up fetches the rows as its tiles come up, see pf_fetch)
    const u32* xr = reinterpret_cast<const u32*>(a.x) + (size_t)t * 2048;
    // The row in 16-byte loads, permuted through shared memory, half a row at a time.
    uint4 v[16];
    const u32* sw = reinterpret_cast<const u32*>(srow[threadIdx.x >> 5]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < 8; ++j) v[8 * h + j] = reinterpret_cast<const uint4*>(xr)[256 * h + lane + 32 * j];
#pragma unroll
      for (int j = 0; j < 8; ++j) srow[threadIdx.x >> 5][lane + 32 * j] = v[8 * h + j];
      __syncwarp();
#pragma unroll
      for (int j = 8 * h; j < 8 * h + 8; ++j) {
        const int u = lane + 32 * j, b = 32 * (u >> 3) - 1024 * h + (u & 7);  // chunk u / 8's words q, + 8, + 16, + 24
        v[j] = make_uint4(sw[b], sw[b + 8], sw[b + 16], sw[b + 24]);
      }
      __syncwarp();
    }
    while (live) {
      const int k = __ffs(live) - 1;
      live &= live - 1;
      const int r = __shfl_sync(~0u, row, k);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int u = lane + 32 * j, c = u >> 3, q = u & 7;
        *reinterpret_cast<uint4*>(xs + ((size_t)c * a.pcap + r) * 128 + ((q ^ (r & 7)) << 4)) = v[j];
      }
    }
  }
}

// push: the rows of the gathered activations, one per claim in segment order (the order their tiles are used in;
// a tile waits for its slowest claim, 4 NVLink round trips per row: 2 rows measured 20-50 us worse per call),
// each read from its token's owner over NVLink in 16-byte loads. The owner publishes a row with the words of each
// 64-k chunk already in the wgmma operand order (push_input), so a 16-byte group only moves to its swizzled place
// (see moe_pf_scatter). A tile is ready when its rows are counted.
DEVI void pf_fetch(const PfArgs& a, const int* off) {
  using namespace pf;
  const int lane = threadIdx.x & 31;
  for (;;) {
    int r0 = lane == 0 ? atomicAdd(&a.meta[M_FQ], 1) : 0;
    r0 = __shfl_sync(~0u, r0, 0);
    if (r0 >= off[NSEG]) break;
    const u32 lo = __ballot_sync(~0u, off[lane] <= r0), hi = __ballot_sync(~0u, off[32 + lane] <= r0);
    const int s = hi ? 63 - __clz(hi) : 31 - __clz(lo);
    for (int r = r0; r < min(r0 + 1, off[s] + a.seg[s].pairs); ++r) {  // (the rest is padding, zeroed by the scatter)
      const int tk = a.rowtk[r];
      const uint4* xr = reinterpret_cast<const uint4*>(a.xsrc[tk >> 24]) + (size_t)((tk & 0xFFFFFF) >> 3) * 512;
      unsigned char* d = reinterpret_cast<unsigned char*>(a.xs) + (size_t)r * 128;
      for (int g = 0; g < 512; g += 128) {
        uint4 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = xr[g + lane + 32 * j];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int u = g + lane + 32 * j;  // group u & 7 of chunk u / 8
          *reinterpret_cast<uint4*>(d + (size_t)(u >> 3) * a.pcap * 128 + (((u ^ r) & 7) << 4)) = v[j];
        }
      }
    }
    __threadfence();
    if (lane == 0) atomicAdd(&a.meta[M_TR + off[NSEG + 1 + s] + (r0 - off[s]) / TILE_N], 1);
  }
}

// ---- grouped GEMM ----
// Warp 0 streams two rings: per 256 k, the tile's 256 weight rows of codes and their scales (two bulk copies, one
// contiguous block each in the repacked layout), and per 64 k the tile's activations (one copy). Warps 4-11 (two
// warpgroups) decode the weights to BF16 A fragments and run wgmma, each warp on one row-group pair (32 rows).
struct Ring {
  unsigned char* a;            // activation slots
  unsigned char* w;            // weight slots
  unsigned long long* afull;   // [NA], then aempty [NA], wfull [NW], wempty [NW]
  int as, ws;                  // slot indices
  u32 aph, wph;                // phases
};

template <int KK>
DEVI void pf_dec(const unsigned char* wsl, u32 (&A)[2][4][4], u32 (&R)[8], int pr, int lane) {
  if (KK == 0) {  // the block's scales: this lane's 3 words of the warp's row-group pair
    const u32* q = reinterpret_cast<const u32*>(wsl + 16 * 2048 + pr * 384 + lane * 12);
    s6o_bf(q[0], q[1], q[2], R, pf_s6m, pf_s6c);
  }
#pragma unroll
  for (int ri = 0; ri < 2; ++ri) {
    const uint4 q = *reinterpret_cast<const uint4*>(wsl + (2 * pr + ri) * 2048 + KK * 512 + lane * 16);
    const u32 sr = R[ri * 4 + KK];  // rows g (low half) and g + 8 (high half)
    const u32 qs[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      u32 o[4];
      codes(qs[jj], o);
      A[ri][jj][0] = bmul2s<0>(o[0], sr); A[ri][jj][1] = bmul2s<1>(o[1], sr);
      A[ri][jj][2] = bmul2s<0>(o[2], sr); A[ri][jj][3] = bmul2s<1>(o[3], sr);
    }
  }
}

template <int N>
DEVI void pf_mma(const unsigned char* asl, float (&acc)[2][N / 2], u32 (&A)[2][4][4]) {
  wg_fence();
  const u64 d = wg_desc(smem_u32(asl));
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    wgmma<N>(acc[0], A[0][jj], d + 2 * jj);
    wgmma<N>(acc[1], A[1][jj], d + 2 * jj);
  }
  wg_commit();
  wg_wait1();  // the previous stage's wgmmas (and its A fragments, the other buffer) are done
}

template <bool DOWN, int N, int KK>
DEVI void pf_stage(const unsigned char* wsl, const unsigned char* asl, float (&acc)[2][N / 2], u32 (&A)[2][4][4],
                   u32 (&R)[8], int pr, int lane) {
  pf_dec<KK>(wsl, A, R, pr, lane);
  pf_mma<N>(asl, acc, A);
}

template <bool DOWN, int N>
DEVI void pf_item(const PfArgs& a, Ring& rg, unsigned char* stg, int4 item, int cw, int w, int lane, int ctid) {
  using namespace pf;
  using C = Cfg<DOWN>;
  const int e = item.x, p0 = item.y, n = item.z, rb = item.w;
  const int pr = 4 * cw + w;  // this warp's row-group pair: tile rows 32 pr .. 32 pr + 31
  unsigned long long* aempty = rg.afull + C::NA;
  unsigned long long* wfull = aempty + C::NA;
  unsigned long long* wempty = wfull + NW;
  float acc[2][N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[0][i] = acc[1][i] = 0.f;
  u32 R[8];
  u32 A[2][2][4][4];  // A fragments, double buffered: a stage's wgmmas run while the next stage decodes
  // Released: an activation slot after the next stage's wait_group 1 (its wgmmas done), a weight slot once decoded.
  int prev = -1;
  auto astep = [&]() {
    __syncwarp();
    if (prev >= 0 && lane == 0) mbar_arrive(smem_u32(&aempty[prev]));
    prev = rg.as;
    if (++rg.as == C::NA) { rg.as = 0; rg.aph ^= 1; }
  };
  auto awaitn = [&]() { mbar_wait(smem_u32(&rg.afull[rg.as]), rg.aph); };
  // Pipelined over two 256-k blocks, drained after them (in flight across the loop's back edge, ptxas would serialize
  // the wgmmas); the first stage after a drain is decoded before the drain, while the last wgmmas run (here the first).
  mbar_wait(smem_u32(&wfull[rg.ws]), rg.wph);
  pf_dec<0>(rg.w + rg.ws * W_SLOT, A[0], R, pr, lane);
#pragma unroll 1
  for (int kc0 = 0; kc0 < 16; kc0 += 2) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (u) mbar_wait(smem_u32(&wfull[rg.ws]), rg.wph);
      const unsigned char* wsl = rg.w + rg.ws * W_SLOT;
      if (kc0 + u) awaitn();  // (the item's first stage was waited for by the caller)
      if (u) pf_stage<DOWN, N, 0>(wsl, rg.a + rg.as * A_SLOT, acc, A[0], R, pr, lane);
      else pf_mma<N>(rg.a + rg.as * A_SLOT, acc, A[0]);
      astep();
      awaitn();
      pf_stage<DOWN, N, 1>(wsl, rg.a + rg.as * A_SLOT, acc, A[1], R, pr, lane);
      astep();
      awaitn();
      pf_stage<DOWN, N, 2>(wsl, rg.a + rg.as * A_SLOT, acc, A[0], R, pr, lane);
      astep();
      awaitn();
      pf_stage<DOWN, N, 3>(wsl, rg.a + rg.as * A_SLOT, acc, A[1], R, pr, lane);
      astep();
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&wempty[rg.ws]));
      if (++rg.ws == NW) { rg.ws = 0; rg.wph ^= 1; }
    }
    if (kc0 < 14) {  // stage 3's wgmmas run: A[0] (stage 2's, done) and R are free
      mbar_wait(smem_u32(&wfull[rg.ws]), rg.wph);
      pf_dec<0>(rg.w + rg.ws * W_SLOT, A[0], R, pr, lane);
    }
    wg_wait0();
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&aempty[prev]));
    prev = -1;
  }
  pin<N>(acc[0]);
  pin<N>(acc[1]);
  const int g = lane >> 2, t = lane & 3, odd = g & 1;
  if (!DOWN) {
    // Through shared memory, then two bulk copies of the tile's n8 rows, which the next item does not wait for.
    const int n8 = (n + 7) & ~7;
    if (ctid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");  // (the previous item's copies)
    consumer_sync();
    // Rows 16 j + 0..7 of a row group are gate rows, + 8..15 the up rows of intermediates 8 j + 0..7. This
    // warpgroup's 128 rows give the 64 intermediates of chunk 2 rb + cw: row group 2 pr + ri, lane group g
    // is intermediate 16 w + 8 ri + g of the chunk, i.e. 16-byte group 4 ri + g / 2, bytes 4 w + 2 (g & 1).
    const float gsf = a.seg[e].gs13 * GSCALE;
#pragma unroll
    for (int ri = 0; ri < 2; ++ri)
#pragma unroll
      for (int i = 0; i < N / 8; ++i) {
        const float g0 = acc[ri][4 * i] * gsf, g1 = acc[ri][4 * i + 1] * gsf;
        const float u0 = acc[ri][4 * i + 2] * gsf, u1 = acc[ri][4 * i + 3] * gsf;
        const u32 h0 = f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0);  // token 8 i + 2 t
        const u32 h1 = f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1);  // token 8 i + 2 t + 1
        const u32 o = __shfl_xor_sync(~0u, odd ? h0 : h1, 4);        // lane g ^ 1
        const u32 word = odd ? (o | (h1 << 16)) : (h0 | (o << 16));
        const int tok = 8 * i + 2 * t + odd;
        const int c16 = (4 * ri + (g >> 1)) ^ (tok & 7);  // (128B swizzle)
        *reinterpret_cast<u32*>(stg + cw * (TILE_N * 128) + tok * 128 + c16 * 16 + 4 * w) = word;
      }
    consumer_sync();
    if (ctid == 0) {
      unsigned char* hb = reinterpret_cast<unsigned char*>(a.hb);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      for (int c = 0; c < 2; ++c)
        bulk_s2g(hb + ((size_t)(2 * rb + c) * a.pcap + p0) * 128, smem_u32(stg + c * (TILE_N * 128)), n8 * 128);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
  } else {
    // y rows (16 (2 pr + ri) + g, + 8) of tokens 8 i + 2 t (+1); lanes g and g ^ 1 swap so that each stores a
    // row pair of one token: per store, 16 contiguous bytes of 8 tokens' rows.
    const float gsf = a.seg[e].gs2 * GSCALE;
    unsigned char* y = reinterpret_cast<unsigned char*>(a.xs) + ((size_t)rb * a.pcap + p0) * 512;
    unsigned char* ys = stg + pr * 16 * YROW;  // push: this warp's 16 tokens x 32 dims
    int tk[N / 8];  // push: rowtk of this lane's tokens (lane / 4) + 8 m, loaded before they are needed
#pragma unroll
    for (int m = 0; m < N / 8; ++m) tk[m] = a.push && (lane >> 2) + 8 * m < n ? a.rowtk[p0 + (lane >> 2) + 8 * m] : 0;
#pragma unroll
    for (int j = 0; j < N / 16; ++j) {
#pragma unroll
      for (int ri = 0; ri < 2; ++ri)
#pragma unroll
        for (int i = 2 * j; i < 2 * j + 2; ++i) {
          const u32 a0 = f2bf(acc[ri][4 * i] * gsf), b0 = f2bf(acc[ri][4 * i + 1] * gsf);
          const u32 a1 = f2bf(acc[ri][4 * i + 2] * gsf), b1 = f2bf(acc[ri][4 * i + 3] * gsf);
          const u32 o = __shfl_xor_sync(~0u, odd ? (a0 | (a1 << 16)) : (b0 | (b1 << 16)), 4);
          const u32 w0 = odd ? ((o & 0xFFFFu) | (b0 << 16)) : (a0 | (o << 16));
          const u32 w1 = odd ? ((o >> 16) | (b1 << 16)) : (a1 | (o & 0xFFFF0000u));
          const int tok = 8 * i + 2 * t + odd;
          unsigned char* dst = a.push ? ys + (tok - 16 * j) * YROW + (16 * ri + (g & ~1)) * 2
                                      : y + tok * 512 + (16 * (2 * pr + ri) + (g & ~1)) * 2;
          if (a.push || tok < n) {
            *reinterpret_cast<u32*>(dst) = w0;
            *reinterpret_cast<u32*>(dst + 16) = w1;
          }
        }
      if (a.push) {
        // 16-byte stores of each token's 64 bytes to its owner: recv[owner][token - owner * rows][slot][dims]
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int lt = (lane >> 2) + 8 * h, tok = 16 * j + lt;
          if (tok < n) {
            const int ow = tk[2 * j + h] >> 24, slot = tk[2 * j + h] & 0xFFFFFF;
            unsigned char* dst =
                reinterpret_cast<unsigned char*>(a.recv[ow]) + ((size_t)slot * 4096 + rb * 256 + 32 * pr) * 2;
            *reinterpret_cast<uint4*>(dst + (lane & 3) * 16) =
                *reinterpret_cast<const uint4*>(ys + lt * YROW + (lane & 3) * 16);
          }
        }
        __syncwarp();
      }
    }
  }
}

template <bool DOWN>
DEVI void pf_gemm(const PfArgs& a) {
  using namespace pf;
  using C = Cfg<DOWN>;
  extern __shared__ unsigned char pf_smem[];
  Ring rg;
  rg.a = pf_smem + ((1024 - (smem_u32(pf_smem) & 1023)) & 1023);
  rg.w = rg.a + C::NA * A_SLOT;
  unsigned char* stg = rg.w + NW * W_SLOT;
  rg.afull = reinterpret_cast<unsigned long long*>(stg + C::STG_B);
  unsigned long long* aempty = rg.afull + C::NA;
  unsigned long long* wfull = aempty + C::NA;
  unsigned long long* wempty = wfull + NW;
  int4* hdr = reinterpret_cast<int4*>(wempty + NW);  // per activation slot: (segment, row0, pairs, row block)
  int* off = reinterpret_cast<int*>(hdr + C::NA);  // [NSEG + 1] row offsets, [NSEG + 1] tile offsets
  int* toff = off + NSEG + 1;
  rg.as = rg.ws = 0;
  rg.aph = rg.wph = 0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (warp == 0) {
    pf_offsets(a.seg, off, toff);
  } else if (tid == 32) {
    for (int i = 0; i < C::NA; ++i) {
      mbar_init(smem_u32(&rg.afull[i]), 1);
      mbar_init(smem_u32(&aempty[i]), 8);
    }
    for (int i = 0; i < NW; ++i) {
      mbar_init(smem_u32(&wfull[i]), 1);
      mbar_init(smem_u32(&wempty[i]), 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int total = toff[NSEG] * C::NRB, nlocal = toff[32] * C::NRB;
  const int nfirst =
      min((int)gridDim.x / 4, (int)(((long long)gridDim.x * (total - nlocal) + total - 1) / max(total, 1)));
  const int nst = DOWN ? 0 : (nseg_of(toff) - 32) * NCH;
  if ((int)blockIdx.x < (nst ? 16 : 0)) {
    // 16 CTAs (measured: fewer leave a rank with 4 experts to stage behind, more cost GEMM time) first copy received
    // experts' weights (both kernels') from their owners into local memory chunk by chunk, each counted for its segment.
    for (;;) {
      if (tid == 0) hdr[0].x = atomicAdd(&a.meta[M_Q + 4], 1);
      __syncthreads();
      const int ch = hdr[0].x, sg = 32 + ch / NCH, k = ch % NCH;
      __syncthreads();
      if (ch >= nst) break;
      const int p = a.seg[sg].expert, t = (k >= 64) + (k >= 70) + (k >= 102);  // tensor: w13, s13, w2, s2
      const int k0 = t == 0 ? 0 : t == 1 ? 64 : t == 2 ? 70 : 102, per = t == 0 ? 64 : t == 1 ? 6 : t == 2 ? 32 : 3;
      const unsigned char* base = reinterpret_cast<const unsigned char*>(a.experts[6 * (p >> 5) + t + (t > 1)]);
      const uint4* src = reinterpret_cast<const uint4*>(base + ((size_t)(p & 31) * per + k - k0) * CH);
      uint4* dst = reinterpret_cast<uint4*>(a.stage + ((size_t)(sg - 32) * NCH + k) * CH);
      for (int i = tid; i < CH / 16; i += 16 * 384) {
        uint4 v[16];
#pragma unroll
        for (int u = 0; u < 16; ++u)
          if (i + u * 384 < CH / 16) v[u] = src[i + u * 384];
#pragma unroll
        for (int u = 0; u < 16; ++u)
          if (i + u * 384 < CH / 16) dst[i + u * 384] = v[u];
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) atomicAdd(&a.meta[M_RDY + sg], 1);
    }
  }
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (warp != 0) {
      if (!DOWN && a.push) pf_fetch(a, off);
      return;
    }
    // Producer. Items in the order (expert, group of up to TILE_G token tiles, row block, tile): concurrent items
    // share weights in L2, and a group's activations stay there while its row blocks stream. Two queues: the items
    // of this rank's experts, and those of received ones, which a share of the CTAs takes first once staged.
    int* queue = a.meta + M_Q + (DOWN ? 2 : 0);
    const unsigned char* act = reinterpret_cast<const unsigned char*>(DOWN ? a.hb : a.xs);
    for (int first = (int)blockIdx.x < nfirst;;) {
      int q = total;
      if (lane == 0) {
        int pref = first;
        if (first && !DOWN) {  // received items first only once the next one's segment is staged (and fetched)
          const int nx = *reinterpret_cast<volatile int*>(&queue[1]) + nlocal;
          int e = 32;
          while (e < NSEG - 1 && toff[e + 1] * C::NRB <= nx) ++e;
          pref = nx < total && pf_count(a, M_RDY + e) >= NCH && (!a.push || pf_count(a, M_FQ) >= off[e + 1]);
        }
        for (int k = 0; k < 2 && q >= total; ++k) {
          const int rem = k != pref;  // the preferred queue, then the other
          q = atomicAdd(&queue[rem], 1) + (rem ? nlocal : 0);
          if (q >= (rem ? total : nlocal)) q = total;
        }
      }
      q = __shfl_sync(~0u, q, 0);
      if (q >= total) break;
      const u32 lo = __ballot_sync(~0u, toff[lane] * C::NRB <= q);
      const u32 hi = __ballot_sync(~0u, toff[32 + lane] * C::NRB <= q);
      const int e = hi ? 63 - __clz(hi) : 31 - __clz(lo);
      const PfSeg& sg = a.seg[e];
      const int r = q - toff[e] * C::NRB, g0 = r / (TILE_G * C::NRB) * TILE_G;
      const int gt = min(TILE_G, toff[e + 1] - toff[e] - g0), r2 = r - g0 * C::NRB;
      const int rb = r2 / gt, tile = g0 + (r2 - rb * gt);
      const int p0 = off[e] + tile * TILE_N, n = min(TILE_N, sg.pairs - tile * TILE_N);
      const u32 abytes = ((n + 15) & ~15) * 128;
      // the item's 256 rows: per 256-k block kc, 16 row groups of 2 KB codes and 256 rows of scales, contiguous
      if (lane == 0 && (e >= 32 || (!DOWN && a.push))) {
        // Wait for a received expert's staged weights and, with push, the tile's rows (pf_fetch, warps 1-3, item order).
        if (!DOWN && e >= 32) pf_wait(a, M_RDY + e, NCH);
        if (!DOWN && a.push) pf_wait(a, M_TR + toff[e] + tile, (n + 7) & ~7);
        asm volatile("fence.proxy.async.global;" ::: "memory");  // (the bulk copies read what generic stores wrote)
      }
      __syncwarp();
      const unsigned char* wsrc = (DOWN ? sg.w2 : sg.w13) + (size_t)rb * 16 * 2048;
      const unsigned char* ssrc = (DOWN ? sg.s2 : sg.s13) + (size_t)rb * 256 * SBR;
      for (int kc = 0; kc < 16; ++kc) {
        if (lane == 0) {
          mbar_wait(smem_u32(&wempty[rg.ws]), rg.wph ^ 1);
          const u32 fb = smem_u32(&wfull[rg.ws]), sb = smem_u32(rg.w + rg.ws * W_SLOT);
          mbar_arrive_tx(fb, 16 * 2048 + 256 * SBR);
          bulk_g2s(sb, wsrc + (size_t)kc * C::R * 128, 16 * 2048, fb);
          bulk_g2s(sb + 16 * 2048, ssrc + (size_t)kc * C::R * SBR, 256 * SBR, fb);
          for (int kk = 0; kk < 4; ++kk) {
            mbar_wait(smem_u32(&aempty[rg.as]), rg.aph ^ 1);
            const u32 fa = smem_u32(&rg.afull[rg.as]);
            hdr[rg.as] = make_int4(e, p0, n, rb);
            mbar_arrive_tx(fa, abytes);
            bulk_g2s(smem_u32(rg.a + rg.as * A_SLOT), act + ((size_t)(4 * kc + kk) * a.pcap + p0) * 128, abytes, fa);
            if (++rg.as == C::NA) { rg.as = 0; rg.aph ^= 1; }
          }
        }
        if (++rg.ws == NW) { rg.ws = 0; rg.wph ^= 1; }
      }
    }
    if (lane == 0) {  // no more items: an activation stage with expert -1
      mbar_wait(smem_u32(&aempty[rg.as]), rg.aph ^ 1);
      hdr[rg.as] = make_int4(-1, 0, 0, 0);
      mbar_arrive(smem_u32(&rg.afull[rg.as]));
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const int cw = (warp >> 2) - 1, w = warp & 3, ctid = tid - 128;
  for (;;) {
    mbar_wait(smem_u32(&rg.afull[rg.as]), rg.aph);
    const int4 item = hdr[rg.as];
    if (item.x < 0) break;
    switch ((item.z + 15) >> 4) {
      case 1: pf_item<DOWN, 16>(a, rg, stg, item, cw, w, lane, ctid); break;
      case 2: pf_item<DOWN, 32>(a, rg, stg, item, cw, w, lane, ctid); break;
      case 3: pf_item<DOWN, 48>(a, rg, stg, item, cw, w, lane, ctid); break;
      case 4: pf_item<DOWN, 64>(a, rg, stg, item, cw, w, lane, ctid); break;
      case 5: pf_item<DOWN, 80>(a, rg, stg, item, cw, w, lane, ctid); break;
      case 6: pf_item<DOWN, 96>(a, rg, stg, item, cw, w, lane, ctid); break;
      case 7: pf_item<DOWN, 112>(a, rg, stg, item, cw, w, lane, ctid); break;
      default: pf_item<DOWN, 128>(a, rg, stg, item, cw, w, lane, ctid); break;
    }
  }
  if (!DOWN && ctid == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");  // hb is complete at exit
  if (DOWN && a.push) {
    // This CTA's y stores are done: make them visible, then count the CTA at every owner.
    __threadfence_system();
    consumer_sync();
    if (ctid < a.nranks) asm volatile("red.release.sys.global.add.s32 [%0], 1;" :: "l"(a.arrive[ctid]) : "memory");
  }
}
extern "C" __global__ void __launch_bounds__(384, 1) moe_pf_up(const PfArgs a) { pf_gemm<false>(a); }
extern "C" __global__ void __launch_bounds__(384, 1) moe_pf_down(const PfArgs a) { pf_gemm<true>(a); }

// ---- push_input: group g (16 bytes) of y holds words g % 8 + {0, 8, 16, 24} of 64-k chunk g / 8 of x [rows][4096] ----
struct PfPublish {
  const u32* x;
  uint4* y;
  int groups;
};
extern "C" __global__ void __launch_bounds__(256) moe_pf_publish(const PfPublish a) {
  const int g = blockIdx.x * 256 + threadIdx.x;
  if (g >= a.groups) return;
  const u32* c = a.x + (size_t)(g >> 3) * 32 + (g & 7);
  a.y[g] = make_uint4(c[0], c[8], c[16], c[24]);
}

// ---- combine: out[t] = sum over t's slots computed here of w * RMSNorm(nw * y), FP32, as SGLang's finalize ----
// With push, block b combines this rank's token rank * rows + b over all 8 slots, once every rank's down kernel has
// signalled (8 x its grid arrivals; the host zeroes the counter afterwards).
extern "C" __global__ void __launch_bounds__(256) moe_pf_combine(const PfArgs a) {
  __shared__ float red[2][8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t = a.push ? a.rank * a.rows + blockIdx.x : blockIdx.x;
  const int rb = tid >> 4, col = (tid & 15) * 16;  // this thread's 16 columns: rb * 256 + col + 0..15
  if (a.push && tid == 0) {
    u64 t0, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (int c = 0; c < a.nranks * a.ngrid;) {
      asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(c) : "l"(a.arrive[a.rank]) : "memory");
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
      if (now - t0 > 60000000000ull) __trap();  // a peer never finished: fail instead of hanging
    }
  }
  if (a.push) __syncthreads();
  float nwv[16], acc[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 f = reinterpret_cast<const float4*>(a.nw + rb * 256 + col)[i];
    nwv[4 * i] = f.x; nwv[4 * i + 1] = f.y; nwv[4 * i + 2] = f.z; nwv[4 * i + 3] = f.w;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  int par = 0;
  for (int k = 0; k < 8 && t < a.M; ++k) {
    const int p = a.push ? ((unsigned)a.ids[t * 8 + k] < (unsigned)(32 * a.nranks) ? 0 : -1) : a.pidx[t * 8 + k];
    if (p < 0) continue;
    const unsigned char* y = reinterpret_cast<const unsigned char*>(a.push ? a.recv[a.rank] : a.xs);
    const uint4* src = reinterpret_cast<const uint4*>(
        y + (a.push ? ((size_t)(blockIdx.x * 8 + k) * 4096 + rb * 256 + col) * 2
                    : ((size_t)rb * a.pcap + p) * 512 + col * 2));
    const uint4 y0 = src[0], y1 = src[1];
    const u32 yw[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
    float v[16], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[2 * i] = u2f(yw[i] << 16) * nwv[2 * i];
      v[2 * i + 1] = u2f(yw[i] & 0xFFFF0000u) * nwv[2 * i + 1];
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) ss += v[i] * v[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
    if (lane == 0) red[par][warp] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[par][i];
    par ^= 1;
    const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f), sc = a.tw[t * 8 + k];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] += (v[i] * r) * sc;
  }
  u32 o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = reinterpret_cast<uint4*>(a.out + (size_t)blockIdx.x * 4096 + rb * 256 + col);
  dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
  dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}
"""
)


PF_TILE_N = 128  # pf::TILE_N, pairs per token tile
PF_A_SLOT, PF_W_SLOT, PF_NW = (
    PF_TILE_N * 128,
    16 * 2048 + 256 * 12,
    2,
)  # pf::A_SLOT, W_SLOT, NW
PF_NR, PF_NSEG = 8, 64  # pf::NR (ranks sharing experts, at most), pf::NSEG
PF_META = PF_NR * 32 * PF_NR * 2 + 2 * PF_NSEG + 64  # pf::M_RDY + NSEG
PF_STAGE = 4 * 105 * 262144  # pf::NSTAGE * NCH * CH: staged received experts


def _pf_smem(down: bool) -> int:
    """Dynamic shared memory of moe_pf_up / moe_pf_down (pf::Cfg): 1 KB alignment slack, the activation and weight
    rings, the epilogue's staging buffer and 1 KB of barriers and tables."""
    stg = 8 * 16 * 80 if down else 2 * PF_TILE_N * 128
    na = (SMEM_MAX - 2048 - stg - PF_NW * PF_W_SLOT) // PF_A_SLOT
    return 1024 + na * PF_A_SLOT + PF_NW * PF_W_SLOT + stg + 1024


class _PfArgs(ctypes.Structure):  # PREFILL_SRC's PfArgs
    _fields_ = (
        [
            (n, ctypes.c_void_p)
            for n in "x ids tw nw experts xs hb out meta stage pidx seg rowtk".split()
        ]
        + [
            ("xsrc", ctypes.c_void_p * PF_NR),
            ("recv", ctypes.c_void_p * PF_NR),
            ("arrive", ctypes.c_void_p * PF_NR),
        ]
        + [
            (n, ctypes.c_int)
            for n in ("M", "rank", "nranks", "pcap", "rows", "share", "push", "ngrid")
        ]
    )


class _PfPublish(ctypes.Structure):  # PREFILL_SRC's PfPublish
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("groups", ctypes.c_int),
    ]


def _pf_program():
    return PREFILL_SRC.replace(
        "//WGMMA_SPECIALIZATIONS\n",
        "".join(_wgmma_src(n) for n in range(16, PF_TILE_N + 1, 16)),
    )


_PF_MODULE = []


def _pf_module() -> NvrtcModule:
    """PREFILL_SRC: one NVRTC program, six kernels."""
    if not _PF_MODULE:
        smem = {"moe_pf_up": _pf_smem(False), "moe_pf_down": _pf_smem(True)}
        names = (
            "moe_pf_count",
            "moe_pf_plan",
            "moe_pf_scatter",
            "moe_pf_up",
            "moe_pf_down",
            "moe_pf_combine",
            "moe_pf_publish",
        )
        _PF_MODULE.append(
            NvrtcModule([(_pf_program(), [], {n: smem.get(n, 0) for n in names})])
        )
    return _PF_MODULE[0]


# ------------------------------------------------------------------ weights ------------------------------------------
_POS = [  # per A register (o) and half (h): bit positions of (sign, m2, m1, m0) in the packed word
    [(15, 8, 7, 6), (31, 24, 23, 22)],  # q & M
    [(11, 4, 3, 2), (27, 20, 19, 18)],  # rotl(q, 4) & M
    [(5, 30, 29, 28), (21, 14, 13, 12)],  # rotl(q, 10) & M
    [
        (9, 26, 1, 0),
        (25, 10, 17, 16),
    ],  # rotl(q, 6) & 0x80C080C0 | rotl(q, 14) & 0x01000100
]


def _repack(packed, sf, rows=None):
    """packed uint8 [R, 2048], sf fp8 [R, 256] -> (words int32 [R*512], scales uint8 [R*256])."""
    R = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(R, 4096)
    sb = sf.view(torch.uint8)
    # A zero block scale makes its 16 values zero whatever their codes: store zero codes.
    codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
    if rows is not None:
        codes, sb = codes[rows], sb[rows]
    # rows: rg, rowhalf, g ; k: kc, kk, tig, jj, pairsel, h
    c = (
        codes.view(R // 16, 2, 8, 16, 4, 4, 4, 2, 2)
        .permute(3, 0, 4, 2, 5, 6, 7, 1, 8)
        .reshape(-1, 8)
        .to(torch.int64)
    )
    q = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
    for v in range(8):  # v = (pairsel*2 + rowhalf)*2 + h
        sgn, m2, m1, m0 = _POS[v // 2][v % 2]
        q |= (
            ((c[:, v] >> 3) & 1) << sgn
            | ((c[:, v] >> 2) & 1) << m2
            | ((c[:, v] >> 1) & 1) << m1
            | (c[:, v] & 1) << m0
        )
    # scales: rg, rowhalf, g ; block: kc, kk, tig -> kc, rg, g, tig, kk, rowhalf
    s = (
        sb.reshape(R // 16, 2, 8, 16, 4, 4)
        .permute(3, 0, 2, 5, 4, 1)
        .contiguous()
        .flatten()
    )
    return q.view(torch.int32).view(-1, 2)[:, 0].contiguous(), s


def _pack_s6(s):
    """[count, rows * 256] scale bytes in _repack's order -> the 6-bit layout s6o_bf decodes (f = byte - 0x40, zero
    scales as 0): per row-group pair and lane, pairs P(rg, kk) = (row g, row g + 8) of 64-k chunk kk in three words."""
    count = s.shape[0]
    v = (
        s.view(count, -1, 2, 32, 8).permute(0, 1, 3, 2, 4).to(torch.int64)
    )  # [count][rg pair][lane][rg][kk * 2 + rh]
    f = torch.where(v == 0, torch.zeros_like(v), v - 0x40)
    P = lambda rg, kk: (f[..., rg, 2 * kk], f[..., rg, 2 * kk + 1])  # noqa: E731
    (al, ah), (bl, bh), (cl, ch), (dl, dh) = P(0, 0), P(1, 0), P(0, 1), P(1, 1)
    (el, eh), (fl, fh), (gl, gh), (hl, hh) = P(0, 2), P(1, 2), P(0, 3), P(1, 3)
    w0 = (
        (al << 4) | (ah << 20) | (bl << 10) | (bh << 26) | (gl & 15) | ((gh & 15) << 16)
    )
    w1 = (
        (cl << 4) | (ch << 20) | (dl << 10) | (dh << 26) | (hl & 15) | ((hh & 15) << 16)
    )
    w2 = (
        (el << 4)
        | (eh << 20)
        | (fl << 10)
        | (fh << 26)
        | (gl >> 4)
        | ((hl >> 4) << 2)
        | ((gh >> 4) << 16)
        | ((hh >> 4) << 18)
    )
    words = torch.stack((w0, w1, w2), -1)
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    return words.contiguous().view(count, -1).view(torch.uint8)


# ------------------------------------------------------------------ SGLang API ---------------------------------------
def is_supported(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    top_k: int,
    group_size: int,
) -> bool:
    """Shapes this kernel is built for, where nvrtc_supported (the layer's scales: supports_scales)."""
    if not nvrtc_supported():
        return False
    return (hidden_size, intermediate_size, num_local_experts, top_k, group_size) == (
        H,
        I,
        NLOCAL,
        TOPK,
        16,
    )


class W4A16Experts:
    """One layer's local NVFP4 experts, repacked for the kernel (one copy of the weights)."""

    @staticmethod
    def supports_scales(*scales: torch.Tensor) -> bool:
        """Every block scale byte is 0 or 0x40..0x7E: exact as the kernel's 6-bit fields (the Muse checkpoint's are
        80..126)."""
        return all(
            bool((((b >= 0x40) & (b <= 0x7E)) | (b == 0)).all())
            for b in (s.view(torch.uint8) for s in scales)
        )

    def __init__(
        self,
        *,
        w13: torch.Tensor,  # uint8 [E, 2I, H/2], gate rows then up rows
        w13_sf: torch.Tensor,  # float8_e4m3fn [E, 2I, H/16]
        w13_gs: torch.Tensor,  # float32 [E]
        w2: torch.Tensor,  # uint8 [E, H, I/2]
        w2_sf: torch.Tensor,  # float8_e4m3fn [E, H, I/16]
        w2_gs: torch.Tensor,  # float32 [E]
        local_start: int,
    ) -> None:
        dev, count = w13.device, w13.shape[0]
        assert count == NLOCAL, count
        if not self.supports_scales(w13_sf, w2_sf):
            raise ValueError(
                "W4A16Experts: a block scale byte outside 0 / 0x40..0x7E (check supports_scales first)"
            )
        j, r = (
            torch.arange(512, device=dev).view(512, 1),
            torch.arange(16, device=dev).view(1, 16),
        )
        rows13 = torch.where(
            r < 8, 8 * j + r, 4096 + 8 * j + (r - 8)
        ).flatten()  # group j: gate 8j.., then up 8j..
        self.w13 = torch.empty((count, 8192 * 512), dtype=torch.int32, device=dev)
        s13 = torch.empty((count, 8192 * 256), dtype=torch.uint8, device=dev)
        self.w2 = torch.empty((count, 4096 * 512), dtype=torch.int32, device=dev)
        s2 = torch.empty((count, 4096 * 256), dtype=torch.uint8, device=dev)
        for e in range(count):
            self.w13[e], s13[e] = _repack(w13[e], w13_sf[e], rows13)
            self.w2[e], s2[e] = _repack(w2[e], w2_sf[e])
        self.s13, self.s2 = _pack_s6(s13), _pack_s6(s2)
        del s13, s2
        self.gs13, self.gs2 = (
            w13_gs.to(torch.float32).contiguous(),
            w2_gs.to(torch.float32).contiguous(),
        )
        self.ctr = torch.zeros(
            CTR_WORDS, dtype=torch.int32, device=dev
        )  # (kept consistent by the kernels)
        # the bs 1-16 kernels' split down rows, [parity][pair][H], zeroed again by the next such call
        self.ykz = torch.zeros(2 * 256 * H, dtype=torch.float32, device=dev)
        self.zero = torch.zeros(
            16, dtype=torch.int32, device=dev
        )  # (the Params slots no kernel here reads)
        self.local_start = local_start
        self.sms = torch.cuda.get_device_properties(dev).multi_processor_count
        # The large path's expert table ([nranks][6] tensor pointers): this rank's only, until share_experts
        self.rank, self.share, self.exchange = local_start // NLOCAL, False, None
        self.nranks = self.rank + 1
        self.peer_table = torch.zeros((self.nranks, 6), dtype=torch.int64, device=dev)
        self.peer_table[self.rank] = torch.tensor(
            [t.data_ptr() for t in self._tensors()], dtype=torch.int64
        )
        _module()
        _pf_module()

    def _tensors(self):
        return self.w13, self.s13, self.gs13, self.w2, self.s2, self.gs2

    def checksums(self, slots, tensors=None) -> torch.Tensor:
        """int64 [len(slots)]: a checksum of each of these local experts (or of staged copies, one row each)."""
        total = 0
        for k, t in enumerate(tensors or [t[slots] for t in self._tensors()]):
            v = t.view(len(slots), -1)
            total = total + (k + 1) * (
                v.view(torch.int32) if v.is_floating_point() else v
            ).sum(1, dtype=torch.int64)
        return total

    def take(self, sources) -> list:
        """Staged copies, one row per entry of sources: the six tensors of the expert now in that global slot,
        read from its owner through the shared expert table (share_experts). Changes nothing."""
        from cuda.bindings import driver

        table = self.peer_table.tolist()
        staged = [t.new_empty((len(sources),) + t.shape[1:]) for t in self._tensors()]
        torch.cuda.synchronize()
        for k, t in enumerate(staged):
            size = t[0].numel() * t.element_size()
            for i, g in enumerate(sources):
                src = table[g // NLOCAL][k] + g % NLOCAL * size
                NvrtcModule._check(
                    driver.cuMemcpy(t.data_ptr() + i * size, src, size)[0], "cuMemcpy"
                )
        torch.cuda.synchronize()  # (device-to-device copies return before they are done)
        return staged

    def place(self, slots, staged) -> None:
        """Overwrite these local experts with staged ones in place: every pointer to the tensors stays valid."""
        for t, new in zip(self._tensors(), staged):
            t[slots] = new
        torch.cuda.synchronize()

    def can_push(self, num_tokens: int) -> bool:
        """Whether forward(..., push=True) serves a batch of num_tokens (the same answer on every rank)."""
        ex = self.exchange
        return (
            ex is not None
            and num_tokens > LARGE_M
            and -(-num_tokens // self.nranks) <= ex.rows
        )

    def forward(
        self,
        x: torch.Tensor,  # bfloat16 [M, H], already through the pre-expert norm
        topk_ids: torch.Tensor,  # [M, TOPK] global expert ids
        topk_weights: torch.Tensor,  # [M, TOPK]
        norm_weight: torch.Tensor,  # float32 [H], the post-expert norm's effective weight
        push: bool = False,
        out: torch.Tensor = None,  # bfloat16 [M, H] to write the result into (not with push)
    ) -> torch.Tensor:
        """bfloat16 [M, H]: sum over local routes of weight * RMSNorm(norm_weight * expert(x)).

        With push (see can_push), x is this rank's [R = ceil(M / nranks), H] token shard, pushed by every rank
        before the routing collective; returns the shard's whole sum, with no reduction."""
        M = topk_ids.shape[0]
        if M == 0:
            return x.new_empty((0, H))
        if M > LARGE_M:
            return self._forward_large(
                x, topk_ids, topk_weights, norm_weight, push, out
            )
        if M > MAX_M:
            return torch.cat(
                [
                    self.forward(
                        x[i : i + MAX_M],
                        topk_ids[i : i + MAX_M],
                        topk_weights[i : i + MAX_M],
                        norm_weight,
                    )
                    for i in range(0, M, MAX_M)
                ]
            )
        x = x.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        kc = _kernel_cfg(M)
        rw, nt, ks2, ns, mw = kc
        pmax, dev, T = M * TOPK, x.device, 8 * nt
        tiles_max = NLOCAL + (pmax + T - 1) // T
        inter = torch.empty(
            tiles_max * (2 * rw) * T * (256 * (8 // rw) + 8),
            dtype=torch.bfloat16,
            device=dev,
        )
        xs = (
            torch.empty_like(inter) if nt >= 4 else inter
        )  # (tiles of 4+ groups gather their activations)
        # (the bs 1-16 kernels add their split down pieces into the self-cleaning ykz)
        ypart = (
            self.ykz
            if rw == 4
            else torch.empty((max(ks2, 8), pmax, H), dtype=torch.float32, device=dev)
        )
        if out is None:
            out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
        ssq = torch.empty(pmax * 64, dtype=torch.float32, device=dev)
        yh = torch.empty((pmax, H), dtype=torch.bfloat16, device=dev)
        # per-CTA scratch of the one-k-warp kernels' epilogue bulk stores (64 x 1040 B per CTA)
        gscr = (
            torch.empty(self.sms * 64 * 1040 // 4, dtype=torch.int32, device=dev)
            if rw == 8
            else self.zero
        )
        z = self.zero.data_ptr()
        p = _ParamsC(
            x.data_ptr(),
            ids.data_ptr(),
            tw.data_ptr(),
            M,
            self.local_start,
            self.w13.data_ptr(),
            self.s13.data_ptr(),
            self.gs13.data_ptr(),
            self.w2.data_ptr(),
            self.s2.data_ptr(),
            self.gs2.data_ptr(),
            norm_weight.data_ptr(),
            inter.data_ptr(),
            ypart.data_ptr(),
            out.data_ptr(),
            self.ctr.data_ptr(),
            pmax,
            xs.data_ptr(),
            ssq.data_ptr(),
            z,
            yh.data_ptr(),
            (ctypes.c_void_p * 4)(z, z, z, z),
            z,
            gscr.data_ptr(),
            (ctypes.c_void_p * 2)(z, z),
        )
        _module().launch(_name(kc), self.sms, 384, _SMEM[kc], p)
        return out

    def push_input(self, x: torch.Tensor) -> None:
        """Publish this rank's shard of the expert input for forward(..., push=True), whose kernels read it here:
        per 64-k chunk (32 words), the 16-byte group q holds words q, q + 8, q + 16, q + 24 (see moe_pf_scatter)."""
        assert x.dtype == torch.bfloat16 and x.shape[1] == H
        assert x.shape[0] <= self.exchange.rows
        x = x.contiguous()
        groups = x.numel() // 8
        p = _PfPublish(x.data_ptr(), self.exchange.xsend.data_ptr(), groups)
        _pf_module().launch("moe_pf_publish", -(-groups // 256), 256, 0, p)

    def _forward_large(
        self, x, topk_ids, topk_weights, norm_weight, push=False, out=None
    ):
        """M > LARGE_M (PREFILL_SRC): route on the GPU, the two grouped GEMMs, then the combine."""
        M, dev = topk_ids.shape[0], x.device
        x = x.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        rows = -(-M // self.nranks)  # tokens per slab (the SP shard)
        # Rows of the routed pairs: each segment padded to 8 rows, M * TOPK pairs at most.
        pcap = (M * TOPK + PF_NSEG * 7 + 7) // 8 * 8
        # [64 chunks of 64 k][pcap rows][64] in the wgmma operand order (+ rows read past the last tile): the gathered
        # activations, later overwritten by the down output [16][pcap][256]; and the SwiGLU output.
        xs = torch.empty((64 * pcap + 16) * 64, dtype=torch.bfloat16, device=dev)
        hb = torch.empty_like(xs)
        # unit counts, cursors, queues, unit segments, staged chunks; fetched rows per token tile (pf::M_TR)
        meta = torch.zeros(
            PF_META + PF_NSEG + pcap // PF_TILE_N, dtype=torch.int32, device=dev
        )
        pidx = torch.empty(M * TOPK, dtype=torch.int32, device=dev)
        seg = torch.empty(PF_NSEG * 48, dtype=torch.uint8, device=dev)  # PfSeg[NSEG]
        # Units of other ranks' experts are taken only when an expert has a tile's worth of pairs on average.
        share = self.share and M * TOPK >= PF_TILE_N * 32 * self.nranks
        stage = torch.empty(PF_STAGE if share else 16, dtype=torch.uint8, device=dev)
        ex = self.exchange if push else None
        rowtk = torch.empty(pcap, dtype=torch.int32, device=dev) if ex else self.zero
        if out is None or ex:
            out = torch.empty((rows if ex else M, H), dtype=torch.bfloat16, device=dev)
        z = (ctypes.c_void_p * PF_NR)()
        p = _PfArgs(
            x.data_ptr(),
            ids.data_ptr(),
            tw.data_ptr(),
            norm_weight.data_ptr(),
            self.peer_table.data_ptr(),
            xs.data_ptr(),
            hb.data_ptr(),
            out.data_ptr(),
            meta.data_ptr(),
            stage.data_ptr(),
            pidx.data_ptr(),
            seg.data_ptr(),
            rowtk.data_ptr(),
            *((ex.xsrc_ptrs, ex.recv_ptrs, ex.arrive_ptrs) if ex else (z, z, z)),
            M,
            self.rank,
            self.nranks,
            pcap,
            rows,
            share,
            ex is not None,
            self.sms,
        )
        mod = _pf_module()
        mod.launch("moe_pf_count", min(-(-M // 128), 2 * self.sms), 256, 0, p)
        mod.launch("moe_pf_plan", 1, 256, 0, p)
        mod.launch("moe_pf_scatter", min((M + 7) // 8, 8 * self.sms), 256, 0, p)
        mod.launch("moe_pf_up", self.sms, 384, _pf_smem(False), p)
        mod.launch("moe_pf_down", self.sms, 384, _pf_smem(True), p)
        mod.launch("moe_pf_combine", rows if ex else M, 256, 0, p)
        if ex:
            ex.arrive.zero_()  # after every CTA of the combine saw the count; peers push again only after the next AG
        return out


class _Exchange:
    """Push-mode buffers of one rank, shared by its layers: its expert input rows [rows][H] that every rank's scatter
    reads, the receive buffer [rows][TOPK][H] that the ranks' down kernels store its tokens' expert outputs into, the
    arrival counter, and every rank's pointers to the three."""

    def __init__(self, rows, xsend, recv, arrive, *ptrs):
        self.rows, self.xsend, self.recv, self.arrive = rows, xsend, recv, arrive
        self.xsrc_ptrs, self.recv_ptrs, self.arrive_ptrs = (
            (ctypes.c_void_p * PF_NR)(*p) for p in ptrs
        )


def share_experts(experts, group, push_rows: int = 0) -> bool:
    """Let the ranks of ``group`` (one node) compute each other's experts, mapped with CUDA IPC.

    ``experts[i]``: this rank's W4A16Experts of the i-th MoE layer or None; a layer shares only if every rank has one.
    ``push_rows``: buffers for that many tokens per rank for forward(..., push=True). Collective over ``group``'s
    CPU group, outside CUDA graph capture. Returns whether any layer shares."""
    import torch.distributed as dist
    from cuda.bindings import driver

    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        CudaRTLibrary,
        cudaIpcMemHandle_t,
    )

    rank, world = group.rank_in_group, group.world_size
    rt, dev = CudaRTLibrary(), torch.cuda.current_device()

    def export(
        t,
    ):  # IPC handles name whole allocations: the base's handle and t's offset in it
        err, base, _ = driver.cuMemGetAddressRange(t.data_ptr())
        if int(err):
            raise RuntimeError(f"cuMemGetAddressRange: {err}")
        return bytes(
            rt.cudaIpcGetMemHandle(ctypes.c_void_p(int(base)))
        ), t.data_ptr() - int(base)

    bufs = None
    try:
        if not 1 < world <= PF_NR:
            raise ValueError(f"{world} ranks")
        if push_rows:
            bufs = (
                torch.empty((push_rows, H), dtype=torch.bfloat16, device=dev),
                torch.empty((push_rows * TOPK, H), dtype=torch.bfloat16, device=dev),
                torch.zeros(32, dtype=torch.int32, device=dev),
            )
        mine = (
            [
                None
                if e is None or e.rank != rank
                else [export(t) for t in e._tensors()]
                for e in experts
            ],
            [export(t) for t in bufs] if bufs else None,
        )
    except Exception as err:  # e.g. expandable segments: no legacy IPC handles
        mine = None
        reason = err
    tables = [None] * world
    dist.all_gather_object(tables, mine, group=group.cpu_group)
    if any(t is None for t in tables):
        logger.warning(
            "MoE prefill work sharing is off: %s",
            reason if mine is None else "a peer cannot export",
        )
        return False
    opened, ok = {}, True

    def ptr(r, entry, local):
        if r == rank:
            return local.data_ptr()
        handle, offset = entry
        if handle not in opened:
            opened[handle] = rt.cudaIpcOpenMemHandle(
                cudaIpcMemHandle_t.from_buffer_copy(handle)
            ).value
        return opened[handle] + offset

    shared = [
        i for i, e in enumerate(experts) if all(t[0][i] is not None for t in tables)
    ]
    try:
        tabs = {
            i: [
                [
                    ptr(r, tables[r][0][i][k], t)
                    for k, t in enumerate(experts[i]._tensors())
                ]
                for r in range(world)
            ]
            for i in shared
        }
        if bufs:
            peers = (
                [ptr(r, tables[r][1][k], bufs[k]) for r in range(world)]
                for k in range(3)
            )
            ex = _Exchange(push_rows, *bufs, *peers)
    except Exception as err:
        logger.warning("MoE prefill work sharing is off: %s", err)
        ok = False
    flags = [None] * world
    dist.all_gather_object(flags, ok, group=group.cpu_group)
    if not all(flags):
        return False
    for i in shared:
        e = experts[i]
        e.nranks, e.share, e.exchange = world, True, ex if bufs else None
        e.peer_table = torch.tensor(tabs[i], dtype=torch.int64, device=dev)
    return bool(shared)
