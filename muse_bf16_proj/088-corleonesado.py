# okc: problem=muse_bf16_proj
"""Dense projections, v2.

One Triton kernel covers every skinny shape: out[m, n] = x @ W[:n].T with the weight rows as the
MMA M dimension and the tokens as N ("swap AB"), split-K over the grid, and an in-kernel
last-arriver reduction (no memset, no second kernel).

- Router: always this kernel, on a BF16 hi + lo split of the FP32 weights with FP32
  accumulation (allowed at any m by the rules). SGLang runs F.linear in FP32 or three kernels.
- Other layers: prepare() times this kernel against cuBLAS for every scored m on the judge's
  own GPU (CUDA graph replay, cold L2) and keeps the faster one. Untimed shapes use a heuristic.

Every weight keeps its precision: BF16 stays BF16, the router runs hi + lo.
"""

import os
import time
import statistics
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"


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


# ----------------------------------------------------------------------------------------------
# Kernel
# ----------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["M", "S"])
def _skinny_kernel(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr,
                   M, N, K, S,
                   HAS_LO: tl.constexpr, OUT_F32: tl.constexpr,
                   BN: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
                   INTERP: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_t = tl.program_id(2)
    n_blocks = tl.cdiv(N, BN)

    rn = pid_n * BN + tl.arange(0, BN)          # weight rows = output features
    rt = pid_t * BT + tl.arange(0, BT)          # tokens
    rk = tl.arange(0, BK)
    nmask = rn < N
    tmask = rt < M

    chunks = K // BK
    c0 = pid_k * chunks // S
    c1 = (pid_k + 1) * chunks // S

    w_ptrs = w_ptr + rn[:, None].to(tl.int64) * K + rk[None, :]
    w2_ptrs = w2_ptr + rn[:, None].to(tl.int64) * K + rk[None, :]
    x_ptrs = x_ptr + rt[None, :].to(tl.int64) * K + rk[:, None]

    acc = tl.zeros((BN, BT), dtype=tl.float32)
    for c in range(c0, c1):
        koff = c * BK
        w = tl.load(w_ptrs + koff, mask=nmask[:, None], other=0.0)
        xv = tl.load(x_ptrs + koff, mask=tmask[None, :], other=0.0)
        if INTERP:  # the CPU interpreter mishandles BF16 dot inputs: widen them (exact)
            acc = tl.dot(w.to(tl.float32), xv.to(tl.float32), acc)
        else:
            acc = tl.dot(w, xv, acc)
        if HAS_LO:
            w2 = tl.load(w2_ptrs + koff, mask=nmask[:, None], other=0.0)
            if INTERP:
                acc = tl.dot(w2.to(tl.float32), xv.to(tl.float32), acc)
            else:
                acc = tl.dot(w2, xv, acc)

    out_ptrs = out_ptr + rt[None, :].to(tl.int64) * N + rn[:, None]
    omask = nmask[:, None] & tmask[None, :]
    if S == 1:
        if OUT_F32:
            tl.store(out_ptrs, acc, mask=omask)
        else:
            tl.store(out_ptrs, acc.to(tl.bfloat16), mask=omask)
    else:
        # Partial tile to the workspace, then the last CTA of this (n, t) tile reduces.
        bt = tl.arange(0, BT)
        ws_tile = ws_ptr + ((pid_t * S + pid_k) * N + rn[:, None]).to(tl.int64) * BT + bt[None, :]
        tl.store(ws_tile, acc, mask=nmask[:, None])
        tl.debug_barrier()
        cidx = pid_t * n_blocks + pid_n
        old = tl.atomic_add(cnt_ptr + cidx, 1, sem="acq_rel")
        if old == S - 1:
            tot = tl.zeros((BN, BT), dtype=tl.float32)
            for s in range(0, S):
                p = ws_ptr + ((pid_t * S + s) * N + rn[:, None]).to(tl.int64) * BT + bt[None, :]
                tot += tl.load(p, mask=nmask[:, None], other=0.0, cache_modifier=".cg")
            if OUT_F32:
                tl.store(out_ptrs, tot, mask=omask)
            else:
                tl.store(out_ptrs, tot.to(tl.bfloat16), mask=omask)
            tl.atomic_xchg(cnt_ptr + cidx, 0)  # leave the counter clean for the next call



# ----------------------------------------------------------------------------------------------
# pj: CUDA stream-K kernel for m <= 32 (weights repacked losslessly into mma.sync A-fragment order)
# ----------------------------------------------------------------------------------------------
from torch.utils.cpp_extension import load_inline  # noqa: E402

_PJ_CUDA = r'''// Muse Spark Open routed experts, NVFP4 W4A16, one persistent kernel.
//
// Shared by the GPU build (nvcc via torch load_inline) and the CPU emulator (g++ -DMOE_EMU).
//
// Work unit = (phase, local expert, row block, token pass). Phase 1: W13 (gate/up rows
// interleaved per 8) times x, SiLU(gate) * up -> inter (bf16, route-major). Phase 2: W2 times
// inter -> y (bf16) plus the sum of squares of y * (1 + w) per route. After all units: per
// token, out = sum over its local routes of weight * rsqrt(ss / 4096 + eps) * (1 + w) * y.
//
// CTA = 16 consumer warps + 1 producer warp + 1 store warp. The producer claims units from a
// global counter and streams each unit's packed weight blocks (TMA 1-D bulk copies) and its
// activation rows into a 3-stage shared-memory ring. A stage holds 8 blocks of 32 rows x 256 K;
// two consumer warps share a block (8 k-steps each). A consumer warp decodes NVFP4 to BF16 in
// registers and runs mma.sync m16n8k16 against activation fragments from ldmatrix. At a unit's
// end the warps of each 32-row sub-block reduce their K partials in shared memory; the owner
// warp applies the epilogue math into a staging buffer, and the store warp writes it to global
// memory with 16-byte stores and signals completion, so consumers never wait on global writes.
// (single translation unit)

#ifdef MOE_EMU
#include "emu_rt.h"
#else
#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long long size_t_moe;
#else
#include <stdint.h>
#endif
#include <cuda_bf16.h>
#define DEVFN __device__ __forceinline__

namespace moe {  // platform layer lives in the namespace: CUDA headers define global names such as ballot

DEVFN int tid() { return threadIdx.x; }
DEVFN int bid() { return blockIdx.x; }
DEVFN int nbid() { return gridDim.x; }
DEVFN uint8_t* dyn_smem() {
  extern __shared__ __align__(128) uint8_t moe_smem_raw[];
  return moe_smem_raw;
}
DEVFN void sync_cta() { __syncthreads(); }
DEVFN void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVFN void syncwarp() { __syncwarp(); }
DEVFN uint32_t shfl_xor(uint32_t v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
DEVFN float shfl_xor_f(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
DEVFN int shfl_idx(int v, int src) { return __shfl_sync(0xffffffffu, v, src); }
DEVFN int shfl_up_i(int v, int d) { return __shfl_up_sync(0xffffffffu, v, d); }
DEVFN uint32_t ballot(bool b) { return __ballot_sync(0xffffffffu, b); }
DEVFN uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVFN void mbar_init(void* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVFN void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVFN void mbar_arrive(void* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEVFN void mbar_arrive_expect_tx(void* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
DEVFN bool mbar_try_wait(void* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}
DEVFN void bulk_g2s(void* dst, const void* src, uint32_t bytes, void* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
DEVFN void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEVFN uint4 lds128(const void* p) { return *(const uint4*)p; }
DEVFN uint4 ldcg128(const void* p) { return __ldcg((const uint4*)p); }
DEVFN float ldcg_f(const float* p) { return __ldcg(p); }
DEVFN void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
DEVFN void ldsm_x2(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(p)));
}
DEVFN void mma16816(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEVFN uint32_t hmul2_bf16(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t hmul2_lo(uint32_t a, uint32_t s) {  // a * {s.lo, s.lo}; ptxas folds the broadcast (.H0_H0)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 ss;\n mov.b32 {l, h}, %2;\n mov.b32 ss, {l, l};\n"
      " fma.rn.bf16x2 %0, %1, ss, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t hmul2_hi(uint32_t a, uint32_t s) {  // a * {s.hi, s.hi} (.H1_H1)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 ss;\n mov.b32 {l, h}, %2;\n mov.b32 ss, {h, h};\n"
      " fma.rn.bf16x2 %0, %1, ss, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }
DEVFN uint32_t rotl(uint32_t x, int n) { return __funnelshift_l(x, x, n); }
DEVFN int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVFN int atom_add_relaxed(int* p, int v) {
  int o;
  asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
DEVFN int atom_add_acqrel(int* p, int v) {
  int o;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
DEVFN void red_add_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DEVFN void threadfence() { __threadfence(); }
DEVFN void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEVFN unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
DEVFN void atom_add_f32(float* p, float v) { atomicAdd(p, v); }
DEVFN void red_add_v2_f32(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory");
}
DEVFN void atom_or_shared(uint32_t* p, uint32_t v) { atomicOr(p, v); }
DEVFN void spin_pause() { __nanosleep(32); }
DEVFN uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
DEVFN float bf2f(uint16_t h) { return __uint_as_float(((uint32_t)h) << 16); }
DEVFN float u2f(uint32_t u) { return __uint_as_float(u); }
DEVFN float fexp(float x) { return __expf(x); }
DEVFN float frsqrt(float x) { return rsqrtf(x); }
DEVFN int popc(uint32_t x) { return __popc(x); }
DEVFN int fns(uint32_t m, int n) {  // position of the n-th (0-based) set bit
  for (int k = 0; k < n; ++k) m &= m - 1u;
  return __ffs((int)m) - 1;
}
template <class T> DEVFN T dmin(T a, T b) { return a < b ? a : b; }
}  // namespace moe
#endif

// Dense BF16 projections for few tokens (m <= 32): out[m, n] = x[m, k] @ W[n, k]^T.
//
// The weights are repacked (lossless reorder) into mma.sync A fragments: per group of 8 row
// tiles (128 rows) and k-step (16 K), 8 x 512 B, one 16 B load per lane and tile; with LO the
// router's FP32 weights are a BF16 hi + lo pair per fragment (2 x 512 B). The work, groups x
// k-steps in group-major order, is cut into one contiguous range per CTA (stream-K), so every
// CTA streams the same number of bytes. A producer warp copies each stage (one contiguous range of
// k-steps of one group) and the matching activation columns with TMA bulk copies; consumer warp w
// owns row tile w of the group. When a CTA leaves a group, its 8 warps add their FP32 partial
// sums into a workspace (red.add) and count the k-steps they covered; the CTA that completes the
// group's count writes the group's outputs (BF16, or FP32 with LO) and clears the workspace.
// Needs the platform layer of moe_plat.cuh (namespace moe) or emu_rt.h.

namespace moe {
namespace pj {

constexpr int FRAG = 512;        // one 16 x 16 A fragment, lane order
constexpr int TG = 8;            // row tiles per group (= consumer warps)

template <int NTMAX, int SS, int NST, int LO>
struct Cfg {
  static constexpr int NCW = TG;
  static constexpr int NTHR = (NCW + 1) * 32;
  static constexpr int PRODW = NCW;
  static constexpr int P = NTMAX * 8;                 // tokens
  static constexpr int GB = TG * FRAG * (LO ? 2 : 1); // bytes per group k-step
  static constexpr int STW = SS * GB;                 // weight bytes per stage (at most)
  static constexpr int XROW = SS * 32 + 16;           // bytes per token row of a stage
  static constexpr int XSLOT = P * XROW;
  static constexpr int OFF_W = 0;
  static constexpr int OFF_X = NST * STW;
  static constexpr int OFF_HDR = OFF_X + NST * XSLOT;
  static constexpr int OFF_BAR = OFF_HDR + NST * 16;
  static constexpr int OFF_MISC = OFF_BAR + 2 * NST * 8;
  static constexpr int SMEM = OFF_MISC + 64;
};

struct Params {
  const uint16_t* x;    // [m, k] bf16
  const uint8_t* w;     // [G][S][TG][1 or 2][512]
  float* ws;            // [m, n] fp32 workspace; zero on entry and exit
  int* gcnt;            // [G] k-steps done per group; zero on entry and exit
  void* out;            // [m, n] bf16 (or fp32 with LO)
  int m, n, k;
  int G, S;             // groups, k-steps per row
};

struct Hdr {
  int kind;   // 0 work, 1 end
  int g;
  int s0;
  int ns;
};

template <int NT, int NTMAX, int LO>
DEVFN void stage_pj(const uint8_t* wst, const uint8_t* xst, int ns, int w, int lane, float (&acc)[NTMAX][4],
                    int xrow) {
  constexpr int FR = FRAG * (LO ? 2 : 1);
  for (int i = 0; i < ns; ++i) {
    const uint4 ah = lds128(wst + (size_t)(i * TG + w) * FR + lane * 16);
    const uint32_t a[4] = {ah.x, ah.y, ah.z, ah.w};
    uint32_t al[4];
    if (LO) {
      const uint4 q = lds128(wst + (size_t)(i * TG + w) * FR + FRAG + lane * 16);
      al[0] = q.x; al[1] = q.y; al[2] = q.z; al[3] = q.w;
    }
#pragma unroll
    for (int n2 = 0; n2 < NT; n2 += 2) {
      uint32_t b[4];
      if (n2 + 1 < NT) {
        const int row = n2 * 8 + (lane & 7) + ((lane >> 4) << 3);
        ldsm_x4(b, xst + row * xrow + i * 32 + ((lane >> 3) & 1) * 16);
        mma16816(acc[n2], a, b);
        mma16816(acc[n2 + 1], a, b + 2);
        if (LO) {
          mma16816(acc[n2], al, b);
          mma16816(acc[n2 + 1], al, b + 2);
        }
      } else {
        const int row = n2 * 8 + (lane & 7);
        ldsm_x2(b, xst + row * xrow + i * 32 + ((lane >> 3) & 1) * 16);
        mma16816(acc[n2], a, b);
        if (LO) mma16816(acc[n2], al, b);
      }
    }
  }
}

template <int NTMAX, int SS, int NST, int LO>
DEVFN void pj_body(const Params& p) {
  using C = Cfg<NTMAX, SS, NST, LO>;
  constexpr int NCW = C::NCW, PRODW = C::PRODW, P = C::P, XROW = C::XROW, XSLOT = C::XSLOT;
  uint8_t* sm = dyn_smem();
  Hdr* hdr = (Hdr*)(sm + C::OFF_HDR);
  uint64_t* fullb = (uint64_t*)(sm + C::OFF_BAR);
  uint64_t* emptyb = fullb + NST;
  int* misc = (int*)(sm + C::OFF_MISC);
  const int t = tid(), warp = t >> 5, lane = t & 31;
  if (t == 0) {
    for (int s = 0; s < NST; ++s) {
      mbar_init(&fullb[s], 1);
      mbar_init(&emptyb[s], NCW);
    }
    fence_mbar_init();
  }
  sync_cta();
  const long long total = (long long)p.G * p.S;
  const int f0 = (int)(total * bid() / nbid());
  const int f1 = (int)(total * (bid() + 1) / nbid());
  const int m = p.m;

  if (warp == PRODW) {
    int slot = 0;
    uint32_t ph = 0;
    for (int f = f0; f < f1;) {
      const int g = f / p.S;
      const int s0 = f - g * p.S;
      const int ns = dmin(SS, dmin(p.S - s0, f1 - f));
      while (!mbar_try_wait(&emptyb[slot], ph ^ 1u)) spin_pause();
      if (lane == 0) {
        hdr[slot].kind = 0;
        hdr[slot].g = g;
        hdr[slot].s0 = s0;
        hdr[slot].ns = ns;
        mbar_arrive_expect_tx(&fullb[slot], (uint32_t)(ns * C::GB + m * ns * 32));
        bulk_g2s(sm + C::OFF_W + (size_t)slot * C::STW, p.w + (size_t)f * C::GB, (uint32_t)(ns * C::GB), &fullb[slot]);
      }
      syncwarp();
      if (lane < m)
        bulk_g2s(sm + C::OFF_X + (size_t)slot * XSLOT + (size_t)lane * XROW, p.x + (size_t)lane * p.k + s0 * 16,
                 (uint32_t)(ns * 32), &fullb[slot]);
      if (++slot == NST) {
        slot = 0;
        ph ^= 1u;
      }
      f += ns;
    }
    while (!mbar_try_wait(&emptyb[slot], ph ^ 1u)) spin_pause();
    if (lane == 0) {
      hdr[slot].kind = 1;
      mbar_arrive(&fullb[slot]);
    }
    syncwarp();
    return;
  }

  // consumer warp w: row tile w of each group
  const int w = warp, g8 = lane >> 2, c4 = lane & 3;
  const int nt = (m + 7) >> 3;
  float acc[NTMAX][4];
#pragma unroll
  for (int n = 0; n < NTMAX; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  int slot = 0;
  uint32_t cph = 0;
  int cur_g = -1, cur_cnt = 0;
  for (;;) {
    while (!mbar_try_wait(&fullb[slot], cph)) spin_pause();
    const Hdr h = hdr[slot];
    const bool flush_before = cur_g >= 0 && (h.kind == 1 || h.g != cur_g);
    if (flush_before) {
      // ---- flush the partial sums of group cur_g (all 8 warps), count, and finish it if last
      const int row = cur_g * 128 + w * 16 + g8;
#pragma unroll
      for (int n = 0; n < NTMAX; ++n) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const int ti = n * 8 + 2 * c4 + cc;
          if (n < nt && ti < m && row < p.n) {
            atom_add_f32(p.ws + (size_t)ti * p.n + row, acc[n][cc]);
            if (row + 8 < p.n) atom_add_f32(p.ws + (size_t)ti * p.n + row + 8, acc[n][2 + cc]);
          }
        }
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
      }
      bar_named(1, NCW * 32);
      if (w == 0 && lane == 0) {
        fence_acq_rel_gpu();
        const int old = atom_add_acqrel(&p.gcnt[cur_g], cur_cnt);
        misc[0] = old + cur_cnt == p.S;
        if (old + cur_cnt == p.S) p.gcnt[cur_g] = 0;
      }
      bar_named(1, NCW * 32);
      if (misc[0]) {
        fence_acq_rel_gpu();
        // this CTA completed the group: write its 128 rows (16 per warp) and clear the workspace
        for (int i = lane; i < m * 16; i += 32) {
          const int ti = i >> 4, r = cur_g * 128 + w * 16 + (i & 15);
          if (r < p.n) {
            float* q = p.ws + (size_t)ti * p.n + r;
            const float v = ldcg_f(q);
            *q = 0.f;
            if (LO) ((float*)p.out)[(size_t)ti * p.n + r] = v;
            else ((uint16_t*)p.out)[(size_t)ti * p.n + r] = f2bf(v);
          }
        }
      }
      bar_named(1, NCW * 32);   // misc[0] is read by every warp before the next flush rewrites it
      cur_cnt = 0;
    }
    if (h.kind == 1) break;
    cur_g = h.g;
    cur_cnt += h.ns;
    const uint8_t* wst = sm + C::OFF_W + (size_t)slot * C::STW;
    const uint8_t* xst = sm + C::OFF_X + (size_t)slot * XSLOT;
    switch (nt) {
      case 1: stage_pj<1, NTMAX, LO>(wst, xst, h.ns, w, lane, acc, XROW); break;
      case 2: if (NTMAX >= 2) stage_pj<(NTMAX >= 2 ? 2 : 1), NTMAX, LO>(wst, xst, h.ns, w, lane, acc, XROW); break;
      case 3: if (NTMAX >= 3) stage_pj<(NTMAX >= 3 ? 3 : 1), NTMAX, LO>(wst, xst, h.ns, w, lane, acc, XROW); break;
      default: if (NTMAX >= 4) stage_pj<(NTMAX >= 4 ? 4 : 1), NTMAX, LO>(wst, xst, h.ns, w, lane, acc, XROW); break;
    }
    syncwarp();
    if (lane == 0) mbar_arrive(&emptyb[slot]);
    if (++slot == NST) {
      slot = 0;
      cph ^= 1u;
    }
  }
}

}  // namespace pj
}  // namespace moe


#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template <int NTMAX, int SS, int NST, int LO>
__global__ void __launch_bounds__(moe::pj::Cfg<NTMAX, SS, NST, LO>::NTHR, 1) pj_kernel(moe::pj::Params p) {
  moe::pj::pj_body<NTMAX, SS, NST, LO>(p);
}

template <int NTMAX, int SS, int NST, int LO>
static void pj_launch(const moe::pj::Params& p, int grid, cudaStream_t st) {
  using C = moe::pj::Cfg<NTMAX, SS, NST, LO>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute((const void*)&pj_kernel<NTMAX, SS, NST, LO>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    attr_done = true;
  }
  pj_kernel<NTMAX, SS, NST, LO><<<grid, C::NTHR, C::SMEM, st>>>(p);
}

torch::Tensor pj_run(torch::Tensor x, torch::Tensor w, torch::Tensor ws, torch::Tensor gcnt, int64_t n, int64_t cfg,
                     int64_t grid) {
  const int m = (int)x.size(0), k = (int)x.size(1);
  const bool lo = cfg >= 8;
  auto out = torch::empty({m, n}, x.options().dtype(lo ? torch::kFloat32 : torch::kBFloat16));
  moe::pj::Params p;
  p.x = (const uint16_t*)x.data_ptr();
  p.w = (const uint8_t*)w.data_ptr();
  p.ws = (float*)ws.data_ptr();
  p.gcnt = (int*)gcnt.data_ptr();
  p.out = out.data_ptr();
  p.m = m;
  p.n = (int)n;
  p.k = k;
  p.G = (int)n / 128;
  p.S = k / 16;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int g = (int)grid;
  switch (cfg) {
    case 0: pj_launch<1, 8, 5, 0>(p, g, st); break;
    case 1: pj_launch<2, 8, 5, 0>(p, g, st); break;
    case 2: pj_launch<4, 8, 5, 0>(p, g, st); break;
    case 4: pj_launch<1, 16, 3, 0>(p, g, st); break;
    case 5: pj_launch<2, 16, 3, 0>(p, g, st); break;
    case 6: pj_launch<4, 16, 3, 0>(p, g, st); break;
    case 8: pj_launch<1, 8, 3, 1>(p, g, st); break;
    case 9: pj_launch<2, 8, 3, 1>(p, g, st); break;
    case 10: pj_launch<4, 8, 3, 1>(p, g, st); break;
    default: break;
  }
  return out;
}
'''
_PJ_CPP = "torch::Tensor pj_run(torch::Tensor x, torch::Tensor w, torch::Tensor ws, torch::Tensor gcnt, int64_t n, int64_t cfg, int64_t grid);"
_PJ_EXT = None


def _pj_ext():
    global _PJ_EXT
    if _PJ_EXT is None:
        _PJ_EXT = load_inline("muse_proj_pj_v2", cpp_sources=_PJ_CPP, cuda_sources=_PJ_CUDA, functions=["pj_run"],
                              extra_cuda_cflags=["-O3"], verbose=False)
    return _PJ_EXT



def _pack_pj(W):
    """W bf16 [n, k] -> uint8 [G, S, 8, 512]; n % 128 == 0, k % 16 == 0."""
    n, k = W.shape
    G, S = n // 128, k // 16
    v = W.contiguous().view(torch.int16).view(G, 8, 2, 8, S, 2, 4, 2)  # G tt h g8 S khalf c4 e
    v = v.permute(0, 4, 1, 3, 6, 5, 2, 7).contiguous()  # G S tt g8 c4 khalf h e
    return v.view(torch.uint8).view(G, S, 8, 512)


def _pack_pj_lo(W32):
    """FP32 [n, k] -> hi + lo BF16 fragments: uint8 [G, S, 8, 2, 512]."""
    hi = W32.to(torch.bfloat16)
    lo = (W32 - hi.float()).to(torch.bfloat16)
    a, b = _pack_pj(hi), _pack_pj(lo)
    return torch.stack((a, b), dim=3).contiguous()


def _unpack_pj(P, n, k):
    G, S = n // 128, k // 16
    v = P.contiguous().view(torch.int16).view(G, S, 8, 8, 4, 2, 2, 2)  # G S tt g8 c4 khalf h e
    v = v.permute(0, 2, 6, 3, 1, 5, 4, 7).contiguous()  # G tt h g8 S khalf c4 e
    return v.view(torch.bfloat16).view(n, k)




# ----------------------------------------------------------------------------------------------
# sk3: CUDA skinny GEMM for m <= 32 (TMA weight ring, mma.sync, stream-K or cluster split-K)
# ----------------------------------------------------------------------------------------------
_SK_CUDA = r'''// Muse Spark Open routed experts, NVFP4 W4A16, one persistent kernel.
//
// Shared by the GPU build (nvcc via torch load_inline) and the CPU emulator (g++ -DMOE_EMU).
//
// Work unit = (phase, local expert, row block, token pass). Phase 1: W13 (gate/up rows
// interleaved per 8) times x, SiLU(gate) * up -> inter (bf16, route-major). Phase 2: W2 times
// inter -> y (bf16) plus the sum of squares of y * (1 + w) per route. After all units: per
// token, out = sum over its local routes of weight * rsqrt(ss / 4096 + eps) * (1 + w) * y.
//
// CTA = 16 consumer warps + 1 producer warp + 1 store warp. The producer claims units from a
// global counter and streams each unit's packed weight blocks (TMA 1-D bulk copies) and its
// activation rows into a 3-stage shared-memory ring. A stage holds 8 blocks of 32 rows x 256 K;
// two consumer warps share a block (8 k-steps each). A consumer warp decodes NVFP4 to BF16 in
// registers and runs mma.sync m16n8k16 against activation fragments from ldmatrix. At a unit's
// end the warps of each 32-row sub-block reduce their K partials in shared memory; the owner
// warp applies the epilogue math into a staging buffer, and the store warp writes it to global
// memory with 16-byte stores and signals completion, so consumers never wait on global writes.
// (single translation unit)

#ifdef MOE_EMU
#include "emu_rt.h"
#else
#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long long size_t_moe;
#else
#include <stdint.h>
#endif
#include <cuda_bf16.h>
#define DEVFN __device__ __forceinline__

namespace moe {  // platform layer lives in the namespace: CUDA headers define global names such as ballot

DEVFN int tid() { return threadIdx.x; }
DEVFN int bid() { return blockIdx.x; }
DEVFN int nbid() { return gridDim.x; }
DEVFN uint8_t* dyn_smem() {
  extern __shared__ __align__(128) uint8_t moe_smem_raw[];
  return moe_smem_raw;
}
DEVFN void sync_cta() { __syncthreads(); }
DEVFN void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVFN void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVFN void syncwarp() { __syncwarp(); }
DEVFN uint32_t shfl_xor(uint32_t v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
DEVFN float shfl_xor_f(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
DEVFN int shfl_idx(int v, int src) { return __shfl_sync(0xffffffffu, v, src); }
DEVFN int shfl_up_i(int v, int d) { return __shfl_up_sync(0xffffffffu, v, d); }
DEVFN uint32_t ballot(bool b) { return __ballot_sync(0xffffffffu, b); }
DEVFN uint32_t redux_max_u32(uint32_t v) { return __reduce_max_sync(0xffffffffu, v); }
DEVFN uint32_t redux_min_u32(uint32_t v) { return __reduce_min_sync(0xffffffffu, v); }
DEVFN uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVFN void mbar_init(void* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVFN void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVFN void mbar_arrive(void* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEVFN void mbar_arrive_expect_tx(void* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
DEVFN bool mbar_try_wait(void* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}
DEVFN void bulk_g2s(void* dst, const void* src, uint32_t bytes, void* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
DEVFN void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
// programmatic dependent launch: wait for the previous kernel's results; let the next kernel launch early
DEVFN void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVFN void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// L2 prefetch hint of [p, p + bytes) (16-byte aligned, bytes a multiple of 16); no completion
DEVFN void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
DEVFN void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// TMA bulk reduction: global[dst .. dst + bytes) += shared[src ..] (FP32 add), bulk-group completion
DEVFN void bulk_red_add_f32(float* gdst, const void* ssrc, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" ::"l"(gdst),
               "r"(smem_u32(ssrc)), "r"(bytes)
               : "memory");
}
DEVFN void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DEVFN void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DEVFN void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DEVFN void st_shared_v2(void* p, float a, float b) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(smem_u32(p)), "f"(a), "f"(b) : "memory");
}
DEVFN uint4 lds128(const void* p) { return *(const uint4*)p; }
DEVFN uint4 ldcg128(const void* p) { return __ldcg((const uint4*)p); }
DEVFN float ldcg_f(const float* p) { return __ldcg(p); }
// streaming 16-byte load of read-only data used once (no L1 allocation)
// the same load kept in program order (volatile, memory clobber): used before griddepcontrol.wait, which
// ptxas would otherwise schedule ahead of a freely movable load
DEVFN uint4 ldg_stream128_pre(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
DEVFN uint4 ldg_stream128(const void* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEVFN uint32_t ldg_nc32(const void* p) {
  uint32_t r;
  asm("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
DEVFN void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
DEVFN void ldsm_x2(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(p)));
}
DEVFN void mma16816(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEVFN uint32_t hmul2_bf16(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t hmul2_lo(uint32_t a, uint32_t s) {  // a * {s.lo, s.lo}; ptxas folds the broadcast (.H0_H0)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 ss;\n mov.b32 {l, h}, %2;\n mov.b32 ss, {l, l};\n"
      " fma.rn.bf16x2 %0, %1, ss, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t hmul2_hi(uint32_t a, uint32_t s) {  // a * {s.hi, s.hi} (.H1_H1)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 ss;\n mov.b32 {l, h}, %2;\n mov.b32 ss, {h, h};\n"
      " fma.rn.bf16x2 %0, %1, ss, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }
DEVFN uint32_t rotl(uint32_t x, int n) { return __funnelshift_l(x, x, n); }
DEVFN int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVFN int atom_add_relaxed(int* p, int v) {
  int o;
  asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
DEVFN int atom_add_acqrel(int* p, int v) {
  int o;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
DEVFN void red_add_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DEVFN void threadfence() { __threadfence(); }
DEVFN void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEVFN void fence_block() { __threadfence_block(); }
DEVFN void atom_max_u64(unsigned long long* p, unsigned long long v) { atomicMax(p, v); }
DEVFN unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
DEVFN unsigned long long clk64() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %clock64;" : "=l"(t));
  return t;
}
DEVFN void atom_add_f32(float* p, float v) { atomicAdd(p, v); }
DEVFN void red_add_v2_f32(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory");
}
DEVFN void atom_or_shared(uint32_t* p, uint32_t v) { atomicOr(p, v); }
DEVFN void atom_add_shared(int* p, int v) { atomicAdd(p, v); }
DEVFN int atom_add_acqrel_cta_shared(int* p, int v) {   // orders the warp's prior writes (after syncwarp) for the CTA
  int o;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(o) : "r"(smem_u32(p)), "r"(v) : "memory");
  return o;
}
DEVFN void spin_pause() { __nanosleep(32); }
DEVFN void spin_hint() {}   // try_wait already suspends in hardware; the emulator yields here
DEVFN uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
DEVFN float bf2f(uint16_t h) { return __uint_as_float(((uint32_t)h) << 16); }
DEVFN float u2f(uint32_t u) { return __uint_as_float(u); }
DEVFN float fexp(float x) { return __expf(x); }
DEVFN float frsqrt(float x) { return rsqrtf(x); }
DEVFN int popc(uint32_t x) { return __popc(x); }
DEVFN int fns(uint32_t m, int n) {  // position of the n-th (0-based) set bit
  for (int k = 0; k < n; ++k) m &= m - 1u;
  return __ffs((int)m) - 1;
}
template <class T> DEVFN T dmin(T a, T b) { return a < b ? a : b; }
template <class T> DEVFN T dmax(T a, T b) { return a < b ? b : a; }
}  // namespace moe
#endif

// Extra platform primitives for the attention kernels (FP8 mma, cp.async, f16 conversions).
// GPU versions here; the CPU emulator versions are in emu_rt.h.
#ifndef MOE_EMU
namespace moe {
DEVFN void cp_async16(void* smem, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(smem)), "l"(g) : "memory");
}
DEVFN void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEVFN void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
// arrive (no count increment) on an mbarrier once this thread's earlier cp.async copies have landed
DEVFN void cp_async_mbar_arrive(void* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// D[16 x 8] += A[16 x 32] B[32 x 8], E4M3 inputs, FP32 accumulators
DEVFN void mma_e4m3(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// D[16 x 8] += A[16 x 16] B[16 x 8], F16 inputs, FP32 accumulators
DEVFN void mma_f16(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// two E4M3 bytes (byte 0, byte 1) -> F16x2 (low half, high half)
DEVFN uint32_t e4m3x2_to_f16x2(uint16_t s) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(s));
  return h;
}
// two floats -> E4M3 bytes (lo -> byte 0, hi -> byte 1), round to nearest even, saturating
DEVFN uint16_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// four E4M3 bytes -> two F16x2 (bytes 0, 1 -> lo; bytes 2, 3 -> hi), no shifts
DEVFN void e4m3x4_to_f16x2x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, l;\n\tcvt.rn.f16x2.e4m3x2 %1, h;\n\t}"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
DEVFN uint32_t f32x2_to_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVFN void ldsm_x4_t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
DEVFN float fexp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// clusters and distributed shared memory
typedef uint32_t dsaddr;
DEVFN int cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}
DEVFN void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEVFN dsaddr ds_map(const void* p, int rank) {
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(smem_u32(p)), "r"(rank));
  return a;
}
DEVFN dsaddr ds_off(dsaddr a, int bytes) { return a + (uint32_t)bytes; }
// two floats (8-byte aligned); not volatile: the address comes from ds_map, which stays after the cluster barrier
DEVFN void ds_ld_f2(dsaddr a, float& x, float& y) {
  asm("ld.shared::cluster.v2.f32 {%0, %1}, [%2];" : "=f"(x), "=f"(y) : "r"(a));
}
DEVFN float ds_ld_f(dsaddr a) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory");
  return v;
}
// 8x8 b16 matrix transpose across the warp (thread l: row l / 4, elements 2 (l % 4), + 1)
DEVFN uint32_t movmatrix_t(uint32_t a) {
  uint32_t d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}
DEVFN float fsigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
DEVFN void fsincos(float x, float* s, float* c) { sincosf(x, s, c); }
DEVFN uint4 ldg128(const void* p) { return *(const uint4*)p; }
// in program order (before griddepcontrol.wait)
DEVFN uint4 ldg128_pre(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
}  // namespace moe
#endif


#include <cuda.h>
namespace moe {
typedef CUtensorMap tmap_t;
DEVFN void tma_load_2d(void* dst, const tmap_t* tm, int c0, int c1, void* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(smem_u32(bar))
               : "memory");
}
DEVFN void tma_prefetch_desc(const tmap_t* tm) { asm volatile("prefetch.tensormap [%0];" ::"l"(tm) : "memory"); }
}  // namespace moe

// sk3: skinny BF16 GEMM for the decode layer's dense projections at up to 64 tokens (sm_90, mma.sync), v3 of sk:
// out[T][N] = x[T][K] W[N][K]^T, x read K-periodically with period xk (the router's [W_hi | W_lo] has K = 2 xk).
//
// Weights repacked once (lossless) in mma.sync A-fragment order per 64-row tile and 256-K chunk:
// [N / 64][K / 256][4 m-tiles][16 k-steps][32 lanes][8 bf16]: 32 KB per stage, one bulk copy.
// x stage = 4 TMA boxes [TP rows][64 K] (128-byte swizzle, rows past T zero).
// CTA = 4 consumer warps (warp m: m-tile m of the tile, all tokens) + producer warp + epilogue warp.
// Two work splits (template CL):
//  CL = 0, stream-K: the (tile, chunk) stages, tile-major, cut into equal contiguous ranges, one per CTA. A piece
//    covering the whole K stores its outputs; otherwise its FP32 partials go into ws [N][TP] (red.add.v2) and the
//    epilogue warp counts the piece's chunks in cnt[tile] and, when the count completes, converts the tile.
//    With grid = N / 64 every piece is a whole tile: no partial sums at all.
//  CL >= 2, clusters: grid = (N / 64) CL, cluster c = tile c, rank r takes chunks [r nkc / CL, (r + 1) nkc / CL).
//    The ranks put their partial sums in their own shared memory; rank 0 adds them over DSMEM and stores.
// Consumers keep NSET independent accumulator sets (k-step chains), summed at the piece end.
// Producer: the first stages go out before the wait for the previous kernel (weights are constants); at most
// `depth` weight stages are in flight beyond the newest one that arrived (the first arrives sooner).
// Needs the platform layer of moe_plat.cuh + att_plat.cuh (clusters) plus tma_load_2d, or emu_rt.h.

namespace moe {}
namespace sk3 {
using namespace moe;

constexpr int TM = 64;              // rows per tile
constexpr int KC = 256;             // K per stage
constexpr int WST = TM * KC * 2;    // weight bytes per stage
constexpr int NCW = 4;
constexpr int NTHR = (NCW + 2) * 32;
constexpr int PMAX = 16;            // partial pieces per CTA at most (the host checks)
constexpr int SMEM_MAX = 227 * 1024;

template <int NT>
struct Cfg {
  static constexpr int TP = NT * 8;             // padded tokens
  static constexpr int XB = TP * 128;           // bytes of one x box (64 K)
  static constexpr int XST = 4 * XB;            // x bytes per stage
  static constexpr int NS0 = (SMEM_MAX - 2048) / (WST + XST);
  static constexpr int NS = NS0 > 6 ? 6 : NS0;
  static constexpr int NSET = NT <= 4 ? 4 : 2;  // independent accumulator sets
  static constexpr int OFF_W = 0;
  static constexpr int OFF_X = NS * WST;        // 1024-aligned
  static constexpr int OFF_BAR = OFF_X + NS * XST;
  static constexpr int NBAR = 4 * NS + PMAX;
  static constexpr int SMEM = OFF_BAR + NBAR * 8 + 1024;   // + room to align the base to 1024 bytes
  static_assert(NS >= 3, "ring");
  static_assert(NCW * 32 * NT * 4 * 4 <= WST, "cluster partial sums fit one weight slot");
};

struct Params {
  tmap_t tmx;          // x [T][xk] bf16 (row stride in bytes), box 64 x TP, 128-byte swizzle
  const uint8_t* w;    // packed weights
  uint16_t* out;       // [T][os] bf16 (used when outf == nullptr)
  float* outf;         // [T][os] fp32 output instead, or nullptr
  float* ws;           // [N][TP] fp32 partial sums (stream-K): zero on entry and exit
  int* cnt;            // [N / 64] counted chunks (stream-K): zero on entry and exit
  unsigned long long* prof;   // [grid][8] time stamps, or nullptr
  int T, N, K, xk, os;
  int depth;           // weight stages in flight beyond the newest arrived one (>= NS: no limit)
};

DEVFN void sk_out(const Params& p, int t, int n, float v) {
  if (p.outf) p.outf[(size_t)t * p.os + n] = v;
  else p.out[(size_t)t * p.os + n] = f2bf(v);
}

// the pieces of [s0, s1): calls f(tile, kfirst, klast, first stage) in order
template <typename F>
DEVFN void for_pieces(int s0, int s1, int nkc, F&& f) {
  for (int s = s0; s < s1;) {
    const int tile = s / nkc, kfirst = s - tile * nkc;
    const int klast = dmin(nkc - 1, kfirst + (s1 - 1 - s));
    f(tile, kfirst, klast, s);
    s += klast - kfirst + 1;
  }
}

template <int NT, int CL>
DEVFN void sk_body(const Params& p) {
  using C = Cfg<NT>;
  constexpr int NSET = C::NSET;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);   // 1024-byte aligned (swizzle atoms)
  uint64_t* bars = (uint64_t*)(sm + C::OFF_BAR);
  uint64_t* fullW = bars;
  uint64_t* emptyW = bars + C::NS;
  uint64_t* fullX = bars + 2 * C::NS;
  uint64_t* emptyX = bars + 3 * C::NS;
  uint64_t* pbar = bars + 4 * C::NS;   // one per partial piece (stream-K): the consumers' partial sums are out
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int nkc = p.K / KC, ntile = p.N / TM;
  int s0, s1;
  if constexpr (CL >= 2) {
    const int tile = bid() / CL, r = bid() - tile * CL;
    s0 = tile * nkc + r * nkc / CL;
    s1 = tile * nkc + (r + 1) * nkc / CL;
  } else {
    const long long S = (long long)ntile * nkc;
    s0 = (int)(S * bid() / nbid());
    s1 = (int)(S * (bid() + 1) / nbid());
  }
  if (t == 0) {
    for (int i = 0; i < C::NS; ++i) {
      mbar_init(&fullW[i], 1);
      mbar_init(&emptyW[i], NCW);
      mbar_init(&fullX[i], 1);
      mbar_init(&emptyX[i], NCW);
    }
    for (int i = 0; i < PMAX; ++i) mbar_init(&pbar[i], NCW * 32);
    fence_mbar_init();
  }
  sync_cta();
  pdl_trigger();
  if (p.prof && t == 0) p.prof[bid() * 8 + 0] = gtimer();

  if (warp == NCW) {
    // ---------------------------------------------------------------- producer
    if (lane == 0) {
      tma_prefetch_desc(&p.tmx);
      const bool xf = p.depth >= 100;   // x first: the x stages go out before the weight stream
      const int dq = xf ? p.depth - 100 : p.depth;
      const int D = dq < 1 ? 1 : (dq > C::NS ? C::NS : dq);
      auto issue_x = [&](int s, int slot) {
        mbar_arrive_expect_tx(&fullX[slot], (uint32_t)C::XST);
        const int kc = s % nkc;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          tma_load_2d(sm + C::OFF_X + (size_t)slot * C::XST + j * C::XB, &p.tmx, (kc * KC + 64 * j) % p.xk, 0,
                      &fullX[slot]);
      };
      int kx = 0;   // x stages issued before the loop
      if (xf) {
        pdl_wait();
        for (int s = s0; s < s1 && s < s0 + D; ++s) issue_x(s, s - s0);
        kx = D;
      }
      auto issue_w = [&](int s, int slot) {
        mbar_arrive_expect_tx(&fullW[slot], (uint32_t)WST);
        bulk_g2s(sm + C::OFF_W + (size_t)slot * WST, p.w + (size_t)s * WST, (uint32_t)WST, &fullW[slot]);
      };
      // weights are constants: the first stages go out before the wait for the previous kernel
      for (int s = s0; s < s1 && s < s0 + D; ++s) issue_w(s, s - s0);
      if (!xf) pdl_wait();
      for (int s = s0; s < s1; ++s) {
        const int k = s - s0, slot = k % C::NS;
        const uint32_t par = ((k / C::NS) & 1) ^ 1u;
        if (k >= kx) {
          while (!mbar_try_wait(&emptyX[slot], par)) spin_hint();
          issue_x(s, slot);
        }
        if (k >= D) {
          if (k >= C::NS)
            while (!mbar_try_wait(&emptyW[slot], par)) spin_hint();
          if (D < C::NS) {
            const int kd = k - D;   // the newest stage that must have arrived
            while (!mbar_try_wait(&fullW[kd % C::NS], (uint32_t)((kd / C::NS) & 1))) spin_hint();
          }
          issue_w(s, slot);
        }
      }
    }
    syncwarp();
    if constexpr (CL >= 2) {
      cluster_sync();
      cluster_sync();
    }
    return;
  }

  if (warp == NCW + 1) {
    // ---------------------------------------------------------------- epilogue warp (stream-K)
    if constexpr (CL >= 2) {
      cluster_sync();
      cluster_sync();
      return;
    }
    int jp = 0;
    for_pieces(s0, s1, nkc, [&](int tile, int kfirst, int klast, int) {
      if (kfirst == 0 && klast == nkc - 1) return;
      while (!mbar_try_wait(&pbar[jp], 0)) spin_hint();
      ++jp;
      int last = 0;
      if (lane == 0) {
        fence_acq_rel_gpu();
        const int old = atom_add_acqrel(p.cnt + tile, klast - kfirst + 1);
        last = old + klast - kfirst + 1 == nkc;
        if (last) fence_acq_rel_gpu();
      }
      last = shfl_idx(last, 0);
      syncwarp();
      if (last) {
        // convert the tile: lane l takes rows l and l + 32 (TP contiguous partial sums each)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int n = tile * TM + r * 32 + lane;
          float* wr = p.ws + (size_t)n * C::TP;
          float v[C::TP];
#pragma unroll
          for (int q = 0; q < C::TP / 4; ++q) {
            const uint4 u = ldcg128(wr + 4 * q);
            v[4 * q] = u2f(u.x);
            v[4 * q + 1] = u2f(u.y);
            v[4 * q + 2] = u2f(u.z);
            v[4 * q + 3] = u2f(u.w);
          }
#pragma unroll
          for (int q = 0; q < C::TP; ++q)
            if (q < p.T) sk_out(p, q, n, v[q]);
          uint4 z;
          z.x = z.y = z.z = z.w = 0u;
#pragma unroll
          for (int q = 0; q < C::TP / 4; ++q) *(uint4*)(wr + 4 * q) = z;
        }
        syncwarp();
        if (lane == 0) p.cnt[tile] = 0;
      }
    });
    if (p.prof && lane == 0) {
      p.prof[bid() * 8 + 3] = gtimer();
      p.prof[bid() * 8 + 4] = (unsigned long long)jp;
      p.prof[bid() * 8 + 5] = (unsigned long long)(s1 - s0);
    }
    return;
  }

  // ------------------------------------------------------------------ consumers: warp m = m-tile m
  const int m = warp;
  const int g = lane >> 2, c4 = lane & 3;
  // ldmatrix rows of this lane (x4: lanes 0-7 tokens 0-7 k lo, 8-15 tokens 0-7 k hi, 16-23 tokens 8-15 k lo,
  // 24-31 tokens 8-15 k hi); the 128-byte swizzle puts 16-byte chunk c of row r at c ^ (r & 7)
  const int xrow = (lane & 7) + ((lane >> 4) << 3), xhi = (lane >> 3) & 1;
  float acc[NSET][NT][4];
  int jp = 0;
  bool first = true;
  for_pieces(s0, s1, nkc, [&](int tile, int kfirst, int klast, int sbeg) {
#pragma unroll
    for (int e = 0; e < NSET; ++e)
#pragma unroll
      for (int n = 0; n < NT; ++n) acc[e][n][0] = acc[e][n][1] = acc[e][n][2] = acc[e][n][3] = 0.f;
    int s = sbeg;
    for (int kc = kfirst; kc <= klast; ++kc, ++s) {
      const int k = s - s0, slot = k % C::NS;
      const uint32_t par = (k / C::NS) & 1;
      while (!mbar_try_wait(&fullW[slot], par)) spin_hint();
      while (!mbar_try_wait(&fullX[slot], par)) spin_hint();
      if (first) {
        first = false;
        if (p.prof && t == 0) p.prof[bid() * 8 + 1] = gtimer();
      }
      const uint8_t* wb = sm + C::OFF_W + (size_t)slot * WST + m * 16 * 512 + lane * 16;
      const uint8_t* xb = sm + C::OFF_X + (size_t)slot * C::XST;
#pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        const uint4 aq = lds128(wb + ks * 512);
        const uint32_t a[4] = {aq.x, aq.y, aq.z, aq.w};
        const uint8_t* bx = xb + (ks >> 2) * C::XB;
        const int ch = 2 * (ks & 3) + xhi;
        float (*ac)[4] = acc[ks % NSET];
#pragma unroll
        for (int n2 = 0; n2 < NT; n2 += 2) {
          const int row = n2 * 8 + xrow;
          if (n2 + 1 < NT) {
            uint32_t bb[4];
            ldsm_x4(bb, bx + row * 128 + ((ch ^ (row & 7)) << 4));
            mma16816(ac[n2], a, bb);
            mma16816(ac[n2 + 1], a, bb + 2);
          } else {
            uint32_t bb[2];
            ldsm_x2(bb, bx + row * 128 + ((ch ^ (row & 7)) << 4));   // lanes 0..15 give the addresses
            mma16816(ac[n2], a, bb);
          }
        }
      }
      syncwarp();
      if (lane == 0) {
        mbar_arrive(&emptyW[slot]);
        mbar_arrive(&emptyX[slot]);
      }
    }
#pragma unroll
    for (int e = 1; e < NSET; ++e)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[0][n][q] += acc[e][n][q];
    // ---- the piece's outputs: n-tile j rows g, g + 8 of m-tile m; tokens 8 j + 2 c4 (+1)
    const int n0 = tile * TM + m * 16 + g;
    if constexpr (CL >= 2) {
      // own partial sums -> own shared memory (weight slot 0, once every consumer warp is done with the stages),
      // [warp][j][half][lane][2]
      float* buf = (float*)(sm + C::OFF_W);
      bar_named(1, NCW * 32);
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float* b = buf + ((((size_t)m * NT + j) * 2 + h) * 32 + lane) * 2;
          b[0] = acc[0][j][2 * h];
          b[1] = acc[0][j][2 * h + 1];
        }
      cluster_sync();
      if (cluster_rank() == 0) {
#pragma unroll 1
        for (int r = 1; r < CL; ++r) {
          const dsaddr base = ds_map(buf, r);
#pragma unroll
          for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              float x0, x1;
              ds_ld_f2(ds_off(base, (int)(((((size_t)m * NT + j) * 2 + h) * 32 + lane) * 8)), x0, x1);
              acc[0][j][2 * h] += x0;
              acc[0][j][2 * h + 1] += x1;
            }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int tt = 8 * j + 2 * c4 + q;
            if (tt < p.T) {
              sk_out(p, tt, n0, acc[0][j][q]);
              sk_out(p, tt, n0 + 8, acc[0][j][2 + q]);
            }
          }
      }
      cluster_sync();   // rank 0 has read the others' shared memory
    } else if (kfirst == 0 && klast == nkc - 1) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int tt = 8 * j + 2 * c4 + q;
          if (tt < p.T) {
            sk_out(p, tt, n0, acc[0][j][q]);
            sk_out(p, tt, n0 + 8, acc[0][j][2 + q]);
          }
        }
    } else {
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const int tt = 8 * j + 2 * c4;
        if (tt < p.T) {
          red_add_v2_f32(p.ws + (size_t)n0 * C::TP + tt, acc[0][j][0], acc[0][j][1]);
          red_add_v2_f32(p.ws + (size_t)(n0 + 8) * C::TP + tt, acc[0][j][2], acc[0][j][3]);
        }
      }
      mbar_arrive(&pbar[jp]);   // release (CTA): the epilogue warp counts the piece
      ++jp;
    }
  });
  if (p.prof && t == 0) p.prof[bid() * 8 + 2] = gtimer();
}

}  // namespace sk3
// sk4 = sk3 with LOSSLESSLY COMPRESSED weights (12 bits per BF16 weight): per weight the low byte (sign | 7 mantissa
// bits) and a 4-bit exponent code (exponent - base, one base per 64-row tile); the rare weights whose exponent lies
// outside [base, base + 15] are decoded with a clamped code and corrected from the stage's escape block (their exact
// and decoded values: out += w x[k] - w_dec x[k], two FMAs, both products exact in FP32). 25% fewer weight bytes
// than BF16; the decode (5 integer ops per 2 weights) runs in the consumer warps while the stream is memory-bound.
// Stage = 64 rows x 256 K in mma.sync A-fragment order: low bytes [4 m-tiles][8 k-step pairs][32 lanes][16 B]
// (k-step 2j: bytes 0..7, 2j + 1: 8..15; per k-step the fragment's 4 words x 2 weights), then codes
// [4 m-tiles][4 k-step quads][32 lanes][4 x 32-bit] (word i of a k-step: the low weight's code at bits 4 i, the high
// weight's at bits 16 + 4 i), then the escape block: 16 entries of 8 bytes (u16 (row << 8) | k, 0xFFFF = none; u16
// exact weight bits; u16 decoded weight bits; u16 0): 24704 bytes per stage, one bulk copy.
// v3: the escapes come with the stage and are applied from the x stage in shared memory (v2 walked a global list per
// piece after the main loop: dependent global loads, several us per piece).
// v2: 8 consumer warps (m-tile w & 3, k-steps 8 (w >> 2) .. + 7 of each stage): the decode is latency-bound with one
// warp per SMSP (v1 was slower than sk3); the k-half partial sums meet in shared memory at the piece end.
// (sk3: skinny BF16 GEMM for the decode layer's dense projections at up to 64 tokens (sm_90, mma.sync), v3 of sk:
// out[T][N] = x[T][K] W[N][K]^T, x read K-periodically with period xk (the router's [W_hi | W_lo] has K = 2 xk).)
// x stage = 4 TMA boxes [TP rows][64 K] (128-byte swizzle, rows past T zero).
// CTA = 4 consumer warps (warp m: m-tile m of the tile, all tokens) + producer warp + epilogue warp.
// Two work splits (template CL):
//  CL = 0, stream-K: the (tile, chunk) stages, tile-major, cut into equal contiguous ranges, one per CTA. A piece
//    covering the whole K stores its outputs; otherwise its FP32 partials go into ws [N][TP] (red.add.v2) and the
//    epilogue warp counts the piece's chunks in cnt[tile] and, when the count completes, converts the tile.
//    With grid = N / 64 every piece is a whole tile: no partial sums at all.
//  CL >= 2, clusters: grid = (N / 64) CL, cluster c = tile c, rank r takes chunks [r nkc / CL, (r + 1) nkc / CL).
//    The ranks put their partial sums in their own shared memory; rank 0 adds them over DSMEM and stores.
//  red = 1 (stream-K, fp32 outputs zeroed by an earlier kernel): partial pieces red.add straight into the outputs.
// Rows n >= n1 may go to a second fp32 output (outf2). The epilogue warp can zero a buffer for a later kernel (zb).
// Consumers keep NSET independent accumulator sets (k-step chains), summed at the piece end.
// Producer: the first stages go out before the wait for the previous kernel (weights are constants); at most
// `depth` weight stages are in flight beyond the newest one that arrived (the first arrives sooner).
// Needs the platform layer of moe_plat.cuh + att_plat.cuh (clusters) plus tma_load_2d, or emu_rt.h.

namespace moe {}
namespace sk4 {
using namespace moe;

constexpr int TM = 64;              // rows per tile
constexpr int KC = 256;             // K per stage
constexpr int WST = TM * KC * 3 / 2;   // compressed weight bytes per stage (24 KB)
constexpr int WLO = TM * KC;            // low-byte part (16 KB), then the codes
constexpr int NESC = 16;                // escape entries per stage
constexpr int WSTP = WST + NESC * 8;    // bytes per stage (global and shared slot stride)
constexpr int NCW = 8;              // consumer warps: m-tile w & 3, k-half w >> 2
constexpr int NTHR = (NCW + 2) * 32;
constexpr int PMAX = 16;            // partial pieces per CTA at most (the host checks)
constexpr int SMEM_MAX = 227 * 1024;

template <int NT>
struct Cfg {
  static constexpr int TP = NT * 8;             // padded tokens
  static constexpr int XB = TP * 128;           // bytes of one x box (64 K)
  static constexpr int XST = 4 * XB;            // x bytes per stage
  static constexpr int RED = 4 * NT * 4 * 32 * 4;   // k-half partial sums
  static constexpr int NS0 = (SMEM_MAX - 4096 - RED) / (WSTP + XST);
  static constexpr int NS = NS0 > 6 ? 6 : NS0;
  static constexpr int NSET = NT <= 4 ? 4 : 2;  // independent accumulator sets
  static constexpr int OFF_W = 0;
  static constexpr int OFF_X = (NS * WSTP + 1023) / 1024 * 1024;   // 1024-aligned
  static constexpr int OFF_RED = OFF_X + NS * XST;          // k-half partial sums [4 m][NT][4][32 lanes]
  static constexpr int OFF_BAR = OFF_RED + 4 * NT * 4 * 32 * 4;
  static constexpr int NBAR = 4 * NS + PMAX;
  static constexpr int SMEM = OFF_BAR + NBAR * 8 + 1024;   // + room to align the base to 1024 bytes
  static_assert(NS >= 3, "ring");
  static_assert(SMEM <= SMEM_MAX, "shared memory");
  static_assert(4 * 32 * NT * 4 * 4 <= WST, "cluster partial sums fit one weight slot");
};

struct Params {
  tmap_t tmx;          // x [T][xk] bf16 (row stride in bytes), box 64 x TP, 128-byte swizzle
  const uint8_t* w;    // packed weights
  uint16_t* out;       // [T][os] bf16 (used when outf == nullptr)
  float* outf;         // [T][os] fp32 output instead, or nullptr
  float* ws;           // [N][TP] fp32 partial sums (stream-K): zero on entry and exit
  int* cnt;            // [N / 64] counted chunks (stream-K): zero on entry and exit
  unsigned long long* prof;   // [grid][8] time stamps, or nullptr
  int T, N, K, xk, os;
  int depth;           // weight stages in flight beyond the newest arrived one (>= NS: no limit)
  const uint32_t* base2t;   // [N / 64] (tile base << 7) in both 16-bit halves
  int noesc;           // lab: skip the escapes (timing of the main loop alone)
  float* outf2;        // rows n >= n1 go to outf2 [T][os2] (fp32), or nullptr
  int n1, os2;
  int red;             // 1: the fp32 outputs are zero on entry and partial pieces red.add into them (no ws, no counts)
  float* zb;           // zb[0, zn) set to zero by this kernel (a later kernel's red outputs), or nullptr
  int zn;
};

DEVFN float* sk_outf(const Params& p, int t, int n) {
  return p.outf2 && n >= p.n1 ? p.outf2 + (size_t)t * p.os2 + (n - p.n1) : p.outf + (size_t)t * p.os + n;
}
DEVFN void sk_out(const Params& p, int t, int n, float v) {
  if (p.outf) *sk_outf(p, t, n) = v;
  else p.out[(size_t)t * p.os + n] = f2bf(v);
}

// the pieces of [s0, s1): calls f(tile, kfirst, klast, first stage) in order
template <typename F>
DEVFN void for_pieces(int s0, int s1, int nkc, F&& f) {
  for (int s = s0; s < s1;) {
    const int tile = s / nkc, kfirst = s - tile * nkc;
    const int klast = dmin(nkc - 1, kfirst + (s1 - 1 - s));
    f(tile, kfirst, klast, s);
    s += klast - kfirst + 1;
  }
}

template <int NT, int CL>
DEVFN void sk_body(const Params& p) {
  using C = Cfg<NT>;
  constexpr int NSET = C::NSET;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);   // 1024-byte aligned (swizzle atoms)
  uint64_t* bars = (uint64_t*)(sm + C::OFF_BAR);
  uint64_t* fullW = bars;
  uint64_t* emptyW = bars + C::NS;
  uint64_t* fullX = bars + 2 * C::NS;
  uint64_t* emptyX = bars + 3 * C::NS;
  uint64_t* pbar = bars + 4 * C::NS;   // one per partial piece (stream-K): the consumers' partial sums are out
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int nkc = p.K / KC, ntile = p.N / TM;
  int s0, s1;
  if constexpr (CL >= 2) {
    const int tile = bid() / CL, r = bid() - tile * CL;
    s0 = tile * nkc + r * nkc / CL;
    s1 = tile * nkc + (r + 1) * nkc / CL;
  } else {
    const long long S = (long long)ntile * nkc;
    s0 = (int)(S * bid() / nbid());
    s1 = (int)(S * (bid() + 1) / nbid());
  }
  if (t == 0) {
    for (int i = 0; i < C::NS; ++i) {
      mbar_init(&fullW[i], 1);
      mbar_init(&emptyW[i], NCW);
      mbar_init(&fullX[i], 1);
      mbar_init(&emptyX[i], NCW);
    }
    for (int i = 0; i < PMAX; ++i) mbar_init(&pbar[i], 4 * 32);   // the k-half 0 warps
    fence_mbar_init();
  }
  sync_cta();
  pdl_trigger();
  if (p.prof && t == 0) p.prof[bid() * 8 + 0] = gtimer();

  if (warp == NCW) {
    // ---------------------------------------------------------------- producer
    if (lane == 0) {
      tma_prefetch_desc(&p.tmx);
      const bool xf = p.depth >= 100;   // x first: the x stages go out before the weight stream
      const int dq = xf ? p.depth - 100 : p.depth;
      const int D = dq < 1 ? 1 : (dq > C::NS ? C::NS : dq);
      auto issue_x = [&](int s, int slot) {
        mbar_arrive_expect_tx(&fullX[slot], (uint32_t)C::XST);
        const int kc = s % nkc;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          tma_load_2d(sm + C::OFF_X + (size_t)slot * C::XST + j * C::XB, &p.tmx, (kc * KC + 64 * j) % p.xk, 0,
                      &fullX[slot]);
      };
      int kx = 0;   // x stages issued before the loop
      if (xf) {
        pdl_wait();
        for (int s = s0; s < s1 && s < s0 + D; ++s) issue_x(s, s - s0);
        kx = D;
      }
      auto issue_w = [&](int s, int slot) {
        mbar_arrive_expect_tx(&fullW[slot], (uint32_t)WSTP);
        bulk_g2s(sm + C::OFF_W + (size_t)slot * WSTP, p.w + (size_t)s * WSTP, (uint32_t)WSTP, &fullW[slot]);
      };
      // weights are constants: the first stages go out before the wait for the previous kernel
      for (int s = s0; s < s1 && s < s0 + D; ++s) issue_w(s, s - s0);
      if (!xf) pdl_wait();
      for (int s = s0; s < s1; ++s) {
        const int k = s - s0, slot = k % C::NS;
        const uint32_t par = ((k / C::NS) & 1) ^ 1u;
        if (k >= kx) {
          while (!mbar_try_wait(&emptyX[slot], par)) spin_hint();
          issue_x(s, slot);
        }
        if (k >= D) {
          if (k >= C::NS)
            while (!mbar_try_wait(&emptyW[slot], par)) spin_hint();
          if (D < C::NS) {
            const int kd = k - D;   // the newest stage that must have arrived
            while (!mbar_try_wait(&fullW[kd % C::NS], (uint32_t)((kd / C::NS) & 1))) spin_hint();
          }
          issue_w(s, slot);
        }
      }
    }
    syncwarp();
    if constexpr (CL >= 2) {
      cluster_sync();
      cluster_sync();
    }
    return;
  }

  if (warp == NCW + 1) {
    // ---------------------------------------------------------------- epilogue warp
    if (p.zb) {
      // this CTA's share of zb: 16-byte stores (zn is a multiple of 4)
      const int per = ((p.zn >> 2) + nbid() - 1) / nbid();
      const int i0 = bid() * per, i1 = dmin(p.zn >> 2, i0 + per);
      uint4 z;
      z.x = z.y = z.z = z.w = 0u;
      for (int i = i0 + lane; i < i1; i += 32) *(uint4*)(p.zb + 4 * (size_t)i) = z;
    }
    if constexpr (CL >= 2) {
      cluster_sync();
      cluster_sync();
      return;
    }
    if (p.red) return;
    int jp = 0;
    for_pieces(s0, s1, nkc, [&](int tile, int kfirst, int klast, int) {
      if (kfirst == 0 && klast == nkc - 1) return;
      while (!mbar_try_wait(&pbar[jp], 0)) spin_hint();
      ++jp;
      int last = 0;
      if (lane == 0) {
        fence_acq_rel_gpu();
        const int old = atom_add_acqrel(p.cnt + tile, klast - kfirst + 1);
        last = old + klast - kfirst + 1 == nkc;
        if (last) fence_acq_rel_gpu();
      }
      last = shfl_idx(last, 0);
      syncwarp();
      if (last) {
        // convert the tile: lane l takes rows l and l + 32 (TP contiguous partial sums each)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int n = tile * TM + r * 32 + lane;
          float* wr = p.ws + (size_t)n * C::TP;
          float v[C::TP];
#pragma unroll
          for (int q = 0; q < C::TP / 4; ++q) {
            const uint4 u = ldcg128(wr + 4 * q);
            v[4 * q] = u2f(u.x);
            v[4 * q + 1] = u2f(u.y);
            v[4 * q + 2] = u2f(u.z);
            v[4 * q + 3] = u2f(u.w);
          }
#pragma unroll
          for (int q = 0; q < C::TP; ++q)
            if (q < p.T) sk_out(p, q, n, v[q]);
          uint4 z;
          z.x = z.y = z.z = z.w = 0u;
#pragma unroll
          for (int q = 0; q < C::TP / 4; ++q) *(uint4*)(wr + 4 * q) = z;
        }
        syncwarp();
        if (lane == 0) p.cnt[tile] = 0;
      }
    });
    if (p.prof && lane == 0) {
      p.prof[bid() * 8 + 3] = gtimer();
      p.prof[bid() * 8 + 4] = (unsigned long long)jp;
      p.prof[bid() * 8 + 5] = (unsigned long long)(s1 - s0);
    }
    return;
  }

  // ------------------------------------------------------------------ consumers: m-tile warp & 3, k-half warp >> 2
  const int m = warp & 3, kh = warp >> 2;
  const int g = lane >> 2, c4 = lane & 3;
  // ldmatrix rows of this lane (x4: lanes 0-7 tokens 0-7 k lo, 8-15 tokens 0-7 k hi, 16-23 tokens 8-15 k lo,
  // 24-31 tokens 8-15 k hi); the 128-byte swizzle puts 16-byte chunk c of row r at c ^ (r & 7)
  const int xrow = (lane & 7) + ((lane >> 4) << 3), xhi = (lane >> 3) & 1;
  float acc[NSET][NT][4];
  int jp = 0;
  bool first = true;
  for_pieces(s0, s1, nkc, [&](int tile, int kfirst, int klast, int sbeg) {
    const uint32_t b2 = p.base2t[tile];
#pragma unroll
    for (int e = 0; e < NSET; ++e)
#pragma unroll
      for (int n = 0; n < NT; ++n) acc[e][n][0] = acc[e][n][1] = acc[e][n][2] = acc[e][n][3] = 0.f;
    int s = sbeg;
    for (int kc = kfirst; kc <= klast; ++kc, ++s) {
      const int k = s - s0, slot = k % C::NS;
      const uint32_t par = (k / C::NS) & 1;
      while (!mbar_try_wait(&fullW[slot], par)) spin_hint();
      while (!mbar_try_wait(&fullX[slot], par)) spin_hint();
      if (first) {
        first = false;
        if (p.prof && t == 0) p.prof[bid() * 8 + 1] = gtimer();
      }
      const uint8_t* wl = sm + C::OFF_W + (size_t)slot * WSTP + m * 4096 + lane * 16 + kh * 4 * 512;
      const uint8_t* wc = sm + C::OFF_W + (size_t)slot * WSTP + WLO + m * 2048 + lane * 16 + kh * 2 * 512;
      const uint8_t* xs0 = sm + C::OFF_X + (size_t)slot * C::XST;
      const uint8_t* xb = xs0 + kh * 2 * C::XB;
      uint4 lq, cq;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {   // k-steps 8 kh + ks
        if ((ks & 1) == 0) lq = lds128(wl + (ks >> 1) * 512);
        if ((ks & 3) == 0) cq = lds128(wc + (ks >> 2) * 512);
        const uint32_t l0 = (ks & 1) ? lq.z : lq.x, l1 = (ks & 1) ? lq.w : lq.y;
        const uint32_t cw = (ks & 3) == 0 ? cq.x : (ks & 3) == 1 ? cq.y : (ks & 3) == 2 ? cq.z : cq.w;
        uint32_t a[4];
        a[0] = (prmt(l0, 0u, 0x1100u) & 0x807F807Fu) + ((cw << 7) & 0x07800780u) + b2;
        a[1] = (prmt(l0, 0u, 0x3322u) & 0x807F807Fu) + ((cw << 3) & 0x07800780u) + b2;
        a[2] = (prmt(l1, 0u, 0x1100u) & 0x807F807Fu) + ((cw >> 1) & 0x07800780u) + b2;
        a[3] = (prmt(l1, 0u, 0x3322u) & 0x807F807Fu) + ((cw >> 5) & 0x07800780u) + b2;
        const uint8_t* bx = xb + (ks >> 2) * C::XB;
        const int ch = 2 * (ks & 3) + xhi;
        float (*ac)[4] = acc[ks % NSET];   // (8 kh + ks has the same NSET residue: NSET divides 8)
#pragma unroll
        for (int n2 = 0; n2 < NT; n2 += 2) {
          const int row = n2 * 8 + xrow;
          if (n2 + 1 < NT) {
            uint32_t bb[4];
            ldsm_x4(bb, bx + row * 128 + ((ch ^ (row & 7)) << 4));
            mma16816(ac[n2], a, bb);
            mma16816(ac[n2 + 1], a, bb + 2);
          } else {
            uint32_t bb[2];
            ldsm_x2(bb, bx + row * 128 + ((ch ^ (row & 7)) << 4));   // lanes 0..15 give the addresses
            mma16816(ac[n2], a, bb);
          }
        }
      }
      if (!p.noesc) {
        // the stage's escapes in this warp's m-tile and k-half: acc += (w - w_dec) x[token][k] on the lanes of row
        // g (+ 8); x from the stage in shared memory (rows past T are zero)
        uint32_t ex = 0xFFFFu, ey = 0u;
        if (lane < NESC) {
          const uint2 u = *(const uint2*)(sm + C::OFF_W + (size_t)slot * WSTP + WST + lane * 8);
          ex = u.x;
          ey = u.y;
        }
        const uint32_t pos = ex & 0xFFFFu;
        uint32_t mask = moe::ballot(pos != 0xFFFFu && ((pos >> 12) & 3u) == (uint32_t)m && ((pos >> 7) & 1u) == (uint32_t)kh);
        while (mask) {
          const int src = moe::popc((mask & (0u - mask)) - 1u);
          mask &= mask - 1u;
          const uint32_t qx = (uint32_t)shfl_idx((int)ex, src), qy = (uint32_t)shfl_idx((int)ey, src);
          const int r16 = (int)((qx >> 8) & 15u), kk = (int)(qx & 255u);
          if ((r16 & 7) == g) {
            const float wv = bf2f((uint16_t)(qx >> 16)), dv = bf2f((uint16_t)(qy & 0xFFFFu));
            const uint8_t* xr = xs0 + (kk >> 6) * C::XB + (kk & 7) * 2;
            const int ck = (kk & 63) >> 3;
            const bool hsel = r16 >= 8;   // (static accumulator indices: a runtime index would put acc in local memory)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
              for (int q = 0; q < 2; ++q) {
                const int tt = 8 * j + 2 * c4 + q;
                const float xv = bf2f(*(const uint16_t*)(xr + tt * 128 + ((ck ^ (tt & 7)) << 4)));
                if (hsel) acc[0][j][2 + q] = fmaf(wv, xv, fmaf(-dv, xv, acc[0][j][2 + q]));
                else acc[0][j][q] = fmaf(wv, xv, fmaf(-dv, xv, acc[0][j][q]));
              }
          }
        }
      }
      syncwarp();
      if (lane == 0) {
        mbar_arrive(&emptyW[slot]);
        mbar_arrive(&emptyX[slot]);
      }
    }
#pragma unroll
    for (int e = 1; e < NSET; ++e)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[0][n][q] += acc[e][n][q];
    // ---- k-half 1 -> shared memory -> k-half 0 (which finishes the piece)
    {
      float* red = (float*)(sm + C::OFF_RED) + (size_t)m * NT * 4 * 32 + lane;
      if (kh == 1) {
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int q = 0; q < 4; ++q) red[(n * 4 + q) * 32] = acc[0][n][q];
      }
      bar_named(2, NCW * 32);   // (also: every consumer warp is done with the piece's stages)
      if (kh == 1) {
        bar_named(3, NCW * 32);   // the k-half 0 warps have read the partials (the buffer is free again)
        if constexpr (CL >= 2) {
          cluster_sync();
          cluster_sync();
        }
        return;
      }
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[0][n][q] += red[(n * 4 + q) * 32];
      bar_named(3, NCW * 32);
    }
    // ---- the piece's outputs: n-tile j rows g, g + 8 of m-tile m; tokens 8 j + 2 c4 (+1)
    const int n0 = tile * TM + m * 16 + g;
    if constexpr (CL >= 2) {
      // own partial sums -> own shared memory (weight slot 0, once every consumer warp is done with the stages),
      // [warp][j][half][lane][2]
      float* buf = (float*)(sm + C::OFF_W);   // (bar 2 above: every consumer warp is past the stages)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float* b = buf + ((((size_t)m * NT + j) * 2 + h) * 32 + lane) * 2;
          b[0] = acc[0][j][2 * h];
          b[1] = acc[0][j][2 * h + 1];
        }
      cluster_sync();
      if (cluster_rank() == 0) {
#pragma unroll 1
        for (int r = 1; r < CL; ++r) {
          const dsaddr base = ds_map(buf, r);
#pragma unroll
          for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              float x0, x1;
              ds_ld_f2(ds_off(base, (int)(((((size_t)m * NT + j) * 2 + h) * 32 + lane) * 8)), x0, x1);
              acc[0][j][2 * h] += x0;
              acc[0][j][2 * h + 1] += x1;
            }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int tt = 8 * j + 2 * c4 + q;
            if (tt < p.T) {
              sk_out(p, tt, n0, acc[0][j][q]);
              sk_out(p, tt, n0 + 8, acc[0][j][2 + q]);
            }
          }
      }
      cluster_sync();   // rank 0 has read the others' shared memory
    } else if (kfirst == 0 && klast == nkc - 1) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int tt = 8 * j + 2 * c4 + q;
          if (tt < p.T) {
            sk_out(p, tt, n0, acc[0][j][q]);
            sk_out(p, tt, n0 + 8, acc[0][j][2 + q]);
          }
        }
    } else if (p.red) {
      // partial sums straight into the zeroed fp32 outputs
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int tt = 8 * j + 2 * c4 + q;
          if (tt < p.T) {
            atom_add_f32(sk_outf(p, tt, n0), acc[0][j][q]);
            atom_add_f32(sk_outf(p, tt, n0 + 8), acc[0][j][2 + q]);
          }
        }
    } else {
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const int tt = 8 * j + 2 * c4;
        if (tt < p.T) {
          red_add_v2_f32(p.ws + (size_t)n0 * C::TP + tt, acc[0][j][0], acc[0][j][1]);
          red_add_v2_f32(p.ws + (size_t)(n0 + 8) * C::TP + tt, acc[0][j][2], acc[0][j][3]);
        }
      }
      mbar_arrive(&pbar[jp]);   // release (CTA): the epilogue warp counts the piece
      ++jp;
    }
  });
  if (p.prof && t == 0) p.prof[bid() * 8 + 2] = gtimer();
}

}  // namespace sk4



#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

typedef CUresult (*sk_encode_fn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static sk_encode_fn g_sk_encode = nullptr;
static bool sk_tmap(CUtensorMap* m, const void* base, uint64_t inner, uint64_t rows, uint64_t row_bytes,
                    uint32_t box_rows) {
  if (!g_sk_encode) {
    cudaDriverEntryPointQueryResult q;
    void* fn = nullptr;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess || !fn) return false;
    g_sk_encode = (sk_encode_fn)fn;
  }
  cuuint64_t dims[2] = {inner, rows};
  cuuint64_t strides[1] = {row_bytes};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  return g_sk_encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)base, dims, strides, box, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int NT, int CL>
__global__ void __cluster_dims__(CL > 1 ? CL : 1, 1, 1) __launch_bounds__(sk3::NTHR, 1)
sk3_kernel(const __grid_constant__ sk3::Params p) { sk3::sk_body<NT, CL>(p); }
template <int NT, int CL>
static void sk3_launch(const sk3::Params& p, int grid, cudaStream_t st) {
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute((const void*)&sk3_kernel<NT, CL>, cudaFuncAttributeMaxDynamicSharedMemorySize, sk3::Cfg<NT>::SMEM);
    attr_done = true;
  }
  sk3_kernel<NT, CL><<<grid, sk3::NTHR, sk3::Cfg<NT>::SMEM, st>>>(p);
}
template <int NT>
static int sk3_launch_cl(const sk3::Params& p, int grid, int cl, cudaStream_t st) {
  switch (cl) {
    case 0: sk3_launch<NT, 0>(p, grid, st); return 0;
    case 2: sk3_launch<NT, 2>(p, grid, st); return 0;
    case 3: sk3_launch<NT, 3>(p, grid, st); return 0;
    case 4: sk3_launch<NT, 4>(p, grid, st); return 0;
    case 8: sk3_launch<NT, 8>(p, grid, st); return 0;
    default: return -6;
  }
}
int64_t sk3_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                torch::Tensor prof, int64_t T, int64_t N, int64_t K, int64_t xk, int64_t grid, int64_t cl,
                int64_t depth) {
  const int nt = T <= 8 ? 1 : T <= 16 ? 2 : T <= 32 ? 4 : 0;
  if (nt == 0 || N % 64 || K % 256 || xk % 64 || x.stride(1) != 1) return -3;
  const int nkc = (int)(K / 256), ntile = (int)(N / 64);
  if (cl >= 2) {
    if (grid != (int64_t)ntile * cl || nkc < cl) return -7;
  } else {
    const long long S = (long long)ntile * nkc;
    if ((S + grid - 1) / grid / nkc + 2 > sk3::PMAX) return -5;
  }
  if (ws.numel() < N * nt * 8 || cnt.numel() < N / 64) return -4;
  sk3::Params p;
  if (!sk_tmap(&p.tmx, x.data_ptr(), (uint64_t)xk, (uint64_t)T, (uint64_t)x.stride(0) * 2, (uint32_t)(nt * 8))) return -1;
  p.w = (const uint8_t*)w.data_ptr();
  const bool f32 = out.scalar_type() == torch::kFloat32;
  p.out = f32 ? nullptr : (uint16_t*)out.data_ptr();
  p.outf = f32 ? (float*)out.data_ptr() : nullptr;
  p.ws = (float*)ws.data_ptr();
  p.cnt = (int*)cnt.data_ptr();
  p.prof = prof.numel() >= grid * 8 ? (unsigned long long*)prof.data_ptr() : nullptr;
  p.T = (int)T;
  p.N = (int)N;
  p.K = (int)K;
  p.xk = (int)xk;
  p.os = (int)out.stride(0);
  p.depth = (int)depth;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (nt == 1) return sk3_launch_cl<1>(p, (int)grid, (int)cl, st);
  if (nt == 2) return sk3_launch_cl<2>(p, (int)grid, (int)cl, st);
  return sk3_launch_cl<4>(p, (int)grid, (int)cl, st);
}

template <int NT, int CL>
__global__ void __cluster_dims__(CL > 1 ? CL : 1, 1, 1) __launch_bounds__(sk4::NTHR, 1)
sk4_kernel(const __grid_constant__ sk4::Params p) { sk4::sk_body<NT, CL>(p); }
template <int NT, int CL>
static void sk4_launch(const sk4::Params& p, int grid, cudaStream_t st) {
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute((const void*)&sk4_kernel<NT, CL>, cudaFuncAttributeMaxDynamicSharedMemorySize, sk4::Cfg<NT>::SMEM);
    attr_done = true;
  }
  sk4_kernel<NT, CL><<<grid, sk4::NTHR, sk4::Cfg<NT>::SMEM, st>>>(p);
}
template <int NT>
static int sk4_launch_cl(const sk4::Params& p, int grid, int cl, cudaStream_t st) {
  switch (cl) {
    case 0: sk4_launch<NT, 0>(p, grid, st); return 0;
    case 2: sk4_launch<NT, 2>(p, grid, st); return 0;
    case 3: sk4_launch<NT, 3>(p, grid, st); return 0;
    case 4: sk4_launch<NT, 4>(p, grid, st); return 0;
    case 8: sk4_launch<NT, 8>(p, grid, st); return 0;
    default: return -6;
  }
}
int64_t sk4_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                torch::Tensor prof, torch::Tensor base2t, int64_t T, int64_t N, int64_t K, int64_t xk, int64_t grid,
                int64_t cl, int64_t depth, int64_t flags) {
  const int nt = T <= 8 ? 1 : T <= 16 ? 2 : T <= 32 ? 4 : 0;
  if (nt == 0 || N % 64 || K % 256 || xk % 64 || x.stride(1) != 1) return -3;
  const int nkc = (int)(K / 256), ntile = (int)(N / 64);
  if (cl >= 2) {
    if (grid != (int64_t)ntile * cl || nkc < cl) return -7;
  } else {
    const long long S = (long long)ntile * nkc;
    if ((S + grid - 1) / grid / nkc + 2 > sk4::PMAX) return -5;
  }
  if (ws.numel() < N * nt * 8 || cnt.numel() < N / 64 || base2t.numel() < ntile ||
      w.numel() < (int64_t)ntile * nkc * sk4::WSTP)
    return -4;
  sk4::Params p;
  if (!sk_tmap(&p.tmx, x.data_ptr(), (uint64_t)xk, (uint64_t)T, (uint64_t)x.stride(0) * 2, (uint32_t)(nt * 8))) return -1;
  p.w = (const uint8_t*)w.data_ptr();
  const bool f32 = out.scalar_type() == torch::kFloat32;
  p.out = f32 ? nullptr : (uint16_t*)out.data_ptr();
  p.outf = f32 ? (float*)out.data_ptr() : nullptr;
  p.ws = (float*)ws.data_ptr();
  p.cnt = (int*)cnt.data_ptr();
  p.prof = prof.numel() >= grid * 8 ? (unsigned long long*)prof.data_ptr() : nullptr;
  p.T = (int)T;
  p.N = (int)N;
  p.K = (int)K;
  p.xk = (int)xk;
  p.os = (int)out.stride(0);
  p.depth = (int)depth;
  p.base2t = (const uint32_t*)base2t.data_ptr();
  p.noesc = (int)(flags & 1);
  p.outf2 = nullptr;
  p.n1 = (int)N;
  p.os2 = 0;
  p.red = 0;
  p.zb = nullptr;
  p.zn = 0;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (nt == 1) return sk4_launch_cl<1>(p, (int)grid, (int)cl, st);
  if (nt == 2) return sk4_launch_cl<2>(p, (int)grid, (int)cl, st);
  return sk4_launch_cl<4>(p, (int)grid, (int)cl, st);
}
'''
_SK_CPP = ("int64_t sk3_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, "
           "torch::Tensor prof, int64_t T, int64_t N, int64_t K, int64_t xk, int64_t grid, int64_t cl, int64_t depth);\n"
           "int64_t sk4_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, "
           "torch::Tensor prof, torch::Tensor base2t, int64_t T, int64_t N, int64_t K, int64_t xk, int64_t grid, "
           "int64_t cl, int64_t depth, int64_t flags);")
_SK_EXT = None


# ----------------------------------------------------------------------------------------------
# rt1: router logits for up to 8 tokens (FP32 weights, FP32 FMA)
# ----------------------------------------------------------------------------------------------
_RT_CUDA = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#define DEVFN __device__ __forceinline__
// rt1: router logits for up to 8 tokens with the FP32 weights as given (FP32 FMA, FP32 accumulation):
// out[t][r] = sum_k x[t][k] W[r][k], W [256][8192] FP32, x [m][8192] BF16, out [m][256] FP32.
// CTA = 2 router rows over the whole K (128 CTAs, no cross-CTA sums); 256 threads, thread = 32 consecutive K
// of both rows: its 16 weight loads (128-bit, streaming) go out first, then the token loads.
namespace rt {
constexpr int K = 8192, NR = 256, RPC = 2, NTH = 256, KPT = K / NTH;   // 32 K per thread
static_assert(KPT == 32, "layout");

#ifndef RT_PDL
#define RT_PDL 0
#endif

DEVFN float4 ldg_stream4(const float* p) {
  float4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
DEVFN uint4 ldg_nc4(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVFN float bflo(uint32_t w) { return __uint_as_float(w << 16); }
DEVFN float bfhi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

template <int MT>
__global__ void __launch_bounds__(NTH) rt1_kernel(const float* __restrict__ w, const uint16_t* __restrict__ x,
                                                  float* __restrict__ out, int m) {
  __shared__ float red[NTH / 32][RPC * MT];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int r0 = blockIdx.x * RPC;
  const int k0 = t * KPT;
  float4 wv[RPC][KPT / 4];
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
    for (int j = 0; j < KPT / 4; ++j) wv[r][j] = ldg_stream4(w + (size_t)(r0 + r) * K + k0 + 4 * j);
#if RT_PDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  float acc[RPC][MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    acc[0][i] = acc[1][i] = 0.f;
    if (i < m) {
      const uint16_t* xr = x + (size_t)i * K + k0;
      uint4 xv[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) xv[q] = ldg_nc4(xr + 8 * q);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t xw[4] = {xv[q].x, xv[q].y, xv[q].z, xv[q].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {   // float4 j = 2 q + h holds K 8 q + 4 h .. + 3
          const float a0 = bflo(xw[2 * h]), a1 = bfhi(xw[2 * h]), a2 = bflo(xw[2 * h + 1]), a3 = bfhi(xw[2 * h + 1]);
#pragma unroll
          for (int r = 0; r < RPC; ++r) {
            const float4 v = wv[r][2 * q + h];
            acc[r][i] = fmaf(a0, v.x, fmaf(a1, v.y, fmaf(a2, v.z, fmaf(a3, v.w, acc[r][i]))));
          }
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      float v = acc[r][i];
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      if (lane == 0) red[warp][r * MT + i] = v;
    }
  __syncthreads();
  if (t < RPC * MT) {
    const int r = t / MT, i = t - r * MT;
    if (i < m) {
      float s = 0.f;
#pragma unroll
      for (int q = 0; q < NTH / 32; ++q) s += red[q][t];
      out[(size_t)i * NR + r0 + r] = s;
    }
  }
}
}  // namespace rt

void rt1_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t m) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const dim3 grid(rt::NR / rt::RPC), block(rt::NTH);
  if (m == 1)
    rt::rt1_kernel<1><<<grid, block, 0, st>>>((const float*)w.data_ptr(), (const uint16_t*)x.data_ptr(),
                                                (float*)out.data_ptr(), 1);
  else
    rt::rt1_kernel<8><<<grid, block, 0, st>>>((const float*)w.data_ptr(), (const uint16_t*)x.data_ptr(),
                                                (float*)out.data_ptr(), (int)m);
}
'''
_RT_CPP = "void rt1_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t m);"
_RT_EXT = None


def _rt_ext():
    global _RT_EXT
    if _RT_EXT is None:
        t = time.time()
        _RT_EXT = load_inline("muse_proj_rt_v5", cpp_sources=_RT_CPP, cuda_sources=_RT_CUDA, functions=["rt1_run"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
        print(f"RT ext compiled in {time.time() - t:.1f}s", flush=True)
    return _RT_EXT


def _run_rt1(x, state):
    m = x.shape[0]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    _rt_ext().rt1_run(x, state["router"], out, m)
    return out



# ----------------------------------------------------------------------------------------------
# gvm: small skinny GEMM, everything in flight at once (unpooler m <= 8, o, router hi + lo)
# ----------------------------------------------------------------------------------------------
_GVM_CUDA = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
// Muse Spark Open routed experts, NVFP4 W4A16, one persistent kernel.
//
// Shared by the GPU build (nvcc via torch load_inline) and the CPU emulator (g++ -DMOE_EMU).
//
// Work unit = (phase, local expert, row block, token pass). Phase 1: W13 (gate/up rows
// interleaved per 8) times x, SiLU(gate) * up -> inter (bf16, route-major). Phase 2: W2 times
// inter -> y (bf16) plus the sum of squares of y * (1 + w) per route. After all units: per
// token, out = sum over its local routes of weight * rsqrt(ss / 4096 + eps) * (1 + w) * y.
//
// CTA = 16 consumer warps + 1 producer warp + 1 store warp. The producer claims units from a
// global counter and streams each unit's packed weight blocks (TMA 1-D bulk copies) and its
// activation rows into a 3-stage shared-memory ring. A stage holds 8 blocks of 32 rows x 256 K;
// two consumer warps share a block (8 k-steps each). A consumer warp decodes NVFP4 to BF16 in
// registers and runs mma.sync m16n8k16 against activation fragments from ldmatrix. At a unit's
// end the warps of each 32-row sub-block reduce their K partials in shared memory; the owner
// warp applies the epilogue math into a staging buffer, and the store warp writes it to global
// memory with 16-byte stores and signals completion, so consumers never wait on global writes.
// (single translation unit)

#ifdef MOE_EMU
#include "emu_rt.h"
#else
#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long long size_t_moe;
#else
#include <stdint.h>
#endif
#include <cuda_bf16.h>
#define DEVFN __device__ __forceinline__

namespace moe {  // platform layer lives in the namespace: CUDA headers define global names such as ballot

DEVFN int tid() { return threadIdx.x; }
DEVFN int bid() { return blockIdx.x; }
DEVFN int nbid() { return gridDim.x; }
DEVFN uint8_t* dyn_smem() {
  extern __shared__ __align__(128) uint8_t moe_smem_raw[];
  return moe_smem_raw;
}
DEVFN void sync_cta() { __syncthreads(); }
DEVFN void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVFN void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVFN void syncwarp() { __syncwarp(); }
DEVFN uint32_t shfl_xor(uint32_t v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
DEVFN float shfl_xor_f(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
DEVFN int shfl_idx(int v, int src) { return __shfl_sync(0xffffffffu, v, src); }
DEVFN int shfl_up_i(int v, int d) { return __shfl_up_sync(0xffffffffu, v, d); }
DEVFN uint32_t ballot(bool b) { return __ballot_sync(0xffffffffu, b); }
DEVFN uint32_t redux_max_u32(uint32_t v) { return __reduce_max_sync(0xffffffffu, v); }
DEVFN uint32_t redux_min_u32(uint32_t v) { return __reduce_min_sync(0xffffffffu, v); }
DEVFN uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVFN void mbar_init(void* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVFN void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVFN void mbar_arrive(void* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEVFN void mbar_arrive_expect_tx(void* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
DEVFN bool mbar_try_wait(void* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}
DEVFN void bulk_g2s(void* dst, const void* src, uint32_t bytes, void* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
DEVFN void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
// programmatic dependent launch: wait for the previous kernel's results; let the next kernel launch early
DEVFN void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVFN void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// L2 prefetch hint of [p, p + bytes) (16-byte aligned, bytes a multiple of 16); no completion
DEVFN void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
DEVFN void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// TMA bulk reduction: global[dst .. dst + bytes) += shared[src ..] (FP32 add), bulk-group completion
DEVFN void bulk_red_add_f32(float* gdst, const void* ssrc, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" ::"l"(gdst),
               "r"(smem_u32(ssrc)), "r"(bytes)
               : "memory");
}
DEVFN void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DEVFN void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DEVFN void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DEVFN void st_shared_v2(void* p, float a, float b) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(smem_u32(p)), "f"(a), "f"(b) : "memory");
}
DEVFN uint4 lds128(const void* p) { return *(const uint4*)p; }
DEVFN uint4 ldcg128(const void* p) { return __ldcg((const uint4*)p); }
DEVFN float ldcg_f(const float* p) { return __ldcg(p); }
// streaming 16-byte load of read-only data used once (no L1 allocation)
// the same load kept in program order (volatile, memory clobber): used before griddepcontrol.wait, which
// ptxas would otherwise schedule ahead of a freely movable load
DEVFN uint4 ldg_stream128_pre(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
DEVFN uint4 ldg_stream128(const void* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEVFN uint32_t ldg_nc32(const void* p) {
  uint32_t r;
  asm("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
DEVFN void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
DEVFN void ldsm_x2(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(p)));
}
DEVFN void mma16816(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEVFN uint32_t hmul2_bf16(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t hmul2_lo(uint32_t a, uint32_t s) {  // a * {s.lo, s.lo}; ptxas folds the broadcast (.H0_H0)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 ss;\n mov.b32 {l, h}, %2;\n mov.b32 ss, {l, l};\n"
      " fma.rn.bf16x2 %0, %1, ss, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t hmul2_hi(uint32_t a, uint32_t s) {  // a * {s.hi, s.hi} (.H1_H1)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 ss;\n mov.b32 {l, h}, %2;\n mov.b32 ss, {h, h};\n"
      " fma.rn.bf16x2 %0, %1, ss, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }
DEVFN uint32_t rotl(uint32_t x, int n) { return __funnelshift_l(x, x, n); }
DEVFN int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVFN int atom_add_relaxed(int* p, int v) {
  int o;
  asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
DEVFN int atom_add_acqrel(int* p, int v) {
  int o;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
DEVFN void red_add_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DEVFN void threadfence() { __threadfence(); }
DEVFN void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEVFN void fence_block() { __threadfence_block(); }
DEVFN void atom_max_u64(unsigned long long* p, unsigned long long v) { atomicMax(p, v); }
DEVFN unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
DEVFN unsigned long long clk64() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %clock64;" : "=l"(t));
  return t;
}
DEVFN void atom_add_f32(float* p, float v) { atomicAdd(p, v); }
DEVFN void red_add_v2_f32(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory");
}
DEVFN void atom_or_shared(uint32_t* p, uint32_t v) { atomicOr(p, v); }
DEVFN void atom_add_shared(int* p, int v) { atomicAdd(p, v); }
DEVFN int atom_add_acqrel_cta_shared(int* p, int v) {   // orders the warp's prior writes (after syncwarp) for the CTA
  int o;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(o) : "r"(smem_u32(p)), "r"(v) : "memory");
  return o;
}
DEVFN void spin_pause() { __nanosleep(32); }
DEVFN void spin_hint() {}   // try_wait already suspends in hardware; the emulator yields here
DEVFN uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
DEVFN float bf2f(uint16_t h) { return __uint_as_float(((uint32_t)h) << 16); }
DEVFN float u2f(uint32_t u) { return __uint_as_float(u); }
DEVFN float fexp(float x) { return __expf(x); }
DEVFN float frsqrt(float x) { return rsqrtf(x); }
DEVFN int popc(uint32_t x) { return __popc(x); }
DEVFN int fns(uint32_t m, int n) {  // position of the n-th (0-based) set bit
  for (int k = 0; k < n; ++k) m &= m - 1u;
  return __ffs((int)m) - 1;
}
template <class T> DEVFN T dmin(T a, T b) { return a < b ? a : b; }
template <class T> DEVFN T dmax(T a, T b) { return a < b ? b : a; }
}  // namespace moe
#endif

// Extra platform primitives for the attention kernels (FP8 mma, cp.async, f16 conversions).
// GPU versions here; the CPU emulator versions are in emu_rt.h.
#ifndef MOE_EMU
namespace moe {
DEVFN void cp_async16(void* smem, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(smem)), "l"(g) : "memory");
}
DEVFN void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEVFN void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
// arrive (no count increment) on an mbarrier once this thread's earlier cp.async copies have landed
DEVFN void cp_async_mbar_arrive(void* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// D[16 x 8] += A[16 x 32] B[32 x 8], E4M3 inputs, FP32 accumulators
DEVFN void mma_e4m3(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// D[16 x 8] += A[16 x 16] B[16 x 8], F16 inputs, FP32 accumulators
DEVFN void mma_f16(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// two E4M3 bytes (byte 0, byte 1) -> F16x2 (low half, high half)
DEVFN uint32_t e4m3x2_to_f16x2(uint16_t s) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(s));
  return h;
}
// two floats -> E4M3 bytes (lo -> byte 0, hi -> byte 1), round to nearest even, saturating
DEVFN uint16_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// four E4M3 bytes -> two F16x2 (bytes 0, 1 -> lo; bytes 2, 3 -> hi), no shifts
DEVFN void e4m3x4_to_f16x2x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, l;\n\tcvt.rn.f16x2.e4m3x2 %1, h;\n\t}"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
DEVFN uint32_t f32x2_to_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVFN void ldsm_x4_t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
DEVFN float fexp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// clusters and distributed shared memory
typedef uint32_t dsaddr;
DEVFN int cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}
DEVFN void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEVFN dsaddr ds_map(const void* p, int rank) {
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(smem_u32(p)), "r"(rank));
  return a;
}
DEVFN dsaddr ds_off(dsaddr a, int bytes) { return a + (uint32_t)bytes; }
// two floats (8-byte aligned); not volatile: the address comes from ds_map, which stays after the cluster barrier
DEVFN void ds_ld_f2(dsaddr a, float& x, float& y) {
  asm("ld.shared::cluster.v2.f32 {%0, %1}, [%2];" : "=f"(x), "=f"(y) : "r"(a));
}
DEVFN float ds_ld_f(dsaddr a) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory");
  return v;
}
// 8x8 b16 matrix transpose across the warp (thread l: row l / 4, elements 2 (l % 4), + 1)
DEVFN uint32_t movmatrix_t(uint32_t a) {
  uint32_t d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}
DEVFN float fsigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
DEVFN void fsincos(float x, float* s, float* c) { sincosf(x, s, c); }
DEVFN uint4 ldg128(const void* p) { return *(const uint4*)p; }
// in program order (before griddepcontrol.wait)
DEVFN uint4 ldg128_pre(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
}  // namespace moe
#endif

// gvm: small memory-bound skinny GEMM for decode (m <= 32 tokens), sm_90, mma.sync. out[m][N] = x[m][K] W[N][K]^T.
// Every CTA owns a group of weight rows (MTL m16 tiles: 16 MTL rows, or with HILO 8 MTL rows whose BF16 hi and lo
// parts are the A rows 0-7 / 8-15 of each tile) over a K slice of KC (cluster rank r of CL takes K [r KC, (r+1) KC)).
// Everything it reads goes out at once: the weight slice (mma A-fragment order, contiguous, NCH bulk copies with an
// mbarrier each) and the m token rows of its K slice (one bulk copy per token into a row padded by 16 bytes, so the
// B fragments load without bank conflicts). NW warps split the slice's k16 steps; FP32 partials over warps through
// shared memory (over the weight area), then over the cluster ranks through DSMEM; rank 0 stores BF16 or FP32.
// Weight packing (gvm_pack): [row group][rank][k16 step][m-tile][32 lanes][4 x u32] = a0..a3 of the lane.
// Needs moe_plat.cuh + att_plat.cuh (clusters), or emu_rt.h.
namespace moe {}
namespace gvm {
using namespace moe;

constexpr int NW = 8, NTHR = NW * 32, NCH = 4;

template <int MTL, int NTK, int CL, int KC, bool HILO>
struct Cfg {
  static constexpr int KS = KC / 16;                 // k16 steps of the slice
  static constexpr int KPW = KS / NW;                // per warp
  static constexpr int WB = KS * MTL * 512;          // weight bytes of the slice
  static constexpr int XS = KC * 2 + 16;             // padded token row (bytes)
  static constexpr int XB = NTK * 8 * XS;
  static constexpr int RFL = MTL * NTK * 128;        // floats of one partial tile set (32 lanes x 4 per (mt, nt))
  static constexpr int RB = (NW + 1) * RFL * 4;      // warp partials + their sum, over the weight and token areas
  static constexpr int OFF_W = 0;
  static constexpr int OFF_X = WB;
  static constexpr int OFF_BAR0 = OFF_X + XB;
  static constexpr int OFF_BAR = (OFF_BAR0 > RB ? OFF_BAR0 : RB);
  static constexpr int SMEM = OFF_BAR + 8 * (NCH + 1) + 64;
  static constexpr int ROWS = HILO ? 8 * MTL : 16 * MTL;   // output rows per CTA
  static_assert(KS % NW == 0, "k16 steps split over the warps");
  static_assert(WB % (NCH * 16) == 0, "chunks");
  static_assert(SMEM <= 227 * 1024, "shared memory");
};

struct Params {
  const uint8_t* w;      // packed weights
  const uint16_t* x;     // [m][K] bf16 (row stride xs elements)
  void* out;             // [m][N] bf16 or fp32 (row stride N)
  int m, N, K, xs;
  int out_f32;
};

template <int MTL, int NTK, int CL, int KC, bool HILO>
DEVFN void gvm_body(const Params& p) {
  using C = Cfg<MTL, NTK, CL, KC, HILO>;
  uint8_t* sm = dyn_smem();
  uint64_t* bars = (uint64_t*)(sm + C::OFF_BAR);
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int rank = CL > 1 ? cluster_rank() : 0;
  const int rg = bid() / CL;
  const int k0 = rank * KC;
  if (t == 0) {
    for (int i = 0; i < NCH + 1; ++i) mbar_init(bars + i, 1);
    fence_mbar_init();
  }
  sync_cta();
  if (t == 0) {
    // weights first (constants), then the token rows (from the previous kernel)
    const uint8_t* src = p.w + ((size_t)rg * CL + rank) * C::WB;
    constexpr uint32_t CB = C::WB / NCH;
    for (int i = 0; i < NCH; ++i) {
      mbar_arrive_expect_tx(bars + i, CB);
      bulk_g2s(sm + C::OFF_W + i * CB, src + (size_t)i * CB, CB, bars + i);
    }
    pdl_wait();
    mbar_arrive_expect_tx(bars + NCH, (uint32_t)(p.m * KC * 2));
    for (int r = 0; r < p.m; ++r)
      bulk_g2s(sm + C::OFF_X + r * C::XS, p.x + (size_t)r * p.xs + k0, (uint32_t)(KC * 2), bars + NCH);
  }
  const int g = lane >> 2, c4 = lane & 3;
  float acc[MTL][NTK][4];
#pragma unroll
  for (int i = 0; i < MTL; ++i)
#pragma unroll
    for (int j = 0; j < NTK; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
  const int s0 = warp * C::KPW;
  // the weight chunks holding this warp's steps
  {
    const int c0 = (s0 * MTL * 512) / (C::WB / NCH), c1 = ((s0 + C::KPW) * MTL * 512 - 1) / (C::WB / NCH);
    for (int cc = c0; cc <= c1; ++cc)
      while (!mbar_try_wait(bars + cc, 0)) spin_hint();
    while (!mbar_try_wait(bars + NCH, 0)) spin_hint();
  }
  const uint8_t* xb = sm + C::OFF_X + (size_t)g * C::XS + 4 * c4;
#pragma unroll 4
  for (int s = s0; s < s0 + C::KPW; ++s) {
    uint32_t b[NTK][2];
#pragma unroll
    for (int j = 0; j < NTK; ++j) {
      const uint8_t* xr = xb + (size_t)(8 * j) * C::XS + 32 * s;
      b[j][0] = *(const uint32_t*)xr;
      b[j][1] = *(const uint32_t*)(xr + 16);
    }
#pragma unroll
    for (int i = 0; i < MTL; ++i) {
      const uint4 av = lds128(sm + C::OFF_W + ((size_t)s * MTL + i) * 512 + lane * 16);
      const uint32_t a[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
      for (int j = 0; j < NTK; ++j) mma16816(acc[i][j], a, b[j]);
    }
  }
  // ---- partials over the warps: [NW][MTL][NTK][32][4] floats over the weight and token areas
  sync_cta();
  float* R = (float*)(sm + C::OFF_W);
#pragma unroll
  for (int i = 0; i < MTL; ++i)
#pragma unroll
    for (int j = 0; j < NTK; ++j) {
      float* d = R + (((size_t)warp * MTL + i) * NTK + j) * 128 + lane * 4;
      st_shared_v2(d, acc[i][j][0], acc[i][j][1]);
      st_shared_v2(d + 2, acc[i][j][2], acc[i][j][3]);
    }
  sync_cta();
  // thread e: element e of the CTA's partial set (sum over the warps) -> R2 (after the warp partials)
  float* R2 = R + (size_t)NW * C::RFL;
  for (int e = t; e < C::RFL; e += NTHR) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) s += R[(size_t)w * C::RFL + e];
    R2[e] = s;
  }
  if (CL > 1) {
    syncwarp();
    cluster_sync();
  } else {
    sync_cta();
  }
  if (rank == 0) {
    for (int e = t; e < C::RFL; e += NTHR) {
      float s = R2[e];
#pragma unroll
      for (int r = 1; r < CL; ++r) s += ds_ld_f(ds_map(R2 + e, r));
      R2[e] = s;
    }
    sync_cta();
    // e = ((i NTK + j) 32 + lane) 4 + q -> row, token
    for (int e = t; e < C::RFL; e += NTHR) {
      const int q = e & 3, ln = (e >> 2) & 31, ij = e >> 7;
      const int i = ij / NTK, j = ij - i * NTK;
      const int gg = ln >> 2, cc = ln & 3;
      const int tok = 8 * j + 2 * cc + (q & 1);
      if (HILO) {
        if (q >= 2 || tok >= p.m) continue;
        const float v = R2[e] + R2[e + 2];   // hi row + lo row
        const int row = rg * C::ROWS + 8 * i + gg;
        if (p.out_f32) ((float*)p.out)[(size_t)tok * p.N + row] = v;
        else ((uint16_t*)p.out)[(size_t)tok * p.N + row] = f2bf(v);
      } else {
        if (tok >= p.m) continue;
        const int row = rg * C::ROWS + 16 * i + gg + 8 * (q >> 1);
        if (p.out_f32) ((float*)p.out)[(size_t)tok * p.N + row] = R2[e];
        else ((uint16_t*)p.out)[(size_t)tok * p.N + row] = f2bf(R2[e]);
      }
    }
  }
  if (CL > 1) {
    syncwarp();
    cluster_sync();
  }
}

}  // namespace gvm

template <int MTL, int NTK, int CL, int KC, bool HILO>
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(gvm::NTHR, 1) gvm_kernel(const gvm::Params p) {
  gvm::gvm_body<MTL, NTK, CL, KC, HILO>(p);
}

template <int MTL, int NTK, int CL, int KC, bool HILO>
static int64_t gvm_launch(const gvm::Params& p, cudaStream_t st) {
  using C = gvm::Cfg<MTL, NTK, CL, KC, HILO>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute((const void*)&gvm_kernel<MTL, NTK, CL, KC, HILO>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess)
      return -2;
    attr = true;
  }
  if (p.K != CL * KC || p.N % C::ROWS || p.m > 8 * NTK || p.m < 1) return -3;
  gvm_kernel<MTL, NTK, CL, KC, HILO><<<p.N / C::ROWS * CL, gvm::NTHR, C::SMEM, st>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : -5;
}

int64_t gvm_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t cfg) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  gvm::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.x = (const uint16_t*)x.data_ptr();
  p.out = out.data_ptr();
  p.m = (int)x.size(0);
  p.K = (int)x.size(1);
  p.xs = (int)x.stride(0);
  p.N = (int)out.size(1);
  p.out_f32 = out.scalar_type() == torch::kFloat32 ? 1 : 0;
  if (x.stride(1) != 1 || out.stride(0) != p.N) return -6;
  switch ((int)cfg) {
    case 0: return gvm_launch<1, 1, 2, 2048, false>(p, st);
    case 1: return gvm_launch<2, 1, 4, 1024, false>(p, st);
    case 2: return gvm_launch<4, 1, 1, 1024, false>(p, st);
    case 3: return gvm_launch<4, 2, 1, 1024, false>(p, st);
    case 4: return gvm_launch<4, 4, 1, 1024, false>(p, st);
    case 5: return gvm_launch<1, 1, 4, 2048, true>(p, st);
    case 6: return gvm_launch<1, 2, 4, 2048, true>(p, st);
    case 7: return gvm_launch<1, 4, 4, 2048, true>(p, st);
    case 8: return gvm_launch<1, 1, 2, 4096, true>(p, st);
    case 9: return gvm_launch<2, 2, 8, 1024, true>(p, st);
    case 10: return gvm_launch<2, 4, 8, 1024, true>(p, st);
    default: return -4;
  }
}

'''
_GVM_CPP = "int64_t gvm_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t cfg);"
_GVM_EXT = None
GVM_CFGS = [(1, 1, 2, 2048, False), (2, 1, 4, 1024, False), (4, 1, 1, 1024, False), (4, 2, 1, 1024, False), (4, 4, 1, 1024, False), (1, 1, 4, 2048, True), (1, 2, 4, 2048, True), (1, 4, 4, 2048, True), (1, 1, 2, 4096, True), (2, 2, 8, 1024, True), (2, 4, 8, 1024, True)]


def _gvm_ext():
    global _GVM_EXT
    if _GVM_EXT is None:
        t = time.time()
        _GVM_EXT = load_inline("muse_proj_gvm_v11", cpp_sources=_GVM_CPP, cuda_sources=_GVM_CUDA,
                               functions=["gvm_run"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
        print(f"GVM ext compiled in {time.time() - t:.1f}s", flush=True)
    return _GVM_EXT


def gvm_pack(w, MTL, CL, KC, lo=None):
    """w: [N][K] bf16 (the hi part when lo is given). Returns uint8 [N / rows per CTA * CL * WB]."""
    N, K = w.shape
    assert K == CL * KC and KC % 16 == 0
    KS = KC // 16
    if lo is None:
        RB = 16 * MTL
        assert N % RB == 0
        G = N // RB
        v = w.contiguous().view(torch.int16).view(G, MTL, 2, 8, CL, KS, 2, 4, 2)
    else:
        RB = 8 * MTL
        assert N % RB == 0 and lo.shape == w.shape
        G = N // RB
        hi = w.contiguous().view(torch.int16).view(G, MTL, 1, 8, K)
        lw = lo.contiguous().view(torch.int16).view(G, MTL, 1, 8, K)
        v = torch.cat([hi, lw], dim=2).view(G, MTL, 2, 8, CL, KS, 2, 4, 2)
    # [G][MTL][rhalf][g][CL][KS][khalf][c][h] -> [G][CL][KS][MTL][g][c][khalf][rhalf][h]
    v = v.permute(0, 4, 5, 1, 3, 7, 6, 2, 8).contiguous()
    return v.view(torch.uint8).view(-1)


def _gvm_plans(layer, m, n, k):
    out = []
    for c, (mtl, ntk, cl, kc, hilo) in enumerate(GVM_CFGS):
        if hilo != (layer == "router") or cl * kc != k or m > 8 * ntk or (ntk > 1 and m <= 8 * (ntk // 2)):
            continue
        rows = 8 * mtl if hilo else 16 * mtl
        if n % rows:
            continue
        grid = n // rows * cl
        if grid > 132 or grid < 32:
            continue
        out.append({"kind": "gvm", "cfg": c, "grid": grid})
    return out


def _gvm_weights(state, layer, n, cfg):
    key = (layer, n, cfg)
    cache = state.setdefault("gvm_w", {})
    if key not in cache:
        mtl, ntk, cl, kc, hilo = GVM_CFGS[cfg]
        if hilo:
            cache[key] = gvm_pack(state["router_hi"], mtl, cl, kc, lo=state["router_lo"])
        else:
            cache[key] = gvm_pack(state["w"][layer][:n].contiguous(), mtl, cl, kc)
    return cache[key]


def _run_gvm(plan, layer, x, n, state):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    r = _gvm_ext().gvm_run(_gvm_weights(state, layer, n, plan["cfg"]), x, out, plan["cfg"])
    if r != 0:
        raise RuntimeError(f"gvm_run returned {r}")
    return out


# ----------------------------------------------------------------------------------------------
# gvx: whole weight rows per CTA, FP32 FMA (router m <= 8, unpooler m <= 8)
# ----------------------------------------------------------------------------------------------
_GVX_CUDA = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
// Muse Spark Open routed experts, NVFP4 W4A16, one persistent kernel.
//
// Shared by the GPU build (nvcc via torch load_inline) and the CPU emulator (g++ -DMOE_EMU).
//
// Work unit = (phase, local expert, row block, token pass). Phase 1: W13 (gate/up rows
// interleaved per 8) times x, SiLU(gate) * up -> inter (bf16, route-major). Phase 2: W2 times
// inter -> y (bf16) plus the sum of squares of y * (1 + w) per route. After all units: per
// token, out = sum over its local routes of weight * rsqrt(ss / 4096 + eps) * (1 + w) * y.
//
// CTA = 16 consumer warps + 1 producer warp + 1 store warp. The producer claims units from a
// global counter and streams each unit's packed weight blocks (TMA 1-D bulk copies) and its
// activation rows into a 3-stage shared-memory ring. A stage holds 8 blocks of 32 rows x 256 K;
// two consumer warps share a block (8 k-steps each). A consumer warp decodes NVFP4 to BF16 in
// registers and runs mma.sync m16n8k16 against activation fragments from ldmatrix. At a unit's
// end the warps of each 32-row sub-block reduce their K partials in shared memory; the owner
// warp applies the epilogue math into a staging buffer, and the store warp writes it to global
// memory with 16-byte stores and signals completion, so consumers never wait on global writes.
// (single translation unit)

#ifdef MOE_EMU
#include "emu_rt.h"
#else
#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long long size_t_moe;
#else
#include <stdint.h>
#endif
#include <cuda_bf16.h>
#define DEVFN __device__ __forceinline__

namespace moe {  // platform layer lives in the namespace: CUDA headers define global names such as ballot

DEVFN int tid() { return threadIdx.x; }
DEVFN int bid() { return blockIdx.x; }
DEVFN int nbid() { return gridDim.x; }
DEVFN uint8_t* dyn_smem() {
  extern __shared__ __align__(128) uint8_t moe_smem_raw[];
  return moe_smem_raw;
}
DEVFN void sync_cta() { __syncthreads(); }
DEVFN void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVFN void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVFN void syncwarp() { __syncwarp(); }
DEVFN uint32_t shfl_xor(uint32_t v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
DEVFN float shfl_xor_f(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
DEVFN int shfl_idx(int v, int src) { return __shfl_sync(0xffffffffu, v, src); }
DEVFN int shfl_up_i(int v, int d) { return __shfl_up_sync(0xffffffffu, v, d); }
DEVFN uint32_t ballot(bool b) { return __ballot_sync(0xffffffffu, b); }
DEVFN uint32_t redux_max_u32(uint32_t v) { return __reduce_max_sync(0xffffffffu, v); }
DEVFN uint32_t redux_min_u32(uint32_t v) { return __reduce_min_sync(0xffffffffu, v); }
DEVFN uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVFN void mbar_init(void* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVFN void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVFN void mbar_arrive(void* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEVFN void mbar_arrive_expect_tx(void* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
DEVFN bool mbar_try_wait(void* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}
DEVFN void bulk_g2s(void* dst, const void* src, uint32_t bytes, void* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
DEVFN void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
// programmatic dependent launch: wait for the previous kernel's results; let the next kernel launch early
DEVFN void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVFN void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// L2 prefetch hint of [p, p + bytes) (16-byte aligned, bytes a multiple of 16); no completion
DEVFN void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
DEVFN void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// TMA bulk reduction: global[dst .. dst + bytes) += shared[src ..] (FP32 add), bulk-group completion
DEVFN void bulk_red_add_f32(float* gdst, const void* ssrc, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" ::"l"(gdst),
               "r"(smem_u32(ssrc)), "r"(bytes)
               : "memory");
}
DEVFN void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DEVFN void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DEVFN void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DEVFN void st_shared_v2(void* p, float a, float b) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(smem_u32(p)), "f"(a), "f"(b) : "memory");
}
DEVFN uint4 lds128(const void* p) { return *(const uint4*)p; }
DEVFN uint4 ldcg128(const void* p) { return __ldcg((const uint4*)p); }
DEVFN float ldcg_f(const float* p) { return __ldcg(p); }
// streaming 16-byte load of read-only data used once (no L1 allocation)
// the same load kept in program order (volatile, memory clobber): used before griddepcontrol.wait, which
// ptxas would otherwise schedule ahead of a freely movable load
DEVFN uint4 ldg_stream128_pre(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
DEVFN uint4 ldg_stream128(const void* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEVFN uint32_t ldg_nc32(const void* p) {
  uint32_t r;
  asm("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
DEVFN void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
DEVFN void ldsm_x2(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(p)));
}
DEVFN void mma16816(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEVFN uint32_t hmul2_bf16(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t hmul2_lo(uint32_t a, uint32_t s) {  // a * {s.lo, s.lo}; ptxas folds the broadcast (.H0_H0)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 ss;\n mov.b32 {l, h}, %2;\n mov.b32 ss, {l, l};\n"
      " fma.rn.bf16x2 %0, %1, ss, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t hmul2_hi(uint32_t a, uint32_t s) {  // a * {s.hi, s.hi} (.H1_H1)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 ss;\n mov.b32 {l, h}, %2;\n mov.b32 ss, {h, h};\n"
      " fma.rn.bf16x2 %0, %1, ss, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }
DEVFN uint32_t rotl(uint32_t x, int n) { return __funnelshift_l(x, x, n); }
DEVFN int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVFN int atom_add_relaxed(int* p, int v) {
  int o;
  asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
DEVFN int atom_add_acqrel(int* p, int v) {
  int o;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
DEVFN void red_add_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DEVFN void threadfence() { __threadfence(); }
DEVFN void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEVFN void fence_block() { __threadfence_block(); }
DEVFN void atom_max_u64(unsigned long long* p, unsigned long long v) { atomicMax(p, v); }
DEVFN unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
DEVFN unsigned long long clk64() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %clock64;" : "=l"(t));
  return t;
}
DEVFN void atom_add_f32(float* p, float v) { atomicAdd(p, v); }
DEVFN void red_add_v2_f32(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory");
}
DEVFN void atom_or_shared(uint32_t* p, uint32_t v) { atomicOr(p, v); }
DEVFN void atom_add_shared(int* p, int v) { atomicAdd(p, v); }
DEVFN int atom_add_acqrel_cta_shared(int* p, int v) {   // orders the warp's prior writes (after syncwarp) for the CTA
  int o;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(o) : "r"(smem_u32(p)), "r"(v) : "memory");
  return o;
}
DEVFN void spin_pause() { __nanosleep(32); }
DEVFN void spin_hint() {}   // try_wait already suspends in hardware; the emulator yields here
DEVFN uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
DEVFN float bf2f(uint16_t h) { return __uint_as_float(((uint32_t)h) << 16); }
DEVFN float u2f(uint32_t u) { return __uint_as_float(u); }
DEVFN float fexp(float x) { return __expf(x); }
DEVFN float frsqrt(float x) { return rsqrtf(x); }
DEVFN int popc(uint32_t x) { return __popc(x); }
DEVFN int fns(uint32_t m, int n) {  // position of the n-th (0-based) set bit
  for (int k = 0; k < n; ++k) m &= m - 1u;
  return __ffs((int)m) - 1;
}
template <class T> DEVFN T dmin(T a, T b) { return a < b ? a : b; }
template <class T> DEVFN T dmax(T a, T b) { return a < b ? b : a; }
}  // namespace moe
#endif

// gvx: skinny GEMV for decode (m <= 8 tokens) with whole weight rows per CTA and FP32 FMA (exact for FP32 weights:
// the router as given). out[m][N] = x[m][K] W[N][K]^T; CTA b owns rows [ROWS b, ROWS (b + 1)) over the whole K, so
// there are no cross-CTA sums. Everything goes out at once: the CTA's weight rows (contiguous: NCH bulk copies, one
// mbarrier each) and the m token rows (bulk copies). Thread t takes K [1024 i + 4 t, + 4) for i < K / 1024 (16-byte
// shared loads, no bank conflicts); warp-shuffle sums, then shared atomics over the 8 warps.
// Needs moe_plat.cuh, or emu_rt.h.
namespace moe {}
namespace gvx {
using namespace moe;

constexpr int NTHR = 256, NCH = 4;

template <int ROWS, int K, int MAXM, bool F32W>
struct Cfg {
  static constexpr int WE = F32W ? 4 : 2;            // weight element bytes
  static constexpr int WB = ROWS * K * WE;
  static constexpr int XB = MAXM * K * 2;
  static constexpr int OFF_W = 0, OFF_X = WB, OFF_R = WB + XB;
  static constexpr int OFF_BAR = OFF_R + ROWS * MAXM * 4;
  static constexpr int SMEM = OFF_BAR + 8 * (NCH + 1) + 16;
  static_assert(K % 1024 == 0 && WB % (NCH * 16) == 0, "layout");
  static_assert(SMEM <= 227 * 1024, "shared memory");
};

struct Params {
  const void* w;         // [N][K] fp32 or bf16
  const uint16_t* x;     // [m][K] bf16 (row stride xs)
  void* out;             // [m][N] fp32 or bf16
  int m, N, xs, out_f32;
};

#ifdef MOE_EMU
DEVFN float u2f_(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
#else
DEVFN float u2f_(uint32_t u) { return __uint_as_float(u); }
#endif

DEVFN void ld4(const uint8_t* p, bool f32, float* v) {
  if (f32) {
    const uint4 u = lds128(p);
    v[0] = u2f_(u.x);
    v[1] = u2f_(u.y);
    v[2] = u2f_(u.z);
    v[3] = u2f_(u.w);
  } else {
    const uint2 u = *(const uint2*)p;
    v[0] = bf2f((uint16_t)(u.x & 0xFFFFu));
    v[1] = bf2f((uint16_t)(u.x >> 16));
    v[2] = bf2f((uint16_t)(u.y & 0xFFFFu));
    v[3] = bf2f((uint16_t)(u.y >> 16));
  }
}

template <int ROWS, int K, int MAXM, bool F32W>
DEVFN void gvx_body(const Params& p) {
  using C = Cfg<ROWS, K, MAXM, F32W>;
  uint8_t* sm = dyn_smem();
  uint64_t* bars = (uint64_t*)(sm + C::OFF_BAR);
  float* red = (float*)(sm + C::OFF_R);
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int m = p.m;
  if (t == 0) {
    for (int i = 0; i < NCH + 1; ++i) mbar_init(bars + i, 1);
    fence_mbar_init();
  }
  for (int i = t; i < ROWS * MAXM; i += NTHR) red[i] = 0.f;
  sync_cta();
  if (t == 0) {
    const uint8_t* src = (const uint8_t*)p.w + (size_t)bid() * C::WB;
    constexpr uint32_t CB = C::WB / NCH;
    for (int i = 0; i < NCH; ++i) {
      mbar_arrive_expect_tx(bars + i, CB);
      bulk_g2s(sm + C::OFF_W + i * CB, src + (size_t)i * CB, CB, bars + i);
    }
    pdl_wait();
    mbar_arrive_expect_tx(bars + NCH, (uint32_t)(m * K * 2));
    for (int r = 0; r < m; ++r)
      bulk_g2s(sm + C::OFF_X + r * K * 2, p.x + (size_t)r * p.xs, (uint32_t)(K * 2), bars + NCH);
  }
  float acc[ROWS][MAXM];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < MAXM; ++j) acc[r][j] = 0.f;
  for (int i = 0; i < NCH + 1; ++i)
    while (!mbar_try_wait(bars + i, 0)) spin_hint();
#pragma unroll 2
  for (int it = 0; it < K / 1024; ++it) {
    const int k = it * 1024 + 4 * t;
    float xv[MAXM][4];
#pragma unroll
    for (int j = 0; j < MAXM; ++j) {
      if (j < m) {
        const uint2 u = *(const uint2*)(sm + C::OFF_X + ((size_t)j * K + k) * 2);
        xv[j][0] = bf2f((uint16_t)(u.x & 0xFFFFu));
        xv[j][1] = bf2f((uint16_t)(u.x >> 16));
        xv[j][2] = bf2f((uint16_t)(u.y & 0xFFFFu));
        xv[j][3] = bf2f((uint16_t)(u.y >> 16));
      } else {
        xv[j][0] = xv[j][1] = xv[j][2] = xv[j][3] = 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float wv[4];
      ld4(sm + C::OFF_W + ((size_t)r * K + k) * C::WE, F32W, wv);
#pragma unroll
      for (int j = 0; j < MAXM; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[r][j] = fmaf(wv[e], xv[j][e], acc[r][j]);
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < MAXM; ++j) {
      if (j >= m) continue;
      float v = acc[r][j];
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) v += shfl_xor_f(v, d);
      if (lane == 0) atom_add_f32(red + r * MAXM + j, v);
    }
  sync_cta();
  for (int i = t; i < ROWS * m; i += NTHR) {
    const int r = i / m, j = i - r * m;
    const int row = bid() * ROWS + r;
    const float v = red[r * MAXM + j];
    if (p.out_f32) ((float*)p.out)[(size_t)j * p.N + row] = v;
    else ((uint16_t*)p.out)[(size_t)j * p.N + row] = f2bf(v);
  }
  (void)warp;
}

}  // namespace gvx

template <int ROWS, int K, int MAXM, bool F32W>
__global__ void __launch_bounds__(gvx::NTHR, 1) gvx_kernel(const gvx::Params p) {
  gvx::gvx_body<ROWS, K, MAXM, F32W>(p);
}

template <int ROWS, int K, int MAXM, bool F32W>
static int64_t gvx_launch(const gvx::Params& p, cudaStream_t st) {
  using C = gvx::Cfg<ROWS, K, MAXM, F32W>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute((const void*)&gvx_kernel<ROWS, K, MAXM, F32W>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess)
      return -2;
    attr = true;
  }
  if (p.N % ROWS || p.m > MAXM || p.m < 1) return -3;
  gvx_kernel<ROWS, K, MAXM, F32W><<<p.N / ROWS, gvx::NTHR, C::SMEM, st>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : -5;
}

int64_t gvx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t cfg) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  gvx::Params p;
  p.w = w.data_ptr();
  p.x = (const uint16_t*)x.data_ptr();
  p.out = out.data_ptr();
  p.m = (int)x.size(0);
  p.xs = (int)x.stride(0);
  p.N = (int)out.size(1);
  p.out_f32 = out.scalar_type() == torch::kFloat32 ? 1 : 0;
  if (x.stride(1) != 1 || out.stride(0) != p.N || !w.is_contiguous()) return -6;
  switch ((int)cfg) {
    case 0: return gvx_launch<2, 8192, 1, true>(p, st);
    case 1: return gvx_launch<2, 8192, 8, true>(p, st);
    case 2: return gvx_launch<8, 4096, 1, false>(p, st);
    case 3: return gvx_launch<8, 4096, 8, false>(p, st);
    default: return -4;
  }
}

'''
_GVX_CPP = "int64_t gvx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t cfg);"
_GVX_EXT = None
GVX_CFGS = [(2, 8192, 1, True), (2, 8192, 8, True), (8, 4096, 1, False), (8, 4096, 8, False)]


def _gvx_ext():
    global _GVX_EXT
    if _GVX_EXT is None:
        t = time.time()
        _GVX_EXT = load_inline("muse_proj_gvx_v11", cpp_sources=_GVX_CPP, cuda_sources=_GVX_CUDA,
                               functions=["gvx_run"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
        print(f"GVX ext compiled in {time.time() - t:.1f}s", flush=True)
    return _GVX_EXT


def _gvx_plans(layer, m, n, k):
    out = []
    for c, (rows, kk, maxm, f32w) in enumerate(GVX_CFGS):
        if f32w != (layer == "router") or kk != k or m > maxm or (maxm > 1 and m == 1) or n % rows:
            continue
        out.append({"kind": "gvx", "cfg": c})
    return out


def _run_gvx(plan, layer, x, n, state):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    w = state["router"] if layer == "router" else state["w"][layer][:n]
    r = _gvx_ext().gvx_run(w, x, out, plan["cfg"])
    if r != 0:
        raise RuntimeError(f"gvx_run returned {r}")
    return out


# ----------------------------------------------------------------------------------------------
# rtw: router GEMM (BF16 hi + lo, wgmma, cluster split-K) for 8 .. 256 tokens
# ----------------------------------------------------------------------------------------------
_RTW_CUDA = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
// Muse Spark Open routed experts, NVFP4 W4A16, one persistent kernel.
//
// Shared by the GPU build (nvcc via torch load_inline) and the CPU emulator (g++ -DMOE_EMU).
//
// Work unit = (phase, local expert, row block, token pass). Phase 1: W13 (gate/up rows
// interleaved per 8) times x, SiLU(gate) * up -> inter (bf16, route-major). Phase 2: W2 times
// inter -> y (bf16) plus the sum of squares of y * (1 + w) per route. After all units: per
// token, out = sum over its local routes of weight * rsqrt(ss / 4096 + eps) * (1 + w) * y.
//
// CTA = 16 consumer warps + 1 producer warp + 1 store warp. The producer claims units from a
// global counter and streams each unit's packed weight blocks (TMA 1-D bulk copies) and its
// activation rows into a 3-stage shared-memory ring. A stage holds 8 blocks of 32 rows x 256 K;
// two consumer warps share a block (8 k-steps each). A consumer warp decodes NVFP4 to BF16 in
// registers and runs mma.sync m16n8k16 against activation fragments from ldmatrix. At a unit's
// end the warps of each 32-row sub-block reduce their K partials in shared memory; the owner
// warp applies the epilogue math into a staging buffer, and the store warp writes it to global
// memory with 16-byte stores and signals completion, so consumers never wait on global writes.
// (single translation unit)

#ifdef MOE_EMU
#include "emu_rt.h"
#else
#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long long size_t_moe;
#else
#include <stdint.h>
#endif
#include <cuda_bf16.h>
#define DEVFN __device__ __forceinline__

namespace moe {  // platform layer lives in the namespace: CUDA headers define global names such as ballot

DEVFN int tid() { return threadIdx.x; }
DEVFN int bid() { return blockIdx.x; }
DEVFN int nbid() { return gridDim.x; }
DEVFN uint8_t* dyn_smem() {
  extern __shared__ __align__(128) uint8_t moe_smem_raw[];
  return moe_smem_raw;
}
DEVFN void sync_cta() { __syncthreads(); }
DEVFN void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVFN void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVFN void syncwarp() { __syncwarp(); }
DEVFN uint32_t shfl_xor(uint32_t v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
DEVFN float shfl_xor_f(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
DEVFN int shfl_idx(int v, int src) { return __shfl_sync(0xffffffffu, v, src); }
DEVFN int shfl_up_i(int v, int d) { return __shfl_up_sync(0xffffffffu, v, d); }
DEVFN uint32_t ballot(bool b) { return __ballot_sync(0xffffffffu, b); }
DEVFN uint32_t redux_max_u32(uint32_t v) { return __reduce_max_sync(0xffffffffu, v); }
DEVFN uint32_t redux_min_u32(uint32_t v) { return __reduce_min_sync(0xffffffffu, v); }
DEVFN uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVFN void mbar_init(void* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVFN void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVFN void mbar_arrive(void* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEVFN void mbar_arrive_expect_tx(void* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
DEVFN bool mbar_try_wait(void* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}
DEVFN void bulk_g2s(void* dst, const void* src, uint32_t bytes, void* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
DEVFN void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
// programmatic dependent launch: wait for the previous kernel's results; let the next kernel launch early
DEVFN void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVFN void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// L2 prefetch hint of [p, p + bytes) (16-byte aligned, bytes a multiple of 16); no completion
DEVFN void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
DEVFN void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// TMA bulk reduction: global[dst .. dst + bytes) += shared[src ..] (FP32 add), bulk-group completion
DEVFN void bulk_red_add_f32(float* gdst, const void* ssrc, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" ::"l"(gdst),
               "r"(smem_u32(ssrc)), "r"(bytes)
               : "memory");
}
DEVFN void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DEVFN void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DEVFN void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DEVFN void st_shared_v2(void* p, float a, float b) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(smem_u32(p)), "f"(a), "f"(b) : "memory");
}
DEVFN uint4 lds128(const void* p) { return *(const uint4*)p; }
DEVFN uint4 ldcg128(const void* p) { return __ldcg((const uint4*)p); }
DEVFN float ldcg_f(const float* p) { return __ldcg(p); }
// streaming 16-byte load of read-only data used once (no L1 allocation)
// the same load kept in program order (volatile, memory clobber): used before griddepcontrol.wait, which
// ptxas would otherwise schedule ahead of a freely movable load
DEVFN uint4 ldg_stream128_pre(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
DEVFN uint4 ldg_stream128(const void* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEVFN uint32_t ldg_nc32(const void* p) {
  uint32_t r;
  asm("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
DEVFN void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
DEVFN void ldsm_x2(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(p)));
}
DEVFN void mma16816(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEVFN uint32_t hmul2_bf16(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t hmul2_lo(uint32_t a, uint32_t s) {  // a * {s.lo, s.lo}; ptxas folds the broadcast (.H0_H0)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 ss;\n mov.b32 {l, h}, %2;\n mov.b32 ss, {l, l};\n"
      " fma.rn.bf16x2 %0, %1, ss, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t hmul2_hi(uint32_t a, uint32_t s) {  // a * {s.hi, s.hi} (.H1_H1)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 ss;\n mov.b32 {l, h}, %2;\n mov.b32 ss, {h, h};\n"
      " fma.rn.bf16x2 %0, %1, ss, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVFN uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }
DEVFN uint32_t rotl(uint32_t x, int n) { return __funnelshift_l(x, x, n); }
DEVFN int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVFN int atom_add_relaxed(int* p, int v) {
  int o;
  asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
DEVFN int atom_add_acqrel(int* p, int v) {
  int o;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
DEVFN void red_add_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DEVFN void threadfence() { __threadfence(); }
DEVFN void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEVFN void fence_block() { __threadfence_block(); }
DEVFN void atom_max_u64(unsigned long long* p, unsigned long long v) { atomicMax(p, v); }
DEVFN unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
DEVFN unsigned long long clk64() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %clock64;" : "=l"(t));
  return t;
}
DEVFN void atom_add_f32(float* p, float v) { atomicAdd(p, v); }
DEVFN void red_add_v2_f32(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory");
}
DEVFN void atom_or_shared(uint32_t* p, uint32_t v) { atomicOr(p, v); }
DEVFN void atom_add_shared(int* p, int v) { atomicAdd(p, v); }
DEVFN int atom_add_acqrel_cta_shared(int* p, int v) {   // orders the warp's prior writes (after syncwarp) for the CTA
  int o;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(o) : "r"(smem_u32(p)), "r"(v) : "memory");
  return o;
}
DEVFN void spin_pause() { __nanosleep(32); }
DEVFN void spin_hint() {}   // try_wait already suspends in hardware; the emulator yields here
DEVFN uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
DEVFN float bf2f(uint16_t h) { return __uint_as_float(((uint32_t)h) << 16); }
DEVFN float u2f(uint32_t u) { return __uint_as_float(u); }
DEVFN float fexp(float x) { return __expf(x); }
DEVFN float frsqrt(float x) { return rsqrtf(x); }
DEVFN int popc(uint32_t x) { return __popc(x); }
DEVFN int fns(uint32_t m, int n) {  // position of the n-th (0-based) set bit
  for (int k = 0; k < n; ++k) m &= m - 1u;
  return __ffs((int)m) - 1;
}
template <class T> DEVFN T dmin(T a, T b) { return a < b ? a : b; }
template <class T> DEVFN T dmax(T a, T b) { return a < b ? b : a; }
}  // namespace moe
#endif

// Extra platform primitives for the attention kernels (FP8 mma, cp.async, f16 conversions).
// GPU versions here; the CPU emulator versions are in emu_rt.h.
#ifndef MOE_EMU
namespace moe {
DEVFN void cp_async16(void* smem, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(smem)), "l"(g) : "memory");
}
DEVFN void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEVFN void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
// arrive (no count increment) on an mbarrier once this thread's earlier cp.async copies have landed
DEVFN void cp_async_mbar_arrive(void* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// D[16 x 8] += A[16 x 32] B[32 x 8], E4M3 inputs, FP32 accumulators
DEVFN void mma_e4m3(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// D[16 x 8] += A[16 x 16] B[16 x 8], F16 inputs, FP32 accumulators
DEVFN void mma_f16(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// two E4M3 bytes (byte 0, byte 1) -> F16x2 (low half, high half)
DEVFN uint32_t e4m3x2_to_f16x2(uint16_t s) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(s));
  return h;
}
// two floats -> E4M3 bytes (lo -> byte 0, hi -> byte 1), round to nearest even, saturating
DEVFN uint16_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// four E4M3 bytes -> two F16x2 (bytes 0, 1 -> lo; bytes 2, 3 -> hi), no shifts
DEVFN void e4m3x4_to_f16x2x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, l;\n\tcvt.rn.f16x2.e4m3x2 %1, h;\n\t}"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
DEVFN uint32_t f32x2_to_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVFN void ldsm_x4_t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
DEVFN float fexp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// clusters and distributed shared memory
typedef uint32_t dsaddr;
DEVFN int cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}
DEVFN void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEVFN dsaddr ds_map(const void* p, int rank) {
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(smem_u32(p)), "r"(rank));
  return a;
}
DEVFN dsaddr ds_off(dsaddr a, int bytes) { return a + (uint32_t)bytes; }
// two floats (8-byte aligned); not volatile: the address comes from ds_map, which stays after the cluster barrier
DEVFN void ds_ld_f2(dsaddr a, float& x, float& y) {
  asm("ld.shared::cluster.v2.f32 {%0, %1}, [%2];" : "=f"(x), "=f"(y) : "r"(a));
}
DEVFN void ds_ld_f4(dsaddr a, float4& v) {
  asm("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
}
DEVFN float ds_ld_f(dsaddr a) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory");
  return v;
}
// 8x8 b16 matrix transpose across the warp (thread l: row l / 4, elements 2 (l % 4), + 1)
DEVFN uint32_t movmatrix_t(uint32_t a) {
  uint32_t d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}
DEVFN float fsigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
DEVFN void fsincos(float x, float* s, float* c) { sincosf(x, s, c); }
DEVFN uint4 ldg128(const void* p) { return *(const uint4*)p; }
// in program order (before griddepcontrol.wait)
DEVFN uint4 ldg128_pre(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
}  // namespace moe
#endif

// generated by mk_wgmma.py: wgmma.mma_async m64nNk16 f32 += bf16 (A registers) x bf16 (B smem descriptor)
#ifndef MOE_EMU
#include <cuda.h>
namespace moe {
DEVFN void wgr_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVFN void wgr_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVFN void wgr_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
// smem matrix descriptor, no swizzle: start, LBO (next 8 K), SBO (next 8 rows of N), all in bytes
DEVFN unsigned long long wgr_desc(const void* p, uint32_t lbo, uint32_t sbo) {
  const unsigned long long a = smem_u32(p);
  return ((a >> 4) & 0x3FFFull) | ((unsigned long long)((lbo >> 4) & 0x3FFF) << 16) |
         ((unsigned long long)((sbo >> 4) & 0x3FFF) << 32);
}
template <int N> DEVFN void wgr(float* d, const uint32_t* a, unsigned long long desc);
template <> DEVFN void wgr<8>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<16>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %13, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<24>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %17, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<32>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<40>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %25, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<48>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %29, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<56>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %33, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<64>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<72>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<80>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %45, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<88>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %49, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, %48, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<96>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %53, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<104>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %57, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51}, {%52, %53, %54, %55}, %56, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<112>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %61, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<120>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %65, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59}, {%60, %61, %62, %63}, %64, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<128>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %69, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<136>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %73, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, {%68, %69, %70, %71}, %72, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<144>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %77, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, {%72, %73, %74, %75}, %76, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<152>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %81, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75}, {%76, %77, %78, %79}, %80, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<160>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %85, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<168>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %89, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n168k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83}, {%84, %85, %86, %87}, %88, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<176>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %93, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, {%88, %89, %90, %91}, %92, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<184>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %97, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n184k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91}, {%92, %93, %94, %95}, %96, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<192>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %101, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<200>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %105, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n200k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99}, {%100, %101, %102, %103}, %104, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<208>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %109, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103}, {%104, %105, %106, %107}, %108, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<216>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %113, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n216k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107}, {%108, %109, %110, %111}, %112, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<224>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %117, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<232>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %121, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n232k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115}, {%116, %117, %118, %119}, %120, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<240>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %125, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n240k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119}, {%120, %121, %122, %123}, %124, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<248>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %129, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n248k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123}, {%124, %125, %126, %127}, %128, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
template <> DEVFN void wgr<256>(float* d, const uint32_t* a, unsigned long long desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %133, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
               : "memory");
}
// SS: D[64 x N] += A[64 x 16] (smem descriptor, K-major) x B[16 x N] (smem descriptor, K-major)
template <int N> DEVFN void wgs(float* d, unsigned long long adesc, unsigned long long bdesc);
template <> DEVFN void wgs<8>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<16>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %10, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<24>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %14, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, %12, %13, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<32>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<40>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %22, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, %20, %21, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<48>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %26, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, %24, %25, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<56>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %30, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, %28, %29, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<64>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<72>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %38, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<80>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %42, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<88>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %46, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, %44, %45, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<96>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %50, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<104>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %54, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51}, %52, %53, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<112>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %58, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, %56, %57, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<120>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %62, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59}, %60, %61, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<128>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<136>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %70, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, %68, %69, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<144>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %74, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<152>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %78, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75}, %76, %77, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<160>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %82, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, %80, %81, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<168>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %86, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n168k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83}, %84, %85, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<176>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %90, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, %88, %89, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<184>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %94, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n184k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91}, %92, %93, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<192>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %98, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<200>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %102, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n200k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99}, %100, %101, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<208>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %106, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103}, %104, %105, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<216>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %110, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n216k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107}, %108, %109, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<224>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %114, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, %112, %113, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<232>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %118, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n232k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115}, %116, %117, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<240>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %122, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n240k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119}, %120, %121, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<248>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %126, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n248k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123}, %124, %125, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
template <> DEVFN void wgs<256>(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %130, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
               : "l"(adesc), "l"(bdesc), "r"(1)
               : "memory");
}
// smem matrix descriptor, K-major with the 128-byte swizzle (the TMA SWIZZLE_128B layout): 8-row atoms of
// 8 x 128 bytes, SBO = byte distance of 8-row groups; the tile base must be 1024-byte aligned
DEVFN unsigned long long wgr_desc_sw128(const void* p, uint32_t sbo) {
  const unsigned long long a = smem_u32(p);
  return ((a >> 4) & 0x3FFFull) | (1ull << 16) | ((unsigned long long)((sbo >> 4) & 0x3FFF) << 32) | (1ull << 62);
}
// TMA 2-D tile load (tensor map in param / const / global space) into shared memory, mbarrier completion
typedef CUtensorMap tmap_t;
DEVFN void tma_load_2d(void* dst, const tmap_t* tm, int c0, int c1, void* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(smem_u32(bar))
               : "memory");
}
DEVFN void tma_prefetch_desc(const tmap_t* tm) { asm volatile("prefetch.tensormap [%0];" ::"l"(tm) : "memory"); }
}  // namespace moe
#endif

// rtw: router GEMM for 16 .. 256 tokens with the FP32 router weights as a BF16 hi + lo pair (FP32 accumulation, as
// SGLang does above 8 tokens): out[m][256] (FP32) = x[m][8192] (hi + lo)[256][8192]^T, sm_90a wgmma.
// CTA = one warpgroup: 64 experts (n-tile nt = bid / KS) x a K slice of KC (ks = bid % KS); everything it reads goes
// out at once by TMA (128-byte swizzle): hi and lo tiles [KC / 64 chunks][64 experts][64 K] and the tokens
// [KC / 64][MT rows][64 K] (rows >= m read as zeros); 2 KC / 16 wgmma m64nMTk16 (A = weights, B = tokens).
// K slices meet in two steps: the CL CTAs of a cluster (consecutive slices) add their partial tiles over DSMEM (rank
// r takes token rows [r MT / CL, (r + 1) MT / CL)) into ws[nt][cluster][MT][64]; per (nt, r), the last of the
// KS / CL clusters to arrive (counter) adds the cluster partials and stores out (counters left zero).
// Needs moe_plat.cuh + att_plat.cuh (clusters) + wgr_gpu.cuh (wgmma, tensor maps), or emu_rt.h.
namespace moe {}
namespace rtw {
using namespace moe;

constexpr int NE = 256, K = 8192, NTILE = NE / 64;
constexpr int PS = 68;   // FP32 row stride of a partial tile in shared memory (conflict-free fragment stores)

template <int MT, int CL, int KC>
struct Cfg {
  static constexpr int KS = K / KC;               // K slices per n-tile
  static constexpr int NCL = KS / CL;             // clusters per n-tile
  static constexpr int NCH = KC / 64;             // 64-K chunks per slice
  static constexpr int WB = NCH * 64 * 128;       // bytes of one weight tile (hi or lo)
  static constexpr int XB = NCH * MT * 128;       // bytes of the token tile
  static constexpr int OFF_HI = 0, OFF_LO = WB, OFF_X = 2 * WB;
  static constexpr int OFF_P = 0;                 // partial tile [MT][PS] floats over the weight and token tiles
  static constexpr int OFF_BAR = 2 * WB + XB;
  static constexpr int SMEM = OFF_BAR + 128 + 1024;  // + room to align the base to 1024
  static_assert(MT * PS * 4 <= 2 * WB + XB, "partial tile fits over the tiles");
  static_assert(KS % CL == 0 && MT % CL == 0, "split");
  static_assert(MT % 8 == 0 && MT <= 256, "wgmma n");
  static_assert(OFF_BAR + 128 + 1024 <= 227 * 1024 && NCH <= 8, "shared memory");
};

struct alignas(64) Params {
  tmap_t thi, tlo;      // [256][8192] bf16, box 64 x 64, 128-byte swizzle
  tmap_t tx;            // [m][8192] bf16, box 64 x MT, 128-byte swizzle
  float* ws;            // [NTILE][NCL][MT][64] cluster partials
  int* cnt;             // [NTILE][CL] arrival counters: zero on entry and exit
  float* out;           // [m][256] fp32
  int m;
};

template <int MT, int CL, int KC>
DEVFN void rtw_body(const Params& p) {
  using C = Cfg<MT, CL, KC>;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);
  uint64_t* bar = (uint64_t*)(sm + C::OFF_BAR);   // one per 64-K chunk (hi, lo and token tiles)
  int* flag = (int*)(sm + C::OFF_BAR + 64);
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int nt = bid() / C::KS, ks = bid() % C::KS;
  const int rank = CL > 1 ? cluster_rank() : 0;
  const int cl = ks / CL;
  const int k0 = ks * KC, n0 = nt * 64;
  if (t == 0) {
    for (int c = 0; c < C::NCH; ++c) mbar_init(bar + c, 1);
    fence_mbar_init();
  }
  sync_cta();
  if (t == 0) {
    for (int c = 0; c < C::NCH; ++c) {
      mbar_arrive_expect_tx(bar + c, (uint32_t)(2 * 8192 + MT * 128));
      tma_load_2d(sm + C::OFF_HI + c * 8192, &p.thi, k0 + 64 * c, n0, bar + c);
      tma_load_2d(sm + C::OFF_LO + c * 8192, &p.tlo, k0 + 64 * c, n0, bar + c);
    }
    pdl_wait();   // the tokens come from the previous kernel
    for (int c = 0; c < C::NCH; ++c) tma_load_2d(sm + C::OFF_X + c * (MT * 128), &p.tx, k0 + 64 * c, 0, bar + c);
  }
  float acc[MT / 2];
#pragma unroll
  for (int j = 0; j < MT / 2; ++j) acc[j] = 0.f;
  wgr_fence();
#pragma unroll
  for (int c = 0; c < C::NCH; ++c) {
    while (!mbar_try_wait(bar + c, 0)) spin_hint();   // chunk c landed: its wgmma overlap the later chunks' loads
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const unsigned long long bx = wgr_desc_sw128(sm + C::OFF_X + c * (MT * 128) + 32 * kk, 1024);
      wgs<MT>(acc, wgr_desc_sw128(sm + C::OFF_HI + c * 8192 + 32 * kk, 1024), bx);
      wgs<MT>(acc, wgr_desc_sw128(sm + C::OFF_LO + c * 8192 + 32 * kk, 1024), bx);
    }
  }
  wgr_commit();
  wgr_wait<0>();
#ifndef MOE_EMU
#pragma unroll
  for (int j = 0; j < MT / 2; ++j) asm volatile("" : "+f"(acc[j])::"memory");
#endif
  // partial tile in natural layout P[token][expert] (row stride PS) over the tiles: after every warp's wgmma reads
  // (each warp's wait covers only its own part of the warpgroup's wgmma)
  sync_cta();
  float* P = (float*)(sm + C::OFF_P);
  {
    const int er = 16 * warp + (lane >> 2);
#pragma unroll
    for (int j = 0; j < MT / 2; ++j) {
      const int tok = 8 * (j >> 2) + 2 * (lane & 3) + (j & 1);
      const int e = er + 8 * ((j >> 1) & 1);
      P[tok * PS + e] = acc[j];
    }
  }
  if (CL > 1) {
    syncwarp();
    cluster_sync();
  } else {
    sync_cta();
  }
  // rank r: token rows [r MT / CL, (r + 1) MT / CL): the CL partials (16-byte DSMEM loads) -> ws
  constexpr int TR = MT / CL;               // token rows per rank
  constexpr int NF4 = TR * 16;              // float4 per rank
  float* wsc = p.ws + (((size_t)nt * C::NCL + cl) * MT) * 64;
  for (int f = t; f < NF4; f += 128) {
    // NCL == 1: the cluster sum is the result (straight to out)
    const int tok = rank * TR + (f >> 4), c4 = f & 15;
    const float* src = P + tok * PS + 4 * c4;
    float4 s = *(const float4*)src;
#pragma unroll
    for (int q = 1; q < CL; ++q) {
      float4 v;
      ds_ld_f4(ds_map(src, (rank + q) % CL), v);
      s.x += v.x;
      s.y += v.y;
      s.z += v.z;
      s.w += v.w;
    }
    if (C::NCL == 1) {
      if (tok < p.m) *(float4*)(p.out + (size_t)tok * NE + n0 + 4 * c4) = s;
    } else {
      *(float4*)(wsc + tok * 64 + 4 * c4) = s;
    }
  }
  if (C::NCL > 1) fence_acq_rel_gpu();   // this thread's ws rows, before the arrival count
  if (CL > 1) {
    syncwarp();
    cluster_sync();   // no CTA leaves while another reads its shared memory
  }
  // per (nt, rank): the last of the NCL clusters adds the cluster partials of rows [r TR, (r + 1) TR) and stores out
  if (C::NCL == 1) return;
  sync_cta();
  if (t == 0) {
    fence_acq_rel_gpu();
    const int old = atom_add_acqrel(p.cnt + nt * CL + rank, 1);
    *flag = old == C::NCL - 1;
    if (old == C::NCL - 1) p.cnt[nt * CL + rank] = 0;
    fence_acq_rel_gpu();
  }
  sync_cta();
  if (!*flag) return;
  for (int f = t; f < NF4; f += 128) {
    const int tok = rank * TR + (f >> 4), c4 = f & 15;
    if (tok >= p.m) continue;
    float4 s = float4{0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < C::NCL; ++c) {
      const uint4 u = ldcg128(p.ws + (((size_t)nt * C::NCL + c) * MT + tok) * 64 + 4 * c4);
      s.x += u2f(u.x);
      s.y += u2f(u.y);
      s.z += u2f(u.z);
      s.w += u2f(u.w);
    }
    *(float4*)(p.out + (size_t)tok * NE + n0 + 4 * c4) = s;
  }
}

}  // namespace rtw

template <int MT, int CL, int KC>
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(128, 1) rtw_kernel(const __grid_constant__ rtw::Params p) {
  rtw::rtw_body<MT, CL, KC>(p);
}
template <int MT, int CL, int KC>
static int64_t rtw_launch(const rtw::Params& p, cudaStream_t st) {
  using C = rtw::Cfg<MT, CL, KC>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute((const void*)&rtw_kernel<MT, CL, KC>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             C::SMEM) != cudaSuccess)
      return -2;
    attr = true;
  }
  if (p.m > MT || p.m < 1) return -3;
  rtw_kernel<MT, CL, KC><<<rtw::NTILE * C::KS, 128, C::SMEM, st>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : -5;
}
typedef CUresult (*rtw_encode_fn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static rtw_encode_fn g_rtw_encode = nullptr;
static bool rtw_tmap(CUtensorMap* m, const void* base, uint64_t rows, uint32_t box_rows) {
  if (!g_rtw_encode) {
    cudaDriverEntryPointQueryResult q;
    void* fn = nullptr;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess || !fn) return false;
    g_rtw_encode = (rtw_encode_fn)fn;
  }
  cuuint64_t dims[2] = {(cuuint64_t)rtw::K, rows};
  cuuint64_t strides[1] = {(cuuint64_t)rtw::K * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  return g_rtw_encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)base, dims, strides, box, es,
                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
static const int RTW_MT[] = {16, 16, 32, 32, 32, 128, 128, 128, 128, 256, 256, 256, 256};
// rtz: router GEMM for up to 256 tokens with the FP32 router weights as a BF16 hi + lo pair (FP32 accumulation, as
// SGLang does above 8 tokens): out[m][256] (FP32) = x[m][8192] (bf16) (hi + lo)[256][8192]^T, sm_90a wgmma.
// Tokens are the wgmma M side (A = x, NM m-tiles of 64 rows; rows >= m read as zeros), experts the N side (B = NE
// weight rows). A cluster of CL CTAs covers the WHOLE K of its NE = 256 CL / G experts (G CTAs in all), so the K
// reduction is one DSMEM step inside the cluster: no global partial sums, no counters, no second pass.
// CTA = 4 consumer warps (one warpgroup: 2 NM wgmma m64nNEk16 per k-step, hi and lo) + 1 producer warp (TMA ring
// of S stages; stage = one 64-K chunk: hi [NE][64] | lo [NE][64] | x [64 NM][64], 128-byte swizzle).
// Needs moe_plat.cuh + att_plat.cuh (clusters, DSMEM) + wgr_gpu.cuh (wgmma, tensor maps), or emu_rt.h.
namespace moe {}
namespace rtz {
using namespace moe;

constexpr int NEXP = 256, K = 8192;
constexpr int NTHR = 160;

template <int CL, int NE, int NM>
struct Cfg {
  static constexpr int KS = K / CL;               // K per CTA
  static constexpr int NCH = KS / 64;             // 64-K chunks per CTA
  static constexpr int WB = NE * 128;             // bytes of one weight chunk (hi or lo)
  static constexpr int XB = 64 * NM * 128;        // bytes of one x chunk
  static constexpr int STB = 2 * WB + XB;         // stage bytes (each part 1024-aligned)
  static constexpr int S0 = (200 * 1024) / STB;
  static constexpr int S = S0 < NCH ? (S0 < 8 ? S0 : 8) : (NCH < 8 ? NCH : 8);   // ring stages
  static constexpr int PS = NE + 4;               // partial tile row stride (floats)
  static constexpr int OFF_BAR = S * STB;
  static constexpr int SMEM = OFF_BAR + 2 * 8 * 8 + 1024;   // + room to align the base to 1024
  static_assert(NCH * 64 == KS && KS * CL == K, "K split");
  static_assert(NE % 8 == 0 && NE <= 64 && WB % 1024 == 0, "experts per CTA");
  static_assert(S >= 2, "ring");
  static_assert(64 * NM * PS * 4 <= S * STB, "partial tile fits over the ring");
  static_assert(SMEM <= 227 * 1024, "shared memory");
};

struct alignas(64) Params {
  tmap_t thi, tlo;      // [256][8192] bf16, box 64 x NE, 128-byte swizzle
  tmap_t tx;            // [m][8192] bf16, box 64 x 64 NM, 128-byte swizzle (rows >= m: zeros)
  float* out;           // [m][256] fp32
  int m;
};

template <int CL, int NE, int NM>
DEVFN void rtz_body(const Params& p) {
  using C = Cfg<CL, NE, NM>;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);
  uint64_t* full = (uint64_t*)(sm + C::OFF_BAR);
  uint64_t* empty = full + 8;
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int grp = bid() / CL;                       // expert group
  const int rank = CL > 1 ? cluster_rank() : 0;     // K slice
  const int e0 = grp * NE, k0 = rank * C::KS;
  if (t == 0) {
    for (int i = 0; i < C::S; ++i) {
      mbar_init(&full[i], 1);
      mbar_init(&empty[i], 4);   // one arrival per consumer warp
    }
    fence_mbar_init();
  }
  sync_cta();
  if (warp == 4) {
    // ---- producer: weights first (constants), the tokens after the previous kernel
    if (lane == 0) {
      for (int c = 0; c < C::NCH; ++c) {
        const int slot = c % C::S;
        if (c >= C::S) while (!mbar_try_wait(&empty[slot], (uint32_t)((c / C::S - 1) & 1))) spin_hint();
        uint8_t* st = sm + slot * C::STB;
        mbar_arrive_expect_tx(&full[slot], (uint32_t)C::STB);
        tma_load_2d(st, &p.thi, k0 + 64 * c, e0, &full[slot]);
        tma_load_2d(st + C::WB, &p.tlo, k0 + 64 * c, e0, &full[slot]);
        if (c == 0) pdl_wait();   // the tokens come from the previous kernel
        tma_load_2d(st + 2 * C::WB, &p.tx, k0 + 64 * c, 0, &full[slot]);
      }
    }
    pdl_trigger();
  } else {
    // ---- consumer warpgroup
    float acc[NM][NE / 2];
#pragma unroll
    for (int i = 0; i < NM; ++i)
#pragma unroll
      for (int j = 0; j < NE / 2; ++j) acc[i][j] = 0.f;
    for (int c = 0; c < C::NCH; ++c) {
      const int slot = c % C::S;
      while (!mbar_try_wait(&full[slot], (uint32_t)((c / C::S) & 1))) spin_hint();
      uint8_t* st = sm + slot * C::STB;
      wgr_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const unsigned long long bh = wgr_desc_sw128(st + 32 * kk, 1024);
        const unsigned long long bl = wgr_desc_sw128(st + C::WB + 32 * kk, 1024);
#pragma unroll
        for (int i = 0; i < NM; ++i) {
          const unsigned long long ax = wgr_desc_sw128(st + 2 * C::WB + i * 8192 + 32 * kk, 1024);
          wgs<NE>(acc[i], ax, bh);
          wgs<NE>(acc[i], ax, bl);
        }
      }
      wgr_commit();
      if (c > 0) {
        wgr_wait<1>();   // chunk c - 1 read: free its slot
        if (lane == 0) mbar_arrive(&empty[(c - 1) % C::S]);
      }
    }
    wgr_wait<0>();
#ifndef MOE_EMU
#pragma unroll
    for (int i = 0; i < NM; ++i)
#pragma unroll
      for (int j = 0; j < NE / 2; ++j) asm volatile("" : "+f"(acc[i][j])::"memory");
#endif
    // every warp's wgmma reads are done before the partial tile overwrites the ring
    bar_named(1, 128);
    float* P = (float*)sm;
    const int g = lane >> 2, c4 = lane & 3;
#pragma unroll
    for (int i = 0; i < NM; ++i)
#pragma unroll
      for (int j = 0; j < NE / 2; ++j) {
        const int tok = 64 * i + 16 * warp + g + 8 * ((j >> 1) & 1);
        const int e = 8 * (j >> 2) + 2 * c4 + (j & 1);
        P[tok * C::PS + e] = acc[i][j];
      }
  }
  // ---- the K reduction over the cluster: rank r sums the CL partials of float4 groups [r n / CL, (r + 1) n / CL)
  if (CL > 1) {
    syncwarp();
    cluster_sync();
  } else {
    sync_cta();
  }
  {
    const float* P = (const float*)sm;
    const int n4 = p.m * (NE / 4);
    const int f0 = (int)((long long)rank * n4 / CL), f1 = (int)((long long)(rank + 1) * n4 / CL);
    for (int f = f0 + t; f < f1; f += NTHR) {
      const int tok = f / (NE / 4), c4 = f % (NE / 4);
      const float* src = P + tok * C::PS + 4 * c4;
      float4 s = float4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int q = 0; q < CL; ++q) {
        float4 v;
        if (CL > 1) ds_ld_f4(ds_map(src, q), v);
        else v = *(const float4*)src;
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
      }
      *(float4*)(p.out + (size_t)tok * NEXP + e0 + 4 * c4) = s;
    }
  }
  if (CL > 1) {
    syncwarp();
    cluster_sync();   // no CTA leaves while another reads its shared memory
  }
}

}  // namespace rtz

template <int CL, int NE, int NM>
__global__ void __launch_bounds__(rtz::NTHR, 1) rtz_kernel(const __grid_constant__ rtz::Params p) {
  rtz::rtz_body<CL, NE, NM>(p);
}
template <int CL, int NE, int NM>
static int64_t rtz_launch(const rtz::Params& p, cudaStream_t st) {
  using C = rtz::Cfg<CL, NE, NM>;
  static int state = 0;   // 0 not checked, 1 usable, -1 not usable (attributes, or the clusters do not fit at once)
  const void* fn = (const void*)&rtz_kernel<CL, NE, NM>;
  cudaLaunchConfig_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.gridDim = dim3((rtz::NEXP / NE) * CL, 1, 1);
  cfg.blockDim = dim3(rtz::NTHR, 1, 1);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  if (state == 0) {
    state = -1;
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) return -2;
    if (CL > 8 && cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) return -3;
    int ncl = 0;
    if (cudaOccupancyMaxActiveClusters(&ncl, fn, &cfg) != cudaSuccess) return -4;
    if (ncl < rtz::NEXP / NE) return -10 - ncl;   // a second wave would double the time
    state = 1;
  }
  if (state < 0) return -4;
  if (p.m > 64 * NM || p.m < 1) return -5;
  return cudaLaunchKernelEx(&cfg, rtz_kernel<CL, NE, NM>, p) == cudaSuccess ? 0 : -6;
}
static const int RTZ_NE[] = {16, 32, 8, 32, 16, 32, 32, 16, 32, 32};
static const int RTZ_NM[] = {1, 1, 1, 1, 2, 2, 2, 4, 4, 4};
// skw: BF16 GEMM for 65 .. 256 tokens with skinny-K-major weights: out[m][N] = x[m][K] W[N][K]^T (FP32 accumulation,
// bf16 or fp32 output), sm_90a wgmma, for the decode layer's dense projections at 128 / 256 tokens.
// Tokens are the wgmma M side (A = x, 64-row sub-tiles), weight rows the N side (B = NT rows of W). CTA = n-tile of NT
// weight rows x a K slice; a cluster of CL CTAs covers the whole K of its n-tile, so the K reduction is one DSMEM step
// inside the cluster (each rank finishes 1/CL of the tile). 2 consumer warpgroups (tokens [64 MW w, 64 MW (w + 1)))
// + 1 producer warp (TMA ring of S stages; stage = one 64-K chunk: W [NT][64] | x [128 MW][64], 128-byte swizzle).
// Needs moe_plat.cuh + att_plat.cuh (clusters, DSMEM) + wgr_gpu.cuh (wgmma, tensor maps), or emu_rt.h.
namespace moe {}
namespace skw {
using namespace moe;

constexpr int NTHR = 384;   // 8 consumer warps (2 warpgroups) + the producer warpgroup (warp 8 issues the TMA)
constexpr int CREG = 232, PREG = 40;   // setmaxnreg: 256 x 232 + 128 x 40 <= 64 K
#ifndef MOE_EMU
template <int N> DEVFN void skw_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N)); }
template <int N> DEVFN void skw_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N)); }
#else
template <int N> DEVFN void skw_inc() {}
template <int N> DEVFN void skw_dec() {}
#endif

template <int NT, int MW, int CL>
struct Cfg {
  static constexpr int WB = NT * 128;             // bytes of one weight chunk [NT][64] bf16
  static constexpr int XB = 128 * MW * 128;       // bytes of one token chunk [128 MW][64] bf16
  static constexpr int STB = WB + XB;
  static constexpr int PS = NT + 4;               // partial tile row stride (floats)
  static constexpr int PB = 128 * MW * PS * 4;    // partial tile bytes
  static constexpr int S0 = (200 * 1024) / STB;
  static constexpr int S = S0 > 8 ? 8 : S0;       // ring stages
  static constexpr int RING = S * STB > PB ? S * STB : PB;
  static constexpr int OFF_BAR = RING;
  static constexpr int SMEM = OFF_BAR + 2 * 8 * 8 + 1024;   // + room to align the base to 1024
  static_assert(NT % 8 == 0 && NT <= 256 && WB % 1024 == 0, "weight rows per CTA");
  static_assert(MW == 1 || MW == 2, "token tiles per warpgroup");
  static_assert(S >= 2, "ring");
  static_assert(SMEM <= 227 * 1024, "shared memory");
};

struct alignas(64) Params {
  tmap_t tw;            // W [N][K] bf16, box 64 x NT, 128-byte swizzle
  tmap_t tx;            // x [m][K] bf16, box 64 x 128 MW, 128-byte swizzle (rows >= m: zeros)
  uint16_t* out;        // [m][os] bf16 (when outf == nullptr)
  float* outf;          // [m][os] fp32, or nullptr
  int m, K, os;
};

template <int NT, int MW, int CL>
DEVFN void skw_body(const Params& p) {
  using C = Cfg<NT, MW, CL>;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);
  uint64_t* full = (uint64_t*)(sm + C::OFF_BAR);
  uint64_t* empty = full + 8;
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int tile = bid() / CL;                      // n-tile
  const int rank = CL > 1 ? cluster_rank() : 0;     // K slice
  const int KS = p.K / CL, NCH = KS / 64;
  const int n0 = tile * NT, k0 = rank * KS;
  if (t == 0) {
    for (int i = 0; i < C::S; ++i) {
      mbar_init(&full[i], 1);
      mbar_init(&empty[i], 8);   // one arrival per consumer warp
    }
    fence_mbar_init();
  }
  sync_cta();
  if (warp >= 8) {
    // ---- producer warpgroup: warp 8 lane 0 issues the weight chunks first (constants), the tokens after the
    // previous kernel
    skw_dec<PREG>();
    if (warp == 8 && lane == 0) {
      for (int c = 0; c < NCH; ++c) {
        const int slot = c % C::S;
        if (c >= C::S) while (!mbar_try_wait(&empty[slot], (uint32_t)((c / C::S - 1) & 1))) spin_hint();
        uint8_t* st = sm + slot * C::STB;
        mbar_arrive_expect_tx(&full[slot], (uint32_t)C::STB);
        tma_load_2d(st, &p.tw, k0 + 64 * c, n0, &full[slot]);
        if (c == 0) pdl_wait();   // the tokens come from the previous kernel
        tma_load_2d(st + C::WB, &p.tx, k0 + 64 * c, 0, &full[slot]);
      }
    }
    pdl_trigger();
  } else {
    // ---- consumer warpgroup h: tokens [64 MW h, 64 MW (h + 1))
    skw_inc<CREG>();
    const int h = warp >> 2, w = warp & 3;
    float acc[MW][NT / 2];
#pragma unroll
    for (int i = 0; i < MW; ++i)
#pragma unroll
      for (int j = 0; j < NT / 2; ++j) acc[i][j] = 0.f;
    for (int c = 0; c < NCH; ++c) {
      const int slot = c % C::S;
      while (!mbar_try_wait(&full[slot], (uint32_t)((c / C::S) & 1))) spin_hint();
      uint8_t* st = sm + slot * C::STB;
      wgr_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const unsigned long long bw = wgr_desc_sw128(st + 32 * kk, 1024);
#pragma unroll
        for (int i = 0; i < MW; ++i) {
          const unsigned long long ax = wgr_desc_sw128(st + C::WB + (MW * h + i) * 8192 + 32 * kk, 1024);
          wgs<NT>(acc[i], ax, bw);
        }
      }
      wgr_commit();
      if (c > 0) {
        wgr_wait<1>();   // chunk c - 1 read: free its slot
        if (lane == 0) mbar_arrive(&empty[(c - 1) % C::S]);
      }
    }
    wgr_wait<0>();
#ifndef MOE_EMU
#pragma unroll
    for (int i = 0; i < MW; ++i)
#pragma unroll
      for (int j = 0; j < NT / 2; ++j) asm volatile("" : "+f"(acc[i][j])::"memory");
#endif
    // every consumer warp's wgmma reads are done before the partial tile overwrites the ring
    bar_named(1, 256);
    float* P = (float*)sm;
    const int g = lane >> 2, c4 = lane & 3;
#pragma unroll
    for (int i = 0; i < MW; ++i)
#pragma unroll
      for (int j = 0; j < NT / 2; ++j) {
        const int tok = 64 * (MW * h + i) + 16 * w + g + 8 * ((j >> 1) & 1);
        const int e = 8 * (j >> 2) + 2 * c4 + (j & 1);
        P[tok * C::PS + e] = acc[i][j];
      }
  }
  // ---- the K reduction over the cluster: rank r finishes float4 groups [r n / CL, (r + 1) n / CL) of the tile
  if (CL > 1) {
    syncwarp();
    cluster_sync();
  } else {
    sync_cta();
  }
  {
    const float* P = (const float*)sm;
    const int n4 = p.m * (NT / 4);
    const int f0 = (int)((long long)rank * n4 / CL), f1 = (int)((long long)(rank + 1) * n4 / CL);
    for (int f = f0 + t; f < f1; f += NTHR) {
      const int tok = f / (NT / 4), q4 = f % (NT / 4);
      const float* src = P + tok * C::PS + 4 * q4;
      float4 s = float4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int q = 0; q < CL; ++q) {
        float4 v;
        if (CL > 1) ds_ld_f4(ds_map(src, q), v);
        else v = *(const float4*)src;
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
      }
      const size_t o = (size_t)tok * p.os + n0 + 4 * q4;
      if (p.outf) {
        *(float4*)(p.outf + o) = s;
      } else {
        const uint32_t lo = (uint32_t)f2bf(s.x) | ((uint32_t)f2bf(s.y) << 16);
        const uint32_t hi = (uint32_t)f2bf(s.z) | ((uint32_t)f2bf(s.w) << 16);
        *(uint2*)(p.out + o) = uint2{lo, hi};
      }
    }
  }
  if (CL > 1) {
    syncwarp();
    cluster_sync();   // no CTA leaves while another reads its shared memory
  }
}

}  // namespace skw

template <int NT, int MW, int CL>
__global__ void __launch_bounds__(skw::NTHR, 1) skw_kernel(const __grid_constant__ skw::Params p) {
  skw::skw_body<NT, MW, CL>(p);
}
template <int NT, int MW, int CL>
static int64_t skw_launch(const skw::Params& p, int N, cudaStream_t st) {
  using C = skw::Cfg<NT, MW, CL>;
  static int attr = 0;          // 1 set, -1 failed
  static int ok_n = 0;          // the largest N whose clusters all fit at once
  static int bad_n = 1 << 30;   // the smallest N whose clusters do not
  const void* fn = (const void*)&skw_kernel<NT, MW, CL>;
  cudaLaunchConfig_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.gridDim = dim3((N / NT) * CL, 1, 1);
  cfg.blockDim = dim3(skw::NTHR, 1, 1);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  if (attr == 0)
    attr = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess ? 1 : -1;
  if (attr < 0) return -2;
  if (N > ok_n) {
    if (N >= bad_n) return -4;
    int ncl = 0;
    if (cudaOccupancyMaxActiveClusters(&ncl, fn, &cfg) != cudaSuccess) return -4;
    if (ncl < N / NT) {   // a second wave would double the time
      bad_n = N;
      return -10 - ncl;
    }
    ok_n = N;
  }
  if (p.m > 128 * MW || p.m < 1 || N % NT || p.K % (64 * CL)) return -5;
  return cudaLaunchKernelEx(&cfg, skw_kernel<NT, MW, CL>, p) == cudaSuccess ? 0 : -6;
}
static bool skw_tmap(CUtensorMap* m, const void* base, uint64_t K, uint64_t rows, uint32_t box_rows) {
  if (!g_rtw_encode) {
    cudaDriverEntryPointQueryResult q;
    void* fn = nullptr;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess || !fn) return false;
    g_rtw_encode = (rtw_encode_fn)fn;
  }
  cuuint64_t dims[2] = {K, rows};
  cuuint64_t strides[1] = {K * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  return g_rtw_encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)base, dims, strides, box, es,
                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
static const int SKW_NT[] = {72, 192, 72, 96, 256, 128, 128, 64, 128, 128, 64, 64};
static const int SKW_MW[] = {1, 1, 2, 2, 1, 1, 2, 2, 1, 2, 2, 1};
int64_t skw_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t cfg) {
  skw::Params p;
  memset((void*)&p, 0, sizeof(p));
  if (cfg < 0 || cfg >= (int64_t)(sizeof(SKW_NT) / sizeof(int))) return -4;
  const int64_t K = x.size(1), N = out.size(1);
  if (x.stride(1) != 1 || x.stride(0) != K || w.size(1) != K || w.size(0) < N || out.stride(0) != N) return -6;
  if (!skw_tmap(&p.tw, w.data_ptr(), (uint64_t)K, (uint64_t)N, (uint32_t)SKW_NT[cfg])) return -7;
  if (!skw_tmap(&p.tx, x.data_ptr(), (uint64_t)K, (uint64_t)x.size(0), (uint32_t)(128 * SKW_MW[cfg]))) return -8;
  if (out.scalar_type() == at::kFloat) p.outf = (float*)out.data_ptr();
  else p.out = (uint16_t*)out.data_ptr();
  p.m = (int)x.size(0);
  p.K = (int)K;
  p.os = (int)N;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch ((int)cfg) {
    case 0: return skw_launch<72, 1, 4>(p, N, st);
    case 1: return skw_launch<192, 1, 8>(p, N, st);
    case 2: return skw_launch<72, 2, 4>(p, N, st);
    case 3: return skw_launch<96, 2, 4>(p, N, st);
    case 4: return skw_launch<256, 1, 4>(p, N, st);
    case 5: return skw_launch<128, 1, 2>(p, N, st);
    case 6: return skw_launch<128, 2, 2>(p, N, st);
    case 7: return skw_launch<64, 2, 1>(p, N, st);
    case 8: return skw_launch<128, 1, 4>(p, N, st);
    case 9: return skw_launch<128, 2, 4>(p, N, st);
    case 10: return skw_launch<64, 2, 2>(p, N, st);
    case 11: return skw_launch<64, 1, 2>(p, N, st);
    default: return -4;
  }
}

int64_t rtz_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, int64_t cfg) {
  static const void* c_hi[65] = {nullptr};
  static const void* c_lo[65] = {nullptr};
  static CUtensorMap m_hi[65], m_lo[65];
  rtz::Params p;
  memset((void*)&p, 0, sizeof(p));
  if (cfg < 0 || cfg >= (int64_t)(sizeof(RTZ_NE) / sizeof(int))) return -4;
  if (x.size(1) != rtz::K || x.stride(1) != 1 || x.stride(0) != rtz::K || out.size(1) != rtz::NEXP) return -6;
  const int ne = RTZ_NE[cfg], nm = RTZ_NM[cfg];
  if (hi.data_ptr() != c_hi[ne]) {
    if (!rtw_tmap(&m_hi[ne], hi.data_ptr(), rtz::NEXP, ne)) return -7;
    c_hi[ne] = hi.data_ptr();
  }
  if (lo.data_ptr() != c_lo[ne]) {
    if (!rtw_tmap(&m_lo[ne], lo.data_ptr(), rtz::NEXP, ne)) return -7;
    c_lo[ne] = lo.data_ptr();
  }
  p.thi = m_hi[ne];
  p.tlo = m_lo[ne];
  if (!rtw_tmap(&p.tx, x.data_ptr(), (uint64_t)x.size(0), (uint32_t)(64 * nm))) return -8;
  p.out = (float*)out.data_ptr();
  p.m = (int)x.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch ((int)cfg) {
    case 0: return rtz_launch<8, 16, 1>(p, st);
    case 1: return rtz_launch<16, 32, 1>(p, st);
    case 2: return rtz_launch<4, 8, 1>(p, st);
    case 3: return rtz_launch<8, 32, 1>(p, st);
    case 4: return rtz_launch<8, 16, 2>(p, st);
    case 5: return rtz_launch<16, 32, 2>(p, st);
    case 6: return rtz_launch<8, 32, 2>(p, st);
    case 7: return rtz_launch<8, 16, 4>(p, st);
    case 8: return rtz_launch<16, 32, 4>(p, st);
    case 9: return rtz_launch<8, 32, 4>(p, st);
    default: return -4;
  }
}

int64_t rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor ws,
                torch::Tensor cnt, int64_t cfg) {
  static const void* c_hi = nullptr;
  static const void* c_lo = nullptr;
  static CUtensorMap m_hi, m_lo;
  rtw::Params p;
  memset((void*)&p, 0, sizeof(p));
  if (cfg < 0 || cfg >= (int64_t)(sizeof(RTW_MT) / sizeof(int))) return -4;
  if (x.size(1) != rtw::K || x.stride(1) != 1 || x.stride(0) != rtw::K || out.size(1) != rtw::NE) return -6;
  if (hi.data_ptr() != c_hi) {
    if (!rtw_tmap(&m_hi, hi.data_ptr(), rtw::NE, 64)) return -7;
    c_hi = hi.data_ptr();
  }
  if (lo.data_ptr() != c_lo) {
    if (!rtw_tmap(&m_lo, lo.data_ptr(), rtw::NE, 64)) return -7;
    c_lo = lo.data_ptr();
  }
  p.thi = m_hi;
  p.tlo = m_lo;
  if (!rtw_tmap(&p.tx, x.data_ptr(), (uint64_t)x.size(0), (uint32_t)RTW_MT[cfg])) return -8;
  p.ws = (float*)ws.data_ptr();
  p.cnt = (int*)cnt.data_ptr();
  p.out = (float*)out.data_ptr();
  p.m = (int)x.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch ((int)cfg) {
    case 0: return rtw_launch<16, 4, 256>(p, st);
    case 1: return rtw_launch<16, 8, 256>(p, st);
    case 2: return rtw_launch<32, 4, 256>(p, st);
    case 3: return rtw_launch<32, 8, 256>(p, st);
    case 4: return rtw_launch<32, 4, 512>(p, st);
    case 5: return rtw_launch<128, 2, 256>(p, st);
    case 6: return rtw_launch<128, 4, 128>(p, st);
    case 7: return rtw_launch<128, 8, 128>(p, st);
    case 8: return rtw_launch<128, 4, 256>(p, st);
    case 9: return rtw_launch<256, 2, 256>(p, st);
    case 10: return rtw_launch<256, 4, 128>(p, st);
    case 11: return rtw_launch<256, 8, 128>(p, st);
    case 12: return rtw_launch<256, 4, 256>(p, st);
    default: return -4;
  }
}
// wg5: BF16 GEMM out[m][N] = x[m][K] W[N][K]^T for 1 .. 256 tokens (sm_90a wgmma), FP32 accumulation, BF16 or
// FP32 output, split-K over CTAs with a reduce-scatter through L2. = wg4 (packed weights) with:
//  - two producer threads: the W thread streams the packed weights (1-D bulk copies) with a DEPTH limit (W chunk k
//    goes out once chunk k - D has arrived: a cold start then serves every CTA's chunks in order instead of all at
//    once, so the math overlaps the stream), the x thread keeps NX activation chunks ahead (2-D TMA, L2-resident);
//  - a SMALL epilogue: the accumulators go to shared memory once (unrolled STS), the reduce-scatter and the stores
//    are rolled loops over (unit, thread) (wg4's fully unrolled epilogue, ~160 KB of code, thrashed the
//    instruction cache: 4-26 us).
//
// CTA = (weight tile j of BN rows, token tile tt of 128 tokens, K split s of S); grid = (N / BN) * MT * S with
// MT = ceil(m / 128). Consumer warpgroups h = 0, 1 (tokens [128 tt + 64 h, + 64)), producer warpgroup 2.
// wgmma m64nBNk16: A = x rows (smem), B = W rows (smem). Weights packed (lossless) as [N / BN][K / 64][BN][64]
// blocks already in the 128-byte-swizzle smem image. Chunk k reads x columns (64 k) mod xk (router [W_hi | W_lo]).
// Split-K: units u = 2 b + h (n8 block b, warpgroup h), U = BN / 4; piece q = units [q U / S, (q + 1) U / S);
// the CTA of split s finishes piece s through ws[tile][s][u][128] (float4) and cnt[tile] (monotonic, one counter
// slot per plan).
// Lab modes (p.mode): bit 0 no wgmma, bit 1 no data (the producers arrive without copies).
// Needs moe_plat.cuh + att_plat.cuh + wgr_gpu.cuh (wgmma) + tma_load_2d, or emu_rt.h.
namespace moe {}
namespace wg5 {
using namespace moe;

constexpr int NTHR = 384;
constexpr int CREG = 232, PREG = 40;
#ifndef MOE_EMU
template <int N> DEVFN void wg5_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N)); }
template <int N> DEVFN void wg5_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N)); }
#else
template <int N> DEVFN void wg5_inc() {}
template <int N> DEVFN void wg5_dec() {}
#endif

template <int BN, int NW, int NX>
struct Cfg {
  static constexpr int WB = BN * 128;          // W [BN][64] bf16
  static constexpr int XB = 128 * 128;         // x [128][64] bf16
  static constexpr int OFF_X = NW * WB;
  static constexpr int NB = BN / 8;            // n8 blocks
  static constexpr int U = 2 * NB;             // units (n8 block, warpgroup)
  static constexpr int OFF_BAR = OFF_X + NX * XB;
  static constexpr int SMEM = OFF_BAR + 4 * 16 * 8 + 1024;   // + room to align the base to 1024 bytes
  static_assert(BN % 8 == 0 && BN <= 256 && WB % 1024 == 0, "BN");
  static_assert(NW >= 2 && NW <= 16 && NX >= 2 && NX <= 16, "rings");
  static constexpr bool F32_OK = U * 128 * 16 + 128 * (BN + 4) * 4 <= OFF_BAR;   // FP32 output tile fits too
  static_assert(U * 128 * 16 + 128 * (BN + 8) * 2 <= OFF_BAR, "the accumulator stage + output tile fit over the rings");
  static_assert(SMEM <= 227 * 1024, "shared memory");
};

struct alignas(64) Params {
  tmap_t tx;                  // x [m][xk] bf16, box 64 x 128, 128-byte swizzle (rows >= m read as zeros)
  const uint8_t* wp;          // packed weights
  uint16_t* out;              // [m][os] bf16 (when outf == nullptr)
  float* outf;                // [m][os] fp32, or nullptr
  float* ws;                  // split-K partials: [tiles][S][U][128][4] floats
  int* cnt;                   // [tiles] arrival counters (monotonic)
  unsigned long long* prof;   // [grid][8] time stamps, or nullptr
  int m, N, K, xk, os, S, MT, depth, mode;
};

// the first token of the (unit, thread) element idx = u 128 + tw2 (the second is that + 8)
DEVFN int wg5_tok0(int idx, int tt) {
  const int u = idx >> 7, tw2 = idx & 127;
  return 128 * tt + 64 * (u & 1) + 16 * (tw2 >> 5) + ((tw2 & 31) >> 2);
}

template <int BN, int NW, int NX, bool CL2 = false>
DEVFN void wg5_body(const Params& p) {
  using C = Cfg<BN, NW, NX>;
  constexpr int NB = C::NB, U = C::U;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);
  uint64_t* fullW = (uint64_t*)(sm + C::OFF_BAR);
  uint64_t* emptyW = fullW + 16;
  uint64_t* fullX = fullW + 32;
  uint64_t* emptyX = fullW + 48;
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int S = p.S;
  const int s = bid() % S;
  const int tile = bid() / S;              // = j MT + tt
  const int tt = tile % p.MT, j = tile / p.MT;
  const int NCH = p.K / 64;
  const int c0 = (int)((long long)s * NCH / S), c1 = (int)((long long)(s + 1) * NCH / S);
  const int nch = c1 - c0;
  const bool no_mma = (p.mode & 1) != 0, no_data = (p.mode & 2) != 0;
  unsigned long long* pf = p.prof ? p.prof + (size_t)bid() * 8 : nullptr;   // 8 stamps per CTA
  if (t == 0) {
    if (pf) pf[0] = gtimer();
    for (int i = 0; i < NW; ++i) {
      mbar_init(&fullW[i], 1);
      mbar_init(&emptyW[i], 8);   // one arrival per consumer warp
    }
    for (int i = 0; i < NX; ++i) {
      mbar_init(&fullX[i], 1);
      mbar_init(&emptyX[i], 8);
    }
    fence_mbar_init();
  }
  sync_cta();
  pdl_trigger();
  if (warp >= 8) {
    // ---------------------------------------------------------------- producer warpgroup
    wg5_dec<PREG>();
    if (warp == 8 && lane == 0) {
      // W thread: constants, so they go out before the wait for the previous kernel
      const int D = p.depth < 1 ? 1 : (p.depth > NW ? NW : p.depth);
      auto issue_w = [&](int k) {
        const int slot = k % NW;
        if (no_data) {
          mbar_arrive(&fullW[slot]);
          return;
        }
        mbar_arrive_expect_tx(&fullW[slot], (uint32_t)C::WB);
        bulk_g2s(sm + slot * C::WB, p.wp + ((size_t)j * NCH + c0 + k) * C::WB, (uint32_t)C::WB, &fullW[slot]);
      };
      const int pre = nch < D ? nch : D;
      for (int k = 0; k < pre; ++k) issue_w(k);
      for (int k = pre; k < nch; ++k) {
        const int kd = k - D;   // the chunk that must have arrived
        while (!mbar_try_wait(&fullW[kd % NW], (uint32_t)((kd / NW) & 1))) spin_hint();
        if (k >= NW) {
          const int ke = k - NW;   // the chunk whose slot this one takes: consumed
          while (!mbar_try_wait(&emptyW[ke % NW], (uint32_t)((ke / NW) & 1))) spin_hint();
        }
        issue_w(k);
      }
    } else if (warp == 9 && lane == 0) {
      // x thread: the activations come from the previous kernel
      tma_prefetch_desc(&p.tx);
      auto issue_x = [&](int i) {
        const int slot = i % NX;
        if (no_data) {
          mbar_arrive(&fullX[slot]);
          return;
        }
        mbar_arrive_expect_tx(&fullX[slot], (uint32_t)C::XB);
        tma_load_2d(sm + C::OFF_X + slot * C::XB, &p.tx, (64 * (c0 + i)) % p.xk, 128 * tt, &fullX[slot]);
      };
      pdl_wait();
      const int px = nch < NX ? nch : NX;
      for (int i = 0; i < px; ++i) issue_x(i);
      for (int i = 0; i + NX < nch; ++i) {
        while (!mbar_try_wait(&emptyX[i % NX], (uint32_t)((i / NX) & 1))) spin_hint();
        issue_x(i + NX);
      }
    }
    if constexpr (CL2) {
      // the producer warps take part in the consumers' two cluster barriers (every thread of both CTAs arrives)
      syncwarp();
      cluster_sync();
      cluster_sync();
    }
    return;
  }
  // ------------------------------------------------------------------ consumer warpgroup h
  wg5_inc<CREG>();
  const int h = warp >> 2;
  const int tw = t & 127;
  const bool active = 128 * tt + 64 * h < p.m;   // a warpgroup whose 64 tokens are all past m skips its wgmma
  float acc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) acc[i] = 0.f;
  for (int i = 0; i < nch; ++i) {
    const int sw = i % NW, sx = i % NX;
    while (!mbar_try_wait(&fullW[sw], (uint32_t)((i / NW) & 1))) spin_hint();
    while (!mbar_try_wait(&fullX[sx], (uint32_t)((i / NX) & 1))) spin_hint();
    if (pf && t == 0 && i == 0) pf[1] = gtimer();
    if (!no_mma && active) {
      const uint8_t* stw = sm + sw * C::WB;
      const uint8_t* stx = sm + C::OFF_X + sx * C::XB + h * 8192;
      wgr_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const unsigned long long ax = wgr_desc_sw128(stx + 32 * kk, 1024);
        const unsigned long long bw = wgr_desc_sw128(stw + 32 * kk, 1024);
        wgs<BN>(acc, ax, bw);
      }
      wgr_commit();
    }
    if (i > 0) {
      wgr_wait<1>();   // chunk i - 1 read: free its slots (unconditional: no wait gets injected by ptxas)
      if (lane == 0) {
        mbar_arrive(&emptyW[(i - 1) % NW]);
        mbar_arrive(&emptyX[(i - 1) % NX]);
      }
    }
  }
  wgr_wait<0>();
#ifndef MOE_EMU
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) asm volatile("" : "+f"(acc[i])::"memory");
#endif
  if (pf && t == 0) pf[2] = gtimer();
  // ---- epilogue. The rings are free once both warpgroups are past their last wgmma (every copy has landed).
  bar_named(1, 256);
  // pieces = whole n8 blocks of both warpgroups: piece q = blocks [q NB / S, (q + 1) NB / S) = units [2 b0, 2 b1),
  // so a CTA's outputs are one contiguous row range per token
  const int b0 = S > 1 ? s * NB / S : 0, b1 = S > 1 ? (s + 1) * NB / S : NB;
  const int u0 = 2 * b0, u1 = 2 * b1;
  const bool f32 = p.outf != nullptr;
  float* Tf = (float*)(sm + U * 128 * 16);         // [128][BN + 4] fp32 output tile (router)
  uint16_t* Tb = (uint16_t*)(sm + U * 128 * 16);   // [128][BN + 8] bf16 output tile
  constexpr int TSF = BN + 4, TSB = BN + 8;
  // one element (4 floats: rows c, c + 1 of tokens r0, r0 + 8) into the output tile
  auto put = [&](int r0, int c, float x0, float x1, float x2, float x3) {
    if (f32) {
      Tf[r0 * TSF + c] = x0;
      Tf[r0 * TSF + c + 1] = x1;
      Tf[(r0 + 8) * TSF + c] = x2;
      Tf[(r0 + 8) * TSF + c + 1] = x3;
    } else {
      *(uint32_t*)(Tb + r0 * TSB + c) = (uint32_t)f2bf(x0) | ((uint32_t)f2bf(x1) << 16);
      *(uint32_t*)(Tb + (r0 + 8) * TSB + c) = (uint32_t)f2bf(x2) | ((uint32_t)f2bf(x3) << 16);
    }
  };
  if (S == 1) {
    // whole K in this CTA: registers straight into the output tile
    const int r0 = 64 * h + 16 * (warp & 3) + (lane >> 2);
#pragma unroll
    for (int b = 0; b < NB; ++b) put(r0, 8 * b + 2 * (lane & 3), acc[4 * b], acc[4 * b + 1], acc[4 * b + 2], acc[4 * b + 3]);
  } else {
    float4* P = (float4*)sm;   // [U][128] float4, unit u = 2 b + h
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      float4 v;
      v.x = acc[4 * b];
      v.y = acc[4 * b + 1];
      v.z = acc[4 * b + 2];
      v.w = acc[4 * b + 3];
      P[(2 * b + h) * 128 + tw] = v;
    }
    // own elements idx = u0 128 + t + 256 e, e < b1 - b0 (<= NB / 2)
    constexpr int EMAX = NB / 2;
    const int ne = b1 - b0;
    if constexpr (CL2) {
      // ---- S = 2 inside a cluster of 2: the peer's partials of the own blocks come over DSMEM
      cluster_sync();   // both CTAs' P complete (release / acquire at cluster scope)
      if (pf && t == 0) pf[4] = pf[5] = gtimer();
      const int peer = s ^ 1;
      float4 v[EMAX];
#pragma unroll
      for (int e = 0; e < EMAX; ++e)
        if (e < ne) ds_ld_f4(ds_map(P + u0 * 128 + t + 256 * e, peer), v[e]);
#pragma unroll
      for (int e = 0; e < EMAX; ++e)
        if (e < ne) {
          const int idx = u0 * 128 + t + 256 * e;
          const float4 a = P[idx];
          const int u = idx >> 7, tw2 = idx & 127;
          put(64 * (u & 1) + 16 * (tw2 >> 5) + ((tw2 & 31) >> 2), 8 * (u >> 1) + 2 * (tw2 & 3), a.x + v[e].x,
              a.y + v[e].y, a.z + v[e].z, a.w + v[e].w);
        }
      if (pf && t == 0) pf[6] = gtimer();
    } else {
      bar_named(1, 256);
      // ---- reduce-scatter through L2: the other pieces out, wait for the tile's S CTAs, own piece in
      float4* wsb = (float4*)p.ws + (size_t)tile * S * U * 128;
      for (int idx = t; idx < U * 128; idx += 256) {
        const int u = idx >> 7;
        if ((u < u0 || u >= u1) && wg5_tok0(idx, tt) < p.m) wsb[((size_t)s * U + u) * 128 + (idx & 127)] = P[idx];
      }
      bar_named(1, 256);
      if (pf && t == 0) pf[4] = gtimer();
      if (t == 0) {
        fence_acq_rel_gpu();
        const int old = atom_add_relaxed(p.cnt + tile, 1);
        const int target = (old / S + 1) * S;
        while (ld_acquire(p.cnt + tile) < target) spin_hint();
        if (pf) pf[5] = gtimer();
      }
      bar_named(1, 256);
      float4 a[EMAX];
      bool on[EMAX];
#pragma unroll
      for (int e = 0; e < EMAX; ++e) {
        const int idx = u0 * 128 + t + 256 * e;
        on[e] = e < ne && wg5_tok0(idx, tt) < p.m;
        if (on[e]) a[e] = P[idx];
      }
      constexpr int SU = EMAX >= 16 ? 2 : 4;   // sources per round: SU x EMAX loads in flight
      for (int s2 = 0; s2 < S; s2 += SU) {
        uint4 v[SU][EMAX];
#pragma unroll
        for (int k = 0; k < SU; ++k) {
          const bool src_on = s2 + k < S && s2 + k != s;
          const float4* src = wsb + (size_t)(s2 + k) * U * 128 + u0 * 128 + t;
#pragma unroll
          for (int e = 0; e < EMAX; ++e)
            if (src_on && on[e]) v[k][e] = ldcg128(src + 256 * e);
        }
#pragma unroll
        for (int k = 0; k < SU; ++k) {
          const bool src_on = s2 + k < S && s2 + k != s;
#pragma unroll
          for (int e = 0; e < EMAX; ++e)
            if (src_on && on[e]) {
              a[e].x += u2f(v[k][e].x);
              a[e].y += u2f(v[k][e].y);
              a[e].z += u2f(v[k][e].z);
              a[e].w += u2f(v[k][e].w);
            }
        }
      }
#pragma unroll
      for (int e = 0; e < EMAX; ++e)
        if (on[e]) {
          const int idx = u0 * 128 + t + 256 * e;
          const int u = idx >> 7, tw2 = idx & 127;
          put(64 * (u & 1) + 16 * (tw2 >> 5) + ((tw2 & 31) >> 2), 8 * (u >> 1) + 2 * (tw2 & 3), a[e].x, a[e].y,
              a[e].z, a[e].w);
        }
      if (pf && t == 0) pf[6] = gtimer();
    }
  }
  // ---- coalesced 16-byte stores of the own row segment [8 b0, 8 b1) of every token row
  bar_named(1, 256);
  if (pf && t == 0) pf[7] = gtimer();
  if (b1 > b0) {
    if (f32) {
      if constexpr (C::F32_OK) {
        const int seg = 2 * (b1 - b0);   // 16-byte segments (4 floats) per token row
        for (int idx = t; idx < 128 * seg; idx += 256) {
          const int r = idx / seg, q = idx - r * seg;
          const int tok = 128 * tt + r;
          if (tok >= p.m) continue;
          *(float4*)(p.outf + (size_t)tok * p.os + BN * j + 8 * b0 + 4 * q) = *(const float4*)(Tf + r * TSF + 8 * b0 + 4 * q);
        }
      }
    } else {
      const int seg = b1 - b0;   // 16-byte segments (8 bf16) per token row
      for (int idx = t; idx < 128 * seg; idx += 256) {
        const int r = idx / seg, q = idx - r * seg;
        const int tok = 128 * tt + r;
        if (tok >= p.m) continue;
        *(uint4*)(p.out + (size_t)tok * p.os + BN * j + 8 * (b0 + q)) = *(const uint4*)(Tb + r * TSB + 8 * (b0 + q));
      }
    }
  }
  if constexpr (CL2) cluster_sync();   // the peer has read this CTA's P
  if (pf && t == 0) pf[3] = gtimer();
}

}  // namespace wg5

template <int BN, int NW, int NX, bool CL2>
__global__ void __launch_bounds__(wg5::NTHR, 1) wg5_kernel(const __grid_constant__ wg5::Params p) {
  wg5::wg5_body<BN, NW, NX, CL2>(p);
}
template <int BN, int NW, int NX, bool CL2>
static int64_t wg5_launch(const wg5::Params& p, int grid, cudaStream_t st) {
  using C = wg5::Cfg<BN, NW, NX>;
  static int attr = 0;
  static int ncl = -1;   // clusters of 2 that fit at once (CL2)
  const void* fn = (const void*)&wg5_kernel<BN, NW, NX, CL2>;
  if (attr == 0)
    attr = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess ? 1 : -1;
  if (attr < 0) return -2;
  cudaLaunchConfig_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  at[1].id = cudaLaunchAttributeClusterDimension;
  at[1].val.clusterDim.x = CL2 ? 2 : 1;
  at[1].val.clusterDim.y = 1;
  at[1].val.clusterDim.z = 1;
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(wg5::NTHR, 1, 1);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = CL2 ? 2 : 1;
  if (CL2) {
    if (ncl < 0 && cudaOccupancyMaxActiveClusters(&ncl, fn, &cfg) != cudaSuccess) ncl = 0;
    if (ncl < grid / 2) return -100 - ncl;   // a second wave would double the time
  }
  return cudaLaunchKernelEx(&cfg, wg5_kernel<BN, NW, NX, CL2>, p) == cudaSuccess ? 0 : -6;
}
static bool wg5_tmap(CUtensorMap* m, const void* base, uint64_t inner, uint64_t rows, uint64_t row_bytes,
                     uint32_t box_rows) {
  if (!g_rtw_encode) {
    cudaDriverEntryPointQueryResult q;
    void* fn = nullptr;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess || !fn) return false;
    g_rtw_encode = (rtw_encode_fn)fn;
  }
  cuuint64_t dims[2] = {inner, rows};
  cuuint64_t strides[1] = {row_bytes};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  return g_rtw_encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)base, dims, strides, box, es,
                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
static const int WG5_BN[] = {128, 256, 128, 256};
static const int WG5_CL[] = {0, 0, 1, 1};
// out[m][N] = x[m][xk] (period) . W[N][K]^T with W packed (wp, [N / BN][K / 64][BN][64] SW128 blocks);
// ws / cnt: split-K partials and this plan's counters
int64_t wg5_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                torch::Tensor prof, int64_t K, int64_t cfgi, int64_t S, int64_t depth, int64_t mode) {
  if (cfgi < 0 || cfgi >= (int64_t)(sizeof(WG5_BN) / sizeof(int))) return -9;
  const int64_t bn = WG5_BN[cfgi];
  const int64_t N = out.size(1), m = x.size(0), xk = x.size(1);
  if (x.stride(1) != 1 || (x.stride(0) * 2) % 16 || !wp.is_contiguous() || out.stride(1) != 1 || out.stride(0) != N)
    return -6;
  if (wp.numel() * wp.element_size() < N * K * 2 || N % bn || K % 64 || xk % 64 || K % xk || S < 1 || S > K / 64 ||
      m < 1)
    return -3;
  const int64_t MT = (m + 127) / 128, tiles = (N / bn) * MT;
  if (S > 1 && (ws.numel() < tiles * S * (bn / 4) * 512 || cnt.numel() < tiles)) return -4;
  if (out.scalar_type() == at::kFloat && bn > 128) return -11;   // the FP32 output tile fits BN 128 only
  if (WG5_CL[cfgi] && S != 2) return -12;                         // the cluster path is S = 2
  wg5::Params p;
  memset((void*)&p, 0, sizeof(p));
  if (!wg5_tmap(&p.tx, x.data_ptr(), (uint64_t)xk, (uint64_t)m, (uint64_t)x.stride(0) * 2, 128u)) return -8;
  p.wp = (const uint8_t*)wp.data_ptr();
  if (out.scalar_type() == at::kFloat) p.outf = (float*)out.data_ptr();
  else p.out = (uint16_t*)out.data_ptr();
  p.ws = (float*)ws.data_ptr();
  p.cnt = (int*)cnt.data_ptr();
  const int64_t grid = tiles * S;
  p.prof = prof.numel() >= grid * 8 ? (unsigned long long*)prof.data_ptr() : nullptr;
  p.m = (int)m;
  p.N = (int)N;
  p.K = (int)K;
  p.xk = (int)xk;
  p.os = (int)N;
  p.S = (int)S;
  p.MT = (int)MT;
  p.depth = (int)depth;
  p.mode = (int)mode;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch ((int)cfgi) {
    case 0: return wg5_launch<128, 8, 4, false>(p, (int)grid, st);
    case 1: return wg5_launch<256, 5, 3, false>(p, (int)grid, st);
    case 2: return wg5_launch<128, 8, 4, true>(p, (int)grid, st);
    case 3: return wg5_launch<256, 5, 3, true>(p, (int)grid, st);
    default: return -9;
  }
}

// rg: router GEMV for 1 .. 32 tokens: out[m][256] (FP32) = x[m][8192] (bf16) . (W_hi + W_lo)[256][8192]^T with the
// FP32 router weights as a BF16 hi + lo pair and FP32 accumulation (sm_90, mma.sync m16n8k16), built for the lowest
// fixed cost: every CTA issues ALL its loads at once, and the K reduction goes to the output with FP32 vector
// atomics, after an in-kernel zeroing of the output that hides behind the loads.
//
// 128 CTAs = (32 / EA) expert groups of 8 EA experts x (4 EA) K splits of KS = 2048 / EA x columns.
// Weights packed (lossless) per CTA in mma.sync A-fragment order: A tile a (a < EA) is a 16-row matrix whose rows
// 0..7 are 8 experts' hi rows and rows 8..15 their lo rows; layout [KS / 16 k-steps][EA][32 lanes][16 B] = 64 KB per
// CTA, one contiguous stream. x rows of the split (m x 2 KS bytes) go into rows padded by 16 bytes (the row stride
// in words is 4 mod 32: conflict-free 4-byte B-fragment loads).
// 8 warps split the k-steps; NT n8 token tiles; a B fragment serves EA mma. Partials: over the warps in shared
// memory, then D rows r (hi) + r + 8 (lo) per expert, then red.global.add.v4.f32 of 4 adjacent experts.
// Output zeroing: CTA c zeroes its 1/128 of out (after griddepcontrol.wait: the previous kernel may still use the
// memory before it), then a grid barrier (all 128 CTAs resident, one per SM; a monotonic counter: arrival a waits
// for the count G (a / G + 1)) while the loads are in flight; only then the atomics. Needs moe_plat.cuh, or emu_rt.h.
namespace moe {}
namespace rg {
using namespace moe;

#ifdef MOE_EMU
DEVFN void red4(float* p, float a, float b, float c, float d) {
  atom_add_f32(p, a);
  atom_add_f32(p + 1, b);
  atom_add_f32(p + 2, c);
  atom_add_f32(p + 3, d);
}
DEVFN void st_f4_zero(float* p) { p[0] = p[1] = p[2] = p[3] = 0.f; }
#else
DEVFN void red4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEVFN void st_f4_zero(float* p) { *(float4*)p = make_float4(0.f, 0.f, 0.f, 0.f); }
#endif

constexpr int G = 128;                 // CTAs
constexpr int NW = 8, NTHR = NW * 32;
constexpr int WB = 64 * 1024;          // packed weights per CTA

template <int EA, int NT>
struct Cfg {
  static constexpr int SPL = 4 * EA;           // K splits
  static constexpr int NG = 32 / EA;           // expert groups
  static constexpr int KS = 8192 / SPL;        // x columns per CTA
  static constexpr int NKS = KS / 16;          // k-steps per CTA
  static constexpr int KPW = NKS / NW;         // k-steps per warp
  static constexpr int XS = KS * 2 + 16;       // padded x row (bytes)
  static constexpr int OFF_X = WB;
  static constexpr int OFF_R = OFF_X + NT * 8 * XS;
  static constexpr int RB = NW * EA * NT * 32 * 16;   // [NW][EA][NT][32 lanes][4] fp32 warp partials
  static constexpr int OFF_BAR = OFF_R + RB;
  static constexpr int SMEM = OFF_BAR + 64;
  static_assert(NKS * EA * 512 == WB, "weights per CTA");
  static_assert(KPW * NW == NKS, "k-steps per warp");
  static_assert(((XS / 4) & 31) == 4, "x row stride");
  static_assert(EA * NT * 16 <= NTHR, "final threads");
  static_assert(SMEM <= 227 * 1024, "shared memory");
};

struct Params {
  const uint8_t* w;    // packed weights [G][WB]
  const uint16_t* x;   // [m][xs] bf16
  float* out;          // [m][256] fp32
  int* gbar;           // grid barrier counter (monotonic)
  unsigned long long* prof;   // [G][8] time stamps or null: start, barrier passed, data, partials, end
  int m, xs;
};

template <int EA, int NT>
DEVFN void rg_body(const Params& p) {
  using C = Cfg<EA, NT>;
  uint8_t* sm = dyn_smem();
  uint64_t* bar = (uint64_t*)(sm + C::OFF_BAR);
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int c = bid(), grp = c / C::SPL, sp = c % C::SPL;
  const int m = p.m;
  unsigned long long* pf = p.prof ? p.prof + 8 * c : nullptr;
  if (pf && t == 0) pf[0] = gtimer();
  if (t == 0) {
    mbar_init(bar, 1);
    fence_mbar_init();
  }
  sync_cta();
  if (t == 0) {
    // weights first (constants), then the token rows (written by the previous kernel)
    mbar_arrive_expect_tx(bar, (uint32_t)(WB + m * C::KS * 2));
    const uint8_t* src = p.w + (size_t)c * WB;
#pragma unroll
    for (int q = 0; q < 4; ++q) bulk_g2s(sm + q * (WB / 4), src + q * (WB / 4), (uint32_t)(WB / 4), bar);
  }
  pdl_wait();
  if (t == 0) {
    for (int r = 0; r < m; ++r)
      bulk_g2s(sm + C::OFF_X + r * C::XS, p.x + (size_t)r * p.xs + sp * C::KS, (uint32_t)(C::KS * 2), bar);
  }
  pdl_trigger();
  // ---- zero this CTA's share of out, then the grid barrier (the loads are in flight meanwhile)
  {
    const int total = m * 64, per = (total + G - 1) / G;   // float4 units
    const int z0 = c * per, z1 = (c + 1) * per < total ? (c + 1) * per : total;
    for (int i = z0 + t; i < z1; i += NTHR) st_f4_zero(p.out + 4 * (size_t)i);
  }
  sync_cta();
  if (t == 0) {
    fence_acq_rel_gpu();
    const int old = atom_add_relaxed(p.gbar, 1);
    const int target = (old / G + 1) * G;
    while (ld_acquire(p.gbar) < target) spin_hint();
    if (pf) pf[1] = gtimer();
  }
  // ---- data
  while (!mbar_try_wait(bar, 0)) spin_hint();
  if (pf && t == 0) pf[2] = gtimer();
  const int g = lane >> 2, c4 = lane & 3;
  float acc[EA][NT][4];
#pragma unroll
  for (int a = 0; a < EA; ++a)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
  const uint8_t* wb = sm + lane * 16;
  const uint8_t* xb = sm + C::OFF_X + 4 * c4;
#pragma unroll
  for (int i = 0; i < C::KPW; ++i) {
    const int ks = warp * C::KPW + i;
    uint32_t b[NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int tok = 8 * j + g;
      b[j][0] = b[j][1] = 0u;
      if (tok < m) {
        b[j][0] = *(const uint32_t*)(xb + tok * C::XS + ks * 32);
        b[j][1] = *(const uint32_t*)(xb + tok * C::XS + ks * 32 + 16);
      }
    }
#pragma unroll
    for (int a = 0; a < EA; ++a) {
      const uint4 aq = lds128(wb + (ks * EA + a) * 512);
      const uint32_t af[4] = {aq.x, aq.y, aq.z, aq.w};
#pragma unroll
      for (int j = 0; j < NT; ++j) mma16816(acc[a][j], af, b[j]);
    }
  }
  // ---- partials over the warps
  float* red = (float*)(sm + C::OFF_R);
#pragma unroll
  for (int a = 0; a < EA; ++a)
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      float* r = red + (((warp * EA + a) * NT + j) * 32 + lane) * 4;
      r[0] = acc[a][j][0];
      r[1] = acc[a][j][1];
      r[2] = acc[a][j][2];
      r[3] = acc[a][j][3];
    }
  sync_cta();
  if (pf && t == 0) pf[3] = gtimer();
  // thread (a, j, c4, q2, h): token 8 j + 2 c4 + q2, experts 8 (EA grp + a) + 4 h .. + 3; expert g sits in lane
  // 4 g + c4: hi d[q2] + lo d[2 + q2]
  if (t < EA * NT * 16) {
    const int h = t & 1, q2 = (t >> 1) & 1, cc = (t >> 2) & 3, j = (t >> 4) % NT, a = (t >> 4) / NT;
    const int tok = 8 * j + 2 * cc + q2;
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < NW; ++w)
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float* r = red + (((w * EA + a) * NT + j) * 32 + 4 * (4 * h + u) + cc) * 4;
        s[u] += r[q2] + r[2 + q2];
      }
    if (tok < m) red4(p.out + (size_t)tok * 256 + 8 * (EA * grp + a) + 4 * h, s[0], s[1], s[2], s[3]);
  }
  if (pf && t == 0) pf[4] = gtimer();
}

// ---- rg2: x through TMA tiles (box 64 columns x 8 NT rows, 128-byte swizzle, rows past m read as zeros) and one
// mbarrier per warp (its 8 KB weight chunk + its x boxes): a warp starts as soon as its own data is in, so the
// compute of the first warps overlaps the weight stream of the others. mode 0: all weight chunks first, then
// (after griddepcontrol.wait) all x boxes; mode 1: weight chunk 0, griddepcontrol.wait, then per warp its x boxes
// and its weight chunk. Needs tmap_t / tma_load_2d (wgr_gpu.cuh or emu_rt.h).
template <int EA, int NT>
struct Cfg2 {
  static constexpr int SPL = 4 * EA;
  static constexpr int KS = 8192 / SPL;
  static constexpr int NKS = KS / 16;
  static constexpr int KPW = NKS / NW;
  static constexpr int NBOX = KS / 64;           // x boxes of 64 columns
  static constexpr int BPW = NBOX / NW;          // boxes per warp
  static constexpr int BOXB = NT * 8 * 128;      // bytes per box
  static constexpr int WCH = WB / NW;            // weight bytes per warp
  static constexpr int OFF_X = WB;
  static constexpr int OFF_R = OFF_X + NBOX * BOXB;
  static constexpr int RB = NW * EA * NT * 32 * 16;
  static constexpr int OFF_BAR = OFF_R + RB;
  static constexpr int SMEM = OFF_BAR + NW * 8 + 1024;   // + room to align the base to 1024
  static_assert(BPW * NW == NBOX && BPW >= 1, "boxes per warp");
  static_assert(KPW * 16 == BPW * 64, "the k range of a warp = its boxes");
  static_assert(EA * NT * 16 <= NTHR, "final threads");
  static_assert(SMEM <= 227 * 1024, "shared memory");
};

struct alignas(64) Params2 {
  tmap_t tx;                  // x [m][8192] bf16, box 64 x 8 NT, 128-byte swizzle
  const uint8_t* w;           // packed weights [G][WB]
  float* out;                 // [m][256] fp32
  int* gbar;                  // grid barrier counter (monotonic)
  unsigned long long* prof;   // [G][8] or null: start, barrier passed, warp 0 data, partials, end, warp 7 data
  int m, mode;
};

template <int EA, int NT>
DEVFN void rg2_body(const Params2& p) {
  using C = Cfg2<EA, NT>;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);
  uint64_t* bar = (uint64_t*)(sm + C::OFF_BAR);
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int c = bid(), grp = c / C::SPL, sp = c % C::SPL;
  const int m = p.m;
  unsigned long long* pf = p.prof ? p.prof + 8 * c : nullptr;
  if (pf && t == 0) pf[0] = gtimer();
  if (t == 0) {
    for (int i = 0; i < NW; ++i) mbar_init(&bar[i], 1);
    fence_mbar_init();
  }
  sync_cta();
  if (t == 0) {
    const uint8_t* src = p.w + (size_t)c * WB;
    tma_prefetch_desc(&p.tx);
    for (int i = 0; i < NW; ++i) mbar_arrive_expect_tx(&bar[i], (uint32_t)(C::WCH + C::BPW * C::BOXB));
    const int nw0 = p.mode == 1 ? 1 : NW;
    for (int i = 0; i < nw0; ++i) bulk_g2s(sm + i * C::WCH, src + i * C::WCH, (uint32_t)C::WCH, &bar[i]);
    pdl_wait();
    for (int i = 0; i < NW; ++i) {
      if (i >= nw0) bulk_g2s(sm + i * C::WCH, src + i * C::WCH, (uint32_t)C::WCH, &bar[i]);
#pragma unroll
      for (int b = 0; b < C::BPW; ++b) {
        const int box = i * C::BPW + b;
        tma_load_2d(sm + C::OFF_X + box * C::BOXB, &p.tx, sp * C::KS + 64 * box, 0, &bar[i]);
      }
    }
  }
  pdl_wait();
  pdl_trigger();
  {
    const int total = m * 64, per = (total + G - 1) / G;   // float4 units
    const int z0 = c * per, z1 = (c + 1) * per < total ? (c + 1) * per : total;
    for (int i = z0 + t; i < z1; i += NTHR) st_f4_zero(p.out + 4 * (size_t)i);
  }
  sync_cta();
  if (t == 0) {
    fence_acq_rel_gpu();
    const int old = atom_add_relaxed(p.gbar, 1);
    const int target = (old / G + 1) * G;
    while (ld_acquire(p.gbar) < target) spin_hint();
    if (pf) pf[1] = gtimer();
  }
  while (!mbar_try_wait(&bar[warp], 0)) spin_hint();
  if (pf && t == 0) pf[2] = gtimer();
  if (pf && t == 32 * (NW - 1)) pf[5] = gtimer();
  const int g = lane >> 2, c4 = lane & 3;
  float acc[EA][NT][4];
#pragma unroll
  for (int a = 0; a < EA; ++a)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
  const uint8_t* wb = sm + lane * 16;
  const uint8_t* xb = sm + C::OFF_X + g * 128 + 4 * c4;
#pragma unroll
  for (int i = 0; i < C::KPW; ++i) {
    const int ks = warp * C::KPW + i;
    const uint8_t* xr = xb + (ks >> 2) * C::BOXB;
    const int ch = (ks & 3) * 2;
    uint32_t b[NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      b[j][0] = *(const uint32_t*)(xr + j * 1024 + ((ch ^ g) << 4));
      b[j][1] = *(const uint32_t*)(xr + j * 1024 + (((ch + 1) ^ g) << 4));
    }
#pragma unroll
    for (int a = 0; a < EA; ++a) {
      const uint4 aq = lds128(wb + (ks * EA + a) * 512);
      const uint32_t af[4] = {aq.x, aq.y, aq.z, aq.w};
#pragma unroll
      for (int j = 0; j < NT; ++j) mma16816(acc[a][j], af, b[j]);
    }
  }
  float* red = (float*)(sm + C::OFF_R);
#pragma unroll
  for (int a = 0; a < EA; ++a)
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      float* r = red + (((warp * EA + a) * NT + j) * 32 + lane) * 4;
      r[0] = acc[a][j][0];
      r[1] = acc[a][j][1];
      r[2] = acc[a][j][2];
      r[3] = acc[a][j][3];
    }
  sync_cta();
  if (pf && t == 0) pf[3] = gtimer();
  if (t < EA * NT * 16) {
    const int h = t & 1, q2 = (t >> 1) & 1, cc = (t >> 2) & 3, j = (t >> 4) % NT, a = (t >> 4) / NT;
    const int tok = 8 * j + 2 * cc + q2;
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < NW; ++w)
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float* r = red + (((w * EA + a) * NT + j) * 32 + 4 * (4 * h + u) + cc) * 4;
        s[u] += r[q2] + r[2 + q2];
      }
    if (tok < m) red4(p.out + (size_t)tok * 256 + 8 * (EA * grp + a) + 4 * h, s[0], s[1], s[2], s[3]);
  }
  if (pf && t == 0) pf[4] = gtimer();
}

}  // namespace rg

template <int EA, int NT>
__global__ void __launch_bounds__(rg::NTHR, 1) rg_kernel(const __grid_constant__ rg::Params p) {
  rg::rg_body<EA, NT>(p);
}
template <int EA, int NT>
__global__ void __launch_bounds__(rg::NTHR, 1) rg2_kernel(const __grid_constant__ rg::Params2 p) {
  rg::rg2_body<EA, NT>(p);
}
template <int EA, int NT, bool V2>
static int64_t rg_launch(const void* params, cudaStream_t st) {
  const void* fn = V2 ? (const void*)&rg2_kernel<EA, NT> : (const void*)&rg_kernel<EA, NT>;
  const int smem = V2 ? rg::Cfg2<EA, NT>::SMEM : rg::Cfg<EA, NT>::SMEM;
  static int attr = 0;   // 1 ready, -1 refused (all 128 CTAs must be resident at once: grid barrier)
  if (attr == 0) {
    attr = -1;
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess) {
      int nb = 0, dev = 0, nsm = 0;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, rg::NTHR, smem) == cudaSuccess &&
          cudaGetDevice(&dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && nb * nsm >= rg::G)
        attr = 1;
    }
  }
  if (attr < 0) return -2;
  cudaLaunchConfig_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3(rg::G, 1, 1);
  cfg.blockDim = dim3(rg::NTHR, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  if constexpr (V2)
    return cudaLaunchKernelEx(&cfg, rg2_kernel<EA, NT>, *(const rg::Params2*)params) == cudaSuccess ? 0 : -6;
  else
    return cudaLaunchKernelEx(&cfg, rg_kernel<EA, NT>, *(const rg::Params*)params) == cudaSuccess ? 0 : -6;
}
namespace rg {
// ---- rg3: rg2 + a 9th warp (control) for the output zeroing and the grid barrier, so no compute warp waits for the
// barrier before its own math and the thread that issues the loads never fences (RGLAB rg1: the barrier passed only
// at ~3.3 us, after the data, and held warp 0 back). The control warp: griddepcontrol.wait, zero this CTA's share
// of out, then (lane 0) fence.acq_rel.gpu + relaxed atomic arrival (bmode 0), arrival without the fence (bmode 2:
// LAB ONLY, the zeroing is not ordered), or red.release (bmode 3), then the spin; it joins the CTA barrier that
// precedes the atomics. Stamps: [6] control fence start, [7] arrival done (us), [1] barrier passed.
constexpr int NTHR3 = NTHR + 32;

struct alignas(64) Params3 {
  tmap_t tx;
  const uint8_t* w;
  float* out;
  int* gbar;
  unsigned long long* prof;
  int m, mode, bmode;
};

#ifdef MOE_EMU
DEVFN void red_add_release_i(int* p, int v) { atom_add_relaxed(p, v); }
#else
DEVFN void red_add_release_i(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
#endif

template <int EA, int NT>
DEVFN void rg3_body(const Params3& p) {
  using C = Cfg2<EA, NT>;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);
  uint64_t* bar = (uint64_t*)(sm + C::OFF_BAR);
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int c = bid(), grp = c / C::SPL, sp = c % C::SPL;
  const int m = p.m;
  unsigned long long* pf = p.prof ? p.prof + 8 * c : nullptr;
  if (pf && t == 0) pf[0] = gtimer();
  if (t == 0) {
    for (int i = 0; i < NW; ++i) mbar_init(&bar[i], 1);
    fence_mbar_init();
  }
  sync_cta();
  if (warp == NW) {
    // ---- control warp
    pdl_wait();
    const int total = m * 64, per = (total + G - 1) / G;   // float4 units
    const int z0 = c * per, z1 = (c + 1) * per < total ? (c + 1) * per : total;
    for (int i = z0 + lane; i < z1; i += 32) st_f4_zero(p.out + 4 * (size_t)i);
    syncwarp();
    if (lane == 0) {
      if (pf) pf[6] = gtimer();
      int old;
      if (p.bmode == 3) {
        red_add_release_i(p.gbar, 1);
        old = -1;
      } else {
        if (p.bmode != 2) fence_acq_rel_gpu();
        old = atom_add_relaxed(p.gbar, 1);
      }
      if (pf) pf[7] = gtimer();
      if (old >= 0) {
        const int target = (old / G + 1) * G;
        while (ld_acquire(p.gbar) < target) spin_hint();
      } else {
        // red has no return value: wait until the count is a multiple of G again and past our arrival
        int v = ld_acquire(p.gbar);
        while (v % G) {
          spin_hint();
          v = ld_acquire(p.gbar);
        }
      }
      if (pf) pf[1] = gtimer();
    }
    syncwarp();
  } else {
    if (t == 0) {
      const uint8_t* src = p.w + (size_t)c * WB;
      tma_prefetch_desc(&p.tx);
      for (int i = 0; i < NW; ++i) mbar_arrive_expect_tx(&bar[i], (uint32_t)(C::WCH + C::BPW * C::BOXB));
      const int nw0 = p.mode == 1 ? 1 : NW;
      for (int i = 0; i < nw0; ++i) bulk_g2s(sm + i * C::WCH, src + i * C::WCH, (uint32_t)C::WCH, &bar[i]);
      pdl_wait();
      for (int i = 0; i < NW; ++i) {
        if (i >= nw0) bulk_g2s(sm + i * C::WCH, src + i * C::WCH, (uint32_t)C::WCH, &bar[i]);
#pragma unroll
        for (int b = 0; b < C::BPW; ++b) {
          const int box = i * C::BPW + b;
          tma_load_2d(sm + C::OFF_X + box * C::BOXB, &p.tx, sp * C::KS + 64 * box, 0, &bar[i]);
        }
      }
    }
    pdl_trigger();
    while (!mbar_try_wait(&bar[warp], 0)) spin_hint();
    if (pf && t == 0) pf[2] = gtimer();
    if (pf && t == 32 * (NW - 1)) pf[5] = gtimer();
    const int g = lane >> 2, c4 = lane & 3;
    float acc[EA][NT][4];
#pragma unroll
    for (int a = 0; a < EA; ++a)
#pragma unroll
      for (int j = 0; j < NT; ++j) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
    const uint8_t* wb = sm + lane * 16;
    const uint8_t* xb = sm + C::OFF_X + g * 128 + 4 * c4;
#pragma unroll
    for (int i = 0; i < C::KPW; ++i) {
      const int ks = warp * C::KPW + i;
      const uint8_t* xr = xb + (ks >> 2) * C::BOXB;
      const int ch = (ks & 3) * 2;
      uint32_t b[NT][2];
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        b[j][0] = *(const uint32_t*)(xr + j * 1024 + ((ch ^ g) << 4));
        b[j][1] = *(const uint32_t*)(xr + j * 1024 + (((ch + 1) ^ g) << 4));
      }
#pragma unroll
      for (int a = 0; a < EA; ++a) {
        const uint4 aq = lds128(wb + (ks * EA + a) * 512);
        const uint32_t af[4] = {aq.x, aq.y, aq.z, aq.w};
#pragma unroll
        for (int j = 0; j < NT; ++j) mma16816(acc[a][j], af, b[j]);
      }
    }
    float* red = (float*)(sm + C::OFF_R);
#pragma unroll
    for (int a = 0; a < EA; ++a)
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        float* r = red + (((warp * EA + a) * NT + j) * 32 + lane) * 4;
        r[0] = acc[a][j][0];
        r[1] = acc[a][j][1];
        r[2] = acc[a][j][2];
        r[3] = acc[a][j][3];
      }
  }
  sync_cta();
  if (pf && t == 0) pf[3] = gtimer();
  if (t < EA * NT * 16) {
    const float* red = (const float*)(sm + C::OFF_R);
    const int h = t & 1, q2 = (t >> 1) & 1, cc = (t >> 2) & 3, j = (t >> 4) % NT, a = (t >> 4) / NT;
    const int tok = 8 * j + 2 * cc + q2;
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < NW; ++w)
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float* r = red + (((w * EA + a) * NT + j) * 32 + 4 * (4 * h + u) + cc) * 4;
        s[u] += r[q2] + r[2 + q2];
      }
    if (tok < m) red4(p.out + (size_t)tok * 256 + 8 * (EA * grp + a) + 4 * h, s[0], s[1], s[2], s[3]);
  }
  if (pf && t == 0) pf[4] = gtimer();
}


// ---- rg4: rg3 without any fence in the compute CTAs (RGLAB rg2: fence.acq_rel.gpu in a CTA with TMA loads in flight
// takes ~2.3 us, until the loads land). GZ extra "zero" CTAs (blocks G .. G + GZ - 1, one CTA per SM: they run on
// the SMs the compute CTAs leave free) zero out, fence (quick: no loads in flight there) and count themselves in
// czero; the control warp of a compute CTA takes a ticket (relaxed atomic: L = ticket / G, the launch index) and
// waits until czero >= GZ (L + 1) before the atomics. Both counters are monotonic.
constexpr int GZ = 4;

struct alignas(64) Params4 {
  tmap_t tx;
  const uint8_t* w;
  float* out;
  int* ctick;                 // tickets of the compute CTAs (+ G per launch)
  int* czero;                 // zero CTAs done (+ GZ per launch)
  unsigned long long* prof;
  int m, mode;
};

template <int EA, int NT>
DEVFN void rg4_body(const Params4& p) {
  using C = Cfg2<EA, NT>;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);
  uint64_t* bar = (uint64_t*)(sm + C::OFF_BAR);
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int c = bid(), grp = c / C::SPL, sp = c % C::SPL;
  const int m = p.m;
  if (c >= G) {
    // ---- zero CTA: its SM has no loads in flight, so its fence is quick
    pdl_wait();
    const int total = m * 64, per = (total + GZ - 1) / GZ;   // float4 units
    const int z0 = (c - G) * per, z1 = (c - G + 1) * per < total ? (c - G + 1) * per : total;
    for (int i = z0 + t; i < z1; i += NTHR3) st_f4_zero(p.out + 4 * (size_t)i);
    sync_cta();
    if (t == 0) {
      fence_acq_rel_gpu();
      atom_add_relaxed(p.czero, 1);
    }
    return;
  }
  unsigned long long* pf = p.prof ? p.prof + 8 * c : nullptr;
  if (pf && t == 0) pf[0] = gtimer();
  if (t == 0) {
    for (int i = 0; i < NW; ++i) mbar_init(&bar[i], 1);
    fence_mbar_init();
  }
  sync_cta();
  if (warp == NW) {
    // ---- control warp: a ticket (relaxed atomic, no fence) gives the launch index, then the wait for its zero CTAs
    pdl_wait();
    if (lane == 0) {
      if (pf) pf[6] = gtimer();
      const int tk = atom_add_relaxed(p.ctick, 1);
      if (pf) pf[7] = gtimer();
      const int target = GZ * (tk / G + 1);
      while (ld_acquire(p.czero) < target) spin_hint();
      if (pf) pf[1] = gtimer();
    }
    syncwarp();
  } else {
    if (t == 0) {
      const uint8_t* src = p.w + (size_t)c * WB;
      tma_prefetch_desc(&p.tx);
      for (int i = 0; i < NW; ++i) mbar_arrive_expect_tx(&bar[i], (uint32_t)(C::WCH + C::BPW * C::BOXB));
      const int nw0 = p.mode == 1 ? 1 : NW;
      for (int i = 0; i < nw0; ++i) bulk_g2s(sm + i * C::WCH, src + i * C::WCH, (uint32_t)C::WCH, &bar[i]);
      pdl_wait();
      for (int i = 0; i < NW; ++i) {
        if (i >= nw0) bulk_g2s(sm + i * C::WCH, src + i * C::WCH, (uint32_t)C::WCH, &bar[i]);
#pragma unroll
        for (int b = 0; b < C::BPW; ++b) {
          const int box = i * C::BPW + b;
          tma_load_2d(sm + C::OFF_X + box * C::BOXB, &p.tx, sp * C::KS + 64 * box, 0, &bar[i]);
        }
      }
    }
    pdl_trigger();
    while (!mbar_try_wait(&bar[warp], 0)) spin_hint();
    if (pf && t == 0) pf[2] = gtimer();
    if (pf && t == 32 * (NW - 1)) pf[5] = gtimer();
    const int g = lane >> 2, c4 = lane & 3;
    float acc[EA][NT][4];
#pragma unroll
    for (int a = 0; a < EA; ++a)
#pragma unroll
      for (int j = 0; j < NT; ++j) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
    const uint8_t* wb = sm + lane * 16;
    const uint8_t* xb = sm + C::OFF_X + g * 128 + 4 * c4;
#pragma unroll
    for (int i = 0; i < C::KPW; ++i) {
      const int ks = warp * C::KPW + i;
      const uint8_t* xr = xb + (ks >> 2) * C::BOXB;
      const int ch = (ks & 3) * 2;
      uint32_t b[NT][2];
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        b[j][0] = *(const uint32_t*)(xr + j * 1024 + ((ch ^ g) << 4));
        b[j][1] = *(const uint32_t*)(xr + j * 1024 + (((ch + 1) ^ g) << 4));
      }
#pragma unroll
      for (int a = 0; a < EA; ++a) {
        const uint4 aq = lds128(wb + (ks * EA + a) * 512);
        const uint32_t af[4] = {aq.x, aq.y, aq.z, aq.w};
#pragma unroll
        for (int j = 0; j < NT; ++j) mma16816(acc[a][j], af, b[j]);
      }
    }
    float* red = (float*)(sm + C::OFF_R);
#pragma unroll
    for (int a = 0; a < EA; ++a)
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        float* r = red + (((warp * EA + a) * NT + j) * 32 + lane) * 4;
        r[0] = acc[a][j][0];
        r[1] = acc[a][j][1];
        r[2] = acc[a][j][2];
        r[3] = acc[a][j][3];
      }
  }
  sync_cta();
  if (pf && t == 0) pf[3] = gtimer();
  if (t < EA * NT * 16) {
    const float* red = (const float*)(sm + C::OFF_R);
    const int h = t & 1, q2 = (t >> 1) & 1, cc = (t >> 2) & 3, j = (t >> 4) % NT, a = (t >> 4) / NT;
    const int tok = 8 * j + 2 * cc + q2;
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < NW; ++w)
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float* r = red + (((w * EA + a) * NT + j) * 32 + 4 * (4 * h + u) + cc) * 4;
        s[u] += r[q2] + r[2 + q2];
      }
    if (tok < m) red4(p.out + (size_t)tok * 256 + 8 * (EA * grp + a) + 4 * h, s[0], s[1], s[2], s[3]);
  }
  if (pf && t == 0) pf[4] = gtimer();
}

}  // namespace rg

template <int EA, int NT>
__global__ void __launch_bounds__(rg::NTHR3, 1) rg4_kernel(const __grid_constant__ rg::Params4 p) {
  rg::rg4_body<EA, NT>(p);
}
template <int EA, int NT>
static int64_t rg4_launch(const rg::Params4& p, cudaStream_t st) {
  const void* fn = (const void*)&rg4_kernel<EA, NT>;
  // one CTA per SM, so the GZ zero CTAs land on the SMs the compute CTAs leave free
  const int smem = rg::Cfg2<EA, NT>::SMEM > 120 * 1024 ? rg::Cfg2<EA, NT>::SMEM : 120 * 1024;
  const int grid = rg::G + rg::GZ;
  static int attr = 0;   // 1 ready, -1 refused (all CTAs must be resident at once: the compute CTAs wait)
  if (attr == 0) {
    attr = -1;
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess) {
      int nb = 0, dev = 0, nsm = 0;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, rg::NTHR3, smem) == cudaSuccess &&
          cudaGetDevice(&dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && nb * nsm >= grid)
        attr = 1;
    }
  }
  if (attr < 0) return -2;
  cudaLaunchConfig_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(rg::NTHR3, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, rg4_kernel<EA, NT>, p) == cudaSuccess ? 0 : -6;
}
// router logits for 1 .. 32 tokens: out[m][256] fp32 = x[m][8192] . (hi + lo)^T, w = rg_pack(hi, lo, ea)
int64_t rg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor gbar, int64_t ea, int64_t ver,
               int64_t mode, int64_t bmode) {
  const int64_t m = x.size(0);
  if (m < 1 || m > 32 || x.size(1) != 8192 || x.stride(1) != 1 || x.stride(0) % 8 || ((uintptr_t)x.data_ptr() & 15) ||
      x.scalar_type() != at::kBFloat16)
    return -3;
  if (out.size(0) != m || out.size(1) != 256 || !out.is_contiguous() || out.scalar_type() != at::kFloat ||
      !w.is_contiguous() || w.numel() * w.element_size() != (int64_t)rg::G * rg::WB || gbar.scalar_type() != at::kInt)
    return -4;
  const int nt = m <= 8 ? 1 : m <= 16 ? 2 : 4;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (ver == 1) {
    rg::Params p;
    memset((void*)&p, 0, sizeof(p));
    p.w = (const uint8_t*)w.data_ptr();
    p.x = (const uint16_t*)x.data_ptr();
    p.out = (float*)out.data_ptr();
    p.gbar = (int*)gbar.data_ptr();
    p.prof = nullptr;
    p.m = (int)m;
    p.xs = (int)x.stride(0);
    switch ((int)(ea * 10 + nt)) {
      case 11: return rg_launch<1, 1, false>(&p, st);
      case 12: return rg_launch<1, 2, false>(&p, st);
      case 14: return rg_launch<1, 4, false>(&p, st);
      case 21: return rg_launch<2, 1, false>(&p, st);
      case 22: return rg_launch<2, 2, false>(&p, st);
      case 24: return rg_launch<2, 4, false>(&p, st);
      case 41: return rg_launch<4, 1, false>(&p, st);
      case 42: return rg_launch<4, 2, false>(&p, st);
      case 44: return rg_launch<4, 4, false>(&p, st);
      default: return -9;
    }
  }
  rg::Params2 p2;
  memset((void*)&p2, 0, sizeof(p2));
  if (!g_rtw_encode) {
    cudaDriverEntryPointQueryResult q;
    void* fn = nullptr;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess || !fn) return -7;
    g_rtw_encode = (rtw_encode_fn)fn;
  }
  cuuint64_t dims[2] = {8192, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)x.stride(0) * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)(8 * nt)};
  cuuint32_t es[2] = {1, 1};
  if (g_rtw_encode(&p2.tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return -8;
  p2.w = (const uint8_t*)w.data_ptr();
  p2.out = (float*)out.data_ptr();
  p2.gbar = (int*)gbar.data_ptr();
  p2.prof = nullptr;
  p2.m = (int)m;
  p2.mode = (int)mode;
  if (ver == 4) {
    if (gbar.numel() < 4) return -4;
    rg::Params4 p4;
    memset((void*)&p4, 0, sizeof(p4));
    p4.tx = p2.tx;
    p4.w = p2.w;
    p4.out = p2.out;
    p4.ctick = p2.gbar + 2;
    p4.czero = p2.gbar + 3;
    p4.prof = nullptr;
    p4.m = p2.m;
    p4.mode = p2.mode;
    switch ((int)(ea * 10 + nt)) {
      case 11: return rg4_launch<1, 1>(p4, st);
      case 12: return rg4_launch<1, 2>(p4, st);
      case 14: return rg4_launch<1, 4>(p4, st);
      case 21: return rg4_launch<2, 1>(p4, st);
      case 22: return rg4_launch<2, 2>(p4, st);
      case 24: return rg4_launch<2, 4>(p4, st);
      case 41: return rg4_launch<4, 1>(p4, st);
      case 42: return rg4_launch<4, 2>(p4, st);
      case 44: return rg4_launch<4, 4>(p4, st);
      default: return -9;
    }
  }
  switch ((int)(ea * 10 + nt)) {
      case 11: return rg_launch<1, 1, true>(&p2, st);
      case 12: return rg_launch<1, 2, true>(&p2, st);
      case 14: return rg_launch<1, 4, true>(&p2, st);
      case 21: return rg_launch<2, 1, true>(&p2, st);
      case 22: return rg_launch<2, 2, true>(&p2, st);
      case 24: return rg_launch<2, 4, true>(&p2, st);
      case 41: return rg_launch<4, 1, true>(&p2, st);
      case 42: return rg_launch<4, 2, true>(&p2, st);
      case 44: return rg_launch<4, 4, true>(&p2, st);
    default: return -9;
  }
}

// gx: BF16 GEMV-like GEMM for 1 .. 32 tokens whose per-CTA weight slice fits in shared memory at once (o: 64 rows
// x 1024 K = 128 KB, the unpooler's first 1024 rows: 8 rows x 4096 K = 64 KB): out[m][N] (bf16) = x[m][K] W[N][K]^T.
// No split-K: CTA b owns rows [R b, R b + R) over the whole K, so there is no partial-sum traffic, no counter and
// no grid barrier. Every CTA issues ALL its loads at once: x (TMA boxes 64 columns x 8 NT rows, 128-byte swizzle,
// rows past m read as zeros; one mbarrier per K part) and its weight slice (one bulk copy and one mbarrier per
// warp), so a warp starts as soon as its own chunk is in.
// Weights packed (lossless) per CTA in mma.sync A-fragment order: [K part][m-tile][k-step][lane][16 B] (R >= 16)
// or [K part][k-step][lane][8 B] (R = 8: rows 8..15 of the A tile are zero registers).
// 8 warps = MT m-tiles x KP K parts (MT = R / 16, KP = 8 / MT). Partials over the K parts in shared memory, then
// coalesced bf16x2 stores (a warp writes 64 consecutive outputs of one token).
// mode 0: weights first (before griddepcontrol.wait), then x; mode 1: x first, then the weights; mode 2: weights
// first, then x as one bulk copy per token row into rows padded by 16 bytes (m bulk copies instead of K / 64 TMA
// boxes; rows past m read as zeros by predication).
// Needs moe_plat.cuh + tmap_t / tma_load_2d (wgr_gpu.cuh), or emu_rt.h.
namespace moe {}
namespace gx {
using namespace moe;

constexpr int NW = 8, NTHR = NW * 32;

template <int R, int NT>
struct Cfg {
  static constexpr int MT = R >= 16 ? R / 16 : 1;    // m-tiles
  static constexpr int KP = NW / MT;                 // K parts
  static constexpr int LB = R >= 16 ? 16 : 8;        // packed bytes per lane and k-step
  static constexpr int BOXB = NT * 8 * 128;          // bytes per x box (64 columns)
  static constexpr int OFF_W = 0;
  static constexpr int RB = NW * NT * 32 * 16;       // [warp][j][lane][4] fp32 partials
  static_assert(R == 8 || R == 16 || R == 32 || R == 64, "rows per CTA");
};

struct alignas(64) Params {
  tmap_t tx;                  // x [m][K] bf16, box 64 x 8 NT, 128-byte swizzle
  const uint8_t* w;           // packed weights [N / R][R K 2 bytes]
  const uint16_t* x;          // [m][xs] bf16 (mode 2)
  uint16_t* out;              // [m][os] bf16
  unsigned long long* prof;   // [grid][8] or null: start, x of part 0, w of warp 0, w of warp 7, partials, end
  int m, K, os, mode, xs;
};

// shared memory layout for a K: W [R K 2] | x: [K / 64 boxes][BOXB] or [8 NT rows][2 K + 16] (1024-aligned) |
// partials | bars
template <int R, int NT>
DEVFN int gx_off_x(int K) { return (R * K * 2 + 1023) & ~1023; }
template <int R, int NT>
DEVFN int gx_xr(int K) {
  const int a = (K / 64) * (NT * 8 * 128), b = NT * 8 * (2 * K + 16);
  return ((a > b ? a : b) + 1023) & ~1023;
}
template <int R, int NT>
inline int gx_smem(int K) {   // host side
  using C = Cfg<R, NT>;
  const int ox = (R * K * 2 + 1023) & ~1023;
  const int a = (K / 64) * C::BOXB, b = NT * 8 * (2 * K + 16);
  const int xr = ((a > b ? a : b) + 1023) & ~1023;
  return ox + xr + C::RB + (NW + C::KP) * 8 + 1024;
}

template <int R, int NT>
DEVFN void gx_body(const Params& p) {
  using C = Cfg<R, NT>;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);
  const int K = p.K, m = p.m;
  const int OFF_X = gx_off_x<R, NT>(K);
  const int OFF_R = OFF_X + gx_xr<R, NT>(K);
  const int XS = 2 * K + 16;                         // mode 2 row stride
  uint64_t* barw = (uint64_t*)(sm + OFF_R + C::RB);
  uint64_t* barx = barw + NW;
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int c = bid();
  const int KPS = K / 16 / C::KP;                    // k-steps per K part
  const int WCH = KPS * C::LB * 32;                  // weight bytes per warp
  const int BPP = KPS / 4;                           // x boxes per K part
  unsigned long long* pf = p.prof ? p.prof + 8 * c : nullptr;
  if (pf && t == 0) pf[0] = gtimer();
  if (t == 0) {
    for (int i = 0; i < NW; ++i) mbar_init(&barw[i], 1);
    for (int i = 0; i < C::KP; ++i) mbar_init(&barx[i], 1);
    fence_mbar_init();
  }
  sync_cta();
  if (t == 0) {
    const uint8_t* src = p.w + (size_t)c * R * K * 2;
    tma_prefetch_desc(&p.tx);
    for (int i = 0; i < NW; ++i) mbar_arrive_expect_tx(&barw[i], (uint32_t)WCH);
    if (p.mode == 2) {
      // one barrier for all x rows (barx[0]); the other K parts' barriers complete with no bytes
      mbar_arrive_expect_tx(&barx[0], (uint32_t)(m * K * 2));
      for (int i = 1; i < C::KP; ++i) mbar_arrive(&barx[i]);
    } else {
      for (int i = 0; i < C::KP; ++i) mbar_arrive_expect_tx(&barx[i], (uint32_t)(BPP * C::BOXB));
    }
    if (p.mode != 1)
      for (int i = 0; i < NW; ++i) bulk_g2s(sm + i * WCH, src + (size_t)i * WCH, (uint32_t)WCH, &barw[i]);
    pdl_wait();
    if (p.mode == 2) {
      for (int r = 0; r < m; ++r) bulk_g2s(sm + OFF_X + r * XS, p.x + (size_t)r * p.xs, (uint32_t)(K * 2), &barx[0]);
    } else {
      for (int kp = 0; kp < C::KP; ++kp)
        for (int b = 0; b < BPP; ++b) {
          const int box = kp * BPP + b;
          tma_load_2d(sm + OFF_X + box * C::BOXB, &p.tx, 64 * box, 0, &barx[kp]);
        }
    }
    if (p.mode == 1)
      for (int i = 0; i < NW; ++i) bulk_g2s(sm + i * WCH, src + (size_t)i * WCH, (uint32_t)WCH, &barw[i]);
  }
  pdl_trigger();
  // warp = kp * MT + mt: the weight chunk of warp w is [kp][mt] in the packing = chunk w
  const int mt = warp % C::MT, kp = warp / C::MT;
  while (!mbar_try_wait(&barx[p.mode == 2 ? 0 : kp], 0)) spin_hint();
  if (pf && t == 0) pf[1] = gtimer();
  while (!mbar_try_wait(&barw[warp], 0)) spin_hint();
  if (pf && t == 0) pf[2] = gtimer();
  if (pf && t == 32 * (NW - 1)) pf[3] = gtimer();
  const int g = lane >> 2, c4 = lane & 3;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const uint8_t* wb = sm + warp * WCH + lane * C::LB;
  const uint8_t* xb = sm + OFF_X + g * 128 + 4 * c4;
  const bool rows = p.mode == 2;
  const uint8_t* xq = sm + OFF_X + g * XS + 4 * c4;   // mode 2: token g of n-tile 0
#pragma unroll 4
  for (int i = 0; i < KPS; ++i) {
    const int ks = kp * KPS + i;
    const uint8_t* xr = xb + (ks >> 2) * C::BOXB;
    const int ch = (ks & 3) * 2;
    uint32_t af[4];
    if constexpr (R >= 16) {
      const uint4 aq = lds128(wb + i * 512);
      af[0] = aq.x;
      af[1] = aq.y;
      af[2] = aq.z;
      af[3] = aq.w;
    } else {
      const uint2 aq = *(const uint2*)(wb + i * 256);
      af[0] = aq.x;
      af[1] = 0u;
      af[2] = aq.y;
      af[3] = 0u;
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      uint32_t b[2];
      if (rows) {
        b[0] = b[1] = 0u;
        if (8 * j + g < m) {
          b[0] = *(const uint32_t*)(xq + (8 * j) * XS + ks * 32);
          b[1] = *(const uint32_t*)(xq + (8 * j) * XS + ks * 32 + 16);
        }
      } else {
        b[0] = *(const uint32_t*)(xr + j * 1024 + ((ch ^ g) << 4));
        b[1] = *(const uint32_t*)(xr + j * 1024 + (((ch + 1) ^ g) << 4));
      }
      mma16816(acc[j], af, b);
    }
  }
  float* red = (float*)(sm + OFF_R);
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    float* r = red + ((warp * NT + j) * 32 + lane) * 4;
    r[0] = acc[j][0];
    r[1] = acc[j][1];
    r[2] = acc[j][2];
    r[3] = acc[j][3];
  }
  sync_cta();
  if (pf && t == 0) pf[4] = gtimer();
  // outputs: (token, row pair); row = 16 mt + 8 hh + g sits in warp (kp, mt), lane 4 g + c4 (c4 = (tok & 7) >> 1),
  // element hh * 2 + (tok & 1) of n-tile tok >> 3
  const int npair = R / 2;
  for (int u = t; u < m * npair; u += NTHR) {
    const int tok = u / npair, r2 = u - tok * npair;
    float v[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int row = 2 * r2 + e;
      const int rm = row >> 4, hh = (row >> 3) & 1, gg = row & 7;
      const int j = tok >> 3, cc = (tok & 7) >> 1, q = hh * 2 + (tok & 1);
      float s = 0.f;
#pragma unroll
      for (int k2 = 0; k2 < C::KP; ++k2) s += red[(((k2 * C::MT + rm) * NT + j) * 32 + 4 * gg + cc) * 4 + q];
      v[e] = s;
    }
    const uint32_t pk = (uint32_t)f2bf(v[0]) | ((uint32_t)f2bf(v[1]) << 16);
    *(uint32_t*)(p.out + (size_t)tok * p.os + (size_t)c * R + 2 * r2) = pk;
  }
  if (pf && t == 0) pf[5] = gtimer();
}

}  // namespace gx

template <int R, int NT>
__global__ void __launch_bounds__(gx::NTHR, 1) gx_kernel(const __grid_constant__ gx::Params p) {
  gx::gx_body<R, NT>(p);
}
template <int R, int NT>
static int64_t gx_launch(const gx::Params& p, int grid, cudaStream_t st) {
  const void* fn = (const void*)&gx_kernel<R, NT>;
  const int smem = gx::gx_smem<R, NT>(p.K);
  if (smem > 227 * 1024) return -5;
  static int attr_smem = 0;
  if (smem > attr_smem) {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -2;
    attr_smem = smem;
  }
  cudaLaunchConfig_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(gx::NTHR, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, gx_kernel<R, NT>, p) == cudaSuccess ? 0 : -6;
}
// out[m][N] bf16 = x[m][K] . W[N][K]^T for m <= 32, w = gx_pack(W, R) (CTA = R rows over the whole K)
int64_t gx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t R, int64_t mode) {
  const int64_t m = x.size(0), K = x.size(1), N = out.size(1);
  if (m < 1 || m > 32 || x.stride(1) != 1 || x.stride(0) % 8 || ((uintptr_t)x.data_ptr() & 15) || K % 512 ||
      x.scalar_type() != at::kBFloat16)
    return -3;
  if (mode == 2 && (m > 8 || K > 4096)) return -3;   // the padded token rows must fit
  if (out.size(0) != m || !out.is_contiguous() || out.scalar_type() != at::kBFloat16 || N % R || !w.is_contiguous() ||
      w.numel() * w.element_size() != N * K * 2)
    return -4;
  const int nt = m <= 8 ? 1 : m <= 16 ? 2 : 4;
  gx::Params p;
  memset((void*)&p, 0, sizeof(p));
  if (!g_rtw_encode) {
    cudaDriverEntryPointQueryResult q;
    void* fn = nullptr;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess || !fn) return -7;
    g_rtw_encode = (rtw_encode_fn)fn;
  }
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)x.stride(0) * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)(8 * nt)};
  cuuint32_t es[2] = {1, 1};
  if (g_rtw_encode(&p.tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return -8;
  p.w = (const uint8_t*)w.data_ptr();
  p.x = (const uint16_t*)x.data_ptr();
  p.xs = (int)x.stride(0);
  p.out = (uint16_t*)out.data_ptr();
  p.prof = nullptr;
  p.m = (int)m;
  p.K = (int)K;
  p.os = (int)N;
  p.mode = (int)mode;
  const int grid = (int)(N / R);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch ((int)(R * 10 + nt)) {
    case 81: return gx_launch<8, 1>(p, grid, st);
    case 82: return gx_launch<8, 2>(p, grid, st);
    case 84: return gx_launch<8, 4>(p, grid, st);
    case 161: return gx_launch<16, 1>(p, grid, st);
    case 162: return gx_launch<16, 2>(p, grid, st);
    case 164: return gx_launch<16, 4>(p, grid, st);
    case 641: return gx_launch<64, 1>(p, grid, st);
    case 642: return gx_launch<64, 2>(p, grid, st);
    case 644: return gx_launch<64, 4>(p, grid, st);
    default: return -9;
  }
}

// rq: router GEMM for 65 .. 256 tokens with the FP32 router weights as a BF16 hi + lo pair (FP32 accumulation):
// out[m][256] (FP32) = x[m][8192] (bf16) . (hi + lo)[256][8192]^T, sm_90a wgmma, on ALL SMs (rtz used 64 CTAs).
// Compute CTAs = TT token tiles (128 tokens) x 4 expert groups (64 experts) x S K splits, in clusters of 2 along
// K: rank 1 hands its partial tile to rank 0 over DSMEM, rank 0 adds the pair's sum into out with
// red.global.add.v2.f32. out is zeroed by GZ zero CTAs (the FIRST blocks, so they run before the compute CTAs
// take the SMs): zero stores + fence (quick: no loads in flight on their SMs) + a count; a rank-0 CTA takes a
// ticket (relaxed atomic: launch index = ticket / NC0) and waits for the zero count before its atomics. No fence
// in the compute CTAs (RGLAB: a fence with TMA loads in flight waits ~2.3 us for them).
// CTA = 2 consumer warpgroups (64 tokens each, wgmma m64n64k16: A = x [64][64 K] SW128, B = hi / lo [64][64 K]
// SW128, both into one accumulator) + 1 producer warp (TMA ring of NS stages of 64 K).
// Needs moe_plat.cuh + att_plat.cuh (clusters, DSMEM) + wgr_gpu.cuh (wgmma, tensor maps), or emu_rt.h.
namespace moe {}
namespace rq {
using namespace moe;

constexpr int NEXP = 256, KTOT = 8192;
constexpr int NE = 64, TM = 128, NS = 4;
constexpr int NCW = 8;                  // consumer warps (2 warpgroups)
constexpr int NTHR = (NCW + 1) * 32;
constexpr int WB = NE * 128;            // hi (or lo) bytes per stage
constexpr int XB = TM * 128;            // x bytes per stage
constexpr int STB = 2 * WB + XB;        // 32 KB
constexpr int OFF_BAR = NS * STB;
constexpr int SMEM = OFF_BAR + 2 * NS * 8 + 1024;   // + room to align the base to 1024
constexpr int NA = NE / 2;              // accumulators per consumer thread
static_assert(NCW * 32 * NA * 4 <= NS * STB, "the partial tile fits over the ring");

struct alignas(64) Params {
  tmap_t thi, tlo;      // [256][8192] bf16, box 64 x 64, 128-byte swizzle
  tmap_t tx;            // [m][8192] bf16, box 64 x 128, 128-byte swizzle (rows >= m: zeros)
  float* out;           // [m][256] fp32
  int* ctick;           // tickets of the rank-0 CTAs (+ NC / 2 per launch)
  int* czero;           // zero CTAs done (+ GZ per launch)
  unsigned long long* prof;   // [grid][8] or null: start, first data, loop end, zero wait done, end
  int m, S, NC, GZ;     // K splits (even), compute CTAs (TT * 4 * S), zero CTAs (even)
};

DEVFN void rq_body(const Params& p) {
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);
  uint64_t* full = (uint64_t*)(sm + OFF_BAR);
  uint64_t* empty = full + NS;
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int m = p.m;
  if (bid() < p.GZ) {
    // ---- zero CTA (blocks 0 .. GZ - 1): its SM has no loads in flight, so the fence is quick
    pdl_wait();
    const int total = m * (NEXP / 4), per = (total + p.GZ - 1) / p.GZ;   // float4 units
    const int z0 = bid() * per, z1 = (bid() + 1) * per < total ? (bid() + 1) * per : total;
    for (int i = z0 + t; i < z1; i += NTHR) {
#ifdef MOE_EMU
      float* q = p.out + 4 * (size_t)i;
      q[0] = q[1] = q[2] = q[3] = 0.f;
#else
      *(float4*)(p.out + 4 * (size_t)i) = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
    }
    sync_cta();
    if (t == 0) {
      fence_acq_rel_gpu();
      atom_add_relaxed(p.czero, 1);
    }
    return;
  }
  const int c = bid() - p.GZ;
  const int s = c % p.S, eg = (c / p.S) % (NEXP / NE), tt = c / (p.S * (NEXP / NE));
  const int rank = s & 1;                       // the cluster pairs consecutive K splits (GZ is even)
  const int KC = KTOT / p.S, NCH = KC / 64, k0 = s * KC, e0 = eg * NE, t0 = tt * TM;
  unsigned long long* pf = p.prof ? p.prof + 8 * bid() : nullptr;
  if (pf && t == 0) pf[0] = gtimer();
  if (t == 0) {
    for (int i = 0; i < NS; ++i) {
      mbar_init(&full[i], 1);
      mbar_init(&empty[i], NCW);
    }
    fence_mbar_init();
  }
  sync_cta();
  float acc[NA];
  int tk = 0;
  if (warp == NCW) {
    // ---- producer: weights first (constants), the tokens after the previous kernel
    if (lane == 0) {
      tma_prefetch_desc(&p.thi);
      tma_prefetch_desc(&p.tlo);
      tma_prefetch_desc(&p.tx);
      for (int ch = 0; ch < NCH; ++ch) {
        const int slot = ch % NS;
        if (ch >= NS) while (!mbar_try_wait(&empty[slot], (uint32_t)((ch / NS - 1) & 1))) spin_hint();
        uint8_t* st = sm + slot * STB;
        mbar_arrive_expect_tx(&full[slot], (uint32_t)STB);
        tma_load_2d(st, &p.thi, k0 + 64 * ch, e0, &full[slot]);
        tma_load_2d(st + WB, &p.tlo, k0 + 64 * ch, e0, &full[slot]);
        if (ch == 0) pdl_wait();   // the tokens come from the previous kernel
        tma_load_2d(st + 2 * WB, &p.tx, k0 + 64 * ch, t0, &full[slot]);
      }
    }
    pdl_trigger();
  } else {
    // ---- consumer warpgroups: wg takes tokens t0 + 64 wg .. + 63
    const int wg = warp >> 2;
    if (rank == 0 && t == 0) tk = atom_add_relaxed(p.ctick, 1);   // the ticket, early (its latency hides)
#pragma unroll
    for (int j = 0; j < NA; ++j) acc[j] = 0.f;
    for (int ch = 0; ch < NCH; ++ch) {
      const int slot = ch % NS;
      while (!mbar_try_wait(&full[slot], (uint32_t)((ch / NS) & 1))) spin_hint();
      if (pf && t == 0 && ch == 0) pf[1] = gtimer();
      uint8_t* st = sm + slot * STB;
      wgr_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const unsigned long long bh = wgr_desc_sw128(st + 32 * kk, 1024);
        const unsigned long long bl = wgr_desc_sw128(st + WB + 32 * kk, 1024);
        const unsigned long long ax = wgr_desc_sw128(st + 2 * WB + wg * 8192 + 32 * kk, 1024);
        wgs<NE>(acc, ax, bh);
        wgs<NE>(acc, ax, bl);
      }
      wgr_commit();
      if (ch > 0) {
        wgr_wait<1>();   // stage ch - 1 read: free its slot
        if (lane == 0) mbar_arrive(&empty[(ch - 1) % NS]);
      }
    }
    wgr_wait<0>();
#ifndef MOE_EMU
#pragma unroll
    for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(acc[j])::"memory");
#endif
    if (pf && t == 0) pf[2] = gtimer();
    // every consumer warp's wgmma reads are done before the partial tile overwrites the ring
    bar_named(1, NCW * 32);
    if (rank == 1) {
      float* P = (float*)sm + t * NA;
#pragma unroll
      for (int j = 0; j < NA; j += 4) {
#ifdef MOE_EMU
        P[j] = acc[j];
        P[j + 1] = acc[j + 1];
        P[j + 2] = acc[j + 2];
        P[j + 3] = acc[j + 3];
#else
        *(float4*)(P + j) = make_float4(acc[j], acc[j + 1], acc[j + 2], acc[j + 3]);
#endif
      }
    }
  }
  // ---- the pair's K reduction: rank 1's partial tile -> rank 0, which adds into out
  syncwarp();
  cluster_sync();
  if (rank == 0 && warp < NCW) {
    const dsaddr base = ds_map((float*)sm + t * NA, 1);
#pragma unroll
    for (int j = 0; j < NA; j += 4) {
      float4 v;
      ds_ld_f4(ds_off(base, 4 * j), v);
      acc[j] += v.x;
      acc[j + 1] += v.y;
      acc[j + 2] += v.z;
      acc[j + 3] += v.w;
    }
    if (t == 0) {
      const int target = p.GZ * (tk / (p.NC / 2) + 1);
      while (ld_acquire(p.czero) < target) spin_hint();
      if (pf) pf[3] = gtimer();
    }
    bar_named(2, NCW * 32);
    const int wg = warp >> 2, g = lane >> 2, c4 = lane & 3;
#pragma unroll
    for (int j = 0; j < NA; j += 2) {
      const int tok = t0 + 64 * wg + 16 * (warp & 3) + g + 8 * ((j >> 1) & 1);
      const int e = e0 + 8 * (j >> 2) + 2 * c4;
      if (tok < m) red_add_v2_f32(p.out + (size_t)tok * NEXP + e, acc[j], acc[j + 1]);
    }
    if (pf && t == 0) pf[4] = gtimer();
  }
  syncwarp();
  cluster_sync();   // rank 1 stays until rank 0 has read its shared memory
}

}  // namespace rq

__global__ void __launch_bounds__(rq::NTHR, 1) rq_kernel(const __grid_constant__ rq::Params p) { rq::rq_body(p); }
// router logits for 65 .. 256 tokens: out[m][256] fp32 = x . (hi + lo)^T; cnt: this plan's [ticket, zero] counters
int64_t rq_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t S,
               int64_t GZ) {
  const int64_t m = x.size(0);
  if (m < 1 || m > 256 || x.size(1) != 8192 || x.stride(1) != 1 || x.stride(0) % 8 || S < 2 || S % 2 || GZ < 2 ||
      GZ % 2 || 8192 % (64 * S) || x.scalar_type() != at::kBFloat16)
    return -3;
  if (out.size(0) != m || out.size(1) != 256 || !out.is_contiguous() || out.scalar_type() != at::kFloat ||
      cnt.numel() < 2 || cnt.scalar_type() != at::kInt || !hi.is_contiguous() || !lo.is_contiguous())
    return -4;
  static int attr = 0;
  static int ncl = -1;   // clusters of 2 that fit at once
  const void* fn = (const void*)&rq_kernel;
  if (attr == 0)
    attr = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, rq::SMEM) == cudaSuccess ? 1 : -1;
  if (attr < 0) return -2;
  const int TT = (int)((m + rq::TM - 1) / rq::TM);
  rq::Params p;
  memset((void*)&p, 0, sizeof(p));
  if (!rtw_tmap(&p.thi, hi.data_ptr(), rq::NEXP, rq::NE)) return -7;
  if (!rtw_tmap(&p.tlo, lo.data_ptr(), rq::NEXP, rq::NE)) return -7;
  if (!wg5_tmap(&p.tx, x.data_ptr(), 8192, (uint64_t)m, (uint64_t)x.stride(0) * 2, (uint32_t)rq::TM)) return -7;
  p.out = (float*)out.data_ptr();
  p.ctick = (int*)cnt.data_ptr();
  p.czero = (int*)cnt.data_ptr() + 1;
  p.prof = nullptr;
  p.m = (int)m;
  p.S = (int)S;
  p.NC = TT * (rq::NEXP / rq::NE) * (int)S;
  p.GZ = (int)GZ;
  const int grid = p.NC + p.GZ;
  cudaLaunchConfig_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  at[1].id = cudaLaunchAttributeClusterDimension;
  at[1].val.clusterDim.x = 2;
  at[1].val.clusterDim.y = 1;
  at[1].val.clusterDim.z = 1;
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(rq::NTHR, 1, 1);
  cfg.dynamicSmemBytes = rq::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = at;
  cfg.numAttrs = 2;
  if (ncl < 0 && cudaOccupancyMaxActiveClusters(&ncl, fn, &cfg) != cudaSuccess) ncl = 0;
  if (ncl * 2 < grid) return -100 - ncl;   // a second wave would double the time
  return cudaLaunchKernelEx(&cfg, rq_kernel, p) == cudaSuccess ? 0 : -6;
}

// sk6 = sk3 with ONE consumer warpgroup issuing wgmma m64nTPk16 (SS: the weight stage as SW128 boxes, packed like wg4_pack(W, 64)). sk3: skinny BF16 GEMM for the decode layer's dense projections at up to 64 tokens (sm_90, mma.sync), v3 of sk:
// out[T][N] = x[T][K] W[N][K]^T, x read K-periodically with period xk (the router's [W_hi | W_lo] has K = 2 xk).
//
// Weights repacked once (lossless) in mma.sync A-fragment order per 64-row tile and 256-K chunk:
// [N / 64][K / 256][4 m-tiles][16 k-steps][32 lanes][8 bf16]: 32 KB per stage, one bulk copy.
// x stage = 4 TMA boxes [TP rows][64 K] (128-byte swizzle, rows past T zero).
// CTA = 4 consumer warps (warp m: m-tile m of the tile, all tokens) + producer warp + epilogue warp.
// Two work splits (template CL):
//  CL = 0, stream-K: the (tile, chunk) stages, tile-major, cut into equal contiguous ranges, one per CTA. A piece
//    covering the whole K stores its outputs; otherwise its FP32 partials go into ws [N][TP] (red.add.v2) and the
//    epilogue warp counts the piece's chunks in cnt[tile] and, when the count completes, converts the tile.
//    With grid = N / 64 every piece is a whole tile: no partial sums at all.
//  CL >= 2, clusters: grid = (N / 64) CL, cluster c = tile c, rank r takes chunks [r nkc / CL, (r + 1) nkc / CL).
//    The ranks put their partial sums in their own shared memory; rank 0 adds them over DSMEM and stores.
//  red = 1 (stream-K, fp32 outputs zeroed by an earlier kernel): partial pieces red.add straight into the outputs.
// Rows n >= n1 may go to a second fp32 output (outf2). The epilogue warp can zero a buffer for a later kernel (zb).
// Consumers keep NSET independent accumulator sets (k-step chains), summed at the piece end.
// Producer: the first stages go out before the wait for the previous kernel (weights are constants); at most
// `depth` weight stages are in flight beyond the newest one that arrived (the first arrives sooner).
// Needs the platform layer of moe_plat.cuh + att_plat.cuh (clusters) plus tma_load_2d, or emu_rt.h.

namespace moe {}
namespace sk6 {
using namespace moe;

constexpr int TM = 64;              // rows per tile
constexpr int KC = 256;             // K per stage
constexpr int WST = TM * KC * 2;    // weight bytes per stage
constexpr int NCW = 4;
constexpr int NTHR = (NCW + 2) * 32;
constexpr int PMAX = 16;            // partial pieces per CTA at most (the host checks)
constexpr int SMEM_MAX = 227 * 1024;

template <int NT>
struct Cfg {
  static constexpr int TP = NT * 8;             // padded tokens
  static constexpr int XB = TP * 128;           // bytes of one x box (64 K)
  static constexpr int XST = 4 * XB;            // x bytes per stage
  static constexpr int NS0 = (SMEM_MAX - 2048) / (WST + XST);
  static constexpr int NS = NS0 > 6 ? 6 : NS0;
  static constexpr int NSET = NT <= 4 ? 4 : 2;  // independent accumulator sets
  static constexpr int OFF_W = 0;
  static constexpr int OFF_X = NS * WST;        // 1024-aligned
  static constexpr int OFF_BAR = OFF_X + NS * XST;
  static constexpr int NBAR = 4 * NS + PMAX;
  static constexpr int SMEM = OFF_BAR + NBAR * 8 + 1024;   // + room to align the base to 1024 bytes
  static_assert(NS >= 3, "ring");
  static_assert(NCW * 32 * NT * 4 * 4 <= WST, "cluster partial sums fit one weight slot");
};

struct Params {
  tmap_t tmx;          // x [T][xk] bf16 (row stride in bytes), box 64 x TP, 128-byte swizzle
  const uint8_t* w;    // packed weights
  uint16_t* out;       // [T][os] bf16 (used when outf == nullptr)
  float* outf;         // [T][os] fp32 output instead, or nullptr
  float* ws;           // [N][TP] fp32 partial sums (stream-K): zero on entry and exit
  int* cnt;            // [N / 64] counted chunks (stream-K): zero on entry and exit
  unsigned long long* prof;   // [grid][8] time stamps, or nullptr
  int T, N, K, xk, os;
  int depth;           // weight stages in flight beyond the newest arrived one (>= NS: no limit)
  float* outf2;        // rows n >= n1 go to outf2 [T][os2] (fp32), or nullptr
  int n1, os2;
  int red;             // 1: the fp32 outputs are zero on entry and partial pieces red.add into them (no ws, no counts)
  float* zb;           // zb[0, zn) set to zero by this kernel (a later kernel's red outputs), or nullptr
  int zn;
  int lmode;           // lab: bit 0 no MMA, bit 1 no x loads
};

DEVFN float* sk_outf(const Params& p, int t, int n) {
  return p.outf2 && n >= p.n1 ? p.outf2 + (size_t)t * p.os2 + (n - p.n1) : p.outf + (size_t)t * p.os + n;
}
DEVFN void sk_out(const Params& p, int t, int n, float v) {
  if (p.outf) *sk_outf(p, t, n) = v;
  else p.out[(size_t)t * p.os + n] = f2bf(v);
}

// the pieces of [s0, s1): calls f(tile, kfirst, klast, first stage) in order
template <typename F>
DEVFN void for_pieces(int s0, int s1, int nkc, F&& f) {
  for (int s = s0; s < s1;) {
    const int tile = s / nkc, kfirst = s - tile * nkc;
    const int klast = dmin(nkc - 1, kfirst + (s1 - 1 - s));
    f(tile, kfirst, klast, s);
    s += klast - kfirst + 1;
  }
}

template <int NT, int CL>
DEVFN void sk_body(const Params& p) {
  using C = Cfg<NT>;
  constexpr int NSET = C::NSET;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);   // 1024-byte aligned (swizzle atoms)
  uint64_t* bars = (uint64_t*)(sm + C::OFF_BAR);
  uint64_t* fullW = bars;
  uint64_t* emptyW = bars + C::NS;
  uint64_t* fullX = bars + 2 * C::NS;
  uint64_t* emptyX = bars + 3 * C::NS;
  uint64_t* pbar = bars + 4 * C::NS;   // one per partial piece (stream-K): the consumers' partial sums are out
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int nkc = p.K / KC, ntile = p.N / TM;
  int s0, s1;
  if constexpr (CL >= 2) {
    const int tile = bid() / CL, r = bid() - tile * CL;
    s0 = tile * nkc + r * nkc / CL;
    s1 = tile * nkc + (r + 1) * nkc / CL;
  } else {
    const long long S = (long long)ntile * nkc;
    s0 = (int)(S * bid() / nbid());
    s1 = (int)(S * (bid() + 1) / nbid());
  }
  if (t == 0) {
    for (int i = 0; i < C::NS; ++i) {
      mbar_init(&fullW[i], 1);
      mbar_init(&emptyW[i], NCW);
      mbar_init(&fullX[i], 1);
      mbar_init(&emptyX[i], NCW);
    }
    for (int i = 0; i < PMAX; ++i) mbar_init(&pbar[i], NCW * 32);
    fence_mbar_init();
  }
  sync_cta();
  pdl_trigger();
  if (p.prof && t == 0) p.prof[bid() * 8 + 0] = gtimer();

  if (warp == NCW) {
    // ---------------------------------------------------------------- producer
    if (lane == 0) {
      tma_prefetch_desc(&p.tmx);
      const int D = p.depth < 1 ? 1 : (p.depth > C::NS ? C::NS : p.depth);
      auto issue_w = [&](int s, int slot) {
        mbar_arrive_expect_tx(&fullW[slot], (uint32_t)WST);
        bulk_g2s(sm + C::OFF_W + (size_t)slot * WST, p.w + (size_t)s * WST, (uint32_t)WST, &fullW[slot]);
      };
      // weights are constants: the first stages go out before the wait for the previous kernel
      for (int s = s0; s < s1 && s < s0 + D; ++s) issue_w(s, s - s0);
      pdl_wait();
      for (int s = s0; s < s1; ++s) {
        const int k = s - s0, slot = k % C::NS;
        const uint32_t par = ((k / C::NS) & 1) ^ 1u;
        if (!(p.lmode & 2)) {
          while (!mbar_try_wait(&emptyX[slot], par)) spin_hint();
          mbar_arrive_expect_tx(&fullX[slot], (uint32_t)C::XST);
          const int kc = s % nkc;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            tma_load_2d(sm + C::OFF_X + (size_t)slot * C::XST + j * C::XB, &p.tmx, (kc * KC + 64 * j) % p.xk, 0,
                        &fullX[slot]);
        }
        if (k >= D) {
          if (k >= C::NS)
            while (!mbar_try_wait(&emptyW[slot], par)) spin_hint();
          if (D < C::NS) {
            const int kd = k - D;   // the newest stage that must have arrived
            while (!mbar_try_wait(&fullW[kd % C::NS], (uint32_t)((kd / C::NS) & 1))) spin_hint();
          }
          issue_w(s, slot);
        }
      }
    }
    syncwarp();
    if constexpr (CL >= 2) {
      cluster_sync();
      cluster_sync();
    }
    return;
  }

  if (warp == NCW + 1) {
    // ---------------------------------------------------------------- epilogue warp
    if (p.zb) {
      // this CTA's share of zb: 16-byte stores (zn is a multiple of 4)
      const int per = ((p.zn >> 2) + nbid() - 1) / nbid();
      const int i0 = bid() * per, i1 = dmin(p.zn >> 2, i0 + per);
      uint4 z;
      z.x = z.y = z.z = z.w = 0u;
      for (int i = i0 + lane; i < i1; i += 32) *(uint4*)(p.zb + 4 * (size_t)i) = z;
    }
    if constexpr (CL >= 2) {
      cluster_sync();
      cluster_sync();
      return;
    }
    if (p.red) return;
    int jp = 0;
    for_pieces(s0, s1, nkc, [&](int tile, int kfirst, int klast, int) {
      if (kfirst == 0 && klast == nkc - 1) return;
      while (!mbar_try_wait(&pbar[jp], 0)) spin_hint();
      ++jp;
      int last = 0;
      if (lane == 0) {
        fence_acq_rel_gpu();
        const int old = atom_add_acqrel(p.cnt + tile, klast - kfirst + 1);
        last = old + klast - kfirst + 1 == nkc;
        if (last) fence_acq_rel_gpu();
      }
      last = shfl_idx(last, 0);
      syncwarp();
      if (last) {
        // convert the tile: lane l takes rows l and l + 32 (TP contiguous partial sums each)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int n = tile * TM + r * 32 + lane;
          float* wr = p.ws + (size_t)n * C::TP;
          float v[C::TP];
#pragma unroll
          for (int q = 0; q < C::TP / 4; ++q) {
            const uint4 u = ldcg128(wr + 4 * q);
            v[4 * q] = u2f(u.x);
            v[4 * q + 1] = u2f(u.y);
            v[4 * q + 2] = u2f(u.z);
            v[4 * q + 3] = u2f(u.w);
          }
#pragma unroll
          for (int q = 0; q < C::TP; ++q)
            if (q < p.T) sk_out(p, q, n, v[q]);
          uint4 z;
          z.x = z.y = z.z = z.w = 0u;
#pragma unroll
          for (int q = 0; q < C::TP / 4; ++q) *(uint4*)(wr + 4 * q) = z;
        }
        syncwarp();
        if (lane == 0) p.cnt[tile] = 0;
      }
    });
    if (p.prof && lane == 0) {
      p.prof[bid() * 8 + 3] = gtimer();
      p.prof[bid() * 8 + 4] = (unsigned long long)jp;
      p.prof[bid() * 8 + 5] = (unsigned long long)(s1 - s0);
    }
    return;
  }

  // ------------------------------------------------------------------ consumers: one warpgroup, warp m = rows
  // 16 m .. 16 m + 15 of the tile (wgmma m64nTPk16: A = the weight stage as 4 SW128 boxes [64 rows][64 K],
  // B = the x boxes [TP tokens][64 K]); accumulators acc[j][q] in the mma.sync D layout of n-tile j
  const int m = warp;
  const int g = lane >> 2, c4 = lane & 3;
  float acc[NT][4];
  int jp = 0;
  bool first = true;
  for_pieces(s0, s1, nkc, [&](int tile, int kfirst, int klast, int sbeg) {
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    int s = sbeg;
    for (int kc = kfirst; kc <= klast; ++kc, ++s) {
      const int k = s - s0, slot = k % C::NS;
      const uint32_t par = (k / C::NS) & 1;
      while (!mbar_try_wait(&fullW[slot], par)) spin_hint();
      if (!(p.lmode & 2))
        while (!mbar_try_wait(&fullX[slot], par)) spin_hint();
      if (first) {
        first = false;
        if (p.prof && t == 0) p.prof[bid() * 8 + 1] = gtimer();
      }
      if (p.prof && t == 0 && k == (s1 - s0) / 2) p.prof[bid() * 8 + 6] = gtimer();
      if (p.prof && t == 0 && k == s1 - s0 - 1) p.prof[bid() * 8 + 7] = gtimer();
      const uint8_t* wst = sm + C::OFF_W + (size_t)slot * WST;
      const uint8_t* xst = sm + C::OFF_X + (size_t)slot * C::XST;
      if (!(p.lmode & 1)) {
        wgr_fence();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
          const unsigned long long ad = wgr_desc_sw128(wst + (kk >> 2) * 8192 + 32 * (kk & 3), 1024);
          const unsigned long long bd = wgr_desc_sw128(xst + (kk >> 2) * C::XB + 32 * (kk & 3), 1024);
          wgs<C::TP>(&acc[0][0], ad, bd);
        }
        wgr_commit();
        wgr_wait<0>();
      }
      syncwarp();
      if (lane == 0) {
        mbar_arrive(&emptyW[slot]);
        if (!(p.lmode & 2)) mbar_arrive(&emptyX[slot]);
      }
    }
#ifndef MOE_EMU
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q) asm volatile("" : "+f"(acc[n][q])::"memory");
#endif
    // ---- the piece's outputs: n-tile j rows g, g + 8 of m-tile m; tokens 8 j + 2 c4 (+1)
    const int n0 = tile * TM + m * 16 + g;
    if constexpr (CL >= 2) {
      // own partial sums -> own shared memory (weight slot 0, once every consumer warp is done with the stages),
      // [warp][j][half][lane][2]
      float* buf = (float*)(sm + C::OFF_W);
      bar_named(1, NCW * 32);
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float* b = buf + ((((size_t)m * NT + j) * 2 + h) * 32 + lane) * 2;
          b[0] = acc[j][2 * h];
          b[1] = acc[j][2 * h + 1];
        }
      cluster_sync();
      if (cluster_rank() == 0) {
#pragma unroll 1
        for (int r = 1; r < CL; ++r) {
          const dsaddr base = ds_map(buf, r);
#pragma unroll
          for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              float x0, x1;
              ds_ld_f2(ds_off(base, (int)(((((size_t)m * NT + j) * 2 + h) * 32 + lane) * 8)), x0, x1);
              acc[j][2 * h] += x0;
              acc[j][2 * h + 1] += x1;
            }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int tt = 8 * j + 2 * c4 + q;
            if (tt < p.T) {
              sk_out(p, tt, n0, acc[j][q]);
              sk_out(p, tt, n0 + 8, acc[j][2 + q]);
            }
          }
      }
      cluster_sync();   // rank 0 has read the others' shared memory
    } else if (kfirst == 0 && klast == nkc - 1) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int tt = 8 * j + 2 * c4 + q;
          if (tt < p.T) {
            sk_out(p, tt, n0, acc[j][q]);
            sk_out(p, tt, n0 + 8, acc[j][2 + q]);
          }
        }
    } else if (p.red) {
      // partial sums straight into the zeroed fp32 outputs
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int tt = 8 * j + 2 * c4 + q;
          if (tt < p.T) {
            atom_add_f32(sk_outf(p, tt, n0), acc[j][q]);
            atom_add_f32(sk_outf(p, tt, n0 + 8), acc[j][2 + q]);
          }
        }
    } else {
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const int tt = 8 * j + 2 * c4;
        if (tt < p.T) {
          red_add_v2_f32(p.ws + (size_t)n0 * C::TP + tt, acc[j][0], acc[j][1]);
          red_add_v2_f32(p.ws + (size_t)(n0 + 8) * C::TP + tt, acc[j][2], acc[j][3]);
        }
      }
      mbar_arrive(&pbar[jp]);   // release (CTA): the epilogue warp counts the piece
      ++jp;
    }
  });
  if (p.prof && t == 0) p.prof[bid() * 8 + 2] = gtimer();
}

}  // namespace sk6

template <int NT, int CL>
__global__ void __cluster_dims__(CL > 1 ? CL : 1, 1, 1) __launch_bounds__(sk6::NTHR, 1)
sk6_kernel(const __grid_constant__ sk6::Params p) { sk6::sk_body<NT, CL>(p); }
template <int NT, int CL>
static int sk6_launch(const sk6::Params& p, int grid, cudaStream_t st) {
  static int attr = 0;
  if (attr == 0)
    attr = cudaFuncSetAttribute((const void*)&sk6_kernel<NT, CL>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                sk6::Cfg<NT>::SMEM) == cudaSuccess ? 1 : -1;
  if (attr < 0) return -2;
  sk6_kernel<NT, CL><<<grid, sk6::NTHR, sk6::Cfg<NT>::SMEM, st>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : -6;
}
template <int NT>
static int sk6_launch_cl(const sk6::Params& p, int grid, int cl, cudaStream_t st) {
  switch (cl) {
    case 0: return sk6_launch<NT, 0>(p, grid, st);
    case 2: return sk6_launch<NT, 2>(p, grid, st);
    case 3: return sk6_launch<NT, 3>(p, grid, st);
    case 4: return sk6_launch<NT, 4>(p, grid, st);
    case 8: return sk6_launch<NT, 8>(p, grid, st);
    default: return -6;
  }
}
// w = wg4_pack(W, 64): [N / 64][K / 64][64][64] SW128 smem images (one 256-K stage = 4 consecutive blocks)
int64_t sk6_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                int64_t T, int64_t N, int64_t K, int64_t xk, int64_t grid, int64_t cl, int64_t depth) {
  const int nt = T <= 8 ? 1 : T <= 16 ? 2 : T <= 32 ? 4 : 0;
  if (nt == 0 || N % 64 || K % 256 || xk % 64 || x.stride(1) != 1) return -3;
  const int nkc = (int)(K / 256), ntile = (int)(N / 64);
  if (cl >= 2) {
    if (grid != (int64_t)ntile * cl || nkc < cl) return -7;
  } else {
    const long long S = (long long)ntile * nkc;
    if ((S + grid - 1) / grid / nkc + 2 > sk6::PMAX) return -5;
  }
  if (ws.numel() < N * nt * 8 || cnt.numel() < N / 64 || w.numel() * w.element_size() < N * K * 2) return -4;
  sk6::Params p;
  memset((void*)&p, 0, sizeof(p));
  if (!wg5_tmap(&p.tmx, x.data_ptr(), (uint64_t)xk, (uint64_t)T, (uint64_t)x.stride(0) * 2, (uint32_t)(nt * 8))) return -1;
  p.w = (const uint8_t*)w.data_ptr();
  const bool f32 = out.scalar_type() == torch::kFloat32;
  p.out = f32 ? nullptr : (uint16_t*)out.data_ptr();
  p.outf = f32 ? (float*)out.data_ptr() : nullptr;
  p.ws = (float*)ws.data_ptr();
  p.cnt = (int*)cnt.data_ptr();
  p.prof = nullptr;
  p.T = (int)T;
  p.N = (int)N;
  p.K = (int)K;
  p.xk = (int)xk;
  p.os = (int)out.stride(0);
  p.depth = (int)depth;
  p.outf2 = nullptr;
  p.n1 = (int)N;
  p.os2 = 0;
  p.red = 0;
  p.zb = nullptr;
  p.zn = 0;
  p.lmode = 0;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (nt == 1) return sk6_launch_cl<1>(p, (int)grid, (int)cl, st);
  if (nt == 2) return sk6_launch_cl<2>(p, (int)grid, (int)cl, st);
  return sk6_launch_cl<4>(p, (int)grid, (int)cl, st);
}

// rq2: router GEMM for 65 .. 256 tokens with the FP32 router weights as a BF16 hi + lo pair (FP32 accumulation):
// out[m][256] (FP32) = x[m][8192] (bf16) . (hi + lo)[256][8192]^T, sm_90a wgmma, NO clusters.
// rq (pfx7 stamps): the cluster pair's sync + 32 KB DSMEM read cost ~3 us after the loop; without pairs every CTA
// red.adds its own partial and the kernel ends ~2 us earlier. rq2 = rq without pairs, plus:
//  - a poll warp takes the ticket and waits for the zero count WHILE the loop runs (rq: thread 0 polled after the
//    loop, one more round trip ~0.5 us), then arrives on named barrier 2;
//  - red.global.add.v4.f32 (lane pairs swap halves with one shuffle per n8 block: half the red ops of v2);
//  - NS ring stages as a template (NS 6 keeps ~190 KB in flight per SM).
// Compute CTAs = TT token tiles (128 tokens) x 4 expert groups (64 experts) x S K splits. out is zeroed by GZ zero
// CTAs (the FIRST blocks): zero stores + fence (quick: no loads in flight on their SMs) + a count; the poll warp's
// ticket (relaxed atomic: launch index = ticket / NC) gives the zero count to wait for. No fence in the compute CTAs.
// CTA = 2 consumer warpgroups (64 tokens each, wgmma m64n64k16: A = x [64][64 K] SW128, B = hi / lo [64][64 K]
// SW128, both into one accumulator) + 1 producer warp (TMA ring of NS stages of 64 K) + 1 poll warp.
// Needs moe_plat.cuh + wgr_gpu.cuh (wgmma, tensor maps), or emu_rt.h.
namespace moe {}
namespace rq2 {
using namespace moe;

#ifdef MOE_EMU
DEVFN void red4(float* p, float a, float b, float c, float d) {
  atom_add_f32(p, a);
  atom_add_f32(p + 1, b);
  atom_add_f32(p + 2, c);
  atom_add_f32(p + 3, d);
}
#else
DEVFN void red4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
#endif

constexpr int NEXP = 256, KTOT = 8192;
constexpr int NE = 64, TM = 128;
constexpr int NCW = 8;                  // consumer warps (2 warpgroups)
constexpr int NTHR = (NCW + 2) * 32;    // + producer warp + poll warp
constexpr int WB = NE * 128;            // hi (or lo) bytes per stage
constexpr int XB = TM * 128;            // x bytes per stage
constexpr int STB = 2 * WB + XB;        // 32 KB
constexpr int NA = NE / 2;              // accumulators per consumer thread

template <int NS>
struct Cfg {
  static constexpr int OFF_BAR = NS * STB;
  static constexpr int SMEM = OFF_BAR + 2 * NS * 8 + 1024;   // + room to align the base to 1024
  static_assert(NS >= 2 && SMEM <= 227 * 1024, "ring");
};

struct alignas(64) Params {
  tmap_t thi, tlo;      // [256][8192] bf16, box 64 x 64, 128-byte swizzle
  tmap_t tx;            // [m][8192] bf16, box 64 x 128, 128-byte swizzle (rows >= m: zeros)
  float* out;           // [m][256] fp32
  int* ctick;           // tickets of the compute CTAs (+ NC per launch)
  int* czero;           // zero CTAs done (+ GZ per launch)
  unsigned long long* prof;   // [grid][8] or null: start, first data, loop end, zero count seen (poll warp), end;
                              // zero CTAs: start, stores done, fence + count done
  int m, S, NC, GZ;     // K splits, compute CTAs (TT * 4 * S), zero CTAs (>= 1)
};

template <int NS>
DEVFN void rq2_body(const Params& p) {
  using C = Cfg<NS>;
  uint8_t* sm0 = dyn_smem();
  uint8_t* sm = sm0 + ((1024 - (smem_u32(sm0) & 1023)) & 1023);
  uint64_t* full = (uint64_t*)(sm + C::OFF_BAR);
  uint64_t* empty = full + NS;
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int m = p.m;
  if (bid() < p.GZ) {
    // ---- zero CTA (blocks 0 .. GZ - 1): its SM has no loads in flight, so the fence is quick
    unsigned long long* zf = p.prof ? p.prof + 8 * bid() : nullptr;
    if (zf && t == 0) zf[0] = gtimer();
    pdl_wait();
    const int total = m * (NEXP / 4), per = (total + p.GZ - 1) / p.GZ;   // float4 units
    const int z0 = bid() * per, z1 = (bid() + 1) * per < total ? (bid() + 1) * per : total;
    for (int i = z0 + t; i < z1; i += NTHR) {
#ifdef MOE_EMU
      float* q = p.out + 4 * (size_t)i;
      q[0] = q[1] = q[2] = q[3] = 0.f;
#else
      *(float4*)(p.out + 4 * (size_t)i) = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
    }
    sync_cta();
    if (zf && t == 0) zf[1] = gtimer();
    if (t == 0) {
      fence_acq_rel_gpu();
      atom_add_relaxed(p.czero, 1);
      if (zf) zf[2] = gtimer();
    }
    return;
  }
  const int c = bid() - p.GZ;
  const int s = c % p.S, eg = (c / p.S) % (NEXP / NE), tt = c / (p.S * (NEXP / NE));
  const int KC = KTOT / p.S, NCH = KC / 64, k0 = s * KC, e0 = eg * NE, t0 = tt * TM;
  unsigned long long* pf = p.prof ? p.prof + 8 * bid() : nullptr;
  if (pf && t == 0) pf[0] = gtimer();
  if (t == 0) {
    for (int i = 0; i < NS; ++i) {
      mbar_init(&full[i], 1);
      mbar_init(&empty[i], NCW);
    }
    fence_mbar_init();
  }
  sync_cta();
  if (warp == NCW) {
    // ---- producer: weights first (constants), the tokens after the previous kernel
    if (lane == 0) {
      tma_prefetch_desc(&p.thi);
      tma_prefetch_desc(&p.tlo);
      tma_prefetch_desc(&p.tx);
      for (int ch = 0; ch < NCH; ++ch) {
        const int slot = ch % NS;
        if (ch >= NS) while (!mbar_try_wait(&empty[slot], (uint32_t)((ch / NS - 1) & 1))) spin_hint();
        uint8_t* st = sm + slot * STB;
        mbar_arrive_expect_tx(&full[slot], (uint32_t)STB);
        tma_load_2d(st, &p.thi, k0 + 64 * ch, e0, &full[slot]);
        tma_load_2d(st + WB, &p.tlo, k0 + 64 * ch, e0, &full[slot]);
        if (ch == 0) pdl_wait();   // the tokens come from the previous kernel
        tma_load_2d(st + 2 * WB, &p.tx, k0 + 64 * ch, t0, &full[slot]);
      }
    }
    pdl_trigger();
  } else if (warp == NCW + 1) {
    // ---- poll warp: the ticket and the zero count of this launch, while the loop runs
    if (lane == 0) {
      const int tk = atom_add_relaxed(p.ctick, 1);
      const int target = p.GZ * (tk / p.NC + 1);
      while (ld_acquire(p.czero) < target) spin_hint();
      if (pf) pf[3] = gtimer();
    }
    syncwarp();
    bar_arrive(2, NCW * 32 + 32);   // the consumers' reds come after the zero stores
  } else {
    // ---- consumer warpgroups: wg takes tokens t0 + 64 wg .. + 63
    const int wg = warp >> 2;
    float acc[NA];
#pragma unroll
    for (int j = 0; j < NA; ++j) acc[j] = 0.f;
    for (int ch = 0; ch < NCH; ++ch) {
      const int slot = ch % NS;
      while (!mbar_try_wait(&full[slot], (uint32_t)((ch / NS) & 1))) spin_hint();
      if (pf && t == 0 && ch == 0) pf[1] = gtimer();
      uint8_t* st = sm + slot * STB;
      wgr_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const unsigned long long bh = wgr_desc_sw128(st + 32 * kk, 1024);
        const unsigned long long bl = wgr_desc_sw128(st + WB + 32 * kk, 1024);
        const unsigned long long ax = wgr_desc_sw128(st + 2 * WB + wg * 8192 + 32 * kk, 1024);
        wgs<NE>(acc, ax, bh);
        wgs<NE>(acc, ax, bl);
      }
      wgr_commit();
      if (ch > 0) {
        wgr_wait<1>();   // stage ch - 1 read: free its slot
        if (lane == 0) mbar_arrive(&empty[(ch - 1) % NS]);
      }
    }
    wgr_wait<0>();
#ifndef MOE_EMU
#pragma unroll
    for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(acc[j])::"memory");
#endif
    if (pf && t == 0) pf[2] = gtimer();
    bar_named(2, NCW * 32 + 32);   // the poll warp saw the zero count
    // D layout (m64nNk16): acc[4 b + q]: n8 block b, row g (q 0 / 1) or g + 8 (q 2 / 3), columns 2 c4 + (q & 1).
    // Lane pair (c4 even, c4 odd) holds columns 4 (c4 >> 1) .. + 3 of rows g and g + 8: the even lane keeps row g,
    // the odd lane row g + 8, each gets the partner's half by one shuffle -> one v4 red per block and lane.
    const int g = lane >> 2, c4 = lane & 3;
    const bool odd = (c4 & 1) != 0;
    const int tok = t0 + 64 * wg + 16 * (warp & 3) + g + (odd ? 8 : 0);
    float* dst = p.out + (size_t)tok * NEXP + e0 + 4 * (c4 >> 1);
#pragma unroll
    for (int b = 0; b < NA / 4; ++b) {
      const float s0 = odd ? acc[4 * b] : acc[4 * b + 2];
      const float s1 = odd ? acc[4 * b + 1] : acc[4 * b + 3];
      const float r0 = shfl_xor_f(s0, 1), r1 = shfl_xor_f(s1, 1);
      if (tok < m) {
        if (odd)
          red4(dst + 8 * b, r0, r1, acc[4 * b + 2], acc[4 * b + 3]);
        else
          red4(dst + 8 * b, acc[4 * b], acc[4 * b + 1], r0, r1);
      }
    }
    if (pf && t == 0) pf[4] = gtimer();
  }
}

}  // namespace rq2

template <int NS>
__global__ void __launch_bounds__(rq2::NTHR, 1) rq2_kernel(const __grid_constant__ rq2::Params p) {
  rq2::rq2_body<NS>(p);
}
template <int NS>
static int64_t rq2_launch(rq2::Params& p, int grid, cudaStream_t st) {
  using C = rq2::Cfg<NS>;
  static int attr = 0;
  const void* fn = (const void*)&rq2_kernel<NS>;
  if (attr == 0)
    attr = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess ? 1 : -1;
  if (attr < 0) return -2;
  cudaLaunchConfig_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(rq2::NTHR, 1, 1);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, rq2_kernel<NS>, p) == cudaSuccess ? 0 : -6;
}
// router logits for 65 .. 256 tokens: out[m][256] fp32 = x . (hi + lo)^T; cnt: this plan's [ticket, zero] counters
int64_t rq2_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t S,
                int64_t GZ, int64_t NS) {
  const int64_t m = x.size(0);
  if (m < 1 || m > 256 || x.size(1) != 8192 || x.stride(1) != 1 || x.stride(0) % 8 || S < 1 || GZ < 1 ||
      8192 % (64 * S) || x.scalar_type() != at::kBFloat16)
    return -3;
  if (out.size(0) != m || out.size(1) != 256 || !out.is_contiguous() || out.scalar_type() != at::kFloat ||
      cnt.numel() < 2 || cnt.scalar_type() != at::kInt || !hi.is_contiguous() || !lo.is_contiguous())
    return -4;
  const int TT = (int)((m + rq2::TM - 1) / rq2::TM);
  rq2::Params p;
  memset((void*)&p, 0, sizeof(p));
  if (!rtw_tmap(&p.thi, hi.data_ptr(), rq2::NEXP, rq2::NE)) return -7;
  if (!rtw_tmap(&p.tlo, lo.data_ptr(), rq2::NEXP, rq2::NE)) return -7;
  if (!wg5_tmap(&p.tx, x.data_ptr(), 8192, (uint64_t)m, (uint64_t)x.stride(0) * 2, (uint32_t)rq2::TM)) return -7;
  p.out = (float*)out.data_ptr();
  p.ctick = (int*)cnt.data_ptr();
  p.czero = (int*)cnt.data_ptr() + 1;
  p.prof = nullptr;
  p.m = (int)m;
  p.S = (int)S;
  p.NC = TT * (rq2::NEXP / rq2::NE) * (int)S;
  p.GZ = (int)GZ;
  const int grid = p.NC + p.GZ;
  if (grid > 132) return -8;   // every CTA resident at once (one wave)
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (NS == 4) return rq2_launch<4>(p, grid, st);
  if (NS == 6) return rq2_launch<6>(p, grid, st);
  return -5;
}

'''
_RTW_CPP = ("int64_t rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor ws, "
            "torch::Tensor cnt, int64_t cfg);\n"
            "int64_t rtz_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, int64_t cfg);\n"
            "int64_t skw_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t cfg);\n"
            "int64_t wg5_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, "
            "torch::Tensor prof, int64_t K, int64_t cfgi, int64_t S, int64_t depth, int64_t mode);\n"
            "int64_t rg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor gbar, int64_t ea, "
            "int64_t ver, int64_t mode, int64_t bmode);\n"
            "int64_t gx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t R, int64_t mode);\n"
            "int64_t rq_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, "
            "int64_t S, int64_t GZ);\n"
            "int64_t sk6_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, "
            "int64_t T, int64_t N, int64_t K, int64_t xk, int64_t grid, int64_t cl, int64_t depth);\n"
            "int64_t rq2_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, "
            "int64_t S, int64_t GZ, int64_t NS);")
_RTW_EXT = None
RTW_CFGS = [(16, 4, 256), (16, 8, 256), (32, 4, 256), (32, 8, 256), (32, 4, 512), (128, 2, 256), (128, 4, 128), (128, 8, 128), (128, 4, 256), (256, 2, 256), (256, 4, 128), (256, 8, 128), (256, 4, 256)]


def _rtw_ext():
    global _RTW_EXT
    if _RTW_EXT is None:
        t = time.time()
        _RTW_EXT = load_inline("muse_proj_skw_v34", cpp_sources=_RTW_CPP, cuda_sources=_RTW_CUDA,
                               functions=["rtw_run", "rtz_run", "skw_run", "wg5_run", "rg_run", "gx_run", "rq_run", "sk6_run", "rq2_run"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                               extra_ldflags=["-lcuda"], verbose=False)
        print(f"RTW ext compiled in {time.time() - t:.1f}s", flush=True)
    return _RTW_EXT


RG_VARIANTS = [(1, 4, 0), (1, 2, 0), (2, 1, 1), (2, 2, 1), (4, 1, 1, 0), (4, 2, 1, 0)]


def rg_pack(hi, lo, EA):
    """W hi / lo [256][8192] bf16 -> per CTA (expert group, K split) the mma.sync A fragments of 16-row tiles
    (8 experts' hi rows | their lo rows): [grp][split][k-step][tile][lane][a0..a3] (lossless reorder)."""
    SPL, NG = 4 * EA, 32 // EA
    KS = 8192 // SPL
    NKS = KS // 16
    A = torch.stack([hi, lo]).contiguous().view(2, NG, EA, 8, SPL, NKS, 2, 4, 2)   # rh grp a g sp ks ch c e
    return A.permute(1, 4, 5, 2, 3, 7, 6, 0, 8).contiguous().view(-1)               # grp sp ks a g c ch rh e


def _rg_plans(layer, m, n, k):
    if layer != "router" or m < 1 or m > 32 or n != 256 or k != 8192:
        return []
    return [{"kind": "rg", "ver": v[0], "ea": v[1], "mode": v[2], "bmode": v[3] if len(v) > 3 else 0}
            for v in RG_VARIANTS]


def _run_rg(plan, x, state):
    m = x.shape[0]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    r = _rtw_ext().rg_run(state["rg_w"][plan["ea"]], x, out, state["rg_bar"], plan["ea"], plan["ver"], plan["mode"],
                          plan.get("bmode", 0))
    if r != 0:
        raise RuntimeError(f"rg_run returned {r}")
    return out


GX_SHAPES = {("unpooler", 1024, 4096): (8, (8, 16))}   # -> (max m, Rs); o lost to cuBLAS in GXLAB


def gx_pack(W, R):
    """W [N][K] bf16 -> per CTA (R rows, the whole K) the mma.sync A fragments, lossless reorder:
    [cta][K part][m-tile][k-step][lane][a0..a3] (R >= 16) or [cta][K part][k-step][lane][a0, a2] (R = 8)."""
    N, K = W.shape
    MT = max(1, R // 16)
    KP = 8 // MT
    KPS = K // 16 // KP
    if R >= 16:
        A = W.contiguous().view(N // R, MT, 2, 8, KP, KPS, 2, 4, 2)          # cta mt rh g kp ks ch c e
        return A.permute(0, 4, 1, 5, 3, 7, 6, 2, 8).contiguous().view(-1)   # cta kp mt ks g c ch rh e
    A = W.contiguous().view(N // 8, 8, KP, KPS, 2, 4, 2)                    # cta g kp ks ch c e
    return A.permute(0, 2, 3, 1, 5, 4, 6).contiguous().view(-1)              # cta kp ks g c ch e


def _gx_plans(layer, m, n, k):
    spec = GX_SHAPES.get((layer, n, k))
    if spec is None or m < 1 or m > spec[0]:
        return []
    return [{"kind": "gx", "R": R, "mode": 0} for R in spec[1]] + [{"kind": "gx", "R": R, "mode": 2} for R in [16]]


def _run_gx(plan, layer, x, n, state):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    r = _rtw_ext().gx_run(state["gx_w"][(layer, plan["R"])], x, out, plan["R"], plan["mode"])
    if r != 0:
        raise RuntimeError(f"gx_run returned {r}")
    return out


def _rtw_plans(layer, m, n, k):
    if layer != "router" or m < 8 or m > 256 or n != 256 or k != 8192:
        return []
    mts = sorted({a for a, _, _ in RTW_CFGS if a >= m})[:1]
    return [{"kind": "rtw", "cfg": c} for c, (a, b, kc) in enumerate(RTW_CFGS) if a in mts]


RTZ_CFGS = [(8, 16, 1), (16, 32, 1), (4, 8, 1), (8, 32, 1), (8, 16, 2), (16, 32, 2), (8, 32, 2), (8, 16, 4), (16, 32, 4), (8, 32, 4)]


RQ_VARIANTS = []   # (K splits, zero CTAs): the cluster-pair rq lost to rq2 (prefill labs pfx7 / pfx9)
RQ2_VARIANTS = [(16, 4, 4), (16, 2, 6), (32, 4, 4)]   # (K splits, zero CTAs, ring stages)


def _rq2_plans(layer, m, n, k):
    if layer != "router" or m < 65 or m > 256 or n != 256 or k != 8192:
        return []
    tt = (m + 127) // 128
    return [{"kind": "rq2", "S": S, "GZ": gz, "NS": ns, "slot": i} for i, (S, gz, ns) in enumerate(RQ2_VARIANTS)
            if tt * 4 * S + gz <= 132]


def _run_rq2(plan, x, state):
    m = x.shape[0]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    tt = (m + 127) // 128
    s0 = 8 * (plan["slot"] * 2 + tt - 1)   # counters per (variant, token tiles): the ticket arithmetic needs one NC
    r = _rtw_ext().rq2_run(state["router_hi"], state["router_lo"], x, out, state["rq2_cnt"][s0:s0 + 2], plan["S"],
                           plan["GZ"], plan["NS"])
    if r != 0:
        raise RuntimeError(f"rq2_run returned {r}")
    return out


def _rq_plans(layer, m, n, k):
    if layer != "router" or m < 65 or m > 256 or n != 256 or k != 8192:
        return []
    tt = (m + 127) // 128
    return [{"kind": "rq", "S": S, "GZ": gz, "slot": i} for i, (S, gz) in enumerate(RQ_VARIANTS)
            if tt * 4 * S + gz <= 132]


def _run_rq(plan, x, state):
    m = x.shape[0]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    tt = (m + 127) // 128
    s0 = 8 * (plan["slot"] * 2 + tt - 1)   # counters per (variant, token tiles): the ticket arithmetic needs one NC
    r = _rtw_ext().rq_run(state["router_hi"], state["router_lo"], x, out, state["rq_cnt"][s0:s0 + 2], plan["S"],
                          plan["GZ"])
    if r != 0:
        raise RuntimeError(f"rq_run returned {r}")
    return out


def _rtz_plans(layer, m, n, k):
    if layer != "router" or m < 1 or m > 256 or n != 256 or k != 8192:
        return []
    nm = (m + 63) // 64
    nm = 4 if nm == 3 else nm
    return [{"kind": "rtz", "cfg": c} for c, (cl, ne, nmm) in enumerate(RTZ_CFGS) if nmm == nm]


def _run_rtz(plan, x, state):
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    r = _rtw_ext().rtz_run(state["router_hi"], state["router_lo"], x, out, plan["cfg"])
    if r != 0:
        if plan["cfg"] not in _RTZ_ERR:
            _RTZ_ERR.add(plan["cfg"])
            print(f"RTZ cfg {plan['cfg']} {RTZ_CFGS[plan['cfg']]}: rtz_run returned {r}", flush=True)
        raise RuntimeError(f"rtz_run returned {r}")
    return out


_RTZ_ERR = set()
SKW_CFGS = [(72, 1, 4), (192, 1, 8), (72, 2, 4), (96, 2, 4), (256, 1, 4), (128, 1, 2), (128, 2, 2), (64, 2, 1), (128, 1, 4), (128, 2, 4), (64, 2, 2), (64, 1, 2)]


def _skw_plans(layer, m, n, k):
    if layer == "router" or m < 65 or m > 256:
        return []
    mw = 1 if m <= 128 else 2
    out = []
    for c, (nt, w, cl) in enumerate(SKW_CFGS):
        if w == mw and n % nt == 0 and k % (64 * cl) == 0 and 64 <= (n // nt) * cl <= 132:
            out.append({"kind": "skw", "cfg": c})
    return out


def _run_skw(plan, layer, x, n, state):
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    r = _rtw_ext().skw_run(state["w"][layer], x, out, plan["cfg"])
    if r != 0:
        if ("skw", plan["cfg"]) not in _RTZ_ERR:
            _RTZ_ERR.add(("skw", plan["cfg"]))
            print(f"SKW cfg {plan['cfg']} {SKW_CFGS[plan['cfg']]} n={n}: skw_run returned {r}", flush=True)
        raise RuntimeError(f"skw_run returned {r}")
    return out


# ----------------------------------------------------------------------------------------------
# wg5: BF16 GEMM at 33 .. 256 tokens (128-token tiles x BN rows, packed weights, split-K reduce-scatter through L2)
# ----------------------------------------------------------------------------------------------
WG3_SLOTS = [0]   # next counter slot (one per plan: its counters always advance by its own S)
WG3_SLOT_INTS = 256
WG5_CFGS = [(128, 8, 4, 0), (256, 5, 3, 0), (128, 8, 4, 1), (256, 5, 3, 1)]
WG5_BEST = {}     # (layer, m) -> (TUNE us, plan): the lab's subjects


def _wg3_plans(layer, m, n, k):
    if m < 33 or m > 256:
        return []
    K = 2 * k if layer == "router" else k
    MT = (m + 127) // 128
    out = []
    for ci, (bn, nw, nx, cl2) in enumerate(WG5_CFGS):
        if n % bn or (layer == "router" and (bn != 128 or cl2)):
            continue
        tiles = (n // bn) * MT
        if cl2:
            if tiles * 2 > 132:
                continue
            Ss, depths = [2], (2, 3)
        elif layer == "router":
            Ss, depths = sorted({max(1, 64 // tiles), max(1, 128 // tiles)}), (2,)
        else:
            Ss, depths = sorted({max(1, 132 // tiles), max(1, 128 // tiles)}), (2, 3)
        for S in Ss:
            if S > K // 64:
                continue
            for d in depths:
                WG3_SLOTS[0] += 1
                out.append({"kind": "wg3", "cfg": ci, "bn": bn, "S": S, "depth": d, "slot": WG3_SLOTS[0]})
    return out


def wg4_pack(W, BN):
    """[N][K] bf16 -> [N / BN][K / 64][BN][64] blocks in the 128-byte-swizzle smem image (16-byte chunk q of row r
    at q ^ (r & 7)): a lossless re-layout, one contiguous stream per weight tile."""
    N, K = W.shape
    v = W.contiguous().view(N // BN, BN, K // 64, 8, 8).permute(0, 2, 1, 3, 4)   # j, c, r, q, e
    r = torch.arange(BN, device=W.device)
    qp = torch.arange(8, device=W.device)[None, :] ^ (r[:, None] & 7)
    out = torch.empty_like(v)
    out[:, :, r[:, None], qp, :] = v
    return out.contiguous().view(-1)


def _wg3_ws_floats():
    best = 0
    for layer, (n, k) in LAYERS.items():
        K = 2 * k if layer == "router" else k
        for m in (32, 128, 256):
            MT = (m + 127) // 128
            for bn, _, _, _ in WG5_CFGS:
                if n % bn:
                    continue
                tiles = (n // bn) * MT
                for S in {max(1, 132 // tiles), max(1, 128 // tiles), max(1, 64 // tiles)}:
                    if 1 < S <= K // 64:
                        best = max(best, tiles * S * (bn // 4) * 512)
    return best


def _run_wg3(plan, layer, x, n, state, prof=None):
    m = x.shape[0]
    f32 = layer == "router"
    out = torch.empty((m, n), dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
    K = 2 * x.shape[1] if f32 else x.shape[1]
    s0 = plan["slot"] * WG3_SLOT_INTS
    cnt = state["wg3_cnt"][s0:s0 + WG3_SLOT_INTS]
    r = _rtw_ext().wg5_run(state["wg4p"][(layer, plan["bn"])], x, out, state["wg3_ws"], cnt,
                           state["wg3_noprof"] if prof is None else prof, K, plan["cfg"], plan["S"], plan["depth"],
                           plan.get("mode", 0))
    if r != 0:
        raise RuntimeError(f"wg5_run returned {r}")
    return out


def _wg4_lab(state):
    """WG5 LAB: the best wg5 plan of 4 shapes in modes full / data only / math only / none (us, graph replay after a
    flush) and per-CTA stamps of full and none."""
    dev = state["router"].device
    flush_buf = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    flush = lambda: flush_buf.sum()  # noqa: E731
    for layer, m in (("unpooler", 256), ("pooler", 128), ("o", 128), ("qkv_gate", 128), ("pooler", 256),
                     ("router", 128)):
        if (layer, m) not in WG5_BEST:
            continue
        n = _out_features(layer, m)
        k = LAYERS[layer][1]
        x = torch.randn((m, k), device=dev).to(torch.bfloat16)
        plan = WG5_BEST[(layer, m)][1]
        ts = []
        for mode in (0, 1, 2, 3):
            p2 = dict(plan, mode=mode)
            try:
                ts.append(f"{_time_us(lambda: _run_wg3(p2, layer, x, n, state), flush):.1f}")
                if mode in (0, 3):
                    _wg3_profile(state, layer, m, p2)
            except Exception as exc:
                ts.append(f"ERR({type(exc).__name__})")
        print(f"WG5 LAB {layer} m={m} {_tag(plan)}: full/data/math/none " + "/".join(ts), flush=True)
    del flush_buf


def _wg3_profile(state, layer, m, plan):
    """One eager run with stamps: us from the first CTA's start (min / median / max over CTAs)."""
    dev = state["router"].device
    n = _out_features(layer, m)
    k = LAYERS[layer][1]
    x = torch.randn((m, k), device=dev).to(torch.bfloat16)
    MT = (m + 127) // 128
    G = (n // plan["bn"]) * MT * plan["S"]
    prof = torch.zeros((G * 8,), dtype=torch.int64, device=dev)
    flush_buf = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    _run_wg3(plan, layer, x, n, state)
    torch.cuda.synchronize()
    flush_buf.sum()
    torch.cuda.synchronize()
    _run_wg3(plan, layer, x, n, state, prof=prof)
    torch.cuda.synchronize()
    P = prof.view(G, 8).double().cpu()
    t0 = float(P[:, 0][P[:, 0] > 0].min())

    def at(c):
        v = P[:, c]
        v = (v[v > 0] - t0) / 1000.0
        if v.numel() == 0:
            return "-"
        return f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"

    print(f"WG5 PROF {layer[:4]} m={m} {_tag(plan)} | d1 {at(1)} loop {at(2)} ws {at(4)} cnt {at(5)} pull {at(6)} "
          f"tile {at(7)} end {at(3)}", flush=True)


def _run_rtw(plan, x, state):
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    r = _rtw_ext().rtw_run(state["router_hi"], state["router_lo"], x, out, state["rtw_ws"], state["rtw_cnt"],
                           plan["cfg"])
    if r != 0:
        raise RuntimeError(f"rtw_run returned {r}")
    return out


def _sk_ext():
    global _SK_EXT
    if _SK_EXT is None:
        t = time.time()
        _SK_EXT = load_inline("muse_proj_sk4_v33b", cpp_sources=_SK_CPP, cuda_sources=_SK_CUDA, functions=["sk3_run", "sk4_run"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                              verbose=False)
        print(f"SK3 ext compiled in {time.time() - t:.1f}s", flush=True)
    return _SK_EXT


def _sk_pack(w):
    """[N, K] bf16 -> [N / 64][K / 256][4 m-tiles][16 k-steps][32 lanes][8] (mma.sync A fragments; lossless)."""
    N, K = w.shape
    v = w.contiguous().view(torch.int16).view(N // 16, 2, 8, K // 16, 2, 4, 2)
    v = v.permute(0, 3, 2, 5, 4, 1, 6).contiguous().view(N // 16, K // 16, 32, 8)
    return v.view(N // 64, 4, K // 256, 16, 32, 8).permute(0, 2, 1, 3, 4, 5).contiguous().view(torch.uint8)


# ----------------------------------------------------------------------------------------------
# sk4: sk3 with the weights losslessly compressed to 12 bits (cw_encode below)
# ----------------------------------------------------------------------------------------------


def _frag(v, N, K):
    """[N, K] -> [N/64, K/256, 4 m-tiles, 16 k-steps, 32 lanes, 8] (sk3's A-fragment order)"""
    f = v.reshape(N // 16, 2, 8, K // 16, 2, 4, 2).permute(0, 3, 2, 5, 4, 1, 6).reshape(N // 16, K // 16, 32, 8)
    return f.reshape(N // 64, 4, K // 256, 16, 32, 8).permute(0, 2, 1, 3, 4, 5)


def _unfrag(f, N, K):
    """inverse of _frag"""
    f = f.permute(0, 2, 1, 3, 4, 5).reshape(N // 16, K // 16, 32, 8)
    return f.reshape(N // 16, K // 16, 8, 4, 2, 2, 2).permute(0, 5, 2, 1, 4, 3, 6).reshape(N, K)


_SH = (0, 16, 4, 20, 8, 24, 12, 28)
NESC = 16                 # escape entries per stage
WSTP = 24576 + NESC * 8   # bytes per stage


def cw_encode(w):
    N, K = w.shape
    assert w.dtype == torch.bfloat16 and N % 64 == 0 and K % 256 == 0 and K <= 16384
    dev = w.device
    b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e = (b >> 7) & 0xFF
    nt, nkc = N // 64, K // 256
    # one exponent window [base, base + 16) per 64-row tile: the most weights inside
    h = torch.zeros((nt, 256), dtype=torch.int64, device=dev)
    h.scatter_add_(1, e.reshape(nt, 64 * K).long(), torch.ones((nt, 64 * K), dtype=torch.int64, device=dev))
    cs = torch.cat([torch.zeros((nt, 1), dtype=h.dtype, device=dev), h.cumsum(1)], dim=1)
    base_t = (cs[:, 16:] - cs[:, :-16]).argmax(1).to(torch.int32)      # [nt], windows start at 0 .. 240
    base = base_t.repeat_interleave(64).view(N, 1)
    code = (e - base).clamp(0, 15)
    esc = (e < base) | (e > base + 15)
    low = ((b >> 8) & 0x80) | (b & 0x7F)
    L = _frag(low, N, K)                                 # [nt, nkc, 4, 16, 32, 8]
    Lb = L.reshape(nt, nkc, 4, 8, 2, 32, 8).permute(0, 1, 2, 3, 5, 4, 6).to(torch.uint8).reshape(nt, nkc, 16384)
    Cd = _frag(code, N, K).to(torch.int64)
    sh = torch.tensor(_SH, dtype=torch.int64, device=dev)
    Cw = (Cd << sh).sum(-1)                              # [nt, nkc, 4, 16, 32]
    Cw = torch.where(Cw >= 2 ** 31, Cw - 2 ** 32, Cw).to(torch.int32)
    Cw = Cw.reshape(nt, nkc, 4, 4, 4, 32).permute(0, 1, 2, 3, 5, 4).contiguous()   # [.., 4 kq, 32 lanes, 4 j]
    # escapes: per stage up to NESC entries (pos, exact bits, decoded bits, 0) as int32 pairs
    dec_bits = (b & 0x807F) | ((base + code) << 7)
    nz = esc.nonzero()
    n, k = nz[:, 0], nz[:, 1]
    st = (n // 64) * nkc + (k // 256)
    order = torch.argsort(st, stable=True)
    n, k, st = n[order], k[order], st[order]
    cnt = torch.bincount(st, minlength=nt * nkc)
    maxesc = int(cnt.max()) if st.numel() else 0
    blk = torch.zeros((nt * nkc, NESC, 2), dtype=torch.int64, device=dev)
    blk[:, :, 0] = 0xFFFF
    if st.numel():
        first = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), cnt.cumsum(0)[:-1]])
        slot = torch.arange(st.numel(), device=dev) - first[st]
        keep = slot < NESC
        pos = ((n % 64) << 8) | (k % 256)
        ent0 = pos | (b[n, k].to(torch.int64) << 16)
        ent1 = dec_bits[n, k].to(torch.int64)
        blk[st[keep], slot[keep], 0] = ent0[keep]
        blk[st[keep], slot[keep], 1] = ent1[keep]
    blk = torch.where(blk >= 2 ** 31, blk - 2 ** 32, blk).to(torch.int32).contiguous()
    stages = torch.cat([Lb, Cw.view(torch.uint8).reshape(nt, nkc, 8192),
                        blk.view(torch.uint8).reshape(nt, nkc, NESC * 8)], dim=2).contiguous()
    b2 = (base_t.to(torch.int64) << 7) | (base_t.to(torch.int64) << 23)
    return {"stages": stages, "base_t": base_t, "base2t": b2.to(torch.int32).contiguous(),
            "nesc": int(st.numel()), "maxesc": maxesc, "ok": maxesc <= NESC}


def cw_decode(enc, N, K):
    """the decoded BF16 weights (escapes replaced by their exact values) -- a test of the packing"""
    nt, nkc = N // 64, K // 256
    s = enc["stages"].reshape(nt, nkc, WSTP)
    Lb = s[:, :, :16384].reshape(nt, nkc, 4, 8, 32, 2, 8).permute(0, 1, 2, 3, 5, 4, 6).reshape(nt, nkc, 4, 16, 32, 8)
    Cw = s[:, :, 16384:24576].contiguous().view(torch.int32).reshape(nt, nkc, 4, 4, 32, 4).permute(0, 1, 2, 3, 5, 4)
    Cw = Cw.reshape(nt, nkc, 4, 16, 32).to(torch.int64) & 0xFFFFFFFF
    sh = torch.tensor(_SH, dtype=torch.int64, device=s.device)
    Cd = (Cw.unsqueeze(-1) >> sh) & 15
    lo = Lb.to(torch.int32)
    bt = enc["base_t"].view(nt, 1, 1, 1, 1, 1)
    bits = ((lo & 0x80) << 8) | (lo & 0x7F) | ((bt + Cd.to(torch.int32)) << 7)
    wb = _unfrag(bits, N, K)
    wb = wb.clone()
    blk = s[:, :, 24576:].contiguous().view(torch.int32).reshape(nt * nkc, NESC, 2).to(torch.int64) & 0xFFFFFFFF
    for st, e in (blk[:, :, 0] & 0xFFFF != 0xFFFF).nonzero().tolist():
        x0, x1 = int(blk[st, e, 0]), int(blk[st, e, 1])
        pos = x0 & 0xFFFF
        n = (st // nkc) * 64 + (pos >> 8)
        k = (st % nkc) * 256 + (pos & 255)
        assert int(wb[n, k]) & 0xFFFF == x1 & 0xFFFF, (n, k)
        wb[n, k] = x0 >> 16
    return wb.to(torch.int32).to(torch.int16).view(torch.bfloat16)




def _run_sk4(plan, layer, x, n, state):
    m, k = x.shape
    enc = state["cw"][layer]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    prof = SK_PROF if SK_PROF is not None else state["sk_noprof"]
    r = _sk_ext().sk4_run(enc["stages"], x, out, state["sk_ws"], state["sk_cnt"], prof, enc["base2t"], m, n, k, k,
                          plan["grid"], plan["cl"], plan["depth"], plan.get("flags", 0))
    if r != 0:
        raise RuntimeError(f"sk4_run returned {r}")
    return out


def _sk4_plans(n, K):
    return [dict(p, kind="sk4") for p in _sk_plans(n, K)]


SK_PROF = None


def _run_sk(plan, layer, x, n, state):
    m = x.shape[0]
    k = x.shape[1]
    K = 2 * k if layer == "router" else k
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    prof = SK_PROF if SK_PROF is not None else state["sk_noprof"]
    r = _sk_ext().sk3_run(state["sk_w"][layer], x, out, state["sk_ws"], state["sk_cnt"], prof, m, n, K, k,
                          plan["grid"], plan["cl"], plan["depth"])
    if r != 0:
        raise RuntimeError(f"sk3_run returned {r}")
    return out


def _sk6_plans(n, K):
    return [dict(p, kind="sk6") for p in _sk_plans(n, K) if p["depth"] == 2]


def _run_sk6(plan, layer, x, n, state):
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    r = _rtw_ext().sk6_run(state["sk6_w"][layer], x, out, state["sk6_ws"], state["sk6_cnt"], m, n, k, k,
                           plan["grid"], plan["cl"], plan["depth"])
    if r != 0:
        raise RuntimeError(f"sk6_run returned {r}")
    return out


def _sk_plans(n, K):
    """sk3 candidates: stream-K on all SMs and on whole tiles (ntile * floor(132 / ntile) CTAs), cluster split-K
    with the largest cluster that fits; issue depth unlimited (6) and 2."""
    ntile, nkc = n // 64, K // 256
    out = []
    grids = [132]
    if ntile <= 132:
        a = ntile * max(1, 132 // ntile)
        if a != 132:
            grids.append(a)
    for g in grids:
        out.append({"kind": "sk3", "grid": g, "cl": 0, "depth": 2})
    cls = [c for c in (2, 3, 4, 8) if ntile * c <= 132 and nkc >= c]
    if cls:
        c = cls[-1]
        out.append({"kind": "sk3", "grid": ntile * c, "cl": c, "depth": 2})
        out.append({"kind": "sk3", "grid": ntile * c, "cl": c, "depth": 3})
    return out


def _sk_profile(state, layer, m, plan):
    """One run with time stamps: per CTA start, first stage, consumers done, epilogue done (us from the first start)."""
    global SK_PROF
    dev = state["router"].device
    n = _out_features(layer, m)
    k = LAYERS[layer][1]
    x = torch.randn((m, k), device=dev).to(torch.bfloat16)
    G = plan["grid"]
    SK_PROF = torch.zeros((G * 8,), dtype=torch.int64, device=dev)
    flush_buf = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    try:
        for _ in range(3):
            flush_buf.sum()
            _run_sk(plan, layer, x, n, state)
        torch.cuda.synchronize()
        P = SK_PROF.view(G, 8).double().cpu()
    finally:
        SK_PROF = None
    t0 = float(P[:, 0].min())

    def st(c):
        v = (P[:, c] - t0) / 1000.0
        return f"{float(v.min()):.1f}/{float(v.median()):.1f}/{float(v.max()):.1f}"

    print(f"SK3 PROF {layer:9s} m={m:3d} {_tag(plan)}: start {st(0)} first {st(1)} cons_end {st(2)} epi_end {st(3)} | "
          f"partial pieces max {int(P[:, 4].max())} stages {int(P[:, 5].min())}-{int(P[:, 5].max())}", flush=True)


def _pj_cfgs(layer, m):
    nt = 0 if m <= 8 else (1 if m <= 16 else 2)
    if layer == "router":
        return [8 + nt]
    return [nt, 4 + nt]


def _run_pj(plan, x, n, state):
    w = state["pj_w"][plan["layer"]]
    return _pj_ext().pj_run(x, w, state["pj_ws"], state["pj_cnt"], n, plan["cfg"], NUM_SMS)


# ----------------------------------------------------------------------------------------------
# Launch plans
# ----------------------------------------------------------------------------------------------
NUM_SMS = 132
WS_FLOATS = 1 << 23   # 32 MB fp32 workspace
CNT_SLOTS = 1 << 14


def _bt_for(m):
    for bt in (16, 32, 64, 128):
        if m <= bt:
            return bt
    return 128


def _splits(n, m, k, bn, bt, bk, target):
    blocks = triton.cdiv(n, bn) * triton.cdiv(m, bt)
    chunks = k // bk
    s = max(1, round(target / blocks))
    return max(1, min(s, chunks // 2 if chunks >= 2 else 1))


def _make_plan(n, m, k, bn, bk, bt, warps, stages, target):
    s = _splits(n, m, k, bn, bt, bk, target)
    blocks_t, blocks_n = triton.cdiv(m, bt), triton.cdiv(n, bn)
    while s > 1 and blocks_t * s * n * bt > WS_FLOATS:  # keep the partials inside the workspace
        s //= 2
    if blocks_t * blocks_n > CNT_SLOTS:
        return {"kind": "cublas"}
    return {"kind": "triton", "BN": bn, "BK": bk, "BT": bt, "S": s, "warps": warps, "stages": stages}


SMEM_LIMIT = 200 * 1024  # stay well under the 227 KB per-block limit of sm_90


def _smem(plan, has_lo):
    """Shared memory of the software pipeline: one weight tile (two with hi + lo) and one x tile per stage."""
    per_stage = plan["BN"] * plan["BK"] * 2 * (2 if has_lo else 1) + plan["BT"] * plan["BK"] * 2
    return plan["stages"] * per_stage


def _candidates(layer, m, n, k):
    """Triton configs to try for one shape (the tuner adds cuBLAS)."""
    bt = _bt_for(m)
    out = []
    if layer == "router":
        if bt <= 32:
            out.append(_make_plan(n, m, k, 64, 128, bt, 4, 4, NUM_SMS))
            out.append(_make_plan(n, m, k, 64, 64, bt, 4, 6, 2 * NUM_SMS))
            out.append(_make_plan(n, m, k, 64, 128, bt, 4, 2, 2 * NUM_SMS))
            out.append(_make_plan(n, m, k, 128, 64, bt, 8, 4, NUM_SMS))
        else:
            out.append(_make_plan(n, m, k, 64, 64, 64, 4, 4, NUM_SMS))
            out.append(_make_plan(n, m, k, 128, 64, 64, 8, 4, NUM_SMS))
            out.append(_make_plan(n, m, k, 64, 64, 128, 8, 4, NUM_SMS))
    elif m <= 32:
        out.append(_make_plan(n, m, k, 128, 128, bt, 4, 4, NUM_SMS))
        out.append(_make_plan(n, m, k, 64, 128, bt, 4, 4, 2 * NUM_SMS))
        out.append(_make_plan(n, m, k, 128, 64, bt, 4, 6, 2 * NUM_SMS))
        out.append(_make_plan(n, m, k, 64, 256, bt, 4, 3, NUM_SMS))
    has_lo = layer == "router"
    return [p for p in out if p["kind"] == "triton" and k % p["BK"] == 0 and _smem(p, has_lo) <= SMEM_LIMIT]


def _default_plan(layer, m, n, k):
    if layer != "router" and m > 32:
        return {"kind": "cublas"}
    bt = _bt_for(m)
    if layer == "router":
        if bt > 32:
            return _make_plan(n, m, k, 64, 64, 64, 4, 4, NUM_SMS)
        return _make_plan(n, m, k, 64, 128, bt, 4, 4, NUM_SMS)
    return _make_plan(n, m, k, 64, 128, bt, 4, 4, 2 * NUM_SMS)


def _run_triton(plan, x, w, w2, n, state, out_f32):
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.float32 if out_f32 else torch.bfloat16, device=x.device)
    grid = (triton.cdiv(n, plan["BN"]), plan["S"], triton.cdiv(m, plan["BT"]))
    _skinny_kernel[grid](
        x, w, w2 if w2 is not None else w, out, state["ws"], state["cnt"],
        m, n, k, plan["S"],
        HAS_LO=w2 is not None, OUT_F32=out_f32,
        BN=plan["BN"], BT=plan["BT"], BK=plan["BK"], INTERP=_INTERP,
        num_warps=plan["warps"], num_stages=plan["stages"])
    return out


def _run(plan, layer, x, n, state):
    if plan["kind"] == "rt1":
        return _run_rt1(x, state)
    if plan["kind"] == "sk3":
        return _run_sk(plan, layer, x, n, state)
    if plan["kind"] == "sk6":
        return _run_sk6(plan, layer, x, n, state)
    if plan["kind"] == "sk4":
        return _run_sk4(plan, layer, x, n, state)
    if plan["kind"] == "pj":
        return _run_pj(plan, x, n, state)
    if plan["kind"] == "gvm":
        return _run_gvm(plan, layer, x, n, state)
    if plan["kind"] == "gvx":
        return _run_gvx(plan, layer, x, n, state)
    if plan["kind"] == "rtz":
        return _run_rtz(plan, x, state)
    if plan["kind"] == "skw":
        return _run_skw(plan, layer, x, n, state)
    if plan["kind"] == "wg3":
        return _run_wg3(plan, layer, x, n, state)
    if plan["kind"] == "rtw":
        return _run_rtw(plan, x, state)
    if plan["kind"] == "rg":
        return _run_rg(plan, x, state)
    if plan["kind"] == "gx":
        return _run_gx(plan, layer, x, n, state)
    if plan["kind"] == "rq":
        return _run_rq(plan, x, state)
    if plan["kind"] == "rq2":
        return _run_rq2(plan, x, state)
    if layer == "router":
        if plan["kind"] == "cublas":  # SGLang's own path, kept as a fallback candidate
            if x.shape[0] <= 8:
                return F.linear(x.float(), state["router"])
            acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
            return acc
        return _run_triton(plan, x, state["router_hi"], state["router_lo"], n, state, True)
    w = state["w"][layer]
    if plan["kind"] == "cublas":
        return F.linear(x, w[:n])
    return _run_triton(plan, x, w, None, n, state, False)


# ----------------------------------------------------------------------------------------------
# prepare(): repack and tune on the judge's GPU
# ----------------------------------------------------------------------------------------------
LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096),
          "router": (256, 8192)}
SCORED_M = (1, 8, 16, 32, 128, 256)


def _out_features(layer, m):
    if layer == "unpooler" and m <= 8:
        return 1024
    return LAYERS[layer][0]


def _time_us(fn, flush, reps=25):
    """Median CUDA-graph replay time after a read-only L2 flush, as the judge times it."""
    fn()
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(reps):
        flush()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        graph.replay()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0)
    del graph
    return statistics.median(times)


def _check_close(got, want, tol):
    err = float((got.float() - want.float()).norm() / want.float().norm().clamp(min=1e-12))
    return err <= tol, err


def _tune(state):
    dev = state["router"].device
    flush_buf = torch.ones(64 << 20, dtype=torch.float32, device=dev)  # 256 MB > 50 MB L2
    flush = lambda: flush_buf.sum()  # noqa: E731  read-only flush, as the judge does
    gen = torch.Generator(device=dev).manual_seed(1234)
    plans = {}
    lines = []
    for layer, (n_full, k) in LAYERS.items():
        for m in SCORED_M:
            n = _out_features(layer, m)
            x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)
            ref = _run({"kind": "cublas"}, layer, x, n, state)
            cands = list(_candidates(layer, m, n, k))
            if m <= 32 and state.get("sk_ok"):
                cands += _sk_plans(n, 2 * k if layer == "router" else k)
            if m <= 32 and state.get("sk6_ok") and layer != "router":
                cands += _sk6_plans(n, k)
            if m <= 32 and state.get("sk4_ok") and layer in state["cw"]:
                cands += _sk4_plans(n, k)
            if m <= 32 and state.get("gvm_ok"):
                cands += _gvm_plans(layer, m, n, k)
            if m <= 8 and state.get("gvx_ok"):
                cands += _gvx_plans(layer, m, n, k)
            if state.get("rtw_ok"):
                cands += _rtw_plans(layer, m, n, k)
                cands += _rtz_plans(layer, m, n, k)
                if state.get("rq_ok"):
                    cands += _rq_plans(layer, m, n, k)
                    cands += _rq2_plans(layer, m, n, k)
                cands += _skw_plans(layer, m, n, k)
                if state.get("wg3_ok"):
                    cands += _wg3_plans(layer, m, n, k)
                if state.get("rg_ok"):
                    cands += _rg_plans(layer, m, n, k)
                if state.get("gx_ok"):
                    cands += _gx_plans(layer, m, n, k)
            if layer != "router":
                cands.append({"kind": "cublas"})
            else:
                cands.append({"kind": "cublas"})
                if m <= 8 and state.get("rt_ok"):
                    cands.append({"kind": "rt1"})
            best, best_t, row = None, float("inf"), []
            timed = []
            for plan in cands:
                try:
                    got = _run(plan, layer, x, n, state)
                    ok, err = _check_close(got, ref, 5e-5 if layer == "router" else 5e-3)
                    if plan["kind"] in ("sk3", "sk4"):
                        torch.cuda.synchronize()
                        if float(state["sk_ws"].abs().sum()) != 0.0 or int(state["sk_cnt"].abs().sum()) != 0:
                            ok = False
                            state["sk_ws"].zero_()
                            state["sk_cnt"].zero_()
                    if plan["kind"] == "rg":
                        torch.cuda.synchronize()
                        rb = [int(v) for v in state["rg_bar"][:4].tolist()]
                        if rb[0] % 128 != 0 or rb[2] % 128 != 0 or rb[3] * 32 != rb[2]:
                            ok = False
                    if plan["kind"] == "sk6":
                        torch.cuda.synchronize()
                        if float(state["sk6_ws"].abs().sum()) != 0.0 or int(state["sk6_cnt"].abs().sum()) != 0:
                            ok = False
                            state["sk6_ws"].zero_()
                            state["sk6_cnt"].zero_()
                    if plan["kind"] == "rq":
                        torch.cuda.synchronize()
                        tt = (m + 127) // 128
                        s0 = 8 * (plan["slot"] * 2 + tt - 1)
                        ck = [int(v) for v in state["rq_cnt"][s0:s0 + 2].tolist()]
                        if ck[1] * (tt * 4 * plan["S"] // 2) != ck[0] * plan["GZ"]:
                            ok = False
                    if plan["kind"] == "rq2":
                        torch.cuda.synchronize()
                        tt = (m + 127) // 128
                        s0 = 8 * (plan["slot"] * 2 + tt - 1)
                        ck = [int(v) for v in state["rq2_cnt"][s0:s0 + 2].tolist()]
                        if ck[1] * (tt * 4 * plan["S"]) != ck[0] * plan["GZ"]:
                            ok = False
                    if plan["kind"] == "rtw":
                        torch.cuda.synchronize()
                        if int(state["rtw_cnt"].abs().sum()) != 0:
                            ok = False
                            state["rtw_cnt"].zero_()
                    if plan["kind"] == "pj":
                        torch.cuda.synchronize()
                        if float(state["pj_ws"].abs().sum()) != 0.0 or int(state["pj_cnt"].abs().sum()) != 0:
                            ok = False
                            state["pj_ws"].zero_()
                            state["pj_cnt"].zero_()
                    if not ok:
                        row.append(f"{_tag(plan)}=BAD({err:.1e})")
                        continue
                    t = _time_us(lambda: _run(plan, layer, x, n, state), flush)
                except Exception as exc:  # a config that fails to compile or launch is skipped
                    row.append(f"{_tag(plan)}=ERR({type(exc).__name__})")
                    continue
                row.append(f"{_tag(plan)}={t:.1f}")
                timed.append((t, plan))
                if plan["kind"] == "wg3" and t < WG5_BEST.get((layer, m), (float("inf"),))[0]:
                    WG5_BEST[(layer, m)] = (t, plan)
                if plan["kind"] == "sk3":
                    sb = state.setdefault("sk_best_t", {})
                    if t < sb.get((layer, m), float("inf")):
                        sb[(layer, m)] = t
                        state.setdefault("sk_best", {})[(layer, m)] = plan
                if t < best_t * 0.995 or (plan["kind"] == "cublas" and t <= best_t * 1.0):
                    best, best_t = plan, t
            refined = ""
            if len(timed) > 1:
                # the close candidates again, 4 rounds in rotating order: the pick is the lowest median
                bt0 = min(tt for tt, _ in timed)
                surv = [pl for tt, pl in sorted(timed, key=lambda z: z[0]) if tt <= bt0 * 1.06][:6]
                if len(surv) > 1:
                    samples = [[tt for tt, pl in timed if pl is s][0:1] for s in surv]
                    for rnd in range(4):
                        for i in list(range(rnd % len(surv), len(surv))) + list(range(0, rnd % len(surv))):
                            try:
                                samples[i].append(_time_us(lambda: _run(surv[i], layer, x, n, state), flush))
                            except Exception:
                                samples[i].append(float("inf"))
                    meds = [statistics.median(sm_) for sm_ in samples]
                    ib = min(range(len(surv)), key=lambda i: meds[i])
                    best, best_t = surv[ib], meds[ib]
                    refined = " || " + " ".join(f"{_tag(pl)}~{md:.2f}" for pl, md in zip(surv, meds))
            if best is None:
                best = _default_plan(layer, m, n, k) if layer == "router" else {"kind": "cublas"}
            plans[(layer, m)] = best
            def _tkey(s):
                try:
                    return float(s.rsplit("=", 1)[1])
                except ValueError:
                    return float("inf")
            row = sorted(row, key=_tkey)[:6]
            lines.append(f"TUNE {layer:9s} m={m:3d} pick={_tag(best)} | " + " ".join(row) + refined)
    del flush_buf
    for ln in lines:
        print(ln)
    return plans


def _tag(plan):
    if plan["kind"] == "cublas":
        return "cublas"
    if plan["kind"] == "rt1":
        return "rt1"
    if plan["kind"] == "sk3":
        return f"sk3g{plan['grid']}c{plan['cl']}d{plan['depth']}"
    if plan["kind"] == "sk6":
        return f"sk6g{plan['grid']}c{plan['cl']}d{plan['depth']}"
    if plan["kind"] == "sk4":
        return f"sk4{'x' if plan.get('flags', 0) & 1 else ''}g{plan['grid']}c{plan['cl']}d{plan['depth']}"
    if plan["kind"] == "pj":
        return f"pj{plan['cfg']}"
    if plan["kind"] == "wg3":
        bn, nw, nx, cl2 = WG5_CFGS[plan["cfg"]]
        return f"wg5n{bn}s{plan['S']}d{plan['depth']}{'c' if cl2 else ''}"
    if plan["kind"] == "skw":
        nt, mw, cl = SKW_CFGS[plan["cfg"]]
        return f"skw{plan['cfg']}n{nt}m{mw}c{cl}"
    if plan["kind"] == "rg":
        return f"rg{plan['ver']}e{plan['ea']}m{plan['mode']}" + (f"b{plan['bmode']}" if plan["ver"] == 3 else "")
    if plan["kind"] == "gx":
        return f"gx{plan['R']}m{plan['mode']}"
    if plan["kind"] == "rq":
        return f"rq{plan['S']}z{plan['GZ']}"
    if plan["kind"] == "rq2":
        return f"rq2s{plan['S']}z{plan['GZ']}n{plan['NS']}"
    if plan["kind"] == "rtz":
        cl, ne, nm = RTZ_CFGS[plan["cfg"]]
        return f"rtz{plan['cfg']}c{cl}e{ne}m{nm}"
    if plan["kind"] == "rtw":
        mt, cl, kc = RTW_CFGS[plan["cfg"]]
        return f"rtw{plan['cfg']}m{mt}c{cl}k{kc}"
    if plan["kind"] == "gvx":
        rows, kk, maxm, f32w = GVX_CFGS[plan["cfg"]]
        return f"gvx{plan['cfg']}r{rows}m{maxm}"
    if plan["kind"] == "gvm":
        mtl, ntk, cl, kc, hilo = GVM_CFGS[plan["cfg"]]
        return f"gvm{plan['cfg']}r{8 * mtl if hilo else 16 * mtl}c{cl}"
    return f"t{plan['BN']}x{plan['BK']}b{plan['BT']}s{plan['S']}w{plan['warps']}p{plan['stages']}"


def prepare(weights: Weights):
    state = {"w": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")}}
    router = weights["router"].contiguous()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router"] = router
    state["router_hi"] = hi.contiguous()
    state["router_lo"] = lo.contiguous()
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    dev = router.device
    state["ws"] = torch.empty(WS_FLOATS, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(CNT_SLOTS, dtype=torch.int32, device=dev)
    state["plans"] = {}
    state["pj_ok"] = False
    if dev.type == "cuda" and not _INTERP:
        try:
            state["pj_w"] = {name: _pack_pj(state["w"][name]) for name in ("qkv_gate", "o", "pooler", "unpooler")}
            state["pj_w"]["router"] = _pack_pj_lo(router.float())
            state["pj_ws"] = torch.zeros((32 * 8192,), dtype=torch.float32, device=dev)
            state["pj_cnt"] = torch.zeros((64,), dtype=torch.int32, device=dev)
            state["pj_ok"] = False   # pj (v2) is never faster: not compiled
        except Exception as exc:
            print(f"PJ setup failed: {type(exc).__name__}: {str(exc)[-2000:]}")
        try:
            state["sk_w"] = {name: _sk_pack(state["w"][name]) for name in ("qkv_gate", "o", "pooler", "unpooler")}
            state["sk_w"]["router"] = _sk_pack(torch.cat([hi, lo], dim=1).contiguous())
            state["sk_ws"] = torch.zeros((8192 * 32,), dtype=torch.float32, device=dev)
            state["sk_cnt"] = torch.zeros((256,), dtype=torch.int32, device=dev)
            state["sk_noprof"] = torch.zeros((0,), dtype=torch.int64, device=dev)
            _sk_ext()
            state["sk_ok"] = True
            try:
                state["cw"] = {}
                for name in ("qkv_gate", "o", "pooler", "unpooler"):
                    enc = cw_encode(state["w"][name])
                    if enc["ok"]:
                        state["cw"][name] = enc
                    print(f"CW {name}: bases {sorted(set(enc['base_t'].tolist()))} escapes {enc['nesc']} "
                          f"({enc['nesc'] / state['w'][name].numel():.1e}) max per stage {enc['maxesc']} "
                          f"bytes {enc['stages'].numel() / 1e6:.1f} MB{'' if enc['ok'] else ' NOT USED'}", flush=True)
                state["sk4_ok"] = True
            except Exception as exc:
                print(f"CW setup failed: {type(exc).__name__}: {str(exc)[-2000:]}", flush=True)
        except Exception as exc:
            print(f"SK3 setup failed: {type(exc).__name__}: {str(exc)[-3000:]}", flush=True)
        try:
            _gvx_ext()
            state["gvx_ok"] = True
        except Exception as exc:
            print(f"GVX setup failed: {type(exc).__name__}: {str(exc)[-3000:]}", flush=True)
        try:
            _gvm_ext()
            state["gvm_ok"] = True
        except Exception as exc:
            print(f"GVM setup failed: {type(exc).__name__}: {str(exc)[-3000:]}", flush=True)
        try:
            state["rtw_ws"] = torch.zeros((4 * 32 * 256 * 64,), dtype=torch.float32, device=dev)
            state["rtw_cnt"] = torch.zeros((64,), dtype=torch.int32, device=dev)
            _rtw_ext()
            state["rtw_ok"] = True
            state["router_cat"] = torch.cat([state["router_hi"], state["router_lo"]], dim=1).contiguous()
            state["wg3_ws"] = torch.empty((_wg3_ws_floats() + 1024,), dtype=torch.float32, device=dev)
            state["wg3_cnt"] = torch.zeros((4096 * WG3_SLOT_INTS,), dtype=torch.int32, device=dev)
            state["wg3_noprof"] = torch.zeros((0,), dtype=torch.int64, device=dev)
            state["wg4p"] = {}
            for name in ("qkv_gate", "o", "pooler", "unpooler", "router"):
                wsrc = state["router_cat"] if name == "router" else state["w"][name]
                for bn in sorted({c[0] for c in WG5_CFGS}):
                    if name == "router" and bn != 128:
                        continue
                    state["wg4p"][(name, bn)] = wg4_pack(wsrc, bn)
            state["wg3_ok"] = True
            state["rg_w"] = {ea: rg_pack(state["router_hi"], state["router_lo"], ea)
                             for ea in sorted({v[1] for v in RG_VARIANTS})}
            state["rg_bar"] = torch.zeros((64,), dtype=torch.int32, device=dev)
            state["rg_ok"] = True
            state["gx_w"] = {}
            for (name, n_, k_), (_, Rs) in GX_SHAPES.items():
                for R in Rs:
                    state["gx_w"][(name, R)] = gx_pack(state["w"][name][:n_], R)
            state["gx_ok"] = True
            state["rq_cnt"] = torch.zeros((8 * 2 * max(1, len(RQ_VARIANTS)),), dtype=torch.int32, device=dev)
            state["rq2_cnt"] = torch.zeros((8 * 2 * max(1, len(RQ2_VARIANTS)),), dtype=torch.int32, device=dev)
            state["rq_ok"] = True
            try:
                state["sk6_w"] = {name: wg4_pack(state["w"][name], 64) for name in ("qkv_gate", "o", "pooler",
                                                                                    "unpooler")}
                state["sk6_ws"] = torch.zeros((8192 * 32,), dtype=torch.float32, device=dev)
                state["sk6_cnt"] = torch.zeros((256,), dtype=torch.int32, device=dev)
                state["sk6_ok"] = True
            except Exception as exc:
                print(f"SK6 setup failed: {type(exc).__name__}: {exc}", flush=True)
        except Exception as exc:
            print(f"RTW setup failed: {type(exc).__name__}: {str(exc)[-3000:]}", flush=True)
        try:
            _rt_ext()
            state["rt_ok"] = True
        except Exception as exc:
            print(f"RT setup failed: {type(exc).__name__}: {str(exc)[-3000:]}", flush=True)
        state["plans"] = _tune(state)
        torch.cuda.synchronize()
        for (layer, m), plan in sorted(state["plans"].items()):
            if plan["kind"] == "wg3":
                try:
                    _wg3_profile(state, layer, m, plan)
                except Exception as exc:
                    print(f"WG3 PROF {layer} m={m} failed: {type(exc).__name__}: {exc}", flush=True)
        if False and state.get("sk_ok"):
            for layer in LAYERS:
                for m in (1, 8, 16, 32):
                    n = _out_features(layer, m)
                    K = 2 * LAYERS[layer][1] if layer == "router" else LAYERS[layer][1]
                    plans = _sk_plans(n, K)
                    best = state.get("sk_best", {}).get((layer, m))
                    for plan in ([best] if best else []) + [pl for pl in plans if pl["depth"] == 6]:
                        try:
                            _sk_profile(state, layer, m, plan)
                        except Exception as exc:
                            print(f"SK3 PROF {layer} m={m} failed: {type(exc).__name__}: {exc}", flush=True)
    return state


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    x = data["x"].contiguous()
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    plan = state["plans"].get((layer, m))
    if plan is None and m <= 256:
        m2 = min(v for v in SCORED_M if v >= m)
        plan = state["plans"].get((layer, m2))
        if plan is not None and (layer == "unpooler" and (m <= 8) != (m2 <= 8)):
            plan = None   # the unpooler output width changes at 8 tokens
    if plan is None:
        plan = _default_plan(layer, m, n, k)
    try:
        return _run(plan, layer, x, n, state)
    except RuntimeError:   # a custom launcher refused (host-side check): the default path
        return _run(_default_plan(layer, m, n, k), layer, x, n, state)
