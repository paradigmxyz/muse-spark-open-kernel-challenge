# okc: problem=muse_bf16_proj
"""sub_v40 (projw3 round 4, Oct 29) = sub_v39 + lib/proj_m128 FIX8 (chenwainuo's per-thread staged escape cursor,
Apache-2.0, chenwainuo/okc@3d418e1 muse_bf16_proj/submission.py#L5249) in place of FIX7 at the six rq shapes.
sub_v39 (projw3, Oct 29) = sub_v38a + lib/proj_m128 FIX7 (escape patches built off the critical path) at the six rq
shapes, REDG2 at qkv m128, unpooler m32 moved from rq to lib/proj_m128 (ST6 KS2). Picks: M128_PICKS_W3.
sub_v38a (projw2, Oct 28 night) = sub_v37e2 + qkv/pooler m32 on lib/proj_m128 ST6 FIX2 REDG2.
sub_v37 (winners lane projw, Oct 28) = sub_v36 + unpooler m128 on rq s4s5hze KS2 + o m256 pinned nvjet 256x64 (cuBLASLt).
sub_v36 (lane proj, Oct 27) = sub_v35 with every extension build on a thread pool (lib/proj_bgbuild.py; same kernels).
sub_v35 (lane proj, Oct 27) = sub_v33 + chenwainuo rr at router m1 (lib/proj_cw_gv.py; its gv lost at o m1/m8); the cw
builds start on threads at import (overlapping our import-time builds).
sub_v33 (lane proj, Oct 27) = sub_v32 + chenwainuo rq (lib/proj_cw.py verbatim, Apache-2.0; picks in lib/proj_cw_rq.py)
at qkv m32/m128, pooler m32/m128, unpooler m32 (paired fresh vs v31: prof/cw/).
sub_v32 (coordinator, Oct 27) = sub_v31 + pooler m1/m8 on Nathen dd cpssm depth 2 (agent sw) + rd2 (1,1,8,2,1,1,4,2) at o m1/m8.
sub_v31 (lane proj-1027f, Oct 27) = sub_v30 + lib/proj_rd XS 9 at qkv m32 (next unit's x loaded right after this unit's
MMAs; BEAM N11, lab/prof/n11_*.txt).
sub_v30 (lane proj-1027e, Oct 27) = sub_v29 + lib/proj_rd rd2 (per-lane escape slots folded into the decode's T; qkv m16
also x through a per-warp cp.async smem ring, ST 2) at qkv m1/m8/m16 and o m16 (BEAM N10, lab/prof/n10_*.txt).
sub_v29 (lane proj, Oct 26) = sub_v28 + Nathen cpssm at pooler/unpooler m=16 and m32w at unpooler m=32. Official check 1.531x
[1.508, 1.554] (ab37e663b1364129); paired vs v26 +2.54% (prof/nathen/h2h_v26_v29.txt); extreme + soak clean.
sub_v28 (lane proj, Oct 26) = sub_v26 + Nathen v18 kernels (lib/proj_nf.py, MIT) at router m=1/8/16/128/256,
unpooler m=1/8, qkv m=128, o m=32/128 (see the section at the end).
sub_v26 (lane proj, Oct 25) = sub_v25 + proj_rd at qkv m=32 (x loaded at use, XS 2: raw 17.28 -> 16.22) and router
m=2..8 (FP32 hi/lo units, 16-CTA cluster split-K: 9.31 -> 8.74); prof/nathen/rd_sweep_xs2.txt, rd_sweep_router.txt.
sub_v25 (lane proj, Oct 25) = sub_v24 + proj_rd at unpooler m=16 (2,2,4,16,1,2) and pooler m=16 (2,1,8,16,1,2)
(lab/rd_sweep.py raw us ours -> rd: unpooler 19.50 -> 18.35, pooler 19.20 -> 18.83; prof/nathen/rd_sweep_cp.txt).
sub_v24 (lane proj, Oct 25) = sub_v23 + lib/proj_rd.py (register-direct 12-bit GEMV, cluster split-K, exact
in-register escape patches; mechanism from Nathen v18) at qkv m=1/8/16, pooler m=1/8, o m=1/8/16.
sub_v23 (lane proj, Oct 25) = sub_v22 made exact for every finite input (lab/extreme_check.py): router hi/lo via
lib router_hilo (hi clamped to +-bf16 max; v22 gave NaN for |w| > 3.396e38 at router m>=8) and pooler m=1 back on rb32s5
(XOR-patched 12-bit; proj_sf g12 re-added escapes as fp32 deltas after a decoded in-window value: rel err 1.0 when x
is huge on a tiny-weight column).
sub_v22 (lane proj, Oct 25) = sub_v21 + pinned cuBLASLt algorithms (lib/proj_lt.py) at pooler/unpooler m=128/256 and qkv
m=256 (exhaustive search, muse_bf16_proj/lab/lt_search.py; mechanism from NathenFernandes/muse-bf16-proj, MIT).
sub_v21 (lane proj, Oct 24 night) = sub_v20 + qkv m=65..128 on lib skc cfg 4 (KB1, 8+8 ring; paired -0.19 us raw).
sub_v20 (lane-1026) = sub_v19 + router m=129..256 on router_prs (2 token tiles x G=8, 8-way reds; -0.2..-0.4 us raw).
sub_v19 (lane-1026) = sub_v18 + router m=33..128 on router_prs (2 consumer WGs, 16-way reds; -0.52 us raw at m=128).
sub_v18 (lane-1026) = sub_v17 + router m=2..32 on lib router_prs (swapped operands, half the red volume).
sub_v17 (lane-1025) = sub_v15 + router m=129-256 on lib prz token-tiled (128, 4, 16): half the red.add volume
(H200 paired raw 13.3 vs 14.5 us; BEAM 26). Candidates for okc-lab: SGLang's call, plain torch, a Triton split-K GEMM grid, and a CUDA
mma.sync GEMV-style kernel over pre-packed weight fragments (see _CUDA_SRC).

The Triton kernel splits K across programs and reduces in the same launch: each split writes its
fp32 partial to a workspace and bumps a per-tile counter; the last split to arrive sums the
partials, stores the output, and resets the counter for the next graph replay (no memset node,
no separate reduce kernel, unlike cuBLAS's splitKreduce)."""

from typing import TypedDict

import torch
# ---- begin lib/proj_bgbuild.py (bundled from okc/lib) ----
# lib/proj_bgbuild.py (lane proj, Oct 27): run extension builds on a thread pool so a file's builds overlap instead of
# running one after another at import (cold compile was ~374 s of serial nvcc in proj sub_v35). bg_build(fn) submits fn
# (a load_inline call) and returns a proxy: attribute access waits for the module. Build errors surface at first use
# (no silent None). Included by every proj lib that builds at import; the bundler includes it once.
import concurrent.futures as _bgb_cf

_BGB_POOL = _bgb_cf.ThreadPoolExecutor(12)


class BgExt:
    def __init__(self, fn):
        self._bgb_f = _BGB_POOL.submit(fn)

    def __getattr__(self, name):
        if name.startswith("_bgb_"):
            raise AttributeError(name)
        return getattr(self._bgb_f.result(), name)


def bg_build(fn):
    return BgExt(fn)
# ---- end lib/proj_bgbuild.py ----
import torch.nn.functional as F
import triton
import triton.language as tl
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

# ---- lane proj (Oct 27): chenwainuo libs first, so their extension builds run on threads beside our import-time builds.
# ---- begin lib/proj_cw.py (bundled from okc/lib) ----
# lib/proj_cw.py: chenwainuo's projections release gv-predxor-v2-501d901db8ee
# (https://github.com/chenwainuo/okc/blob/e2b6f051b5ccda61e3413c36ba12fdf230509309/results/proj-rsi/releases/gv-predxor-v2-501d901db8ee/submission.py, sha256 501d901db8eeb0a7547191fbd1e2df2e7c3132b31ac974355dd5bf811d232ab9).
# Copyright (c) 2026 chenwainuo, licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Regenerate: python3 muse_bf16_proj/lab/cw_mk_lib.py
# Modified by okc only by prefixing the 156 top-level names it defines with `_cw_` so it
# bundles beside our kernels; the okc problem tag line is dropped. Used via lib/proj_cw_rq.py.
"""Stream-K skinny GEMM: out[m, n] = x @ W[:n].T for m <= 32 (and the router at any m).
W is repacked into mma.sync A-fragment order (2 KB contiguous per warp per 64-wide K chunk); every warp streams an
equal contiguous range of (tile, chunk) units; tiles split across warps meet through fp32 atomics and the last
arriver writes the output. The FP32 router runs as a BF16 hi + lo pair with FP32 accumulation.
v13/v14: up to 32 tokens, the BF16 projections and the router (12-bit hi + lo) run a register-direct GEMV on losslessly 12-bit-packed weights (see GVCU),
launch geometry picked per shape in prepare() by timing against the v12 path.
pw11 ("gvx"): r6-c12 unchanged (every r6 path is still baked and kept as the per-shape baseline "r6"), plus gv geometries
with 64-144 rows per CTA (x fetched once per 128 rows instead of once per 16) and a cross-CTA K split of 2/4/8, reduced
either through cluster DSMEM (path suffix a, r6's own S > 1 epilogue) or through an fp32 workspace + last-arriving CTA
(suffix b, V bit 2, no cluster); suffix -s = x in a shared-memory slab instead of through L1; the router gets the
12-bit codec on both hi and lo. Each new path is validated (one-hot x8 exact, random rows) and timed against the r6
choice in a second bake (BAKE / PICK lines); kernel_fn takes the pw11 pick when it exists, else r6's dispatch.
pw12: the same gv kernel with W streamed through a private per-warp cp.async.bulk smem ring (V bit 3, paths gb-*);
decode, mma, escapes, reduction and epilogue unchanged. PROBE gvbulk lines compare it with r6 on pooler m=1.
pw18 (= pw17 with codec E v3): r6 unchanged (its 12-bit paths, bake and dispatch are SASS-identical) plus codec E paths
(gv FMT 4, "ge-*"). The code length is fixed by a code's first 3 bits (LOP3 + PRMT on an 8-byte table), so the per-lane
bit-position chain has no memory access. The exponent pair value comes from a 256-entry smem LUT (single or lane-replicated)
off the chain. There are 1, 2 or 4 independent substreams per lane, and refill words come through a conflict-free
[substream][slot][lane] 4 B cp.async ring and are prefetched. 11.07 / 11.17 / 11.32 bits/weight (K 1 / 2 / 4) against 12
(proj_rsi/tools/CODEC_E_LAYOUT.md v3). Each pack is proven bit-exact by the reference unpacker before any E kernel runs. Each
path is validated like every second-bake path and timed against r6's pick (BAKE / PICK). PROBE ecod lines time the best E path
against r6 on pooler m=1 and m=16, alternated.
pw29: pw23 plus wgmma router paths at m = 128 / 256 (rwk, its own sm_90a extension), baked against pw23's rs / rp / rv
paths and r6's cuBLASLt path.
pw31 (scored merge): pw27h (P1: flag-zeroed split-K router m = 8/16/32 and unpooler m <= 8 on r6's gv, rr6 at router
m = 1) + pw29h (wgmma split-K router m = 128 / 256 with self-zeroing); the two regions are disjoint (3-way merge on pw23).
pw34 = pw33 + rs128 (audits/m128-plan.md): pw23 unchanged plus a swap-AB register-A split-K wgmma kernel for m exactly 128 / 256 on the
pooler, qkv_gate, unpooler and o layers: 128 W rows x all tokens per CTA, two math warpgroups decode the lossless 12-bit
pack (pw10 _pack_nat + _c12, re-blocked to 12 KB per 128-row k64 stage) into wgmma A registers, x is the smem B operand
(2D TMA, SW128), one full barrier per ring slot shared by a W bulk lane and an x TMA lane, K split over KS CTAs on a
one-wave grid, partials summed by cp.reduce.async.bulk.tensor bf16 add into out, which the kernel zeroes itself (each
CTA its slice, release counter, polled off the critical path; no memset node, no cluster). Built in a background thread
during r6's phase; BAKE / PICK lines time it against r6's own path per (layer, m); any failure leaves r6's choices."""
from typing import TypedDict
import time
import torch
_cw__T0 = time.time()
from torch.utils.cpp_extension import load_inline


class _cw_Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor


class _cw_Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class _cw_Inputs(TypedDict):
    x: torch.Tensor
    config: _cw_Config


_cw_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef WPC
#define WPC 16
#endif
#ifndef V7
#define V7 0
#endif
#ifndef RSN
#define RSN 2
#endif
#ifndef CUN
#define CUN 2
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define TMA 1
#else
#define TMA 0
#endif

__device__ __forceinline__ void mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 lds(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
__device__ __forceinline__ void mbinit(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mbwait(uint32_t b, uint32_t ph) {
#if TMA
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(b), "r"(ph) : "memory");
#else
  asm volatile("{\n.reg .pred p;\nW: mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(b), "r"(ph) : "memory");
#endif
}
__device__ __forceinline__ void cp16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(g)); }

struct Q {
  const uint8_t* A; const uint8_t* A2; const __nv_bfloat16* x; void* out; float* ws; int* cnt;
  int M, N, K, MT, KC, TB, f32;
};

__device__ __forceinline__ void put(const Q& q, int tok, int row, float v) {
  if (q.f32) ((float*)q.out)[(size_t)tok * q.N + row] = v; else ((__nv_bfloat16*)q.out)[(size_t)tok * q.N + row] = __float2bfloat16(v);
}

// Each warp streams an equal contiguous range of (tile, unit) work through its own RS-deep TMA ring; a unit is CU
// consecutive 64-wide K chunks (2 KB of A fragments each; the router's lo half rides along). Partial tiles are
// summed with fp32 red.add into ws; a PDL-launched finalize kernel converts ws to the output and clears it.
template <int NT, bool HL, int RS, int CU>
__global__ void __launch_bounds__(WPC * 32, 1) skinny(Q q) {
  constexpr int SB = (HL ? 2 : 1) * CU * 2048;
  constexpr int CH = NT == 1 ? 4 : (NT == 2 ? 2 : 1);
  extern __shared__ __align__(128) uint8_t smem[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int W = gridDim.x * WPC, gw = blockIdx.x * WPC + wid;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + wid * RS * SB;
  const uint32_t bars = (uint32_t)__cvta_generic_to_shared(smem) + WPC * RS * SB + wid * RS * 8;
#if TMA
  if (lane < RS) mbinit(bars + lane * 8, 1);
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // let the finalize kernel get scheduled early
#else
  if (lane < RS) mbinit(bars + lane * 8, 32);
#endif
  __syncwarp();
  const int KU = q.KC / CU;
  const long long U = (long long)q.TB * q.MT * KU;
  const long long L0 = U * gw / W, Le = U * (gw + 1) / W;
  if (L0 >= Le) return;
  long long pu = L0;
  auto issue = [&](int slot) {
    if (pu < Le) {
      const long long tile = pu / KU; const int cu = (int)(pu - tile * KU), mt = (int)(tile % q.MT);
      const size_t off = ((size_t)mt * q.KC + cu * CU) * 2048;
      const uint32_t d = ring + slot * SB, bar = bars + slot * 8;
#if TMA
      if (lane == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "n"(SB) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(d), "l"(q.A + off), "n"(CU * 2048), "r"(bar) : "memory");
        if (HL) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(d + CU * 2048), "l"(q.A2 + off), "n"(CU * 2048), "r"(bar) : "memory");
      }
#else
#pragma unroll
      for (int k = 0; k < 4 * CU; k++) cp16(d + k * 512 + lane * 16, q.A + off + k * 512 + lane * 16);
      if (HL) {
#pragma unroll
        for (int k = 0; k < 4 * CU; k++) cp16(d + CU * 2048 + k * 512 + lane * 16, q.A2 + off + k * 512 + lane * 16);
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
#endif
    } else {
#if !TMA
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bars + slot * 8) : "memory");
#endif
    }
    pu++;
  };
#pragma unroll
  for (int i = 0; i < RS - 1; i++) issue(i);
  uint4 b0[NT][2], b1[NT][2];
  auto ldb = [&](long long cg, uint4 (&b)[NT][2]) {  // cg: global chunk index tile * KC + c
    const long long tile = cg / q.KC; const int c = (int)(cg - tile * q.KC), tb = (int)(tile / q.MT);
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const int tok = min(tb * 32 + n * 8 + g, q.M - 1);
      const uint4* xr = (const uint4*)(q.x + (size_t)tok * q.K) + t * 2 + c * 8;
      b[n][0] = __ldg(xr); b[n][1] = __ldg(xr + 1);
    }
  };
  const long long CE = Le * CU;  // chunk range end
  ldb(L0 * CU, b0);
  float acc[NT][CH][4];
  int qn = 0;
  long long u = L0;
  while (u < Le) {
    const long long tile = u / KU; const int u0 = (int)(u - tile * KU);
    const int u1 = (int)min((long long)KU, u0 + (Le - u));
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int h = 0; h < CH; h++) acc[n][h][0] = acc[n][h][1] = acc[n][h][2] = acc[n][h][3] = 0.f;
    for (int uu = u0; uu < u1; uu++, u++, qn++) {
      const int slot = qn % RS;
      mbwait(bars + slot * 8, (qn / RS) & 1);
      __syncwarp();
      issue((qn + RS - 1) % RS);
#pragma unroll
      for (int i = 0; i < CU; i++) {
        const long long cg = u * CU + i;
        if (cg + 1 < CE) ldb(cg + 1, b1);
        const uint32_t sa = ring + slot * SB + i * 2048 + lane * 16;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint4 a = lds(sa + j * 512);
          uint4 h; if (HL) h = lds(sa + CU * 2048 + j * 512);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint32_t* bb = (const uint32_t*)&b0[n][j >> 1];
            mma(acc[n][j % CH], a, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
            if (HL) mma(acc[n][(j + 1) % CH], h, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
          }
        }
#pragma unroll
        for (int n = 0; n < NT; n++) { b0[n][0] = b1[n][0]; b0[n][1] = b1[n][1]; }
      }
    }
    const int tb = (int)(tile / q.MT), mt = (int)(tile - (long long)tb * q.MT), row0 = mt * 16 + g, mrem = min(32, q.M - tb * 32);
    float* w = q.ws + (size_t)tb * 32 * q.N;
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float f[4];
#pragma unroll
      for (int i2 = 0; i2 < 4; i2++) { f[i2] = 0.f;
#pragma unroll
        for (int h = 0; h < CH; h++) f[i2] += acc[n][h][i2]; }
      const int tk = n * 8 + 2 * t;
      if (tk < mrem) { atomicAdd(w + (size_t)tk * q.N + row0, f[0]); atomicAdd(w + (size_t)tk * q.N + row0 + 8, f[2]); }
      if (tk + 1 < mrem) { atomicAdd(w + (size_t)(tk + 1) * q.N + row0, f[1]); atomicAdd(w + (size_t)(tk + 1) * q.N + row0 + 8, f[3]); }
    }
#if V7
    {  // the last warp to add into this tile writes it out and clears ws (no finalize kernel)
      auto wof = [&](long long uu) { return (int)(((uu + 1) * W - 1) / U); };  // warp streaming unit uu
      const long long t0u = tile * KU, t1u = t0u + KU - 1;
      const int nc = wof(t1u) - wof(t0u) + 1;
      __syncwarp();
      int last = 0;
      if (lane == 0) { int v; asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(v) : "l"(q.cnt + tile) : "memory"); last = v == nc - 1; }
      last = __shfl_sync(0xffffffffu, last, 0);
      if (last) {
        for (int e = lane; e < 16 * mrem; e += 32) {
          const int tok = e >> 4, row = mt * 16 + (e & 15);
          if (row < q.N) { float* wp = w + (size_t)tok * q.N + row; put(q, tb * 32 + tok, row, __ldcg(wp)); *wp = 0.f; }
        }
        if (lane == 0) q.cnt[tile] = 0;
      }
    }
#endif
  }
}

// ws (fp32 sums, [M][N]) -> out; ws cleared for the next call. Launched as a programmatic dependent.
__global__ void __launch_bounds__(256) fin(Q q) {
#if TMA
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  const int n4 = q.M * q.N / 4;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
    float4* p = (float4*)q.ws + i;
    const float4 v = __ldcg(p);
    *p = make_float4(0.f, 0.f, 0.f, 0.f);
    if (q.f32) ((float4*)q.out)[i] = v;
    else { __nv_bfloat162 o[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)}; ((uint2*)q.out)[i] = *(uint2*)o; }
  }
}

static int g_grid = 0;
template <int NT, bool HL> static void go(const Q& q, cudaStream_t st) {
  constexpr int RS = HL ? 3 : RSN, CU = HL ? 1 : CUN;
  const size_t sm = (size_t)WPC * RS * (HL ? 2 : 1) * CU * 2048 + WPC * RS * 8;
  static bool once = false;
  if (!once) { cudaFuncSetAttribute(skinny<NT, HL, RS, CU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); once = true; }
  skinny<NT, HL, RS, CU><<<g_grid, WPC * 32, sm, st>>>(q);
}
void run(torch::Tensor A, torch::Tensor A2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N) {
  if (!g_grid) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&g_grid, cudaDevAttrMultiProcessorCount, dev); }
  Q q;
  q.A = (const uint8_t*)A.data_ptr(); q.A2 = A2.numel() ? (const uint8_t*)A2.data_ptr() : nullptr;
  q.x = (const __nv_bfloat16*)x.data_ptr(); q.out = out.data_ptr(); q.ws = ws.data_ptr<float>(); q.cnt = cnt.data_ptr<int>();
  q.M = x.size(0); q.K = x.size(1); q.N = (int)N; q.MT = (int)((N + 15) / 16); q.KC = q.K / 64; q.TB = (q.M + 31) / 32;
  q.f32 = out.scalar_type() == torch::kFloat32;
  auto st = at::cuda::getCurrentCUDAStream();
  const int nt = q.M >= 32 ? 4 : (q.M + 7) / 8;
  if (q.A2) { if (nt <= 1) go<1, true>(q, st); else if (nt <= 2) go<2, true>(q, st); else go<4, true>(q, st); }
  else { if (nt <= 1) go<1, false>(q, st); else if (nt <= 2) go<2, false>(q, st); else go<4, false>(q, st); }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(std::min(g_grid * 4, (q.M * q.N / 4 + 255) / 256)); cfg.blockDim = dim3(256); cfg.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  static int major = 0; if (!major) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev); }
  cfg.attrs = at; cfg.numAttrs = major >= 9 ? 1 : 0;
  if (!V7) cudaLaunchKernelEx(&cfg, fin, q);
}

// ---------------------------------------------------------------- v6: deep per-CTA TMA ring (stream over 16 KB stages)
// A stage is 8 consecutive 2 KB units (one 16-row tile, 8 K chunks); CTA c streams stages [ST c / G, ST (c + 1) / G)
// through an NS-deep ring filled by a producer warp, so most of a CTA's bytes are in flight at once. Consumer warp w
// takes unit w of every stage; at a tile's end the 8 partials meet in smem, and a tile shared by CTAs is summed in
// ws with fp32 atomics, the last arriver writing the output.
#ifndef NSG
#define NSG 12
#endif
__device__ __forceinline__ void mbarrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
template <int NT, bool HL>
__global__ void __launch_bounds__(288, 1) gemv(Q q) {
  constexpr int SB = (HL ? 2 : 1) * 16384, NS = HL ? NSG / 2 : NSG, CH = NT == 1 ? 4 : (NT == 2 ? 2 : 1);
  extern __shared__ __align__(128) uint8_t smem[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t full = base + NS * SB, empty = full + NS * 8;
  float* red = (float*)(smem + NS * SB + NS * 16);
  if (threadIdx.x < NS) { mbinit(full + threadIdx.x * 8, TMA ? 1 : 32); mbinit(empty + threadIdx.x * 8, 8); }
#if TMA
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
  __syncthreads();
  const int SPT = q.KC / 8;  // stages per tile
  const int ST = q.MT * SPT, G = gridDim.x, c = blockIdx.x;
  const int s0 = (int)((long long)ST * c / G), s1 = (int)((long long)ST * (c + 1) / G);
  if (wid == 8) {  // producer
#if !TMA
    for (int i = s0; i < s1; i++) {
      const int k = i - s0, slot = k % NS;
      if (k >= NS) mbwait(empty + slot * 8, ((k / NS) - 1) & 1);
      for (int o = lane * 16; o < 16384; o += 512) {
        cp16(base + slot * SB + o, q.A + (size_t)i * 16384 + o);
        if (HL) cp16(base + slot * SB + 16384 + o, q.A2 + (size_t)i * 16384 + o);
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(full + slot * 8) : "memory");
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
    if (lane == 0) {
      for (int i = s0; i < s1 && TMA; i++) {
        const int k = i - s0, slot = k % NS;
        if (k >= NS) mbwait(empty + slot * 8, ((k / NS) - 1) & 1);
#if TMA
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(full + slot * 8), "n"(SB) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(base + slot * SB), "l"(q.A + (size_t)i * 16384), "n"(16384), "r"(full + slot * 8) : "memory");
        if (HL) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(base + slot * SB + 16384), "l"(q.A2 + (size_t)i * 16384), "n"(16384), "r"(full + slot * 8) : "memory");
#endif
      }
    }
    return;
  }
  const int tb = 0;
  float acc[NT][CH][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int h = 0; h < CH; h++) acc[n][h][0] = acc[n][h][1] = acc[n][h][2] = acc[n][h][3] = 0.f;
  uint4 b0[NT][2];
  auto ldb = [&](int i, uint4 (&b)[NT][2]) {
    const int ch = (i % SPT) * 8 + wid;
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const int tok = min(tb * 32 + n * 8 + g, q.M - 1);
      const uint4* xr = (const uint4*)(q.x + (size_t)tok * q.K) + t * 2 + ch * 8;
      b[n][0] = __ldg(xr); b[n][1] = __ldg(xr + 1);
    }
  };
  if (s0 < s1) ldb(s0, b0);
  for (int i = s0; i < s1; i++) {
    const int k = i - s0, slot = k % NS;
    uint4 b1[NT][2];
    if (i + 1 < s1) ldb(i + 1, b1);
    mbwait(full + slot * 8, (k / NS) & 1);
    const uint32_t sa = base + slot * SB + wid * 2048 + lane * 16;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint4 a = lds(sa + j * 512);
      uint4 h; if (HL) h = lds(sa + 16384 + j * 512);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint32_t* bb = (const uint32_t*)&b0[n][j >> 1];
        mma(acc[n][j % CH], a, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
        if (HL) mma(acc[n][(j + 1) % CH], h, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
      }
    }
    __syncwarp();
    if (lane == 0) mbarrive(empty + slot * 8);
#pragma unroll
    for (int n = 0; n < NT; n++) { b0[n][0] = b1[n][0]; b0[n][1] = b1[n][1]; }
    const int tile = i / SPT;
    if (i + 1 == s1 || (i + 1) % SPT == 0) {  // tile ends here (for this CTA): reduce the 8 warps' partials
#pragma unroll
      for (int n = 0; n < NT; n++) {
        float f[4];
#pragma unroll
        for (int i2 = 0; i2 < 4; i2++) { f[i2] = 0.f;
#pragma unroll
          for (int h = 0; h < CH; h++) f[i2] += acc[n][h][i2]; }
        ((float4*)red)[(n * 8 + wid) * 32 + lane] = make_float4(f[0], f[1], f[2], f[3]);
#pragma unroll
        for (int h = 0; h < CH; h++) acc[n][h][0] = acc[n][h][1] = acc[n][h][2] = acc[n][h][3] = 0.f;
      }
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      const int t0s = tile * SPT, t1s = t0s + SPT;
      const bool own = t0s >= s0 && t1s <= s1;
      const int row0 = tile * 16 + g;
      for (int n = wid; n < NT; n += 8) {
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int w2 = 0; w2 < 8; w2++) { const float4 v = ((float4*)red)[(n * 8 + w2) * 32 + lane]; sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w; }
        const int tk = n * 8 + 2 * t;
        const float fv[4] = {sum.x, sum.y, sum.z, sum.w};
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int tok = tk + (e & 1), row = row0 + (e >> 1) * 8;
          if (tok >= q.M || row >= q.N) continue;
          if (own) put(q, tok, row, fv[e]);
          else atomicAdd(q.ws + (size_t)tok * q.N + row, fv[e]);
        }
      }
      if (!own) {
        __threadfence();
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        __shared__ int lastf;
        if (threadIdx.x == 0) {
          auto cta = [&](int st2) { return (int)(((long long)(st2 + 1) * G - 1) / ST); };  // CTA streaming stage st2
          const int nc = cta(t1s - 1) - cta(t0s) + 1;
          lastf = atomicAdd(q.cnt + tile, 1) == nc - 1;
        }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        if (lastf) {
          __threadfence();
          for (int e = threadIdx.x; e < 16 * q.M; e += 256) {
            const int tok = e >> 4, row = tile * 16 + (e & 15);
            if (row < q.N) { float* wp = q.ws + (size_t)tok * q.N + row; put(q, tok, row, __ldcg(wp)); *wp = 0.f; }
          }
          if (threadIdx.x == 0) q.cnt[tile] = 0;
        }
      }
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
    }
  }
}
template <int NT, bool HL> static void go2(const Q& q, cudaStream_t st) {
  constexpr int NS = HL ? NSG / 2 : NSG;
  const size_t sm = (size_t)NS * (HL ? 32768 : 16384) + NS * 16 + 8 * 32 * 16 * NT;
  static bool once = false;
  if (!once) { cudaFuncSetAttribute(gemv<NT, HL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); once = true; }
  gemv<NT, HL><<<g_grid, 288, sm, st>>>(q);
}
void run2(torch::Tensor A, torch::Tensor A2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N) {
  if (!g_grid) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&g_grid, cudaDevAttrMultiProcessorCount, dev); }
  Q q;
  q.A = (const uint8_t*)A.data_ptr(); q.A2 = A2.numel() ? (const uint8_t*)A2.data_ptr() : nullptr;
  q.x = (const __nv_bfloat16*)x.data_ptr(); q.out = out.data_ptr(); q.ws = ws.data_ptr<float>(); q.cnt = cnt.data_ptr<int>();
  q.M = x.size(0); q.K = x.size(1); q.N = (int)N; q.MT = (int)((N + 15) / 16); q.KC = q.K / 64; q.TB = 1;
  q.f32 = out.scalar_type() == torch::kFloat32;
  auto st = at::cuda::getCurrentCUDAStream();
  const int nt = (q.M + 7) / 8;
  if (q.A2) { if (nt <= 1) go2<1, true>(q, st); else if (nt <= 2) go2<2, true>(q, st); else go2<4, true>(q, st); }
  else { if (nt <= 1) go2<1, false>(q, st); else if (nt <= 2) go2<2, false>(q, st); else go2<4, false>(q, st); }
}
// ---------------------------------------------------------------- router (N 256, K 8192, m <= 32)
// CTA (ks, mt) owns row tile mt and 16 consecutive 64-wide K chunks, one per warp. Every warp loads its hi + lo A
// fragments and its x chunk straight into registers in one round trip (64 KB per CTA in flight); the 16 warp partials
// meet in smem and the last of the KS CTAs on a tile sums their partials (no atomics on the output, no second kernel).
#define RPART (1 << 20)
#define RCNT 2048
__device__ __forceinline__ uint4 ldnc(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
template <int NT>
__global__ void __launch_bounds__(512, 1) rtr(Q q) {
  __shared__ float red[16 * 512];
  __shared__ int last;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int ks = blockIdx.x, mt = blockIdx.y, KS = gridDim.x, c = ks * 16 + w;
  const uint8_t* ah = q.A + ((size_t)mt * q.KC + c) * 2048 + lane * 16;
  const uint8_t* al = q.A2 + ((size_t)mt * q.KC + c) * 2048 + lane * 16;
  uint4 a[4], h[4], b[NT][2];
#pragma unroll
  for (int j = 0; j < 4; j++) { a[j] = ldnc(ah + j * 512); h[j] = ldnc(al + j * 512); }
#pragma unroll
  for (int n = 0; n < NT; n++) {
    const uint4* xr = (const uint4*)(q.x + (size_t)min(n * 8 + g, q.M - 1) * q.K + c * 64) + t * 2;
    b[n][0] = __ldg(xr); b[n][1] = __ldg(xr + 1);
  }
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const uint32_t* bb = (const uint32_t*)&b[n][j >> 1];
      mma(acc[n], a[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
      mma(acc[n], h[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
    }
#pragma unroll
  for (int n = 0; n < NT; n++) {
    float* r = red + w * 512 + g * 32 + n * 8 + 2 * t;
    *(float2*)r = make_float2(acc[n][0], acc[n][1]);
    *(float2*)(r + 8 * 32) = make_float2(acc[n][2], acc[n][3]);
  }
  __syncthreads();
  const int row = tid >> 5, tok = tid & 31;  // this thread's output (row of the tile, token)
  float s = 0.f;
  if (tok < NT * 8) {
#pragma unroll
    for (int ww = 0; ww < 16; ww++) s += red[ww * 512 + tid];
  }
  float* P = q.ws + RPART + (size_t)mt * KS * 512;
  P[ks * 512 + tid] = s;
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(q.cnt + RCNT + mt, 1) == KS - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  float tot = 0.f;
  for (int k2 = 0; k2 < KS; k2++) tot += __ldcg(P + k2 * 512 + tid);
  if (tok < q.M) ((float*)q.out)[(size_t)tok * q.N + mt * 16 + row] = tot;
  if (tid == 0) q.cnt[RCNT + mt] = 0;
}
void run3(torch::Tensor A, torch::Tensor A2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N) {
  Q q;
  q.A = (const uint8_t*)A.data_ptr(); q.A2 = (const uint8_t*)A2.data_ptr();
  q.x = (const __nv_bfloat16*)x.data_ptr(); q.out = out.data_ptr(); q.ws = ws.data_ptr<float>(); q.cnt = cnt.data_ptr<int>();
  q.M = x.size(0); q.K = x.size(1); q.N = (int)N; q.MT = (int)(N / 16); q.KC = q.K / 64; q.TB = 1; q.f32 = 1;
  const dim3 grid(q.KC / 16, q.MT);
  auto st = at::cuda::getCurrentCUDAStream();
  const int nt = (q.M + 7) / 8;
  if (nt <= 1) rtr<1><<<grid, 512, 0, st>>>(q); else if (nt <= 2) rtr<2><<<grid, 512, 0, st>>>(q); else rtr<4><<<grid, 512, 0, st>>>(q);
}
"""

# ---------------------------------------------------------------- v13/v14: register-direct swap-AB GEMV on 12-bit-packed BF16
# A unit is one 16-row tile x one 64-wide K chunk in mma.sync A-fragment order, per lane 3 x 16 B (c12) or 4 x 16 B (bf16):
# c12 keeps each value's low byte (exponent LSB + mantissa) and a nibble (sign + 3-bit offset of the upper 7 exponent bits
# from a per-matrix window); out-of-window values are fixed from a per-warp escape list (exact). FMT 2/3: the router's
# BF16 hi + lo pair (bf16 / c12), fp32 out. Warp (wr, wk) of CTA (bx, by) streams tiles (bx * WR + wr) * RT + j, chunks
# [(by * WK + wk) * KU, + KU) straight into registers; x comes from registers (XS 0) or a CTA-shared smem slab (XS 1);
# partials meet in smem, then across the S CTAs of a cluster through DSMEM (sm_90) or a last-arriver workspace (older GPUs).
_cw_GVCU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

struct G { const uint4* W; const uint4* W2; const __nv_bfloat16* x; void* out; const uint32_t* esc; float4* ws; int* cnt; int m, N, K, KC; uint32_t T0, T1, U0, U1; };

__device__ __forceinline__ uint4 gnc(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
template <int XP> __device__ __forceinline__ uint4 gxp(const void* p);  // pw16 x load policy (defined below)
__device__ __forceinline__ uint4 gx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
template <int XP> __device__ __forceinline__ uint4 gxp(const void* p) {
  uint4 v;
  if constexpr (XP == 1) asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  else if constexpr (XP == 2) asm volatile("ld.global.nc.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  else v = gx(p);
  return v;
}
__device__ __forceinline__ uint4 lds4(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void hmma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// V & 1 == 0: nibble v = offset of value v (byte-permute table T0:T1 = base .. base + 7), signs at bits 3, 11, 19, 27 (values 0-3)
// and 7, 15, 23, 31 (values 4-7): 11 ops / 8 values
__device__ __forceinline__ void dec0(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hl = prmt(T0, T1, cm) | ((C << 4) & 0x80808080u), hh = prmt(T0, T1, cm >> 16) | (C & 0x80808080u);
  a[0] = prmt(L0, hl, 0x5140); a[1] = prmt(L0, hl, 0x7362); a[2] = prmt(L1, hh, 0x5140); a[3] = prmt(L1, hh, 0x7362);
}
// V & 1 == 1: C byte i: bits 0-2 offset of value i, bit 7 its sign, bits 4-6 offset of value 4 + i, bit 3 the sign of value 4 + (i + 3) % 4,
// so (C & 0x87878787) + base and the same on C rotated by 4 are the high bytes of values 0-3 and 4-7 (window base <= 120)
__device__ __forceinline__ void dec1(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = prmt(L0, hl, 0x5140); a[1] = prmt(L0, hl, 0x7362); a[2] = prmt(L1, hh, 0x5140); a[3] = prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void sto(__nv_bfloat16* d, float v) { *d = __float2bfloat16(v); }
__device__ __forceinline__ void sto(float* d, float v) { *d = v; }
template <typename O>
__device__ __forceinline__ void emit(const G& p, int idx, int row0, float4 v, int MT) {
  const int l = idx & 31, r = idx >> 5, n = r % MT, row = row0 + (r / MT) * 16 + (l >> 2), tok = n * 8 + 2 * (l & 3);
  O* o = (O*)p.out + (size_t)tok * p.N + row;
  sto(o, v.x); sto(o + 8, v.z);
  if (tok + 1 < p.m) { sto(o + p.N, v.y); sto(o + p.N + 8, v.w); }
}
// pw27: split-K partial added into an output the caller zeroed (a memset node in the same graph); fp32 (router) or bf16
__device__ __forceinline__ void reda(float* d, float v) { atomicAdd(d, v); }
__device__ __forceinline__ void reda2(__nv_bfloat16* d, float a, float b) {  // native packed bf16x2 reduction (no return value)
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(d), "r"(*(const uint32_t*)&h) : "memory");
}
template <typename O>
__device__ __forceinline__ void redemit(const G& p, int idx, int row0, float4 v, int MT) {
  const int l = idx & 31, r = idx >> 5, n = r % MT, row = row0 + (r / MT) * 16 + (l >> 2), tok = n * 8 + 2 * (l & 3);
  O* o = (O*)p.out + (size_t)tok * p.N + row;
  if constexpr (std::is_same<O, float>::value) {
    reda(o, v.x); reda(o + 8, v.z);
    if (tok + 1 < p.m) { reda(o + p.N, v.y); reda(o + p.N + 8, v.w); }
  } else {  // bf16: rows (g, g+1) of lanes l, l ^ 4 (same tokens, same liveness) as one native packed bf16x2 red.add
    const unsigned am = __activemask();
    const float px = __shfl_xor_sync(am, v.x, 4), py = __shfl_xor_sync(am, v.y, 4), pz = __shfl_xor_sync(am, v.z, 4), pw = __shfl_xor_sync(am, v.w, 4);
    if (((l >> 2) & 1) == 0) {  // even row g: the pair starts at an even column (4-B aligned: row0 % 16 == 0, N even)
      reda2(o, v.x, px); reda2(o + 8, v.z, pz);
      if (tok + 1 < p.m) { reda2(o + p.N, v.y, py); reda2(o + p.N + 8, v.w, pw); }
    }
  }
}
__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
__device__ __forceinline__ bool live(int idx, int MT, int m) { return ((idx >> 5) % MT) * 8 + 2 * (idx & 3) < m; }

// ---- pw18: codec E v3, routine copied from proj_rsi/tools/codec_e.py CODEC_E_CUH ----
// ---- codec E v3 device decode (proj_rsi/tools/CODEC_E_LAYOUT.md v3) ------------------------------------------------
// K = 1, 2 or 4 independent substreams per lane; substream s owns steps j in [s*4/K, (s+1)*4/K) of every unit.
// Per lane and substream: lo, hi = 64-bit bit buffer (next code at bit 0 of lo); V = valid bits mod 128 (bits 8+ carry
// garbage from V -= len; only (V & 0x60) and (V & 31) are read); pb = bytes taken from the substream's lane stream;
// iss = words issued into the ring; nw = prefetched refill word.
// Code length: the first 3 bits of every code determine its length, so len = byte (lo & 7) of the 8-byte table (t0, t1):
// LOP3 + PRMT. The bit-position chain (LOP3 -> PRMT -> SHF) has no memory access. The value (both exponents) comes from
// lut[lo & 0xff] (LDS, off the chain); A = lop3(e, 0x807f807f, plane bytes, 0xb8) (bits 0-6 and 15 from the plane).
// Stream: per segment, K substream regions of P * 32 words; word q of lane l of substream s at soff + (s * P + q) * 32 + l
// (4 B pieces: coalesced 128 B per warp, padding to a word). Ring per warp and substream: ES = ED / K word slots x 32
// lanes ([s][slot][lane], 128 B per slot: one bank per lane, conflict-free); word q in slot q % ES.
// Per unit: ce_issue for each substream (NI = 4 / K predicated 4 B cp.async), one commit_group, wait_group(2) (the
// prologue issues 3 rounds); then ce_unit. A substream's first refill word of the unit is read after the wait, the
// others are prefetched one step ahead (same landed set, no issue in between).
struct CeS { uint32_t lo, hi, V, pb, iss, nw; };
__device__ __forceinline__ uint32_t ce_lds(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t ce_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ uint32_t ce_sel(uint32_t e, uint32_t d) {  // (e & ~0x807f807f) | (d & 0x807f807f): immLut b ? c : a = 0xb8
  uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xb8;" : "=r"(r) : "r"(e), "r"(0x807f807fu), "r"(d)); return r;
}
// smem address of the word at substream byte pb: rl = ring_s + lane * 4, ring_s aligned to ES * 128
template <int ES>
__device__ __forceinline__ uint32_t ce_addr(uint32_t rl, uint32_t pb) { return rl | ((pb << 5) & ((ES - 1) << 7)); }
// NI predicated 4 B cp.async; gsrc = stream + (soff[gw] + s * P * 32 + lane) * 4 (word 0 of this lane and substream)
template <int ES, int NI>
__device__ __forceinline__ void ce_issue(CeS& b, uint32_t P, const uint8_t* gsrc, uint32_t rl) {
#pragma unroll
  for (int k = 0; k < NI; k++) {
    const bool go = b.iss < P && b.iss < (b.pb >> 2) + ES;
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %2, 0;\n @p cp.async.ca.shared.global [%0], [%1], 4; }\n"
                 :: "r"(rl | ((b.iss % ES) << 7)), "l"(gsrc + (size_t)b.iss * 128), "r"((uint32_t)go));
    b.iss += go;
  }
}
__device__ __forceinline__ void ce_refill(CeS& b, uint32_t w) {
  const bool need = (b.V & 0x60u) == 0u;
  w = need ? w : 0u;
  const uint32_t at = b.V & 31u;
  b.lo |= w << at; b.hi |= __funnelshift_l(w, 0u, at);
  b.V += need ? 32u : 0u; b.pb += need ? 4u : 0u;
}
// one unit: the K substreams' chains interleaved (independent), 16 A registers in r6 order A[4 j + i];
// rl = ring of substream 0 + lane * 4 (substream s at + s * ES * 128); LS = LUT index shift (2 single, 7 lane-replicated)
template <int ES, int LS, int K>
__device__ __forceinline__ void ce_unit(CeS* b, uint32_t lut, uint32_t rl, uint32_t t0, uint32_t t1, uint4 q0, uint4 q1, uint32_t* A) {
  constexpr int NS = 4 / K;
  const uint32_t L[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
  for (int t = 0; t < NS; t++) {
#pragma unroll
    for (int s = 0; s < K; s++) {
      const uint32_t rs = rl + s * ES * 128;
      ce_refill(b[s], t == 0 ? ce_lds(ce_addr<ES>(rs, b[s].pb)) : b[s].nw);
      if (t + 1 < NS) b[s].nw = ce_lds(ce_addr<ES>(rs, b[s].pb));
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int s = 0; s < K; s++) {
        const int j = s * NS + t;
        const uint32_t len = ce_prmt(t0, t1, b[s].lo & 7u);
        const uint32_t e = ce_lds(lut + ((b[s].lo & 0xffu) << LS));
        b[s].lo = __funnelshift_r(b[s].lo, b[s].hi, len); b[s].hi = __funnelshift_r(b[s].hi, 0u, len); b[s].V -= len;
        A[4 * j + i] = ce_sel(e, ce_prmt(L[2 * j + (i >> 1)], 0u, (i & 1) ? 0x3322u : 0x1100u));
      }
  }
}
// escapes (r6 walk, unchanged except the XOR field): A[r] ^= (nx & 0xff) << (7 + 16 * ((nx >> 10) & 1))
// pw20: one step t (4 A registers) of ce_unit<ES, LS, 1>, identical operations in identical order (refill, prefetch for
// step t + 1, 4 pairs), so a caller can decode and consume a unit step by step with 4 A registers live instead of 16
template <int ES, int LS>
__device__ __forceinline__ void ce_step1(CeS& b, uint32_t lut, uint32_t rl, uint32_t t0, uint32_t t1, uint32_t Lw0, uint32_t Lw1, int t, uint32_t* A) {
  ce_refill(b, t == 0 ? ce_lds(ce_addr<ES>(rl, b.pb)) : b.nw);
  if (t < 3) b.nw = ce_lds(ce_addr<ES>(rl, b.pb));
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t len = ce_prmt(t0, t1, b.lo & 7u);
    const uint32_t e = ce_lds(lut + ((b.lo & 0xffu) << LS));
    b.lo = __funnelshift_r(b.lo, b.hi, len); b.hi = __funnelshift_r(b.hi, 0u, len); b.V -= len;
    A[i] = ce_sel(e, ce_prmt((i >> 1) ? Lw1 : Lw0, 0u, (i & 1) ? 0x3322u : 0x1100u));
  }
}

// pw12: per-warp private bulk-copy ring for W (V bit 3). V bits 4-5: slots NS = 2 << code; bits 6-7: chunks per slot
// CU = 1 << code; bit 8: refill without fence.proxy.async (the slot's values are consumed by the decode, in program
// order, before the __syncwarp and the refill; CUTLASS-style release). Lane 0 of each warp fills its own slots with cp.async.bulk (one copy per row tile and matrix, CU
// contiguous 64-k chunks) on a per-slot mbarrier; the warp waits on it, reads its fragments with ld.shared.v4 at the
// offsets r6's ld.global.v4 used, and lane 0 refills the slot after the warp has decoded its last chunk.
template <int FMT, int MT, int WR, int WK, int KU, int S, int RT, int XS, int V>
struct GL {
  static constexpr int NL = FMT == 4 ? 2 : ((FMT & 1) ? 3 : 4), NA = (FMT == 2 || FMT == 3) ? 2 : 1, NW = WR * WK, NI = WR * RT * MT * 32;
  // pw18 codec E v3 (FMT 4): V bits 22-23 = log2 substreams CK (1/2/4); bit 19 = ring 32 words per lane (else 16), split
  // into ES = CED / CK slots per substream; bit 20 = LUT replicated per lane (32 KB, conflict-free); smem = per-warp ring
  // (2048-aligned) + LUT, after the slab / reduction buffers
  static constexpr int CK = 1 << ((V >> 22) & 3), CED = ((V >> 19) & 1) ? 32 : 16, CES = CED / CK;
  static constexpr int CLUT = FMT == 4 ? (((V >> 20) & 1) ? 32768 : 1024) : 0;
  static constexpr int CAL = CES * 128 > 2048 ? CES * 128 : 2048;  // ring alignment (ring_s | slot offset)
  static constexpr int CRING = FMT == 4 ? NW * 32 * CED * 4 + CAL : 0;  // + CAL: alignment slack
  static constexpr bool BK = (V & 8) != 0;
  static constexpr int CU = BK ? 1 << ((V >> 6) & 3) : 1, G = KU / CU, NS0 = BK ? 2 << ((V >> 4) & 3) : 1;
  static constexpr int NS = NS0 < G ? NS0 : G, SB = RT * NA * CU * NL * 512;
  static constexpr int SLAB = XS == 1 ? WK * KU * MT * 8 * 128 : 0, REDB = (WK > 1 || S > 1) ? (WK + 1) * NI * 16 : 0;
  static constexpr int BAR = BK ? ((NW * NS * 8 + 127) / 128) * 128 : 0, RING = BK ? NW * NS * SB : 0;
  static constexpr int SMEM = SLAB + REDB + BAR + RING + CLUT + CRING;
};
__device__ __forceinline__ void gxwait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nGXW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra GXW;\n}\n" :: "r"(b), "r"(ph) : "memory");
}

template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int RT, int XS, int V>
__global__ void __launch_bounds__(WR * WK * 32, ((V >> 12) & 7) ? ((V >> 12) & 7) : (XS == 2 && WR * WK * 32 < 512 ? 512 / (WR * WK * 32) : 1)) gv(G p) {
  // pw14 probes only (never registered as paths): V bits 9-11 = ladder level LAD (1: W loads only, 2: + x loads,
  // 3: + decode, 4: + mma; no reduction / store); bits 12-14 = __launch_bounds__ minBlocks override (register cap).
  constexpr int LAD = (V >> 9) & 7;
  constexpr bool LX = LAD != 1, LDEC = LAD == 0 || LAD >= 3, LMMA = LAD == 0 || LAD == 4;
  uint32_t sk = 0;
  constexpr bool C12 = FMT & 1, HL = FMT == 2 || FMT == 3, CE = FMT == 4;
  constexpr int NL = CE ? 2 : (C12 ? 3 : 4), NA = HL ? 2 : 1, NW = WR * WK, NT = NW * 32, NI = WR * RT * MT * 32, CH = WK * KU, TK = MT * 8;
  constexpr int NC = (MT * RT * NA >= 2 || (CE && ((V >> 24) & 1))) ? 1 : 2, XB = XS ? 1 : ST;  // pw20 lite: one accumulator set (register budget)  // XS 2: x straight from global at use (L1), no ring
  using O = typename std::conditional<HL, float, __nv_bfloat16>::type;
  extern __shared__ __align__(16) uint8_t smem[];
  float4* red = (float4*)(smem + (XS == 1 ? CH * TK * 128 : 0));
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = w % WR, wk = w / WR, g = lane >> 2, t = lane & 3;
  constexpr bool XZ = ((V >> 29) & 1) != 0;  // P1 (V bit 29): grid.z plane 0 = zeroer CTAs (one per tile), the K splits follow
  const int bz = blockIdx.x, bx = blockIdx.y, by = (int)blockIdx.z - (XZ ? 1 : 0), GX = gridDim.y;
  if constexpr (XZ) {
    if (by < 0) {  // dispatched first (lowest z): zero this tile of the output, publish, exit; no W, no x
      O* o = (O*)p.out + (size_t)bz * TK * p.N + bx * WR * RT * 16;
      const int R = WR * RT * 16, mm = min(TK, p.m - bz * TK);
      for (int i = threadIdx.x; i < mm * R; i += WR * WK * 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);
      __threadfence(); __syncthreads();
      if (threadIdx.x == 0) atomicAdd(p.cnt + 2 * (bz * GX + bx) + 1, 1);
      return;
    }
  }
  p.x += (size_t)bz * TK * p.K; p.out = (uint8_t*)p.out + (size_t)bz * TK * p.N * sizeof(O); p.m = min(TK, p.m - bz * TK);
  const int cb = by * CH, c0 = cb + wk * KU, row0 = bx * WR * RT * 16;
  const size_t wo = ((size_t)(bx * WR + wr) * RT * p.KC + c0) * (NL * 32) + lane, js = (size_t)p.KC * NL * 32;
  const __nv_bfloat16* xp[MT];
#pragma unroll
  for (int n = 0; n < MT; n++) xp[n] = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + c0 * 64 + t * 16;
  uint4 wb[ST][RT][NA][NL], xb[XB][MT][2];
  using L = GL<FMT, MT, WR, WK, KU, S, RT, XS, V>;
  static_assert(KU % L::CU == 0, "chunks per slot must divide KU");
  auto ld = [&](int s, int u) {
    if constexpr (!L::BK) {
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int h = 0; h < NA; h++)
#pragma unroll
        for (int i = 0; i < NL; i++) wb[s][j][h][i] = gnc((h ? p.W2 : p.W) + wo + j * js + (u * NL + i) * 32);
    }
    if (!XS && LX) {
#pragma unroll
      for (int n = 0; n < MT; n++) { xb[s % XB][n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xb[s % XB][n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }
    }
  };
  uint32_t bbar = 0, bring = 0;
  auto bissue = [&](int slot, int grp) {  // lane 0 only: fill one slot with slot-group grp (CU chunks per row tile / matrix)
    const uint32_t bar = bbar + slot * 8;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "n"(L::SB) : "memory");
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int h = 0; h < NA; h++)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     :: "r"(bring + slot * L::SB + (j * NA + h) * L::CU * NL * 512),
                        "l"((h ? p.W2 : p.W) + (wo - lane) + j * js + (size_t)grp * L::CU * NL * 32), "n"(L::CU * NL * 512), "r"(bar) : "memory");
  };
  if constexpr (L::BK) {
    const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;
    bbar = s0 + w * L::NS * 8;
    bring = s0 + L::BAR + w * L::NS * L::SB;
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < L::NS; k++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bbar + k * 8));
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
      for (int k = 0; k < L::NS; k++) bissue(k, k);
    }
    __syncwarp();
  }
  int tk = 0;
  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // P1 (V bit 27): no memset node; the split-0 CTA of the tile zeroes it, then raises a flag
    if (w == 0) {
      const int tile = bz * GX + bx, R = WR * RT * 16;
      if (lane == 0) tk = atomicAdd(p.cnt + 2 * tile, 1);
      if (by == 0 && !XZ) {
        O* o = (O*)p.out + row0;
        for (int i = lane; i < p.m * R; i += 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);
        __threadfence(); __syncwarp();
        if (lane == 0) atomicAdd(p.cnt + 2 * tile + 1, 1);
      }
    }
  }
#pragma unroll
  for (int s = 0; s < ST; s++) if (s < KU) ld(s, s);
  CeS ceb[CE ? L::CK : 1];
  uint32_t cP = 0u, crl = 0u, clut = 0u, ct0 = 0u, ct1 = 0u;
  const uint8_t* cgs = nullptr;
  if constexpr (CE) {  // pw18: segment start, ring prologue (3 issue rounds, one commit group each), LUT + length table
#pragma unroll
    for (int s = 0; s < L::CK; s++) ceb[s] = CeS{0u, 0u, 0u, 0u, 0u, 0u};
    const uint32_t gw = (uint32_t)((by * GX + bx) * NW + w);
    const uint32_t* soff = (const uint32_t*)(((uint64_t)p.U1 << 32) | p.U0);
    const uint32_t s0 = __ldg(soff + gw);
    cP = (__ldg(soff + gw + 1) - s0) / (32u * L::CK);
    cgs = (const uint8_t*)p.W2 + ((size_t)s0 + lane) * 4;  // word 0 of this lane, substream 0 (substream s: + s * P * 128 B)
    const uint32_t cs00 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;
    const uint32_t cs0 = (cs00 + L::CAL - 1u) & ~(uint32_t)(L::CAL - 1);  // ring_s | slot offset needs ES * 128 alignment
    crl = cs0 + (w * 32 * L::CED + lane) * 4;
    clut = cs0 + NW * 32 * L::CED * 4 + (((V >> 20) & 1) ? lane * 4 : 0);
    const uint32_t* gl = (const uint32_t*)(((uint64_t)p.T1 << 32) | p.T0);
    ct0 = __ldg(gl + 256); ct1 = __ldg(gl + 257);
#pragma unroll
    for (int k = 0; k < 3; k++) {
#pragma unroll
      for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    uint32_t* sl = (uint32_t*)(smem + L::SLAB + L::REDB + (cs0 - cs00) + NW * 32 * L::CED * 4);
    constexpr int NE = (256 + NT - 1) / NT;  // LUT entries per thread: all loads in flight at once, then the stores
    uint32_t lv[NE];
#pragma unroll
    for (int k = 0; k < NE; k++) lv[k] = threadIdx.x + k * NT < 256 ? __ldg(gl + threadIdx.x + k * NT) : 0u;
#pragma unroll
    for (int k = 0; k < NE; k++) {
      const int x = threadIdx.x + k * NT;
      if (x < 256) {
        if constexpr (((V >> 20) & 1) != 0) {  // entry x for lane l at word 32 x + l: 8 x 16 B per entry
#pragma unroll
          for (int q = 0; q < 8; q++) ((uint4*)(sl + x * 32))[q] = make_uint4(lv[k], lv[k], lv[k], lv[k]);
        } else sl[x] = lv[k];
      }
    }
    __syncthreads();
  }
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  if (XS == 1) {
    for (int e = threadIdx.x; e < CH * TK * 8; e += NT) {
      const int s8 = e & 7, tok = (e >> 3) % TK, ch = e / (TK * 8);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sb + ((ch * TK + tok) * 8 + (s8 ^ (tok & 7))) * 16),
                   "l"(p.x + (size_t)min(tok, p.m - 1) * p.K + (cb + ch) * 64 + s8 * 8));
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_all;\n" ::: "memory");
  }
  uint32_t e = ~0u, nx = ~0u;
  int ep = 0;
  if ((C12 || CE) && LDEC) { e = p.esc[((size_t)(by * GX + bx) * NW + w) * 32 + lane]; nx = __shfl_sync(~0u, e, 0); }
  if (XS == 1) __syncthreads();
  float acc[RT][MT][NC][4];
#pragma unroll
  for (int j = 0; j < RT; j++)
#pragma unroll
    for (int n = 0; n < MT; n++)
#pragma unroll
      for (int c = 0; c < NC; c++) acc[j][n][c][0] = acc[j][n][c][1] = acc[j][n][c][2] = acc[j][n][c][3] = 0.f;
  auto step = [&](const int u, const int s) {
    if constexpr (CE && ((V >> 24) & 1)) {  // pw20 lite (V bit 24): K = 1, decode and consume one k16 step at a time
      static_assert(RT == 1 && NA == 1 && XS != 1 && L::CK == 1, "pw20 lite path: RT 1, one substream, x not in a slab");
      ce_issue<L::CES, 4>(ceb[0], cP, cgs, crl);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
      const uint4 q0 = wb[s][0][0][0], q1 = wb[s][0][0][1];
      uint32_t B[MT][8];
#pragma unroll
      for (int n = 0; n < MT; n++) {
        uint4 b0, b1;
        if (XS == 2) { b0 = gxp<(V >> 15) & 3>(xp[n] + u * 64); b1 = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }
        else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }
        B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;
      }
      if (u + ST < KU) ld(s, u + ST);
      const uint32_t Lw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {
        uint32_t A4[4];
        ce_step1<L::CES, ((V >> 20) & 1) ? 7 : 2>(ceb[0], clut, crl, ct0, ct1, Lw[2 * jj], Lw[2 * jj + 1], jj, A4);
        uint32_t n3 = nx;  // this unit's escape run (warp-uniform), applied to step jj's registers
        int e3 = ep;
        while ((n3 >> 20) == (uint32_t)u) {
          if (lane == (int)((n3 >> 15) & 31) && (int)((n3 >> 13) & 3) == jj) {
            const uint32_t r = (n3 >> 11) & 3, xr = (n3 & 0xffu) << (7 + ((n3 >> 10) & 1) * 16);
#pragma unroll
            for (int i = 0; i < 4; i++) if (i == (int)r) A4[i] ^= xr;
          }
          n3 = ++e3 < 32 ? __shfl_sync(~0u, e, e3) : ~0u;
        }
        if (jj == 3) { nx = n3; ep = e3; }
#pragma unroll
        for (int n = 0; n < MT; n++) hmma(acc[0][n][jj % NC], A4, B[n][2 * jj], B[n][2 * jj + 1]);
      }
      return;
    }
    uint32_t A[RT][NA][16], B[MT][8];
    uint4 xd[XS == 2 ? MT : 1][2];
    if (XS == 2 && LX && !((V >> 25) & 1)) {  // pw21: the router token loop loads x at use
#pragma unroll
      for (int n = 0; n < MT; n++) { xd[n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xd[n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }
    }
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int h = 0; h < NA; h++) {
        uint4 qv[NL];
        if constexpr (L::BK) {
          const int grp = u / L::CU, ci = u % L::CU, slot = grp % L::NS;
          if (ci == 0 && j == 0 && h == 0) gxwait(bbar + slot * 8, (grp / L::NS) & 1);
#pragma unroll
          for (int i = 0; i < NL; i++) qv[i] = lds4(bring + slot * L::SB + ((j * NA + h) * L::CU + ci) * NL * 512 + i * 512 + lane * 16);
        } else {
#pragma unroll
          for (int i = 0; i < NL; i++) qv[i] = wb[s][j][h][i];
        }
        const uint4* q = qv;
        if constexpr (!LDEC) {  // ladder L0/L1: consume the W words with a cheap XOR, no decode
#pragma unroll
          for (int i = 0; i < NL; i++) sk ^= q[i].x ^ q[i].y ^ q[i].z ^ q[i].w;
        } else if constexpr (CE) {  // pw18: one issue round + commit per unit (u, j); the words this unit reads have landed
#pragma unroll
          for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          asm volatile("cp.async.wait_group 2;\n" ::: "memory");
          ce_unit<L::CES, ((V >> 20) & 1) ? 7 : 2, L::CK>(ceb, clut, crl, ct0, ct1, q[0], q[1], A[j][h]);
        } else if (C12) {
          const uint32_t T0 = h ? p.U0 : p.T0, T1 = h ? p.U1 : p.T1;
          if (V & 1) {
            dec1(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec1(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);
            dec1(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec1(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);
          } else {
            dec0(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec0(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);
            dec0(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec0(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; i++) { A[j][h][4 * i] = q[i].x; A[j][h][4 * i + 1] = q[i].y; A[j][h][4 * i + 2] = q[i].z; A[j][h][4 * i + 3] = q[i].w; }
        }
      }
    if constexpr (((V >> 25) & 1) != 0) {  // pw21 router m=128/256 (V bit 25): the decoded W chunk (hi + lo) in registers
      // multiplies every n8 token tile of the CTA in turn; tile n's x fragment is loaded at use (ld.global.nc, L1 shared
      // by the CTA's row-tile warps); one accumulator per (row tile, token tile)
      static_assert(XS == 2 && !L::BK, "token loop: x at use, register W ring");
      if (u + ST < KU) ld(s, u + ST);
      if ((C12 || CE) && LDEC) {
#pragma unroll
        for (int j = 0; j < RT; j++)
          while ((nx >> 20) == (uint32_t)(u * RT + j)) {
            if (lane == (int)((nx >> 15) & 31)) {
              const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);
#pragma unroll
              for (int h = 0; h < NA; h++)
#pragma unroll
                for (int i = 0; i < 16; i++) if (i == (int)r && h == (int)hm) A[j][h][i] ^= xr;
            }
            nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;
          }
      }
#pragma unroll
      for (int n = 0; n < MT; n++) {
        const __nv_bfloat16* xq = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + (c0 + u) * 64 + t * 16;
        const uint4 b0 = gx(xq), b1 = gx(xq + 8);
        const uint32_t Bq[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
          for (int j = 0; j < RT; j++)
#pragma unroll
            for (int h = 0; h < NA; h++) hmma(acc[j][n][0], A[j][h] + 4 * q, Bq[2 * q], Bq[2 * q + 1]);
      }
      return;
    }
    if constexpr (L::BK) {  // the slot's last chunk is decoded into registers: refill it with the group NS ahead
      const int grp = u / L::CU;
      if (u % L::CU == L::CU - 1 && grp + L::NS < L::G) {
        __syncwarp();
        if (lane == 0) {
          if constexpr (!(V & 256)) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // V bit 8: no proxy fence
          bissue(grp % L::NS, grp + L::NS);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < MT; n++) {
      uint4 b0, b1;
      if (XS == 1) {
        const uint32_t a = sb + ((wk * KU + u) * TK + n * 8 + g) * 128;
        b0 = lds4(a + (((2 * t) ^ g) << 4)); b1 = lds4(a + (((2 * t + 1) ^ g) << 4));
      } else if (XS == 2) { b0 = xd[n % (XS == 2 ? MT : 1)][0]; b1 = xd[n % (XS == 2 ? MT : 1)][1]; }
      else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }
      B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;
    }
    if constexpr (LAD == 2 || LAD == 3) {  // ladder L1/L2: consume x (and the decoded A) instead of the mma
#pragma unroll
      for (int n = 0; n < MT; n++)
#pragma unroll
        for (int i = 0; i < 8; i++) sk ^= B[n][i];
      if constexpr (LAD == 3) {
#pragma unroll
        for (int j = 0; j < RT; j++)
#pragma unroll
          for (int h = 0; h < NA; h++)
#pragma unroll
            for (int i = 0; i < 16; i++) sk ^= A[j][h][i];
      }
    }
    if (u + ST < KU) ld(s, u + ST);
    if ((C12 || CE) && LDEC) {
#pragma unroll
      for (int j = 0; j < RT; j++)
        while ((nx >> 20) == (uint32_t)(u * RT + j)) {
          if (lane == (int)((nx >> 15) & 31)) {
            const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = CE ? (nx & 0xffu) << (7 + ((nx >> 10) & 1) * 16) : (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);
#pragma unroll
            for (int h = 0; h < NA; h++)
#pragma unroll
              for (int i = 0; i < 16; i++) if (i == (int)r && h == (int)hm) A[j][h][i] ^= xr;
          }
          nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;
        }
    }
    if constexpr (LMMA) {
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
      for (int j = 0; j < RT; j++)
#pragma unroll
        for (int n = 0; n < MT; n++)
#pragma unroll
          for (int h = 0; h < NA; h++) hmma(acc[j][n][(q * NA + h) % NC], A[j][h] + 4 * q, B[n][2 * q], B[n][2 * q + 1]);
    }
  };
  if (V & 2) {  // rolled: small code (cold instruction fetch), no cross-group load hoisting
#pragma unroll 1
    for (int u0 = 0; u0 < KU; u0 += ST)
#pragma unroll
      for (int s = 0; s < ST; s++) if (u0 + s < KU) step(u0 + s, s);
  } else {
#pragma unroll
    for (int u = 0; u < KU; u++) step(u, u % ST);
  }
  if constexpr (LAD != 0) {  // ladder: keep the work alive with a store that never happens in practice, then exit
    if constexpr (LAD == 4) {
#pragma unroll
      for (int j = 0; j < RT; j++)
#pragma unroll
        for (int n = 0; n < MT; n++)
#pragma unroll
          for (int c = 0; c < NC; c++) sk ^= __float_as_uint(acc[j][n][c][0]) ^ __float_as_uint(acc[j][n][c][1]) ^ __float_as_uint(acc[j][n][c][2]) ^ __float_as_uint(acc[j][n][c][3]);
    }
    if (sk == (p.T0 ^ 0x9e3779b9u)) ((float*)p.ws)[threadIdx.x] = __uint_as_float(sk);
    return;
  }
  float4 f[RT][MT];
#pragma unroll
  for (int j = 0; j < RT; j++)
#pragma unroll
    for (int n = 0; n < MT; n++) {
      f[j][n] = make_float4(acc[j][n][0][0], acc[j][n][0][1], acc[j][n][0][2], acc[j][n][0][3]);
#pragma unroll
      for (int c = 1; c < NC; c++) add4(f[j][n], make_float4(acc[j][n][c][0], acc[j][n][c][1], acc[j][n][c][2], acc[j][n][c][3]));
    }
  if (WK == 1 && S == 1) {
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int n = 0; n < MT; n++) if (n * 8 + 2 * t < p.m) emit<O>(p, ((wr * RT + j) * MT + n) * 32 + lane, row0, f[j][n], MT);
    return;
  }
  float4* cs = red + WK * NI;
#pragma unroll
  for (int j = 0; j < RT; j++)
#pragma unroll
    for (int n = 0; n < MT; n++) red[wk * NI + ((wr * RT + j) * MT + n) * 32 + lane] = f[j][n];
  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // acquire-poll the tile's zero flag (H100 probe: 0.35 us under volatile + fence)
    if (threadIdx.x == 0) {
      const int* fl = p.cnt + 2 * (bz * GX + bx) + 1, tgt = tk / S + 1;
      unsigned spins_ = 0;  // critic (pw27h): bounded wait; a stuck zeroer aborts visibly instead of hanging to the timeout
      while (true) { int v_; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v_) : "l"(fl) : "memory"); if (v_ >= tgt) break; if (++spins_ > (1u << 24)) asm volatile("trap;"); }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (((V >> 28) & 1) != 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");  // P1 (V bit 28): PDL zero kernel done
#endif
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v = red[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) add4(v, red[q * NI + idx]);
    if (S == 1) emit<O>(p, idx, row0, v, MT);
    else if constexpr (((V >> 26) & 15) != 0) redemit<O>(p, idx, row0, v, MT);  // pw27: K split reduced by red.add, no cluster
    else {
      cs[idx] = v;
      if constexpr ((V & 4) != 0) __stcg(p.ws + ((size_t)(bz * GX + bx) * S + by) * NI + idx, v);  // pw11 (B): partial to its ws slot
    }
  }
  if (S == 1) return;
  if constexpr (((V >> 26) & 15) != 0) return;
  if constexpr ((V & 4) != 0) {  // pw11 (B): no cluster; the last-arriving CTA of the n-block sums the KS partials from L2
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");  // release this thread's partial stores (lighter than __threadfence's fence.sc)
    __syncthreads();
    __shared__ int gxlast;
    if (threadIdx.x == 0) gxlast = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;
    __syncthreads();
    if (!gxlast) return;
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");  // acquire the other CTAs' partials
    const float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;
    for (int idx = threadIdx.x; idx < NI; idx += NT) {
      if (!live(idx, MT, p.m)) continue;
      float4 v = cs[idx];
#pragma unroll
      for (int q = 0; q < S; q++) if (q != by) add4(v, __ldcg(wsp + q * NI + idx));
      emit<O>(p, idx, row0, v, MT);
    }
    if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;  // self-cleaning for graph replay
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  uint32_t rk; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rk));
  constexpr int PER = (NI + S - 1) / S;
  const uint32_t ca = (uint32_t)__cvta_generic_to_shared(cs);
  for (int idx = rk * PER + threadIdx.x; idx < min(NI, (int)(rk + 1) * PER); idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v[S];
#pragma unroll
    for (int q = 0; q < S; q++) {
      uint32_t ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(ca + idx * 16), "r"(q));
      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v[q].x), "=f"(v[q].y), "=f"(v[q].z), "=f"(v[q].w) : "r"(ra) : "memory");
    }
#pragma unroll
    for (int q = 1; q < S; q++) add4(v[0], v[q]);
    emit<O>(p, idx, row0, v[0], MT);
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#else
  float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;
  for (int idx = threadIdx.x; idx < NI; idx += NT) wsp[by * NI + idx] = cs[idx];
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int idx = threadIdx.x; idx < NI; idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v = __ldcg(wsp + idx);
    for (int q = 1; q < S; q++) add4(v, __ldcg(wsp + q * NI + idx));
    emit<O>(p, idx, row0, v, MT);
  }
  if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;
#endif
  }
}

// Predicated format1 repair; source inputs are copied before any output write.
__device__ __forceinline__ void gv_fix_pred(uint32_t (&a)[16],uint32_t r,uint32_t xr,int lane,uint32_t target,uint32_t hm){
  asm volatile("{ .reg .b32 ri, mask; .reg .pred pl, pa, pr; mov.b32 ri, %16; mov.b32 mask, %17; setp.eq.u32 pl, %18, %19; setp.eq.and.u32 pa, %20, 0, pl; setp.eq.and.u32 pr, ri, 0, pa; @pr xor.b32 %0, %0, mask; setp.eq.and.u32 pr, ri, 1, pa; @pr xor.b32 %1, %1, mask; setp.eq.and.u32 pr, ri, 2, pa; @pr xor.b32 %2, %2, mask; setp.eq.and.u32 pr, ri, 3, pa; @pr xor.b32 %3, %3, mask; setp.eq.and.u32 pr, ri, 4, pa; @pr xor.b32 %4, %4, mask; setp.eq.and.u32 pr, ri, 5, pa; @pr xor.b32 %5, %5, mask; setp.eq.and.u32 pr, ri, 6, pa; @pr xor.b32 %6, %6, mask; setp.eq.and.u32 pr, ri, 7, pa; @pr xor.b32 %7, %7, mask; setp.eq.and.u32 pr, ri, 8, pa; @pr xor.b32 %8, %8, mask; setp.eq.and.u32 pr, ri, 9, pa; @pr xor.b32 %9, %9, mask; setp.eq.and.u32 pr, ri, 10, pa; @pr xor.b32 %10, %10, mask; setp.eq.and.u32 pr, ri, 11, pa; @pr xor.b32 %11, %11, mask; setp.eq.and.u32 pr, ri, 12, pa; @pr xor.b32 %12, %12, mask; setp.eq.and.u32 pr, ri, 13, pa; @pr xor.b32 %13, %13, mask; setp.eq.and.u32 pr, ri, 14, pa; @pr xor.b32 %14, %14, mask; setp.eq.and.u32 pr, ri, 15, pa; @pr xor.b32 %15, %15, mask; }" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]), "+r"(a[4]), "+r"(a[5]), "+r"(a[6]), "+r"(a[7]), "+r"(a[8]), "+r"(a[9]), "+r"(a[10]), "+r"(a[11]), "+r"(a[12]), "+r"(a[13]), "+r"(a[14]), "+r"(a[15]) : "r"(r),"r"(xr),"r"(lane),"r"(target),"r"(hm));
}

template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int RT, int XS, int V>
__global__ void __launch_bounds__(WR * WK * 32, ((V >> 12) & 7) ? ((V >> 12) & 7) : (XS == 2 && WR * WK * 32 < 512 ? 512 / (WR * WK * 32) : 1)) gv_predxor(G p) {
  static_assert((FMT == 1 && MT == 1 && ST == 1 && WR == 2 && WK == 16 && KU == 8 && S == 1 && RT == 1 && XS == 0 && V == 3) ||
      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||
      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||
      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||
      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||
      (FMT == 1 && MT == 2 && ST == 2 && WR == 1 && WK == 4 && KU == 16 && S == 1 && RT == 1 && XS == 2 && V == 1) ||
      (FMT == 1 && MT == 1 && ST == 2 && WR == 1 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1), "GVpredxor only seven reviewed format1 templates");
  // pw14 probes only (never registered as paths): V bits 9-11 = ladder level LAD (1: W loads only, 2: + x loads,
  // 3: + decode, 4: + mma; no reduction / store); bits 12-14 = __launch_bounds__ minBlocks override (register cap).
  constexpr int LAD = (V >> 9) & 7;
  constexpr bool LX = LAD != 1, LDEC = LAD == 0 || LAD >= 3, LMMA = LAD == 0 || LAD == 4;
  uint32_t sk = 0;
  constexpr bool C12 = FMT & 1, HL = FMT == 2 || FMT == 3, CE = FMT == 4;
  constexpr int NL = CE ? 2 : (C12 ? 3 : 4), NA = HL ? 2 : 1, NW = WR * WK, NT = NW * 32, NI = WR * RT * MT * 32, CH = WK * KU, TK = MT * 8;
  constexpr int NC = (MT * RT * NA >= 2 || (CE && ((V >> 24) & 1))) ? 1 : 2, XB = XS ? 1 : ST;  // pw20 lite: one accumulator set (register budget)  // XS 2: x straight from global at use (L1), no ring
  using O = typename std::conditional<HL, float, __nv_bfloat16>::type;
  extern __shared__ __align__(16) uint8_t smem[];
  float4* red = (float4*)(smem + (XS == 1 ? CH * TK * 128 : 0));
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = w % WR, wk = w / WR, g = lane >> 2, t = lane & 3;
  constexpr bool XZ = ((V >> 29) & 1) != 0;  // P1 (V bit 29): grid.z plane 0 = zeroer CTAs (one per tile), the K splits follow
  const int bz = blockIdx.x, bx = blockIdx.y, by = (int)blockIdx.z - (XZ ? 1 : 0), GX = gridDim.y;
  if constexpr (XZ) {
    if (by < 0) {  // dispatched first (lowest z): zero this tile of the output, publish, exit; no W, no x
      O* o = (O*)p.out + (size_t)bz * TK * p.N + bx * WR * RT * 16;
      const int R = WR * RT * 16, mm = min(TK, p.m - bz * TK);
      for (int i = threadIdx.x; i < mm * R; i += WR * WK * 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);
      __threadfence(); __syncthreads();
      if (threadIdx.x == 0) atomicAdd(p.cnt + 2 * (bz * GX + bx) + 1, 1);
      return;
    }
  }
  p.x += (size_t)bz * TK * p.K; p.out = (uint8_t*)p.out + (size_t)bz * TK * p.N * sizeof(O); p.m = min(TK, p.m - bz * TK);
  const int cb = by * CH, c0 = cb + wk * KU, row0 = bx * WR * RT * 16;
  const size_t wo = ((size_t)(bx * WR + wr) * RT * p.KC + c0) * (NL * 32) + lane, js = (size_t)p.KC * NL * 32;
  const __nv_bfloat16* xp[MT];
#pragma unroll
  for (int n = 0; n < MT; n++) xp[n] = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + c0 * 64 + t * 16;
  uint4 wb[ST][RT][NA][NL], xb[XB][MT][2];
  using L = GL<FMT, MT, WR, WK, KU, S, RT, XS, V>;
  static_assert(KU % L::CU == 0, "chunks per slot must divide KU");
  auto ld = [&](int s, int u) {
    if constexpr (!L::BK) {
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int h = 0; h < NA; h++)
#pragma unroll
        for (int i = 0; i < NL; i++) wb[s][j][h][i] = gnc((h ? p.W2 : p.W) + wo + j * js + (u * NL + i) * 32);
    }
    if (!XS && LX) {
#pragma unroll
      for (int n = 0; n < MT; n++) { xb[s % XB][n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xb[s % XB][n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }
    }
  };
  uint32_t bbar = 0, bring = 0;
  auto bissue = [&](int slot, int grp) {  // lane 0 only: fill one slot with slot-group grp (CU chunks per row tile / matrix)
    const uint32_t bar = bbar + slot * 8;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "n"(L::SB) : "memory");
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int h = 0; h < NA; h++)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     :: "r"(bring + slot * L::SB + (j * NA + h) * L::CU * NL * 512),
                        "l"((h ? p.W2 : p.W) + (wo - lane) + j * js + (size_t)grp * L::CU * NL * 32), "n"(L::CU * NL * 512), "r"(bar) : "memory");
  };
  if constexpr (L::BK) {
    const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;
    bbar = s0 + w * L::NS * 8;
    bring = s0 + L::BAR + w * L::NS * L::SB;
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < L::NS; k++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bbar + k * 8));
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
      for (int k = 0; k < L::NS; k++) bissue(k, k);
    }
    __syncwarp();
  }
  int tk = 0;
  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // P1 (V bit 27): no memset node; the split-0 CTA of the tile zeroes it, then raises a flag
    if (w == 0) {
      const int tile = bz * GX + bx, R = WR * RT * 16;
      if (lane == 0) tk = atomicAdd(p.cnt + 2 * tile, 1);
      if (by == 0 && !XZ) {
        O* o = (O*)p.out + row0;
        for (int i = lane; i < p.m * R; i += 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);
        __threadfence(); __syncwarp();
        if (lane == 0) atomicAdd(p.cnt + 2 * tile + 1, 1);
      }
    }
  }
#pragma unroll
  for (int s = 0; s < ST; s++) if (s < KU) ld(s, s);
  CeS ceb[CE ? L::CK : 1];
  uint32_t cP = 0u, crl = 0u, clut = 0u, ct0 = 0u, ct1 = 0u;
  const uint8_t* cgs = nullptr;
  if constexpr (CE) {  // pw18: segment start, ring prologue (3 issue rounds, one commit group each), LUT + length table
#pragma unroll
    for (int s = 0; s < L::CK; s++) ceb[s] = CeS{0u, 0u, 0u, 0u, 0u, 0u};
    const uint32_t gw = (uint32_t)((by * GX + bx) * NW + w);
    const uint32_t* soff = (const uint32_t*)(((uint64_t)p.U1 << 32) | p.U0);
    const uint32_t s0 = __ldg(soff + gw);
    cP = (__ldg(soff + gw + 1) - s0) / (32u * L::CK);
    cgs = (const uint8_t*)p.W2 + ((size_t)s0 + lane) * 4;  // word 0 of this lane, substream 0 (substream s: + s * P * 128 B)
    const uint32_t cs00 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;
    const uint32_t cs0 = (cs00 + L::CAL - 1u) & ~(uint32_t)(L::CAL - 1);  // ring_s | slot offset needs ES * 128 alignment
    crl = cs0 + (w * 32 * L::CED + lane) * 4;
    clut = cs0 + NW * 32 * L::CED * 4 + (((V >> 20) & 1) ? lane * 4 : 0);
    const uint32_t* gl = (const uint32_t*)(((uint64_t)p.T1 << 32) | p.T0);
    ct0 = __ldg(gl + 256); ct1 = __ldg(gl + 257);
#pragma unroll
    for (int k = 0; k < 3; k++) {
#pragma unroll
      for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    uint32_t* sl = (uint32_t*)(smem + L::SLAB + L::REDB + (cs0 - cs00) + NW * 32 * L::CED * 4);
    constexpr int NE = (256 + NT - 1) / NT;  // LUT entries per thread: all loads in flight at once, then the stores
    uint32_t lv[NE];
#pragma unroll
    for (int k = 0; k < NE; k++) lv[k] = threadIdx.x + k * NT < 256 ? __ldg(gl + threadIdx.x + k * NT) : 0u;
#pragma unroll
    for (int k = 0; k < NE; k++) {
      const int x = threadIdx.x + k * NT;
      if (x < 256) {
        if constexpr (((V >> 20) & 1) != 0) {  // entry x for lane l at word 32 x + l: 8 x 16 B per entry
#pragma unroll
          for (int q = 0; q < 8; q++) ((uint4*)(sl + x * 32))[q] = make_uint4(lv[k], lv[k], lv[k], lv[k]);
        } else sl[x] = lv[k];
      }
    }
    __syncthreads();
  }
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  if (XS == 1) {
    for (int e = threadIdx.x; e < CH * TK * 8; e += NT) {
      const int s8 = e & 7, tok = (e >> 3) % TK, ch = e / (TK * 8);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sb + ((ch * TK + tok) * 8 + (s8 ^ (tok & 7))) * 16),
                   "l"(p.x + (size_t)min(tok, p.m - 1) * p.K + (cb + ch) * 64 + s8 * 8));
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_all;\n" ::: "memory");
  }
  uint32_t e = ~0u, nx = ~0u;
  int ep = 0;
  if ((C12 || CE) && LDEC) { e = p.esc[((size_t)(by * GX + bx) * NW + w) * 32 + lane]; nx = __shfl_sync(~0u, e, 0); }
  if (XS == 1) __syncthreads();
  float acc[RT][MT][NC][4];
#pragma unroll
  for (int j = 0; j < RT; j++)
#pragma unroll
    for (int n = 0; n < MT; n++)
#pragma unroll
      for (int c = 0; c < NC; c++) acc[j][n][c][0] = acc[j][n][c][1] = acc[j][n][c][2] = acc[j][n][c][3] = 0.f;
  auto step = [&](const int u, const int s) {
    if constexpr (CE && ((V >> 24) & 1)) {  // pw20 lite (V bit 24): K = 1, decode and consume one k16 step at a time
      static_assert(RT == 1 && NA == 1 && XS != 1 && L::CK == 1, "pw20 lite path: RT 1, one substream, x not in a slab");
      ce_issue<L::CES, 4>(ceb[0], cP, cgs, crl);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
      const uint4 q0 = wb[s][0][0][0], q1 = wb[s][0][0][1];
      uint32_t B[MT][8];
#pragma unroll
      for (int n = 0; n < MT; n++) {
        uint4 b0, b1;
        if (XS == 2) { b0 = gxp<(V >> 15) & 3>(xp[n] + u * 64); b1 = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }
        else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }
        B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;
      }
      if (u + ST < KU) ld(s, u + ST);
      const uint32_t Lw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {
        uint32_t A4[4];
        ce_step1<L::CES, ((V >> 20) & 1) ? 7 : 2>(ceb[0], clut, crl, ct0, ct1, Lw[2 * jj], Lw[2 * jj + 1], jj, A4);
        uint32_t n3 = nx;  // this unit's escape run (warp-uniform), applied to step jj's registers
        int e3 = ep;
        while ((n3 >> 20) == (uint32_t)u) {
          if (lane == (int)((n3 >> 15) & 31) && (int)((n3 >> 13) & 3) == jj) {
            const uint32_t r = (n3 >> 11) & 3, xr = (n3 & 0xffu) << (7 + ((n3 >> 10) & 1) * 16);
#pragma unroll
            for (int i = 0; i < 4; i++) if (i == (int)r) A4[i] ^= xr;
          }
          n3 = ++e3 < 32 ? __shfl_sync(~0u, e, e3) : ~0u;
        }
        if (jj == 3) { nx = n3; ep = e3; }
#pragma unroll
        for (int n = 0; n < MT; n++) hmma(acc[0][n][jj % NC], A4, B[n][2 * jj], B[n][2 * jj + 1]);
      }
      return;
    }
    uint32_t A[RT][NA][16], B[MT][8];
    uint4 xd[XS == 2 ? MT : 1][2];
    if (XS == 2 && LX && !((V >> 25) & 1)) {  // pw21: the router token loop loads x at use
#pragma unroll
      for (int n = 0; n < MT; n++) { xd[n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xd[n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }
    }
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int h = 0; h < NA; h++) {
        uint4 qv[NL];
        if constexpr (L::BK) {
          const int grp = u / L::CU, ci = u % L::CU, slot = grp % L::NS;
          if (ci == 0 && j == 0 && h == 0) gxwait(bbar + slot * 8, (grp / L::NS) & 1);
#pragma unroll
          for (int i = 0; i < NL; i++) qv[i] = lds4(bring + slot * L::SB + ((j * NA + h) * L::CU + ci) * NL * 512 + i * 512 + lane * 16);
        } else {
#pragma unroll
          for (int i = 0; i < NL; i++) qv[i] = wb[s][j][h][i];
        }
        const uint4* q = qv;
        if constexpr (!LDEC) {  // ladder L0/L1: consume the W words with a cheap XOR, no decode
#pragma unroll
          for (int i = 0; i < NL; i++) sk ^= q[i].x ^ q[i].y ^ q[i].z ^ q[i].w;
        } else if constexpr (CE) {  // pw18: one issue round + commit per unit (u, j); the words this unit reads have landed
#pragma unroll
          for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          asm volatile("cp.async.wait_group 2;\n" ::: "memory");
          ce_unit<L::CES, ((V >> 20) & 1) ? 7 : 2, L::CK>(ceb, clut, crl, ct0, ct1, q[0], q[1], A[j][h]);
        } else if (C12) {
          const uint32_t T0 = h ? p.U0 : p.T0, T1 = h ? p.U1 : p.T1;
          if (V & 1) {
            dec1(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec1(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);
            dec1(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec1(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);
          } else {
            dec0(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec0(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);
            dec0(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec0(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; i++) { A[j][h][4 * i] = q[i].x; A[j][h][4 * i + 1] = q[i].y; A[j][h][4 * i + 2] = q[i].z; A[j][h][4 * i + 3] = q[i].w; }
        }
      }
    if constexpr (((V >> 25) & 1) != 0) {  // pw21 router m=128/256 (V bit 25): the decoded W chunk (hi + lo) in registers
      // multiplies every n8 token tile of the CTA in turn; tile n's x fragment is loaded at use (ld.global.nc, L1 shared
      // by the CTA's row-tile warps); one accumulator per (row tile, token tile)
      static_assert(XS == 2 && !L::BK, "token loop: x at use, register W ring");
      if (u + ST < KU) ld(s, u + ST);
      if ((C12 || CE) && LDEC) {
#pragma unroll
        for (int j = 0; j < RT; j++)
          while ((nx >> 20) == (uint32_t)(u * RT + j)) {
            if (lane == (int)((nx >> 15) & 31)) {
              const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);
#pragma unroll
              for (int h = 0; h < NA; h++)
#pragma unroll
                for (int i = 0; i < 16; i++) if (i == (int)r && h == (int)hm) A[j][h][i] ^= xr;
            }
            nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;
          }
      }
#pragma unroll
      for (int n = 0; n < MT; n++) {
        const __nv_bfloat16* xq = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + (c0 + u) * 64 + t * 16;
        const uint4 b0 = gx(xq), b1 = gx(xq + 8);
        const uint32_t Bq[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
          for (int j = 0; j < RT; j++)
#pragma unroll
            for (int h = 0; h < NA; h++) hmma(acc[j][n][0], A[j][h] + 4 * q, Bq[2 * q], Bq[2 * q + 1]);
      }
      return;
    }
    if constexpr (L::BK) {  // the slot's last chunk is decoded into registers: refill it with the group NS ahead
      const int grp = u / L::CU;
      if (u % L::CU == L::CU - 1 && grp + L::NS < L::G) {
        __syncwarp();
        if (lane == 0) {
          if constexpr (!(V & 256)) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // V bit 8: no proxy fence
          bissue(grp % L::NS, grp + L::NS);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < MT; n++) {
      uint4 b0, b1;
      if (XS == 1) {
        const uint32_t a = sb + ((wk * KU + u) * TK + n * 8 + g) * 128;
        b0 = lds4(a + (((2 * t) ^ g) << 4)); b1 = lds4(a + (((2 * t + 1) ^ g) << 4));
      } else if (XS == 2) { b0 = xd[n % (XS == 2 ? MT : 1)][0]; b1 = xd[n % (XS == 2 ? MT : 1)][1]; }
      else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }
      B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;
    }
    if constexpr (LAD == 2 || LAD == 3) {  // ladder L1/L2: consume x (and the decoded A) instead of the mma
#pragma unroll
      for (int n = 0; n < MT; n++)
#pragma unroll
        for (int i = 0; i < 8; i++) sk ^= B[n][i];
      if constexpr (LAD == 3) {
#pragma unroll
        for (int j = 0; j < RT; j++)
#pragma unroll
          for (int h = 0; h < NA; h++)
#pragma unroll
            for (int i = 0; i < 16; i++) sk ^= A[j][h][i];
      }
    }
    if (u + ST < KU) ld(s, u + ST);
    if ((C12 || CE) && LDEC) {
#pragma unroll
      for (int j = 0; j < RT; j++)
        while ((nx >> 20) == (uint32_t)(u * RT + j)) {
          const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);
          gv_fix_pred(A[j][0],r,xr,lane,(nx>>15)&31,hm);
          nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;
        }
    }
    if constexpr (LMMA) {
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
      for (int j = 0; j < RT; j++)
#pragma unroll
        for (int n = 0; n < MT; n++)
#pragma unroll
          for (int h = 0; h < NA; h++) hmma(acc[j][n][(q * NA + h) % NC], A[j][h] + 4 * q, B[n][2 * q], B[n][2 * q + 1]);
    }
  };
  if (V & 2) {  // rolled: small code (cold instruction fetch), no cross-group load hoisting
#pragma unroll 1
    for (int u0 = 0; u0 < KU; u0 += ST)
#pragma unroll
      for (int s = 0; s < ST; s++) if (u0 + s < KU) step(u0 + s, s);
  } else {
#pragma unroll
    for (int u = 0; u < KU; u++) step(u, u % ST);
  }
  if constexpr (LAD != 0) {  // ladder: keep the work alive with a store that never happens in practice, then exit
    if constexpr (LAD == 4) {
#pragma unroll
      for (int j = 0; j < RT; j++)
#pragma unroll
        for (int n = 0; n < MT; n++)
#pragma unroll
          for (int c = 0; c < NC; c++) sk ^= __float_as_uint(acc[j][n][c][0]) ^ __float_as_uint(acc[j][n][c][1]) ^ __float_as_uint(acc[j][n][c][2]) ^ __float_as_uint(acc[j][n][c][3]);
    }
    if (sk == (p.T0 ^ 0x9e3779b9u)) ((float*)p.ws)[threadIdx.x] = __uint_as_float(sk);
    return;
  }
  float4 f[RT][MT];
#pragma unroll
  for (int j = 0; j < RT; j++)
#pragma unroll
    for (int n = 0; n < MT; n++) {
      f[j][n] = make_float4(acc[j][n][0][0], acc[j][n][0][1], acc[j][n][0][2], acc[j][n][0][3]);
#pragma unroll
      for (int c = 1; c < NC; c++) add4(f[j][n], make_float4(acc[j][n][c][0], acc[j][n][c][1], acc[j][n][c][2], acc[j][n][c][3]));
    }
  if (WK == 1 && S == 1) {
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int n = 0; n < MT; n++) if (n * 8 + 2 * t < p.m) emit<O>(p, ((wr * RT + j) * MT + n) * 32 + lane, row0, f[j][n], MT);
    return;
  }
  float4* cs = red + WK * NI;
#pragma unroll
  for (int j = 0; j < RT; j++)
#pragma unroll
    for (int n = 0; n < MT; n++) red[wk * NI + ((wr * RT + j) * MT + n) * 32 + lane] = f[j][n];
  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // acquire-poll the tile's zero flag (H100 probe: 0.35 us under volatile + fence)
    if (threadIdx.x == 0) {
      const int* fl = p.cnt + 2 * (bz * GX + bx) + 1, tgt = tk / S + 1;
      unsigned spins_ = 0;  // critic (pw27h): bounded wait; a stuck zeroer aborts visibly instead of hanging to the timeout
      while (true) { int v_; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v_) : "l"(fl) : "memory"); if (v_ >= tgt) break; if (++spins_ > (1u << 24)) asm volatile("trap;"); }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (((V >> 28) & 1) != 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");  // P1 (V bit 28): PDL zero kernel done
#endif
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v = red[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) add4(v, red[q * NI + idx]);
    if (S == 1) emit<O>(p, idx, row0, v, MT);
    else if constexpr (((V >> 26) & 15) != 0) redemit<O>(p, idx, row0, v, MT);  // pw27: K split reduced by red.add, no cluster
    else {
      cs[idx] = v;
      if constexpr ((V & 4) != 0) __stcg(p.ws + ((size_t)(bz * GX + bx) * S + by) * NI + idx, v);  // pw11 (B): partial to its ws slot
    }
  }
  if (S == 1) return;
  if constexpr (((V >> 26) & 15) != 0) return;
  if constexpr ((V & 4) != 0) {  // pw11 (B): no cluster; the last-arriving CTA of the n-block sums the KS partials from L2
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");  // release this thread's partial stores (lighter than __threadfence's fence.sc)
    __syncthreads();
    __shared__ int gxlast;
    if (threadIdx.x == 0) gxlast = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;
    __syncthreads();
    if (!gxlast) return;
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");  // acquire the other CTAs' partials
    const float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;
    for (int idx = threadIdx.x; idx < NI; idx += NT) {
      if (!live(idx, MT, p.m)) continue;
      float4 v = cs[idx];
#pragma unroll
      for (int q = 0; q < S; q++) if (q != by) add4(v, __ldcg(wsp + q * NI + idx));
      emit<O>(p, idx, row0, v, MT);
    }
    if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;  // self-cleaning for graph replay
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  uint32_t rk; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rk));
  constexpr int PER = (NI + S - 1) / S;
  const uint32_t ca = (uint32_t)__cvta_generic_to_shared(cs);
  for (int idx = rk * PER + threadIdx.x; idx < min(NI, (int)(rk + 1) * PER); idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v[S];
#pragma unroll
    for (int q = 0; q < S; q++) {
      uint32_t ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(ca + idx * 16), "r"(q));
      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v[q].x), "=f"(v[q].y), "=f"(v[q].z), "=f"(v[q].w) : "r"(ra) : "memory");
    }
#pragma unroll
    for (int q = 1; q < S; q++) add4(v[0], v[q]);
    emit<O>(p, idx, row0, v[0], MT);
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#else
  float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;
  for (int idx = threadIdx.x; idx < NI; idx += NT) wsp[by * NI + idx] = cs[idx];
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int idx = threadIdx.x; idx < NI; idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v = __ldcg(wsp + idx);
    for (int q = 1; q < S; q++) add4(v, __ldcg(wsp + q * NI + idx));
    emit<O>(p, idx, row0, v, MT);
  }
  if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;
#endif
  }
}


__global__ void p1zero(uint4* o, int n16) {  // P1 (V bit 28): the PDL primary, lets the gv grid launch at once
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) o[i] = make_uint4(0u, 0u, 0u, 0u);
}
template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int RT, int XS, int V>
static int64_t gvl(const G& p, cudaStream_t st, int occ) {
  constexpr int NI = WR * RT * MT * 32;
  auto k = gv<FMT, MT, ST, WR, WK, KU, S, RT, XS, V>;
  if constexpr ((FMT == 1 && MT == 1 && ST == 1 && WR == 2 && WK == 16 && KU == 8 && S == 1 && RT == 1 && XS == 0 && V == 3) ||
      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||
      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||
      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||
      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||
      (FMT == 1 && MT == 2 && ST == 2 && WR == 1 && WK == 4 && KU == 16 && S == 1 && RT == 1 && XS == 2 && V == 1) ||
      (FMT == 1 && MT == 1 && ST == 2 && WR == 1 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1)) {
    const bool pooler = p.N == 4096 && p.K == 8192 && ((MT == 1 && (p.m == 1 || p.m == 8)) || (MT == 2 && p.m == 16));
    const bool unpooler = MT == 2 && p.N == 8192 && p.K == 4096 && p.m == 16;
    if (pooler || unpooler) k = gv_predxor<FMT, MT, ST, WR, WK, KU, S, RT, XS, V>;
  }
  if (p.N % (16 * WR * RT) || p.K != S * WK * KU * 64 || p.m < 1) return -1;
  const size_t sm = (XS == 1 ? (size_t)WK * KU * MT * 8 * 128 : 0) + ((WK > 1 || S > 1) ? (size_t)(WK + 1) * NI * 16 : 0)
                  + (size_t)(GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::BAR + GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::RING)
                  + (size_t)(GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::CLUT + GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::CRING);
  static bool once = false;
  if (!once) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    if ((V >> 17) & 1) { cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 0); cudaGetLastError(); }  // pw16
    if (S > 8) { cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaGetLastError(); }
    once = true;
  }
  static int cc = 0;
  if (!cc) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev); }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((p.m + 8 * MT - 1) / (8 * MT), p.N / (16 * WR * RT), S + (((V >> 29) & 1) ? 1 : 0)); cfg.blockDim = dim3(WR * WK * 32); cfg.dynamicSmemBytes = sm; cfg.stream = st;
  cudaLaunchAttribute at[1];
  const bool clu = S > 1 && cc >= 9 && !(V & 4) && !((V >> 26) & 15);  // pw11: V bit 2 = global last-arriver reduction, no cluster
  if (occ == 2) { cudaFuncAttributes fa; if (cudaFuncGetAttributes(&fa, k) != cudaSuccess) { cudaGetLastError(); return -1; } return fa.numRegs; }  // pw14
  if (occ) {  // pw11: how many CTAs of this launch can be co-resident (clusters: cudaOccupancyMaxActiveClusters)
    int n = 0;
    if (clu) {
      at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = S; cfg.attrs = at; cfg.numAttrs = 1;
      if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) { cudaGetLastError(); return -1; }
      return (int64_t)n * S;
    }
    int dev, sms; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, WR * WK * 32, sm) != cudaSuccess) { cudaGetLastError(); return -1; }
    return (int64_t)n * sms;
  }
  if (clu) { at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = S; cfg.attrs = at; cfg.numAttrs = 1; }
  if constexpr (((V >> 28) & 1) != 0) {
    const int n16 = (int)(((size_t)p.m * p.N * sizeof(typename std::conditional<FMT == 2 || FMT == 3, float, __nv_bfloat16>::type)) / 16);
    p1zero<<<(n16 + 255) / 256 < 8 ? (n16 + 255) / 256 : 8, 256, 0, st>>>((uint4*)p.out, n16);
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1; cfg.attrs = at; cfg.numAttrs = 1;
  }
  const cudaError_t r = cudaLaunchKernelEx(&cfg, k, p);
  if (r != cudaSuccess) cudaGetLastError();
  return (int64_t)r;
}

// FP32 router, small m: CTA = R full rows (no cross-CTA reduction), 512 threads split K, fp32 weights read once
template <int M, int R, int NT = 512>
__global__ void __launch_bounds__(NT) rr(const float4* W, const __nv_bfloat16* x, float* out, int m, int N, int K) {
  __shared__ float red[NT / 32][R * M];
  const int t = threadIdx.x, lane = t & 31, w = t >> 5, K4 = K >> 2, row0 = blockIdx.x * R;
  constexpr int NI = 2048 / NT;  // float4 per thread per row (K = 8192)
  float4 wv[R][NI];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int i = 0; i < NI; i++) { const uint4 u = gnc(W + (size_t)(row0 + r) * K4 + t + i * NT); wv[r][i] = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w)); }
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int q = 0; q < M; q++) acc[r][q] = 0.f;
#pragma unroll
  for (int i = 0; i < NI; i++)
#pragma unroll
    for (int q = 0; q < M; q++) {
      if (q < m) {
        const uint2 xv = __ldg((const uint2*)(x + (size_t)q * K) + t + i * NT);
        const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)&xv.x), b = __bfloat1622float2(*(const __nv_bfloat162*)&xv.y);
#pragma unroll
        for (int r = 0; r < R; r++) acc[r][q] = fmaf(wv[r][i].w, b.y, fmaf(wv[r][i].z, b.x, fmaf(wv[r][i].y, a.y, fmaf(wv[r][i].x, a.x, acc[r][q]))));
      }
    }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int q = 0; q < M; q++) {
      float v = acc[r][q];
#pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      if (lane == 0) red[w][r * M + q] = v;
    }
  __syncthreads();
  if (t < R * M && t % M < m) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; i++) v += red[i][t];
    out[(size_t)(t % M) * N + row0 + t / M] = v;
  }
}

// ---------------------------------------------------------------- pw22: router m = 128 / 256 as a split-K GEMM
// out[tok][n] (fp32) = sum_k x[tok][k] (hi[n][k] + lo[n][k]), hi / lo = the BF16 split of the FP32 router weights, both
// products accumulated in fp32 by the same mma.sync (as SGLang above 8 tokens). CTA (n tile of BN, K split of KR, token
// block of 128): every x row slice (128 x KR) and hi / lo row slice (BN x KR) is requested up front with 16-B cp.async
// into XOR-swizzled smem (16-B chunk c of row r at r*KR*2 + ((c ^ (r & 7)) << 4): ldmatrix rows hit distinct banks),
// one wait, then KR/16 k16 steps of ldmatrix.x4 + mma.sync m16n8k16 (A = x rows, B = W rows: both K-major). 8 warps:
// warp w owns tokens 32 (w & 3) .. +31 and n 0.5 BN (w >> 2) .. +0.5 BN. Rows >= m are zero-filled (src-size 0).
// RED 0: red.global.add.v2.f32 into an output zeroed by the caller (a memset node in the same graph);
// RED 1: fp32 partial to a workspace slot, per-(token block, n tile) counter, the last arriving CTA sums the KS slots.
__device__ __forceinline__ void rs_cpa(uint32_t dst, const void* src, uint32_t sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void rs_ldm4(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void rs_red2(float* a, float x, float y) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(a), "f"(x), "f"(y) : "memory");
}
template <int BN, int KR, int RED>
__global__ void __launch_bounds__(256, 1) rsk(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out,
                                            float4* ws, int* cnt, int m, int N, int K) {
  constexpr int TOK = 128, CH = KR / 8, WN = BN / 2, NT8 = WN / 8, RB = KR * 2;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sx = (uint32_t)__cvta_generic_to_shared(smem), sh = sx + TOK * RB, sl = sh + BN * RB;
  const int nt = blockIdx.x, ks = blockIdx.y, tb = blockIdx.z, NTL = gridDim.x, KS = gridDim.y;
  const int n0 = nt * BN, k0 = ks * KR, t0 = tb * TOK;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  for (int i = tid; i < TOK * CH; i += 256) {
    const int r = i / CH, c = i - r * CH, tok = t0 + r;
    rs_cpa(sx + r * RB + ((c ^ (r & 7)) << 4), x + (size_t)min(tok, m - 1) * K + k0 + c * 8, tok < m ? 16u : 0u);
  }
  for (int i = tid; i < BN * CH; i += 256) {
    const int r = i / CH, c = i - r * CH;
    const size_t o = (size_t)(n0 + r) * K + k0 + c * 8;
    const uint32_t d = r * RB + ((c ^ (r & 7)) << 4);
    rs_cpa(sh + d, hi + o, 16u); rs_cpa(sl + d, lo + o, 16u);
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_all;\n" ::: "memory");
  __syncthreads();
  const int wt = w & 3, wn = w >> 2;
  float acc[2][NT8][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < NT8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  const int ar = lane & 15, ac = lane >> 4;                 // A: row (lane & 15) of the m16 tile, k chunk + (lane >> 4)
  const int bj = lane >> 3, br = (bj >> 1) * 8 + (lane & 7), bc = bj & 1;  // B: n row of the n16 pair, k chunk + (j & 1)
#pragma unroll 4
  for (int q = 0; q < KR / 16; q++) {
    uint32_t a[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      const int r = wt * 32 + mi * 16 + ar, c = 2 * q + ac;
      rs_ldm4(sx + r * RB + ((c ^ (r & 7)) << 4), a[mi]);
    }
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int nb = 0; nb < NT8 / 2; nb++) {
        const int r = wn * WN + nb * 16 + br, c = 2 * q + bc;
        uint32_t b[4];
        rs_ldm4((h ? sl : sh) + r * RB + ((c ^ (r & 7)) << 4), b);
#pragma unroll
        for (int mi = 0; mi < 2; mi++) {
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[mi][2 * nb][0]), "+f"(acc[mi][2 * nb][1]), "+f"(acc[mi][2 * nb][2]), "+f"(acc[mi][2 * nb][3])
            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[0]), "r"(b[1]));
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[mi][2 * nb + 1][0]), "+f"(acc[mi][2 * nb + 1][1]), "+f"(acc[mi][2 * nb + 1][2]), "+f"(acc[mi][2 * nb + 1][3])
            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[2]), "r"(b[3]));
        }
      }
  }
  if constexpr (RED == 0) {
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
      for (int j = 0; j < NT8; j++) {
        const int tok = t0 + wt * 32 + mi * 16 + g, n = n0 + wn * WN + j * 8 + 2 * t;
        if (tok < m) rs_red2(out + (size_t)tok * N + n, acc[mi][j][0], acc[mi][j][1]);
        if (tok + 8 < m) rs_red2(out + (size_t)(tok + 8) * N + n, acc[mi][j][2], acc[mi][j][3]);
      }
  } else {
    constexpr int NF = 2 * NT8 * 32 * 8;  // float4 fragments per CTA partial (8 warps)
    float4* slot = ws + ((size_t)(tb * NTL + nt) * KS + ks) * NF;
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
      for (int j = 0; j < NT8; j++) __stcg(slot + ((w * 2 + mi) * NT8 + j) * 32 + lane, make_float4(acc[mi][j][0], acc[mi][j][1], acc[mi][j][2], acc[mi][j][3]));
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if (tid == 0) last = atomicAdd(cnt + tb * NTL + nt, 1) == KS - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float4* base = ws + (size_t)(tb * NTL + nt) * KS * NF;
    for (int i = tid; i < NF; i += 256) {
      float4 v = __ldcg(base + i);
      for (int k2 = 1; k2 < KS; k2++) { const float4 u = __ldcg(base + (size_t)k2 * NF + i); v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      const int l = i & 31, f = i >> 5, j = f % NT8, mi = (f / NT8) & 1, ww = f / NT8 / 2;
      const int tok = t0 + (ww & 3) * 32 + mi * 16 + (l >> 2), n = n0 + (ww >> 2) * WN + j * 8 + 2 * (l & 3);
      if (tok < m) { out[(size_t)tok * N + n] = v.x; out[(size_t)tok * N + n + 1] = v.y; }
      if (tok + 8 < m) { out[(size_t)(tok + 8) * N + n] = v.z; out[(size_t)(tok + 8) * N + n + 1] = v.w; }
    }
    if (tid == 0) cnt[tb * NTL + nt] = 0;  // self-cleaning for graph replay
  }
}
// ---------------------------------------------------------------- pw23: pipelined router split-K (rsk2)
// rsk with (1) the K slice loaded in NSTG commit groups, all issued up front; stage s is multiplied after
// cp.async.wait_group(NSTG - 1 - s) + a CTA barrier, so the mma of stage s overlaps the landing of s + 1 ..;
// (2) TOKS = 128 or 256 tokens per CTA: at m = 256 one CTA holds both 128-token blocks and every ldmatrix'd W fragment
// feeds MI = TOKS / 64 m16 tiles per warp (the W chain is not doubled); (3) RED 0 = red.add into an output zeroed by a
// memset node; RED 2 = red.add into a persistent fp32 workspace (zero at prepare), then per output tile a counter: the
// CTA that completes the tile copies it ws -> out and re-zeroes its ws tile and the counter (self-cleaning).
template <int BN, int KR, int NSTG, int TOKS, int RED, int MINB>
__global__ void __launch_bounds__(256, MINB) rsk2(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out,
                                                 float* ws, int* cnt, int m, int N, int K) {
  constexpr int CH = KR / 8, CS = CH / NSTG, WN = BN / 2, NT8 = WN / 8, RB = KR * 2, MI = TOKS / 64, QS = KR / 16 / NSTG;
  static_assert(CH % NSTG == 0 && NT8 % 2 == 0, "stages / n tiles");
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sx = (uint32_t)__cvta_generic_to_shared(smem), sh = sx + TOKS * RB, sl = sh + BN * RB;
  const int nt = blockIdx.x, ks = blockIdx.y, tb = blockIdx.z, NTL = gridDim.x, KS = gridDim.y;
  const int n0 = nt * BN, k0 = ks * KR, t0 = tb * TOKS;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < NSTG; s++) {  // stage s = 16-B chunks [s CS, (s + 1) CS) of every row
    for (int i = tid; i < TOKS * CS; i += 256) {
      const int r = i / CS, c = s * CS + i - (i / CS) * CS, tok = t0 + r;
      rs_cpa(sx + r * RB + ((c ^ (r & 7)) << 4), x + (size_t)min(tok, m - 1) * K + k0 + c * 8, tok < m ? 16u : 0u);
    }
    for (int i = tid; i < BN * CS; i += 256) {
      const int r = i / CS, c = s * CS + i - (i / CS) * CS;
      const size_t o = (size_t)(n0 + r) * K + k0 + c * 8;
      const uint32_t d = r * RB + ((c ^ (r & 7)) << 4);
      rs_cpa(sh + d, hi + o, 16u); rs_cpa(sl + d, lo + o, 16u);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  const int wt = w & 3, wn = w >> 2;
  float acc[MI][NT8][4];
#pragma unroll
  for (int i = 0; i < MI; i++)
#pragma unroll
    for (int j = 0; j < NT8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  const int ar = lane & 15, ac = lane >> 4;
  const int bj = lane >> 3, br = (bj >> 1) * 8 + (lane & 7), bc = bj & 1;
#pragma unroll
  for (int s = 0; s < NSTG; s++) {
    if (s == 0) asm volatile("cp.async.wait_group %0;\n" :: "n"(NSTG - 1) : "memory");
    else if (s == 1) asm volatile("cp.async.wait_group %0;\n" :: "n"(NSTG > 1 ? NSTG - 2 : 0) : "memory");
    else if (s == 2) asm volatile("cp.async.wait_group %0;\n" :: "n"(NSTG > 2 ? NSTG - 3 : 0) : "memory");
    else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
#pragma unroll 2
    for (int qq = 0; qq < QS; qq++) {
      const int q = s * QS + qq;
      uint32_t a[MI][4];
#pragma unroll
      for (int mi = 0; mi < MI; mi++) {  // warp wt owns tokens 32 wt .. of each 128-token block: mi = (block, m16)
        const int r = (mi >> 1) * 128 + wt * 32 + (mi & 1) * 16 + ar, c = 2 * q + ac;
        rs_ldm4(sx + r * RB + ((c ^ (r & 7)) << 4), a[mi]);
      }
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int nb = 0; nb < NT8 / 2; nb++) {
          const int r = wn * WN + nb * 16 + br, c = 2 * q + bc;
          uint32_t b[4];
          rs_ldm4((h ? sl : sh) + r * RB + ((c ^ (r & 7)) << 4), b);
#pragma unroll
          for (int mi = 0; mi < MI; mi++) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[mi][2 * nb][0]), "+f"(acc[mi][2 * nb][1]), "+f"(acc[mi][2 * nb][2]), "+f"(acc[mi][2 * nb][3])
              : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[0]), "r"(b[1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[mi][2 * nb + 1][0]), "+f"(acc[mi][2 * nb + 1][1]), "+f"(acc[mi][2 * nb + 1][2]), "+f"(acc[mi][2 * nb + 1][3])
              : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[2]), "r"(b[3]));
          }
        }
    }
  }
  float* dst = RED == 0 ? out : ws;
#pragma unroll
  for (int mi = 0; mi < MI; mi++)
#pragma unroll
    for (int j = 0; j < NT8; j++) {
      const int tok = t0 + (mi >> 1) * 128 + wt * 32 + (mi & 1) * 16 + g, n = n0 + wn * WN + j * 8 + 2 * t;
      if (tok < m) rs_red2(dst + (size_t)tok * N + n, acc[mi][j][0], acc[mi][j][1]);
      if (tok + 8 < m) rs_red2(dst + (size_t)(tok + 8) * N + n, acc[mi][j][2], acc[mi][j][3]);
    }
  if constexpr (RED == 2) {  // the CTA completing this (token block, n tile) copies it to out and re-zeroes it
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if (tid == 0) last = atomicAdd(cnt + tb * NTL + nt, 1) == KS - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int rows = min(TOKS, m - t0);
    for (int i = tid; i < rows * (BN / 4); i += 256) {
      const int r = i / (BN / 4), c4 = i - r * (BN / 4);
      float4* src = (float4*)(ws + (size_t)(t0 + r) * N + n0) + c4;
      const float4 v = __ldcg(src);
      __stcg(src, make_float4(0.f, 0.f, 0.f, 0.f));
      ((float4*)(out + (size_t)(t0 + r) * N + n0))[c4] = v;
    }
    if (tid == 0) cnt[tb * NTL + nt] = 0;
  }
}
template <int BN, int KR, int NSTG, int TOKS, int RED, int MINB>
static int rs2_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, float* ws, long long wsn, int* cnt, int cntn,
                  int m, int N, int K, cudaStream_t st) {
  constexpr int SM = (TOKS + 2 * BN) * KR * 2;
  if (N % BN || K % KR || m < 1) return -4;
  const int TB = (m + TOKS - 1) / TOKS, KS = K / KR, NTL = N / BN;
  if (RED == 2 && ((long long)TB * TOKS * N > wsn || TB * NTL > cntn)) return -5;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(rsk2<BN, KR, NSTG, TOKS, RED, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  rsk2<BN, KR, NSTG, TOKS, RED, MINB><<<dim3(NTL, KS, TB), 256, SM, st>>>(x, hi, lo, out, ws, cnt, m, N, K);
  return (int)cudaGetLastError();
}
// variant: 0 = pw22's rs64k32 (in-run reference); 5-11 = rsk2 (see RSP in the Python part)
template <int BN, int KR, int RED>
static int rs_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, float4* ws, long long wsn, int* cnt, int cntn,
                 int m, int N, int K, cudaStream_t st) {
  constexpr int SM = (128 + 2 * BN) * KR * 2;
  if (N % BN || K % KR || m < 1) return -4;
  const int TB = (m + 127) / 128, KS = K / KR, NTL = N / BN;
  if (RED == 1 && ((long long)TB * NTL * KS * (BN / 16) * 2 * 32 * 8 > wsn || TB * NTL > cntn)) return -5;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(rsk<BN, KR, RED>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  rsk<BN, KR, RED><<<dim3(NTL, KS, TB), 256, SM, st>>>(x, hi, lo, out, ws, cnt, m, N, K);
  return (int)cudaGetLastError();
}
int rs_launch(int v, const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, float4* ws, long long wsn, int* cnt, int cntn,
              int m, int N, int K, cudaStream_t st) {
  switch (v) {
    case 0: return rs_go<64, 256, 0>(x, hi, lo, out, ws, wsn, cnt, cntn, m, N, K, st);
    case 5: return rs2_go<64, 256, 4, 128, 0, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);
    case 6: return rs2_go<64, 256, 2, 128, 0, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);
    case 7: return rs2_go<64, 128, 2, 128, 0, 2>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);
    case 8: return rs2_go<64, 256, 4, 128, 2, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);
    case 9: return rs2_go<64, 256, 4, 256, 0, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);
    case 10: return rs2_go<64, 128, 2, 256, 0, 2>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);
    case 11: return rs2_go<64, 256, 4, 256, 2, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);
  }
  return -2;
}
// ---------------------------------------------------------------- pw27 PROBE ladder for the 6-8 MB regime (no paths)
// pr_ldg: G CTAs x 256 threads, every 16-B load of the CTA's share issued at launch (NL per thread, ld.global.nc
// .L1::no_allocate), then RED 0: nothing; 1: 64 fp32 atomicAdds per CTA into a zeroed 8 KB output; 2: cluster-8 DSMEM
// sum of 64 floats per CTA, rank 0 writes. pr_blk: G CTAs, one lane issues the CTA's share as CHK-byte cp.async.bulk
// copies on one mbarrier at launch, then waits.
template <int NL, int RED>
__global__ void __launch_bounds__(256) pr_ldg(const uint4* buf, long long n16, float* out, uint32_t* sink) {
  const long long T = (long long)gridDim.x * 256, t = (long long)blockIdx.x * 256 + threadIdx.x;
  uint4 v[NL];
#pragma unroll
  for (int i = 0; i < NL; i++) { const long long j = t + (long long)i * T; v[i] = j < n16 ? gnc(buf + j) : make_uint4(0u, 0u, 0u, 0u); }
  uint32_t a = 0;
#pragma unroll
  for (int i = 0; i < NL; i++) a ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
  if constexpr (RED == 1) {
    __shared__ uint32_t sa[256];
    sa[threadIdx.x] = a;
    __syncthreads();
    if (threadIdx.x < 64) atomicAdd(out + (blockIdx.x * 64 + threadIdx.x) % 2048, (float)((sa[threadIdx.x] ^ sa[threadIdx.x + 64]) & 1u));
  } else if constexpr (RED == 2) {
    __shared__ float red[64];
    __shared__ uint32_t sa[256];
    sa[threadIdx.x] = a;
    __syncthreads();
    if (threadIdx.x < 64) red[threadIdx.x] = (float)((sa[threadIdx.x] ^ sa[threadIdx.x + 64]) & 1u);
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    uint32_t rk; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rk));
    if (rk == 0 && threadIdx.x < 64) {
      float s = 0.f;
      const uint32_t la = (uint32_t)__cvta_generic_to_shared(red + threadIdx.x);
#pragma unroll
      for (int q = 0; q < 8; q++) {
        uint32_t ra; float f;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(la), "r"(q));
        asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(f) : "r"(ra) : "memory");
        s += f;
      }
      out[(blockIdx.x / 8 * 64 + threadIdx.x) % 2048] = s;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  if (a == 0x9e3779b9u) sink[blockIdx.x] = a;
}
template <int CHK>
__global__ void __launch_bounds__(32) pr_blk(const uint8_t* buf, long long per, uint32_t* sink) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem), bar = sb + (uint32_t)per;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"((uint32_t)per) : "memory");
    for (long long o = 0; o < per; o += CHK)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   :: "r"(sb + (uint32_t)o), "l"(buf + blockIdx.x * per + o), "r"(CHK), "r"(bar) : "memory");
  }
  __syncwarp();
  asm volatile("{\n.reg .pred p;\nPRB_W:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra PRB_W;\n}\n" :: "r"(bar) : "memory");
  uint32_t a; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(a) : "r"(sb + threadIdx.x * 4));
  if (a == 0x9e3779b9u) sink[blockIdx.x] = a;
}
// kind: 0-3 ldg NL 16 / 8 / 4 / 2 (no reduction), 4 ldg NL 8 + red, 5 ldg NL 8 + cluster-8 DSMEM, 6 bulk 8 KB, 7 bulk 16 KB
int pr_launch(int kind, int G, const void* buf, long long bytes, float* out, uint32_t* sink, cudaStream_t st) {
  const long long n16 = bytes / 16;
  switch (kind) {
    case 0: pr_ldg<16, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;
    case 1: pr_ldg<8, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;
    case 2: pr_ldg<4, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;
    case 3: pr_ldg<2, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;
    case 4: pr_ldg<8, 1><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;
    case 5: {
      cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(G); cfg.blockDim = dim3(256); cfg.stream = st;
      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
      at[0].val.clusterDim.x = 8; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; cfg.attrs = at; cfg.numAttrs = 1;
      if (cudaLaunchKernelEx(&cfg, pr_ldg<8, 2>, (const uint4*)buf, n16, out, sink) != cudaSuccess) { cudaGetLastError(); return -3; }
      break;
    }
    case 6: case 7: {
      const long long per = bytes / G;
      const int chk = kind == 6 ? 8192 : 16384;
      if (per % chk || per > 200 * 1024) return -4;
      auto k = kind == 6 ? pr_blk<8192> : pr_blk<16384>;
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)per + 64) != cudaSuccess) { cudaGetLastError(); return -6; }
      k<<<G, 32, (int)per + 64, st>>>((const uint8_t*)buf, per, sink);
      break;
    }
    default: return -2;
  }
  return (int)cudaGetLastError();
}
int64_t rrrun(int64_t inst, torch::Tensor W, torch::Tensor x, torch::Tensor out) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  const float4* w = (const float4*)W.data_ptr(); const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr(); float* o = out.data_ptr<float>();
  if (K != 8192) return -1;
  switch (inst) {
    case 0: if (m > 1) return -1; rr<1, 1><<<N, 512, 0, st>>>(w, xp, o, m, N, K); break;
    case 1: if (m > 1) return -1; rr<1, 2><<<N / 2, 512, 0, st>>>(w, xp, o, m, N, K); break;
    case 2: if (m > 8) return -1; rr<8, 2><<<N / 2, 512, 0, st>>>(w, xp, o, m, N, K); break;
    case 3: if (m > 8) return -1; rr<8, 4><<<N / 4, 512, 0, st>>>(w, xp, o, m, N, K); break;
    case 4: if (m > 1) return -1; rr<1, 1, 256><<<N, 256, 0, st>>>(w, xp, o, m, N, K); break;
    case 5: if (m > 1) return -1; rr<1, 2, 256><<<N / 2, 256, 0, st>>>(w, xp, o, m, N, K); break;
    case 6: if (m > 1) return -1; rr<1, 1, 1024><<<N, 1024, 0, st>>>(w, xp, o, m, N, K); break;
    case 7: if (m > 1) return -1; rr<1, 2, 1024><<<N / 2, 1024, 0, st>>>(w, xp, o, m, N, K); break;
    default: return -2;
  }
  const cudaError_t r = cudaGetLastError();
  return (int64_t)r;
}

static int64_t gvgo(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U, int O) {
  G p;
  p.W = (const uint4*)W.data_ptr(); p.W2 = (const uint4*)W2.data_ptr(); p.x = (const __nv_bfloat16*)x.data_ptr(); p.out = out.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr(); p.ws = (float4*)ws.data_ptr(); p.cnt = cnt.data_ptr<int>();
  p.m = x.size(0); p.K = x.size(1); p.N = out.size(1); p.KC = p.K / 64;
  p.T0 = (uint32_t)(T & 0xffffffff); p.T1 = (uint32_t)((uint64_t)T >> 32); p.U0 = (uint32_t)(U & 0xffffffff); p.U1 = (uint32_t)((uint64_t)U >> 32);
  auto st = at::cuda::getCurrentCUDAStream();
  const int occ = O;
  switch (inst) {
@@CASES@@
  }
  return -2;
}
int64_t gvrun(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U) {
  return gvgo(inst, W, W2, x, out, esc, ws, cnt, T, U, 0);
}
int64_t gvocc(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U) {
  return gvgo(inst, W, W2, x, out, esc, ws, cnt, T, U, 1);
}
int64_t prrun(int64_t kind, int64_t G, torch::Tensor buf, torch::Tensor out, torch::Tensor sink) {
  return (int64_t)pr_launch((int)kind, (int)G, buf.data_ptr(), (long long)buf.numel() * buf.element_size(), out.data_ptr<float>(),
                            (uint32_t*)sink.data_ptr(), at::cuda::getCurrentCUDAStream());
}
int64_t rsrun(int64_t v, torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt) {
  if (x.size(1) != hi.size(1) || out.size(0) != x.size(0) || out.size(1) != hi.size(0)) return -10;
  return (int64_t)rs_launch((int)v, (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)hi.data_ptr(), (const __nv_bfloat16*)lo.data_ptr(),
                            out.data_ptr<float>(), (float4*)ws.data_ptr(), (long long)(ws.numel() / 4), cnt.data_ptr<int>(), (int)cnt.numel(),
                            (int)x.size(0), (int)out.size(1), (int)x.size(1), at::cuda::getCurrentCUDAStream());
}
int64_t gvregs(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U) {
  return gvgo(inst, W, W2, x, out, esc, ws, cnt, T, U, 2);
}
"""
# candidate launch geometries (WR, WK, KU, S, RT, XS) per (layer key, MT); FMT is c12 (1/3) with a bf16 (0/2) twin of the
# first geometry as the fallback when a 12-bit pack fails
# candidates per (layer key, MT): (WR, WK, KU, S, RT, XS) -> kernel variants V (bit 0: 9-op add decode, else 11-op table
# decode; bit 1: rolled K loop); H200 v15 judge: the v14 kernel (V 0) was faster at deep K, the rolled/9-op one (V 3) at m32
_cw__0, _cw__1, _cw__01 = (0,), (1,), (0, 1)
_cw_GVC = {  # H200 v16 log: V1 (unrolled, 9-op decode) wins most shapes, V3 (rolled) only pooler m1 at 1024 threads and qkv m16
    # pw33 (H100 lab, audits/p2-h100.md): short per-warp chains with many K-warps. WR = 2 row tiles per CTA (x shared by
    # the two row-tile warps through L1, no split-K): 72 CTAs x 32 warps (KU 8, ST 1) or x 16 warps (KU 16, x in
    # registers, ST 2); and one tile per CTA x 16 warps (KU 8, ST 1, x through L1) at 2 CTAs/SM (V bits 12-14 = minBlocks 2)
    ("qkv_gate", 1): [((1, 8, 16, 1, 1, 0), _cw__1), ((1, 4, 16, 2, 1, 0), _cw__01), ((1, 4, 8, 4, 1, 0), _cw__1), ((2, 16, 8, 1, 1, 2), _cw__1), ((1, 16, 8, 1, 1, 2, 1), (1 | 2 << 12,))],
    ("qkv_gate", 2): [((1, 4, 16, 2, 1, 0), _cw__1), ((1, 4, 8, 4, 1, 2), (1, 3)), ((1, 4, 16, 2, 1, 2), _cw__01), ((1, 4, 16, 2, 1, 2, 1), _cw__1), ((1, 4, 8, 4, 1, 2, 1), _cw__1),
                      ((2, 8, 16, 1, 1, 0, 2), _cw__1), ((2, 16, 8, 1, 1, 2), (3,)), ((1, 16, 8, 1, 1, 2, 1), (1 | 2 << 12,))],
    ("qkv_gate", 4): [((1, 8, 16, 1, 1, 2), _cw__01), ((1, 4, 16, 2, 1, 2), _cw__01), ((2, 4, 16, 2, 1, 2), _cw__1), ((1, 4, 8, 4, 1, 2, 1), _cw__01), ((1, 4, 8, 4, 1, 2), _cw__1), ((1, 4, 16, 2, 1, 2, 1), _cw__1)],
    ("o", 1): [((1, 8, 2, 1, 1, 0), _cw__01), ((2, 4, 4, 1, 1, 0), _cw__1), ((1, 4, 4, 1, 1, 0), _cw__1)],
    ("o", 2): [((1, 8, 2, 1, 1, 0), _cw__01), ((2, 4, 4, 1, 1, 0), _cw__1), ((2, 4, 4, 1, 1, 2), _cw__1), ((1, 8, 2, 1, 1, 2), _cw__1), ((1, 4, 4, 1, 1, 2, 1), _cw__1)],
    ("o", 4): [((1, 4, 4, 1, 1, 2), _cw__01), ((2, 4, 4, 1, 1, 2), _cw__01), ((1, 8, 2, 1, 1, 0), _cw__1), ((1, 4, 4, 1, 1, 2, 1), _cw__01), ((1, 8, 2, 1, 1, 2), _cw__1), ((1, 8, 2, 1, 1, 2, 1), _cw__1)],
    ("pooler", 1): [((2, 8, 16, 1, 1, 0), _cw__01), ((2, 16, 8, 1, 1, 0), (3,)), ((1, 8, 16, 1, 1, 0), _cw__1)],
    ("pooler", 2): [((2, 8, 16, 1, 1, 0), _cw__01), ((1, 8, 16, 1, 1, 2), _cw__1), ((1, 8, 16, 1, 1, 0), _cw__1)],
    ("pooler", 4): [((1, 8, 16, 1, 1, 2), _cw__01), ((1, 4, 16, 2, 1, 2), _cw__1), ((2, 4, 16, 2, 1, 2), _cw__1)],
    ("unpooler_s", 1): [((1, 16, 4, 1, 1, 0), _cw__01), ((1, 8, 2, 4, 1, 0), _cw__1), ((1, 8, 4, 2, 1, 0), _cw__1)],
    ("unpooler", 2): [((1, 4, 16, 1, 1, 2), _cw__01), ((1, 4, 16, 1, 1, 0), _cw__1), ((1, 8, 8, 1, 1, 0), _cw__1)],
    ("unpooler", 4): [((1, 4, 16, 1, 1, 2), _cw__01), ((2, 4, 16, 1, 1, 2), _cw__1), ((1, 8, 8, 1, 1, 2), _cw__1)],
    # router: plain BF16 hi + lo fragments (FMT 2), every warp's units in flight at once, split-K over a 16-CTA cluster
    ("router", 1): [((1, 8, 1, 16, 1, 0), _cw__0), ((1, 4, 2, 16, 1, 0), _cw__0), ((1, 8, 2, 8, 1, 0), _cw__0)],
    ("router", 2): [((1, 8, 1, 16, 1, 0), _cw__0), ((1, 4, 2, 16, 1, 0), _cw__0), ((1, 8, 2, 8, 1, 0), _cw__0)],
    ("router", 4): [((1, 8, 1, 16, 1, 0), _cw__0), ((1, 4, 2, 16, 1, 0), _cw__0), ((1, 8, 2, 8, 1, 0), _cw__0)],
}
_cw_GVRB = []  # [(128, 4), (256, 4)]
_cw_GVB = {1: 1, 8: 1, 16: 2, 32: 4}  # bucket m -> MT (the kernel also runs m > 8 MT as token blocks in grid.x; slower than cuBLAS)


def _cw__gvst(geo):  # a 7th geometry field forces the register-ring depth
    if len(geo) == 7:
        return geo[6]
    wr, wk, ku, s, rt, xs = geo
    return 1 if wr * wk >= 32 else 3 if xs == 1 and rt == 1 else 2


def _cw__gvinst():
    out = []
    for (key, mt), geos in _cw_GVC.items():
        for k, (geo, vs) in enumerate(geos):
            if key == "router":
                out.append((2, mt, _cw__gvst(geo)) + geo[:6] + (0,))
                continue
            out += [(1, mt, _cw__gvst(geo)) + geo[:6] + (v,) for v in vs] + ([(0, mt, _cw__gvst(geo)) + geo[:6] + (0,)] if k == 0 else [])
    return list(dict.fromkeys(out))


# pw11 paths: (name, layer, buckets, (FMT, WR, WK, KU, S, RT, XS), V). V 1 = 9-op decode with r6's epilogue (S > 1:
# cluster DSMEM), V 5 = same kernel with the global last-arriver reduction (no cluster). Rows per CTA = 16 WR RT.
_cw_GX = True
_cw_GXP = []
_cw_GX11 = False  # pw17: pw11's wide-row gx paths never won (checks 824f32ce, f1e6a186, f03e2e77); not built
for _ms, _xs in (((1, 8), 0), ((16, 32), 2)):
    for _wr in (9, 8):  # 144 rows: 16 x 8 = 128 CTAs; 128 rows: 2304 = 18 x 128 -> 144 CTAs
        for _ab, _v in (("a", 1), ("b", 5)):
            if _ab == "a":  # pw12 trim: q144a (cluster 8 declined on the judge, 120 < 128) and q128a dropped
                continue
            _ms2 = tuple(m_ for m_ in _ms if not (_wr == 8 and m_ == 32))  # pw12 trim: q128b m=32 (L1-x, MT 4)
            if _ms2:
                _cw_GXP.append(("gx-q%d%s" % (16 * _wr, _ab), "qkv_gate", _ms2, (1, _wr, 1, 16, 8, 1, _xs), _v))
for _ab, _v in (("a", 1), ("b", 5)):
    if _ab == "b":  # pw12 trim: gx-q144a-s dropped (cluster 8 declined)
        _cw_GXP.append(("gx-q144%s-s" % _ab, "qkv_gate", (32,), (1, 9, 1, 16, 8, 1, 1), _v))
    _cw_GXP.append(("gx-p128%s" % _ab, "pooler", (16,), (1, 8, 2, 16, 4, 1, 2), _v))  # pw12 trim: m=32 L1-x (8 B spill) dropped
    _cw_GXP.append(("gx-p128%s-s" % _ab, "pooler", (32,), (1, 8, 2, 16, 4, 1, 1), _v))
    _cw_GXP.append(("gx-u128%s" % _ab, "unpooler", (16,), (1, 8, 2, 16, 2, 1, 2), _v))  # pw12 trim: m=32 L1-x dropped
    _cw_GXP.append(("gx-u128%s-s" % _ab, "unpooler", (32,), (1, 8, 2, 16, 2, 1, 1), _v))
_cw_GXP.append(("gx-o64-s", "o", (16, 32), (1, 4, 4, 4, 1, 1, 1), 1))
_cw_GXP.append(("gx-r12g8", "router", (1, 8, 16, 32), (3, 1, 8, 2, 8, 1, 0), 5))  # pw12 trim: r12c8 / r12c16 dropped
if not _cw_GX11:
    _cw_GXP = []


# pw12: the same kernels with W through a per-warp cp.async.bulk smem ring (V bit 3; slots 4/8; chunks per slot 1/2).
# Geometries: r6's judge-picked one per (layer, bucket) (job 23cecdef1bb54c9e), r6's 16-warp pooler alternative, and
# pw11's wide-row global-reduction geometries. An 8th geo field forces r6's register x-ring depth ST.
def _cw__bv(v, ns, cu=1, fence=False):
    return v | 8 | ({2: 0, 4: 1, 8: 2, 16: 3}[ns] << 4) | ({1: 0, 2: 1, 4: 2}[cu] << 6) | (0 if fence else 256)


_cw_GB = True
for _nm, _ly, _ms, _g, _v, _vars in (
        ("q", "qkv_gate", (1, 8), (1, 1, 8, 16, 1, 1, 0), 1, ((4, 1), (8, 1))),
        ("q144b", "qkv_gate", (1, 8), (1, 9, 1, 16, 8, 1, 0), 5, ((8, 1),)),
        ("q", "qkv_gate", (16,), (1, 1, 4, 8, 4, 1, 2, 1), 1, ((4, 1), (8, 1))),
        ("q144b", "qkv_gate", (16, 32), (1, 9, 1, 16, 8, 1, 2), 5, ((8, 1),)),
        ("q", "qkv_gate", (32,), (1, 1, 4, 16, 2, 1, 2, 1), 1, ((4, 1), (8, 1))),
        ("o", "o", (1, 8), (1, 1, 8, 2, 1, 1, 0), 0, ((4, 1),)),
        ("o", "o", (16,), (1, 1, 8, 2, 1, 1, 0), 1, ((4, 1),)),
        ("o64-s", "o", (16, 32), (1, 4, 4, 4, 1, 1, 1), 1, ((4, 1),)),
        ("p", "pooler", (1, 8), (1, 2, 16, 8, 1, 1, 0), 3, ((4, 1),)),
        ("p16w", "pooler", (1, 8, 16), (1, 2, 8, 16, 1, 1, 0), 1, ((4, 1), (8, 1), (4, 2))),
        ("p", "pooler", (32,), (1, 1, 8, 16, 1, 1, 2), 1, ((4, 1), (8, 1))),
        ("p128b", "pooler", (16, 32), (1, 8, 2, 16, 4, 1, 2), 5, ((4, 1),)),
        ("u", "unpooler", (1, 8), (1, 1, 16, 4, 1, 1, 0), 1, ((4, 1),)),
        ("u", "unpooler", (16,), (1, 1, 4, 16, 1, 1, 2), 1, ((4, 1), (8, 1))),
        ("u", "unpooler", (32,), (1, 1, 4, 16, 1, 1, 2), 0, ((4, 1), (8, 1))),
        ("u128b", "unpooler", (16, 32), (1, 8, 2, 16, 2, 1, 2), 5, ((4, 1),)),
        ("r", "router", (1, 8, 16), (2, 1, 8, 2, 8, 1, 0), 0, ((4, 1),)),
        ("r", "router", (32,), (2, 1, 4, 2, 16, 1, 0), 0, ((4, 1),)),
        ("r12g8", "router", (1, 8, 16, 32), (3, 1, 8, 2, 8, 1, 0), 5, ((4, 1),))):
    for _ns, _cu in _vars if _cw_GB else ():
        if True:  # pw21: no bulk-ring paths (gb-q-n4 never won)
            continue
        _cw_GXP.append(("gb-%s-n%d%s" % (_nm, _ns, "c%d" % _cu if _cu > 1 else ""), _ly, _ms, _g, _cw__bv(_v, _ns, _cu)))


# pw18: codec E v3 paths (FMT 4) on pw17's geometries (r6's judge-picked qkv 1.8.16, r6's 512-thread pooler 2.8.16,
# unpooler 1.4.16; qkv m=16 on 1.8.16 since pw17's 1.4.8 S4 cluster was declined on occupancy). V: base | bits 22-23 =
# log2 substreams (independent decode chains per lane) | bit 20 = LUT replicated per lane (32 KB, conflict-free) | bit 19
# = 32-word ring (not baked). Per (layer, m): K1 single LUT, K1 / K2 / K4 replicated. m=32, o and the router: r6.
_cw_GE = False  # pw21: codec E closed (pw17-pw20); r6 + router m=128/256 paths only
_cw__ER, _cw__EK2, _cw__EK4 = 1 << 20, 1 << 22, 2 << 22
_cw__GEG = {("qkv_gate", 1): (4, 1, 8, 16, 1, 1, 0), ("qkv_gate", 8): (4, 1, 8, 16, 1, 1, 0), ("qkv_gate", 16): (4, 1, 8, 16, 1, 1, 0),
        ("pooler", 1): (4, 2, 8, 16, 1, 1, 0), ("pooler", 8): (4, 2, 8, 16, 1, 1, 0), ("pooler", 16): (4, 2, 8, 16, 1, 1, 0),
        ("unpooler", 1): (4, 1, 4, 16, 1, 1, 0), ("unpooler", 8): (4, 1, 4, 16, 1, 1, 0), ("unpooler", 16): (4, 1, 4, 16, 1, 1, 2)}
_cw__GEV = (("", 0), ("r", _cw__ER), ("r-k2", _cw__ER | _cw__EK2), ("r-k4", _cw__ER | _cw__EK4))
_cw__GEN = {"qkv_gate": "q", "pooler": "p512", "unpooler": "u"}
# qkv (256 threads) carries the __launch_bounds__ minBlocks 2 override (V bits 12-14): r6's 144 CTAs need 2 per SM to stay in
# one wave on 132 SMs, which caps registers at 128. qkv and pooler m=16 (MT 2) K2 / K4 spill at 128 and are not built.
_cw_GEP = [("ge-%s%s" % (_cw__GEN[ly] if not (ly == "unpooler" and m <= 8) else "u16", sfx), ly, (m,), g, 1 | b | (2 << 12 if ly == "qkv_gate" else 0))
       for (ly, m), g in _cw__GEG.items() for sfx, b in _cw__GEV if not (ly != "unpooler" and m == 16 and b & (3 << 22))] if _cw_GE else []
# pw20 "lite" codec E paths at m = 1 / 8 (V bit 24): one substream, single LUT, plane ring ST 1 (8th geometry field), rolled
# K loop, one accumulator set, each unit decoded and consumed one k16 step at a time (4 A registers live): 64 registers,
# 0 spills (ptxas, sm_90a), so 1024 threads run per SM like r6's own m=1 geometry. __launch_bounds__ minBlocks (V bits
# 12-14) = 1024 / CTA threads. Geometries: pooler 2.16.8 (r6's m=1 geometry, 128 CTAs x 1024) and 1.16.8 (256 x 512, 2/SM);
# qkv 1.16.8 (144 x 512) and 1.8.16 (r6's, 144 x 256, up to 4/SM); unpooler (n = 1024) 1.8.8 (64 x 256).
_cw__EL = 1 << 24
_cw_GEPL = [("ge-l%s" % nm, ly, (m,), g, 1 | 2 | ((1024 // nt) << 12) | _cw__EL)
        for nm, ly, g, nt in (("p1k", "pooler", (4, 2, 16, 8, 1, 1, 0, 1), 1024), ("p16", "pooler", (4, 1, 16, 8, 1, 1, 0, 1), 512),
                              ("q16", "qkv_gate", (4, 1, 16, 8, 1, 1, 0, 1), 512), ("q8", "qkv_gate", (4, 1, 8, 16, 1, 1, 0, 1), 256),
                              ("u8", "unpooler", (4, 1, 8, 8, 1, 1, 0, 1), 256))
        for m in (1, 8)] if _cw_GE else []
_cw_GEP += _cw_GEPL
_cw_GXP += _cw_GEP

# pw27 (P1, the 6-8 MB regime): split-K without a cluster, reduced by red.add into an output zeroed by a memset node in
# the same graph (gv V bit 26), every W chunk of a warp requested at launch (ring depth ST = KU, 8th geometry field).
# Router: plain BF16 hi + lo (FMT 2), as r6 at m <= 32 (r6: cluster 8 / 16 DSMEM, 4.35-6.29 judge-us). Unpooler (rows
# 0..1023, K 4096) and o at m <= 8: r6's 12-bit pack (FMT 1, dec1).
_cw__RD = 1 << 26
_cw__ZF, _cw__PZ, _cw__XZ = 1 << 27, 1 << 28, 1 << 29
_cw_GRD = []
for _nm, _g, _ms, _vs in (("rk-s8", (2, 1, 8, 2, 8, 1, 0, 2), (8, 16, 32), "z"),           # 16 x 8 = 128 CTAs x 256 thr
                          ("rk-s16w8", (2, 1, 8, 1, 16, 1, 0, 1), (8, 16, 32), "z"),      # 256 CTAs x 256 thr, one chunk per warp
                          ("rk-s16w8", (2, 1, 8, 1, 16, 1, 0, 1), (8, 16), "x"),          # critic (pw27h): the x variant at m=32 is 272 CTAs > 264 resident slots
                          ("rk-s32", (2, 1, 4, 1, 32, 1, 0, 1), (8, 16), "x")):           # 512 CTAs x 128 thr
    for _c in _vs:
        _cw_GRD.append((_nm + _c, "router", _ms, _g, {"z": _cw__ZF, "x": _cw__XZ, "p": _cw__PZ}[_c]))  # P1 self-zeroing variants
for _nm, _ly, _g, _vs in (("uk-s4", "unpooler", (1, 1, 8, 2, 4, 1, 0, 2), "zx"),    # n=1024: 64 x 4 = 256 CTAs x 256 thr
                          ("uk-s4w4", "unpooler", (1, 1, 4, 4, 4, 1, 0, 4), "x")):    # 256 CTAs x 128 thr
    for _c in _vs:
        _cw_GRD.append((_nm + _c, _ly, (1, 8), _g, 1 | {"z": _cw__ZF, "x": _cw__XZ}[_c]))
_cw_GXP += _cw_GRD


# pw14 PROBE ladder on r6's own gv (judge-picked geometries of job 23cecdef1bb54c9e), never registered as paths:
# (layer, MT, geo (FMT, WR, WK, KU, S, RT, XS[, ST]), V, step). LAD (V bits 9-11) 1..4 = steps L0..L3; L4 = r6's real
# pick, timed separately. capNN = the full kernel with the __launch_bounds__ minBlocks override (V bits 12-14).
_cw_GL_P = (1, 2, 16, 8, 1, 1, 0)
_cw_GL_P4 = (1, 1, 8, 16, 1, 1, 2)
_cw_GL_Q = (1, 1, 8, 16, 1, 1, 0)
_cw_GL_Q4 = (1, 1, 4, 16, 2, 1, 2, 1)
_cw_GLAD = [("pooler", 1, _cw_GL_P, 3 | 1 << 9, "L0"), ("pooler", 1, _cw_GL_P, 3 | 4 << 9, "L3"),
        ("qkv_gate", 1, _cw_GL_Q, 1 | 1 << 9, "L0"), ("qkv_gate", 1, _cw_GL_Q, 1 | 4 << 9, "L3")]
_cw_GLAD += [(ly, 4, g, 1 | k << 9, "L%d" % (k - 1)) for ly, g in (("pooler", _cw_GL_P4), ("qkv_gate", _cw_GL_Q4)) for k in (1, 2, 3, 4)]
_cw_GLAD += [("pooler", 4, _cw_GL_P4, 1 | 4 << 12, "cap64"), ("pooler", 4, _cw_GL_P4, 1 | 1 << 12, "cap255"),
         ("qkv_gate", 4, _cw_GL_Q4, 1 | 1 << 12, "cap255"),
         ("pooler", 4, _cw_GL_P4, 1 | 8 | 2 << 4 | 256 | 1 << 9, "L0-bulk8")]
_cw_GLAD = []  # pw16: the pw14 ladder is not built (its result is in audits/r6-lineage.md)

# pw16: x cache-policy experiment on r6's own m=16/32 geometries (judge picks). V bits 15-16 = x load policy XP
# (0 r6: ld.global.nc, L1-allocating; 1: ld.global.cg, L1 bypass = r6's L1 reuse removed; 2: ld.global.nc.L1::evict_last);
# V bit 17 = PreferredSharedMemoryCarveout 0 (largest L1 the kernel's smem allows). W loads stay .nc.L1::no_allocate.
_cw_GCX = (("-xcg", 1 << 15), ("-xel", 2 << 15), ("-L1", 1 << 17), ("-xelL1", 2 << 15 | 1 << 17))
for _nm, _ly, _m, _g, _v in (("p", "pooler", 16, (1, 2, 8, 16, 1, 1, 0), 1), ("p", "pooler", 32, (1, 1, 8, 16, 1, 1, 2), 1),
                             ("u", "unpooler", 16, (1, 1, 4, 16, 1, 1, 2), 1), ("u", "unpooler", 32, (1, 1, 4, 16, 1, 1, 2), 0),
                             ("q", "qkv_gate", 16, (1, 1, 4, 8, 4, 1, 2, 1), 1), ("q", "qkv_gate", 32, (1, 1, 4, 16, 2, 1, 2, 1), 1)):
    for _sfx, _b in ():  # pw17: pw16's x-policy paths all lost (GCX); not built
        _cw_GXP.append(("gc-%s%s" % (_nm, _sfx), _ly, (_m,), _g, _v | _b))


def _cw__gxinst(geo7, v, bm):
    fmt, wr, wk, ku, s, rt, xs = geo7[:7]
    return (fmt, _cw_GVB.get(bm, 16), geo7[7] if len(geo7) > 7 else _cw__gvst((wr, wk, ku, s, rt, xs)), wr, wk, ku, s, rt, xs, v)


_cw_GVI = list(dict.fromkeys(_cw__gvinst() + [_cw__gxinst(g, v, bm) for _, _, ms, g, v in _cw_GXP for bm in ms]
                        + [_cw__gxinst(g, v, {1: 1, 2: 16, 4: 32}[mt]) for _, mt, g, v, _ in _cw_GLAD]))
_cw__gvmod = None


def _cw__gvext():
    global _cw__gvmod
    if _cw__gvmod is None:
        cases = "\n".join("    case %d: return gvl<%s>(p, st, occ);" % (i, ",".join(map(str, c))) for i, c in enumerate(_cw_GVI))
        _cw__gvmod = load_inline("gvp45_predxor_v2_%x" % (hash(tuple(_cw_GVI)) & 0xffffffff), cpp_sources="int64_t gvrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t); int64_t gvocc(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t); int64_t gvregs(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t); int64_t rrrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor); int64_t rsrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor); int64_t prrun(int64_t, int64_t, torch::Tensor, torch::Tensor, torch::Tensor);",
                             cuda_sources=_cw_GVCU.replace("@@CASES@@", cases), functions=["gvrun", "gvocc", "gvregs", "rrrun", "rsrun", "prrun"], extra_cuda_cflags=["-O3", "-lineinfo"], verbose=False)
    return _cw__gvmod


# code-word bit of each value's 3-bit offset and of its sign, per decode variant (see dec0 / dec1)
_cw__OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))
_cw__SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))


def _cw__c12(fr, dv=1):
    """bf16 fragments [T, KC, 4, 32, 8] -> (uint8 [T, KC, 3, 32, 16], table, escapes [E, 6] (tile, ch, j, lane, v, xor)) or None"""
    T, KC = fr.shape[:2]
    dev = fr.device
    b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 0xffff
    h7, sg = (b >> 8) & 127, b >> 15
    win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
    B = int(win.argmax())
    d = h7 - B
    inw = (d >= 0) & (d < 8)
    d = torch.where(inw, d, 0).long()
    C = ((d << torch.tensor(_cw__OS[dv], device=dev)) | (sg.long() << torch.tensor(_cw__SS[dv], device=dev))).sum(-1)
    C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
    lo = (b & 255).to(torch.uint8)
    p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
    data = torch.stack((p0, p1, p2), 2).contiguous()
    ei = (~inw).nonzero()
    esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
    tab = B * 0x01010101 if dv else sum((B + i) << (8 * i) for i in range(8))
    if not torch.equal(_cw__unc12(data, tab, esc, dv), b):
        return None
    return data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc


def _cw__unc12(data, tab, esc, dv):
    """independent decoder (mirrors the kernel's byte permutes) for the exactness proof"""
    T, KC = data.shape[:2]
    dev = data.device
    w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 0xffffffff
    L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
    C = w[:, :, 2].permute(0, 1, 3, 2)
    off = (C[..., None] >> torch.tensor(_cw__OS[dv], device=dev)) & 7
    sgn = (C[..., None] >> torch.tensor(_cw__SS[dv], device=dev)) & 1
    tb = torch.tensor([(tab >> (8 * i)) & 255 for i in range(8)], device=dev)
    hi = ((tab & 255) + off if dv else tb[off]) | (sgn << 7)
    lob = (L.permute(0, 1, 2, 4, 3)[..., None] >> (8 * torch.arange(4, device=dev))) & 255
    val = (hi << 8) | lob.reshape(T, KC, 4, 32, 8)
    if len(esc):
        t, c, j, l, vv, x = esc.t()
        val[t, c, j, l, vv] ^= x << 8
    return val.int()


def _cw__gvesc(esc, T, geo):
    """per-warp escape lists for one launch geometry (32 entries per warp, sorted by (unit, tile)); None if a list overflows.
    esc: [E, 7] (tile, chunk, step, lane, value, xor, matrix)"""
    wr, wk, ku, s, rt, xs = geo
    gx, nw = T // (wr * rt), wr * wk
    out = torch.full((gx * s * nw * 32,), -1, dtype=torch.int64, device=esc.device)
    e = esc[esc[:, 0] < T]
    if len(e):
        t, c, j, l, v, x, h = e.t()
        gw = ((c // (wk * ku)) * gx + t // (wr * rt)) * nw + ((c // ku) % wk) * wr + (t // rt) % wr
        seq = (c % ku) * rt + t % rt
        o = torch.argsort(gw * 4096 + seq)
        gw, ent = gw[o], ((seq << 20) | (l << 15) | ((j * 4 + v // 2) << 11) | ((v % 2) << 10) | (h << 9) | x)[o]
        rank = torch.arange(len(gw), device=gw.device) - torch.searchsorted(gw, gw)
        if int(rank.max()) >= 32:
            return None
        out[gw * 32 + rank] = ent
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).int()


def _cw__bk(m):
    return 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m == 128 else 256 if m == 256 else 0


def _cw__tm(fn, flush, it=15):
    """median replay time (ms) of a CUDA graph of fn, each replay after a read-only pass over a buffer larger than L2
    (the judge's cold-L2 method; a write flush leaves L2 dirty and penalises bandwidth-heavy kernels unevenly)"""
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); torch.cuda.synchronize()
        with torch.cuda.graph(g): fn()
    if _cw__FL[0] is not flush:
        _cw__FL[0], _cw__FL[1] = flush, torch.empty((), dtype=flush.dtype, device=flush.device)
    ts = []
    for _ in range(it):
        torch.sum(flush, 0, out=_cw__FL[1]); a = torch.cuda.Event(True); b = torch.cuda.Event(True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    ts.sort(); return ts[len(ts) // 2]


_cw__FL = [None, None]


def _cw__gvok(st, plan, exact, w, mr):
    """exact on every one-hot column, close on random rows"""
    ext, n, K = _cw__gvext(), exact.shape[0], exact.shape[1]
    mm = (8 if plan[0] in (1002, 1003) else 1) if plan[0] >= 1000 else 8 * _cw_GVI[plan[0]][1]
    dt = exact.dtype
    eye = torch.eye(K, dtype=torch.bfloat16, device=w.device).view(K // mm, mm, K)
    got = torch.empty((K // mm, mm, n), dtype=dt, device=w.device)
    for i in range(K // mm):
        if _cw__gvcall(st, plan, eye[i], got[i]):
            return False
    if not torch.equal(got.view(K, n), exact.t()):
        return False
    x = torch.randn((max(mm, mr), K), device=w.device).to(torch.bfloat16)
    out = torch.empty((max(mm, mr), n), dtype=dt, device=w.device)
    _cw__gvcall(st, plan, x, out)
    ref = x.double() @ w.double().T
    return bool(torch.isfinite(out).all()) and float((out.double() - ref).norm() / ref.norm()) < (2e-5 if dt == torch.float32 else 4e-3)


_cw_RRB = {1: (0, 6, 7)}  # P1: rr2/rr3 (no cross-CTA reduction) re-measured at m=8 on the H100; fp32 router kernels per bucket (m8 rr: 7.7-14.9 us on the H200, v12 4.7)


def _cw__name(i):
    return "rr%d" % (i - 1000) if i >= 1000 else ".".join(map(str, _cw_GVI[i]))


def _cw__gvcall(st, p, x, out):
    if 0 <= p[0] < 1000 and (_cw_GVI[p[0]][9] >> 26) & 1:  # pw27 red.add split-K: the output accumulates from zero
        out.zero_()
    if 0 <= p[0] < 1000 and (_cw_GVI[p[0]][9] >> 27) & 5:  # P1: per-instance ticket / zero-flag counters (self-zeroing)
        c = st.setdefault("p1cnt", {}).get(p[0])
        if c is None:
            c = st["p1cnt"][p[0]] = torch.zeros((2048,), dtype=torch.int32, device=x.device)
        return _cw__gvext().gvrun(p[0], p[1], p[5], x, out, p[2], st["gvws"], c, p[3], p[6])
    if p[0] == -7:  # pw22 router split-K
        return _cw__rscall(st, p, x, out)
    if p[0] >= 1000:
        return _cw__gvext().rrrun(p[0] - 1000, p[1], x, out)
    return _cw__gvext().gvrun(p[0], p[1], p[5], x, out, p[2], st["gvws"], st["gvcnt"], p[3], p[6])


def _cw__gvprep(st, flush):
    dev = flush.device
    st["gvws"] = torch.zeros((1 << 24,), dtype=torch.float32, device=dev)
    st["gvcnt"] = torch.zeros((1 << 16,), dtype=torch.int32, device=dev)
    noesc = torch.full((1 << 16,), -1, dtype=torch.int32, device=dev)
    st["gvlog"] = []
    ok = {}
    z = torch.zeros(1, device=dev)
    off = _cw__tm(lambda: z.zero_(), flush, 31)
    for layer in ("qkv_gate", "o", "pooler", "unpooler", "router"):
        hl = layer == "router"
        frs = list(st[layer]) if hl else [st[layer][0]]
        css = [[_cw__c12(f, dv) for f in frs] if _cw_GVC12 and not hl else [None] for dv in (0, 1)]
        c12 = all(c is not None for cs in css for c in cs)
        if c12:
            esc = torch.cat([torch.cat((c[2], torch.full_like(c[2][:, :1], h)), 1) for h, c in enumerate(css[1])])
            st.setdefault("gvc12", {})[layer] = (css, esc)  # pw11: reused by the second bake
        Tf, KC = frs[0].shape[:2]
        w = st[layer + "_raw"]
        for bm, mt in list(_cw_GVB.items()) + (_cw_GVRB if hl else []):  # router m128/256 as token blocks: 1.6x slower than v12 on the 3090
            key = "unpooler_s" if layer == "unpooler" and bm <= 8 else layer
            n = 1024 if key == "unpooler_s" else Tf * 16
            T, wn = n // 16, w[:n]
            exact = (wn.to(torch.bfloat16).float() + (wn - wn.to(torch.bfloat16).float()).to(torch.bfloat16).float()) if hl else wn
            cands = []
            for k, (geo, vs) in enumerate(_cw_GVC.get((key, mt), [])):
                if not c12 and k and not hl:
                    break
                if geo[1] * geo[2] * geo[3] != KC or T % (geo[0] * geo[4]):
                    continue
                e = _cw__gvesc(esc, T, geo[:6]) if c12 else noesc
                for v in vs if c12 else (0,):
                    fmt = 1 if c12 else 2 if hl else 0
                    i = _cw_GVI.index((fmt, mt, _cw__gvst(geo)) + geo[:6] + (v,))
                    if e is None:
                        continue
                    cs = css[v & 1]
                    src = [c[0] for c in cs] if fmt & 1 else frs
                    plan = (i, src[0], e, cs[0][1] if fmt & 1 else 0, n, src[-1], cs[-1][1] if fmt & 1 else 0)
                    if (i, n, bm > 8 * mt) not in ok:
                        ok[(i, n, bm > 8 * mt)] = _cw__gvok(st, plan, exact, wn, bm)
                    if ok[(i, n, bm > 8 * mt)]:
                        cands.append(plan)
            for i in _cw_RRB.get(bm, ()) if hl else ():
                plan = (1000 + i, wn.contiguous(), noesc, 0, n, wn, 0)
                if (plan[0], n, 0) not in ok:
                    ok[(plan[0], n, 0)] = _cw__gvok(st, plan, wn, wn, bm)
                if ok[(plan[0], n, 0)]:
                    cands.append(plan)
            x = torch.randn((bm, KC * 64), device=dev).to(torch.bfloat16)
            dt = torch.float32 if hl else torch.bfloat16
            out = torch.empty((bm, n), dtype=dt, device=dev)
            t12 = _cw__tm(lambda: _cw__v12(x, layer, n, st), flush)
            res = [(layer, bm, "v12", t12 - off)]
            tt = []
            for p in cands:
                tt.append((_cw__tm(lambda: _cw__gvcall(st, p, x, out), flush, 9), p))
                res.append((layer, bm, _cw__name(p[0]), tt[-1][0] - off))
            tt.sort(key=lambda r: r[0])
            best = (t12, None)
            for _, p in tt[:3]:  # re-time the leaders, alternating with v12
                a = _cw__tm(lambda: _cw__gvcall(st, p, x, out), flush, 21)
                t12 = min(t12, _cw__tm(lambda: _cw__v12(x, layer, n, st), flush, 21))
                if a < best[0]:
                    best = (a, p)
            if best[1] is not None and best[0] > t12 * _cw_GVMARGIN:
                best = (t12, None)
            st["gvlog"] += res
            print("gv %s m%d v12 %.2f best %s %.2f" % (layer, bm, (t12 - off) * 1e3, _cw__name(best[1][0]) if best[1] is not None else "v12", (best[0] - off) * 1e3), flush=True)
            print("  " + " ".join("%s:%.2f" % (r[2], r[3] * 1e3) for r in res), flush=True)
            if best[1] is not None:
                st["gv"][(layer, bm)] = best[1]
            if _cw_P1ALT and hl and bm == 1 and best[1] is not None and best[1][0] >= 1001:  # P1: the rr pick vs r6's rr0, alternated
                p0 = next((p_ for p_ in cands if p_[0] == 1000), None)
                if p0 is not None:
                    ta, tb = [], []
                    for _ in range(3):
                        ta.append(_cw__tm(lambda: _cw__gvcall(st, best[1], x, out), flush, 21)); tb.append(_cw__tm(lambda: _cw__gvcall(st, p0, x, out), flush, 21))
                    print("PROBE p1alt router m=1 %s %.2f rr0=%.2f delta=%+.2f" % (_cw__name(best[1][0]), min(ta) * 1e3, min(tb) * 1e3, (min(ta) - min(tb)) * 1e3), flush=True)

_cw__mod = None
# host-only (g++): the judge's nvcc crashes on these STL containers under -std=c++20
_cw_LTCPP = r"""
// ---------------------------------------------------------------- cuBLASLt with an algorithm picked in prepare()
// layout bit 0: row-major descriptors with x as A (else column-major, W as A); bit 1: W pre-transposed [K, N] (packed)
// algorithm handle = layout * 100000 + index into that plan's list (heuristic results, then configs added by lt_add)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <vector>
struct LtPlan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; std::vector<cublasLtMatmulHeuristicResult_t> algos; };
static cublasLtHandle_t g_lt = nullptr;
static void* g_ltws = nullptr;
static const size_t LTWS = 64ull << 20;
static std::map<std::tuple<int, int, int, int, int>, LtPlan> g_plans;
static cublasLtHandle_t lth() { if (!g_lt) { cublasLtCreate(&g_lt); cudaMalloc(&g_ltws, LTWS); } return g_lt; }
static LtPlan& ltplan(int m, int n, int k, int f32, int lay) {
  auto key = std::make_tuple(m, n, k, f32, lay);
  auto it = g_plans.find(key);
  if (it != g_plans.end()) return it->second;
  lth();
  const bool row = lay & 1, pk = lay & 2;
  const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;
  LtPlan p;
  cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta = !row && !pk ? CUBLAS_OP_T : CUBLAS_OP_N, tb = row && !pk ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if (row) {
    cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, m, k, k);
    cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, pk ? k : n, pk ? n : k, pk ? n : k);
    cublasLtMatrixLayoutCreate(&p.c, ct, m, n, n);
    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    for (auto d : {p.a, p.b, p.c}) cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o));
  } else {
    cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, pk ? n : k, pk ? k : n, pk ? n : k);
    cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k);
    cublasLtMatrixLayoutCreate(&p.c, ct, n, m, n);
  }
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t ws = LTWS;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  p.algos.resize(32);
  int cnt = 0;
  if (cublasLtMatmulAlgoGetHeuristic(g_lt, p.op, p.a, p.b, p.c, p.c, pref, 32, p.algos.data(), &cnt) != CUBLAS_STATUS_SUCCESS) cnt = 0;
  p.algos.resize(cnt);
  cublasLtMatmulPreferenceDestroy(pref);
  return g_plans.emplace(key, p).first->second;
}
int64_t lt_algos(int64_t m, int64_t n, int64_t k, int64_t f32, int64_t lay) { return (int64_t)ltplan(m, n, k, f32, lay).algos.size(); }
std::vector<int64_t> lt_caps(int64_t f32, int64_t id) {
  cublasLtMatmulAlgo_t a;
  std::vector<int64_t> r;
  if (cublasLtMatmulAlgoInit(lth(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                             f32 ? CUDA_R_32F : CUDA_R_16BF, f32 ? CUDA_R_32F : CUDA_R_16BF, (int)id, &a) != CUBLAS_STATUS_SUCCESS) return r;
  for (auto cap : {CUBLASLT_ALGO_CAP_TILE_IDS, CUBLASLT_ALGO_CAP_STAGES_IDS}) {
    size_t bytes = 0;
    cublasLtMatmulAlgoCapGetAttribute(&a, cap, nullptr, 0, &bytes);
    std::vector<uint32_t> v(bytes / 4);
    if (bytes) cublasLtMatmulAlgoCapGetAttribute(&a, cap, v.data(), bytes, &bytes);
    r.push_back((int64_t)v.size());
    for (auto x : v) r.push_back(x);
  }
  for (auto cap : {CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK}) {
    uint32_t v = 0; size_t w = 0;
    cublasLtMatmulAlgoCapGetAttribute(&a, cap, &v, sizeof(v), &w);
    r.push_back(v);
  }
  return r;
}
static bool ltset(cublasLtMatmulAlgo_t& a, int attr, int64_t v) {
  if (attr >= 7) { uint16_t x = (uint16_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS; }
  uint32_t x = (uint32_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS;
}
// cfg: CUBLASLT_ALGO_CONFIG_{ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID}
int64_t lt_add(int64_t m, int64_t n, int64_t k, int64_t f32, int64_t lay, std::vector<int64_t> cfg) {
  if (cfg.size() != 9) return -1;
  LtPlan& p = ltplan(m, n, k, f32, lay);
  cublasLtMatmulAlgo_t a;
  const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;
  if (cublasLtMatmulAlgoInit(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)cfg[0], &a) != CUBLAS_STATUS_SUCCESS) return -1;
  for (int i = 1; i < 9; i++) if (!ltset(a, i, cfg[i]) && cfg[i]) return -1;
  if (cfg[2] > 1 && cfg[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
  uint64_t fl = 0; size_t w = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &fl, sizeof(fl), &w) != CUBLAS_STATUS_SUCCESS) return -1;
  if ((fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F || (fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)) return -1;
  cublasLtMatmulHeuristicResult_t r{};
  if (cublasLtMatmulAlgoCheck(g_lt, p.op, p.a, p.b, p.c, p.c, &a, &r) != CUBLAS_STATUS_SUCCESS || r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > LTWS) return -1;
  r.algo = a;
  p.algos.push_back(r);
  return lay * 100000 + (int64_t)p.algos.size() - 1;
}
std::vector<int64_t> lt_cfg(int64_t m, int64_t n, int64_t k, int64_t f32, int64_t code) {
  LtPlan& p = ltplan(m, n, k, f32, code / 100000);
  std::vector<int64_t> r;
  const auto& a = p.algos.at(code % 100000).algo;
  for (int i = 0; i < 9; i++) {
    size_t w = 0;
    if (i >= 7) { uint16_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); r.push_back(v); }
    else { uint32_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); r.push_back(v); }
  }
  return r;
}
int64_t lt_mm(torch::Tensor x, torch::Tensor w, torch::Tensor wt, torch::Tensor out, int64_t n, int64_t code) {
  const int m = x.size(0), k = x.size(1), f32 = out.scalar_type() == torch::kFloat32, lay = (int)(code / 100000);
  LtPlan& p = ltplan(m, (int)n, k, f32, lay);
  const float alpha = 1.f, beta = 0.f;
  const void* wp = (lay & 2) ? wt.data_ptr() : w.data_ptr();
  const void* a = (lay & 1) ? x.data_ptr() : wp;
  const void* b = (lay & 1) ? wp : x.data_ptr();
  const auto& al = p.algos.at(code % 100000);
  return (int64_t)cublasLtMatmul(g_lt, p.op, &alpha, a, p.a, b, p.b, &beta, out.data_ptr(), p.c, out.data_ptr(), p.c,
                 &al.algo, g_ltws, LTWS, at::cuda::getCurrentCUDAStream());
}
"""
_cw__DBG = []
_cw_RTR = True
_cw_GV = True
_cw_GVC12 = True
_cw_GVMARGIN = 0.99
_cw_TUNE = True  # prepare(): time torch vs cuBLASLt algorithms per cuBLAS-served shape
_cw_V6 = False  # deep per-CTA ring GEMV: slower than v5 on H200


def _cw__big():
    pr = torch.cuda.get_device_properties(0)
    sm = getattr(pr, "shared_memory_per_block_optin", None)
    return sm >= 180000 if sm else (pr.major, pr.minor) in ((9, 0), (10, 0))


def _cw__ext():
    global _cw__mod
    if _cw__mod is None:
        wpc = next((int(d[6:]) for d in _cw__DBG if d.startswith("-DWPC=")), 16 if _cw__big() else 8)
        _cw__mod = load_inline("skinny_v20_%d" % wpc + "".join(_cw__DBG).replace("-", "_").replace("=", ""),
                           cpp_sources=_cw_LTCPP + "void run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t); void run2(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t); void run3(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);",
                           cuda_sources=_cw_CUDA, functions=["run", "run2", "run3", "lt_algos", "lt_mm", "lt_caps", "lt_add", "lt_cfg"], extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo", "-DWPC=%d" % wpc] + ([] if _cw__big() else ["-DNSG=4"]) + [d for d in _cw__DBG if not d.startswith("-DWPC=")], extra_ldflags=_cw__ltflags(),
                           verbose=False)
    return _cw__mod


def _cw__ltflags():
    """link the process's cuBLASLt (torch's nvidia-cublas wheel ships only the versioned soname)"""
    import glob, os
    try:
        import nvidia.cublas as nc
        d = os.path.join(list(nc.__path__)[0], "lib")
    except Exception:
        d = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "lib64")
    so = sorted(glob.glob(os.path.join(d, "libcublasLt.so*")))
    return ["-L" + d, "-l:" + os.path.basename(so[0]) if so else "-lcublasLt", "-Wl,-rpath," + d]


def _cw__tune(st, flush):
    """pick, per cuBLAS-served shape, the fastest of torch's default and every cuBLASLt heuristic algorithm (timed here,
    on this GPU, as the judge times: CUDA graph replays from a cold L2); m 128/256 get the pinned-config search below"""
    ext = _cw__ext()
    tm = lambda fn, it=12: _cw__tm(fn, flush, it)
    dev = flush.device
    jobs = []
    for layer, (N, K) in (("qkv_gate", (2304, 8192)), ("o", (8192, 1024)), ("pooler", (4096, 8192)), ("unpooler", (8192, 4096))):
        for m in (1, 8, 16, 32, 128, 256):
            if _cw__cublas(layer, m):
                jobs.append((layer, m, 1024 if layer == "unpooler" and m <= 8 else N, K, st[layer + "_raw"], st.get(layer + "_t"), torch.bfloat16))
    for m in (128, 256):
        jobs.append(("router", m, 512, 8192, st["router_hl"], st["router_hl_t"], torch.float32))
    t0 = time.time()
    for layer, m, n, K, W, Wt, dt in jobs:
        x = torch.randn((m, K), device=dev).to(torch.bfloat16)
        out = torch.empty((m, n), dtype=dt, device=dev)
        ref = torch.mm(x.float(), W[:n].float().T)
        f32 = int(dt == torch.float32)
        torch_fn = (lambda: torch.mm(x, W[:n].T, out_dtype=dt)) if f32 else (lambda: torch.mm(x, W[:n].T))
        ok = lambda c: ext.lt_mm(x, W, Wt if Wt is not None else W, out, n, c) == 0 and _cw__close(out, ref)
        run = lambda c: ext.lt_mm(x, W, Wt if Wt is not None else W, out, n, c)
        if m < 128 or not _cw_LTSEARCH or Wt is None:
            best = (tm(torch_fn), -1)
            for i in range(ext.lt_algos(m, n, K, f32, 0)):
                if ok(i):
                    best = min(best, (tm(lambda: run(i)), i))
            if best[1] >= 0:
                st["lt"][(layer, m)] = best[1]
            continue
        st["lt"][(layer, m)] = _cw__ltsearch(ext, layer, m, n, K, f32, ok, run, torch_fn, flush, t0)


_cw_LTSEARCH = True
_cw_LTBUDGET = 22.0  # seconds for the whole m128/256 search (10 shapes)
_cw_LTW = {"qkv_gate": 1.6, "o": 0.3, "pooler": 1.0, "unpooler": 0.7, "router": 1.6}  # v18 H200: o never beat torch
# H200 picks reported for another submission's pinned search: (layout, epilogue, CUBLASLT_ALGO_CONFIG_* fields) -> seeds
_cw__LTSEED = [(2, [66, 17, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 18, 1, 0, 0, 3, 35, 0, 5]), (3, [66, 20, 1, 0, 0, 4, 35, 0, 2]),
           (0, [66, 92, 1, 0, 0, 0, 35, 0, 5]), (0, [66, 124, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 4, 35, 0, 2]),
           (3, [66, 18, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 1, 35, 0, 2]),
           (2, [66, 15, 1, 0, 0, 0, 35, 0, 4]), (2, [66, 18, 1, 0, 0, 4, 35, 0, 2]), (3, [66, 18, 1, 0, 0, 2, 35, 0, 5]),
           (3, [66, 18, 1, 0, 0, 5, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 2, 35, 0, 5]), (2, [66, 18, 1, 0, 0, 0, 35, 0, 2]),
           (2, [66, 18, 1, 0, 0, 6, 35, 0, 5])]


def _cw__close(out, ref):
    torch.cuda.synchronize()
    return bool(torch.isfinite(out).all()) and float((out.float() - ref).norm() / ref.norm()) < 1e-2


def _cw__ltsearch(ext, layer, m, n, K, f32, ok, run, torch_fn, flush, t0):
    """heuristic algorithms of all four layouts + seeds + an algo-66 (sm90 nvjet) sweep over tile / stages / cluster, then
    split-K / custom option / cluster / stages refinement of the leaders; all checked numerically and timed (judge timer)"""
    if not _cw__LTDONE and not _cw__LT0:
        _cw__LT0.append(time.time())
    t0 = _cw__LT0[0]
    order = [(l, mm) for l in ("qkv_gate", "o", "pooler", "unpooler", "router") for mm in (128, 256)]
    wsum = sum(_cw_LTW[l] for l, _ in order)
    dl = t0 + _cw_LTBUDGET * sum(_cw_LTW[l] for l, mm in order[:order.index((layer, m)) + 1]) / wsum  # cumulative, weighted
    njob = wsum / _cw_LTW[layer]
    tried, res = set(), []
    def tryc(code):
        if code < 0 or code in tried:
            return
        tried.add(code)
        if ok(code):
            res.append((_cw__tm(lambda: run(code), flush, 5), code))
    def addc(lay, cfg):
        c = ext.lt_add(m, n, K, f32, lay, cfg)
        if c >= 0:
            cfg2 = tuple(ext.lt_cfg(m, n, K, f32, c))
            if (lay, cfg2) in seen:
                return
            seen.add((lay, cfg2))
            tryc(c)
    seen = set()
    t_torch = _cw__tm(torch_fn, flush, 9)
    for lay in range(4):
        for i in range(min(ext.lt_algos(m, n, K, f32, lay), 8)):
            seen.add((lay, tuple(ext.lt_cfg(m, n, K, f32, lay * 100000 + i))))
            tryc(lay * 100000 + i)
    for lay, cfg in _cw__LTSEED:
        addc(lay, cfg)
    caps = ext.lt_caps(f32, 66)
    if caps:
        nt = caps[0]; tiles = caps[1:1 + nt]; ns = caps[1 + nt]; stages = caps[2 + nt:2 + nt + ns]
        cmax, ksup, swz = caps[2 + nt + ns], caps[3 + nt + ns], caps[4 + nt + ns]
        stg = [35] if 35 in stages else stages[:1] or [0]
        for lay in (2, 0, 3, 1):
            for tile in tiles:
                if time.time() > dl - 0.4 * _cw_LTBUDGET / njob:
                    break
                for cl in (2, 5):
                    addc(lay, [66, tile, 1, 0, 0, 0, stg[0], 0, cl])
        res.sort()
        for _, code in res[:4]:
            if time.time() > dl:
                break
            lay, cfg = code // 100000, list(ext.lt_cfg(m, n, K, f32, code))
            if cfg[0] != 66:
                continue
            for cu in range(min(cmax, 7) + 1):
                for cl in (0, 2, 3, 4, 5, 6):
                    if time.time() > dl:
                        break
                    addc(lay, cfg[:5] + [cu] + cfg[6:8] + [cl])
            if ksup:
                for sk in (2, 3, 4):
                    addc(lay, cfg[:2] + [sk, 2] + cfg[4:])
            for sg in stages[::max(1, len(stages) // 6)]:
                if time.time() > dl:
                    break
                addc(lay, cfg[:6] + [sg] + cfg[7:])
    res.sort()
    best = (t_torch, -1)
    for _, code in res[:3]:  # re-time the leaders against torch's default
        a = _cw__tm(lambda: run(code), flush, 15)
        t_torch = min(t_torch, _cw__tm(torch_fn, flush, 15))
        if a < best[0]:
            best = (a, code)
    if best[1] >= 0 and best[0] > t_torch * 0.99:
        best = (t_torch, -1)
    _cw__LTDONE.append((layer, m))
    cfg = "torch" if best[1] < 0 else "%d:%s" % (best[1] // 100000, ".".join(map(str, ext.lt_cfg(m, n, K, f32, best[1]))))
    print("lt %s m%d heur %.2f best %s %.2f (%d tried, %.1fs)" % (layer, m, t_torch * 1e3, cfg, best[0] * 1e3, len(tried), time.time() - t0), flush=True)
    return best[1] if best[1] >= 0 else None


_cw__LTDONE, _cw__LT0 = [], []


def _cw__cublas(layer, m):
    return layer != "router" and (m > 1 or layer == "o") and not (layer == "unpooler" and m == 1)


def _cw__pack(w):
    """bf16 [N, K] -> A fragments [N/16, K/64, 32 lanes, 4 steps, 8] (K permuted so each lane's 16 k are contiguous)."""
    N, K = w.shape
    W = w.view(N // 16, 16, K // 64, 4, 4, 4)  # mt, i, ch, t, j, e
    lo, hi = W[:, :8], W[:, 8:]
    fr = torch.stack((lo[..., 0], lo[..., 1], hi[..., 0], hi[..., 1], lo[..., 2], lo[..., 3], hi[..., 2], hi[..., 3]), -1)
    return fr.permute(0, 2, 4, 1, 3, 5).contiguous()  # mt, ch, j, g, t, 8: per step j the 32 lanes are contiguous


def _cw_prepare(weights):
    st = {}
    if weights["qkv_gate"].device.type != "cuda":  # pw11: CPU (proj_rsi cpu-check) runs the plain torch math
        return {"cpu": True, "raw": dict(weights)}
    rqt = _cw__rqstart() if _cw_RQ else None  # rs128: compile overlapped with r6's phase (CPU only)
    rqt2 = _cw__rqstart(_cw_RQPROD2, _cw__rqmod2, _cw__rqthr2, "rq32") if _cw_RQ and _cw_RQS else None  # rs32: m = 16 / 32 instances
    for k, w in weights.items():
        if k == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            st[k] = (_cw__pack(hi), _cw__pack(lo))
            st["router_hl_t"] = torch.cat((hi, lo)).t().contiguous()  # [K, 2N]: one cuBLAS mm for m > 32
            st["router_hl"] = torch.cat((hi, lo)).contiguous()  # [2N, K] for cuBLASLt
        else:
            st[k] = (_cw__pack(w), None)
            st[k + "_t"] = w.t().contiguous()  # [K, N] for the packed cuBLASLt layouts
        st[k + "_raw"] = w
    dev = weights["qkv_gate"].device
    st["ws"] = torch.zeros((256 * 8192,), dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros((8 * 512,), dtype=torch.int32, device=dev)
    st["none"] = torch.empty(0, dtype=torch.bfloat16, device=dev)
    _cw__ext()
    st["lt"] = {}
    if _cw_TUNE:
        _cw__tune(st, torch.empty(64 << 20, dtype=torch.float32, device=dev))
    st["gv"] = {}
    if _cw_GV:
        _cw__gvprep(st, torch.empty(64 << 20, dtype=torch.float32, device=dev))
    print("PREP r6 done in %.0fs" % (time.time() - _cw__T0), flush=True)
    st["sel"] = {}
    st["rq"] = {}  # rs128 before the gx / router phases: its gain is the larger
    if _cw_RQ and rqt is not None:
        try:
            _cw__rqbake(st, rqt)
        except Exception as error:  # the rs128 bake can only add m = 128 / 256 paths; r6's choices stand on any failure
            st["rq"] = {}
            print("PREP rq bake failed: %s" % str(error).splitlines()[-1][:200], flush=True)
        finally:
            torch.cuda.synchronize()
    print("PREP phase rq done at %.0fs" % (time.time() - _cw__T0), flush=True)  # pw36: phase timestamps
    if _cw_GV and _cw_GX:
        try:
            _cw__gxbake(st)
        except Exception as error:  # the second bake can only add paths; r6's choices stand on any failure
            st["sel"] = {}
            print("PREP gx bake failed: %s" % str(error).splitlines()[-1][:200], flush=True)
    print("PREP phase gx done at %.0fs" % (time.time() - _cw__T0), flush=True)  # pw36: phase timestamps
    if _cw_RQ and _cw_RQS and rqt2 is not None:
        try:
            _cw__rqsbake(st, rqt2)
        except Exception as error:  # can only add (layer, 16 / 32) rq paths; the incumbent stands on any failure
            for k_ in [k_ for k_ in st["rq"] if k_[1] in (16, 32)]:
                del st["rq"][k_]
            print("PREP rq32 bake failed: %s" % str(error).splitlines()[-1][:200], flush=True)
        finally:
            torch.cuda.synchronize()
    print("PREP phase rq32 done at %.0fs" % (time.time() - _cw__T0), flush=True)  # pw36: phase timestamps
    st.pop("rq_pk", None)
    if _cw_PR27 and _cw_GV and _cw_GX and time.time() - _cw__T0 < _cw_PREPARE_BUDGET_S - 30:
        try:
            _cw__pr27(st)
        except Exception as error:
            print("PROBE rd8 failed: %s" % str(error).splitlines()[-1][:200], flush=True)
    if _cw_GV and _cw_GX and time.time() - _cw__T0 < _cw_PREPARE_BUDGET_S - 20:
        try:
            _cw__rsbake(st)
        except Exception as error:  # can only add router paths; r6's choices stand on any failure
            for b_ in (128, 256):
                st["sel"].pop(("router", b_), None)
            print("PREP rs bake failed: %s" % str(error).splitlines()[-1][:200], flush=True)
        finally:  # critic (pw21): never leave a capture open or a side stream busy for the judge's own captures
            if torch.cuda.is_current_stream_capturing():
                print("PROBE l2scratch capture_left_open", flush=True)
            torch.cuda.synchronize()
    print("PREP phase router done at %.0fs" % (time.time() - _cw__T0), flush=True)  # pw36: phase timestamps
    st.pop("gvc12", None)
    st.pop("gepk", None)  # pw17: unpicked codec E packs (a picked plan keeps its own pack alive)
    print("PREP done in %.0fs" % (time.time() - _cw__T0), flush=True)
    return st


# ---------------------------------------------------------------- pw11 second bake (template conventions)
_cw_PREPARE_BUDGET_S = 240.0
_cw_MARGIN = 0.99
_cw_TOL = {"bf16": 4e-3, "f32": 2e-5}
_cw__EYE = {}


def _cw__time_us(fn, x, out, flush, sink, it=15):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(x, out); fn(x, out)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn(x, out)
    times = []
    for _ in range(it):
        torch.sum(flush, 0, out=sink)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1e3)
    times.sort()
    return times[len(times) // 2]


def _cw__validate(fn, w, m, n, f32, gen, exact=None, m_odd=None):
    """template _validate: one-hot rows x8 bit-exact against the weight (for the router: against hi + lo, which is what
    the lossless 12-bit hi/lo pack carries), random rows within TOL of FP64 on the true weight; plus random rows at an
    odd m of the same bucket (kernel_fn serves the whole bucket with this plan)."""
    K = w.shape[1]
    dt = torch.float32 if f32 else torch.bfloat16
    out = torch.empty((m, n), dtype=dt, device=w.device)
    exact = (exact if exact is not None else w)[:n].t().to(dt)  # [K, n]
    rows = max(m, 1)
    if K not in _cw__EYE:
        _cw__EYE[K] = torch.eye(K, dtype=torch.bfloat16, device=w.device) * 8.0
    eye = _cw__EYE[K]
    for start in range(0, K, rows):
        x = eye[start:start + rows]
        if x.shape[0] < rows:
            x = torch.cat((x, torch.zeros((rows - x.shape[0], K), dtype=x.dtype, device=x.device)))
        fn(x, out)
        got = out[: min(rows, K - start)]
        want = exact[start:start + got.shape[0]] * 8.0
        if not torch.isfinite(got).all() or not torch.equal(got.to(torch.float32), want.to(torch.float32)):
            return False, "one-hot mismatch at column %d" % start
    tol = _cw_TOL["f32" if f32 else "bf16"]
    for mm in (rows,) + ((m_odd,) if m_odd else ()):
        x = torch.randn((mm, K), generator=gen, device=w.device).to(torch.bfloat16)
        o = torch.empty((mm, n), dtype=dt, device=w.device)
        fn(x, o)
        ref = x.double() @ w[:n].double().t()
        err = float((o.double() - ref).norm() / ref.norm())
        row = float(((o.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
        if not (err <= tol and row <= 5 * tol and torch.isfinite(o).all()):
            return False, "random m=%d rel L2 %.2e row %.2e > %.0e" % (mm, err, row, tol)
    return True, "ok"


# ---------------------------------------------------------------- pw18: codec E v3 packer + reference unpacker
# (copied verbatim from proj_rsi/tools/codec_e.py; spec proj_rsi/tools/CODEC_E_LAYOUT.md v3)
_cw_ESC_MAX = 4e-4          # target escape rate (weights); keeps the 32-entry per-warp list far from overflow
_cw_LMAX = 8                # code length limit: 4 pairs per step <= 32 bits (one refill per step suffices)
_cw_PK = 3                  # v3: the first PK bits of a code (LSB-first) determine its length (8-entry byte table, one PRMT)


def _cw__package_merge(cnt, L):
    """optimal prefix-code lengths (max length L) for positive counts (python list)."""
    n = len(cnt)
    if n == 1:
        return [1]
    leaves = sorted((float(q), (i,)) for i, q in enumerate(cnt))
    cur = list(leaves)
    for _ in range(L - 1):
        pk = [(cur[2 * i][0] + cur[2 * i + 1][0], cur[2 * i][1] + cur[2 * i + 1][1]) for i in range(len(cur) // 2)]
        cur = sorted(leaves + pk, key=lambda t: t[0])
    ln = [0] * n
    for _, syms in cur[:2 * n - 2]:
        for s in syms:
            ln[s] += 1
    return ln


def _cw__canonical_lsb(lengths):
    """canonical codes, bit-reversed: the code of length l is the low l bits of the LSB-first peek window."""
    order = sorted(range(len(lengths)), key=lambda s: (lengths[s], s))
    code, prev, out = 0, None, [0] * len(lengths)
    for s in order:
        l = lengths[s]
        if prev is not None:
            code = (code + 1) << (l - prev)
        prev = l
        out[s] = int(format(code, "0%db" % l)[::-1], 2)
    return out


def _cw__geo(geo):
    wr, wk, ku, s, rt = geo[:5]
    return wr, wk, ku, s, rt


def _cw__to_segments(x, T, KC, geo):
    """[T, KC, 4, 32, 4, ...] (tile, chunk, step j, lane, reg-in-step i) -> [NSEG, 32, KU*RT*16, ...] in segment
    (gw) order and lane-stream order (u, jt, r = 4 j + i)."""
    wr, wk, ku, s, rt = _cw__geo(geo)
    gx = T // (wr * rt)
    rest = x.shape[5:]
    x = x.reshape(gx, wr, rt, s, wk, ku, 4, 32, 4, *rest)
    nd = len(rest)
    x = x.permute(3, 0, 4, 1, 7, 5, 2, 6, 8, *range(9, 9 + nd))  # by, bx, wk, wr, lane, u, jt, j, i
    return x.reshape(s * gx * wk * wr, 32, ku * rt * 16, *rest)


def _cw__gvesc_e(t, c, j, l, v, x, T, geo, dev):
    """r6's _gvesc structure with an 8-bit exponent XOR (bits 0-7; the kernel applies x << (7 + 16 * (v & 1)))."""
    wr, wk, ku, s, rt = _cw__geo(geo)
    gx, nw = T // (wr * rt), wr * wk
    out = torch.full((gx * s * nw * 32,), -1, dtype=torch.int64, device=dev)
    if len(t):
        gw = ((c // (wk * ku)) * gx + t // (wr * rt)) * nw + ((c // ku) % wk) * wr + (t // rt) % wr
        seq = (c % ku) * rt + t % rt
        o = torch.argsort(gw * 4096 + seq)
        gw, ent = gw[o], ((seq << 20) | (l << 15) | ((j * 4 + v // 2) << 11) | ((v % 2) << 10) | x)[o]
        rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
        if int(rank.max()) >= 32:
            return None
        out[gw * 32 + rank] = ent
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).int()


def _cw__prefix_code(cnt, k=_cw_PK, L=_cw_LMAX):
    """optimal prefix code (max length L) in which the first k bits of every code determine its length: codes of length
    <= k, and buckets (one k-bit prefix each) of 2^(Lb - k) codes of length Lb. cnt: python list (any order).
    Returns (lengths, codes LSB-first, tab[2^k] = length per k-bit window)."""
    n, P = len(cnt), 2 ** k
    order = sorted(range(n), key=lambda s: (-cnt[s], s))
    p = [float(cnt[s]) for s in order]
    cum = [0.0]
    for x in p:
        cum.append(cum[-1] + x)
    INF = float("inf")
    D = [[INF] * (P + 1) for _ in range(n + 1)]
    B = [[None] * (P + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(n):
        for u in range(P + 1):
            d = D[i][u]
            if d == INF:
                continue
            for l in range(1, k + 1):
                w = 2 ** (k - l)
                if u + w <= P and d + p[i] * l < D[i + 1][u + w]:
                    D[i + 1][u + w], B[i + 1][u + w] = d + p[i] * l, (i, u, "s", l)
            if u + 1 <= P:
                for lb in range(k + 1, L + 1):
                    j = min(n, i + 2 ** (lb - k))
                    v = d + (cum[j] - cum[i]) * lb
                    if v < D[j][u + 1]:
                        D[j][u + 1], B[j][u + 1] = v, (i, u, "b", lb)
    u = min(range(P + 1), key=lambda q: D[n][q])
    assert D[n][u] < INF, "no prefix code fits"
    items, i = [], n
    while i > 0:
        pi, pu, kind, l = B[i][u]
        items.append((kind, l, order[pi:i]))
        i, u = pi, pu
    items.reverse()
    # canonical assignment in the k-bit prefix space (virtual length: l for short codes, k for buckets), then bit-reversed
    items.sort(key=lambda it: it[1] if it[0] == "s" else k)
    lengths, codes, tab = [0] * n, [0] * n, [L] * P
    code, prev = 0, None
    for kind, l, syms in items:
        vl = l if kind == "s" else k
        if prev is not None:
            code = (code + 1) << (vl - prev)
        prev = vl
        pre = int(format(code, "0%db" % vl)[::-1], 2)
        if kind == "s":
            lengths[syms[0]], codes[syms[0]] = l, pre
            for w in range(P):
                if w & (2 ** l - 1) == pre:
                    tab[w] = l
        else:
            tab[pre] = l
            for j, s in enumerate(syms):
                lengths[s], codes[s] = l, pre | (j << k)
    return lengths, codes, tab


def _cw__wpp(ilp):
    """words per ring piece. v3: 4 B pieces at every ilp (padding to a word, not 16 B: ilp 1/2/4 pad 0.12/0.22/0.36
    bits/w against 0.16/0.55/0.36 with 16 B pieces); the code supports 16 B pieces with per-lane word rotation"""
    return 1


def _cw__substreams(x, ilp):
    """[NSEG, 32, KU*RT*16, ...] (unit, register) -> [NSEG, ilp, 32, KU*RT*16/ilp, ...]: substream s holds steps
    j in [s*4/ilp, (s+1)*4/ilp) of every unit, in unit order"""
    nseg, _, n = x.shape[:3]
    rest = x.shape[3:]
    x = x.reshape(nseg, 32, n // 16, ilp, 16 // ilp, *rest)
    x = x.permute(0, 3, 1, 2, 4, *range(5, 5 + len(rest)))
    return x.reshape(nseg, ilp, 32, n // ilp, *rest)


def _cw_pack_e(fr, geo, layer="?", verbose=True, ilp=1):
    """v3. r6 fragments [T, KC, 4, 32, 8] bf16 + gv geometry (WR, WK, KU, S, RT, ...) -> dict or None (escape overflow).
    keys: plane uint8 [T, KC, 2, 32, 16]; lut int32 [258] (256 value entries + the 8-byte length table); stream int32;
    soff int32 [NSEG + 1] (in 4 B words; a segment = ilp substream regions of P * 32 pieces of 16 B, 4 B at ilp 4);
    esc int32 [NSEG * 32]; ilp; stats dict."""
    t0 = time.time()
    dev = fr.device
    T, KC = fr.shape[:2]
    wr, wk, ku, s, rt = _cw__geo(geo)
    assert wk * ku * s == KC and T % (wr * rt) == 0 and ilp in (1, 2, 4), (geo, T, KC, ilp)
    b = fr.reshape(T, KC, 4, 32, 8).contiguous().view(torch.int16).int() & 0xffff
    e8 = (b >> 7) & 0xff
    plane = ((b >> 8) & 0x80) | (b & 0x7f)
    n = b.numel()

    cnt = torch.bincount(e8.flatten(), minlength=256)
    val = torch.argsort(cnt, descending=True, stable=True)
    rank = torch.empty(256, dtype=torch.long, device=dev)
    rank[val] = torch.arange(256, device=dev)
    rk = rank[e8].view(T, KC, 4, 32, 4, 2)
    pid = rk[..., 0] * 256 + rk[..., 1]
    pc = torch.bincount(pid.flatten(), minlength=65536)
    order = torch.argsort(pc, descending=True, stable=True)
    npos = int((pc > 0).sum())
    pcf = pc.view(256, 256)
    N = None
    for cand in list(range(16, 256, 8)) + [256]:
        cand = min(cand, npos)
        C = torch.zeros(65536, dtype=torch.bool, device=dev)
        C[order[:cand]] = True
        C = C.view(256, 256)
        one = C.any(1)[:, None] | C.any(0)[None, :]
        esc = int((pcf * (~C) * (2 - one.long())).sum())
        if esc <= _cw_ESC_MAX * n or cand == npos:
            N = cand
            break
    syms = order[:N]
    C = torch.zeros(65536, dtype=torch.bool, device=dev)
    C[syms] = True
    Cm = C.view(256, 256)
    a_i = torch.arange(256, device=dev)
    rowbest = torch.where(Cm, pcf, -1).argmax(1)
    colbest = torch.where(Cm, pcf, -1).argmax(0)
    A, B = torch.meshgrid(a_i, a_i, indexing="ij")
    ph = torch.where(Cm, A * 256 + B,
                     torch.where(Cm.any(1)[:, None], A * 256 + rowbest[:, None],
                                 torch.where(Cm.any(0)[None, :], colbest[None, :] * 256 + B, syms[0].expand(256, 256))))
    ph = ph.flatten()
    eff = torch.bincount(ph[pid.flatten()], minlength=65536)
    symlist = syms.tolist()
    ln, code, tab = _cw__prefix_code([max(int(eff[x]), 1) for x in symlist])
    sym_len = torch.zeros(65536, dtype=torch.long, device=dev)
    sym_code = torch.zeros(65536, dtype=torch.long, device=dev)
    sym_len[syms] = torch.tensor(ln, device=dev)
    sym_code[syms] = torch.tensor(code, device=dev)
    x = torch.arange(256, device=dev)
    sv = torch.tensor(symlist, device=dev)
    ent = (val[sv // 256] << 7) | (val[sv % 256] << 23) | torch.tensor(ln, device=dev)
    hit = (x[None, :] & (2 ** torch.tensor(ln, device=dev)[:, None] - 1)) == torch.tensor(code, device=dev)[:, None]
    assert bool((hit.sum(0) <= 1).all())
    lut = (hit.long() * ent[:, None]).sum(0)
    tabv = sum(t << (8 * i) for i, t in enumerate(tab))
    lut = torch.cat((lut, torch.tensor([tabv & 0xffffffff, tabv >> 32], device=dev)))

    php = ph[pid]
    pr = torch.stack((php // 256, php % 256), -1)
    mis = pr != rk
    ei = mis.nonzero()
    t_, c_, j_, l_, i_, h_ = ei.unbind(1)
    xr = (val[rk[mis]] ^ val[pr[mis]]).long()
    escl = _cw__gvesc_e(t_, c_, j_, l_, 2 * i_ + h_, xr, T, geo, dev)
    if escl is None:
        if verbose:
            print("STATS_E %s escape list overflow (esc=%.5f)" % (layer, len(ei) / n))
        return None

    L = _cw__substreams(_cw__to_segments(sym_len[php], T, KC, geo), ilp)                 # [NSEG, ilp, 32, NP]
    V = _cw__substreams(_cw__to_segments(sym_code[php], T, KC, geo), ilp)
    nseg = L.shape[0]
    wpp = _cw__wpp(ilp)                                                              # words per piece: 16 B, or 4 B at ilp 4
    off = torch.cumsum(L, 3) - L
    tot = L.sum(3)                                                               # [NSEG, ilp, 32]
    P = (tot.flatten(1).max(1).values + 32 * wpp - 1) // (32 * wpp)              # pieces per lane per substream
    soff = torch.zeros(nseg + 1, dtype=torch.long, device=dev)                   # in words (4 B)
    soff[1:] = torch.cumsum(P * 32 * ilp * wpp, 0)
    nwords = int(soff[-1])
    wd, sh = off >> 5, off & 31
    lane = torch.arange(32, device=dev)[None, None, :, None]
    sub = torch.arange(ilp, device=dev)[None, :, None, None]
    rot = ((lane >> 3) & 3) if wpp == 4 else 0
    gword = lambda w: soff[:-1, None, None, None] + ((sub * P[:, None, None, None] + w // wpp) * 32 + lane) * wpp + ((w % wpp) ^ rot)
    words = torch.zeros(nwords + 4, dtype=torch.long, device=dev)
    words.scatter_add_(0, gword(wd).flatten(), ((V << sh) & 0xffffffff).flatten())
    spill = (sh + L) > 32
    words.scatter_add_(0, gword(wd + 1)[spill], (V >> (32 - sh))[spill])
    words = words[:nwords]
    stream = torch.where(words >= 2 ** 31, words - 2 ** 32, words).int()

    pl = plane.to(torch.uint8)
    p0 = pl[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p1 = pl[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    planeb = torch.stack((p0, p1), 2).contiguous()
    lut32 = torch.where(lut >= 2 ** 31, lut - 2 ** 32, lut).int()

    stream_bits = nwords * 32
    pad_bits = stream_bits - int(tot.sum())
    total_bits = 8 * n + stream_bits + 32 * (nseg + 1) + 32 * 258 + 32 * escl.numel()
    st = dict(bits=total_bits / n, esc=len(ei) / n, maxpad=pad_bits / stream_bits, maxpad_bits=pad_bits / n,
              N=N, code_bits=float(tot.sum()) / n, secs=time.time() - t0)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        st["secs"] = time.time() - t0
    if verbose:
        print("STATS_E %s ilp%d bits=%.4f esc=%.5f maxpad=%.4f (code %.4f, pad %.4f bits/w, alphabet %d, len tab %s, %.2f s)"
              % (layer, ilp, st["bits"], st["esc"], st["maxpad"], 8 + st["code_bits"], st["maxpad_bits"], N,
                 "".join(map(str, tab)), st["secs"]))
    return dict(plane=planeb, lut=lut32, stream=stream, soff=soff.int(), esc=escl, ilp=ilp, stats=st)


def _cw_unpack_e(pk, T, KC, geo, ED=16):
    """v3 reference decoder: the device routine's logic per lane and substream (64-bit buffer, refill at step start when
    (V & 0x60) == 0, length = tab[lo & 7] (no memory on the chain), value = lut[lo & 0xff], V -= length), all lanes of
    all segments at once. Replays the per-substream smem ring protocol (ED words per lane in total, ED / K slots per
    substream; prologue: 3 rounds of NI = 4 / K predicated issues per substream + commit; per unit: one round + commit +
    wait_group(2)) and asserts every refill word (incl. the kernel's prefetched ones) is read from a landed, not yet
    overwritten piece. Returns bf16 bit patterns [T, KC, 4, 32, 8]."""
    dev = pk["stream"].device
    wr, wk, ku, s, rt = _cw__geo(geo)
    K = pk["ilp"]
    NS = 4 // K
    M32 = 0xffffffff
    words = pk["stream"].long() & M32
    lut = pk["lut"].long() & M32
    tab = torch.tensor([((int(lut[256 + i // 4]) >> (8 * (i % 4))) & 255) for i in range(8)], device=dev)
    lut = lut[:256]
    soff = pk["soff"].long()
    nseg = soff.numel() - 1
    wpp = _cw__wpp(K)
    P = (soff[1:] - soff[:-1]) // (32 * K * wpp)
    lane = torch.arange(32, device=dev)[None, None, :]
    sub = torch.arange(K, device=dev)[None, :, None]
    rot = ((lane >> 3) & 3) if wpp == 4 else 0
    z = torch.zeros(nseg, K, 32, dtype=torch.long, device=dev)
    lo, hi, Vr, ptr, iss = z.clone(), z.clone(), z.clone(), z.clone(), z.clone()
    NU = ku * rt
    E = torch.zeros(nseg, K, 32, NU, NS, 4, dtype=torch.long, device=dev)
    Pl = P[:, None, None].expand_as(z)
    groups = []
    ES, NI = ED // K, NS                                                         # slots per substream, issues per unit

    def issue():
        nonlocal iss
        for _ in range(NI):
            go = (iss < Pl) & (iss < ptr // wpp + ES)
            iss = iss + go.long()
        groups.append(iss.clone())

    for _ in range(3):
        issue()
    for un in range(NU):
        issue()
        landed = groups[len(groups) - 1 - 2]
        for t in range(NS):
            need = (Vr & 0x60) == 0
            pc = ptr // wpp                                                    # ptr counts words
            inb = pc < Pl
            rd = need & inb                                                    # words the decode uses (other reads are masked)
            assert bool((pc < landed)[rd].all()), "ring: piece not landed"
            assert bool((pc + ES > iss - 1)[rd].all()), "ring: slot overwritten"
            gi = soff[:-1, None, None] + ((sub * P[:, None, None] + pc) * 32 + lane) * wpp + ((ptr % wpp) ^ rot)
            w = torch.where(need & inb, words[gi.clamp(max=words.numel() - 1)], 0)
            at = Vr & 31
            lo = torch.where(need, lo | ((w << at) & M32), lo)
            hi = torch.where(need, hi | ((w >> (32 - at)) * (at > 0)), hi)
            Vr = torch.where(need, (Vr + 32) & M32, Vr)
            ptr = ptr + need.long()
            for q in range(4):
                n_ = tab[lo & 7]
                E[..., un, t, q] = lut[lo & 0xff]
                lo, hi = ((lo >> n_) | (hi << (32 - n_))) & M32, hi >> n_
                Vr = (Vr - n_) & M32
    # [nseg, K, 32, NU, NS, 4] -> [nseg, 32, NU, 4 j, 4 i] -> fragment order
    E = E.permute(0, 2, 3, 1, 4, 5).reshape(nseg, 32, NU, 4, 4)
    gx = T // (wr * rt)
    E = E.view(s, gx, wk, wr, 32, ku, rt, 4, 4).permute(1, 3, 6, 0, 2, 5, 7, 4, 8).reshape(T, KC, 4, 32, 4)
    pl = pk["plane"].long()
    pb = pl.view(T, KC, 2, 32, 2, 8).permute(0, 1, 2, 4, 3, 5).reshape(T, KC, 4, 32, 8)
    lowh, hih = pb[..., 0::2], pb[..., 1::2]
    dup0, dup1 = lowh | (lowh << 8), hih | (hih << 8)
    m = 0x807f
    v0 = (E & ~m & 0xffff) | (dup0 & m)
    v1 = ((E >> 16) & ~m & 0xffff) | (dup1 & m)
    vals = torch.stack((v0, v1), -1).reshape(T, KC, 4, 32, 8)
    esc = pk["esc"].long() & M32
    ent = esc[esc != M32]
    if len(ent):
        gwi = (esc != M32).nonzero().flatten() // 32
        seq, ln_, r, half, x = ent >> 20, (ent >> 15) & 31, (ent >> 11) & 15, (ent >> 10) & 1, ent & 0xff
        nw = wr * wk
        wwr, wwk, g2 = gwi % nw % wr, gwi % nw // wr, gwi // nw
        bx, by = g2 % gx, g2 // gx
        t = (bx * wr + wwr) * rt + seq % rt
        c = (by * wk + wwk) * ku + seq // rt
        v = (r % 4) * 2 + half
        vals[t, c, r // 4, ln_, v] ^= x << 7
    return vals.int()


def _cw__frag_bits(fr):
    return fr.reshape(*fr.shape[:2], 4, 32, 8).contiguous().view(torch.int16).int() & 0xffff


def _cw__gepack(st, layer, inst, n):
    """codec E v3 pack for one geometry and substream count, proven lossless by the reference unpacker (incl. the
    per-substream ring protocol at the instance's ring size) before any kernel uses it. pack_e runs once per (layer,
    rows, geometry, substreams). Returns the pack dict or None (escape overflow, >= 12 bits, or a failed proof)."""
    fmt, mt, stg, wr, wk, ku, s, rt, xs, v = inst
    ed = 32 if (v >> 19) & 1 else 16
    ilp = 1 << ((v >> 22) & 3)
    geo = (wr, wk, ku, s, rt)
    cache = st.setdefault("gepk", {})
    key = (layer, n, geo, ilp, ed)
    if key in cache:
        return cache[key]
    t0 = time.time()
    fr = st[layer][0][: n // 16]  # unpooler at m <= 8 serves rows 0..1023 only
    T, KC = fr.shape[:2]
    tag = "%s n=%d g%d.%d.%d.%d.%d" % (layer, n, wr, wk, ku, s, rt)
    base = (layer, n, geo, ilp)
    if base not in cache:
        cache[base] = _cw_pack_e(fr, geo, tag, ilp=ilp)
        if fr.is_cuda:
            torch.cuda.synchronize()
        print("PREP gepack %s ilp%d pack_e %.2fs" % (tag, ilp, time.time() - t0), flush=True)
    pk = cache[base]
    if pk is not None:
        if pk["stats"]["bits"] >= 12.0:
            print("GE %s ilp%d: %.3f bits >= 12, not served" % (tag, ilp, pk["stats"]["bits"]), flush=True)
            pk = None
        else:
            try:
                good = torch.equal(_cw_unpack_e(pk, T, KC, geo, ed), _cw__frag_bits(fr))
            except AssertionError as err:  # ring protocol violated for this data at this ring size
                print("GE %s ilp%d ed%d: %s, not served" % (tag, ilp, ed, err), flush=True)
                good = False
            if not good:
                print("GE %s ilp%d ed%d: reference unpack failed, not served" % (tag, ilp, ed), flush=True)
                pk = None
    cache[key] = pk
    if fr.is_cuda:
        torch.cuda.synchronize()
    print("PREP gepack %s ilp%d ed%d %s in %.2fs" % (tag, ilp, ed, "proven bit-exact" if pk is not None else "declined", time.time() - t0), flush=True)
    return pk


def _cw__gxplan(st, layer, inst, n, packs):
    fmt, mt, stg, wr, wk, ku, s, rt, xs, v = inst
    if fmt == 4:  # codec E v3: W = plane, W2 = stream, esc = 8-bit XOR list, T = LUT (+ length table) pointer, U = soff pointer
        pk = _cw__gepack(st, layer, inst, n)
        if pk is None:
            return None
        return (_cw_GVI.index(inst), pk["plane"], pk["esc"], pk["lut"].data_ptr(), n, pk["stream"], pk["soff"].data_ptr(), pk)
    if not fmt & 1:  # plain bf16 fragments (r6's FMT 0 / router hi+lo FMT 2): no escapes
        frs = list(st[layer]) if fmt == 2 else [st[layer][0]]
        return (_cw_GVI.index(inst), frs[0], st["gvnoesc"], 0, n, frs[-1], 0)
    if layer not in packs:
        return None
    css, esc = packs[layer]
    e = _cw__gvesc(esc, n // 16, (wr, wk, ku, s, rt, xs))
    if e is None:
        return None  # an escape list overflows (32 per warp): the path is not registered
    cs = css[v & 1]
    src = [c[0] for c in cs]
    return (_cw_GVI.index(inst), src[0], e, cs[0][1], n, src[-1], cs[-1][1])


def _cw__gxbake(st):
    ext = _cw__gvext()
    dev = st["qkv_gate_raw"].device
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    sink = torch.empty((), dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(1234)
    packs = dict(st.get("gvc12", {}))
    frs = list(st["router"])  # 12-bit hi and lo: the lo half must fit the escape lists too (checked per geometry)
    rc = [[_cw__c12(f, dv) for f in frs] for dv in (0, 1)]
    if all(c is not None for cs in rc for c in cs):
        packs["router"] = (rc, torch.cat([torch.cat((c[2], torch.full_like(c[2][:, :1], h)), 1) for h, c in enumerate(rc[1])]))
        print("GX router c12 escapes hi %d lo %d" % (len(rc[1][0][2]), len(rc[1][1][2])), flush=True)
    st["gvnoesc"] = torch.full((1 << 16,), -1, dtype=torch.int32, device=dev)
    res_all = {}
    rw = st["router_raw"]
    rexact = rw.to(torch.bfloat16).float() + (rw - rw.to(torch.bfloat16).float()).to(torch.bfloat16).float()
    todo = []
    for layer in ("qkv_gate", "o", "pooler", "unpooler", "router"):
        for m in (1, 8, 16, 32, 128, 256):
            ps = [(nm, g, v) for nm, ly, ms, g, v in _cw_GXP if ly == layer and m in ms]
            if ps:
                todo.append((layer, m, ps))
    for layer, m, ps in todo:
        f32 = layer == "router"
        w = st[layer + "_raw"]
        K = w.shape[1]
        n = 1024 if layer == "unpooler" and m <= 8 else w.shape[0]
        x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
        out = torch.empty((m, n), dtype=torch.float32 if f32 else torch.bfloat16, device=dev)
        r6 = lambda xx, oo, layer=layer, n=n: _cw__r6(xx, layer, n, st)
        best = ("r6", None, _cw__time_us(r6, x, out, flush, sink))
        print("BAKE %s m=%d r6 %.2f" % (layer, m, best[2]), flush=True)
        for name, geo, v in ps:
            if time.time() - _cw__T0 > _cw_PREPARE_BUDGET_S:
                print("BAKE %s m=%d %s skipped-budget" % (layer, m, name), flush=True)
                continue
            try:
                inst = _cw__gxinst(geo, v, m)
                plan = _cw__gxplan(st, layer, inst, n, packs)
                if plan is None:
                    print("BAKE %s m=%d %s declined-%s" % (layer, m, name, "pack" if inst[0] == 4 else "escapes"), flush=True)
                    continue
                a = (plan[1], plan[5], x, out, plan[2], st["gvws"], st["gvcnt"], plan[3], plan[6])
                grid = ((m + 8 * inst[1] - 1) // (8 * inst[1])) * (n // (16 * inst[3] * inst[7])) * inst[6]
                res = int(ext.gvocc(plan[0], *a))
                if inst[6] > 1 and not (v & 4) and not ((v >> 26) & 15) and res < grid:  # cluster variant: the whole grid must be co-resident
                    print("BAKE %s m=%d %s declined-occ %d<%d" % (layer, m, name, res, grid), flush=True)
                    continue
                if _cw__gvcall(st, plan, x, out) != 0:
                    print("BAKE %s m=%d %s ERROR launch" % (layer, m, name), flush=True)
                    continue
                fn = lambda xx, oo, plan=plan: _cw__gvcall(st, plan, xx, oo)
                ok, msg = _cw__validate(fn, w, m, n, f32, gen, rexact if f32 else None, {8: 5, 16: 9, 32: 17, 128: 121, 256: 250}.get(m))
                if not ok:
                    print("BAKE %s m=%d %s INVALID %s" % (layer, m, name, msg), flush=True)
                    continue
                us = _cw__time_us(fn, x, out, flush, sink)
            except Exception as error:
                print("BAKE %s m=%d %s ERROR %s" % (layer, m, name, str(error).splitlines()[-1][:160]), flush=True)
                continue
            print("BAKE %s m=%d %s %.2f%s" % (layer, m, name, us, "" if res >= grid else " (res %d<%d)" % (res, grid)), flush=True)
            res_all[(layer, m, name)] = (us, fn)
            if us < best[2] * _cw_MARGIN:
                best = (name, plan, us)
        if best[1] is not None:
            st["sel"][(layer, m)] = best[1]
        print("PICK %s m=%d %s %.2f" % (layer, m, best[0], best[2]), flush=True)
        if _cw_P1ALT and best[1] is not None and layer in ("router", "unpooler") and m <= 32 and time.time() - _cw__T0 < _cw_PREPARE_BUDGET_S - 30:
            fb = lambda xx, oo, plan=best[1]: _cw__gvcall(st, plan, xx, oo)
            tb, tr = [], []
            for _ in range(3):  # P1: the pick vs r6, alternated (the bake's 15-replay medians drift ~0.3 us between runs)
                tb.append(_cw__time_us(fb, x, out, flush, sink, 21)); tr.append(_cw__time_us(r6, x, out, flush, sink, 21))
            print("PROBE p1alt %s m=%d %s %.2f r6=%.2f delta=%+.2f" % (layer, m, best[0], min(tb), min(tr), min(tb) - min(tr)), flush=True)
        if layer == "pooler" and m in (1, 16):  # PROBE ecod: the best codec E path vs r6, alternated (pw17 kill test)
            cand = sorted((v_[0], k[2], v_[1]) for k, v_ in res_all.items() if k[:2] == (layer, m) and k[2].startswith("ge-"))
            if not cand:
                print("PROBE ecod pooler m=%d none" % m, flush=True)
            elif time.time() - _cw__T0 > _cw_PREPARE_BUDGET_S:
                print("PROBE ecod pooler m=%d skipped-budget" % m, flush=True)
            else:
                tb, tr = [], []
                for _ in range(3):
                    tb.append(_cw__time_us(cand[0][2], x, out, flush, sink, 21))
                    tr.append(_cw__time_us(r6, x, out, flush, sink, 21))
                print("PROBE ecod pooler m=%d %s %.2f r6=%.2f delta=%+.2f" % (m, cand[0][1], min(tb), min(tr), min(tb) - min(tr)), flush=True)


# pw29: router m = 128 / 256 on wgmma (rwk). Own load_inline extension with sm_90a flags (pw24 lesson); r6's gv
# extension and pw23's rsk / rsk2 are untouched. CTA = 64 router rows (the wgmma M, W as A) x TOKS tokens (the wgmma N:
# m64n128k16 at 128 tokens, m64n256k16 or two n128 sets at 256) x a K slice of KR. One warpgroup (128 threads): every
# 16-B cp.async of the slice issued up front in NSTG commit groups (or a ring of NBUF 64-k slots when NBUF < NSTG),
# x / hi / lo tiles in 128B-swizzle K-major atoms (8 rows x 128 B, SBO 1024) read by both wgmma descriptors; per k16
# step two wgmmas (hi, lo) into the same fp32 accumulators. Epilogue: accumulators -> smem [tok][68] -> 16-B
# red.global.add.v4.f32 into the output zeroed by a memset node (half pw23's v2 op count). Emulated bit-exact by
# proj_rsi/tools/rw_emu.py (layouts, descriptors, ring reuse, epilogue, partial second block).
_cw_RWCU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>
@@WG@@
__device__ __forceinline__ void rw_cpa(uint32_t dst, const void* src, uint32_t sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void rw_cpwait(int n) {  // n is a constant after unrolling: the switch folds
  switch (n) {
    case 7: asm volatile("cp.async.wait_group 7;\n" ::: "memory"); break;
    case 6: asm volatile("cp.async.wait_group 6;\n" ::: "memory"); break;
    case 5: asm volatile("cp.async.wait_group 5;\n" ::: "memory"); break;
    case 4: asm volatile("cp.async.wait_group 4;\n" ::: "memory"); break;
    case 3: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
    case 2: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
    case 1: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
    default: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
  }
}
// K-major, 128B swizzle: start >> 4, LBO 1 (unused), SBO 1024 B (8 rows x 128 B), base offset 0, mode 1 << 62
__device__ __forceinline__ uint64_t rw_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void rw_red4(float* a, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
template <int NA> __device__ __forceinline__ void rw_keep(float* d) {
#pragma unroll
  for (int i = 0; i < NA; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <int WN> __device__ __forceinline__ void rw_mma(float* d, uint64_t a, uint64_t b) {
  if constexpr (WN == 128) rw_mma128(d, a, b); else rw_mma256(d, a, b);
}
// slot = one 64-k chunk: x rows [0, TOKS), hi rows [TOKS, TOKS + 64), lo rows [TOKS + 64, TOKS + 128), 128 B each;
// 16-B column c of row r at slot + r * 128 + ((c ^ (r & 7)) << 4) (TOKS % 8 == 0: the hi / lo tiles keep the phase).
// MODE bits: 1 loads only (ladder), 2 no reductions (ladder), 4 self-zeroing (no memset node: the first CTA of each
// output tile to arrive in a call zeroes the tile and releases a per-tile flag; the others acquire it before their
// reds; per-tile arrival counters are monotonic across calls, so nothing is reset). CL > 1: cluster of CL K-splits
// pre-reduces its partials through DSMEM, each CTA then reds 1/CL of the token rows.
__device__ __forceinline__ int rw_ldacq(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void rw_strel(int* p, int v) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned long long rw_gt() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t) :: "memory"); return t;
}
__device__ __forceinline__ void rw_csync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
template <int KR, int NSTG, int NBUF, int TOKS, int WN, int MINB, int MODE, int CL>
__global__ void __launch_bounds__(128, MINB) rwk(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ hi,
                                                 const __nv_bfloat16* __restrict__ lo, float* out, int m, int N, int K,
                                                 int* cnt, int slot) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
  __trap();  // an unexpected plain sm_90 pass compiles to a stub instead of failing the extension
#else
  constexpr bool RING = NBUF < NSTG;
  constexpr int QT = KR / 16, QS = QT / NSTG, CPS = 2 * QS, NSLOT = RING ? NBUF : KR / 64;
  constexpr int ROWS = TOKS + 128, SB = ROWS * 128, NA = TOKS / 2, NH = TOKS / WN, SP = 68, LI = ROWS * CPS / 128;
  static_assert(KR % 64 == 0 && QT % NSTG == 0 && (ROWS * CPS) % 128 == 0, "stages");
  static_assert(RING ? QS == 4 : NBUF == NSTG, "a ring stage is one 64-k chunk");
  static_assert(TOKS % WN == 0 && TOKS * SP * 4 <= NSLOT * SB, "epilogue staging");
  extern __shared__ uint8_t rw_smem[];
  const uint32_t raw = (uint32_t)__cvta_generic_to_shared(rw_smem), base = (raw + 1023u) & ~1023u;
  float* sd = (float*)(rw_smem + (base - raw));
  const int n0 = blockIdx.x * 64, k0 = blockIdx.y * KR, t0 = blockIdx.z * TOKS, tid = threadIdx.x;
  constexpr bool ST = (MODE & 16) != 0;  // MODE 16: globaltimer stamps by thread 0 into cnt[8192..] (8 x u64 per CTA)
  unsigned long long ts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (ST && tid == 0) ts[0] = rw_gt();
  auto load = [&](int s) {
#pragma unroll
    for (int it = 0; it < LI; it++) {
      const int i = tid + it * 128, r = i / CPS, cc = s * CPS + i % CPS, c = cc & 7;
      const uint32_t dst = base + ((cc >> 3) % NSLOT) * SB + r * 128 + ((c ^ (r & 7)) << 4);
      if (r < TOKS) {
        const int tok = t0 + r;
        rw_cpa(dst, x + (size_t)min(tok, m - 1) * K + k0 + cc * 8, tok < m ? 16u : 0u);
      } else if (r < TOKS + 64) {
        rw_cpa(dst, hi + (size_t)(n0 + r - TOKS) * K + k0 + cc * 8, 16u);
      } else {
        rw_cpa(dst, lo + (size_t)(n0 + r - TOKS - 64) * K + k0 + cc * 8, 16u);
      }
    }
  };
  float d[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) d[i] = 0.f;
#pragma unroll
  for (int s = 0; s < (RING ? NBUF : NSTG); s++) {
    load(s);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  if (ST && tid == 0) ts[1] = rw_gt();
  const int rows = min(TOKS, m - t0);
  int* ctr = cnt + (slot * 64 + blockIdx.x + gridDim.x * blockIdx.z) * 2;  // per-tile arrival counter (monotonic)
  int arrived = 0;
  if constexpr ((MODE & 4) != 0) {  // self-zeroing: each of the G K-split CTAs zeroes 1/G of the tile, then arrives
    const int G = (int)gridDim.y, E = rows * 16, e0 = (int)blockIdx.y * E / G, e1 = ((int)blockIdx.y + 1) * E / G;
    for (int i = e0 + tid; i < e1; i += 128) {
      const int r = i >> 4, c4 = i & 15;
      *(float4*)(out + (size_t)(t0 + r) * N + n0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
    if (tid == 0) asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;\n" : "=r"(arrived) : "l"(ctr) : "memory");
  }
  rw_keep<NA>(d);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int s = 0; s < NSTG; s++) {
    rw_cpwait(RING ? (s == 0 ? NBUF - 1 : NBUF - 2) : NSTG - 1 - s);  // stage s landed (this thread's copies)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");     // generic (cp.async) writes -> wgmma reads
    __syncthreads();
    if (ST && tid == 0 && s == 0) ts[2] = rw_gt();
    if (ST && tid == 0 && s == NSTG - 1) ts[3] = rw_gt();
#pragma unroll
    for (int qq = 0; qq < QS; qq++) {
      const int q = s * QS + qq;
      const uint32_t sb = base + ((q >> 2) % NSLOT) * SB + (q & 3) * 32;
      const uint64_t dh = rw_desc(sb + TOKS * 128), dl = rw_desc(sb + (TOKS + 64) * 128);
#pragma unroll
      for (int h = 0; h < NH; h++) {
        const uint64_t db = rw_desc(sb + h * WN * 128);
        if constexpr (!(MODE & 1)) {  // MODE 1 (ladder): loads only, no wgmma
          rw_mma<WN>(d + h * (WN / 2), dh, db);
          rw_mma<WN>(d + h * (WN / 2), dl, db);
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if constexpr (RING) {
      if (s >= 1) {  // stage s - 1's wgmmas done in every warp -> refill its slot with stage s - 1 + NBUF
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        __syncthreads();
        if (s - 1 + NBUF < NSTG) load(s - 1 + NBUF);
        asm volatile("cp.async.commit_group;\n" ::: "memory");  // possibly empty: keeps the group count uniform
        rw_keep<NA>(d);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      }
    }
  }
  if constexpr ((MODE & 4) != 0) {  // every slice of this call's tile zeroed (arrivals of a call are contiguous); polled
    if (tid == 0) {                 // while the last wgmmas run, ordered before the reds by the staging barriers
      const int G = (int)gridDim.y, target = (arrived / G + 1) * G;
      while (rw_ldacq(ctr) < target) { }
    }
    __syncwarp();
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  rw_keep<NA>(d);
  __syncthreads();  // every warp's wgmmas are done before the staging overwrites the tiles
  if (ST && tid == 0) ts[4] = rw_gt();
  const int lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int h = 0; h < NH; h++)
#pragma unroll
    for (int i = 0; i < WN / 8; i++) {  // D: d[4i + e] = (row 16w + g (+8 for e >= 2), token 8i + 2t (+1 for odd e))
      const int tok = h * WN + 8 * i + 2 * t, n = 16 * w + g;
      const float* e = d + h * (WN / 2) + 4 * i;
      sd[tok * SP + n] = e[0]; sd[(tok + 1) * SP + n] = e[1];
      sd[tok * SP + n + 8] = e[2]; sd[(tok + 1) * SP + n + 8] = e[3];
    }
  if constexpr (CL > 1) rw_csync(); else __syncthreads();
  if (ST && tid == 0) ts[5] = rw_gt();
  const int nr = (MODE & 2) ? 0 : rows;  // MODE 2 (ladder): no reductions
  if constexpr (CL == 1) {
    // MODE 8: rotate the row order by K split, so the G CTAs of a tile (finishing together) hit different lines
    const int rot = (MODE & 8) ? (int)blockIdx.y * (nr / (int)gridDim.y + 1) : 0;
    for (int i = tid; i < nr * 16; i += 128) {
      int r = (i >> 4) + rot;
      r = (MODE & 8) ? r % nr : r;
      const int c4 = i & 15;
      rw_red4(out + (size_t)(t0 + r) * N + n0 + 4 * c4, *(const float4*)(sd + r * SP + 4 * c4));
    }
  } else {
    uint32_t rk;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rk));
    uint32_t rem[CL];
#pragma unroll
    for (int q = 0; q < CL; q++) asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rem[q]) : "r"(base), "r"(q));
    const int mine = nr > (int)rk ? (nr - (int)rk + CL - 1) / CL : 0;  // token rows rk, rk + CL, ...
    for (int i = tid; i < mine * 16; i += 128) {
      const int r = (int)rk + CL * (i >> 4), c4 = i & 15;
      const uint32_t off = (uint32_t)(r * SP + 4 * c4) * 4u;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int q = 0; q < CL; q++) {
        float4 v;
        asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rem[q] + off) : "memory");
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
      }
      rw_red4(out + (size_t)(t0 + r) * N + n0 + 4 * c4, a);
    }
    rw_csync();  // no CTA leaves while a peer may still read its staging
  }
  if constexpr (ST) {
    __syncthreads();
    if (tid == 0) {
      ts[6] = rw_gt();
      unsigned long long* dbg = (unsigned long long*)(cnt + 16384) + 8 * (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z));
#pragma unroll
      for (int j = 0; j < 7; j++) dbg[j] = ts[j];
      uint32_t sm; asm volatile("mov.u32 %0, %%smid;\n" : "=r"(sm));
      dbg[7] = sm;
    }
  }
#endif
}
template <int KR, int NSTG, int NBUF, int TOKS, int WN, int MINB, int MODE, int CL>
static int rw_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, int m, int N, int K,
                 int* cnt, int slot, cudaStream_t st) {
  constexpr int NSLOT = NBUF < NSTG ? NBUF : KR / 64, SM = NSLOT * (TOKS + 128) * 128 + 1024;
  if (N % 64 || K % KR || m < 1 || (K / KR) % CL || (N / 64) * ((m + TOKS - 1) / TOKS) > 64) return -4;
  auto kern = rwk<KR, NSTG, NBUF, TOKS, WN, MINB, MODE, CL>;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = SM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = CL; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = CL > 1 ? 1 : 0;
  if (cudaLaunchKernelEx(&cfg, kern, x, hi, lo, out, m, N, K, cnt, slot) != cudaSuccess) return (int)cudaGetLastError();
  return (int)cudaGetLastError();
}
template <int KR, int NSTG, int NBUF, int TOKS, int WN, int MINB, int MODE, int CL>
static int rw_occ(int m, int N, int K) {  // max co-resident clusters (CL > 1) or CTAs per SM (CL == 1)
  constexpr int NSLOT = NBUF < NSTG ? NBUF : KR / 64, SM = NSLOT * (TOKS + 128) * 128 + 1024;
  auto kern = rwk<KR, NSTG, NBUF, TOKS, WN, MINB, MODE, CL>;
  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }
  int n = -1;
  if (CL == 1) {
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, 128, SM) != cudaSuccess) { cudaGetLastError(); return -7; }
    return n;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = SM;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = CL; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -8; }
  return n;
}
// ---- pw29m: rtk = warp-specialised TMA router. Warps 0-3: the consumer warpgroup (wgmma, self-zeroing, epilogue);
// warp 4 lane 0: producer issuing per 64-k stage three 2D TMA boxes (x {64, TOKS}, hi {64, 64}, lo {64, 64}, 128B
// swizzle, x rows >= m zero-filled) into an NBUF-slot ring guarded by full / empty mbarriers. Slot layout, descriptors,
// wgmma and epilogue are rwk's. MODE: 4 self-zeroing, 16 stamps (as rwk).
struct alignas(64) RtMap { unsigned long long v[16]; };
__device__ __forceinline__ void rt_mbinit(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void rt_mbwait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRT_WAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RT_WAIT_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rt_mbarrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rt_mbexpect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void rt_tile(uint32_t dst, const RtMap* tm, int k, int row, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k), "r"(row), "r"(bar) : "memory");
}
__device__ __forceinline__ void rt_tile_mc(uint32_t dst, const RtMap* tm, int k, int row, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k), "r"(row), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ void rt_rarrive(uint32_t bar, uint32_t rank) {  // arrive on the same mbarrier in CTA `rank`
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(bar), "r"(rank));
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(r) : "memory");
}
__device__ __forceinline__ void rt_cbar() { asm volatile("bar.sync 1, 128;\n" ::: "memory"); }  // consumer warpgroup only
template <int KR, int NBUF, int TOKS, int WN, int MINB, int MODE>
__global__ void __launch_bounds__((MODE & 4) ? 192 : 160, MINB) rtk(const __grid_constant__ RtMap tx, const __grid_constant__ RtMap th,
                                                 const __grid_constant__ RtMap tl, float* out, int m, int N, int K,
                                                 int* cnt, int slot) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
  __trap();
#else
  constexpr int NSTG = KR / 64, ROWS = TOKS + 128, SB = ROWS * 128, NA = TOKS / 2, NH = TOKS / WN, SP = 68;
  constexpr int NSLOT = NBUF < NSTG ? NBUF : NSTG;
  static_assert(KR % 64 == 0 && TOKS % WN == 0 && TOKS * SP * 4 <= NSLOT * SB && SB % 1024 == 0, "rtk");
  constexpr bool ST = (MODE & 16) != 0;
  constexpr bool MC = (MODE & 32) != 0;  // cluster of the 4 n-tiles: each CTA multicasts a quarter of the x box to all 4
  static_assert(!MC || TOKS % 32 == 0, "mc");
  extern __shared__ uint8_t rw_smem[];
  const uint32_t raw = (uint32_t)__cvta_generic_to_shared(rw_smem), base = (raw + 1023u) & ~1023u;
  const uint32_t bars = base + NSLOT * SB;  // full[NSLOT], empty[NSLOT]
  float* sd = (float*)(rw_smem + (base - raw));
  const int n0 = blockIdx.x * 64, k0 = blockIdx.y * KR, t0 = blockIdx.z * TOKS, tid = threadIdx.x;
  unsigned long long ts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (ST && tid == 0) ts[0] = rw_gt();
  if ((MODE & 64) && tid == 128) {  // MODE 64: fetch the three tensor maps before the barrier setup
    asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&th) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tl) : "memory");
  }
  if (tid == 0) {
    for (int i = 0; i < NSLOT; i++) { rt_mbinit(bars + 8 * i, 1); rt_mbinit(bars + 8 * (NSLOT + i), MC ? 16 : 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (MC) rw_csync(); else __syncthreads();  // MC: every CTA's barriers exist before any multicast / remote arrive
  const int rows = min(TOKS, m - t0);
  if (tid >= 160) {  // MODE 4: the zeroing warp (off the consumers' critical path): zero 1/G of the tile, arrive with
    int* ctr = cnt + (slot * 64 + blockIdx.x + gridDim.x * blockIdx.z) * 2;  // release, poll the call's G arrivals,
    const int G = (int)gridDim.y, E = rows * 16, e0 = (int)blockIdx.y * E / G, e1 = ((int)blockIdx.y + 1) * E / G;
    const int ln = tid - 160;                                                // then meet the consumers before the reds
    for (int i = e0 + ln; i < e1; i += 32) {
      const int r = i >> 4, c4 = i & 15;
      *(float4*)(out + (size_t)(t0 + r) * N + n0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncwarp();
    if (ln == 0) {
      int arrived;
      asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;\n" : "=r"(arrived) : "l"(ctr) : "memory");
      const int target = (arrived / G + 1) * G;
      while (rw_ldacq(ctr) < target) { }
    }
    __syncwarp();
    asm volatile("bar.sync 2, 160;\n" ::: "memory");
    return;
  }
  if (tid >= 128) {  // producer warp
    if (tid == 128) {
      for (int s = 0; s < NSTG; s++) {
        const int sl = s % NSLOT;
        if (s >= NSLOT) rt_mbwait(bars + 8 * (NSLOT + sl), (uint32_t)((s / NSLOT - 1) & 1));
        const uint32_t fb = bars + 8 * sl, dst = base + sl * SB;
        rt_mbexpect(fb, (uint32_t)SB);
        if constexpr (MC) {
          uint32_t rk;
          asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rk));
          rt_tile_mc(dst + rk * (TOKS / 4) * 128, &tx, k0 + 64 * s, t0 + (int)rk * (TOKS / 4), fb, (uint16_t)0xF);
        } else {
          rt_tile(dst, &tx, k0 + 64 * s, t0, fb);
        }
        rt_tile(dst + TOKS * 128, &th, k0 + 64 * s, n0, fb);
        rt_tile(dst + (TOKS + 64) * 128, &tl, k0 + 64 * s, n0, fb);
      }
    }
    return;
  }
  if (ST && tid == 0) ts[1] = rw_gt();
  float d[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) d[i] = 0.f;
  rw_keep<NA>(d);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll 1
  for (int s = 0; s < NSTG; s++) {
    const int sl = s % NSLOT;
    rt_mbwait(bars + 8 * sl, (uint32_t)((s / NSLOT) & 1));
    if (ST && tid == 0 && s == 0) ts[2] = rw_gt();
    if (ST && tid == 0 && s == NSTG - 1) ts[3] = rw_gt();
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint32_t sb = base + sl * SB + q * 32;
      const uint64_t dh = rw_desc(sb + TOKS * 128), dl = rw_desc(sb + (TOKS + 64) * 128);
#pragma unroll
      for (int h = 0; h < NH; h++) {
        const uint64_t db = rw_desc(sb + h * WN * 128);
        rw_mma<WN>(d + h * (WN / 2), dh, db);
        rw_mma<WN>(d + h * (WN / 2), dl, db);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if (s >= 1) {
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");  // stage s - 1 retired in this warp
      rw_keep<NA>(d);
      if ((tid & 31) == 0 && s - 1 + NSLOT < NSTG) {
        if constexpr (MC) {
#pragma unroll
          for (uint32_t q = 0; q < 4; q++) rt_rarrive(bars + 8 * (NSLOT + (s - 1) % NSLOT), q);
        } else {
          rt_mbarrive(bars + 8 * (NSLOT + (s - 1) % NSLOT));
        }
      }
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  rw_keep<NA>(d);
  rt_cbar();
  if (ST && tid == 0) ts[4] = rw_gt();
  const int lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int h = 0; h < NH; h++)
#pragma unroll
    for (int i = 0; i < WN / 8; i++) {
      const int tok = h * WN + 8 * i + 2 * t, n = 16 * w + g;
      const float* e = d + h * (WN / 2) + 4 * i;
      sd[tok * SP + n] = e[0]; sd[(tok + 1) * SP + n] = e[1];
      sd[tok * SP + n + 8] = e[2]; sd[(tok + 1) * SP + n + 8] = e[3];
    }
  if constexpr ((MODE & 4) != 0) asm volatile("bar.sync 2, 160;\n" ::: "memory");  // staged + this call's tile zeroed
  else rt_cbar();
  if (ST && tid == 0) ts[5] = rw_gt();
  for (int i = tid; i < rows * 16; i += 128) {
    const int r = i >> 4, c4 = i & 15;
    rw_red4(out + (size_t)(t0 + r) * N + n0 + 4 * c4, *(const float4*)(sd + r * SP + 4 * c4));
  }
  if constexpr (ST) {
    rt_cbar();
    if (tid == 0) {
      ts[6] = rw_gt();
      unsigned long long* dbg = (unsigned long long*)(cnt + 16384) + 8 * (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z));
#pragma unroll
      for (int j = 0; j < 7; j++) dbg[j] = ts[j];
      uint32_t smid; asm volatile("mov.u32 %0, %%smid;\n" : "=r"(smid));
      dbg[7] = smid;
    }
  }
#endif
}
typedef CUresult (*RtEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RtMap), "CUtensorMap size");
static int rt_map(RtMap& tm, const void* p, int rows, int K, int box_rows) {
  static RtEncodeFn enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (RtEncodeFn)fn;
  }
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int KR, int NBUF, int TOKS, int WN, int MINB, int MODE>
static int rt_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, int m, int N, int K,
                 int* cnt, int slot, cudaStream_t st) {
  constexpr int NSTG = KR / 64, NSLOT = NBUF < NSTG ? NBUF : NSTG, SM = NSLOT * (TOKS + 128) * 128 + 1024 + 16 * NSLOT;
  if (N % 64 || K % KR || m < 1 || (N / 64) * ((m + TOKS - 1) / TOKS) > 64) return -4;
  auto kern = rtk<KR, NBUF, TOKS, WN, MINB, MODE>;
  static bool once = false;
  static int slots = 0;  // co-resident CTAs (self-zeroing waits across the K splits of a tile: never launch a 2-wave grid)
  if (!once) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }
    int per = 0, dev = 0, sms = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, (MODE & 4) ? 192 : 160, SM) != cudaSuccess) { cudaGetLastError(); return -7; }
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    slots = per * sms;
    once = true;
  }
  if ((MODE & 4) && (MODE & 32)) return -31;  // multicast clusters + self-zeroing: co-residency not guaranteed
  if ((MODE & 4) && (N / 64) * (K / KR) * ((m + TOKS - 1) / TOKS) > slots) return -30;
  constexpr bool MC = (MODE & 32) != 0;
  RtMap tx, th, tl;
  int r = rt_map(tx, x, m, K, MC ? TOKS / 4 : TOKS);
  if (!r) r = rt_map(th, hi, N, K, 64);
  if (!r) r = rt_map(tl, lo, N, K, 64);
  if (r) return r;
  if (MC && N / 64 != 4) return -4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);
  cfg.blockDim = dim3((MODE & 4) ? 192 : 160, 1, 1);
  cfg.dynamicSmemBytes = SM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 4; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = MC ? 1 : 0;
  if (cudaLaunchKernelEx(&cfg, kern, tx, th, tl, out, m, N, K, cnt, slot) != cudaSuccess) return (int)cudaGetLastError();
  return (int)cudaGetLastError();
}
template <int KR, int NBUF, int TOKS, int WN, int MINB, int MODE>
static int rt_occ(int m, int N, int K) {  // co-resident clusters of 4 (MODE 32) or CTAs per SM
  constexpr int NSTG = KR / 64, NSLOT = NBUF < NSTG ? NBUF : NSTG, SM = NSLOT * (TOKS + 128) * 128 + 1024 + 16 * NSLOT;
  auto kern = rtk<KR, NBUF, TOKS, WN, MINB, MODE>;
  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }
  const int nt = (MODE & 4) ? 192 : 160;
  int n = -1;
  if (!(MODE & 32)) {
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, nt, SM) != cudaSuccess) { cudaGetLastError(); return -7; }
    return n;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);
  cfg.blockDim = dim3(nt, 1, 1);
  cfg.dynamicSmemBytes = SM;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 4; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -8; }
  return n;
}
int64_t rwocc(int64_t v, int64_t m, int64_t N, int64_t K) {
  switch (v) {
@@RTOCC@@
@@RWOCC@@
  }
  return -2;
}
int64_t rwrun(int64_t v, torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out, torch::Tensor cnt) {
  if (x.size(1) != hi.size(1) || out.size(0) != x.size(0) || out.size(1) != hi.size(0) || !x.is_contiguous() || !out.is_contiguous()) return -10;
  if (((uintptr_t)out.data_ptr() & 15) || ((uintptr_t)x.data_ptr() & 15)) return -11;
  if (cnt.numel() < 128 * 64 * 2) return -12;
  if (v >= 20000 && cnt.numel() < 16384 + 2 * 8 * 1024) return -13;
  const __nv_bfloat16 *xp = (const __nv_bfloat16*)x.data_ptr(), *h = (const __nv_bfloat16*)hi.data_ptr(), *l = (const __nv_bfloat16*)lo.data_ptr();
  float* o = out.data_ptr<float>();
  int* c = cnt.data_ptr<int>();
  const int m = x.size(0), N = out.size(1), K = x.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  switch (v) {
@@RWCASES@@
@@RTCASES@@
  }
  return -2;
}
"""
_cw_RWFLAGS = ["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a", "-DNDEBUG"]
# variant -> rwk<KR, NSTG, NBUF, TOKS, WN, MINB>
_cw_RWV = {100: (256, 4, 4, 128, 128, 1), 101: (256, 8, 8, 128, 128, 1), 102: (128, 4, 4, 128, 128, 2), 103: (512, 8, 6, 128, 128, 1),
       110: (256, 4, 4, 256, 256, 1), 111: (256, 8, 8, 256, 256, 1), 112: (128, 4, 4, 256, 256, 2), 113: (256, 8, 8, 256, 128, 1),
       114: (512, 8, 4, 256, 256, 1)}
_cw_RWV = {k: v + (0, 1) for k, v in _cw_RWV.items()}  # + (MODE, CL)
_cw_RWV.update({104: (256, 4, 3, 128, 128, 2, 0, 1), 105: (256, 4, 2, 128, 128, 2, 0, 1), 106: (256, 4, 2, 128, 128, 2, 4, 1),
            120: _cw_RWV[100][:6] + (4, 1), 121: _cw_RWV[100][:6] + (0, 2), 123: _cw_RWV[100][:6] + (4, 2), 126: _cw_RWV[101][:6] + (4, 1),
            127: _cw_RWV[102][:6] + (4, 1), 107: (256, 4, 3, 128, 128, 2, 4, 1), 140: (256, 4, 3, 128, 128, 2, 4, 2),
            141: (256, 4, 3, 128, 128, 2, 0, 2), 142: _cw_RWV[101][:6] + (4, 2),
            150: _cw_RWV[101][:6] + (12, 1), 151: (256, 4, 3, 128, 128, 2, 12, 1), 152: (256, 4, 4, 128, 128, 1, 12, 1),
            130: _cw_RWV[113][:6] + (4, 1), 131: _cw_RWV[113][:6] + (0, 2), 136: _cw_RWV[112][:6] + (4, 1)})
_cw_RWV.update({108: (512, 8, 3, 128, 128, 2, 0, 1)})
_cw_RWST = (101, 104, 107, 103, 108, 113, 130)  # MODE 16 (globaltimer stamps) instances: variant + 20000
_cw_RWV.update({v + 20000: _cw_RWV[v][:6] + (_cw_RWV[v][6] | 16, _cw_RWV[v][7]) for v in _cw_RWST})
# pw29m rtk variants: (KR, NBUF, TOKS, WN, MINB, MODE)
_cw_RTV = {200: (512, 6, 128, 128, 1, 4), 201: (256, 3, 128, 128, 2, 4), 202: (256, 4, 256, 128, 1, 4), 203: (512, 4, 256, 128, 1, 4),
       204: (1024, 6, 128, 128, 1, 4), 206: (512, 6, 128, 128, 1, 0), 210: (256, 4, 128, 128, 1, 4), 211: (256, 3, 128, 128, 2, 4),
       230: (512, 6, 128, 128, 1, 32), 231: (256, 3, 128, 128, 2, 32), 232: (256, 4, 128, 128, 1, 32),
       240: (512, 6, 128, 128, 1, 68), 241: (256, 3, 128, 128, 2, 68), 242: (256, 4, 128, 128, 1, 68)}
# 220-223 (multicast + self-zeroing) deadlock when not every cluster is co-resident (the zeroing wait spans clusters): not built
_cw_RTV.update({v + 20000: c[:5] + (c[5] | 16,) for v, c in list(_cw_RTV.items())})
_cw_RWLAD = True  # pw29h ladder instances: variant + 1000 * MODE (1 = loads only, 2 = no reds, 3 = loads only, no reds)
if _cw_RWLAD:
    _cw_RWV.update({k + 1000 * md: _cw_RWV[k][:6] + (md, 1) for k in (101, 104) for md in (1, 2, 3)})


def _cw__rwwg(n):
    """the SS wgmma m64nNk16 (bf16 in, fp32 accumulate in place) as an inline-asm device function"""
    r = n // 2
    regs = ", ".join("%%%d" % i for i in range(r))
    outs = ", ".join('"+f"(d[%d])' % i for i in range(r))
    return ('__device__ __forceinline__ void rw_mma%d(float* d, uint64_t a, uint64_t b) {\n'
            '#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n'
            '  asm volatile("wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, 1, 1, 1, 0, 0;\\n"\n'
            '    : %s : "l"(a), "l"(b));\n'
            '#endif\n}\n') % (n, n, regs, r, r + 1, outs)


def _cw__rwsrc():
    use = {v: c for v, c in _cw_RWV.items() if _cw_RWALL or v in {p[1] for p in _cw_RSP}}
    ruse = {v: c for v, c in _cw_RTV.items() if _cw_RWALL or v in {p[1] for p in _cw_RSP}}
    rtc = "\n".join("    case %d: return rt_go<%s>(xp, h, l, o, m, N, K, c, %d, st);" % (v, ", ".join(map(str, c)), 64 + i) for i, (v, c) in enumerate(sorted(_cw_RTV.items())) if v in ruse)
    cases = "\n".join("    case %d: return rw_go<%s>(xp, h, l, o, m, N, K, c, %d, st);" % (v, ", ".join(map(str, c)), i) for i, (v, c) in enumerate(sorted(_cw_RWV.items())) if v in use)
    occ = "\n".join("    case %d: return rw_occ<%s>(m, N, K);" % (v, ", ".join(map(str, c))) for v, c in sorted(use.items()))
    return _cw_RWCU.replace("@@WG@@", _cw__rwwg(128) + _cw__rwwg(256)).replace("@@RWCASES@@", cases).replace("@@RWOCC@@", occ).replace("@@RTCASES@@", rtc).replace("@@RTOCC@@", "\n".join("    case %d: return rt_occ<%s>(m, N, K);" % (v, ", ".join(map(str, c))) for v, c in sorted(ruse.items())))


_cw__rwmod = []


def _cw__rwext():
    if not _cw__rwmod:
        import binascii
        t = time.time()
        src = _cw__rwsrc()
        import os
        arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"  # pw29h: torch otherwise adds compute_90 and ptxas rejects wgmma there
        try:
            _cw__rwmod.append(load_inline("rw29_%x" % binascii.crc32(src.encode()), cpp_sources="int64_t rwrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor); int64_t rwocc(int64_t, int64_t, int64_t, int64_t);",
                                      cuda_sources=src, functions=["rwrun", "rwocc"], extra_cuda_cflags=_cw_RWFLAGS, verbose=False))
        finally:
            if arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch
        print("PREP rw compiled in %.0fs (at %.0fs)" % (time.time() - t, time.time() - _cw__T0), flush=True)
    return _cw__rwmod[0]


# pw22/pw23: router m = 128 / 256 split-K kernels. (name, variant, zero-fill node, served m). rs64k32 = pw22's winner
# (rsk BN 64 x KR 256, one wait), kept as the in-run reference. pw23 (rsk2): the K slice in NSTG commit groups issued up
# front, stage s multiplied once it lands; rp64k32s4 / s2 = rs64k32's geometry with 4 / 2 stages; rp64k64x2 = BN 64 x
# KR 128, 64 KB, 2 CTAs/SM (4 x 64 = 256 CTAs); rp64k32sc = s4 with the self-cleaning reduction (red.add into a
# persistent zeroed workspace, the CTA completing a tile copies it out and re-zeroes it: no memset node). m = 256: one
# CTA holds both 128-token blocks (TOKS 256: every W fragment feeds 4 m16 tiles): rv64k32 (192 KB, 128 CTAs), rv64k64x2
# (96 KB, 256 CTAs at 2/SM), rv64k32sc (self-cleaning).
_cw_RSPALL = [("rs64k32", 0, True, (128, 256)), ("rp64k32s4", 5, True, (128,)), ("rp64k32s2", 6, True, (128,)),
       ("rp64k64x2", 7, True, (128,)), ("rp64k32sc", 8, False, (128,)),
       ("rv64k32", 9, True, (256,)), ("rv64k64x2", 10, True, (256,)), ("rv64k32sc", 11, False, (256,)),
       # pw29 (rwk, wgmma; variant >= 100 = RWV): rw64k32s4 / s8 = 128 CTAs, 4 / 8 stages; rw64k64s4x2 = KR 128, 256
       # CTAs at 2/SM (also m=256 as two 128-token blocks, 512 CTAs); rw64k16r6 = KR 512 (64 CTAs), ring of 6 slots;
       # rwv* = both 128-token blocks in one CTA (n256, or h2 = two n128 sets), rwv64k16r4 = 64 CTAs, ring of 4
       ("rw64k32s4", 100, True, (128,)), ("rw64k32s8", 101, True, (128, 256)), ("rw64k64s4x2", 102, True, (128, 256)),
       ("rw64k16r6", 103, True, (128,)), ("rwv64k32s4", 110, True, (256,)), ("rwv64k32s8", 111, True, (256,)),
       ("rwv64k64s4x2", 112, True, (256,)), ("rwv64k32s8h2", 113, True, (256,)), ("rwv64k16r4", 114, True, (256,)),
       # pw29h: z = self-zeroing (no memset node), cN = cluster of N K-splits pre-reducing through DSMEM
       ("rw64k32s4z", 120, False, (128,)), ("rw64k32s4c2", 121, True, (128,)), ("rw64k32s4zc2", 123, False, (128,)),
       ("rw64k32s8z", 126, False, (128, 256)), ("rw64k64s4x2z", 127, False, (128, 256)),
       ("rw64k32r3x2", 104, True, (128, 256)), ("rw64k32r2x2", 105, True, (128, 256)), ("rw64k32r2x2z", 106, False, (128, 256)),
       ("rw64k32r3x2z", 107, False, (128, 256)), ("rw64k16r3x2", 108, True, (128, 256)), ("rw64k32r3x2zc2", 140, False, (128, 256)), ("rw64k32r3x2c2", 141, True, (128, 256)), ("rw64k32s8zc2", 142, False, (128,)),
       ("rw64k32s8zr", 150, False, (128, 256)), ("rw64k32r3x2zr", 151, False, (128, 256)), ("rw64k32s4zr", 152, False, (128,)),
       ("rt64k16b6z", 200, False, (128, 256)), ("rt64k32b3x2z", 201, False, (128, 256)), ("rtv64k32b4z", 202, False, (256,)),
       ("rtv64k16b4z", 203, False, (256,)), ("rt64k8b6z", 204, False, (128, 256)), ("rt64k16b6", 206, True, (128, 256)),
       ("rt64k32b4z", 210, False, (128, 256)), ("rt64k32b3x2bz", 211, False, (128,)),
       ("rt64k16b6m", 230, True, (128, 256)), ("rt64k32b3x2m", 231, True, (128, 256)), ("rt64k32b4m", 232, True, (128,)),
       ("rt64k16b6zp", 240, False, (128, 256)), ("rt64k32b3x2zp", 241, False, (128, 256)), ("rt64k32b4zp", 242, False, (128,)),
       ("rwv64k32s8h2z", 130, False, (256,)), ("rwv64k32s8h2c2", 131, True, (256,)), ("rwv64k64s4x2z", 136, False, (256,))]

# pw29h shipped bake set (H100 rbench, judge-like read flush): pw23's rp64k32s4 as the in-run incumbent, pw29's
# rw64k32s8 as the wgmma reference, the self-zeroing winners; every self-zeroing grid is one co-resident wave.
_cw_RSP = [p for p in _cw_RSPALL if p[0] in ("rw64k32s8z", "rw64k32r3x2z", "rt64k32b4z", "rt64k32b3x2bz", "rt64k32b3x2z", "rt64k16b6z")]
# pw35: m = 128: rw64k32s8z (the judge's current pick) vs the rtk paths; m = 256: rw64k32r3x2z vs rtk, all against r6 (F1).
# One co-resident wave per self-zeroing grid (rt_go also declines otherwise).
_cw_RSP = [(nm, v, zf, {"rw64k32s8z": (128,), "rt64k32b4z": (128,), "rt64k32b3x2bz": (128,), "rw64k32r3x2z": (256,),
                    "rt64k16b6z": (256,)}.get(nm, ms)) for nm, v, zf, ms in _cw_RSP]
_cw_RWALL = False  # rbench sets True: build every RWV instance, not only the shipped ones


_cw_P1ALT = True
_cw_PR27 = False  # P1: the rd8 ladder was read on the H100 (audits/p1-h100.md)


def _cw__pr27(st):
    """PROBE rd8 (pw27, no paths): the floor of an 8 MB read with every load issued at launch, in the bake's timing
    (cold-L2 graph replay, in-prepare): ld.global 16 B x NL per thread at G = 128 / 132 / 264 / 528 CTAs x 256 threads;
    + 64 fp32 red.adds per CTA into a memset-zeroed 8 KB output (memset in the graph); + a cluster-8 DSMEM reduce;
    cp.async.bulk 8 / 16 KB chunks per CTA. 'PROBE rd8 <name> <us> <tb/s> tbs'."""
    dev = st["pooler_raw"].device
    ext = _cw__gvext()
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    sink32 = torch.empty((), dtype=torch.float32, device=dev)
    nb = 8 << 20
    buf = torch.randint(0, 255, (nb,), dtype=torch.uint8, device=dev)
    out = torch.zeros((2048,), dtype=torch.float32, device=dev)
    sink = torch.zeros((1024,), dtype=torch.int32, device=dev)
    x0 = torch.empty((1, 1), device=dev)
    zero = lambda: out.zero_()
    for name, kind, G, z in (("ldg-g128-nl16", 0, 128, False), ("ldg-g132-nl16", 0, 132, False), ("ldg-g264-nl8", 1, 264, False),
                             ("ldg-g528-nl4", 2, 528, False), ("ldg-g1056-nl2", 3, 1056, False), ("ldg-g264-red", 4, 264, True),
                             ("ldg-g264-c8", 5, 264, False), ("blk8k-g128", 6, 128, False), ("blk16k-g128", 7, 128, False),
                             ("blk8k-g256", 6, 256, False)):
        try:
            def fn(xx, oo, kind=kind, G=G, z=z):
                if z:
                    zero()
                return ext.prrun(kind, G, buf, out, sink)
            code = fn(x0, out)
            if code:
                print("PROBE rd8 %s launch-error %d" % (name, code), flush=True)
                continue
            us = _cw__time_us(fn, x0, out, flush, sink32)
            print("PROBE rd8 %s %.2f %.2f tbs" % (name, us, nb / us / 1e6), flush=True)
        except Exception as error:
            print("PROBE rd8 %s ERROR %s" % (name, str(error).splitlines()[-1][:120]), flush=True)
    print("PROBE rd8 empty-memset %.2f" % _cw__time_us(lambda xx, oo: zero(), x0, out, flush, sink32), flush=True)


def _cw__rscall(st, p, x, out):
    if p[2]:
        out.zero_()  # a memset node in the captured graph (red.add accumulates into it)
    if p[1] >= 100:  # pw29 wgmma router (own sm_90a extension); 16-B cp.async sources: never let it decline at serve time
        return _cw__rwext().rwrun(p[1], x if x.data_ptr() % 16 == 0 else x.clone(), st["rs_hi"], st["rs_lo"], out, st["rw_cnt"])
    return _cw__gvext().rsrun(p[1], x, st["rs_hi"], st["rs_lo"], out, st["rs_ws"], st["rs_cnt"])  # ws / cnt: rsk2 RED 2 only


def _cw__rsbake(st):
    dev = st["router_raw"].device
    st["rs_hi"], st["rs_lo"] = st["router_hl"][:256].contiguous(), st["router_hl"][256:].contiguous()
    st["rs_ws"] = torch.zeros((256 * 256,), dtype=torch.float32, device=dev)  # RED 2: [<= 256 tokens][256] fp32, zero between calls
    st["rs_cnt"] = torch.zeros((64,), dtype=torch.int32, device=dev)
    st["rw_cnt"] = torch.zeros((128 * 64 * 2,), dtype=torch.int32, device=dev)  # pw29h self-zeroing: monotonic, never reset
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    sink = torch.empty((), dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(4242)
    w = st["router_raw"]
    rexact = st["rs_hi"].float() + st["rs_lo"].float()
    n, K = w.shape
    rw = False
    # F1 baseline rule (pw29m): r6 timed before the heavy work (the rw build) and again after the variants; the lower wins
    r6pre = {}
    for m in (128, 256):
        xx = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
        oo = torch.empty((m, n), dtype=torch.float32, device=dev)
        r6pre[m] = _cw__time_us(lambda a, b: _cw__r6(a, "router", n, st), xx, oo, flush, sink)
    if time.time() - _cw__T0 < _cw_PREPARE_BUDGET_S - 60:  # pw29: build the wgmma router extension; a failure drops only its paths
        try:
            _cw__rwext()
            rw = True
        except Exception as error:
            print("PREP rw build failed: %s" % str(error).splitlines()[-1][:200], flush=True)
    else:
        print("PREP rw skipped-budget", flush=True)
    for m in (128, 256):
        x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
        out = torch.empty((m, n), dtype=torch.float32, device=dev)
        r6 = lambda xx, oo: _cw__r6(xx, "router", n, st)
        best = ("r6", None, _cw__time_us(r6, x, out, flush, sink))
        r6base0 = best[2]
        print("BAKE router m=%d r6 %.2f" % (m, best[2]), flush=True)
        for name, v, zf, ms in _cw_RSP:
            if m not in ms or (v >= 100 and not rw):
                continue
            if time.time() - _cw__T0 > _cw_PREPARE_BUDGET_S:
                print("BAKE router m=%d %s skipped-budget" % (m, name), flush=True)
                continue
            plan = (-7, v, zf, None, n, None, None)
            fn = lambda xx, oo, plan=plan: _cw__rscall(st, plan, xx, oo)
            try:
                if fn(x, out) != 0:
                    print("BAKE router m=%d %s ERROR launch" % (m, name), flush=True)
                    continue
                ok, msg = _cw__validate(fn, w, m, n, True, gen, rexact, {128: 121, 256: 250}[m])
                if not ok:
                    print("BAKE router m=%d %s INVALID %s" % (m, name, msg), flush=True)
                    continue
                us = _cw__time_us(fn, x, out, flush, sink)
            except Exception as error:
                print("BAKE router m=%d %s ERROR %s" % (m, name, str(error).splitlines()[-1][:160]), flush=True)
                continue
            print("BAKE router m=%d %s %.2f" % (m, name, us), flush=True)
            if us < best[2] * _cw_MARGIN:
                best = (name, plan, us)
        r6post = _cw__time_us(r6, x, out, flush, sink)
        r6base = min(r6pre[m], r6post, (best[2] if best[1] is None else r6base0))
        print("BAKE router m=%d r6 F1 pre %.2f post %.2f base %.2f" % (m, r6pre[m], r6post, r6base), flush=True)
        if best[1] is not None and not best[2] < r6base * _cw_MARGIN:
            best = ("r6", None, r6base)
        if m == 128:  # PROBE rszero: the cost of the zeroing memset node alone (on the critical path of the red variants)
            print("PROBE rszero router m=128 %.2f" % _cw__time_us(lambda xx, oo: oo.zero_(), x, out, flush, sink), flush=True)
        if best[1] is not None:
            st["sel"][("router", m)] = best[1]
        print("PICK router m=%d %s %.2f" % (m, best[0], best[2]), flush=True)
    # critic (pw23): the self-cleaning workspace/counters are shared by every RED-2 path; a declined or failed path
    # may have left them dirty, so restore the all-zero invariant before any picked path serves the judge.
    st["rs_ws"].zero_(); st["rs_cnt"].zero_(); torch.cuda.synchronize()


def _cw__gxladder(st):
    """PROBE gvlad: where r6's gv time goes as m grows (pw14). Each step is timed with the bake's _time_us."""
    ext = _cw__gvext()
    dev = st["qkv_gate_raw"].device
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    sink = torch.empty((), dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(4321)
    packs = dict(st.get("gvc12", {}))
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    for layer in ("pooler", "qkv_gate"):
        for m in (1, 8, 16, 32):
            if time.time() - _cw__T0 > _cw_PREPARE_BUDGET_S:
                print("PROBE gvlad %s m=%d skipped-budget" % (layer, m), flush=True)
                continue
            w = st[layer + "_raw"]
            n, K = w.shape
            x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            for ly, mt, geo, v, step in _cw_GLAD:
                if ly != layer or _cw_GVB[m] != mt:
                    continue
                try:
                    inst = _cw__gxinst(geo, v, m)
                    plan = _cw__gxplan(st, layer, inst, n, packs)
                    if plan is None:
                        print("PROBE gvlad %s m=%d %s declined" % (layer, m, step), flush=True)
                        continue
                    a = (plan[1], plan[5], x, out, plan[2], st["gvws"], st["gvcnt"], plan[3], plan[6])
                    if _cw__gvcall(st, plan, x, out) != 0:
                        print("PROBE gvlad %s m=%d %s launch-error" % (layer, m, step), flush=True)
                        continue
                    us = _cw__time_us(lambda xx, oo, plan=plan: _cw__gvcall(st, plan, xx, oo), x, out, flush, sink)
                    print("PROBE gvlad %s m=%d %s %.2f regs=%d ctas/sm=%.2f" % (layer, m, step, us, int(ext.gvregs(plan[0], *a)), int(ext.gvocc(plan[0], *a)) / sms), flush=True)
                except Exception as error:
                    print("PROBE gvlad %s m=%d %s ERROR %s" % (layer, m, step, str(error).splitlines()[-1][:120]), flush=True)
            us = _cw__time_us(lambda xx, oo: _cw__r6(xx, layer, n, st), x, out, flush, sink)
            p = st["gv"].get((layer, _cw__bk(m)))
            info = ""
            if p is not None and p[0] < 1000:
                a = (p[1], p[5], x, out, p[2], st["gvws"], st["gvcnt"], p[3], p[6])
                info = " %s regs=%d ctas/sm=%.2f" % (_cw__name(p[0]), int(ext.gvregs(p[0], *a)), int(ext.gvocc(p[0], *a)) / sms)
            print("PROBE gvlad %s m=%d L4 %.2f%s" % (layer, m, us, info or " v12"), flush=True)


def _cw_kernel_fn(data, state):
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    x = data["x"]
    if "cpu" in state:
        w = state["raw"][layer]
        return x.float() @ w[:n].float().t() if layer == "router" else x @ w[:n].t()
    rp = state.get("rq", {}).get((layer, x.shape[0]))  # rs128: m exactly 128 / 256, picked in the bake
    if rp is not None and rp["n"] == n:
        out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
        if _cw__rqcall(state, rp, x.contiguous(), out) == 0:
            return out
    p = state["sel"].get((layer, _cw__bk(x.shape[0])))
    if p is not None and p[4] == n:
        out = torch.empty((x.shape[0], n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        _cw__gvcall(state, p, x.contiguous(), out)
        return out
    return _cw__r6(x, layer, n, state)


def _cw__r6(x, layer, n, state):
    """r6-c12's kernel_fn, unchanged"""
    p = state["gv"].get((layer, _cw__bk(x.shape[0])))
    if p is not None and p[4] == n:
        out = torch.empty((x.shape[0], n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        _cw__gvcall(state, p, x.contiguous(), out)
        return out
    return _cw__v12(x, layer, n, state)


def _cw__v12(x, layer, n, state):
    m = x.shape[0]
    if _cw__cublas(layer, m):  # cuBLAS beats the skinny kernel here (judge v7: 0.45-0.9x); algorithm tuned in prepare()
        i = state["lt"].get((layer, m))
        if i is None:
            return x @ state[layer + "_raw"][:n].T
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _cw__ext().lt_mm(x.contiguous(), state[layer + "_raw"], state[layer + "_t"], out, n, i)
        return out
    if layer == "router" and m > 32:
        i = state["lt"].get(("router", m))
        if i is None:
            a = torch.mm(x, state["router_hl_t"], out_dtype=torch.float32)
        else:
            a = torch.empty((m, 2 * n), dtype=torch.float32, device=x.device)
            _cw__ext().lt_mm(x.contiguous(), state["router_hl"], state["router_hl_t"], a, 2 * n, i)
        return a[:, :n] + a[:, n:]
    A, A2 = state[layer]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    if layer == "router" and m <= 32 and _cw_RTR:
        _cw__ext().run3(A, A2, x.contiguous(), out, state["ws"], state["cnt"], n)
        return out
    (_cw__ext().run2 if _cw_V6 and m <= 32 else _cw__ext().run)(A, A2 if A2 is not None else state["none"], x.contiguous(), out, state["ws"], state["cnt"], n)
    return out


# ================================================================ RS128 (audits/m128-plan.md)
# swap-AB register-A split-K kernel for m = 128 / 256: CTA = 128 W rows x NT tokens x K/KS; two math warpgroups (W rows
# 0-63 / 64-127 of the block) decode the lossless 12-bit pack (pw10 _pack_nat + _c12 fragments, re-blocked to 128-row
# blocks: one 12,288 B cp.async.bulk per k64 stage) into wgmma A registers; x is the smem B operand (2D TMA, K-major
# SW128); producer warpgroup with a W lane (warp 8) and an x lane (warp 9) on split rings (W slot released at the LDS,
# x slot after the wait_group that covers its wgmmas); setmaxnreg 40 / 232; partials reduced across the KS CTAs of a row
# block by cp.reduce.async.bulk.tensor bf16 add into a zeroed out (memset node first); stmatrix.trans epilogue; no cluster.
# PRB rungs (no epilogue unless 0): 1 W only | 2 W + x (waits / arrives only) | 3 + LDS + decode into a sink |
# 4 + wgmma (full mainloop) | 5 bare W stream (producer self-paced, no consumer) | 6 bare W + x stream |
# 7 epilogue only (no mainloop: D = constant; memset + reduce-add cost) | 8 decode + wgmma on resident slot 0, no TMA
# and no barriers (SM-side rate) | 10 = 8 with constant A (no LDS / decode).
_cw_RQV = [  # (name, NT, ST, GS, PRB, WM, INS, FL): ST k64 slots (W 12 KB + x NT*128 B each), GS k64 stages per consumer
    # round, WM 0 wait_group 1 + lagged x release / 1 decode-next under the wgmma + wait_group 0, FL bit 0 L2 hints,
    # bit 1 in-kernel zeroing (no memset node)
    ("f12", 128, 8, 1, 5, 0, 0, 0),
    ("f12x", 128, 8, 1, 6, 0, 0, 0),
    ("s0", 128, 8, 1, 1, 0, 0, 0),
    ("s1", 128, 8, 1, 2, 0, 0, 0),
    ("s2", 128, 8, 1, 3, 0, 0, 0),
    ("s3", 128, 8, 1, 4, 0, 0, 0),
    ("s3g2", 128, 8, 2, 4, 0, 0, 0),
    ("s3m1", 128, 8, 1, 4, 1, 0, 0),
    ("s3m2", 128, 8, 1, 4, 2, 0, 0),
    ("s3m2s7", 128, 7, 1, 4, 2, 0, 0),
    ("s3s6", 128, 6, 1, 4, 0, 0, 0),
    ("s3s5", 128, 5, 1, 4, 0, 0, 0),
    ("s3s4", 128, 4, 1, 4, 0, 0, 0),
    ("s3s6h", 128, 6, 1, 4, 0, 0, 1),
    ("s3s5h", 128, 5, 1, 4, 0, 0, 1),
    ("s3s6g2", 128, 6, 2, 4, 0, 0, 0),
    ("s1s6", 128, 6, 1, 2, 0, 0, 0),
    ("s1s5", 128, 5, 1, 2, 0, 0, 0),
    ("s4s6z", 128, 6, 1, 0, 0, 0, 2),
    ("s4s5z", 128, 5, 1, 0, 0, 0, 2),
    ("s4s6hz", 128, 6, 1, 0, 0, 0, 3),
    ("s4s5hz", 128, 5, 1, 0, 0, 0, 3),
    ("s4s5hzi", 128, 5, 1, 0, 0, 1, 3),
    ("s4hz", 128, 8, 1, 0, 0, 0, 3),
    ("n256s5hz", 256, 5, 1, 0, 0, 0, 3),
    ("n256s4hz", 256, 4, 1, 0, 0, 0, 3),
    ("n256s5z", 256, 5, 1, 0, 0, 0, 2),
    ("s3s7", 128, 7, 1, 4, 0, 0, 0),
    ("s3h", 128, 8, 1, 4, 0, 0, 1),
    ("s3m2h", 128, 8, 1, 4, 2, 0, 1),
    ("s4m2z", 128, 8, 1, 0, 2, 0, 3),
    ("r8m2", 128, 8, 1, 8, 2, 0, 0),
    ("s3m2i", 128, 8, 1, 4, 2, 1, 0),
    ("s3g2m1", 128, 8, 2, 4, 1, 0, 0),
    ("s4", 128, 8, 1, 0, 0, 0, 1),
    ("s4m1", 128, 8, 1, 0, 1, 0, 1),
    ("s4z", 128, 8, 1, 0, 0, 0, 3),
    ("s4m1z", 128, 8, 1, 0, 1, 0, 3),
    ("s4g2m1z", 128, 8, 2, 0, 1, 0, 3),
    ("ep", 128, 8, 1, 7, 0, 0, 0),
    ("epst", 128, 8, 1, 7, 0, 0, 4),
    ("ep0", 128, 8, 1, 7, 0, 0, 8),
    ("s4st", 128, 8, 1, 0, 0, 0, 5),
    ("s4zi", 128, 8, 1, 0, 0, 1, 3),
    ("r8", 128, 8, 1, 8, 0, 0, 0),
    ("r8m1", 128, 8, 1, 8, 1, 0, 0),
    ("s3i", 128, 8, 1, 4, 0, 1, 0),
    ("s3m1i", 128, 8, 1, 4, 1, 1, 0),
    ("s4m1zi", 128, 8, 1, 0, 1, 1, 3),
    # rs32: NT 32 / 16 (m exactly 32 / 16) and HALF (FL bit 4: 64 W rows, one math warpgroup; bit 2 = plain store, KS 1)
    ("t32s5z", 32, 5, 1, 0, 0, 0, 2),
    ("t32s5hz", 32, 5, 1, 0, 0, 0, 3),
    ("t32s8z", 32, 8, 1, 0, 0, 0, 2),
    ("t32s8hz", 32, 8, 1, 0, 0, 0, 3),
    ("t32s12z", 32, 12, 1, 0, 0, 0, 2),
    ("t32s12hz", 32, 12, 1, 0, 0, 0, 3),
    ("t32g2s8z", 32, 8, 2, 0, 0, 0, 2),
    ("t32m2s8z", 32, 8, 1, 0, 2, 0, 2),
    ("t32s8zi", 32, 8, 1, 0, 0, 1, 2),
    ("h32s8", 32, 8, 1, 0, 0, 0, 20),
    ("h32s8z", 32, 8, 1, 0, 0, 0, 18),
    ("h32s12", 32, 12, 1, 0, 0, 0, 20),
    ("h32s12z", 32, 12, 1, 0, 0, 0, 18),
    ("t16s5z", 16, 5, 1, 0, 0, 0, 2),
    ("t16s5hz", 16, 5, 1, 0, 0, 0, 3),
    ("t16s8z", 16, 8, 1, 0, 0, 0, 2),
    ("t16s8hz", 16, 8, 1, 0, 0, 0, 3),
    ("t16s12z", 16, 12, 1, 0, 0, 0, 2),
    ("t16s12hz", 16, 12, 1, 0, 0, 0, 3),
    ("t16g2s8z", 16, 8, 2, 0, 0, 0, 2),
    ("t16m2s8z", 16, 8, 1, 0, 2, 0, 2),
    ("t16s8zi", 16, 8, 1, 0, 0, 1, 2),
    ("h16s8", 16, 8, 1, 0, 0, 0, 20),
    ("h16s8z", 16, 8, 1, 0, 0, 0, 18),
    ("h16s12", 16, 12, 1, 0, 0, 0, 20),
    ("h16s12z", 16, 12, 1, 0, 0, 0, 18),
    ("t32s3z", 32, 3, 1, 0, 0, 0, 2),
    ("t32s3hz", 32, 3, 1, 0, 0, 0, 3),
    ("t32s4z", 32, 4, 1, 0, 0, 0, 2),
    ("t32s4hz", 32, 4, 1, 0, 0, 0, 3),
    ("t32s5hzi", 32, 5, 1, 0, 0, 1, 3),
    ("t16s3z", 16, 3, 1, 0, 0, 0, 2),
    ("t16s3hz", 16, 3, 1, 0, 0, 0, 3),
    ("t16s4z", 16, 4, 1, 0, 0, 0, 2),
    ("t16s4hz", 16, 4, 1, 0, 0, 0, 3),
    ("t16s5hzi", 16, 5, 1, 0, 0, 1, 3),
    ("t32s5hze", 32, 5, 1, 0, 0, 0, 35),
    ("t32s5ze", 32, 5, 1, 0, 0, 0, 34),
    ("t32s6hze", 32, 6, 1, 0, 0, 0, 35),
    ("t32s6hz", 32, 6, 1, 0, 0, 0, 3),
    ("t32s5hzei", 32, 5, 1, 0, 0, 1, 35),
    ("t16s5hze", 16, 5, 1, 0, 0, 0, 35),
    ("t16s5ze", 16, 5, 1, 0, 0, 0, 34),
    ("t16s6hze", 16, 6, 1, 0, 0, 0, 35),
    ("t16s6hz", 16, 6, 1, 0, 0, 0, 3),
    ("t16s5hzei", 16, 5, 1, 0, 0, 1, 35),
    ("h128s8e", 128, 8, 1, 0, 0, 0, 52),
    ("h32s4e", 32, 4, 1, 0, 0, 0, 52),
    ("h32s5e", 32, 5, 1, 0, 0, 0, 52),
    ("s4s5hze", 128, 5, 1, 0, 0, 0, 35),
    ("h128s5", 128, 5, 1, 0, 0, 0, 20),
    ("h128s5z", 128, 5, 1, 0, 0, 0, 18),
    ("h128s8", 128, 8, 1, 0, 0, 0, 20),
    ("h128s8z", 128, 8, 1, 0, 0, 0, 18),
    ("s4s5zEH", 128, 5, 1, 0, 0, 0, 65538),
    ("s4s5hzEH", 128, 5, 1, 0, 0, 0, 65539),
]
_cw_RQI = {v[0]: i for i, v in enumerate(_cw_RQV)}
_cw_RQTOL = {1: 4e-3, 2: 5e-3, 3: 6e-3, 4: 6e-3, 5: 7e-3, 6: 7e-3, 7: 8e-3, 8: 8e-3, 9: 8e-3}  # judge 1e-2 (rows 5x)

_cw_RQCU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
  const uint8_t* W;                  // packed [NB][KC][8 tiles][1536]
  const uint32_t* esc;               // escape entries, [KS][NB][8][ecap] sentinel-terminated lists (+32 sentinels)
  int ecap;                          // entries per (ks, nb, warp) list slot: fixed stride, so no offset load
  __nv_bfloat16* out;                // [m][N] (in-kernel zeroing only; the reduce-adds go through the out tensor map)
  int* cnt;                          // [2][NB] zero / poll counters (FL bit 1), all zero between launches
  unsigned long long* prof;          // INS stamps [KS][NB][2 WG][16]
  uint32_t* sink;
  int m, N, K, KC, NB, walias, ncnt;
  uint32_t Tb;
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void rq_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tile(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
// r6 c12 decode (variant 1), pw10 pw_dec / pw_unit unchanged
__device__ __forceinline__ void rq_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  rq_dec(q0.x, q0.y, q2.x, Tb, A); rq_dec(q0.z, q0.w, q2.y, Tb, A + 4);
  rq_dec(q1.x, q1.y, q2.z, Tb, A + 8); rq_dec(q1.z, q1.w, q2.w, Tb, A + 12);
}
// escape fix (pw10 pw_fix3 entry format): entry = seq << 17 | lane << 12 | reg << 8 | half << 7 | xor7, seq = stage within
// the CTA's range. The warp's list is cached in registers, 32 entries per lane-spread window (entry i in lane i % 32), read
// by shfl: no dependent global load per hit (pw10 reloaded the next entry from L2 after every hit, ~600 clk per escape).
__device__ __forceinline__ void rq_fix(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
    nx = __shfl_sync(0xffffffffu, ec, ei & 31);
    nxs = nx >> 17;
  }
}
__device__ __forceinline__ unsigned long long rq_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {  // K-major SW128: LBO 1, SBO 1024 B, base offset 0
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {  // inline cvt: __float2bfloat16 serialises the RS pipeline (P4)
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
template <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <int NT> __device__ __forceinline__ void rq_wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);
@@WGMMA@@

template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL>
struct RqC {
  static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;  // FL bit 4 (rs32): HALF, 64 W rows per CTA
  static constexpr int SMEM = 1024 + ST * (XB + WB) + 24 * ST + 16;
};

// Ring: ST k64 slots, slot i = x tile (XB, 1024-aligned) in the x ring + 12 KB W chunk in the W ring. ONE full barrier
// per slot (count 2: the W lane and the x lane each arrive.expect_tx their own bytes; pw24h P4 lesson), a W empty barrier
// (released by every math warp right after its LDS: W is dead once in registers) and an x empty barrier (released after
// the wait_group that retires the slot's wgmmas). The W lane may refill a slot before the x lane: its next arrive on the
// slot's full barrier can only happen after the consumers saw the current phase complete (they LDS after the full wait),
// so phases never mix. Consumers run GS k64 stages per round: GS full waits, one wgmma.fence, 4*GS wgmma, one commit,
// one wait_group 1 (P4: k128 rounds amortise the per-round bookkeeping).
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL>
__global__ void __launch_bounds__(384, 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL>;
  constexpr int XB = C::XB, WB = C::WB, ND = C::ND;
  constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;  // ZI: in-kernel zeroing of out (no memset node)
  constexpr bool RES = PRB == 8 || PRB == 10;                           // resident: no TMA, no barriers
  constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;       // x streamed
  constexpr bool WON = PRB != 7 && !RES;                               // W streamed
  constexpr bool SELF = PRB == 5 || PRB == 6;                          // producers self-paced (no consumer)
  // rs32 HALF (FL bit 4): one math warpgroup, 64 W rows per CTA (= half h of the 128-row pack block: tiles 4h..4h+3, a
  // contiguous 6,144 B within each 12,288 B chunk); grid x = 2 NB; math WG1 exits at once; NW = math warps
  constexpr bool HALF = (FL & 16) != 0;
  static_assert(!(FL & 65536) || (NT == 128 && ST == 5 && GS == 1 && PRB == 0 && WM == 0 && INS == 0 && (FL == 65538 || FL == 65539)), "EH backport approved M128/ST5/selfzero full-output variants only");
  constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;
  // rs32 EARLY (FL bit 5): the W lane thread itself inits the barriers and issues the first min(ST, KCS) W chunks and x
  // tiles before the CTA-wide __syncthreads (consumers touch the barriers only after it); the lanes resume at stage ST
  constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + ST * XB, bars = wring + ST * WB;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;
  const int cb = nb * 128 + 64 * hh;  // first out column of this CTA
  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
  const unsigned long long gt0 = INS ? rq_gt() : 0;
  // escape-list window issued before the producers start the W flood (a load issued after it waits behind ~28 MB)
  const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;
  uint32_t ec = warp < NW ? __ldg(el + lane) : 0u;
  if (tid == (EARLY ? 256 : 0)) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(XON ? 2 : 1));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
    }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (EARLY) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0, px = 0;
      if (HINT) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      }
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, WB);  // two arrivals (count 2), as the W and x lanes would make
        rq_expect(full + 8 * s, XB);
        if (HINT) rq_bulkh(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s, pw);
        else rq_bulk(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s);
        if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);
        else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s);
      }
    }
  }
  if (tid == 320 && XON) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
  if (warp >= 8) {  // ---------------- producer warpgroup: W lane (warp 8), x lane (warp 9)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 8 && lane == 0 && WON) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < ST ? KCS : ST) : 0;  // EARLY: stages 0 .. ST-1 already issued (slot 0 of round 1 next)
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s++) {
        if (s >= ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, WB);
        if (HINT) rq_bulkh(wring + slot * WB, src + (size_t)s * 12288, WB, full + 8 * slot, pol);
        else rq_bulk(wring + slot * WB, src + (size_t)s * 12288, WB, full + 8 * slot);
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF && !XON) for (int s = (KCS > ST ? KCS - ST : 0); s < KCS; s++) rq_wait(full + 8 * (s % ST), (s / ST) & 1);
      if (INS) { p.prof[cta * 32 + 9] = tw; p.prof[cta * 32 + 15] = rq_gt(); }
    } else if (warp == 9 && lane == 0 && XON) {
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < ST ? KCS : ST) : 0;  // EARLY: stages 0 .. ST-1 already issued (slot 0 of round 1 next)
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s++) {
        if (s >= ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : xempty) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, XB);
        if (HINT) rq_tileh(xring + slot * XB, &tx, (s0 + s) * 64, 0, full + 8 * slot, pol);
        else rq_tile(xring + slot * XB, &tx, (s0 + s) * 64, 0, full + 8 * slot);
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF) for (int s = (KCS > ST ? KCS - ST : 0); s < KCS; s++) rq_wait(full + 8 * (s % ST), (s / ST) & 1);
      if (INS) p.prof[cta * 32 + 10] = tw;
    } else if (ZI && warp >= 10) {  // in-kernel zeroing: this CTA's 1/KS token slice of its row block's 128 out columns,
      // then a release increment of the block's counter; every reduce-add into the block first acquires counter == KS
      const int t = tid - 320, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // generic zero stores -> the TMA (async proxy) adds
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
        // wait (off the critical path, while the mainloop runs) until every CTA of the block zeroed its slice; publish it
        // to the epilogue through a shared flag. Bounded: a non-co-resident grid traps instead of hanging.
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22); it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
          if ((int)c >= KS) break;
          __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");  // not co-resident: fail loudly rather than reduce into unzeroed memory
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        // the last of the block's KS pollers resets both counters for the next launch (the kernel boundary orders it)
        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
      }
    }
    return;
  }
  // ---------------- math warpgroups: warp w of WG g decodes W rows 64g + 16w .. +15 of the block (= tile 4g + w = warp)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  if (SELF || (HALF && warp >= 4)) return;
  const int g = warp >> 2, w = warp & 3;
  int ei = 0;
  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = rq_desc(xring);
  float D[ND];  // never zero-filled: scale-d 0 on the CTA's first k16 (a generic write would serialise the pipe, C7515)
  uint32_t A0[GS][16], A1[GS][16];
#pragma unroll
  for (int j = 0; j < GS; j++)
#pragma unroll
    for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;
  uint4 Q[GS][3];
#pragma unroll
  for (int j = 0; j < GS; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);
  uint32_t sink = 0;
  unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;
#define RQ_T0() do { if (INS) tq = clock64(); } while (0)
#define RQ_T1(i) do { if (INS) { const unsigned long long t_ = clock64(); pc[i] += t_ - tq; tq = t_; } } while (0)
  if (INS) { tq0 = clock64(); tq = tq0; }
  const unsigned long long gtl0 = INS ? rq_gt() : 0;
  unsigned long long gtw0 = 0;
  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;  // full rounds, all rounds
  // round G = stages GS*G .. GS*G + GS - 1 (the last round may be partial)
  auto ldr = [&](int G) {  // full waits, LDS of this warp's 48 B per lane per stage, W slots released
#pragma unroll
    for (int j = 0; j < GS; j++) {
      const int s = GS * G + j;
      if (s < KCS) {
        const int slot = RES ? 0 : s % ST;
        if (!RES) rq_wait(full + 8 * slot, (s / ST) & 1);
        if (PRB != 1 && PRB != 2) {
          const uint32_t a = wl + slot * WB;
          Q[j][0] = rq_lds(a); Q[j][1] = rq_lds(a + 512); Q[j][2] = rq_lds(a + 1024);
        }
      }
    }
    RQ_T1(1);
    if (!RES) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j++) if (GS * G + j < KCS) rq_arrive(wempty + 8 * ((GS * G + j) % ST));
      }
    }
    RQ_T1(2);
  };
  auto xrel = [&](int G) {
    if (!RES) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j++) if (GS * G + j < KCS) rq_arrive(xempty + 8 * ((GS * G + j) % ST));
      }
    }
    RQ_T1(7);
  };
  auto dec = [&](int G, int ns, uint32_t (&A)[GS][16]) {
    if (INS) {  // force the LDS results in: time the data wait separately from the decode ALU work
      uint32_t t = 0;
#pragma unroll
      for (int j = 0; j < GS; j++) t ^= Q[j][0].x ^ Q[j][0].w ^ Q[j][1].x ^ Q[j][1].w ^ Q[j][2].x ^ Q[j][2].w;
      asm volatile("" : "+r"(t));
      sink += t & 1;
      RQ_T1(4);
    }
#pragma unroll
    for (int j = 0; j < GS; j++) {
      if (j < ns) {
        if (PRB == 10) {
#pragma unroll
          for (int i = 0; i < 16; i++) A[j][i] = Tb + i * lane;
        } else {
          rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
        }
      }
    }
    RQ_T1(3);
  };
  auto mma = [&](int G, auto NSC, uint32_t (&A)[GS][16]) {  // NSC: compile-time stage count of this round
    constexpr int NS = decltype(NSC)::value;
    rq_facc<ND>(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < NS; j++) {
      const int s = GS * G + j;
      const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : s % ST) * XB) >> 4);
#pragma unroll
      for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc<ND>(D);
    if (INS && G == 0) gtw0 = rq_gt();
    RQ_T1(5);
  };
  auto fa = [&](uint32_t (&A)[GS][16]) {
#pragma unroll
    for (int j = 0; j < GS; j++) rq_fa(A[j]);
  };
  if (PRB == 1 || PRB == 2 || PRB == 3) {
#pragma unroll 1
    for (int G = 0; G < NGT; G++) {
      ldr(G);
      if (PRB == 3) {
        dec(G, KCS - GS * G, A0);
#pragma unroll
        for (int j = 0; j < GS; j++)
#pragma unroll
          for (int i = 0; i < 16; i++) sink ^= A0[j][i];
      }
      if (PRB != 1) xrel(G);
    }
  } else if (PRB == 0 || PRB == 4 || RES) {
    // WM 0: dec(G) -> issue(G) -> LDS(G+1) -> wait_group 1 -> release x(G-1)  (decode on the wait->issue chain)
    // WM 1: issue(G) -> LDS(G+1) + dec(G+1) under wgmma(G) -> wait_group 0 -> release x(G) at once
    // WM 2: issue(G) -> LDS(G+1) + dec(G+1) -> wait_group 1 -> release x(G-1): the decode of the next round runs under
    //       the two queued groups; A triple-buffered (G-1 still in flight, G queued, G+1 being written)
    uint32_t A2[GS][16];
#pragma unroll
    for (int j = 0; j < GS; j++)
#pragma unroll
      for (int i = 0; i < 16; i++) A2[j][i] = 0u;
    auto round = [&](int G, auto NSC, uint32_t (&A)[GS][16], uint32_t (&An)[GS][16], uint32_t (&Ap)[GS][16]) {
      if (WM == 0) {
        dec(G, decltype(NSC)::value, A);
        mma(G, NSC, A);
        if (G + 1 < NGT) ldr(G + 1);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      } else if (WM == 1) {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fa(A);
        RQ_T1(6);
        xrel(G);
      } else {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      }
    };
    using FULLR = std::integral_constant<int, GS>;
    using ONER = std::integral_constant<int, 1>;
    ldr(0);
    if (WM != 0) dec(0, GS, A0);
    int G = 0;
    if (WM == 2) {  // buffer of round G = G % 3; host guarantees KCS >= GS
      round(0, FULLR{}, A0, A1, A2);
      G = 1;
#pragma unroll 1
      for (; G + 2 < NGF; G += 3) { round(G, FULLR{}, A1, A2, A0); round(G + 1, FULLR{}, A2, A0, A1); round(G + 2, FULLR{}, A0, A1, A2); }
      if (G < NGF) { round(G, FULLR{}, A1, A2, A0); G++; }
      if (G < NGF) { round(G, FULLR{}, A2, A0, A1); G++; }
      if (GS > 1 && NGT > NGF) {
        const int b = G % 3;
        if (b == 0) round(G, ONER{}, A0, A1, A2);
        else if (b == 1) round(G, ONER{}, A1, A2, A0);
        else round(G, ONER{}, A2, A0, A1);
        G++;
      }
    } else {
      round(0, FULLR{}, A0, A1, A1);
      G = 1;
#pragma unroll 1
      for (; G + 1 < NGF; G += 2) { round(G, FULLR{}, A1, A0, A0); round(G + 1, FULLR{}, A0, A1, A1); }
      if (G < NGF) { round(G, FULLR{}, A1, A0, A0); G++; }
      if (GS > 1 && NGT > NGF) {  // partial last round (KCS % GS stages; GS = 2: one stage), buffer parity by G
        if (G & 1) round(G, ONER{}, A1, A0, A0);
        else round(G, ONER{}, A0, A1, A1);
        G++;
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    rq_facc<ND>(D);
    fa(A0); fa(A1); fa(A2);
    if (WM != 1) xrel(NGT - 1);
  }
  if (INS) pc[0] = clock64() - tq0;
  const unsigned long long gtl1 = INS ? rq_gt() : 0;
  RQ_T0();
  if (PRB == 0 || PRB == 7) {  // ---------------- epilogue: stmatrix.trans -> SW128 slab [NT tok][64 n] -> TMA reduce-add
    if (PRB == 7) {
#pragma unroll
      for (int i = 0; i < ND; i++) D[i] = (float)((i + tid) & 7) * 0.125f;
    }
    if constexpr (FL & 65536) {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
    // rs128b FL bit 16 (EH): two token halves per warpgroup slab, the first half's reduce-add issued before the second
    // half's stmatrix (the TMA read of half 0 overlaps the stmatrix of half 1); the out map's box is NT / 2 tokens.
    // FL bit 17 (EP): the issuing thread polls the zero flag before its stmatrix instead of after the slab barrier.
    constexpr bool EH = (FL & 65536) != 0, EP = false;  // EH only: historical EP is deliberately unported
    const bool issuer = (w == 0 && lane == 0);
    auto zpoll = [&]() {
      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
    };
    if (EP && issuer) zpoll();
    auto stsm = [&](int pp) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    };
    auto issue = [&](int tok0, uint32_t src) {
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
    };
    if (EH) {
#pragma unroll
      for (int pp = 0; pp < NT / 32; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (issuer) {
        if (!EP) zpoll();
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
#pragma unroll
      for (int pp = NT / 32; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (INS) ce[2] = clock64() - ce0;
        issue(NT / 2, slab + (NT / 2) * 128);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    } else {
#pragma unroll
      for (int pp = 0; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (!EP) zpoll();
        if (INS) ce[2] = clock64() - ce0;
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    } else {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int pp = 0; pp < NT / 16; pp++) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
    if (INS) ce[1] = clock64() - ce0;
    if (w == 0 && lane == 0) {
      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      if (INS) ce[2] = clock64() - ce0;
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (INS) ce[3] = clock64() - ce0;
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if (INS) ce[4] = clock64() - ce0;
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    }
  } else {
    if (sink == 0x9e3779b9u || D[0] == 1.2345f) p.sink[0] = sink;
  }
  if (INS && w == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < 9; i++) p.prof[cta * 32 + 16 * g + i] = pc[i];
    if (g == 0) { p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0; }
  }
#undef RQ_T0
#undef RQ_T1
#endif
}

typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
// 2D bf16 map: dims {inner, outer}, box {64, box_outer}, 128B swizzle; out-of-range rows read as 0 and are not written
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  static RqEnc enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (RqEnc)fn;
  }
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL>;
  auto k = rq<NT, ST, GS, PRB, WM, INS, FL>;
  if (info) {
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }
    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;
  }
  if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;
  if constexpr (NT == 32 && (ST == 4 || ST == 5) && FL == 52) {
    if (p.m != 32 || p.N != 8192 || p.K != 1024 || p.KC != 16 || KS != 1 || p.walias != 0) return -45;
  }
  if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;
  RqTmap tx, to;
  int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
  if (r) return r;
  r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & 65536) ? NT / 2 : NT);
  if (r) return r;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3(384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor cnt, int64_t KS,
              int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {
  RqP p = {};
  if (!info) {
    if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
    if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;
    const int64_t nl = KS * W.size(0) * 8;
    if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;
    if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;
    p.ncnt = (int)cnt.numel();
    p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.ecap = (int)((esc.numel() - 32) / nl);
    p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
    p.prof = prof.numel() >= KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;
    p.sink = (uint32_t*)sink.data_ptr();
    p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
    p.walias = (int)walias; p.Tb = (uint32_t)(Tb & 0xffffffff);
  }
  switch (v) {
@@CASES@@
  }
  return -2;
}
"""


def _cw__rqwg(n):
    """rq_wgmma<n>: wgmma.mma_async m64n<n>k16 f32 += bf16 (A: 4 registers) x bf16 (B: smem descriptor), scale-d from a
    register (0 on the CTA's first k16: no accumulator zero-fill), scale-a = scale-b = 1, trans-b = 0"""
    nd = n // 2
    d = ", ".join("%%%d" % i for i in range(nd))
    a = ", ".join("%%%d" % (nd + i) for i in range(4))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
    return (("template <> __device__ __forceinline__ void rq_wgmma<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {\n"
             "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
             "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n\"\n"
             "    : %s\n    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc), \"r\"(scd));\n}\n")
            % (n, nd, nd + 5, n, d, a, nd + 4, outs))


def _cw__rqss(n):
    nd = n // 2
    d = ", ".join("%%%d" % i for i in range(nd))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
    return (("template <> __device__ __forceinline__ void rq_wgss<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {\n"
             "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
             "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n\"\n"
             "    : %s\n    : \"l\"(da), \"l\"(db), \"r\"(scd));\n}\n")
            % (n, nd, nd + 2, n, d, nd, nd + 1, outs))


def _cw__rqsrc(vs):
    cases = "\n".join("    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);" % (i, ", ".join(str(a) for a in v[1:8]))
                      for i, v in enumerate(vs))
    return _cw_RQCU.replace("@@WGMMA@@", _cw__rqwg(16) + _cw__rqwg(32) + _cw__rqwg(128) + _cw__rqwg(256) + _cw__rqss(128) + _cw__rqss(256)).replace("@@CASES@@", cases)


_cw_RQFLAGS = ["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr"]
_cw__rqmod = [None, None]
_cw__rqmod2 = [None, None]  # rs32: the m = 16 / 32 instances, a second extension built on its own thread


def _cw__rqext(vs=None, verbose=False, slot=None):
    vs = _cw_RQV if vs is None else vs
    src = _cw__rqsrc(vs)
    slot = _cw__rqmod if slot is None else slot
    if slot[0] is None or slot[1] != src:
        import os
        tag = ("rq128_%x" if slot is _cw__rqmod else "rq32_%x") % (hash(src) & 0xffffffff)
        flags = _cw_RQFLAGS + (["-Xptxas=-v"] if verbose else [])
        slot[0] = load_inline(tag + ("v" if verbose else ""), cpp_sources="int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);",
                                cuda_sources=src, functions=["rqrun"], extra_cuda_cflags=flags, verbose=verbose)
        slot[1] = src
    return slot[0]


def _cw__pack_nat(w):
    """pw10 _pack_nat: bf16 [N, K] -> A fragments [N/16, K/64, 4 steps, 32 lanes, 8] in natural k order (wgmma B = x
    in natural k): step q, lane g*4+t, value v = (kh, half, e) holds W[16T + 8*half + g][64c + 16q + 8*kh + 2t + e]"""
    N, K = w.shape
    W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)  # T, half, g, c, q, kh, t, e
    return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()


def _cw__rqpack(w):
    """12-bit pack re-blocked to 128-row blocks: [N/128][K/64][8 tiles][1536 B] (one 12,288 B bulk copy per stage),
    the decode table word, and the escape rows (tile, chunk, step, lane, value, xor); None if the pack is not exact"""
    N, K = w.shape
    c = _cw__c12(_cw__pack_nat(w), 1)
    if c is None or N % 128:
        return None
    data, tab, esc = c
    T, KC = data.shape[:2]
    lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
    return lay, tab, esc


def _cw__rqunpack(lay, tab, esc, N, K):
    """independent check of the re-blocking: unpack [NB][KC][8][1536] with _unc12 and undo _pack_nat -> bf16 [N, K]"""
    NB, KC = lay.shape[:2]
    data = lay.permute(0, 2, 1, 3).reshape(NB * 8, KC, 3, 32, 16)
    v = _cw__unc12(data, tab, esc, 1)  # [T, KC, 4, 32, 8] int32 bf16 bits
    W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)  # T, c, q, g, t, kh, half, e
    return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)  # int32 bf16 bits (compare with w.view(int16) & 0xffff)


def _cw__rqesc(esc6, NB, KC, KS, dev):
    """escape lists for grid (NB, KS): one fixed-stride slot of CAP entries per (ks, nb, warp) (CAP a multiple of 32,
    > the longest list, so every list ends in a sentinel), + 32 trailing sentinels; int32 [KS*NB*8*CAP + 32]"""
    G = KS * NB * 8
    if len(esc6):
        tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
        nb, wt = tile // 8, tile % 8
        s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
        ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
        u = ch - s0[ks]
        ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
        gw = (ks * NB + nb) * 8 + wt
        o = torch.argsort(gw * 65536 + u)
        gw, ent = gw[o], ent[o]
        rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
        cap = (int(torch.bincount(gw, minlength=G).max()) + 1 + 31) // 32 * 32
    else:
        cap = 32
    arr = torch.full((G * cap + 32,), 0xffffffff, dtype=torch.long, device=dev)
    if len(esc6):
        arr[gw * cap + rank] = ent
    arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
    return arr.contiguous(), torch.zeros(1, dtype=torch.int32, device=dev)


_cw_RQKS = {"pooler": 4, "unpooler": 2, "o": 2, "qkv_gate": 7}  # one-wave KS grid: N/128 x KS <= 132
# the extension the submission builds: the box's favoured instances plus the judge's pick (s4s5z: no L2 hints won on the
# H200 at all three m=128 shapes, job 846e25d9df09433f); <= 6 timed paths per layer
_cw_RQPROD = ["s4s5z", "s4s5hz", "s4hz", "n256s4hz", "n256s5hz", "n256s5z", "s4s5zEH", "s4s5hzEH"]
_cw_RQBAKE = {128: ["s4s5z", "s4s5hz", "s4hz", "s4s5zEH", "s4s5hzEH"], 256: ["n256s4hz", "n256s5hz", "n256s5z"]}
_cw_RQLAYERS = ("pooler", "qkv_gate", "unpooler", "o")
_cw_RQ = True
_cw__rqthr = []


def _cw__rqstart(prod=None, slot=None, thr=None, tag="rq"):
    """compile the RS128 extension in a background thread while r6's phase runs (CPU-only work; never fatal)"""
    import threading
    prod = _cw_RQPROD if prod is None else prod
    thr = _cw__rqthr if thr is None else thr

    def build():
        try:
            _cw__rqext([_cw_RQV[_cw_RQI[nm]] for nm in prod], slot=slot)
            thr.append("ok")
            thr.append(time.time() - _cw__T0)
        except Exception as error:
            thr.append("failed: %s" % (str(error).splitlines()[-1][:200] if str(error) else type(error).__name__))
    t = threading.Thread(target=build, daemon=True)
    t.start()
    print("PREP %s thread started at %.0fs" % (tag, time.time() - _cw__T0), flush=True)
    return t


def _cw__rqcall(st, p, x, out):
    return p.get("mod", _cw__rqmod[0]).rqrun(p["i"], p["lay"], x, out, p["esc"], p["cnt"], p["KS"], p["tab"], 0, st["rq_e"], st["rq_sink"], 0)


def _cw__rqval(fn, w, m, n, gen, tol):
    """one-hot x8 rows bit-exact against W over every K column (the split-K bf16 reduce-add must keep them exact),
    random rows within the KS-dependent tolerance (judge: 1e-2, rows 5x)"""
    K = w.shape[1]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
    exact = w[:n].t()
    if K not in _cw__EYE:
        _cw__EYE[K] = torch.eye(K, dtype=torch.bfloat16, device=w.device) * 8.0
    eye = _cw__EYE[K]
    for start in range(0, K, m):
        x = eye[start:start + m]
        if x.shape[0] < m:
            x = torch.cat((x, torch.zeros((m - x.shape[0], K), dtype=x.dtype, device=x.device)))
        if fn(x.contiguous(), out) != 0:
            return False, "launch error"
        got = out[: min(m, K - start)]
        want = exact[start:start + got.shape[0]] * 8.0
        if not torch.isfinite(got).all() or not torch.equal(got.float(), want.float()):
            return False, "one-hot mismatch at column %d" % start
    for dist in (1.0, 30.0):
        x = torch.randn((m, K), generator=gen, device=w.device)
        if dist != 1.0:
            x[:, torch.randperm(K, generator=gen, device=w.device)[: K // 100]] *= dist  # the task's 'outliers'
        x = x.to(torch.bfloat16)
        o = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
        fn(x, o)
        ref = x.double() @ w[:n].double().t()
        err = float((o.double() - ref).norm() / ref.norm())
        row = float(((o.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
        if not (err <= tol and row <= 5 * tol and torch.isfinite(o).all()):
            return False, "random rel L2 %.2e row %.2e > %.0e" % (err, row, tol)
    return True, "ok %.1e" % err


def _cw__rqbake(st, thr):
    """RS128 bake: per (layer, m in 128 / 256) time r6's own path and each RS128 variant (graph replays from a cold L2,
    the judge's method), pick a variant only if it validates and beats r6 by MARGIN; kernel_fn serves picks at m exactly"""
    st["rq"] = {}
    if time.time() - _cw__T0 > _cw_PREPARE_BUDGET_S - 45:
        print("BAKE rq skipped-budget %.0fs" % (time.time() - _cw__T0), flush=True)
        return
    thr.join(timeout=max(1.0, _cw_PREPARE_BUDGET_S - 45 - (time.time() - _cw__T0)))
    if not _cw__rqthr or _cw__rqthr[0] != "ok" or _cw__rqmod[0] is None:
        print("BAKE rq build %s" % (_cw__rqthr[0] if _cw__rqthr else "not finished"), flush=True)
        return
    print("PREP rq thread ready at %.0fs (bake starts at %.0fs)" % (_cw__rqthr[1], time.time() - _cw__T0), flush=True)
    names = [v[0] for v in [_cw_RQV[_cw_RQI[nm]] for nm in _cw_RQPROD]]
    dev = st["pooler_raw"].device
    st["rq_e"] = torch.empty(0, dtype=torch.int64, device=dev)
    st["rq_sink"] = torch.zeros(4, dtype=torch.int32, device=dev)
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    sink = torch.empty((), dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(12828)
    for layer in _cw_RQLAYERS:
        if time.time() - _cw__T0 > _cw_PREPARE_BUDGET_S - 30:
            print("BAKE rq %s skipped-budget" % layer, flush=True)
            continue
        w = st[layer + "_raw"]
        n, K = w.shape
        xs, r6a = {}, {}
        for m in (128, 256):  # r6 timed before the pack (critic F1: the first r6 timing after the pack read ~4 us high)
            xs[m] = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
            o6 = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            r6a[m] = _cw__time_us(lambda xx, oo: _cw__r6(xx, layer, n, st), xs[m], o6, flush, sink)
        pk = _cw__rqpack(w)
        if pk is None or not torch.equal(_cw__rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff):
            print("BAKE rq %s pack not exact" % layer, flush=True)
            continue
        lay, tab, esc6 = pk
        st.setdefault("rq_pk", {})[layer] = pk  # rs32: the small-m phase (after gx) reuses the pack
        KS = _cw_RQKS[layer]
        esc, _ = _cw__rqesc(esc6, lay.shape[0], lay.shape[1], KS, dev)
        cnt = torch.zeros(2 * lay.shape[0], dtype=torch.int32, device=dev)
        # discarded warm-up: the first path timed after the pack reads ~3 us high (box: r6 31.3 vs 27.4, and an rq path
        # 27.8 vs its 24-25), which would bias whichever path is timed first
        _cw__time_us(lambda xx, oo: _cw__r6(xx, layer, n, st), xs[128], torch.empty((128, n), dtype=torch.bfloat16, device=dev), flush, sink, it=7)
        keep = False
        for m in (128, 256):
            x = xs[m]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            cands = []
            for nm in _cw_RQBAKE[m]:
                if time.time() - _cw__T0 > _cw_PREPARE_BUDGET_S - 30:
                    print("BAKE %s m=%d rq:%s skipped-budget %.0fs" % (layer, m, nm, time.time() - _cw__T0), flush=True)
                    continue
                p = {"i": names.index(nm), "lay": lay, "esc": esc, "cnt": cnt, "KS": KS, "tab": tab, "n": n}
                fn = lambda xx, oo, p=p: _cw__rqcall(st, p, xx, oo)
                try:
                    r = fn(x, out)
                    torch.cuda.synchronize()
                    if r != 0:
                        print("BAKE %s m=%d rq:%s ERROR launch %d" % (layer, m, nm, r), flush=True)
                        continue
                    ok, msg = _cw__rqval(fn, w, m, n, gen, _cw_RQTOL[KS])
                    torch.cuda.synchronize()
                    if int(cnt.abs().sum()):  # the zero handshake must leave its counters at 0 after every launch
                        cnt.zero_()
                        ok, msg = False, "counters not reset"
                    if not ok:
                        print("BAKE %s m=%d rq:%s INVALID %s" % (layer, m, nm, msg), flush=True)
                        continue
                    us = _cw__time_us(fn, x, out, flush, sink)
                except Exception as error:
                    print("BAKE %s m=%d rq:%s ERROR %s" % (layer, m, nm, str(error).splitlines()[-1][:160]), flush=True)
                    continue
                print("BAKE %s m=%d rq:%s %.2f (%s) at %.0fs" % (layer, m, nm, us, msg, time.time() - _cw__T0), flush=True)
                cands.append((us, nm, p))
            r6b = _cw__time_us(lambda xx, oo: _cw__r6(xx, layer, n, st), x, out, flush, sink)  # r6 re-timed after the variants
            best = ("r6", None, min(r6a[m], r6b))
            print("BAKE %s m=%d r6 %.2f (before pack %.2f, after variants %.2f) at %.0fs" % (layer, m, best[2], r6a[m], r6b, time.time() - _cw__T0), flush=True)
            for us, nm, p in sorted(cands, key=lambda c: c[0]):
                if us < best[2] * _cw_MARGIN:
                    best = ("rq:" + nm, p, us)
                break
            if best[1] is not None:
                st["rq"][(layer, m)] = best[1]
                keep = True
            print("PICK %s m=%d %s %.2f" % (layer, m, best[0], best[2]), flush=True)
        if not keep:
            del lay, esc, cnt
    torch.cuda.synchronize()


# ---------------------------------------------------------------- rs32: rq at m exactly 32 / 16 (NT = m)
# <= 4 timed paths per (layer, m): (variant, KS). Baked after gx against the incumbent kernel_fn would serve without rq
# (st["sel"] if gx picked the shape, else r6's gv / cuBLAS choice); F1 baseline rule: one discarded warm-up timing, the
# incumbent timed before and after the variants, the lower kept, both printed.
_cw_RQS = True
_cw_RQSBAKE = {  # box lab t1-t3: ST 5-6 best at both NT (3/4 and 8/12 slower); hints (h) and EARLY (e) -0.2..-0.3; qkv KS 6
    # (108 CTAs) -0.1..-0.3 vs KS 7; o: HALF (64 rows, KS 1, EARLY) only helps at m = 128 (h128s8e 8.54 vs cuBLAS 8.90)
    ("qkv_gate", 32): [("t32s5hze", 6), ("t32s5hze", 7), ("t32s5hz", 6), ("t32s6hze", 6)],
    ("qkv_gate", 16): [("t16s5hze", 6), ("t16s5ze", 6), ("t16s5hze", 7), ("t16s5ze", 7)],
    ("o", 32): [("t32s5hze", 2), ("t32s6hze", 2), ("t32s5ze", 2), ("h32s4e", 1), ("h32s5e", 1)],
    ("o", 16): [("t16s5hze", 2), ("t16s6hze", 2), ("t16s5ze", 2)],
    ("o", 128): [("h128s8e", 1), ("h128s5", 1)],
    ("pooler", 32): [("t32s5hze", 4), ("t32s6hze", 4), ("t32s5hz", 4)],
    ("pooler", 16): [("t16s5hze", 4), ("t16s6hze", 4), ("t16s5hz", 4)],
    ("unpooler", 32): [("t32s5hze", 2), ("t32s6hze", 2), ("t32s6hz", 2)],
    ("unpooler", 16): [("t16s5hze", 2), ("t16s6hze", 2), ("t16s5hz", 2)],
}
_cw_RQPROD2 = list(dict.fromkeys(nm for ps in _cw_RQSBAKE.values() for nm, _ in ps))
_cw__rqthr2 = []


def _cw__rqsbake(st, thr):
    if time.time() - _cw__T0 > _cw_PREPARE_BUDGET_S - 30:
        print("BAKE rq32 skipped-budget %.0fs" % (time.time() - _cw__T0), flush=True)
        return
    thr.join(timeout=max(1.0, _cw_PREPARE_BUDGET_S - 30 - (time.time() - _cw__T0)))
    if not _cw__rqthr2 or _cw__rqthr2[0] != "ok" or _cw__rqmod2[0] is None:
        print("BAKE rq32 build %s" % (_cw__rqthr2[0] if _cw__rqthr2 else "not finished"), flush=True)
        return
    print("PREP rq32 thread ready at %.0fs" % _cw__rqthr2[1], flush=True)
    names = _cw_RQPROD2
    dev = st["pooler_raw"].device
    st.setdefault("rq_e", torch.empty(0, dtype=torch.int64, device=dev))
    st.setdefault("rq_sink", torch.zeros(4, dtype=torch.int32, device=dev))
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    sink = torch.empty((), dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(3216)
    print("PREP rq32 bake starts at %.0fs" % (time.time() - _cw__T0), flush=True)
    for layer in _cw_RQLAYERS:
        if time.time() - _cw__T0 > _cw_PREPARE_BUDGET_S - 30:
            print("BAKE rq32 %s skipped-budget" % layer, flush=True)
            continue
        w = st[layer + "_raw"]
        n, K = w.shape
        pk = st.get("rq_pk", {}).get(layer)
        if pk is None:
            pk = _cw__rqpack(w)
            if pk is None or not torch.equal(_cw__rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff):
                print("BAKE rq32 %s pack not exact" % layer, flush=True)
                continue
        lay, tab, esc6 = pk
        escs = {}
        cnt = torch.zeros(4 * lay.shape[0], dtype=torch.int32, device=dev)
        for m in (32, 16, 128):
            ps = _cw_RQSBAKE.get((layer, m), [])
            if not ps:
                continue
            x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            sp = st["sel"].get((layer, _cw__bk(m)))
            rp0 = st["rq"].get((layer, m))  # m = 128: an rq pick of the m=128 phase is the incumbent
            if rp0 is not None:
                inc, iname = (lambda xx, oo, rp0=rp0: _cw__rqcall(st, rp0, xx, oo)), "rq128"
            elif sp is not None and sp[4] == n:
                inc, iname = (lambda xx, oo, sp=sp: _cw__gvcall(st, sp, xx, oo)), "sel"
            else:
                inc, iname = (lambda xx, oo: _cw__r6(xx, layer, n, st)), "r6"
            _cw__time_us(inc, x, out, flush, sink, it=5)  # discarded warm-up
            ia = _cw__time_us(inc, x, out, flush, sink)
            cands = []
            for nm, KS in ps[:(5 if layer == "o" and m == 32 else 4)]:
                if time.time() - _cw__T0 > _cw_PREPARE_BUDGET_S - 30:
                    print("BAKE %s m=%d rq:%s skipped-budget %.0fs" % (layer, m, nm, time.time() - _cw__T0), flush=True)
                    continue
                if KS not in escs:
                    escs[KS] = _cw__rqesc(esc6, lay.shape[0], lay.shape[1], KS, dev)[0]
                p = {"i": names.index(nm), "lay": lay, "esc": escs[KS], "cnt": cnt, "KS": KS, "tab": tab, "n": n, "mod": _cw__rqmod2[0]}
                fn = lambda xx, oo, p=p: _cw__rqcall(st, p, xx, oo)
                tag = "%s-k%d" % (nm, KS)
                try:
                    r = fn(x, out)
                    torch.cuda.synchronize()
                    if r != 0:
                        print("BAKE %s m=%d rq:%s ERROR launch %d" % (layer, m, tag, r), flush=True)
                        continue
                    ok, msg = _cw__rqval(fn, w, m, n, gen, _cw_RQTOL[KS])
                    torch.cuda.synchronize()
                    if int(cnt.abs().sum()):
                        cnt.zero_()
                        ok, msg = False, "counters not reset"
                    if not ok:
                        print("BAKE %s m=%d rq:%s INVALID %s" % (layer, m, tag, msg), flush=True)
                        continue
                    us = _cw__time_us(fn, x, out, flush, sink)
                except Exception as error:
                    print("BAKE %s m=%d rq:%s ERROR %s" % (layer, m, tag, str(error).splitlines()[-1][:160]), flush=True)
                    continue
                print("BAKE %s m=%d rq:%s %.2f (%s) at %.0fs" % (layer, m, tag, us, msg, time.time() - _cw__T0), flush=True)
                cands.append((us, tag, p))
            ib = _cw__time_us(inc, x, out, flush, sink)
            best = (iname, None, min(ia, ib))
            print("BAKE %s m=%d %s %.2f (before variants %.2f, after variants %.2f) at %.0fs" % (layer, m, iname, best[2], ia, ib, time.time() - _cw__T0), flush=True)
            for us, tag, p in sorted(cands, key=lambda c: c[0]):
                if us < best[2] * _cw_MARGIN:
                    best = ("rq:" + tag, p, us)
                break
            if best[1] is not None:
                st["rq"][(layer, m)] = best[1]
            print("PICK %s m=%d %s %.2f" % (layer, m, best[0], best[2]), flush=True)
# ---- end lib/proj_cw.py ----
# ---- begin lib/proj_cw_rq.py (bundled from okc/lib) ----
# lib/proj_cw_rq.py (lane proj, Oct 27): fixed per-shape picks of chenwainuo's narrow WGMMA kernel `rq` (lib/proj_cw.py,
# Apache-2.0, release gv-predxor-v2-501d901db8ee): 12-bit register-A weights (exact pack, escapes XOR-patched in the A
# register), TMA activations, one-wave split-K grid (N/128 x KS CTAs, 1 CTA/SM) whose partials meet by TMA bf16
# reduce-add into an output the kernel zeroes itself.
# REQUIRES CO-RESIDENCY: the in-kernel zeroing is a per-column-block handshake (spin on a global counter until all KS
# CTAs of the block zeroed their slice; bounded, traps instead of hanging). Never overlap it with a kernel that can hold
# SMs for long (side stream / PDL) without a co-residency soak.
# Our code only: no timing bake. The picks are what its bake chose in our H200 container and what won paired vs our
# kernels (muse_bf16_proj/lab/prof/cw/). Needs: # @include lib/proj_cw.py
import threading as _cwr_threading
import binascii as _cwr_crc

# key "layer:m" -> (rq variant name, KS)
CWRQ_PICKS = {"qkv_gate:32": ("t32s5hze", 6), "pooler:32": ("t32s6hze", 4), "unpooler:32": ("t32s6hze", 2),
              "qkv_gate:128": ("s4s5hz", 7), "pooler:128": ("s4s5hz", 4)}
_cwr_mod = [None]


def _cwr_variants(picks):
    return list(dict.fromkeys(nm for nm, _ in picks.values()))


def cwrq_build(picks=None):
    """compile (or load) the extension holding exactly the picked rq instances; name = crc32 of its source"""
    picks = CWRQ_PICKS if picks is None else picks
    vs = [_cw_RQV[_cw_RQI[nm]] for nm in _cwr_variants(picks)]
    src = _cw__rqsrc(vs)
    if _cwr_mod[0] is None:
        _cwr_mod[0] = load_inline("cwrq_%08x" % _cwr_crc.crc32(src.encode()),
                                      cpp_sources="int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);",
                                      cuda_sources=src, functions=["rqrun"], extra_cuda_cflags=_cw_RQFLAGS)
    return _cwr_mod[0]


def cwrq_start(picks=None):
    """start the build on a thread (ninja runs out of process; the GIL is free); join with cwrq_prepare"""
    t = _cwr_threading.Thread(target=lambda: cwrq_build(picks), daemon=True)
    t.start()
    return t


def cwrq_prepare(weights, picks=None, thread=None):
    """packs (exact or the shape is skipped), escape lists per KS, counters. Returns state or None."""
    picks = CWRQ_PICKS if picks is None else picks
    if thread is not None:
        thread.join()
    try:
        mod = cwrq_build(picks)
    except Exception as e:  # noqa: BLE001  (shapes fall back to our kernels)
        print(f"proj_cw_rq build failed: {type(e).__name__}: {str(e)[-300:]}")
        return None
    names = _cwr_variants(picks)
    st = {"mod": mod, "shapes": {}}
    packs = {}
    for key, (nm, KS) in picks.items():
        layer = key.split(":")[0]
        w = weights[layer].contiguous()
        n, K = w.shape
        if layer not in packs:
            pk = _cw__rqpack(w)
            if pk is not None and not torch.equal(_cw__rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff):
                pk = None
            packs[layer] = pk
        pk = packs[layer]
        if pk is None:
            continue
        lay, tab, esc6 = pk
        esc, _ = _cw__rqesc(esc6, lay.shape[0], lay.shape[1], KS, w.device)
        st["shapes"][key] = {"i": names.index(nm), "lay": lay, "tab": tab, "esc": esc, "KS": KS, "n": n,
                             "m": int(key.split(":")[1]),
                             "cnt": torch.zeros(4 * lay.shape[0], dtype=torch.int32, device=w.device)}
    st["e"] = torch.empty(0, dtype=torch.int64, device=weights["pooler"].device)
    st["sink"] = torch.zeros(4, dtype=torch.int32, device=weights["pooler"].device)
    torch.cuda.synchronize()
    return st


def cwrq_linear(x, layer, n, st):
    """out [m, n] bf16, or None (caller falls back) when this (layer, m) is not picked or the launch refuses"""
    if st is None:
        return None
    p = st["shapes"].get(f"{layer}:{x.shape[0]}")
    if p is None or p["n"] != n or x.dtype != torch.bfloat16:
        return None
    x = x.contiguous()
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    r = st["mod"].rqrun(p["i"], p["lay"], x, out, p["esc"], p["cnt"], p["KS"], p["tab"], 0, st["e"], st["sink"], 0)
    return out if r == 0 else None
# ---- end lib/proj_cw_rq.py ----
CWRQ_PICKS.update({'unpooler:128': ('s4s5hze', 2)})  # projw agent b (Oct 28): rq geometry sweep, lab/prof/w1028_b_*.txt
# ---- begin lib/proj_cw_gv.py (bundled from okc/lib) ----
# lib/proj_cw_gv.py (lane proj, Oct 27): fixed per-shape picks of chenwainuo's register-direct GEMV `gv` and fp32 router
# GEMV `rr` (lib/proj_cw.py, Apache-2.0, release gv-predxor-v2-501d901db8ee). gv: 12-bit c12 pack (exact or skipped),
# escapes restored by XOR in the A register from per-warp lists; rr: the fp32 router weights read directly (no hi/lo).
# Our code only: no timing bake; the picks are its bake's choices in our H200 container that won paired vs our kernels
# (muse_bf16_proj/lab/prof/cw/). The extension holds only the picked gv instances. Needs: # @include lib/proj_cw.py
import threading as _cwg_threading
import binascii as _cwg_crc

# key "layer:m" -> ("gv", GVI tuple (fmt, mt, st, wr, wk, ku, s, rt, xs, v)) or ("rr", rr instance)
# o m1/m8 on gv (1, 1, 2, 1, 8, 2, 1, 1, 0, 1) lost to our rd2 picks paired (prof/cw/pair_v31_v33_v34.txt): not picked.
CWGV_PICKS = {"router:1": ("rr", 6)}
_cwg_mod = [None]


def _cwg_insts(picks):
    return list(dict.fromkeys(v for k, v in picks.values() if k == "gv"))


def cwgv_build(picks=None):
    picks = CWGV_PICKS if picks is None else picks
    insts = _cwg_insts(picks)
    if insts:
        cases = "\n".join("    case %d: return gvl<%s>(p, st, occ);" % (i, ",".join(map(str, c))) for i, c in enumerate(insts))
        src, fns = _cw_GVCU.replace("@@CASES@@", cases), ["gvrun", "rrrun"]
    else:  # rr only: verbatim slices of GVCU (headers + struct G + gnc, the rr template, rrrun); ~5x less to compile
        g = _cw_GVCU
        src = (g[:g.index("template <int XP> __device__")] + g[g.index("template <int M, int R, int NT = 512>"):g.index("// ---------------------------------------------------------------- pw22")]
               + g[g.index("int64_t rrrun("):g.index("static int64_t gvgo(")])
        fns = ["rrrun"]
    decl = {"gvrun": "int64_t gvrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t);",
            "rrrun": "int64_t rrrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor);"}
    if _cwg_mod[0] is None:
        _cwg_mod[0] = load_inline("cwgv_%08x" % _cwg_crc.crc32(src.encode()), cpp_sources=" ".join(decl[f] for f in fns),
                                  cuda_sources=src, functions=fns, extra_cuda_cflags=["-O3", "-lineinfo"])
    return _cwg_mod[0]


def cwgv_start(picks=None):
    t = _cwg_threading.Thread(target=lambda: cwgv_build(picks), daemon=True)
    t.start()
    return t


def cwgv_prepare(weights, picks=None, thread=None):
    picks = CWGV_PICKS if picks is None else picks
    if thread is not None:
        thread.join()
    try:
        mod = cwgv_build(picks)
    except Exception as e:  # noqa: BLE001  (shapes fall back to our kernels)
        print(f"proj_cw_gv build failed: {type(e).__name__}: {str(e)[-300:]}")
        return None
    dev = weights["o"].device
    insts = _cwg_insts(picks)
    st = {"mod": mod, "shapes": {}, "ws": torch.zeros((1 << 24,), dtype=torch.float32, device=dev),
          "cnt": torch.zeros((1 << 16,), dtype=torch.int32, device=dev)}
    c12 = {}
    for key, (kind, v) in picks.items():
        layer = key.split(":")[0]
        w = weights[layer].contiguous()
        n = w.shape[0]
        if kind == "rr":
            if w.dtype == torch.float32 and w.shape[1] == 8192:
                st["shapes"][key] = {"kind": "rr", "i": v, "w": w, "n": n}
            continue
        if layer not in c12:
            c12[layer] = _cw__c12(_cw__pack(w), 1)
        c = c12[layer]
        if c is None:
            continue
        data, tab, esc6 = c
        esc = torch.cat((esc6, torch.zeros_like(esc6[:, :1])), 1)
        e = _cw__gvesc(esc, n // 16, v[3:9])
        if e is None:
            continue
        st["shapes"][key] = {"kind": "gv", "i": insts.index(v), "data": data, "esc": e, "tab": tab, "n": n,
                             "mmax": 8 * v[1]}
    torch.cuda.synchronize()
    return st


def cwgv_linear(x, layer, n, st):
    if st is None:
        return None
    p = st["shapes"].get(f"{layer}:{x.shape[0]}")
    if p is None or p["n"] != n or x.dtype != torch.bfloat16:
        return None
    x = x.contiguous()
    if p["kind"] == "rr":
        out = torch.empty((x.shape[0], n), dtype=torch.float32, device=x.device)
        r = st["mod"].rrrun(p["i"], p["w"], x, out)
    else:
        if x.shape[0] > p["mmax"]:
            return None
        out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
        r = st["mod"].gvrun(p["i"], p["data"], p["data"], x, out, p["esc"], st["ws"], st["cnt"], p["tab"], p["tab"])
    return out if r == 0 else None
# ---- end lib/proj_cw_gv.py ----
# ---- begin lib/proj_m128.py (bundled from okc/lib) ----
# lib/proj_m128.py (winners lane projw, agent e, Oct 28): the m=128 projections on chenwainuo's narrow WGMMA kernel `rq`
# (lib/proj_cw.py, Apache-2.0) with a cheaper escape fix-up. Opt-in: nothing here runs unless a submission calls it.
# Profile (muse_bf16_proj/lab/prof/w1028_e_prof3.txt): on the judge's weights ~2% of (warp, k64 stage) pairs carry an
# escape (a weight outside the 12-bit window); each one sent its warp through a lane-divergent 16-way select chain + a
# dependent shfl loop on the decode -> wgmma path, and the whole warpgroup waited. With the escape list emptied (wrong
# output, oracle) pooler m128 ran 1.2-1.5 us faster, qkv 0.9-1.3, unpooler 0.5-0.9. FIX2 (template FL bit 256): the
# same entries, applied divergence-free: every lane computes its XOR mask (0 unless it is the entry's lane) and a
# warp-uniform switch on the register index applies it. Bitwise-identical outputs to rq (same XOR, same register).
# REQUIRES CO-RESIDENCY (inherited from rq: per-block zeroing handshake, bounded spin then trap).
# Serving-transferable: exact (same bf16 split-K reduce as rq), graph-capturable, no input assumptions.
# Needs: # @include lib/proj_cw.py
import threading as _m128_threading
import binascii as _m128_crc

# key "layer:m" -> ((NT, ST, GS, PRB, WM, INS, FL), KS); FL 35 = HINT | ZI | EARLY, + 256 = FIX2
M128_PICKS = {"pooler:128": ((128, 5, 1, 0, 0, 0, 35 | 256), 4), "qkv_gate:128": ((128, 5, 1, 0, 0, 0, 35 | 256), 7),
              "unpooler:128": ((128, 5, 1, 0, 0, 0, 35 | 256), 2)}
M128_PICKS_E2 = {"pooler:128": ((128, 5, 1, 0, 0, 0, 35 | 256 | 16384), 4), "qkv_gate:128": ((128, 5, 1, 0, 0, 0, 35 | 256), 7),
                 "unpooler:128": ((128, 5, 1, 0, 0, 0, 35 | 256 | 16384), 2)}  # + REDG2 at pooler / unpooler
# projw3 (Oct 29): + FIX7 everywhere, + REDG2 at qkv m128, unpooler m32 moves from rq to here (KS2, ST6)
M128_PICKS_W3 = {"pooler:128": ((128, 5, 1, 0, 0, 0, 35 | 16384 | 262144), 4), "qkv_gate:128": ((128, 5, 1, 0, 0, 0, 35 | 16384 | 262144), 7),
                 "unpooler:128": ((128, 5, 1, 0, 0, 0, 35 | 16384 | 262144), 2),
                 "qkv_gate:32": ((32, 6, 1, 0, 0, 0, 35 | 16384 | 262144), 6), "pooler:32": ((32, 6, 1, 0, 0, 0, 35 | 16384 | 262144), 4),
                 "unpooler:32": ((32, 6, 1, 0, 0, 0, 35 | 16384 | 262144), 2)}
# projw3 round 4 (Oct 29): FIX8 (FL bit 1 << 27) = chenwainuo's per-thread staged escape cursor in place of FIX7
M128_FIX8 = 1 << 27
_m128_mod = [None]

_M128_FIX2 = r"""
// lib/proj_m128 FIX2 (FL bit 256): divergence-free escape fix-up (see the file header)
__device__ __forceinline__ void rq_fix2(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
    const uint32_t xm = (lane == (int)((nx >> 12) & 31)) ? xr : 0u;
    switch ((nx >> 8) & 15) {
      case 0: A[0] ^= xm; break; case 1: A[1] ^= xm; break; case 2: A[2] ^= xm; break; case 3: A[3] ^= xm; break;
      case 4: A[4] ^= xm; break; case 5: A[5] ^= xm; break; case 6: A[6] ^= xm; break; case 7: A[7] ^= xm; break;
      case 8: A[8] ^= xm; break; case 9: A[9] ^= xm; break; case 10: A[10] ^= xm; break; case 11: A[11] ^= xm; break;
      case 12: A[12] ^= xm; break; case 13: A[13] ^= xm; break; case 14: A[14] ^= xm; break; default: A[15] ^= xm; break;
    }
    ++ei;
    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
    nx = __shfl_sync(0xffffffffu, ec, ei & 31);
    nxs = nx >> 17;
  }
}
"""

_M128_FIX7 = r"""
// lib/proj_m128 FIX7 (FL bit 262144, projw3): escape patches built off the critical path. For the warp's next escape
// stage ps, P[8] holds this lane's XOR mask for the 8 high-byte words (hl / hh of the unit's 4 decodes), built from every
// list entry of that stage right after the previous patched stage's wgmma issue. On the stage itself the decode XORs P
// into hl / hh before its PRMTs (byte moves only, so the result is the XOR rq_fix applies to A): bitwise-identical A.
__device__ __forceinline__ void rq_f7prep(uint32_t (&P)[8], uint32_t& ps, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
#pragma unroll
  for (int i = 0; i < 8; i++) P[i] = 0u;
  ps = nxs;
  while (nxs == ps && ps != 0x7fffu) {
    const uint32_t r = (nx >> 8) & 15, b = ((r & 1) << 1) | ((nx >> 7) & 1);
    const uint32_t v = (lane == (int)((nx >> 12) & 31)) ? ((nx & 0x7fu) << (8 * b)) : 0u;
#pragma unroll
    for (int i = 0; i < 8; i++) P[i] ^= ((r >> 1) == (uint32_t)i) ? v : 0u;
    ++ei;
    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
    nx = __shfl_sync(0xffffffffu, ec, ei & 31);
    nxs = nx >> 17;
  }
}
__device__ __forceinline__ void rq_dec_p(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a, uint32_t pl, uint32_t ph) {
  const uint32_t hl = ((C & 0x87878787u) + Tb) ^ pl, hh = ((__funnelshift_r(C, C, 4) & 0x87878787u) + Tb) ^ ph;
  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_unit_p(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A, const uint32_t (&P)[8]) {
  rq_dec_p(q0.x, q0.y, q2.x, Tb, A, P[0], P[1]); rq_dec_p(q0.z, q0.w, q2.y, Tb, A + 4, P[2], P[3]);
  rq_dec_p(q1.x, q1.y, q2.z, Tb, A + 8, P[4], P[5]); rq_dec_p(q1.z, q1.w, q2.w, Tb, A + 12, P[6], P[7]);
}
"""
_M128_FIX8 = r"""
// lib/proj_m128 FIX8 (FL bit 1 << 27, projw3 round 4): chenwainuo's per-thread staged escape cursor (Apache-2.0,
// https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/muse_bf16_proj/submission.py#L5249-L5340,
// his FL bits 20|23|25, README "3. the escape path"). Each thread holds only its own escape entries (<= 4, sorted by stage,
// one uint4 loaded at entry); per stage one compare + a warp vote skips the apply when no lane of the warp has an entry;
// the apply XORs the 8 high-byte words (hl / hh) before the PRMTs. Same entries, same XOR as rq_fix: bitwise-identical A.
__device__ __forceinline__ void rq8_xor8(uint32_t* H, uint32_t nx) {
  const uint32_t r = (nx >> 8) & 15u;
  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
  const uint32_t ri = r >> 1;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
      "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
      "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
      "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
      "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
      "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
      "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
      "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
      : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
      : "r"(ri), "r"(xr));
}
__device__ __forceinline__ void rq8_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A, int seq, uint4& E, uint32_t& hs) {
  uint32_t H[8];
  H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq8_xor8(H, E.x); E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
  }
  A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);
  A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);
  A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);
  A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);
  A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);
  A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);
  A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);
  A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);
}
"""

_M128_REDG = r"""    if constexpr ((FL & 16384) != 0) {  // lib/proj_m128 REDG2: LSU reduce-add of the warpgroup's slab
      if (ZI) {
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
      }
      const int t_ = tid & 127;
#pragma unroll
      for (int j_ = 0; j_ < NT * 8 / 128; j_++) {
        const int idx = t_ + 128 * j_, tok = idx >> 3, c_ = idx & 7;
        if (tok < p.m) {
          const uint4 v_ = rq_lds(slab + tok * 128 + ((c_ ^ (tok & 7)) << 4));
          __nv_bfloat16* d_ = p.out + (size_t)tok * p.N + cb + 64 * g + c_ * 8;
          asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n" :: "l"(d_), "r"(v_.x), "r"(v_.y), "r"(v_.z), "r"(v_.w) : "memory");
        }
      }
    } else
"""


def _m128_src(vs):
    """rq source (lib/proj_cw.py, verbatim) + FIX2, one case per variant tuple"""
    src = _cw_RQCU
    anchor = "__device__ __forceinline__ unsigned long long rq_gt()"
    call = "          rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);"
    if src.count(anchor) != 1 or src.count(call) != 1:
        raise RuntimeError("proj_m128: rq source anchors moved")
    src = src.replace(anchor, _M128_FIX2 + anchor).replace(
        call, "          if (FL & 256) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane); else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);")
    # REDG2 (FL bit 16384): epilogue slab in its own smem (no wait for the other warpgroup to retire its wgmmas on the x
    # ring), then every thread of the warpgroup reduce-adds 16 B chunks with red.global.add.noftz.v4.bf16x2 (LSU) after
    # the zero flag, instead of one TMA bulk reduce per warpgroup. Same bf16 adds, same order-freedom as the TMA reduce.
    ep = "    if (w == 0 && lane == 0) {\n      if (ZI) {  // the block's zeroing is complete"
    b1 = 'asm volatile("bar.sync 1, %0;\\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free'
    s1 = "    const uint32_t slab = xring + g * XB;"
    sm = "  static constexpr int SMEM = 1024 + ST * (XB + WB) + 24 * ST + 16;"
    if src.count(ep) != 1 or src.count(b1) != 2 or src.count(s1) != 2 or src.count(sm) != 1:
        raise RuntimeError("proj_m128: rq epilogue anchors moved")
    src = src.replace(ep, _M128_REDG + ep).replace(b1, "if (!(FL & 16384)) " + b1).replace(
        s1, "    const uint32_t slab = (FL & 16384) ? bars + 256 + g * XB : xring + g * XB;").replace(
        sm, "  static constexpr int SMEM = 1024 + ST * (XB + WB) + 24 * ST + 16 + ((FL & 16384) ? 256 + 2 * XB : 0);")
    # FIX7 (FL bit 262144): see _M128_FIX7. The patched decode replaces rq_unit + the per-stage fix call on the warp's
    # escape stages; the next patch is built after that stage's wgmma commit (GS 1 only).
    f7 = [("  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;\n",
           "  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;\n"
           "  static_assert(!(FL & 262144) || GS == 1, \"FIX7: GS 1\");\n"
           "  uint32_t P7[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}, ps7 = 0x7fffu;\n  bool np7 = false;\n"
           "  if ((FL & 262144) && warp < NW) rq_f7prep(P7, ps7, nx, nxs, ei, ec, el, lane);\n"),
          ("          rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n"
           "          if (FL & 256) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane); else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);\n",
           "          if (FL & 262144) {\n"
           "            if (ps7 == (uint32_t)(GS * G + j)) { rq_unit_p(Q[j][0], Q[j][1], Q[j][2], Tb, A[j], P7); np7 = true; }\n"
           "            else rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n"
           "          } else {\n"
           "          rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n"
           "          if (FL & 256) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane); else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);\n"
           "          }\n"),
          ("    asm volatile(\"wgmma.commit_group.sync.aligned;\\n\" ::: \"memory\");\n",
           "    asm volatile(\"wgmma.commit_group.sync.aligned;\\n\" ::: \"memory\");\n"
           "    if ((FL & 262144) && np7) { np7 = false; rq_f7prep(P7, ps7, nx, nxs, ei, ec, el, lane); }\n")]
    for old_, new_ in f7:
        if src.count(old_) != 1:
            raise RuntimeError("proj_m128: FIX7 anchors moved")
        src = src.replace(old_, new_)
    src = src.replace(anchor, _M128_FIX7 + anchor)
    # FIX8 (FL bit 1 << 27): see _M128_FIX8. The cursor array rides in the `prof` tensor argument (INS stamps are never
    # compiled into a FIX8 variant); one uint4 per (ks, nb, warp, lane).
    f8 = [("  unsigned long long* prof;", "  const uint32_t* esc2;              // FIX8 cursors [KS][NB][8][32][4]\n  unsigned long long* prof;"),
          ("    p.sink = (uint32_t*)sink.data_ptr();\n", "    p.sink = (uint32_t*)sink.data_ptr();\n    p.esc2 = (const uint32_t*)prof.data_ptr();\n"),
          ("  uint32_t ec = warp < NW ? __ldg(el + lane) : 0u;\n",  # issued before the W flood, as the list window
           "  uint32_t ec = warp < NW ? __ldg(el + lane) : 0u;\n"
           "  static_assert(!(FL & (1 << 27)) || (GS == 1 && INS == 0 && !(FL & 16)), \"FIX8: GS 1, no INS, no HALF\");\n"
           "  uint4 E8 = make_uint4(~0u, ~0u, ~0u, ~0u);\n"
           "  if ((FL & (1 << 27)) && warp < NW) E8 = __ldg((const uint4*)(p.esc2 + ((size_t)((ks * p.NB + nb) * 8 + (warp & 7)) * 32 + lane) * 4));\n"
           "  uint32_t hs8 = E8.x >> 17;\n"),
          ("          if (FL & 262144) {\n            if (ps7",
           "          if (FL & (1 << 27)) rq8_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j], GS * G + j, E8, hs8);\n"
           "          else if (FL & 262144) {\n            if (ps7")]
    # XRLX (FL bit 1 << 28, chenwainuo's RLAX): the x-slot release is a relaxed arrive. xrel runs only after
    # wgmma.wait_group retired every wgmma that read that slot, so the release ordering (which waits for loads in flight)
    # orders nothing here.
    f8.append(("        for (int j = 0; j < GS; j++) if (GS * G + j < KCS) rq_arrive(xempty + 8 * ((GS * G + j) % ST));\n",
               "        for (int j = 0; j < GS; j++) if (GS * G + j < KCS) {\n"
               "          if (FL & (1 << 28)) asm volatile(\"mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\\n\" :: \"r\"(xempty + 8 * ((GS * G + j) % ST)) : \"memory\");\n"
               "          else rq_arrive(xempty + 8 * ((GS * G + j) % ST));\n"
               "        }\n"))
    for old_, new_ in f8:
        if src.count(old_) != 1:
            raise RuntimeError("proj_m128: FIX8 anchors moved")
        src = src.replace(old_, new_)
    src = src.replace(anchor, _M128_FIX8 + anchor)
    cases = "\n".join("    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);" % (i, ", ".join(str(a) for a in v))
                      for i, v in enumerate(vs))
    return src.replace("@@WGMMA@@", _cw__rqwg(16) + _cw__rqwg(32) + _cw__rqwg(128) + _cw__rqwg(256) + _cw__rqss(128)
                       + _cw__rqss(256)).replace("@@CASES@@", cases)


def _m128_twin(v):
    """FIX8 variant -> its FIX7 twin (the fallback when some thread carries more than 4 escapes)"""
    return v[:6] + (((v[6] & ~M128_FIX8) | 262144),)


def _m128_variants(picks):
    vs = [v for v, _ in picks.values()]
    return list(dict.fromkeys(vs + [_m128_twin(v) for v in vs if v[6] & M128_FIX8]))


def _m128_esc2(esc6, NB, KC, KS, dev, CAPT=4):
    """FIX8 cursors (after chenwainuo's _rqesc2): one fixed slot of CAPT entries per (ks, nb, warp, lane), sorted by
    stage, ~0 padded -> int32 [KS*NB*8*32*CAPT]; None if any slot overflows CAPT"""
    G = KS * NB * 8
    arr = torch.full((G * 32 * CAPT,), -1, dtype=torch.int32, device=dev)
    if not len(esc6):
        return arr
    tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
    nb, wt = tile // 8, tile % 8
    s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
    ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
    u = ch - s0[ks]
    ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
    slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
    o = torch.argsort(slot * 65536 + u)
    slot, ent = slot[o], ent[o]
    rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
    if int(rank.max()) + 1 > CAPT:
        return None
    a64 = arr.long()
    a64[slot * CAPT + rank] = ent
    return torch.where(a64 >= 2 ** 31, a64 - 2 ** 32, a64).int().contiguous()


def m128_build(picks=None):
    picks = M128_PICKS if picks is None else picks
    src = _m128_src(_m128_variants(picks))
    if _m128_mod[0] is None:
        _m128_mod[0] = load_inline("m128rq_%08x" % _m128_crc.crc32(src.encode()),
                                   cpp_sources="int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);",
                                   cuda_sources=src, functions=["rqrun"], extra_cuda_cflags=_cw_RQFLAGS)
    return _m128_mod[0]


def m128_start(picks=None):
    t = _m128_threading.Thread(target=lambda: m128_build(picks), daemon=True)
    t.start()
    return t


def m128_prepare(weights, picks=None, thread=None):
    """packs (exact or the shape is skipped), escape lists per KS, counters. Returns state or None."""
    picks = M128_PICKS if picks is None else picks
    if thread is not None:
        thread.join()
    try:
        mod = m128_build(picks)
    except Exception as e:  # noqa: BLE001  (shapes fall back)
        print(f"proj_m128 build failed: {type(e).__name__}: {str(e)[-300:]}")
        return None
    vs = _m128_variants(picks)
    st = {"mod": mod, "shapes": {}}
    packs = {}
    for key, (v, KS) in picks.items():
        layer = key.split(":")[0]
        w = weights[layer].contiguous()
        n, K = w.shape
        if layer not in packs:
            pk = _cw__rqpack(w)
            if pk is not None and not torch.equal(_cw__rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff):
                pk = None
            packs[layer] = pk
        pk = packs[layer]
        if pk is None:
            continue
        lay, tab, esc6 = pk
        esc, _ = _cw__rqesc(esc6, lay.shape[0], lay.shape[1], KS, w.device)
        esc2 = _m128_esc2(esc6, lay.shape[0], lay.shape[1], KS, w.device) if v[6] & M128_FIX8 else None
        if v[6] & M128_FIX8 and esc2 is None:
            v = _m128_twin(v)
        st["shapes"][key] = {"i": vs.index(v), "lay": lay, "tab": tab, "esc": esc, "KS": KS, "n": n, "esc2": esc2,
                             "cnt": torch.zeros(4 * lay.shape[0], dtype=torch.int32, device=w.device)}
    st["e"] = torch.empty(0, dtype=torch.int64, device=weights["pooler"].device)
    st["sink"] = torch.zeros(4, dtype=torch.int32, device=weights["pooler"].device)
    torch.cuda.synchronize()
    return st


def m128_linear(x, layer, n, st):
    """out [m, n] bf16, or None (caller falls back) when this (layer, m) is not picked or the launch refuses"""
    if st is None:
        return None
    p = st["shapes"].get(f"{layer}:{x.shape[0]}")
    if p is None or p["n"] != n or x.dtype != torch.bfloat16:
        return None
    x = x.contiguous()
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    e2 = p.get("esc2")
    r = st["mod"].rqrun(p["i"], p["lay"], x, out, p["esc"], p["cnt"], p["KS"], p["tab"], 0, st["e"] if e2 is None else e2, st["sink"], 0)
    return out if r == 0 else None
# ---- end lib/proj_m128.py ----
M128_PICKS.clear()  # projw agent e (Oct 28, e2): + REDG2 epilogue at pooler / unpooler m128 (prof/w1028_e2_redg2.txt)
M128_PICKS.update(M128_PICKS_E2)
# projw2 (Oct 28 night): qkv/pooler m=32 move to lib/proj_m128 with ST6 + FIX2 + REDG2 (prof/w2/m32_fix2_sweep1.txt:
# judged us vs shipped rq, same process 3x20: qkv m32 KS6 -0.58, pooler m32 KS4 -0.38; unpooler m32 tie, left on rq).
M128_PICKS.update({'qkv_gate:32': ((32, 6, 1, 0, 0, 0, 35 | 256 | 16384), 6), 'pooler:32': ((32, 6, 1, 0, 0, 0, 35 | 256 | 16384), 4)})
M128_PICKS.clear()  # projw3 (Oct 29): FIX7 at all six, REDG2 at qkv m128, unpooler m32 here (prof/w3/probe15-18)
M128_PICKS.update(M128_PICKS_W3)
# projw3 round 4 (Oct 29): FIX8 = chenwainuo's per-thread staged escape cursor in place of FIX7 at all six (FIX7 twin = fallback)
M128_PICKS.update({_k: (_v[:6] + ((_v[6] & ~262144) | M128_FIX8,), _ks) for _k, (_v, _ks) in M128_PICKS_W3.items()})
for _key in M128_PICKS:  # projw agent e (Oct 28): the m=128 rq shapes move to lib/proj_m128 (divergence-free escape fix)
    CWRQ_PICKS.pop(_key, None)
_CWRQ_T = cwrq_start()
_M128_T = m128_start()
_CWGV_T = cwgv_start()


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


@triton.jit
def _splitk_gemm(x_ptr, w_ptr, w2_ptr, o_ptr, ws_ptr, cnt_ptr, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
                 HILO: tl.constexpr, IEEE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    m_ok = rm < M
    n_ok = rn < N
    k_per = K // SPLIT
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(pid_k * k_per, (pid_k + 1) * k_per, BK):
        rk = k0 + tl.arange(0, BK)
        x = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=m_ok[:, None], other=0.0)
        w = tl.load(w_ptr + rn[None, :] * K + rk[:, None], mask=n_ok[None, :], other=0.0)  # [BK, BN]
        if IEEE:
            acc = tl.dot(x.to(tl.float32), w, acc, input_precision="ieee")
        else:
            acc = tl.dot(x, w, acc)
        if HILO:
            w2 = tl.load(w2_ptr + rn[None, :] * K + rk[:, None], mask=n_ok[None, :], other=0.0)
            acc = tl.dot(x, w2, acc)
    out_mask = m_ok[:, None] & n_ok[None, :]
    o_off = rm[:, None] * N + rn[None, :]
    if SPLIT == 1:
        tl.store(o_ptr + o_off, acc.to(o_ptr.dtype.element_ty), mask=out_mask)
    else:
        tl.store(ws_ptr + pid_k * M * N + o_off, acc, mask=out_mask)
        tile = pid_m * tl.num_programs(0) + pid_n
        old = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel")
        if old == SPLIT - 1:
            total = tl.zeros((BM, BN), dtype=tl.float32)
            for s in range(SPLIT):
                total += tl.load(ws_ptr + s * M * N + o_off, mask=out_mask, other=0.0, cache_modifier=".cg")
            tl.store(o_ptr + o_off, total.to(o_ptr.dtype.element_ty), mask=out_mask)
            tl.atomic_xchg(cnt_ptr + tile, 0)


def _bm(m):
    return 16 if m <= 16 else 32 if m <= 32 else 64


def _launch(x, w, w2, out, state, BN, BK, SPLIT, HILO, IEEE, warps, stages, BM=None):
    M, K = x.shape
    N = w.shape[0]
    BM = BM or _bm(M)
    ws = torch.empty((SPLIT, M, N), dtype=torch.float32, device=x.device) if SPLIT > 1 else out
    grid = (triton.cdiv(N, BN), SPLIT, triton.cdiv(M, BM))
    _splitk_gemm[grid](x, w, w2 if w2 is not None else w, out, ws, state["cnt"], M, N, K,
                       BM=BM, BN=BN, BK=BK, SPLIT=SPLIT, HILO=HILO, IEEE=IEEE,
                       num_warps=warps, num_stages=stages)
    return out


def _tri(BN, BK, SPLIT, warps=4, stages=3, router="hilo", BM=None):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n = cfg["layer"], cfg["n"]
        if layer == "router":
            out = torch.empty((x.shape[0], n), dtype=torch.float32, device=x.device)
            if router == "hilo":
                return _launch(x, state["router_hi"], state["router_lo"], out, state, BN, BK, SPLIT, True, False, warps,
                               stages, BM)
            return _launch(x, state["router"], None, out, state, BN, BK, SPLIT, False, True, warps, stages)
        w = state[layer][:n]
        out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
        return _launch(x, w, None, out, state, BN, BK, SPLIT, False, False, warps, stages)
    fn.cfg = dict(BN=BN, BK=BK, SPLIT=SPLIT, router=router, BM=BM)
    return fn


ROUTER_FP32_MAX_TOKENS = 8


def _sglang(data, state):
    x, layer = data["x"], data["config"]["layer"]
    if layer != "router":
        return _bf16_gemm_dispatch_impl(x, state[layer][: data["config"]["n"]], None)
    if x.shape[0] <= ROUTER_FP32_MAX_TOKENS:
        return F.linear(x.float(), state["router"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc


def _torch_mm(data, state):
    x, cfg = data["x"], data["config"]
    if cfg["layer"] == "router":
        both = torch.mm(x, state["router_hilo_t"], out_dtype=torch.float32)  # one GEMM, n = 512
        return both[:, :256] + both[:, 256:]
    return x @ state[cfg["layer"]][: cfg["n"]].T


VARIANTS = {"sglang": _sglang, "torch_mm": _torch_mm}
for _bn, _bk, _split in [(16, 256, 1), (32, 256, 1), (16, 128, 2), (32, 128, 2), (32, 256, 2), (64, 128, 2),
                         (32, 128, 4), (64, 128, 4), (64, 256, 4), (128, 128, 4), (64, 128, 8), (128, 128, 8),
                         (128, 64, 8), (64, 64, 16), (128, 64, 16)]:
    VARIANTS[f"tri_n{_bn}_k{_bk}_s{_split}"] = _tri(_bn, _bk, _split)
for _bn, _bk, _split in [(16, 128, 4), (16, 128, 8), (32, 128, 8), (16, 64, 16)]:
    VARIANTS[f"rt_ieee_n{_bn}_k{_bk}_s{_split}"] = _tri(_bn, _bk, _split, router="ieee")
    VARIANTS[f"rt_hilo_n{_bn}_k{_bk}_s{_split}"] = _tri(_bn, _bk, _split, router="hilo")
# Router at m >= 64: tokens on M with a wide BM (wgmma), hi + lo in one launch, in-kernel reduce.
for _bm_, _bn, _bk, _split, _w, _st in [(64, 64, 64, 4, 4, 3), (64, 64, 128, 4, 4, 3), (64, 128, 64, 4, 4, 3),
                                        (128, 64, 64, 4, 8, 3), (128, 64, 64, 8, 8, 3), (128, 128, 64, 4, 8, 3),
                                        (128, 64, 128, 4, 8, 3), (64, 64, 64, 8, 4, 4), (128, 32, 64, 8, 4, 3),
                                        (64, 32, 128, 8, 4, 3), (128, 128, 64, 8, 8, 3), (64, 64, 64, 2, 4, 4)]:
    VARIANTS[f"rtm_m{_bm_}_n{_bn}_k{_bk}_s{_split}_w{_w}_st{_st}"] = _tri(_bn, _bk, _split, _w, _st, "hilo", _bm_)
def _bw_probe(data, state):
    """Not a candidate: reads the layer's whole weight once (torch.sum) to measure the practical
    read-bandwidth ceiling under the judge's timing. Always fails correctness by design."""
    cfg = data["config"]
    w = state[cfg["layer"]][: cfg["n"]]
    s = w.view(-1).sum(dtype=torch.float32)
    return s.expand(data["x"].shape[0], cfg["n"]).to(w.dtype if w.dtype != torch.float32 else torch.float32)


VARIANTS["bw_probe"] = _bw_probe
SAFE = "sglang"


def applicable(name, cfg):
    fn = VARIANTS[name]
    c = getattr(fn, "cfg", None)
    if c is None:
        return True
    if name.startswith(("rt_", "rtm_")) != (cfg["layer"] == "router"):
        return False
    if name.startswith("rtm_") and cfg["m"] < 32:
        return False
    return cfg["k"] % (c["SPLIT"] * c["BK"]) == 0


def prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"]
    hi, lo = router_hilo(router)  # lib/proj_gemm.py: exact-finite split (plain .to(bf16) overflows above bf16 max)
    state["router_hi"], state["router_lo"] = hi.contiguous(), lo.contiguous()
    state["router_hi_t"], state["router_lo_t"] = hi.t().contiguous(), lo.t().contiguous()
    state["router_hilo_t"] = torch.cat([hi, lo]).t().contiguous()
    state["cnt"] = torch.zeros(1 << 16, dtype=torch.int32, device=router.device)
    return state




# ---- CUDA kernel: weights pre-packed into mma.m16n8k16 A-fragment order ----
# Tokens sit on the MMA's N=8 side and weight rows on its M=16 side (the layout TensorRT-LLM's
# tinygemm2 uses for small batches). prepare() repacks each [N, K] weight into
# [N/16][K/16][32 lanes][8], so every lane streams one 16-byte fragment per k-step straight from
# HBM with no shared-memory staging; a warp reads 512 contiguous bytes per k-step. K is split
# across the CTA's warps and reduced in shared memory; KSPLIT > 1 also splits K across CTAs and
# the last CTA of each tile reduces (counter reset in-kernel, so graph replays need no memset).
import os as _os
import time as _time

# Instantiations (NT, R, WARPS, U, HILO): one list feeds the C++ dispatch and applicable().
# NT = n8 token tiles, R = 16-row weight tiles per warp (x fragments reused R times),
# U = k-steps per pipeline stage. Shared-memory reduce needs WARPS*R*NT <= 96.
_INST = []
for _nt in (1, 2, 4):
    for _r, _u in ((1, 8), (2, 4), (4, 4), (4, 2), (1, 4)):
        for _w in (4, 8):
            if _w * _r * _nt <= 96 and (_nt == 1 or _r > 1 or _u == 4) and not (_nt == 4 and _r == 4 and _u == 4):
                _INST.append((_nt, _r, _w, _u, False))
    for _u in (4, 8):
        for _w in (4, 8):
            _INST.append((_nt, 1, _w, _u, True))
_INST = sorted(set(_INST))

# v3 (bulk-copy pipeline) instantiations: (NT, R, WARPS, U, S, HILO). Stage = R*U*512 B (x2 for HILO);
# a warp keeps S stages in flight; (WARPS, S) in {(4, 8), (8, 4)}.
_INST3 = []
for _nt in (1, 2, 4):
    for _r, _u in ((1, 4), (1, 8), (2, 4), (4, 2)):
        for _w, _s in ((4, 8), (8, 4)):
            _INST3.append((_nt, _r, _w, _u, _s, False))
            if _r == 1 and _u * 1024 * _s * _w <= 160 * 1024:  # HILO stages hold hi + lo
                _INST3.append((_nt, _r, _w, _u, _s, True))
_INST3 = sorted(set(_INST3))

# v4 (CTA-shared x, producer warp) instantiations: (NT, WARPS, U, S, HILO); one 16-row tile per
# consumer warp, all warps on the same k-steps, so each x slice in shared memory serves WARPS tiles.
_INST4 = []
for _nt in (1, 2, 4):
    for _w, _u, _s in ((8, 4, 4), (8, 8, 3), (4, 4, 6), (4, 8, 4), (8, 2, 6)):
        _INST4.append((_nt, _w, _u, _s, False))
        if _w == 4:
            _INST4.append((_nt, _w, _u, _s, True))
_INST4 = sorted(set(_INST4))

# cluster-reduce instantiations (NT, R, WARPS, U, HILO); the cluster is the K split (2..16 CTAs).
# lossless 12-bit weights (NT, R, WARPS, U, HILO)
_INSTCZ = sorted({(nt, r, w, u, False) for nt in (1, 2, 4) for r, u in ((1, 4), (1, 8), (2, 4)) for w in (4, 8)}
                 | {(nt, 1, w, u, True) for nt in (1, 2, 4) for u in (2, 4) for w in (4, 8)})
# v5b (R, WARPS, U2, HILO); m <= 8. U2 = k-tile pairs per stage.
_INSTCZ2 = sorted({(r, w, u2, False) for r in (1, 2) for w in (8, 16) for u2 in (2, 4)}
                  | {(1, w, u2, True) for w in (4, 8, 16) for u2 in (2,)})
# v7 (WARPS, U2, S, HILO): per-warp cp.async ring
_INSTCA = sorted({(w, u2, st, False) for w, u2, st in ((8, 2, 6), (8, 2, 8), (16, 2, 4), (16, 2, 6), (8, 4, 4), (4, 2, 8),
                                                      (4, 4, 6), (8, 1, 12), (16, 1, 8))}
                 | {(w, u2, st, True) for w, u2, st in ((4, 2, 4), (8, 2, 4), (4, 1, 8), (8, 1, 6))})
# v8 (WARPS, S): per-warp ring of S stages; smem = WARPS*S*2576 + bars + reduce (keep <= ~200 KB)
_INSTTZ = [(4, 4), (4, 8), (4, 12), (4, 16), (8, 4), (8, 6), (8, 8), (2, 16), (2, 24)]
_INSTCL = sorted({(nt, 1, w, u, h) for nt in (1, 2, 4) for w in (4, 8) for u in (2, 4) for h in (True, False)}
                 | {(nt, 2, w, 4, False) for nt in (1, 2) for w in (4, 8)}
)  # killed: R > 1 with the router's hi/lo stream (Stage carries lo for one row tile only) and too slow at m >= 128

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAException.h>

__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// One pipeline stage: U k-steps of R row-tiles (A) and the matching x fragments (B).
template <int NT, int R, int U, bool HILO>
struct Stage {
  uint4 a[R][U];
  uint4 a2[HILO ? U : 1];
  uint32_t b[U][NT][2];
};

template <int NT, int R, int U, bool HILO>
__device__ __forceinline__ void load_stage(Stage<NT, R, U, HILO>& st, const uint4* w, const uint4* w2,
                                           const uint32_t* const* xr, const bool* tok_ok, int KT,
                                           int row_tile0, int kt, int lane) {
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int u = 0; u < U; ++u)
      st.a[r][u] = ld_stream(w + ((size_t)(row_tile0 + r) * KT + kt + u) * 32 + lane);
  if (HILO) {
#pragma unroll
    for (int u = 0; u < U; ++u) st.a2[u] = ld_stream(w2 + ((size_t)row_tile0 * KT + kt + u) * 32 + lane);
  }
#pragma unroll
  for (int u = 0; u < U; ++u)
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int k = (kt + u) * 8;
      st.b[u][j][0] = tok_ok[j] ? __ldg(xr[j] + k) : 0u;
      st.b[u][j][1] = tok_ok[j] ? __ldg(xr[j] + k + 4) : 0u;
    }
}

template <int NT, int R, int U, bool HILO>
__device__ __forceinline__ void compute_stage(const Stage<NT, R, U, HILO>& st, float (&acc)[R][NT][4]) {
#pragma unroll
  for (int u = 0; u < U; ++u)
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        mma16816(acc[r][j], st.a[r][u], st.b[u][j][0], st.b[u][j][1]);
        if (HILO) mma16816(acc[r][j], st.a2[u], st.b[u][j][0], st.b[u][j][1]);
      }
}

// grid (N/(16R), KSPLIT), block WARPS*32. Weights pre-packed [N/16][K/16][32][8].
template <int NT, int R, int WARPS, int U, bool HILO, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32)
gemv_frag(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ w, const uint4* __restrict__ w2,
          void* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt, int M, int N, int K) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int row_tile0 = blockIdx.x * R, ks = blockIdx.y, KS = gridDim.y;
  const int KT = K >> 4;
  const int kt_per_warp = KT / KS / WARPS;
  const int kt0 = ks * (KT / KS) + warp * kt_per_warp;
  const int steps = kt_per_warp / U;

  float acc[R][NT][4];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;

  const uint32_t* xr[NT];
  bool tok_ok[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const int tok = j * 8 + g;
    tok_ok[j] = tok < M;
    xr[j] = reinterpret_cast<const uint32_t*>(x + (size_t)(tok_ok[j] ? tok : 0) * K) + t;
  }

  // Register double buffering: stage s+1's loads are in flight while stage s runs on the MMAs.
  Stage<NT, R, U, HILO> s0, s1;
  load_stage(s0, w, w2, xr, tok_ok, KT, row_tile0, kt0, lane);
  for (int i = 0; i < steps; i += 2) {
    if (i + 1 < steps) load_stage(s1, w, w2, xr, tok_ok, KT, row_tile0, kt0 + (i + 1) * U, lane);
    compute_stage(s0, acc);
    if (i + 1 < steps) {
      if (i + 2 < steps) load_stage(s0, w, w2, xr, tok_ok, KT, row_tile0, kt0 + (i + 2) * U, lane);
      compute_stage(s1, acc);
    }
  }

  __shared__ float red[WARPS][R * NT * 4][32];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) red[warp][(r * NT + j) * 4 + q][lane] = acc[r][j][q];
  __syncthreads();
  // Spread the cross-warp sum over all warps: warp w finishes row-tiles r with r % WARPS == w.
  for (int r = 0; r < R; ++r) {
    if ((r % WARPS) != warp) continue;
    const int row_tile = row_tile0 + r;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float s = 0.f;
#pragma unroll
        for (int ww = 0; ww < WARPS; ++ww) s += red[ww][(r * NT + j) * 4 + q][lane];
        const int feat = row_tile * 16 + g + 8 * (q >> 1), tok = j * 8 + 2 * t + (q & 1);
        if (tok >= M) continue;
        if (KS > 1) {
          ws[((size_t)ks * M + tok) * N + feat] = s;
        } else if (OUT_F32) {
          reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = s;
        } else {
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(s);
        }
      }
  }
  if (KS == 1) return;

  // Split-K across CTAs: the last CTA of this row group sums the partials and resets the counter.
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(cnt + blockIdx.x, 1) == KS - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int rows = 16 * R;
  for (int idx = threadIdx.x; idx < rows * M; idx += WARPS * 32) {
    const int feat = row_tile0 * 16 + idx % rows, tok = idx / rows;
    float s = 0.f;
    for (int s_ = 0; s_ < KS; ++s_) s += __ldcg(ws + ((size_t)s_ * M + tok) * N + feat);
    if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = s;
    else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(s);
  }
  if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

template <int NT, int R, int WARPS, int U, bool HILO>
void launch(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws,
            torch::Tensor cnt, int M, int N, int K, int ksplit) {
  dim3 grid(N / (16 * R), ksplit);
  gemv_frag<NT, R, WARPS, U, HILO, HILO><<<grid, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(w.data_ptr()),
      reinterpret_cast<const uint4*>(w2.data_ptr()), out.data_ptr(), ws.data_ptr<float>(), cnt.data_ptr<int>(),
      M, N, K);
}


// ---------------- v3: per-warp shared-memory ring filled by 1-D bulk async copies ----------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint32_t bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar));
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

template <int NT, int R, int WARPS, int U, int S, bool HILO>
struct Bulk {
  static constexpr int kStage = (HILO ? 2 : 1) * R * U * 512;
  static constexpr int kRing = S * kStage;
  static constexpr int kRed = WARPS * R * NT * 4 * 32 * 4;
  static constexpr int kSmem = (WARPS * kRing > kRed ? WARPS * kRing : kRed) + WARPS * S * 8 + 128;
};

template <int NT, int R, int WARPS, int U, int S, bool HILO, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32)
gemv_bulk(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ w, const uint4* __restrict__ w2,
          void* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt, int M, int N, int K) {
  using B = Bulk<NT, R, WARPS, U, S, HILO>;
  extern __shared__ __align__(128) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int row_tile0 = blockIdx.x * R, ks = blockIdx.y, KS = gridDim.y;
  const int KT = K >> 4;
  const int kt_per_warp = KT / KS / WARPS;
  const int kt0 = ks * (KT / KS) + warp * kt_per_warp;
  const int steps = kt_per_warp / U;
  uint8_t* ring = smem + warp * B::kRing;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + (WARPS * B::kRing > B::kRed ? WARPS * B::kRing : B::kRed)) + warp * S;

  if (lane == 0)
    for (int s = 0; s < S; ++s) mbar_init(smem_u32(bars + s));
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  __syncwarp();

  auto issue = [&](int step) {
    const int slot = step % S;
    const uint32_t bar = smem_u32(bars + slot);
    uint8_t* dst = ring + slot * B::kStage;
    mbar_expect(bar, B::kStage);
    const int kt = kt0 + step * U;
#pragma unroll
    for (int r = 0; r < R; ++r)
      bulk_g2s(smem_u32(dst + r * U * 512), w + ((size_t)(row_tile0 + r) * KT + kt) * 32, U * 512, bar);
    if (HILO) bulk_g2s(smem_u32(dst + R * U * 512), w2 + ((size_t)row_tile0 * KT + kt) * 32, U * 512, bar);
  };
  if (lane == 0)
    for (int i = 0; i < S && i < steps; ++i) issue(i);

  float acc[R][NT][4];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  const uint32_t* xr[NT];
  bool tok_ok[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const int tok = j * 8 + g;
    tok_ok[j] = tok < M;
    xr[j] = reinterpret_cast<const uint32_t*>(x + (size_t)(tok_ok[j] ? tok : 0) * K) + t;
  }

  for (int i = 0; i < steps; ++i) {
    uint32_t b[U][NT][2];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const int k = (kt0 + i * U + u) * 8;
        b[u][j][0] = tok_ok[j] ? __ldg(xr[j] + k) : 0u;
        b[u][j][1] = tok_ok[j] ? __ldg(xr[j] + k + 4) : 0u;
      }
    const int slot = i % S;
    mbar_wait(smem_u32(bars + slot), (i / S) & 1);
    const uint4* st = reinterpret_cast<const uint4*>(ring + slot * B::kStage);
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint4 a = st[(r * U + u) * 32 + lane];
#pragma unroll
        for (int j = 0; j < NT; ++j) mma16816(acc[r][j], a, b[u][j][0], b[u][j][1]);
        if (HILO) {
          const uint4 a2 = st[(R * U + u) * 32 + lane];
#pragma unroll
          for (int j = 0; j < NT; ++j) mma16816(acc[r][j], a2, b[u][j][0], b[u][j][1]);
        }
      }
    __syncwarp();
    if (lane == 0 && i + S < steps) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      issue(i + S);
    }
  }
  __syncthreads();  // every issued stage was waited on, so the ring can be reused for the reduce

  float* red = reinterpret_cast<float*>(smem);  // [WARPS][R*NT*4][32]
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) red[(warp * R * NT * 4 + (r * NT + j) * 4 + q) * 32 + lane] = acc[r][j][q];
  __syncthreads();
  for (int r = 0; r < R; ++r) {
    if ((r % WARPS) != warp) continue;
    const int row_tile = row_tile0 + r;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float sum = 0.f;
#pragma unroll
        for (int ww = 0; ww < WARPS; ++ww) sum += red[(ww * R * NT * 4 + (r * NT + j) * 4 + q) * 32 + lane];
        const int feat = row_tile * 16 + g + 8 * (q >> 1), tok = j * 8 + 2 * t + (q & 1);
        if (tok >= M) continue;
        if (KS > 1) ws[((size_t)ks * M + tok) * N + feat] = sum;
        else if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
        else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
      }
  }
  if (KS == 1) return;
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(cnt + blockIdx.x, 1) == KS - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int rows = 16 * R;
  for (int idx = threadIdx.x; idx < rows * M; idx += WARPS * 32) {
    const int feat = row_tile0 * 16 + idx % rows, tok = idx / rows;
    float sum = 0.f;
    for (int s_ = 0; s_ < KS; ++s_) sum += __ldcg(ws + ((size_t)s_ * M + tok) * N + feat);
    if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
    else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
  }
  if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

template <int NT, int R, int WARPS, int U, int S, bool HILO>
void launch3(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws,
             torch::Tensor cnt, int M, int N, int K, int ksplit) {
  using B = Bulk<NT, R, WARPS, U, S, HILO>;
  auto kern = gemv_bulk<NT, R, WARPS, U, S, HILO, HILO>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, B::kSmem);
    attr = true;
  }
  dim3 grid(N / (16 * R), ksplit);
  kern<<<grid, WARPS * 32, B::kSmem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(w.data_ptr()),
      reinterpret_cast<const uint4*>(w2.data_ptr()), out.data_ptr(), ws.data_ptr<float>(), cnt.data_ptr<int>(),
      M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemv3(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws,
           torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t nt, int64_t r, int64_t warps,
           int64_t u, int64_t s, int64_t ksplit, bool hilo) {
@@CASES3@@
  TORCH_CHECK(false, "no gemv3 instantiation for this (nt, r, warps, u, s, hilo)");
}

// ---------------- v4: warps split rows, x slice shared through shared memory, producer warp ----------------
__device__ __forceinline__ void mbar_init_n(uint32_t bar, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(n));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}

template <int NT, int WARPS, int U, int S, bool HILO>
struct V4 {
  static constexpr int kW = (HILO ? 2 : 1) * WARPS * U * 512;  // weight bytes per stage
  static constexpr int kXRow = U * 16 + 8;                     // bf16 per x row (+8 pad: no bank conflicts)
  static constexpr int kX = NT * 8 * kXRow * 2;
  static constexpr int kStage = kW + kX;
  static constexpr int kSmem = S * kStage + 2 * S * 8 + 128;
};

template <int NT, int WARPS, int U, int S, bool HILO, bool OUT_F32>
__global__ void __launch_bounds__((WARPS + 1) * 32)
gemv_v4(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ w, const uint4* __restrict__ w2,
        void* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt, int M, int N, int K) {
  using C = V4<NT, WARPS, U, S, HILO>;
  extern __shared__ __align__(128) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int ks = blockIdx.y, KS = gridDim.y;
  const int KT = K >> 4;
  const int kt0 = ks * (KT / KS);
  const int steps = KT / KS / U;
  const int tile0 = blockIdx.x * WARPS;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * C::kStage);
  uint64_t* empty = full + S;
  if (threadIdx.x == 0)
    for (int s = 0; s < S; ++s) { mbar_init_n(smem_u32(full + s), 1); mbar_init_n(smem_u32(empty + s), WARPS); }
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  __syncthreads();

  if (warp == WARPS) {  // producer: one lane issues every bulk copy
    if (lane == 0) {
      for (int i = 0; i < steps; ++i) {
        const int slot = i % S;
        if (i >= S) mbar_wait(smem_u32(empty + slot), ((i / S) - 1) & 1);
        uint8_t* st = smem + slot * C::kStage;
        const uint32_t bar = smem_u32(full + slot);
        const int kt = kt0 + i * U;
        mbar_expect(bar, C::kW + M * U * 32);
        for (int r = 0; r < WARPS; ++r)
          bulk_g2s(smem_u32(st + r * U * 512), w + ((size_t)(tile0 + r) * KT + kt) * 32, U * 512, bar);
        if (HILO)
          for (int r = 0; r < WARPS; ++r)
            bulk_g2s(smem_u32(st + (WARPS + r) * U * 512), w2 + ((size_t)(tile0 + r) * KT + kt) * 32, U * 512, bar);
        for (int m = 0; m < M; ++m)
          bulk_g2s(smem_u32(st + C::kW + m * C::kXRow * 2), x + (size_t)m * K + kt * 16, U * 32, bar);
      }
    }
    return;  // no __syncthreads below this point involves the producer
  }

  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  for (int i = 0; i < steps; ++i) {
    const int slot = i % S;
    mbar_wait(smem_u32(full + slot), (i / S) & 1);
    const uint8_t* st = smem + slot * C::kStage;
    const uint4* wa = reinterpret_cast<const uint4*>(st) + warp * U * 32;
    const uint4* wb = reinterpret_cast<const uint4*>(st) + (WARPS + warp) * U * 32;
    const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(st + C::kW);
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const uint4 a = wa[u * 32 + lane];
      uint4 a2;
      if (HILO) a2 = wb[u * 32 + lane];
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const int tok = j * 8 + g;
        uint32_t b0 = 0u, b1 = 0u;
        if (tok < M) {
          const uint32_t* xp = reinterpret_cast<const uint32_t*>(xs + tok * C::kXRow + u * 16) + t;
          b0 = xp[0];
          b1 = xp[4];
        }
        mma16816(acc[j], a, b0, b1);
        if (HILO) mma16816(acc[j], a2, b0, b1);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(empty + slot));
  }

  const int row_tile = tile0 + warp;
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int feat = row_tile * 16 + g + 8 * (q >> 1), tok = j * 8 + 2 * t + (q & 1);
      if (tok >= M) continue;
      if (KS > 1) ws[((size_t)ks * M + tok) * N + feat] = acc[j][q];
      else if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = acc[j][q];
      else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(acc[j][q]);
    }
  if (KS == 1) return;
  // Split-K across CTAs: consumers only (named barrier 1, the producer warp has exited).
  __threadfence();
  asm volatile("bar.sync 1, %0;\n" :: "r"(WARPS * 32) : "memory");
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(cnt + blockIdx.x, 1) == KS - 1;
  asm volatile("bar.sync 1, %0;\n" :: "r"(WARPS * 32) : "memory");
  if (!last) return;
  __threadfence();
  const int rows = 16 * WARPS;
  for (int idx = threadIdx.x; idx < rows * M; idx += WARPS * 32) {
    const int feat = tile0 * 16 + idx % rows, tok = idx / rows;
    float sum = 0.f;
    for (int s_ = 0; s_ < KS; ++s_) sum += __ldcg(ws + ((size_t)s_ * M + tok) * N + feat);
    if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
    else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
  }
  if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

template <int NT, int WARPS, int U, int S, bool HILO>
void launch4(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws,
             torch::Tensor cnt, int M, int N, int K, int ksplit) {
  using C = V4<NT, WARPS, U, S, HILO>;
  auto kern = gemv_v4<NT, WARPS, U, S, HILO, HILO>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem);
    attr = true;
  }
  dim3 grid(N / (16 * WARPS), ksplit);
  kern<<<grid, (WARPS + 1) * 32, C::kSmem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(w.data_ptr()),
      reinterpret_cast<const uint4*>(w2.data_ptr()), out.data_ptr(), ws.data_ptr<float>(), cnt.data_ptr<int>(),
      M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemv4(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws,
           torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t nt, int64_t warps, int64_t u,
           int64_t s, int64_t ksplit, bool hilo) {
@@CASES4@@
  TORCH_CHECK(false, "no gemv4 instantiation for this (nt, warps, u, s, hilo)");
}

// ---------------- v2 + cluster reduce: split-K partials summed through distributed shared memory ----------------
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

template <int NT, int R, int WARPS, int U, bool HILO, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32)
gemv_frag_cl(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ w, const uint4* __restrict__ w2,
             void* __restrict__ out, int M, int N, int K) {
  cg::cluster_group cluster = cg::this_cluster();
  // grid.z tiles the tokens NT*8 at a time (the hi/lo pair stays in L2 across token tiles)
  const int tok0 = blockIdx.z * NT * 8;
  x += (size_t)tok0 * K;
  out = OUT_F32 ? (void*)(reinterpret_cast<float*>(out) + (size_t)tok0 * N)
                : (void*)(reinterpret_cast<__nv_bfloat16*>(out) + (size_t)tok0 * N);
  M = min(M - tok0, NT * 8);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int row_tile0 = blockIdx.x * R, ks = blockIdx.y, KS = gridDim.y;  // cluster spans the whole y extent
  const int KT = K >> 4;
  const int kt_per_warp = KT / KS / WARPS;
  const int kt0 = ks * (KT / KS) + warp * kt_per_warp;
  const int steps = kt_per_warp / U;

  float acc[R][NT][4];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  const uint32_t* xr[NT];
  bool tok_ok[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const int tok = j * 8 + g;
    tok_ok[j] = tok < M;
    xr[j] = reinterpret_cast<const uint32_t*>(x + (size_t)(tok_ok[j] ? tok : 0) * K) + t;
  }
  Stage<NT, R, U, HILO> s0, s1;
  if (steps > 0) load_stage(s0, w, w2, xr, tok_ok, KT, row_tile0, kt0, lane);
  for (int i = 0; i < steps; i += 2) {
    if (i + 1 < steps) load_stage(s1, w, w2, xr, tok_ok, KT, row_tile0, kt0 + (i + 1) * U, lane);
    compute_stage(s0, acc);
    if (i + 1 < steps) {
      if (i + 2 < steps) load_stage(s0, w, w2, xr, tok_ok, KT, row_tile0, kt0 + (i + 2) * U, lane);
      compute_stage(s1, acc);
    }
  }

  __shared__ float red[WARPS][R * NT * 4][32];
  __shared__ float part[R * NT * 4][32];  // this CTA's K-slice result, read by cluster rank 0
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) red[warp][(r * NT + j) * 4 + q][lane] = acc[r][j][q];
  __syncthreads();
  for (int e = threadIdx.x; e < R * NT * 4 * 32; e += WARPS * 32) {
    float sum = 0.f;
#pragma unroll
    for (int ww = 0; ww < WARPS; ++ww) sum += (&red[ww][0][0])[e];
    (&part[0][0])[e] = sum;
  }
  cluster.sync();
  {  // ranks split the elements; each issues its KS remote loads together
    const int rank = cluster.block_rank(), nel = R * NT * 4 * 32;
    for (int e = rank * WARPS * 32 + threadIdx.x; e < nel; e += KS * WARPS * 32) {
      float v[16];
#pragma unroll
      for (int rk = 0; rk < 16; ++rk) v[rk] = rk < KS ? cluster.map_shared_rank(&part[0][0], rk)[e] : 0.f;
      float sum = 0.f;
#pragma unroll
      for (int rk = 0; rk < 16; ++rk) sum += v[rk];
      const int l = e & 31, idx = e >> 5;
      const int q = idx & 3, j = (idx >> 2) % NT, r = (idx >> 2) / NT;
      const int feat = (row_tile0 + r) * 16 + (l >> 2) + 8 * (q >> 1), tok = j * 8 + 2 * (l & 3) + (q & 1);
      if (tok < M) {
        if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
        else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
      }
    }
  }
  cluster.sync();  // keep every rank's shared memory alive until rank 0 has read it
}

template <int NT, int R, int WARPS, int U, bool HILO>
void launch_cl(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int M, int N, int K, int ksplit) {
  auto kern = gemv_frag_cl<NT, R, WARPS, U, HILO, HILO>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attrs[1];
  cfg.gridDim = dim3(N / (16 * R), ksplit, (M + NT * 8 - 1) / (NT * 8));
  cfg.blockDim = dim3(WARPS * 32);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = 1;
  attrs[0].val.clusterDim.y = ksplit;
  attrs[0].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                     reinterpret_cast<const uint4*>(w.data_ptr()), reinterpret_cast<const uint4*>(w2.data_ptr()),
                     out.data_ptr(), M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemv_cl(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int64_t M, int64_t N, int64_t K,
             int64_t nt, int64_t r, int64_t warps, int64_t u, int64_t ksplit, bool hilo) {
@@CASES_CL@@
  TORCH_CHECK(false, "no gemv_cl instantiation for this (nt, r, warps, u, hilo)");
}

// ---------------- v5: lossless 12-bit BF16 weights (sign+mantissa byte, 4-bit exponent offset) ----------------
// Per 256-value block (one row tile x one k-tile, in fragment order): meta = base exponent (max - 15), or 255 for
// an escape block, read from the uncompressed fragment array instead. Bit-exact: every weight bit is preserved.
struct CzPtr {
  const uint2* sm;      // [tiles][KT][32] 8 sign/mantissa bytes per lane
  const uint32_t* ex;   // [tiles][KT][32] 8 exponent nibbles per lane
  const uint8_t* meta;  // [tiles][KT]
  const uint4* raw;     // [tiles][KT][32] uncompressed fragments (escape blocks only)
};

__device__ __forceinline__ uint32_t cz_pair(uint32_t smw, int b, uint32_t nibbyte, uint32_t base2) {
  const uint32_t x = __byte_perm(smw, 0, b | (4 << 4) | ((b + 1) << 8) | (4 << 12));
  const uint32_t t = ((x & 0x00800080u) << 8) | (x & 0x007F007Fu);
  const uint32_t ev = (nibbyte & 0xFu) | ((nibbyte >> 4) << 16);
  return t | (((ev + base2) & 0x00FF00FFu) << 7);
}

__device__ __forceinline__ uint4 cz_decode(uint2 sm, uint32_t ex, uint32_t base) {
  const uint32_t base2 = base | (base << 16);
  uint4 a;
  a.x = cz_pair(sm.x, 0, ex & 0xFF, base2);
  a.y = cz_pair(sm.x, 2, (ex >> 8) & 0xFF, base2);
  a.z = cz_pair(sm.y, 0, (ex >> 16) & 0xFF, base2);
  a.w = cz_pair(sm.y, 2, (ex >> 24) & 0xFF, base2);
  return a;
}

__device__ __forceinline__ uint2 ld_stream2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld_stream1(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

template <int NT, int R, int U, bool HILO>
struct CzStage {
  uint2 sm[R][U];
  uint32_t ex[R][U];
  uint32_t meta[R][U];
  uint2 sm2[HILO ? U : 1];
  uint32_t ex2[HILO ? U : 1];
  uint32_t meta2[HILO ? U : 1];
  uint32_t b[U][NT][2];
};

template <int NT, int R, int U, bool HILO>
__device__ __forceinline__ void cz_load(CzStage<NT, R, U, HILO>& st, const CzPtr& p, const CzPtr& p2,
                                        const uint32_t* const* xr, const bool* tok_ok, int KT, int row_tile0, int kt,
                                        int lane) {
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const size_t blk = (size_t)(row_tile0 + r) * KT + kt + u;
      st.sm[r][u] = ld_stream2(p.sm + blk * 32 + lane);
      st.ex[r][u] = ld_stream1(p.ex + blk * 32 + lane);
      st.meta[r][u] = __ldg(p.meta + blk);
    }
  if (HILO) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const size_t blk = (size_t)row_tile0 * KT + kt + u;
      st.sm2[u] = ld_stream2(p2.sm + blk * 32 + lane);
      st.ex2[u] = ld_stream1(p2.ex + blk * 32 + lane);
      st.meta2[u] = __ldg(p2.meta + blk);
    }
  }
#pragma unroll
  for (int u = 0; u < U; ++u)
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int k = (kt + u) * 8;
      st.b[u][j][0] = tok_ok[j] ? __ldg(xr[j] + k) : 0u;
      st.b[u][j][1] = tok_ok[j] ? __ldg(xr[j] + k + 4) : 0u;
    }
}

template <int NT, int R, int U, bool HILO>
__device__ __forceinline__ void cz_compute(const CzStage<NT, R, U, HILO>& st, const CzPtr& p, const CzPtr& p2,
                                           float (&acc)[R][NT][4], int KT, int row_tile0, int kt, int lane) {
#pragma unroll
  for (int u = 0; u < U; ++u)
#pragma unroll
    for (int r = 0; r < R; ++r) {
      uint4 a;
      if (st.meta[r][u] == 255u) a = ld_stream(p.raw + ((size_t)(row_tile0 + r) * KT + kt + u) * 32 + lane);
      else a = cz_decode(st.sm[r][u], st.ex[r][u], st.meta[r][u]);
#pragma unroll
      for (int j = 0; j < NT; ++j) mma16816(acc[r][j], a, st.b[u][j][0], st.b[u][j][1]);
      if (HILO) {
        uint4 a2;
        if (st.meta2[u] == 255u) a2 = ld_stream(p2.raw + ((size_t)row_tile0 * KT + kt + u) * 32 + lane);
        else a2 = cz_decode(st.sm2[u], st.ex2[u], st.meta2[u]);
#pragma unroll
        for (int j = 0; j < NT; ++j) mma16816(acc[r][j], a2, st.b[u][j][0], st.b[u][j][1]);
      }
    }
}

template <int NT, int R, int WARPS, int U, bool HILO, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32)
gemv_cz(const __nv_bfloat16* __restrict__ x, CzPtr p, CzPtr p2, void* __restrict__ out, float* __restrict__ ws,
        int* __restrict__ cnt, int M, int N, int K) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int row_tile0 = blockIdx.x * R, ks = blockIdx.y, KS = gridDim.y;
  const int KT = K >> 4;
  const int kt_per_warp = KT / KS / WARPS;
  const int kt0 = ks * (KT / KS) + warp * kt_per_warp;
  const int steps = kt_per_warp / U;
  float acc[R][NT][4];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  const uint32_t* xr[NT];
  bool tok_ok[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const int tok = j * 8 + g;
    tok_ok[j] = tok < M;
    xr[j] = reinterpret_cast<const uint32_t*>(x + (size_t)(tok_ok[j] ? tok : 0) * K) + t;
  }
  CzStage<NT, R, U, HILO> s0, s1;
  if (steps > 0) cz_load(s0, p, p2, xr, tok_ok, KT, row_tile0, kt0, lane);
  for (int i = 0; i < steps; i += 2) {
    if (i + 1 < steps) cz_load(s1, p, p2, xr, tok_ok, KT, row_tile0, kt0 + (i + 1) * U, lane);
    cz_compute(s0, p, p2, acc, KT, row_tile0, kt0 + i * U, lane);
    if (i + 1 < steps) {
      if (i + 2 < steps) cz_load(s0, p, p2, xr, tok_ok, KT, row_tile0, kt0 + (i + 2) * U, lane);
      cz_compute(s1, p, p2, acc, KT, row_tile0, kt0 + (i + 1) * U, lane);
    }
  }
  __shared__ float red[WARPS][R * NT * 4][32];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) red[warp][(r * NT + j) * 4 + q][lane] = acc[r][j][q];
  __syncthreads();
  for (int r = 0; r < R; ++r) {
    if ((r % WARPS) != warp) continue;
    const int row_tile = row_tile0 + r;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float sum = 0.f;
#pragma unroll
        for (int ww = 0; ww < WARPS; ++ww) sum += red[ww][(r * NT + j) * 4 + q][lane];
        const int feat = row_tile * 16 + g + 8 * (q >> 1), tok = j * 8 + 2 * t + (q & 1);
        if (tok >= M) continue;
        if (KS > 1) ws[((size_t)ks * M + tok) * N + feat] = sum;
        else if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
        else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
      }
  }
  if (KS == 1) return;
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(cnt + blockIdx.x, 1) == KS - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int rows = 16 * R;
  for (int idx = threadIdx.x; idx < rows * M; idx += WARPS * 32) {
    const int feat = row_tile0 * 16 + idx % rows, tok = idx / rows;
    float sum = 0.f;
    for (int s_ = 0; s_ < KS; ++s_) sum += __ldcg(ws + ((size_t)s_ * M + tok) * N + feat);
    if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
    else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
  }
  if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

static CzPtr cz_ptr(torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw) {
  return CzPtr{reinterpret_cast<const uint2*>(sm.data_ptr()), reinterpret_cast<const uint32_t*>(ex.data_ptr()),
               reinterpret_cast<const uint8_t*>(meta.data_ptr()), reinterpret_cast<const uint4*>(raw.data_ptr())};
}

template <int NT, int R, int WARPS, int U, bool HILO>
void launch_cz(torch::Tensor x, CzPtr p, CzPtr p2, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int M,
               int N, int K, int ksplit) {
  dim3 grid(N / (16 * R), ksplit);
  gemv_cz<NT, R, WARPS, U, HILO, HILO><<<grid, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), p, p2, out.data_ptr(), ws.data_ptr<float>(),
      cnt.data_ptr<int>(), M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemv_cz_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw,
                 torch::Tensor sm2, torch::Tensor ex2, torch::Tensor meta2, torch::Tensor raw2, torch::Tensor out,
                 torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t nt, int64_t r,
                 int64_t warps, int64_t u, int64_t ksplit, bool hilo) {
  const CzPtr p = cz_ptr(sm, ex, meta, raw), p2 = cz_ptr(sm2, ex2, meta2, raw2);
@@CASES_CZ@@
  TORCH_CHECK(false, "no gemv_cz instantiation for this (nt, r, warps, u, hilo)");
}

// ---------------- v5b: 12-bit weights, k-tile pairs per lane (16 B sign/mantissa + 8 B exponents) ----------------
// v5c decode: nibble of value j sits at bit 4*(j/2) + 16*(j%2) of the lane's exponent word, so a pair needs
// one byte_perm (sign/mantissa byte copied into both bytes of its half), one shift+and, one IMAD, one LOP3.
__device__ __forceinline__ uint32_t cz2_pair(uint32_t smw, int b, uint32_t exw, int p, uint32_t base7) {
  const uint32_t x = __byte_perm(smw, 0, b | (b << 4) | ((b + 1) << 8) | ((b + 1) << 12));
  const uint32_t ev7 = ((exw >> (4 * p)) & 0x000F000Fu) * 128u + base7;
  return (x & 0x807F807Fu) | ev7;
}

__device__ __forceinline__ uint4 cz2_decode(uint32_t sm0, uint32_t sm1, uint32_t ex, uint32_t base) {
  const uint32_t base7 = (base | (base << 16)) << 7;
  uint4 a;
  a.x = cz2_pair(sm0, 0, ex, 0, base7);
  a.y = cz2_pair(sm0, 2, ex, 1, base7);
  a.z = cz2_pair(sm1, 0, ex, 2, base7);
  a.w = cz2_pair(sm1, 2, ex, 3, base7);
  return a;
}

struct Cz2Ptr {
  const uint4* sm;      // [tiles][KT/2][32]: k-tiles 2p and 2p+1 (8 B each)
  const uint2* ex;      // [tiles][KT/2][32]: exponent nibbles for 2p and 2p+1
  const uint32_t* meta; // [tiles][KT/4]: base exponent bytes for 4 k-tiles (255 = escape)
  const uint4* raw;     // [tiles][KT][32]
};

template <int R, int U2, bool HILO>
struct Cz2Stage {
  uint4 sm[R][U2];
  uint2 ex[R][U2];
  uint32_t meta[R][(U2 + 1) / 2];
  uint4 sm2[HILO ? U2 : 1];
  uint2 ex2[HILO ? U2 : 1];
  uint32_t meta2[HILO ? (U2 + 1) / 2 : 1];
  uint32_t b[2 * U2][2];
};

template <int R, int U2, bool HILO>
__device__ __forceinline__ void cz2_load(Cz2Stage<R, U2, HILO>& st, const Cz2Ptr& p, const Cz2Ptr& p2,
                                         const uint32_t* xr, bool tok_ok, int KT, int row_tile0, int kt, int lane) {
  // kt is a multiple of 4 (stage = 2*U2 k-tiles, U2 even or the warp range is 4-aligned)
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const size_t rb = (size_t)(row_tile0 + r) * KT;
#pragma unroll
    for (int q = 0; q < U2; ++q) {
      st.sm[r][q] = ld_stream(p.sm + ((rb + kt) / 2 + q) * 32 + lane);
      const uint2* e = p.ex + ((rb + kt) / 2 + q) * 32 + lane;
      asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(st.ex[r][q].x), "=r"(st.ex[r][q].y) : "l"(e));
    }
#pragma unroll
    for (int q = 0; q < (U2 + 1) / 2; ++q) st.meta[r][q] = __ldg(p.meta + (rb + kt) / 4 + q);
  }
  if (HILO) {
    const size_t rb = (size_t)row_tile0 * KT;
#pragma unroll
    for (int q = 0; q < U2; ++q) {
      st.sm2[q] = ld_stream(p2.sm + ((rb + kt) / 2 + q) * 32 + lane);
      const uint2* e = p2.ex + ((rb + kt) / 2 + q) * 32 + lane;
      asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(st.ex2[q].x), "=r"(st.ex2[q].y) : "l"(e));
    }
#pragma unroll
    for (int q = 0; q < (U2 + 1) / 2; ++q) st.meta2[q] = __ldg(p2.meta + (rb + kt) / 4 + q);
  }
#pragma unroll
  for (int u = 0; u < 2 * U2; ++u) {
    const int k = (kt + u) * 8;
    st.b[u][0] = tok_ok ? __ldg(xr + k) : 0u;
    st.b[u][1] = tok_ok ? __ldg(xr + k + 4) : 0u;
  }
}

template <int R, int U2, bool HILO>
__device__ __forceinline__ void cz2_compute(const Cz2Stage<R, U2, HILO>& st, const Cz2Ptr& p, const Cz2Ptr& p2,
                                            float (&acc)[R][4], int KT, int row_tile0, int kt, int lane) {
#pragma unroll
  for (int u = 0; u < 2 * U2; ++u) {
    const int q = u >> 1, h = u & 1;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint32_t base = (st.meta[r][u >> 2] >> (8 * (u & 3))) & 0xFF;
      uint4 a;
      if (base == 255u) a = ld_stream(p.raw + ((size_t)(row_tile0 + r) * KT + kt + u) * 32 + lane);
      else a = h ? cz2_decode(st.sm[r][q].z, st.sm[r][q].w, st.ex[r][q].y, base)
                 : cz2_decode(st.sm[r][q].x, st.sm[r][q].y, st.ex[r][q].x, base);
      mma16816(acc[r], a, st.b[u][0], st.b[u][1]);
      if (HILO) {
        const uint32_t base2 = (st.meta2[u >> 2] >> (8 * (u & 3))) & 0xFF;
        uint4 a2;
        if (base2 == 255u) a2 = ld_stream(p2.raw + ((size_t)row_tile0 * KT + kt + u) * 32 + lane);
        else a2 = h ? cz2_decode(st.sm2[q].z, st.sm2[q].w, st.ex2[q].y, base2)
                    : cz2_decode(st.sm2[q].x, st.sm2[q].y, st.ex2[q].x, base2);
        mma16816(acc[r], a2, st.b[u][0], st.b[u][1]);
      }
    }
  }
}

// m <= 8 only (one n8 token tile). grid (N/(16R), KSPLIT).
template <int R, int WARPS, int U2, bool HILO, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32)
gemv_cz2(const __nv_bfloat16* __restrict__ x, Cz2Ptr p, Cz2Ptr p2, void* __restrict__ out, float* __restrict__ ws,
         int* __restrict__ cnt, int M, int N, int K) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int row_tile0 = blockIdx.x * R, ks = blockIdx.y, KS = gridDim.y;
  const int KT = K >> 4;
  const int kt_per_warp = KT / KS / WARPS;
  const int kt0 = ks * (KT / KS) + warp * kt_per_warp;
  const int steps = kt_per_warp / (2 * U2);
  float acc[R][4];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
  const bool tok_ok = g < M;
  const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + (size_t)(tok_ok ? g : 0) * K) + t;
  Cz2Stage<R, U2, HILO> s0, s1;
  if (steps > 0) cz2_load(s0, p, p2, xr, tok_ok, KT, row_tile0, kt0, lane);
  for (int i = 0; i < steps; i += 2) {
    if (i + 1 < steps) cz2_load(s1, p, p2, xr, tok_ok, KT, row_tile0, kt0 + (i + 1) * 2 * U2, lane);
    cz2_compute(s0, p, p2, acc, KT, row_tile0, kt0 + i * 2 * U2, lane);
    if (i + 1 < steps) {
      if (i + 2 < steps) cz2_load(s0, p, p2, xr, tok_ok, KT, row_tile0, kt0 + (i + 2) * 2 * U2, lane);
      cz2_compute(s1, p, p2, acc, KT, row_tile0, kt0 + (i + 1) * 2 * U2, lane);
    }
  }
  __shared__ float red[WARPS][R * 4][32];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int q = 0; q < 4; ++q) red[warp][r * 4 + q][lane] = acc[r][q];
  __syncthreads();
  for (int r = 0; r < R; ++r) {
    if ((r % WARPS) != warp) continue;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float sum = 0.f;
#pragma unroll
      for (int ww = 0; ww < WARPS; ++ww) sum += red[ww][r * 4 + q][lane];
      const int feat = (row_tile0 + r) * 16 + g + 8 * (q >> 1), tok = 2 * t + (q & 1);
      if (tok >= M) continue;
      if (KS > 1) ws[((size_t)ks * M + tok) * N + feat] = sum;
      else if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
      else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
    }
  }
  if (KS == 1) return;
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(cnt + blockIdx.x, 1) == KS - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int rows = 16 * R;
  for (int idx = threadIdx.x; idx < rows * M; idx += WARPS * 32) {
    const int feat = row_tile0 * 16 + idx % rows, tok = idx / rows;
    float sum = 0.f;
    for (int s_ = 0; s_ < KS; ++s_) sum += __ldcg(ws + ((size_t)s_ * M + tok) * N + feat);
    if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
    else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
  }
  if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

static Cz2Ptr cz2_ptr(torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw) {
  return Cz2Ptr{reinterpret_cast<const uint4*>(sm.data_ptr()), reinterpret_cast<const uint2*>(ex.data_ptr()),
                reinterpret_cast<const uint32_t*>(meta.data_ptr()), reinterpret_cast<const uint4*>(raw.data_ptr())};
}

template <int R, int WARPS, int U2, bool HILO>
void launch_cz2(torch::Tensor x, Cz2Ptr p, Cz2Ptr p2, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int M,
                int N, int K, int ksplit) {
  dim3 grid(N / (16 * R), ksplit);
  gemv_cz2<R, WARPS, U2, HILO, HILO><<<grid, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), p, p2, out.data_ptr(), ws.data_ptr<float>(),
      cnt.data_ptr<int>(), M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemv_cz2_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw,
                  torch::Tensor sm2, torch::Tensor ex2, torch::Tensor meta2, torch::Tensor raw2, torch::Tensor out,
                  torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t r, int64_t warps,
                  int64_t u2, int64_t ksplit, bool hilo) {
  const Cz2Ptr p = cz2_ptr(sm, ex, meta, raw), p2 = cz2_ptr(sm2, ex2, meta2, raw2);
@@CASES_CZ2@@
  TORCH_CHECK(false, "no gemv_cz2 instantiation for this (r, warps, u2, hilo)");
}

// ---------------- v6: persistent warp-level stream-K over 12-bit weights (m <= 8) ----------------
// Work unit = one row tile x 4 k-tiles. Units are split evenly over every warp in a grid of G CTAs, so no SM
// idles in a tail wave. A warp whose range covers only part of a tile adds its partial into ws (kept all-zero
// between calls) and bumps cnt[tile]; the last of the tile's contributors converts, writes out, re-zeroes ws
// and resets cnt, so a graph replay needs no memset.
__device__ __forceinline__ long long sk_owner(long long unit, long long GW, long long U) {
  return ((unit + 1) * GW + U - 1) / U - 1;
}

template <int WARPS, bool HILO, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32)
gemv_sk(const __nv_bfloat16* __restrict__ x, Cz2Ptr p, Cz2Ptr p2, void* __restrict__ out, float* __restrict__ ws,
        int* __restrict__ cnt, int M, int N, int K) {
  constexpr int U2 = 2;  // one unit = 2 k-tile pairs = 4 k-tiles = one stage
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int KT = K >> 4, UPT = KT / 4, tiles = N / 16;
  const long long U = (long long)tiles * UPT, GW = (long long)gridDim.x * WARPS;
  const long long gw = (long long)blockIdx.x * WARPS + warp;
  long long u = gw * U / GW;
  const long long u_end = (gw + 1) * U / GW;
  const bool tok_ok = g < M;
  const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + (size_t)(tok_ok ? g : 0) * K) + t;

  while (u < u_end) {
    const int tile = (int)(u / UPT);
    const long long seg_end = min(u_end, (long long)(tile + 1) * UPT);
    const int kt0 = (int)(u - (long long)tile * UPT) * 4;
    const int steps = (int)(seg_end - u);
    float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
    Cz2Stage<1, U2, HILO> s0, s1;
    cz2_load(s0, p, p2, xr, tok_ok, KT, tile, kt0, lane);
    for (int i = 0; i < steps; i += 2) {
      if (i + 1 < steps) cz2_load(s1, p, p2, xr, tok_ok, KT, tile, kt0 + (i + 1) * 4, lane);
      cz2_compute(s0, p, p2, acc, KT, tile, kt0 + i * 4, lane);
      if (i + 1 < steps) {
        if (i + 2 < steps) cz2_load(s0, p, p2, xr, tok_ok, KT, tile, kt0 + (i + 2) * 4, lane);
        cz2_compute(s1, p, p2, acc, KT, tile, kt0 + (i + 1) * 4, lane);
      }
    }
    const long long first = sk_owner((long long)tile * UPT, GW, U);
    const long long lastw = sk_owner((long long)(tile + 1) * UPT - 1, GW, U);
    if (first == lastw) {  // this warp covered the whole tile
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int feat = tile * 16 + g + 8 * (q >> 1), tok = 2 * t + (q & 1);
        if (tok < M) {
          if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = acc[0][q];
          else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(acc[0][q]);
        }
      }
    } else {
      float* wt = ws + (size_t)tile * 16 * M;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int row = g + 8 * (q >> 1), tok = 2 * t + (q & 1);
        if (tok < M) atomicAdd(wt + row * M + tok, acc[0][q]);
      }
      __threadfence();
      __syncwarp();
      int done = 0;
      if (lane == 0) done = atomicAdd(cnt + tile, 1) == (int)(lastw - first);
      done = __shfl_sync(0xffffffffu, done, 0);
      if (done) {
        __threadfence();
        for (int e = lane; e < 16 * M; e += 32) {
          const int row = e / M, tok = e % M;
          const float v = __ldcg(wt + e);
          wt[e] = 0.f;
          if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + tile * 16 + row] = v;
          else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + tile * 16 + row] = __float2bfloat16(v);
        }
        if (lane == 0) cnt[tile] = 0;
      }
    }
    u = seg_end;
  }
}

template <int WARPS, bool HILO>
void launch_sk(torch::Tensor x, Cz2Ptr p, Cz2Ptr p2, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int M,
               int N, int K, int grid) {
  gemv_sk<WARPS, HILO, HILO><<<grid, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), p, p2, out.data_ptr(), ws.data_ptr<float>(),
      cnt.data_ptr<int>(), M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemv_sk_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw,
                 torch::Tensor sm2, torch::Tensor ex2, torch::Tensor meta2, torch::Tensor raw2, torch::Tensor out,
                 torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t warps, int64_t grid,
                 bool hilo) {
  const Cz2Ptr p = cz2_ptr(sm, ex, meta, raw), p2 = cz2_ptr(sm2, ex2, meta2, raw2);
  // every warp must own >= 1 unit: an empty range would be counted as a contributor that never arrives
  const int64_t units = (N / 16) * (K / 64);
  grid = std::max<int64_t>(1, std::min<int64_t>(grid, units / warps));
  if (warps == 4 && !hilo) { launch_sk<4, false>(x, p, p2, out, ws, cnt, M, N, K, grid); return; }
  if (warps == 8 && !hilo) { launch_sk<8, false>(x, p, p2, out, ws, cnt, M, N, K, grid); return; }
  if (warps == 16 && !hilo) { launch_sk<16, false>(x, p, p2, out, ws, cnt, M, N, K, grid); return; }
  if (warps == 4 && hilo) { launch_sk<4, true>(x, p, p2, out, ws, cnt, M, N, K, grid); return; }
  if (warps == 8 && hilo) { launch_sk<8, true>(x, p, p2, out, ws, cnt, M, N, K, grid); return; }
  if (warps == 16 && hilo) { launch_sk<16, true>(x, p, p2, out, ws, cnt, M, N, K, grid); return; }
  TORCH_CHECK(false, "no gemv_sk instantiation");
}

// ---------------- v7: 12-bit weights with a per-warp cp.async ring (S stages in flight, no register staging) ----------------
__device__ __forceinline__ void cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpa8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpa4z(uint32_t dst, const void* src, bool ok) {  // zero-fill when !ok
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 4 : 0) : "memory");
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

template <int U2, bool HILO>
struct CaLayout {
  static constexpr int SM = 0, EX = U2 * 512, X = U2 * 768, META = U2 * 1280;
  static constexpr int SM2 = META + 16, EX2 = SM2 + U2 * 512, META2 = EX2 + U2 * 256;
  static constexpr int END = HILO ? META2 + 16 : META + 16;
  static constexpr int STAGE = (END + 127) / 128 * 128;
};

template <int WARPS, int U2, int S, bool HILO>
struct CaCfg {
  static constexpr int kRing = S * CaLayout<U2, HILO>::STAGE;
  static constexpr int kSmem = WARPS * kRing + WARPS * 4 * 32 * 4;
};

template <int WARPS, int U2, int S, bool HILO, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32)
gemv_cza(const __nv_bfloat16* __restrict__ x, Cz2Ptr p, Cz2Ptr p2, void* __restrict__ out, float* __restrict__ ws,
         int* __restrict__ cnt, int M, int N, int K) {
  using L = CaLayout<U2, HILO>;
  using C = CaCfg<WARPS, U2, S, HILO>;
  extern __shared__ __align__(128) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x, ks = blockIdx.y, KS = gridDim.y;
  const int KT = K >> 4;
  const int kt_per_warp = KT / KS / WARPS;
  const int kt0 = ks * (KT / KS) + warp * kt_per_warp;
  const int steps = kt_per_warp / (2 * U2);
  const bool tok_ok = g < M;
  const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + (size_t)(tok_ok ? g : 0) * K) + t;
  uint8_t* ring = smem + warp * C::kRing;
  const size_t rb = (size_t)tile * KT;

  auto issue = [&](int step) {
    if (step < steps) {
      uint8_t* st = ring + (step % S) * L::STAGE;
      const int kt = kt0 + step * 2 * U2;
#pragma unroll
      for (int q = 0; q < U2; ++q) {
        cpa16(smem_u32(st + L::SM + (q * 32 + lane) * 16), p.sm + ((rb + kt) / 2 + q) * 32 + lane);
        cpa8(smem_u32(st + L::EX + (q * 32 + lane) * 8), p.ex + ((rb + kt) / 2 + q) * 32 + lane);
        if (HILO) {
          cpa16(smem_u32(st + L::SM2 + (q * 32 + lane) * 16), p2.sm + ((rb + kt) / 2 + q) * 32 + lane);
          cpa8(smem_u32(st + L::EX2 + (q * 32 + lane) * 8), p2.ex + ((rb + kt) / 2 + q) * 32 + lane);
        }
      }
#pragma unroll
      for (int u = 0; u < 2 * U2; ++u) {
        cpa4z(smem_u32(st + L::X + (u * 32 + lane) * 8), xr + (kt + u) * 8, tok_ok);
        cpa4z(smem_u32(st + L::X + (u * 32 + lane) * 8 + 4), xr + (kt + u) * 8 + 4, tok_ok);
      }
      if (lane < (U2 + 1) / 2) {
        cpa4z(smem_u32(st + L::META + lane * 4), p.meta + (rb + kt) / 4 + lane, true);
        if (HILO) cpa4z(smem_u32(st + L::META2 + lane * 4), p2.meta + (rb + kt) / 4 + lane, true);
      }
    }
    cpa_commit();
  };

#pragma unroll
  for (int i = 0; i < S - 1; ++i) issue(i);
  float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
  for (int i = 0; i < steps; ++i) {
    issue(i + S - 1);
    cpa_wait<S - 1>();
    __syncwarp();
    const uint8_t* st = ring + (i % S) * L::STAGE;
    const int kt = kt0 + i * 2 * U2;
#pragma unroll
    for (int u = 0; u < 2 * U2; ++u) {
      const int q = u >> 1, h = u & 1;
      const uint4 smv = reinterpret_cast<const uint4*>(st + L::SM)[q * 32 + lane];
      const uint2 exv = reinterpret_cast<const uint2*>(st + L::EX)[q * 32 + lane];
      const uint2 bv = reinterpret_cast<const uint2*>(st + L::X)[u * 32 + lane];
      const uint32_t base = (reinterpret_cast<const uint32_t*>(st + L::META)[u >> 2] >> (8 * (u & 3))) & 0xFF;
      uint4 a;
      if (base == 255u) a = ld_stream(p.raw + (rb + kt + u) * 32 + lane);
      else a = h ? cz2_decode(smv.z, smv.w, exv.y, base) : cz2_decode(smv.x, smv.y, exv.x, base);
      mma16816(acc[0], a, bv.x, bv.y);
      if (HILO) {
        const uint4 smv2 = reinterpret_cast<const uint4*>(st + L::SM2)[q * 32 + lane];
        const uint2 exv2 = reinterpret_cast<const uint2*>(st + L::EX2)[q * 32 + lane];
        const uint32_t base2 = (reinterpret_cast<const uint32_t*>(st + L::META2)[u >> 2] >> (8 * (u & 3))) & 0xFF;
        uint4 a2;
        if (base2 == 255u) a2 = ld_stream(p2.raw + (rb + kt + u) * 32 + lane);
        else a2 = h ? cz2_decode(smv2.z, smv2.w, exv2.y, base2) : cz2_decode(smv2.x, smv2.y, exv2.x, base2);
        mma16816(acc[0], a2, bv.x, bv.y);
      }
    }
    __syncwarp();
  }
  cpa_wait<0>();

  float* red = reinterpret_cast<float*>(smem + WARPS * C::kRing);  // [WARPS][4][32]
#pragma unroll
  for (int q = 0; q < 4; ++q) red[(warp * 4 + q) * 32 + lane] = acc[0][q];
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float sum = 0.f;
#pragma unroll
      for (int ww = 0; ww < WARPS; ++ww) sum += red[(ww * 4 + q) * 32 + lane];
      const int feat = tile * 16 + g + 8 * (q >> 1), tok = 2 * t + (q & 1);
      if (tok >= M) continue;
      if (KS > 1) ws[((size_t)ks * M + tok) * N + feat] = sum;
      else if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
      else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
    }
  }
  if (KS == 1) return;
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(cnt + blockIdx.x, 1) == KS - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int idx = threadIdx.x; idx < 16 * M; idx += WARPS * 32) {
    const int feat = tile * 16 + idx % 16, tok = idx / 16;
    float sum = 0.f;
    for (int s_ = 0; s_ < KS; ++s_) sum += __ldcg(ws + ((size_t)s_ * M + tok) * N + feat);
    if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
    else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
  }
  if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

template <int WARPS, int U2, int S, bool HILO>
void launch_cza(torch::Tensor x, Cz2Ptr p, Cz2Ptr p2, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int M,
                int N, int K, int ksplit) {
  using C = CaCfg<WARPS, U2, S, HILO>;
  auto kern = gemv_cza<WARPS, U2, S, HILO, HILO>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem);
    attr = true;
  }
  dim3 grid(N / 16, ksplit);
  kern<<<grid, WARPS * 32, C::kSmem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), p, p2, out.data_ptr(), ws.data_ptr<float>(),
      cnt.data_ptr<int>(), M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemv_cza_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw,
                  torch::Tensor sm2, torch::Tensor ex2, torch::Tensor meta2, torch::Tensor raw2, torch::Tensor out,
                  torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t warps, int64_t u2,
                  int64_t s, int64_t ksplit, bool hilo) {
  const Cz2Ptr p = cz2_ptr(sm, ex, meta, raw), p2 = cz2_ptr(sm2, ex2, meta2, raw2);
@@CASES_CZA@@
  TORCH_CHECK(false, "no gemv_cza instantiation");
}

// ---------------- v8: 12-bit weights through bulk/TMA copies into per-warp rings, one producer thread ----------------
// Stage = one row tile x 4 k-tiles for one consumer warp: sm 1024 B + ex 512 B + meta 16 B (1-D bulk copies)
// and x as an 8-token x 64-column 2-D TMA box (128 B swizzle, OOB rows zero). Consumers decode A in registers,
// read B with ldmatrix, mma; a single elected producer lane issues 4 copies per stage.
#include <cuda.h>

__device__ __forceinline__ void tma_x(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}

template <int WARPS, int S>
struct TzCfg {
  static constexpr int kX = 1024, kW = 1024 + 512 + 16;
  static constexpr int kXRegion = WARPS * S * kX;              // 1024-aligned (smem base is 1024-aligned)
  static constexpr int kWRegion = WARPS * S * kW;
  static constexpr int kBars = 2 * WARPS * S * 8;
  static constexpr int kRed = WARPS * 4 * 32 * 4;
  static constexpr int kSmem = kXRegion + kWRegion + kBars + kRed + 1024;  // +1024: manual base alignment
};

template <int WARPS, int S>
__global__ void __launch_bounds__((WARPS + 1) * 32)
gemv_tz(const __grid_constant__ CUtensorMap xmap, Cz2Ptr p, const uint4* __restrict__ meta16,
        __nv_bfloat16* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt, int M, int N, int K) {
  using C = TzCfg<WARPS, S>;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint8_t* xreg = smem;
  uint8_t* wreg = smem + C::kXRegion;
  uint64_t* full = reinterpret_cast<uint64_t*>(wreg + C::kWRegion);
  uint64_t* empty = full + WARPS * S;
  float* red = reinterpret_cast<float*>(empty + WARPS * S);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x, ks = blockIdx.y, KS = gridDim.y;
  const int KT = K >> 4;
  const int kt_per_warp = KT / KS / WARPS;
  const int steps = kt_per_warp / 4;
  const size_t rb = (size_t)tile * KT;
  if (threadIdx.x == 0) {
    for (int i = 0; i < WARPS * S; ++i) { mbar_init_n(smem_u32(full + i), 1); mbar_init_n(smem_u32(empty + i), 1); }
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
  }
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  __syncthreads();

  if (warp == WARPS) {  // producer
    if (lane == 0) {
      for (int i = 0; i < steps; ++i) {
        const int slot = i % S;
        for (int w = 0; w < WARPS; ++w) {
          const int b = w * S + slot;
          if (i >= S) mbar_wait(smem_u32(empty + b), ((i / S) - 1) & 1);
          const uint32_t bar = smem_u32(full + b);
          mbar_expect(bar, C::kX + C::kW);
          const int kt = ks * (KT / KS) + w * kt_per_warp + i * 4;
          uint8_t* wst = wreg + b * C::kW;
          bulk_g2s(smem_u32(wst), p.sm + ((rb + kt) / 2) * 32, 1024, bar);
          bulk_g2s(smem_u32(wst + 1024), p.ex + ((rb + kt) / 2) * 32, 512, bar);
          bulk_g2s(smem_u32(wst + 1536), meta16 + (rb + kt) / 4, 16, bar);
          tma_x(smem_u32(xreg + b * C::kX), &xmap, kt * 16, 0, bar);
        }
      }
    }
    return;
  }

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int kt0 = ks * (KT / KS) + warp * kt_per_warp;
  for (int i = 0; i < steps; ++i) {
    const int slot = i % S, b = warp * S + slot;
    mbar_wait(smem_u32(full + b), (i / S) & 1);
    const uint8_t* wst = wreg + b * C::kW;
    const uint32_t xbase = smem_u32(xreg + b * C::kX);
    const uint32_t meta = *reinterpret_cast<const uint32_t*>(wst + 1536);
    const int kt = kt0 + i * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int q = u >> 1, h = u & 1;
      const uint4 smv = reinterpret_cast<const uint4*>(wst)[q * 32 + lane];
      const uint2 exv = reinterpret_cast<const uint2*>(wst + 1024)[q * 32 + lane];
      const uint32_t base = (meta >> (8 * u)) & 0xFF;
      uint4 a;
      if (base == 255u) a = ld_stream(p.raw + (rb + kt + u) * 32 + lane);
      else a = h ? cz2_decode(smv.z, smv.w, exv.y, base) : cz2_decode(smv.x, smv.y, exv.x, base);
      // B fragment: rows = tokens (lane & 7), 16-byte chunk = 2u + ((lane >> 3) & 1), swizzled by row
      const int row = lane & 7, chunk = 2 * u + ((lane >> 3) & 1);
      uint32_t b0, b1;
      ldsm_x2(b0, b1, xbase + row * 128 + ((chunk ^ row) * 16));
      mma16816(acc, a, b0, b1);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(empty + b));
  }

#pragma unroll
  for (int q = 0; q < 4; ++q) red[(warp * 4 + q) * 32 + lane] = acc[q];
  asm volatile("bar.sync 1, %0;\n" :: "r"(WARPS * 32) : "memory");
  if (warp == 0) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) sum += red[(w * 4 + q) * 32 + lane];
      const int feat = tile * 16 + g + 8 * (q >> 1), tok = 2 * t + (q & 1);
      if (tok >= M) continue;
      if (KS > 1) ws[((size_t)ks * M + tok) * N + feat] = sum;
      else out[(size_t)tok * N + feat] = __float2bfloat16(sum);
    }
  }
  if (KS == 1) return;
  __threadfence();
  asm volatile("bar.sync 1, %0;\n" :: "r"(WARPS * 32) : "memory");
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(cnt + blockIdx.x, 1) == KS - 1;
  asm volatile("bar.sync 1, %0;\n" :: "r"(WARPS * 32) : "memory");
  if (!last) return;
  __threadfence();
  for (int idx = threadIdx.x; idx < 16 * M; idx += WARPS * 32) {
    const int feat = tile * 16 + idx % 16, tok = idx / 16;
    float sum = 0.f;
    for (int s_ = 0; s_ < KS; ++s_) sum += __ldcg(ws + ((size_t)s_ * M + tok) * N + feat);
    out[(size_t)tok * N + feat] = __float2bfloat16(sum);
  }
  if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

template <int WARPS, int S>
void launch_tz(torch::Tensor x, Cz2Ptr p, torch::Tensor meta16, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
               int M, int N, int K, int ksplit) {
  using C = TzCfg<WARPS, S>;
  CUtensorMap xmap{};
  uint64_t size[2] = {(uint64_t)K, (uint64_t)M};
  uint64_t stride[1] = {(uint64_t)K * 2};
  uint32_t box[2] = {64, 8};
  uint32_t es[2] = {1, 1};
  TORCH_CHECK(cuTensorMapEncodeTiled(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), size, stride, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "x tensor map");
  auto kern = gemv_tz<WARPS, S>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem);
    attr = true;
  }
  dim3 grid(N / 16, ksplit);
  kern<<<grid, (WARPS + 1) * 32, C::kSmem, at::cuda::getCurrentCUDAStream()>>>(
      xmap, p, reinterpret_cast<const uint4*>(meta16.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      ws.data_ptr<float>(), cnt.data_ptr<int>(), M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemv_tz_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw,
                 torch::Tensor meta16, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N,
                 int64_t K, int64_t warps, int64_t s, int64_t ksplit) {
  const Cz2Ptr p = cz2_ptr(sm, ex, meta, raw);
@@CASES_TZ@@
  TORCH_CHECK(false, "no gemv_tz instantiation");
}

// ---------------- router GEMM for m >= 64: tokens on M, experts on N, hi + lo into one fp32 accumulator ----------------
// CTA tile 64 tokens x 32 experts; 4 warps each 32 tokens x 16 experts (2 x 2 mma tiles); x / hi / lo staged by a
// cp.async pipeline in padded shared memory (row stride 144 B: ldmatrix conflict-free); K split over a thread-block
// cluster (grid.y) and reduced through distributed shared memory by rank 0. No add pass, weights read once.
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cpa16z(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void mma_a(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int STAGES, int BK_ = 64>
struct RgCfg {
  static constexpr int BM = 64, BN = 32, BK = BK_, LD = BK + 8;  // bf16 elements per smem row
  static constexpr int kX = BM * LD * 2, kW = BN * LD * 2;
  static constexpr int kStage = kX + 2 * kW;
  static constexpr int kSmem = STAGES * kStage;
};

template <int STAGES, int BK_>
__global__ void __launch_bounds__(128)
router_gemm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ hi,
            const __nv_bfloat16* __restrict__ lo, float* __restrict__ out, int M, int N, int K) {
  using C = RgCfg<STAGES, BK_>;
  constexpr int CPR = C::BK / 8;  // 16-byte chunks per row
  cg::cluster_group cluster = cg::this_cluster();
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * C::BN, ks = blockIdx.y, KS = gridDim.y, m0 = blockIdx.z * C::BM;
  const int kper = K / KS, kbeg = ks * kper, chunks = kper / C::BK;

  auto issue = [&](int c) {
    if (c < chunks) {
      uint8_t* st = smem + (c % STAGES) * C::kStage;
      const int k0 = kbeg + c * C::BK;
#pragma unroll
      for (int i = 0; i < C::BM * CPR / 128; ++i) {  // x: 64 rows x CPR chunks of 16 B
        const int idx = tid + i * 128, r = idx / CPR, ch = idx % CPR;
        const bool ok = m0 + r < M;
        cpa16z(smem_u32(st + r * C::LD * 2 + ch * 16), x + (size_t)(ok ? m0 + r : 0) * K + k0 + ch * 8, ok);
      }
#pragma unroll
      for (int i = 0; i < C::BN * CPR / 128; ++i) {  // hi, lo: 32 rows x CPR chunks
        const int idx = tid + i * 128, r = idx / CPR, ch = idx % CPR;
        cpa16z(smem_u32(st + C::kX + r * C::LD * 2 + ch * 16), hi + (size_t)(n0 + r) * K + k0 + ch * 8, true);
        cpa16z(smem_u32(st + C::kX + C::kW + r * C::LD * 2 + ch * 16), lo + (size_t)(n0 + r) * K + k0 + ch * 8, true);
      }
    }
    cpa_commit();
  };

  float acc[2][2][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < 2; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
  const int wm = (warp & 1) * 32, wn = (warp >> 1) * 16;

#pragma unroll
  for (int c = 0; c < STAGES - 1; ++c) issue(c);
  for (int c = 0; c < chunks; ++c) {
    cpa_wait<STAGES - 2>();
    __syncthreads();
    issue(c + STAGES - 1);
    const uint8_t* st = smem + (c % STAGES) * C::kStage;
    const uint32_t xs = smem_u32(st), hs = smem_u32(st + C::kX), ls = smem_u32(st + C::kX + C::kW);
#pragma unroll
    for (int kk = 0; kk < C::BK; kk += 16) {
      uint32_t a[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        ldsm_x4(a[mi][0], a[mi][1], a[mi][2], a[mi][3],
                xs + ((wm + mi * 16 + (lane & 15)) * C::LD + kk + (lane >> 4) * 8) * 2);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const uint32_t off = ((wn + ni * 8 + (lane & 7)) * C::LD + kk + ((lane >> 3) & 1) * 8) * 2;
        uint32_t bh0, bh1, bl0, bl1;
        ldsm_x2(bh0, bh1, hs + off);
        ldsm_x2(bl0, bl1, ls + off);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma_a(acc[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], bh0, bh1);
          mma_a(acc[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], bl0, bl1);
        }
      }
    }
  }
  cpa_wait<0>();
  __syncthreads();
  float* part = reinterpret_cast<float*>(smem);  // [128 threads][16]
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int q = 0; q < 4; ++q) part[tid * 16 + (mi * 2 + ni) * 4 + q] = acc[mi][ni][q];
  cluster.sync();
  {  // every rank sums its own slice of the 16 per-thread elements; all KS remote loads issued before summing
    const int rank = cluster.block_rank(), per = (16 + KS - 1) / KS;
    for (int e = rank * per; e < min(16, (rank + 1) * per); ++e) {
      float v[16];
#pragma unroll
      for (int rk = 0; rk < 16; ++rk) v[rk] = rk < KS ? cluster.map_shared_rank(part, rk)[tid * 16 + e] : 0.f;
      float sum = 0.f;
#pragma unroll
      for (int rk = 0; rk < 16; ++rk) sum += v[rk];
      const int mi = e >> 3, ni = (e >> 2) & 1, q = e & 3;
      const int tok = m0 + wm + mi * 16 + g + 8 * (q >> 1), ex = n0 + wn + ni * 8 + 2 * t + (q & 1);
      if (tok < M) out[(size_t)tok * N + ex] = sum;
    }
  }
  cluster.sync();
}

template <int STAGES, int BK_>
void launch_rg(torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out, int M, int N, int K, int ks) {
  using C = RgCfg<STAGES, BK_>;
  auto kern = router_gemm<STAGES, BK_>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attrs[1];
  cfg.gridDim = dim3(N / C::BN, ks, (M + C::BM - 1) / C::BM);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = C::kSmem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = 1;
  attrs[0].val.clusterDim.y = ks;
  attrs[0].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                     reinterpret_cast<const __nv_bfloat16*>(hi.data_ptr()),
                     reinterpret_cast<const __nv_bfloat16*>(lo.data_ptr()), out.data_ptr<float>(), M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void router_gemm_run(torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out, int64_t M, int64_t N,
                     int64_t K, int64_t ks, int64_t stages) {
  if (stages == 3) { launch_rg<3, 64>(x, hi, lo, out, M, N, K, ks); return; }
  if (stages == 4) { launch_rg<4, 64>(x, hi, lo, out, M, N, K, ks); return; }
  if (stages == 6) { launch_rg<6, 64>(x, hi, lo, out, M, N, K, ks); return; }
  if (stages == 103) { launch_rg<3, 128>(x, hi, lo, out, M, N, K, ks); return; }
  if (stages == 104) { launch_rg<4, 128>(x, hi, lo, out, M, N, K, ks); return; }
  if (stages == 202) { launch_rg<2, 256>(x, hi, lo, out, M, N, K, ks); return; }
  if (stages == 203) { launch_rg<3, 256>(x, hi, lo, out, M, N, K, ks); return; }
  TORCH_CHECK(false, "router_gemm stages");
}

// v5d: cz2 with a 3-stage register pipeline (two stages in flight while one decodes), m <= 8, R = 1
template <int WARPS, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32)
gemv_cz3(const __nv_bfloat16* __restrict__ x, Cz2Ptr p, void* __restrict__ out, float* __restrict__ ws,
         int* __restrict__ cnt, int M, int N, int K) {
  constexpr int U2 = 2;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x, ks = blockIdx.y, KS = gridDim.y;
  const int KT = K >> 4;
  const int kt_per_warp = KT / KS / WARPS;
  const int kt0 = ks * (KT / KS) + warp * kt_per_warp;
  const int steps = kt_per_warp / 4;
  float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
  const bool tok_ok = g < M;
  const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + (size_t)(tok_ok ? g : 0) * K) + t;
  Cz2Stage<1, U2, false> s0, s1, s2;
  if (steps > 0) cz2_load(s0, p, p, xr, tok_ok, KT, tile, kt0, lane);
  if (steps > 1) cz2_load(s1, p, p, xr, tok_ok, KT, tile, kt0 + 4, lane);
  for (int i = 0; i < steps; i += 3) {
    if (i + 2 < steps) cz2_load(s2, p, p, xr, tok_ok, KT, tile, kt0 + (i + 2) * 4, lane);
    cz2_compute(s0, p, p, acc, KT, tile, kt0 + i * 4, lane);
    if (i + 1 < steps) {
      if (i + 3 < steps) cz2_load(s0, p, p, xr, tok_ok, KT, tile, kt0 + (i + 3) * 4, lane);
      cz2_compute(s1, p, p, acc, KT, tile, kt0 + (i + 1) * 4, lane);
    }
    if (i + 2 < steps) {
      if (i + 4 < steps) cz2_load(s1, p, p, xr, tok_ok, KT, tile, kt0 + (i + 4) * 4, lane);
      cz2_compute(s2, p, p, acc, KT, tile, kt0 + (i + 2) * 4, lane);
    }
  }
  __shared__ float red[WARPS][4][32];
#pragma unroll
  for (int q = 0; q < 4; ++q) red[warp][q][lane] = acc[0][q];
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) sum += red[w][q][lane];
      const int feat = tile * 16 + g + 8 * (q >> 1), tok = 2 * t + (q & 1);
      if (tok >= M) continue;
      if (KS > 1) ws[((size_t)ks * M + tok) * N + feat] = sum;
      else if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
      else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
    }
  }
  if (KS == 1) return;
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(cnt + blockIdx.x, 1) == KS - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int idx = threadIdx.x; idx < 16 * M; idx += WARPS * 32) {
    const int feat = tile * 16 + idx % 16, tok = idx / 16;
    float sum = 0.f;
    for (int s_ = 0; s_ < KS; ++s_) sum += __ldcg(ws + ((size_t)s_ * M + tok) * N + feat);
    if (OUT_F32) reinterpret_cast<float*>(out)[(size_t)tok * N + feat] = sum;
    else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + feat] = __float2bfloat16(sum);
  }
  if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

void gemv_cz3_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw,
                  torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t warps,
                  int64_t ksplit) {
  const Cz2Ptr p = cz2_ptr(sm, ex, meta, raw);
  dim3 grid(N / 16, ksplit);
  auto st = at::cuda::getCurrentCUDAStream();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  if (warps == 8) gemv_cz3<8, false><<<grid, 256, 0, st>>>(xp, p, out.data_ptr(), ws.data_ptr<float>(), cnt.data_ptr<int>(), M, N, K);
  else if (warps == 16) gemv_cz3<16, false><<<grid, 512, 0, st>>>(xp, p, out.data_ptr(), ws.data_ptr<float>(), cnt.data_ptr<int>(), M, N, K);
  else if (warps == 12) gemv_cz3<12, false><<<grid, 384, 0, st>>>(xp, p, out.data_ptr(), ws.data_ptr<float>(), cnt.data_ptr<int>(), M, N, K);
  else TORCH_CHECK(false, "gemv_cz3 warps");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemv(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws,
          torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t nt, int64_t r, int64_t warps,
          int64_t u, int64_t ksplit, bool hilo) {
@@CASES@@
  TORCH_CHECK(false, "no gemv instantiation for this (nt, r, warps, u, hilo)");
}
""".replace("@@CASES@@", "\n".join(
    "  if (nt == %d && r == %d && warps == %d && u == %d && hilo == %s) { launch<%d, %d, %d, %d, %s>"
    "(x, w, w2, out, ws, cnt, M, N, K, ksplit); return; }"
    % (nt, r, w, u, str(h).lower(), nt, r, w, u, str(h).lower()) for nt, r, w, u, h in _INST)).replace(
    "@@CASES3@@", "\n".join(
    "  if (nt == %d && r == %d && warps == %d && u == %d && s == %d && hilo == %s) { launch3<%d, %d, %d, %d, %d, %s>"
    "(x, w, w2, out, ws, cnt, M, N, K, ksplit); return; }"
    % (nt, r, w, u, st, str(h).lower(), nt, r, w, u, st, str(h).lower()) for nt, r, w, u, st, h in _INST3)).replace(
    "@@CASES4@@", "\n".join(
    "  if (nt == %d && warps == %d && u == %d && s == %d && hilo == %s) { launch4<%d, %d, %d, %d, %s>"
    "(x, w, w2, out, ws, cnt, M, N, K, ksplit); return; }"
    % (nt, w, u, st, str(h).lower(), nt, w, u, st, str(h).lower()) for nt, w, u, st, h in _INST4)).replace(
    "@@CASES_CL@@", "\n".join(
    "  if (nt == %d && r == %d && warps == %d && u == %d && hilo == %s) { launch_cl<%d, %d, %d, %d, %s>"
    "(x, w, w2, out, M, N, K, ksplit); return; }"
    % (nt, r, w, u, str(h).lower(), nt, r, w, u, str(h).lower()) for nt, r, w, u, h in _INSTCL)).replace(
    "@@CASES_CZ@@", "\n".join(
    "  if (nt == %d && r == %d && warps == %d && u == %d && hilo == %s) { launch_cz<%d, %d, %d, %d, %s>"
    "(x, p, p2, out, ws, cnt, M, N, K, ksplit); return; }"
    % (nt, r, w, u, str(h).lower(), nt, r, w, u, str(h).lower()) for nt, r, w, u, h in _INSTCZ)).replace(
    "@@CASES_CZ2@@", "\n".join(
    "  if (r == %d && warps == %d && u2 == %d && hilo == %s) { launch_cz2<%d, %d, %d, %s>"
    "(x, p, p2, out, ws, cnt, M, N, K, ksplit); return; }"
    % (r, w, u, str(h).lower(), r, w, u, str(h).lower()) for r, w, u, h in _INSTCZ2)).replace(
    "@@CASES_CZA@@", "\n".join(
    "  if (warps == %d && u2 == %d && s == %d && hilo == %s) { launch_cza<%d, %d, %d, %s>"
    "(x, p, p2, out, ws, cnt, M, N, K, ksplit); return; }"
    % (w, u, st, str(h).lower(), w, u, st, str(h).lower()) for w, u, st, h in _INSTCA)).replace(
    "@@CASES_TZ@@", "\n".join(
    "  if (warps == %d && s == %d) { launch_tz<%d, %d>(x, p, meta16, out, ws, cnt, M, N, K, ksplit); return; }"
    % (w, st, w, st) for w, st in _INSTTZ))

_CPP_DECL = ("void gemv(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws, "
             "torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t nt, int64_t r, int64_t warps, "
             "int64_t u, int64_t ksplit, bool hilo);\n"
             "void gemv3(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws, "
             "torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t nt, int64_t r, int64_t warps, "
             "int64_t u, int64_t s, int64_t ksplit, bool hilo);\n"
             "void gemv4(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws, "
             "torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t nt, int64_t warps, int64_t u, "
             "int64_t s, int64_t ksplit, bool hilo);\n"
             "void gemv_cl(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int64_t M, int64_t N, "
             "int64_t K, int64_t nt, int64_t r, int64_t warps, int64_t u, int64_t ksplit, bool hilo);\n"
             "void gemv_cz_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw, "
             "torch::Tensor sm2, torch::Tensor ex2, torch::Tensor meta2, torch::Tensor raw2, torch::Tensor out, "
             "torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t nt, int64_t r, "
             "int64_t warps, int64_t u, int64_t ksplit, bool hilo);\n"
             "void gemv_cz2_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw, "
             "torch::Tensor sm2, torch::Tensor ex2, torch::Tensor meta2, torch::Tensor raw2, torch::Tensor out, "
             "torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t r, int64_t warps, "
             "int64_t u2, int64_t ksplit, bool hilo);\n"
             "void gemv_sk_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw, "
             "torch::Tensor sm2, torch::Tensor ex2, torch::Tensor meta2, torch::Tensor raw2, torch::Tensor out, "
             "torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t warps, int64_t grid, bool hilo);\n"
             "void gemv_cza_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw, "
             "torch::Tensor sm2, torch::Tensor ex2, torch::Tensor meta2, torch::Tensor raw2, torch::Tensor out, "
             "torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t warps, int64_t u2, int64_t s, "
             "int64_t ksplit, bool hilo);\n"
             "void gemv_tz_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw, "
             "torch::Tensor meta16, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N, "
             "int64_t K, int64_t warps, int64_t s, int64_t ksplit);\n"
             "void router_gemm_run(torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out, int64_t M, "
             "int64_t N, int64_t K, int64_t ks, int64_t stages);\n"
             "void gemv_cz3_run(torch::Tensor x, torch::Tensor sm, torch::Tensor ex, torch::Tensor meta, torch::Tensor raw, "
             "torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t M, int64_t N, int64_t K, int64_t warps, "
             "int64_t ksplit);")
LAB_ENV_NOTES = []
_cu = None
try:
    from torch.utils.cpp_extension import load_inline as _load_inline
    _t0 = _time.time()
    _os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    _cu = bg_build(lambda: _load_inline("okc_gemv_frag18", cpp_sources=_CPP_DECL, cuda_sources=_CUDA_SRC,
                       functions=["gemv", "gemv3", "gemv4", "gemv_cl", "gemv_cz_run", "gemv_cz2_run", "gemv_sk_run", "gemv_cza_run", "gemv_tz_run",
                                  "router_gemm_run", "gemv_cz3_run"],
                       extra_ldflags=["-lcuda"],
                       extra_cuda_cflags=["-O3"], verbose=False))
    LAB_ENV_NOTES.append("cuda_compile %.0fs, %d+%d instantiations" % (_time.time() - _t0, len(_INST), len(_INST3)))
except Exception as _e:  # surface in the log, keep the run alive for the other variants
    LAB_ENV_NOTES.append("cuda_compile_error %s: %s" % (type(_e).__name__, str(_e)[-700:].replace("\n", " | ")))


def _repack(w):
    """[N, K] bf16 -> [N/16, K/16, 32, 8] in mma.m16n8k16 A-fragment order (lossless reorder)."""
    N, K = w.shape
    lane = torch.arange(32).view(32, 1)
    j = torch.arange(8).view(1, 8)
    r = lane // 4 + 8 * ((j // 2) % 2)
    c = (lane % 4) * 2 + (j % 2) + 8 * (j // 4)
    idx = (r * 16 + c).reshape(-1).to(w.device)
    t = w.view(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(N // 16, K // 16, 256)
    return t[:, :, idx].contiguous()


def _compress12(frag):
    """Lossless 12-bit form of packed fragments [T, KT, 32, 8] bf16 (see gemv_cz). Returns
    (sm uint8 [T,KT,32,8], ex int32 [T,KT,32], meta uint8 [T,KT], escape fraction)."""
    frag = frag.view(frag.shape[0], frag.shape[1], 32, 8)
    bits = frag.view(torch.int16).to(torch.int32) & 0xFFFF
    E = (bits >> 7) & 0xFF
    emax = E.amax(dim=(2, 3))
    base = (emax - 15).clamp_min(0)
    esc = (E < base[:, :, None, None]).any(dim=3).any(dim=2) | (emax == 255)
    meta = torch.where(esc, torch.full_like(base, 255), base).to(torch.uint8)
    sm = (((bits >> 8) & 0x80) | (bits & 0x7F)).to(torch.uint8)
    nib = (E - base[:, :, None, None]).clamp(0, 15)
    shifts = (torch.arange(8, device=frag.device) * 4).view(1, 1, 1, 8)
    ex = (nib << shifts).sum(dim=3).to(torch.int64)
    ex = torch.where(ex >= 2 ** 31, ex - 2 ** 32, ex).to(torch.int32)  # same bits, signed storage
    return sm.contiguous(), ex.contiguous(), meta.contiguous(), esc.float().mean().item()


def _nt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4


def _cu_fn(R, WARPS, U, KSPLIT):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
        m = x.shape[0]
        hilo = layer == "router"
        out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
        ws = torch.empty((KSPLIT, m, n) if KSPLIT > 1 else (1,), dtype=torch.float32, device=x.device)
        w = state["frag_router_hi"] if hilo else state["frag_" + layer]
        w2 = state["frag_router_lo"] if hilo else w
        _cu.gemv(x, w, w2, out, ws, state["cnt_cu"], m, n, k, _nt(m), R, WARPS, U, KSPLIT, hilo)
        return out
    fn.cfg = dict(R=R, WARPS=WARPS, U=U, KSPLIT=KSPLIT)
    return fn


for _r, _w, _u in sorted({(r, w, u) for _, r, w, u, _ in _INST}):
    for _ks in (1, 2, 4, 8):
        VARIANTS[f"cu_r{_r}_w{_w}_u{_u}_s{_ks}"] = _cu_fn(_r, _w, _u, _ks)

def _cb_fn(R, WARPS, U, S, KSPLIT):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
        m = x.shape[0]
        hilo = layer == "router"
        out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
        ws = torch.empty((KSPLIT, m, n) if KSPLIT > 1 else (1,), dtype=torch.float32, device=x.device)
        w = state["frag_router_hi"] if hilo else state["frag_" + layer]
        w2 = state["frag_router_lo"] if hilo else w
        _cu.gemv3(x, w, w2, out, ws, state["cnt_cu"], m, n, k, _nt(m), R, WARPS, U, S, KSPLIT, hilo)
        return out
    fn.cfg = dict(R=R, WARPS=WARPS, U=U, S=S, KSPLIT=KSPLIT, v3=True)
    return fn


def _pair_layout(sm, ex, meta):
    """v5b layout: per lane, k-tiles 2p and 2p+1 side by side (16 B sm, 8 B ex); meta as words of 4."""
    T, KT = meta.shape
    sm2 = sm.view(T, KT // 2, 2, 32, 8).permute(0, 1, 3, 2, 4).contiguous()
    # re-place nibbles: value j from bit 4j to bit 4*(j//2) + 16*(j%2) (the v5c decode layout)
    e64 = ex.to(torch.int64) & 0xFFFFFFFF
    j = torch.arange(8, device=ex.device)
    nib = (e64[..., None] >> (4 * j)) & 0xF
    exc = (nib << (4 * (j // 2) + 16 * (j % 2))).sum(dim=-1)
    exc = torch.where(exc >= 2 ** 31, exc - 2 ** 32, exc).to(torch.int32)
    ex2 = exc.view(T, KT // 2, 2, 32).permute(0, 1, 3, 2).contiguous()
    return sm2, ex2, meta.contiguous()


# Above this escape fraction the 12-bit stream reads more than it saves (measured: 4.5% still wins,
# 18% loses to the uncompressed kernel), so the layer falls back to the uncompressed kernel.
CZ_MAX_ESCAPE = 0.08


def _cz_fallback(data, state):
    """True when this layer's 12-bit form escapes too often to pay off (weights unlike the judge's)."""
    layer = data["config"]["layer"]
    if layer == "router":
        return max(state["cz_esc_router_hi"], state["cz_esc_router_lo"]) > CZ_MAX_ESCAPE
    return state["cz_esc_" + layer] > CZ_MAX_ESCAPE


def _cz2_fn(R, WARPS, U2, KSPLIT):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
        m = x.shape[0]
        hilo = layer == "router"
        if _cz_fallback(data, state):
            alt = "cu_r1_w8_u4_s8" if hilo else "cu_r1_w8_u8_s1"
            return VARIANTS[alt if applicable(alt, cfg) else "sglang"](data, state)
        out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
        ws = torch.empty((KSPLIT, m, n) if KSPLIT > 1 else (1,), dtype=torch.float32, device=x.device)
        a = state["cz2_router_hi" if hilo else "cz2_" + layer]
        b = state["cz2_router_lo"] if hilo else a
        _cu.gemv_cz2_run(x, *a, *b, out, ws, state["cnt_cu"], m, n, k, R, WARPS, U2, KSPLIT, hilo)
        return out
    fn.cfg = dict(R=R, WARPS=WARPS, U2=U2, KSPLIT=KSPLIT, cz2=True)
    return fn


for _r, _w, _u2 in sorted({(r, w, u) for r, w, u, _ in _INSTCZ2}):
    for _ks in (1, 2, 4, 8, 16):
        VARIANTS[f"cy_r{_r}_w{_w}_p{_u2}_s{_ks}"] = _cz2_fn(_r, _w, _u2, _ks)


def _sk_fn(WARPS, CTAS_PER_SM):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
        m = x.shape[0]
        hilo = layer == "router"
        out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
        a = state["cz2_router_hi" if hilo else "cz2_" + layer]
        b = state["cz2_router_lo"] if hilo else a
        _cu.gemv_sk_run(x, *a, *b, out, state["sk_ws"], state["sk_cnt"], m, n, k, WARPS, _NUM_SMS * CTAS_PER_SM, hilo)
        return out
    fn.cfg = dict(WARPS=WARPS, CPS=CTAS_PER_SM, sk=True)
    return fn


_NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 132
for _w, _c in ((4, 2), (4, 4), (8, 1), (8, 2), (16, 1), (8, 3), (4, 6)):
    VARIANTS[f"sk_w{_w}_c{_c}"] = _sk_fn(_w, _c)


def _ca_fn(WARPS, U2, S, KSPLIT):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
        m = x.shape[0]
        hilo = layer == "router"
        out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
        ws = torch.empty((KSPLIT, m, n) if KSPLIT > 1 else (1,), dtype=torch.float32, device=x.device)
        a = state["cz2_router_hi" if hilo else "cz2_" + layer]
        b = state["cz2_router_lo"] if hilo else a
        _cu.gemv_cza_run(x, *a, *b, out, ws, state["cnt_cu"], m, n, k, WARPS, U2, S, KSPLIT, hilo)
        return out
    fn.cfg = dict(WARPS=WARPS, U2=U2, S=S, KSPLIT=KSPLIT, ca=True)
    return fn


for _w, _u2, _st in sorted({(w, u, st) for w, u, st, _ in _INSTCA}):
    for _ks in (1, 2, 4, 8, 16):
        VARIANTS[f"ca_w{_w}_p{_u2}_s{_st}_k{_ks}"] = _ca_fn(_w, _u2, _st, _ks)


def _tz_fn(WARPS, S, KSPLIT):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
        m = x.shape[0]
        if _cz_fallback(data, state):
            return VARIANTS["cu_r1_w8_u8_s1" if applicable("cu_r1_w8_u8_s1", cfg) else "sglang"](data, state)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        ws = torch.empty((KSPLIT, m, n) if KSPLIT > 1 else (1,), dtype=torch.float32, device=x.device)
        sm, ex, meta, raw = state["cz2_" + layer]
        _cu.gemv_tz_run(x, sm, ex, meta, raw, state["meta16_" + layer], out, ws, state["cnt_cu"], m, n, k, WARPS, S,
                        KSPLIT)
        return out
    fn.cfg = dict(WARPS=WARPS, S=S, KSPLIT=KSPLIT, tz=True)
    return fn


for _w, _st in _INSTTZ:
    for _ks in (1, 2, 4):
        VARIANTS[f"tz_w{_w}_s{_st}_k{_ks}"] = _tz_fn(_w, _st, _ks)


def _rg_fn(KS, STAGES):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        out = torch.empty((x.shape[0], cfg["n"]), dtype=torch.float32, device=x.device)
        _cu.router_gemm_run(x, state["router_hi"], state["router_lo"], out, x.shape[0], cfg["n"], cfg["k"], KS, STAGES)
        return out
    fn.cfg = dict(KS=KS, STAGES=STAGES, rg=True)
    return fn


for _ks in (4, 8, 16):
    for _st in (4, 103, 104, 202, 203):  # 1xx: BK 128, 2xx: BK 256
        VARIANTS[f"rg_k{_ks}_st{_st}"] = _rg_fn(_ks, _st)


def _c3_fn(WARPS, KSPLIT):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
        m = x.shape[0]
        if _cz_fallback(data, state):
            return VARIANTS["cu_r1_w8_u8_s1" if applicable("cu_r1_w8_u8_s1", cfg) else "sglang"](data, state)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        ws = torch.empty((KSPLIT, m, n) if KSPLIT > 1 else (1,), dtype=torch.float32, device=x.device)
        _cu.gemv_cz3_run(x, *state["cz2_" + layer], out, ws, state["cnt_cu"], m, n, k, WARPS, KSPLIT)
        return out
    fn.cfg = dict(WARPS=WARPS, KSPLIT=KSPLIT, c3=True)
    return fn


for _w in (8, 12, 16):
    for _ks in (1, 2, 4):
        VARIANTS[f"c3_w{_w}_k{_ks}"] = _c3_fn(_w, _ks)


def _cz_fn(R, WARPS, U, KSPLIT):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
        m = x.shape[0]
        hilo = layer == "router"
        out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
        ws = torch.empty((KSPLIT, m, n) if KSPLIT > 1 else (1,), dtype=torch.float32, device=x.device)
        a = state["cz_router_hi" if hilo else "cz_" + layer]
        b = state["cz_router_lo"] if hilo else a
        _cu.gemv_cz_run(x, *a, *b, out, ws, state["cnt_cu"], m, n, k, _nt(m), R, WARPS, U, KSPLIT, hilo)
        return out
    fn.cfg = dict(R=R, WARPS=WARPS, U=U, KSPLIT=KSPLIT, cz=True)
    return fn


for _r, _w, _u in sorted({(r, w, u) for _, r, w, u, _ in _INSTCZ}):
    for _ks in (1, 2, 4, 8, 16):
        VARIANTS[f"cz_r{_r}_w{_w}_u{_u}_s{_ks}"] = _cz_fn(_r, _w, _u, _ks)


def _cl_fn(R, WARPS, U, KSPLIT):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
        m = x.shape[0]
        hilo = layer == "router"
        out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
        w = state["frag_router_hi"] if hilo else state["frag_" + layer]
        w2 = state["frag_router_lo"] if hilo else w
        _cu.gemv_cl(x, w, w2, out, m, n, k, min(_nt(m), 4) if m <= 32 else 4, R, WARPS, U, KSPLIT, hilo)
        return out
    fn.cfg = dict(R=R, WARPS=WARPS, U=U, KSPLIT=KSPLIT, cl=True)
    return fn


for _r, _w, _u in sorted({(r, w, u) for _, r, w, u, _ in _INSTCL}):
    for _ks in (2, 4, 8, 16):
        VARIANTS[f"cl_r{_r}_w{_w}_u{_u}_k{_ks}"] = _cl_fn(_r, _w, _u, _ks)


def _v4_fn(WARPS, U, S, KSPLIT):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
        m = x.shape[0]
        hilo = layer == "router"
        out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
        ws = torch.empty((KSPLIT, m, n) if KSPLIT > 1 else (1,), dtype=torch.float32, device=x.device)
        w = state["frag_router_hi"] if hilo else state["frag_" + layer]
        w2 = state["frag_router_lo"] if hilo else w
        _cu.gemv4(x, w, w2, out, ws, state["cnt_cu"], m, n, k, _nt(m), WARPS, U, S, KSPLIT, hilo)
        return out
    fn.cfg = dict(WARPS=WARPS, U=U, S=S, KSPLIT=KSPLIT, v4=True)
    return fn


for _w, _u, _s in sorted({(w, u, st) for _, w, u, st, _ in _INST4}):
    for _ks in (1, 2, 4, 8, 16, 32):
        VARIANTS[f"c4_w{_w}_u{_u}_s{_s}_k{_ks}"] = _v4_fn(_w, _u, _s, _ks)

for _r, _w, _u, _s in sorted({(r, w, u, st) for _, r, w, u, st, _ in _INST3}):
    for _ks in (1, 2, 4, 8):
        VARIANTS[f"cb_r{_r}_w{_w}_u{_u}_s{_s}_k{_ks}"] = _cb_fn(_r, _w, _u, _s, _ks)

SWEEP = ["sglang", "torch_mm", "tri_n32_k256_s2", "rt_hilo_n16_k128_s8"] + [
    v for v in VARIANTS if v.startswith(("cu_r1_w8", "cu_r2_w8"))]

_prepare_triton = prepare


def prepare(weights):
    state = _prepare_triton(weights)
    if _cu is not None:
        for name in ("qkv_gate", "o", "pooler", "unpooler"):
            state["frag_" + name] = _repack(state[name])
        state["frag_router_hi"] = _repack(state["router_hi"])
        state["frag_router_lo"] = _repack(state["router_lo"])
        state["cnt_cu"] = torch.zeros(1 << 12, dtype=torch.int32, device=weights["router"].device)
        for name in ("qkv_gate", "o", "pooler", "unpooler", "router_hi", "router_lo"):
            frag = state["frag_" + name]
            sm, ex, meta, esc = _compress12(frag)
            state["cz_" + name] = (sm, ex, meta, frag)
            state["cz2_" + name] = (*_pair_layout(sm, ex, meta), frag)
            LAB_ENV_NOTES.append("cz %s escape blocks %.2f%%" % (name, 100 * esc))
            state["cz_esc_" + name] = esc
            T_, KT_ = meta.shape
            m16 = torch.zeros((T_, KT_ // 4, 16), dtype=torch.uint8, device=meta.device)
            m16[:, :, :4] = meta.view(T_, KT_ // 4, 4)
            state["meta16_" + name] = m16.contiguous()
        # stream-K workspace: must stay all-zero between calls (the kernel restores it)
        state["sk_ws"] = torch.zeros(8192 * 16 * 8, dtype=torch.float32, device=weights["router"].device)
        state["sk_cnt"] = torch.zeros(8192, dtype=torch.int32, device=weights["router"].device)
    return state


_applicable_triton = applicable


def applicable(name, cfg):
    if name.startswith("c3_"):
        c = VARIANTS[name].cfg
        kt = cfg["k"] // 16
        return (_cu is not None and cfg["m"] <= 8 and cfg["layer"] != "router" and kt % (c["KSPLIT"] * c["WARPS"]) == 0
                and (kt // c["KSPLIT"] // c["WARPS"]) % 4 == 0 and kt // c["KSPLIT"] // c["WARPS"] >= 8)
    if name.startswith("rg_"):
        c = VARIANTS[name].cfg
        return (_cu is not None and cfg["layer"] == "router" and cfg["m"] >= 16 and cfg["n"] % 32 == 0
                and cfg["k"] % (c["KS"] * (64 << (c["STAGES"] // 100))) == 0
                and cfg["k"] // c["KS"] // (64 << (c["STAGES"] // 100)) >= c["STAGES"] % 100 - 1)
    if not name.startswith(("cu_", "cb_", "c4_", "cl_", "cz_", "cy_", "sk_", "ca_", "tz_")):
        return _applicable_triton(name, cfg)
    if _cu is None:
        return False
    c = VARIANTS[name].cfg
    hilo = cfg["layer"] == "router"
    if c.get("cl") and cfg["m"] > 32:  # token-tiled cluster kernel (router only past 32 tokens)
        kt, tiles = cfg["k"] // 16, cfg["n"] // 16
        return (hilo and (4, c["R"], c["WARPS"], c["U"], True) in _INSTCL and tiles % c["R"] == 0
                and kt % c["KSPLIT"] == 0 and (kt // c["KSPLIT"]) % (c["WARPS"] * c["U"]) == 0)
    if cfg["m"] > 32:
        return False
    if c.get("sk"):
        return cfg["m"] <= 8 and cfg["k"] % 64 == 0
    if c.get("tz"):
        kt = cfg["k"] // 16
        return (cfg["m"] <= 8 and not hilo and kt % (c["KSPLIT"] * c["WARPS"]) == 0
                and (kt // c["KSPLIT"] // c["WARPS"]) % 4 == 0 and kt // c["KSPLIT"] // c["WARPS"] >= 4)
    if c.get("ca"):
        kt = cfg["k"] // 16
        if cfg["m"] > 8 or (c["WARPS"], c["U2"], c["S"], hilo) not in _INSTCA or kt % (c["KSPLIT"] * c["WARPS"]):
            return False
        per_warp = kt // c["KSPLIT"] // c["WARPS"]
        # meta words cover 4 k-tiles: the stage start must stay 4-aligned (U2 = 1 needs an even step count)
        return per_warp % (2 * c["U2"]) == 0 and per_warp % 4 == 0 and per_warp // (2 * c["U2"]) >= 1
    if c.get("cz2"):
        kt, tiles = cfg["k"] // 16, cfg["n"] // 16
        per_warp = kt // c["KSPLIT"] // c["WARPS"] if kt % c["KSPLIT"] == 0 else 0
        return (cfg["m"] <= 8 and (c["R"], c["WARPS"], c["U2"], hilo) in _INSTCZ2 and tiles % c["R"] == 0
                and per_warp > 0 and kt % (c["KSPLIT"] * c["WARPS"]) == 0
                and per_warp % (2 * c["U2"]) == 0 and per_warp % 4 == 0)
    if c.get("cz"):
        kt, tiles = cfg["k"] // 16, cfg["n"] // 16
        return ((_nt(cfg["m"]), c["R"], c["WARPS"], c["U"], hilo) in _INSTCZ and tiles % c["R"] == 0
                and kt % c["KSPLIT"] == 0 and (kt // c["KSPLIT"]) % (c["WARPS"] * c["U"]) == 0)
    if c.get("cl"):
        kt, tiles = cfg["k"] // 16, cfg["n"] // 16
        return ((_nt(cfg["m"]), c["R"], c["WARPS"], c["U"], hilo) in _INSTCL and tiles % c["R"] == 0
                and kt % c["KSPLIT"] == 0 and (kt // c["KSPLIT"]) % (c["WARPS"] * c["U"]) == 0)
    if c.get("v4"):
        kt, tiles = cfg["k"] // 16, cfg["n"] // 16
        return ((_nt(cfg["m"]), c["WARPS"], c["U"], c["S"], hilo) in _INST4 and tiles % c["WARPS"] == 0
                and kt % c["KSPLIT"] == 0 and (kt // c["KSPLIT"]) % c["U"] == 0
                and tiles // c["WARPS"] * c["KSPLIT"] <= 4096)
    if c.get("v3"):
        if (_nt(cfg["m"]), c["R"], c["WARPS"], c["U"], c["S"], hilo) not in _INST3:
            return False
    elif (_nt(cfg["m"]), c["R"], c["WARPS"], c["U"], hilo) not in _INST:
        return False
    kt, tiles = cfg["k"] // 16, cfg["n"] // 16
    return (tiles % c["R"] == 0 and kt % c["KSPLIT"] == 0
            and (kt // c["KSPLIT"]) % (c["WARPS"] * c["U"]) == 0)




# ---- cuBLASLt: every heuristic algorithm per shape, timed the judge's way ----
# cuBLAS's own GEMM kernel already streams near the H200's practical bandwidth; what costs time
# is the algorithm its heuristic picks (often split-K plus a separate reduce kernel). Asking for
# the whole candidate list and timing each under graph replay with a cold L2 lets the measurement
# choose instead of the heuristic. The pick happens in prepare(), as an autotuner would.
_LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <vector>

static cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) TORCH_CHECK(cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
  return h;
}

struct LtShape {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
  std::vector<cublasLtMatmulHeuristicResult_t> algos;
};

static std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, bool>, LtShape>& lt_cache() {
  static std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, bool>, LtShape> m;
  return m;
}

// out[M, N] = x[M, K] @ w[N, K]^T, i.e. column-major C(N x M) = W^T(N x K) B(K x M): "TN".
static LtShape& lt_shape(int64_t M, int64_t N, int64_t K, int64_t ws_bytes, bool f32 = false) {
  auto key = std::make_tuple(M, N, K, ws_bytes, f32);
  auto& cache = lt_cache();
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  LtShape s;
  cublasLtMatmulDescCreate(&s.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatrixLayoutCreate(&s.a, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&s.b, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&s.c, f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t wsb = (uint64_t)ws_bytes;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
  s.algos.resize(64);
  int n = 0;
  cublasLtMatmulAlgoGetHeuristic(lt_handle(), s.op, s.a, s.b, s.c, s.c, pref, 64, s.algos.data(), &n);
  s.algos.resize(n);
  cublasLtMatmulPreferenceDestroy(pref);
  return cache.emplace(key, s).first->second;
}

int64_t lt_count(int64_t M, int64_t N, int64_t K, int64_t ws_bytes) {
  return (int64_t)lt_shape(M, N, K, ws_bytes).algos.size();
}

int64_t lt_count32(int64_t M, int64_t N, int64_t K, int64_t ws_bytes) {
  return (int64_t)lt_shape(M, N, K, ws_bytes, true).algos.size();
}

// FP32-output GEMM with beta: the router as out = x hi^T, then out += x lo^T (no separate add kernel).
void lt_mm32(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t idx, double beta_) {
  const int64_t M = x.size(0), K = x.size(1), N = out.size(1);
  auto& s = lt_shape(M, N, K, ws.numel(), true);
  TORCH_CHECK(idx < (int64_t)s.algos.size(), "lt algo index out of range");
  const float alpha = 1.f, beta = (float)beta_;
  auto st = cublasLtMatmul(lt_handle(), s.op, &alpha, w.data_ptr(), s.a, x.data_ptr(), s.b, &beta,
                           out.data_ptr(), s.c, out.data_ptr(), s.c, &s.algos[idx].algo, ws.data_ptr(),
                           ws.numel(), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul (f32 out) failed: ", (int)st);
}

// splitK count of algo idx (1 = no split): for reporting what the timing chose.
int64_t lt_splitk(int64_t M, int64_t N, int64_t K, int64_t ws_bytes, int64_t idx) {
  auto& s = lt_shape(M, N, K, ws_bytes);
  int32_t v = 1;
  size_t w = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&s.algos[idx].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &v, sizeof(v), &w);
  return v;
}

void lt_mm(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t idx) {
  const int64_t M = x.size(0), K = x.size(1), N = out.size(1);
  auto& s = lt_shape(M, N, K, ws.numel());
  TORCH_CHECK(idx < (int64_t)s.algos.size(), "lt algo index out of range");
  const float alpha = 1.f, beta = 0.f;
  auto st = cublasLtMatmul(lt_handle(), s.op, &alpha, w.data_ptr(), s.a, x.data_ptr(), s.b, &beta,
                           out.data_ptr(), s.c, out.data_ptr(), s.c, &s.algos[idx].algo, ws.data_ptr(),
                           ws.numel(), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed: ", (int)st);
}
"""
_LT_DECL = ("int64_t lt_count(int64_t M, int64_t N, int64_t K, int64_t ws_bytes);\n"
            "int64_t lt_splitk(int64_t M, int64_t N, int64_t K, int64_t ws_bytes, int64_t idx);\n"
            "void lt_mm(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t idx);")
_LT_WS = 32 << 20
_lt = None
try:
    _t0 = _time.time()
    # Host-only code: compiled as C++ (nvcc's front end crashed on std::map<std::tuple> in a .cu).
    _lt = bg_build(lambda: _load_inline("okc_lt_algos3", cpp_sources=_LT_SRC, functions=["lt_count", "lt_splitk", "lt_mm", "lt_count32", "lt_mm32"],
                       with_cuda=True, extra_ldflags=["-lcublasLt"], verbose=False))
    LAB_ENV_NOTES.append("lt_compile %.0fs" % (_time.time() - _t0))
except Exception as _e:
    _LT_ERR_FULL = str(_e)
    LAB_ENV_NOTES.append("lt_compile_error %s: %s" % (type(_e).__name__, str(_e)[-700:].replace("\n", " | ")))

_LT_N = 24


def _lt_fn(idx):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        w = state[cfg["layer"]][: cfg["n"]]
        out = torch.empty((x.shape[0], cfg["n"]), dtype=torch.bfloat16, device=x.device)
        _lt.lt_mm(x, w, out, state["lt_ws"], idx)
        return out
    fn.cfg = dict(idx=idx)
    return fn


for _i in range(_LT_N):
    VARIANTS[f"lt_{_i}"] = _lt_fn(_i)
SWEEP += [f"lt_{_i}" for _i in range(_LT_N)]


def _ltr_fn(i_hi, i_lo):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        out = torch.empty((x.shape[0], cfg["n"]), dtype=torch.float32, device=x.device)
        _lt.lt_mm32(x, state["router_hi"], out, state["lt_ws"], i_hi, 0.0)
        _lt.lt_mm32(x, state["router_lo"], out, state["lt_ws"], i_lo, 1.0)
        return out
    fn.cfg = dict(i_hi=i_hi, i_lo=i_lo)
    return fn


for _i in range(8):
    VARIANTS[f"ltr_{_i}"] = _ltr_fn(_i, _i)


def _ltc_fn(idx):
    """Router: one cuBLASLt GEMM over the stacked [hi; lo] weight (n = 512, fp32 out), algorithm idx, then add."""
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        n = cfg["n"]
        both = torch.empty((x.shape[0], 2 * n), dtype=torch.float32, device=x.device)
        _lt.lt_mm32(x, state["router_hilo"], both, state["lt_ws"], idx, 0.0)
        return both[:, :n] + both[:, n:]
    fn.cfg = dict(i_hi=idx, i_lo=idx, stacked=True)
    return fn


for _i in range(12):
    VARIANTS[f"ltc_{_i}"] = _ltc_fn(_i)
SWEEP += [v for v in VARIANTS if v.startswith(("cl_", "cy_r1_w16", "rg_"))]

_prepare_cu = prepare


def prepare(weights):
    state = _prepare_cu(weights)
    if _lt is not None:
        state["lt_ws"] = torch.empty(_LT_WS, dtype=torch.uint8, device=weights["router"].device)
        state["router_hilo"] = torch.cat([state["router_hi"], state["router_lo"]]).contiguous()
        _lt_notes()
    return state


_applicable_cu = applicable


def applicable(name, cfg):
    if name.startswith("ltc_"):
        return (_lt is not None and cfg["layer"] == "router" and cfg["m"] > 32
                and VARIANTS[name].cfg["i_hi"] < _lt.lt_count32(cfg["m"], 2 * cfg["n"], cfg["k"], _LT_WS))
    if name.startswith("ltr_"):
        return (_lt is not None and cfg["layer"] == "router"
                and VARIANTS[name].cfg["i_hi"] < _lt.lt_count32(cfg["m"], cfg["n"], cfg["k"], _LT_WS))
    if not name.startswith("lt_"):
        return _applicable_cu(name, cfg)
    if _lt is None or cfg["layer"] == "router":
        return False
    return VARIANTS[name].cfg["idx"] < _lt.lt_count(cfg["m"], cfg["n"], cfg["k"], _LT_WS)


def _lt_notes():
    try:
        LAB_ENV_NOTES.extend(lt_report())
    except Exception as e:
        LAB_ENV_NOTES.append("lt_report_error %s" % e)


def lt_report():
    """Which heuristic slots exist per shape and their split-K counts (printed by the bench)."""
    out = []
    for layer, (n, k) in _N.items():
        if layer == "router":
            continue
        for m in (1, 8, 16, 32, 128, 256):
            nn = 1024 if layer == "unpooler" and m <= 8 else n
            c = _lt.lt_count(m, nn, k, _LT_WS)
            out.append("%s:%d n=%d sk=%s" % (layer, m, c, "".join(str(min(_lt.lt_splitk(m, nn, k, _LT_WS, i), 9)) for i in range(c))))
    return out




# ---- DeepGEMM's Hopper BF16 GEMM (persistent, TMA + WGMMA, small-M tiles; in the image) ----
try:
    import deep_gemm as _dg
except Exception as _e:
    _dg = None
    LAB_ENV_NOTES.append("deep_gemm import failed: %s" % _e)


def _dg_nt(data, state):
    x, cfg = data["x"], data["config"]
    w = state[cfg["layer"]][: cfg["n"]]
    out = torch.empty((x.shape[0], cfg["n"]), dtype=torch.bfloat16, device=x.device)
    _dg.bf16_gemm_nt(x, w, out)
    return out


_dg_nt.cfg = {}
VARIANTS["dg_nt"] = _dg_nt
SWEEP.append("dg_nt")
_applicable_lt = applicable


def applicable(name, cfg):
    if name == "dg_nt":
        return _dg is not None and cfg["layer"] != "router"
    return _applicable_lt(name, cfg)




# ---- TensorRT-LLM tinygemm2, vendored (Apache-2.0, NVIDIA; header kept verbatim below) ----
# Small-batch BF16 GEMM: 16 weight rows x 8 tokens per CTA, 2-D TMA boxes for weights and
# activations from 8 producer warps into a deep shared-memory ring (STAGES x UNROLL), 4 consumer
# warps on mma.sync splitting K inside the CTA, PDL launch. We add only a launcher that sweeps
# STAGES / UNROLL, and pass a zero bias (exact: acc + 0).
_TG_KERNEL = r"""/*
 * Copyright (c) 2025-2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "cuda_bf16.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <vector>

#include "cuda_pipeline.h"
#include <cuda.h>
#include <cuda/barrier>
#include <cuda/std/utility>
#include <cuda_runtime.h>

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;
namespace ptx = cuda::ptx;

#define gpuErrChk(ans)                                                                                                 \
    {                                                                                                                  \
        gpuAssert((ans), __FILE__, __LINE__);                                                                          \
    }

inline void gpuAssert(cudaError_t code, char const* file, int line, bool abort = true)
{
    if (code != cudaSuccess)
    {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort)
            exit(code);
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ uint64_t gclock64()
{
    unsigned long long int rv;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(rv));
    return rv;
}

__device__ void ldmatrix(__nv_bfloat16 rv[2], uint32_t smem_ptr)
{
    int dst;
    asm volatile("ldmatrix.sync.aligned.x1.m8n8.shared.b16 {%0}, [%1];\n" : "=r"(dst) : "r"(smem_ptr));
    int* rvi = reinterpret_cast<int*>(&rv[0]);
    rvi[0] = dst;
}

__device__ void ldmatrix2(__nv_bfloat16 rv[4], uint32_t smem_ptr)
{
    int x, y;
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(x), "=r"(y) : "r"(smem_ptr));

    int* rvi = reinterpret_cast<int*>(&rv[0]);
    rvi[0] = x;
    rvi[1] = y;
}

__device__ void ldmatrix4(__nv_bfloat16 rv[8], uint32_t smem_ptr)
{
    int x, y, z, w;
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                 : "r"(smem_ptr));
    int* rvi = reinterpret_cast<int*>(&rv[0]);
    rvi[0] = x;
    rvi[1] = y;
    rvi[2] = z;
    rvi[3] = w;
}

__device__ void HMMA_1688(float d[4], __nv_bfloat16 a[4], __nv_bfloat16 b[2], float c[4])
{

    uint32_t const* A = reinterpret_cast<uint32_t const*>(&a[0]);
    uint32_t const* B = reinterpret_cast<uint32_t const*>(&b[0]);
    float const* C = reinterpret_cast<float const*>(&c[0]);
    float* D = reinterpret_cast<float*>(&d[0]);

    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=f"(D[0]), "=f"(D[1]), "=f"(D[2]), "=f"(D[3])
        : "r"(A[0]), "r"(A[1]), "r"(B[0]), "f"(C[0]), "f"(C[1]), "f"(C[2]), "f"(C[3]));
}

__device__ void HMMA_16816(float d[4], __nv_bfloat16 a[8], __nv_bfloat16 b[4], float c[4])
{
    uint32_t const* A = reinterpret_cast<uint32_t const*>(&a[0]);
    uint32_t const* B = reinterpret_cast<uint32_t const*>(&b[0]);
    float const* C = reinterpret_cast<float const*>(&c[0]);
    float* D = reinterpret_cast<float*>(&d[0]);

    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(D[0]), "=f"(D[1]), "=f"(D[2]), "=f"(D[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "f"(C[0]), "f"(C[1]), "f"(C[2]), "f"(C[3]));
}

__device__ void bar_wait(uint32_t bar_ptr, int phase)
{
    asm volatile(
        "{\n"
        ".reg .pred                P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1                       bra.uni DONE;\n"
        "bra.uni                   LAB_WAIT;\n"
        "DONE:\n"
        "}\n" ::"r"(bar_ptr),
        "r"(phase));
}

__device__ bool bar_try_wait(uint32_t bar_ptr, int phase)
{
    uint32_t success;
#ifdef INTERNAL
    asm volatile(".pragma \"set knob DontInsertYield\";\n" : : : "memory");
#endif
    asm volatile(
        "{\n\t"
        ".reg .pred P1; \n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2; \n\t"
        "selp.b32 %0, 1, 0, P1; \n\t"
        "}"
        : "=r"(success)
        : "r"(bar_ptr), "r"(phase));
    return success;
}

__device__ uint32_t elect_one_sync()
{
    uint32_t pred = 0;
    uint32_t laneid = 0;
    asm volatile(
        "{\n"
        ".reg .b32 %%rx;\n"
        ".reg .pred %%px;\n"
        "     elect.sync %%rx|%%px, %2;\n"
        "@%%px mov.s32 %1, 1;\n"
        "     mov.s32 %0, %%rx;\n"
        "}\n"
        : "+r"(laneid), "+r"(pred)
        : "r"(0xFFFFFFFF));
    return pred;
}
#endif

struct Profile
{
    uint64_t start;
    uint64_t weight_load_start;
    uint64_t act_load_start;
    uint64_t compute_start;
    uint64_t complete;
};

template <int WARP_TILE_M, int TILE_M, int TILE_N, int TILE_K, int STAGES, int STAGE_UNROLL, bool PROFILE>
__global__ __launch_bounds__(384, 1) void tinygemm_kernel(__nv_bfloat16* output, __nv_bfloat16* weights,
    __nv_bfloat16* activations, __nv_bfloat16* bias, int M, int N, int K,
    const __grid_constant__ CUtensorMap weight_map, const __grid_constant__ CUtensorMap activation_map,
    Profile* profile = nullptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)

    if (PROFILE && threadIdx.x == 0 && blockIdx.y == 0)
        profile[blockIdx.x].start = gclock64();

    extern __shared__ __align__(128) char smem[];

    __nv_bfloat16* sh_weights = (__nv_bfloat16*) &smem[0];
    __nv_bfloat16* sh_activations
        = (__nv_bfloat16*) &smem[STAGES * STAGE_UNROLL * TILE_M * TILE_K * sizeof(__nv_bfloat16)];

#pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ barrier bar_wt_ready[STAGES];
    __shared__ barrier bar_act_ready[STAGES];
    __shared__ barrier bar_data_consumed[STAGES];

    __shared__ float4 reduction_buffer[128 * (TILE_N / 8)];

    __shared__ nv_bfloat16 sh_bias[TILE_M];

    if (threadIdx.x == 0)
    {
        for (int i = 0; i < STAGES; i++)
        {
            init(&bar_wt_ready[i], 1);
            init(&bar_act_ready[i], 1);
            init(&bar_data_consumed[i], 32);
        }
        ptx::fence_proxy_async(ptx::space_shared);
        asm volatile("prefetch.tensormap [%0];" : : "l"(reinterpret_cast<uint64_t>(&weight_map)) : "memory");
        asm volatile("prefetch.tensormap [%0];" : : "l"(reinterpret_cast<uint64_t>(&activation_map)) : "memory");
    }
    __syncthreads();

    // int warp_id = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    int phase = 0;

    int mib = blockIdx.x * TILE_M;
    int ni = blockIdx.y * TILE_N;

    // okc modification: TILE_N may be 8, 16 or 32 tokens; weights stream once for all of them.
    constexpr int NT = TILE_N / 8;
    float accum[NT][4];
    for (int j = 0; j < NT; j++)
        for (int i = 0; i < 4; i++)
            accum[j][i] = 0.f;

    int const K_LOOPS_DMA = (K + 4 * TILE_K * STAGE_UNROLL - 1) / (4 * (TILE_K * STAGE_UNROLL));
    int const K_LOOPS_COMPUTE = K_LOOPS_DMA;

    // Data loading thread
    if (warp_id >= 4 && elect_one_sync())
    {
        int stage = warp_id % 4;

        bool weight_warp = warp_id < 8;
        if (!weight_warp)
        {
            cudaGridDependencySynchronize();
        }

        for (int ki = 0; ki < K_LOOPS_DMA; ki++)
        {

            int k = (ki * 4 + (warp_id % 4)) * TILE_K * STAGE_UNROLL;

            uint64_t desc_ptr_wt = reinterpret_cast<uint64_t>(&weight_map);
            uint64_t desc_ptr_act = reinterpret_cast<uint64_t>(&activation_map);

            uint32_t bar_ptr_wt = __cvta_generic_to_shared(&bar_wt_ready[stage]);
            uint32_t bar_ptr_act = __cvta_generic_to_shared(&bar_act_ready[stage]);
            int bytes_wt = TILE_M * TILE_K * sizeof(__nv_bfloat16);
            int bytes_act = TILE_N * TILE_K * sizeof(__nv_bfloat16);

            bar_wait(__cvta_generic_to_shared(&bar_data_consumed[stage]), phase ^ 1);

            if (weight_warp)
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                             :
                             : "r"(bar_ptr_wt), "r"(STAGE_UNROLL * bytes_wt));
            if (!weight_warp)
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                             :
                             : "r"(bar_ptr_act), "r"(STAGE_UNROLL * bytes_act));

            if (PROFILE && blockIdx.y == 0 && ki == 0 && weight_warp)
                profile[blockIdx.x].weight_load_start = gclock64();
            if (PROFILE && blockIdx.y == 0 && ki == 0 && !weight_warp)
                profile[blockIdx.x].act_load_start = gclock64();

            for (int i = 0; i < STAGE_UNROLL; i++)
            {
                uint32_t smem_ptr_wt
                    = __cvta_generic_to_shared(&sh_weights[(stage * STAGE_UNROLL + i) * TILE_M * TILE_K]);
                uint32_t crd0 = k + i * TILE_K;
                uint32_t crd1 = mib;
                if (weight_warp)
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3,%4}], "
                        "[%2];"
                        :
                        : "r"(smem_ptr_wt), "l"(desc_ptr_wt), "r"(bar_ptr_wt), "r"(crd0), "r"(crd1)
                        : "memory");

                uint32_t smem_ptr_act
                    = __cvta_generic_to_shared(&sh_activations[(stage * STAGE_UNROLL + i) * TILE_N * TILE_K]);
                crd0 = k + i * TILE_K;
                crd1 = ni;
                if (!weight_warp)
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3,%4}], "
                        "[%2];"
                        :
                        : "r"(smem_ptr_act), "l"(desc_ptr_act), "r"(bar_ptr_act), "r"(crd0), "r"(crd1)
                        : "memory");
            }

            stage += 4;
            if (stage >= STAGES)
            {
                stage = warp_id % 4;
                phase ^= 1;
            }
        }
        // Wait for pending loads to be consumed before exiting, to avoid race
        for (int i = 0; i < (STAGES / 4) - 1; i++)
        {
            bar_wait(__cvta_generic_to_shared(&bar_data_consumed[stage]), phase ^ 1);
            stage += 4;
            if (stage >= STAGES)
            {
                stage = warp_id % 4;
                phase ^= 1;
            }
        }
    }
    // Compute threads
    else if (warp_id < 4)
    {

        // Sneak the bias load into the compute warps since they're just waiting for stuff anyway
        if (threadIdx.x < TILE_M)
            sh_bias[threadIdx.x] = bias[mib + threadIdx.x];

        int stage = warp_id;

        int phase = 0;
        int lane_id_div8 = lane_id / 8;
        int lane_id_mod8 = lane_id % 8;

        int lane_row_offset_wt = (lane_id_div8 % 2) ? 8 : 0;
        int lane_col_offset_wt = (lane_id_div8 / 2) ? 1 : 0;

        int row_wt = lane_id_mod8 + lane_row_offset_wt;
        int row_act = lane_id_mod8;

        int row_offset_wt = (reinterpret_cast<uintptr_t>(sh_weights) / 128) % 8;
        // int row_offset_act = (reinterpret_cast <uintptr_t>(ptr_act)/128)%8;
        // assert(row_offset_wt==row_offset_act);
        int row_offset_act = row_offset_wt;

        uint32_t bar_ptr_wt = __cvta_generic_to_shared(&bar_wt_ready[stage]);
        uint32_t bar_ptr_act = __cvta_generic_to_shared(&bar_act_ready[stage]);

        bool weight_ready = bar_try_wait(bar_ptr_wt, phase);
        bool act_ready = bar_try_wait(bar_ptr_act, phase);

#pragma unroll 2
        for (int ki = 0; ki < K_LOOPS_COMPUTE; ki++)
        {

            int next_stage = stage + 4;
            int next_phase = phase;
            if (next_stage >= STAGES)
            {
                next_stage = warp_id;
                next_phase ^= 1;
            }

            while (!weight_ready || !act_ready)
            {
                weight_ready = bar_try_wait(__cvta_generic_to_shared(&bar_wt_ready[stage]), phase);
                act_ready = bar_try_wait(__cvta_generic_to_shared(&bar_act_ready[stage]), phase);
            }

            if (PROFILE && blockIdx.y == 0 && threadIdx.x == 0 && ki == 0)
                profile[blockIdx.x].compute_start = gclock64();

            if (ki + 1 < K_LOOPS_COMPUTE)
            {
                weight_ready = bar_try_wait(__cvta_generic_to_shared(&bar_wt_ready[next_stage]), next_phase);
                act_ready = bar_try_wait(__cvta_generic_to_shared(&bar_act_ready[next_stage]), next_phase);
            }

#pragma unroll
            for (int su = 0; su < STAGE_UNROLL; su++)
            {
                __nv_bfloat16* ptr_weights = &sh_weights[(stage * STAGE_UNROLL + su) * TILE_M * TILE_K];
                __nv_bfloat16* ptr_act = &sh_activations[(stage * STAGE_UNROLL + su) * TILE_N * TILE_K];

#pragma unroll
                for (int kii = 0; kii < TILE_K / 16; kii++)
                {

                    __nv_bfloat16 a[8];
                    __nv_bfloat16 b[4];

                    int col = 2 * kii + lane_col_offset_wt;
                    int col_sw = ((row_wt + row_offset_wt) % 8) ^ col;

                    ldmatrix4(a, __cvta_generic_to_shared(&ptr_weights[row_wt * TILE_K + col_sw * 8]));

                    col = 2 * kii + lane_id_div8;
                    col_sw = ((row_act + row_offset_act) % 8) ^ col;

#pragma unroll
                    for (int j = 0; j < NT; j++)
                    {
                        ldmatrix2(b, __cvta_generic_to_shared(&ptr_act[(8 * j + row_act) * TILE_K + 8 * col_sw]));
                        HMMA_16816(accum[j], a, b, accum[j]);
                    }
#ifdef DEBUG
                    printf("Thread %d: Row: %d, col: %d, col_sw: %d row offset: %d\n", threadIdx.x, row_act, col,
                        col_sw, row_offset_act);
                    printf("Thread %d: a: %f %f %f %f, b: %f %f accum: %f %f %f %f\n", threadIdx.x,
                        __bfloat162float(a[0]), __bfloat162float(a[1]), __bfloat162float(a[2]), __bfloat162float(a[3]),
                        __bfloat162float(b[0]), __bfloat162float(b[1]), accum[0], accum[1], accum[2], accum[3]);
#endif
                }
            }

            uint32_t bar_c = __cvta_generic_to_shared(&bar_data_consumed[stage]);
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(bar_c));

            stage = next_stage;
            phase = next_phase;
        }

        for (int j = 0; j < NT; j++)
        {
            float4 accum4;
            accum4.x = accum[j][0];
            accum4.y = accum[j][1];
            accum4.z = accum[j][2];
            accum4.w = accum[j][3];
            reduction_buffer[j * 128 + threadIdx.x] = accum4;
        }

        __syncthreads();

        if (threadIdx.x == 0) // one thread per block suffices according to official code examples
        {
            cudaTriggerProgrammaticLaunchCompletion();
        }

        if (warp_id == 0)
        {

            int mi = mib + warp_id * WARP_TILE_M;
            int tm = mi + lane_id / 4;
            float bias_lo = __bfloat162float(sh_bias[tm - mib]);
            float bias_hi = __bfloat162float(sh_bias[tm + 8 - mib]);
            for (int j = 0; j < NT; j++)
            {
                int tn = ni + 8 * j + 2 * (lane_id % 4);
                float4 accum1 = reduction_buffer[j * 128 + 32 + threadIdx.x];
                float4 accum2 = reduction_buffer[j * 128 + 64 + threadIdx.x];
                float4 accum3 = reduction_buffer[j * 128 + 96 + threadIdx.x];
                float r0 = accum[j][0] + accum1.x + accum2.x + accum3.x;
                float r1 = accum[j][1] + accum1.y + accum2.y + accum3.y;
                float r2 = accum[j][2] + accum1.z + accum2.z + accum3.z;
                float r3 = accum[j][3] + accum1.w + accum2.w + accum3.w;
                if (tn < N && tm < M)
                    output[tn * M + tm] = __float2bfloat16(r0 + bias_lo);
                if (tn + 1 < N && tm < M)
                    output[(tn + 1) * M + tm] = __float2bfloat16(r1 + bias_lo);
                if (tn < N && tm + 8 < M)
                    output[tn * M + tm + 8] = __float2bfloat16(r2 + bias_hi);
                if (tn + 1 < N && tm + 8 < M)
                    output[(tn + 1) * M + tm + 8] = __float2bfloat16(r3 + bias_hi);
            }

            if (PROFILE && blockIdx.y == 0 && threadIdx.x == 0)
                profile[blockIdx.x].complete = gclock64();
        }
    }
#endif // end if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
}
"""

_TG_LAUNCH = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

template <int TILE_N, int STAGES, int UNROLL>
void tg_launch(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor bias) {
  constexpr int TILE_M = 16, TILE_K = 64;
  const int batch = x.size(0), in_f = x.size(1), out_f = out.size(1);
  CUtensorMap wmap{}, amap{};
  uint64_t size[2] = {(uint64_t)in_f, (uint64_t)out_f};
  uint64_t stride[1] = {(uint64_t)in_f * sizeof(__nv_bfloat16)};
  uint32_t box[2] = {TILE_K, TILE_M};
  uint32_t es[2] = {1, 1};
  TORCH_CHECK(cuTensorMapEncodeTiled(&wmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, w.data_ptr(), size, stride, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "weight tensor map");
  size[1] = batch;
  box[1] = TILE_N;
  TORCH_CHECK(cuTensorMapEncodeTiled(&amap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), size, stride, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "activation tensor map");
  const int smem = STAGES * UNROLL * (TILE_M * TILE_K * 2 + TILE_N * TILE_K * 2);
  auto kern = tinygemm_kernel<16, TILE_M, TILE_N, TILE_K, STAGES, UNROLL, false>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attrs[1];
  cfg.gridDim = dim3((out_f + TILE_M - 1) / TILE_M, (batch + TILE_N - 1) / TILE_N);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, (__nv_bfloat16*)out.data_ptr(), (__nv_bfloat16*)w.data_ptr(),
                     (__nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)bias.data_ptr(), out_f, batch, in_f, wmap, amap,
                     (Profile*)nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void tg(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor bias, int64_t tile_n, int64_t stages,
        int64_t unroll) {
@@TG_CASES@@
  TORCH_CHECK(false, "no tinygemm2 instantiation for stages/unroll");
}
"""
# (TILE_N, STAGES, UNROLL); shared memory = STAGES*UNROLL*(2048 + TILE_N*128) bytes <= ~200 KB
_TG_CFGS = [(8, 16, 4), (8, 8, 4), (16, 8, 4), (16, 12, 4), (16, 16, 2), (32, 8, 4), (32, 12, 2), (32, 8, 2),
            (32, 16, 2)]
_TG_SRC = _TG_KERNEL + _TG_LAUNCH.replace("@@TG_CASES@@", "\n".join(
    "  if (tile_n == %d && stages == %d && unroll == %d) { tg_launch<%d, %d, %d>(x, w, out, bias); return; }"
    % (n, a, b, n, a, b) for n, a, b in _TG_CFGS))
_tg = None
try:
    _t0 = _time.time()
    _tg = bg_build(lambda: _load_inline("okc_tinygemm2n", cpp_sources="void tg(torch::Tensor x, torch::Tensor w, torch::Tensor out, "
                       "torch::Tensor bias, int64_t tile_n, int64_t stages, int64_t unroll);", cuda_sources=_TG_SRC, functions=["tg"],
                       extra_cuda_cflags=["-O3"], extra_ldflags=["-lcuda"], verbose=False))
    LAB_ENV_NOTES.append("tinygemm2_compile %.0fs" % (_time.time() - _t0))
except Exception as _e:
    _TG_ERR_FULL = str(_e)
    LAB_ENV_NOTES.append("tinygemm2_compile_error %s" % " | ".join(
        l for l in str(_e).splitlines() if "error" in l.lower())[:900])


def _tg_fn(TILE_N, STAGES, UNROLL):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        w = state[cfg["layer"]][: cfg["n"]]
        out = torch.empty((x.shape[0], cfg["n"]), dtype=torch.bfloat16, device=x.device)
        _tg.tg(x, w, out, state["tg_bias"], TILE_N, STAGES, UNROLL)
        return out
    fn.cfg = dict(TILE_N=TILE_N, STAGES=STAGES, UNROLL=UNROLL)
    return fn


for _n, _a, _b in _TG_CFGS:
    VARIANTS[f"tg_n{_n}_s{_a}_u{_b}"] = _tg_fn(_n, _a, _b)
SWEEP += [f"tg_n{_n}_s{_a}_u{_b}" for _n, _a, _b in _TG_CFGS]
_prepare_lt = prepare


def prepare(weights):
    state = _prepare_lt(weights)
    state["tg_bias"] = torch.zeros(8192, dtype=torch.bfloat16, device=weights["router"].device)
    return state


_applicable_tg = applicable


def applicable(name, cfg):
    if name.startswith("tg_"):
        c = VARIANTS[name].cfg
        return (_tg is not None and cfg["layer"] != "router" and cfg["k"] % (4 * 64 * c["UNROLL"]) == 0
                and cfg["m"] <= 4 * c["TILE_N"] and c["TILE_N"] <= max(8, 2 * cfg["m"]))
    return _applicable_tg(name, cfg)


# ---- tr: one CTA per BN weight rows over all of K, tl.dot with tokens on M (m <= 32) ----
# Grown from lab/ceilings.py's streaming read (lab/ladder_dev.py, BEAM.md "ladder"): no cross-CTA reduce, x's K
# chunk loaded beside each weight tile, BF16 store. Pooler m=16/32: 22.4/22.7 us raw vs cuBLAS 25.3/26.0,
# 1.6 us over the 20.8 us streaming read of the same 67 MB.
@triton.jit
def _tr_kernel(w_ptr, x_ptr, out_ptr, M, N, K, BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    toks = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        w = tl.load(w_ptr + rows[:, None] * K + (k + ks)[None, :], eviction_policy="evict_first")
        xk = tl.load(x_ptr + toks[:, None] * K + (k + ks)[None, :], mask=toks[:, None] < M, other=0.0)
        acc = tl.dot(xk, tl.trans(w), acc)
    tl.store(out_ptr + toks[:, None] * N + rows[None, :], acc.to(tl.bfloat16), mask=toks[:, None] < M)


def _tr_fn(BN, BK, WARPS, STAGES):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        n, k, m = cfg["n"], cfg["k"], x.shape[0]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _tr_kernel[(n // BN,)](state[cfg["layer"]], x, out, m, n, k, BN=BN, BK=BK, MP=max(16, triton.next_power_of_2(m)),
                               num_warps=WARPS, num_stages=STAGES)
        return out
    fn.cfg = dict(tr=True, BN=BN, BK=BK)
    return fn


for _bn, _bk, _w, _s in ((32, 256, 4, 5), (32, 256, 2, 5), (32, 256, 2, 3), (16, 256, 2, 5)):
    VARIANTS[f"tr_n{_bn}_k{_bk}_w{_w}_s{_s}"] = _tr_fn(_bn, _bk, _w, _s)
SWEEP += [v for v in VARIANTS if v.startswith("tr_")]

_applicable_tr = applicable


def applicable(name, cfg):
    if not name.startswith("tr_"):
        return _applicable_tr(name, cfg)
    c = VARIANTS[name].cfg
    return (cfg["layer"] != "router" and cfg["m"] <= 32 and cfg["n"] % c["BN"] == 0 and cfg["k"] % c["BK"] == 0)



# ---- pg: lib/proj_gemm.py skc kernel (wgmma, split-K over a cluster, DSMEM bulk reduce) for 65-128 tokens ----
# ---- begin lib/proj_gemm.py (bundled from okc/lib) ----
"""BF16 projection GEMM for ~65-128 tokens on Hopper (owner: muse_bf16_proj lane; BEAM family M).

Used by: muse_bf16_proj (verify-16 loads), lib/proj_gemv.py dispatch (decode layer / prefill verify shapes).
API (plain tensors, CUDA-graph capturable):
    y = proj_gemm(x, w)      # x [M, K] bf16, w [N, K] bf16 -> [M, N] bf16, or None when no measured pick applies
Kernel "skc" (lab/skc_dev.py is the lab version with ladder modes and a globaltimer timeline):
  CTA = 1 producer warpgroup (one thread per TMA ring: weights [64 x 64*KB] boxes, x [BT x 64*KB] boxes, 128B
  swizzle) + 1 consumer warpgroup issuing wgmma m64nBTk16 with both operands from shared memory (weights on the
  MMA M side, tokens on N). K is split CK ways across a thread-block cluster; each CTA writes its fp32 tile to its
  own smem and sends each peer that peer's token rows in ONE bulk async DSMEM copy completing on the peer's
  mbarrier; each CTA waits only for its incoming rows, sums, stores BF16 (no workspace, atomics, memset or second
  kernel). Numbers (H200, cold L2, raw graph replay incl. ~4.5 us launch cost, Oct 23 2026):
    pooler [4096x8192] m=128: 26.2 us vs cuBLAS 29.8 (1.14x; cuBLAS = nvjet split-K + 3 us splitKreduce)
    qkv_gate [2304x8192] m=128: 20.1 us vs cuBLAS 21.2 (CK=3, 108 CTAs); m=16 16.7 vs 18.2, m=32 16.9 vs 18.4
    (16/32-token tiles, 256-k stages, CK=3)
  Loses to cuBLAS on unpooler/o and at m=256 (x re-reads from L2, see BEAM.md family M).
Self-check: python lib/proj_gemm.py (on a GPU)
"""
import os as _os
import time as _time

import torch

globals().setdefault("LAB_ENV_NOTES", [])

# Glyd byte-split lossless format (pack + device decode), used by rsw FMT bit 1
# ---- begin lib/proj_glyd.py (bundled from okc/lib) ----
"""Glyd-style lossless BF16 byte split for register-A / mma.sync weight fragments (owner: muse_bf16_proj lane).

Used by: lib/proj_gemm.py rsw (FMT bit 1); offered to lib/proj_rowblk.py (arch-proj) as a format knob.
Idea (Glyd v0.26.0 @a7dfd11 kernels.py:442-484): keep each BF16 value's LOW byte as is (exponent bit 0 + 7 mantissa
bits); code its HIGH byte (sign + exponent bits 7..1) as a 4-bit code c = 8*sign + off with high byte = 128*sign +
base + off, ONE base per matrix (8 consecutive high-byte symbols = 16 binades). Values outside the window are
exceptions: stored with code 0 and fixed by an exact XOR patch of the decoded A register (per-record list).
Judge weights (seed 5151): base 54 on every layer, exceptions 0.010-0.014% of values -> 12.006 bits/value vs 12.47
for our 12-bit rsw records (everything counted).

Record per (64-row group, 64-k stage), GLYD_RECB = 6144 B, in the per-warp register-A / mma.m16n8k16 A-fragment
order of lib/proj_gemm.py `_rs_frag` (lane l of warp w holds 8 values j = 0..7 of 16x16 tile u = 0..3):
  [0, 4096)    low bytes: [warp][k-pair kp][lane][16 B = tile 2kp (8 B, value j at byte j) | tile 2kp+1]
  [4096, 6144) codes:     [warp][lane][4 tiles x u32]; value j < 4 at bits 8j..8j+3, j >= 4 at bits 8(j-4)+4..+7
Exceptions per record: (loc, xor) u32 pairs, loc = warp*512 + (u*4 + q)*32 + lane (q = A register j/2), xor = the
32-bit patch for that register (decoded ^ true, in the value's 16-bit half); each record's list padded to an even
count with (0xFFFFFFFF, 0) so every record's list starts 16-B aligned; tab[g * ST + st] = (first entry, count).

Device decode (paste GLYD_DEV into a CUDA source): 13 int ops per 8 values (and, shf, 2 and, 2 mad, 2 add, 4 prmt);
bsel-free because the low byte is already in place:
    uint4 a = glyd_dec(L0, L1, codes, base4);   // L0/L1 = the tile's 8 low bytes, base4 = base * 0x01010101
"""
import torch

GLYD_RECB = 6144

GLYD_DEV = r"""
template <uint32_t B> __device__ __forceinline__ uint32_t gl_madlo(uint32_t a, uint32_t c) {
  uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r;
}
template <uint32_t SEL> __device__ __forceinline__ uint32_t gl_prmt(uint32_t a, uint32_t b) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SEL)); return r;
}
// high bytes for 4 values from 4 code bytes x = 8s + off: 15 * (x & 8) + x = 128 s + off, + base (no carries: <= 255)
__device__ __forceinline__ uint32_t gl_hi4(uint32_t x, uint32_t base4) {
  uint32_t t; asm("and.b32 %0, %1, 0x08080808;" : "=r"(t) : "r"(x));
  uint32_t h; asm("add.u32 %0, %1, %2;" : "=r"(h) : "r"(gl_madlo<15u>(t, x)), "r"(base4));
  return h;
}
// one 16x16 tile: L0 = low bytes of values 0..3, L1 = 4..7, codes = the lane's code word -> A registers a0..a3
__device__ __forceinline__ uint4 glyd_dec(uint32_t L0, uint32_t L1, uint32_t codes, uint32_t base4) {
  uint32_t x0; asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x0) : "r"(codes));
  uint32_t x1; asm("shr.b32 %0, %1, 4;" : "=r"(x1) : "r"(codes));
  asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x1) : "r"(x1));
  const uint32_t h0 = gl_hi4(x0, base4), h1 = gl_hi4(x1, base4);
  uint4 a;
  a.x = gl_prmt<0x5140>(L0, h0);  // value 0: L0.b0 | h0.b0 << 8, value 1: L0.b1 | h0.b1 << 8
  a.y = gl_prmt<0x7362>(L0, h0);
  a.z = gl_prmt<0x5140>(L1, h1);
  a.w = gl_prmt<0x7362>(L1, h1);
  return a;
}
// apply a record's exception patches to this warp's 4 tiles of A registers a[0..3] (call only when count > 0)
__device__ __forceinline__ void glyd_patch(uint4* a, const uint32_t* ex, int count, int warp, int lane) {
  for (int i = 0; i < count; ++i) {
    const uint32_t loc = ex[2 * i], xv = ex[2 * i + 1];
    if ((loc >> 9) == (uint32_t)warp && (loc & 31) == (uint32_t)lane) {
      const uint32_t k = (loc >> 5) & 15;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (k == 4 * u + 0) a[u].x ^= xv;
        if (k == 4 * u + 1) a[u].y ^= xv;
        if (k == 4 * u + 2) a[u].z ^= xv;
        if (k == 4 * u + 3) a[u].w ^= xv;
      }
    }
  }
}
"""


def _gl_frag(w):
    """[N, K] bf16 -> [N/16, K/16, 256] in mma.m16n8k16 A-fragment order (lane-major: lane l = values 8l .. 8l+7)."""
    N, K = w.shape
    lane = torch.arange(32).view(32, 1)
    j = torch.arange(8).view(1, 8)
    r = lane // 4 + 8 * ((j // 2) % 2)
    c = (lane % 4) * 2 + (j % 2) + 8 * (j // 4)
    idx = (r * 16 + c).reshape(-1).to(w.device)
    t = w.view(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(N // 16, K // 16, 256)
    return t[:, :, idx].contiguous()


def glyd_pack(w, ks=4, max_exc_frac=1e-3):
    """Lossless Glyd records for a bf16 [N, K] weight (N % 64 == 0, K % (128 * ks) == 0), or None when the exception
    fraction exceeds max_exc_frac (then keep the 12-bit or BF16 path). Exact by construction; checked by glyd_unpack."""
    N, K = w.shape
    if w.dtype != torch.bfloat16 or N % 64 or K % (64 * 2 * ks):
        return None
    frag = _gl_frag(w.contiguous())
    T, KT = frag.shape[0], frag.shape[1]
    bits = frag.view(torch.int16).to(torch.int32) & 0xFFFF  # [T, KT, 256]
    h7 = (bits >> 8) & 0x7F
    hist = torch.bincount(h7.flatten(), minlength=128)
    win = torch.stack([hist[s:s + 8].sum() for s in range(121)])
    base = int(win.argmax())
    off = h7 - base
    exc = (off < 0) | (off > 7)
    if float(exc.float().mean()) > max_exc_frac:
        return None
    sgn = bits >> 15
    code = torch.where(exc, torch.zeros_like(off), 8 * sgn + off)  # [T, KT, 256]
    lowb = (bits & 0xFF).to(torch.uint8).view(T, KT, 32, 8)
    cj = code.view(T, KT, 32, 8).to(torch.int64)
    jj = torch.arange(8, device=w.device)
    sh = torch.where(jj < 4, 8 * jj, 8 * (jj - 4) + 4)
    cw = (cj << sh).sum(-1)
    cw = torch.where(cw >= 2 ** 31, cw - 2 ** 32, cw).to(torch.int32)  # [T, KT, 32]
    G, ST = T // 4, KT // 4
    lr = lowb.view(G, 4, ST, 2, 2, 32, 8).permute(0, 2, 1, 3, 5, 4, 6).reshape(G, ST, 4096)
    cr = cw.view(G, 4, ST, 4, 32).permute(0, 2, 1, 4, 3).contiguous().view(torch.uint8).reshape(G, ST, 2048)
    rec = torch.cat([lr, cr], -1).contiguous()
    # exceptions: decoded = (base << 8) | low byte (code 0); patch = decoded ^ true in the value's 16-bit half
    ti, ki, pi = torch.nonzero(exc, as_tuple=True)
    true = bits[ti, ki, pi]
    dec = (base << 8) | (true & 0xFF)
    lane, j = pi // 8, pi % 8
    xv = ((dec ^ true).to(torch.int64) << (16 * (j % 2)))
    g, warp, st, u = ti // 4, ti % 4, ki // 4, ki % 4
    loc = warp * 512 + (u * 4 + j // 2) * 32 + lane
    recid = (g * ST + st).to(torch.int64)
    order = torch.argsort(recid * 4096 + loc, stable=True)
    recid, loc, xv = recid[order], loc[order], xv[order]
    cnt = torch.bincount(recid, minlength=G * ST)
    pcnt = cnt + (cnt % 2)  # pad each record's list to an even count
    start = torch.cumsum(pcnt, 0) - pcnt
    entries = torch.zeros(int(pcnt.sum()) if pcnt.numel() else 0, 2, dtype=torch.int64, device=w.device)
    entries[:, 0] = 0xFFFFFFFF
    if recid.numel():
        first = torch.cumsum(cnt, 0) - cnt
        pos = start[recid] + (torch.arange(recid.numel(), device=w.device) - first[recid])
        entries[pos, 0] = loc.to(torch.int64)
        entries[pos, 1] = xv
    entries = torch.where(entries >= 2 ** 31, entries - 2 ** 32, entries).to(torch.int32).contiguous()
    if entries.numel() == 0:
        entries = torch.full((2, 2), -1, dtype=torch.int32, device=w.device)
    tab = torch.stack([start, pcnt], 1).to(torch.int32).contiguous()
    exc_max = int(pcnt.view(G, ST // ks, ks).sum(-1).max())
    return {"rec": rec, "tab": tab, "exc": entries, "exc_max": exc_max, "base": base, "N": N, "K": K,
            "exc_frac": float(exc.float().mean())}


def glyd_unpack(gp):
    """Host-side reference decode of glyd_pack's records back to the [N, K] bf16 weight (used by self-checks)."""
    rec, N, K, base = gp["rec"], gp["N"], gp["K"], gp["base"]
    G, ST = rec.shape[0], rec.shape[1]
    lr = rec[:, :, :4096].reshape(G, ST, 4, 2, 32, 2, 8).permute(0, 2, 1, 3, 5, 4, 6).reshape(G * 4, ST * 4, 32, 8)
    cw = rec[:, :, 4096:].contiguous().view(torch.int32).view(G, ST, 4, 32, 4).permute(0, 2, 1, 4, 3).reshape(G * 4, ST * 4, 32)
    jj = torch.arange(8, device=rec.device)
    sh = torch.where(jj < 4, 8 * jj, 8 * (jj - 4) + 4)
    code = (cw.to(torch.int64)[..., None] >> sh) & 0xF
    hb = 128 * (code >> 3) + base + (code & 7)
    v = (hb << 8) | lr.to(torch.int64)
    # patches
    ex = gp["exc"].to(torch.int64) & 0xFFFFFFFF
    tab = gp["tab"].to(torch.int64)
    for rid in torch.nonzero(tab[:, 1]).flatten().tolist():
        s0, c = int(tab[rid, 0]), int(tab[rid, 1])
        g, st = rid // ST, rid % ST
        for loc, xv in ex[s0:s0 + c].tolist():
            if loc == 0xFFFFFFFF:
                continue
            warp, k, lane = loc >> 9, (loc >> 5) & 15, loc & 31
            u, q = k // 4, k % 4
            t, kt = g * 4 + warp, st * 4 + u
            v[t, kt, lane, 2 * q] ^= xv & 0xFFFF
            v[t, kt, lane, 2 * q + 1] ^= xv >> 16
    frag = v.reshape(N // 16, K // 16, 256).to(torch.int32)
    frag = torch.where(frag >= 2 ** 15, frag - 2 ** 16, frag).to(torch.int16).view(torch.bfloat16)
    lane = torch.arange(32).view(32, 1)
    j = torch.arange(8).view(1, 8)
    r = lane // 4 + 8 * ((j // 2) % 2)
    c = (lane % 4) * 2 + (j % 2) + 8 * (j // 4)
    idx = (r * 16 + c).reshape(-1).to(rec.device)
    t = torch.empty(N // 16, K // 16, 256, dtype=torch.bfloat16, device=rec.device)
    t[:, :, idx] = frag
    return t.view(N // 16, K // 16, 16, 16).permute(0, 2, 1, 3).reshape(N, K)
# ---- end lib/proj_glyd.py ----


def _rs_wgmma_rs(n):  # register-A wgmma; B descriptor passed as (lo, hi) halves so lo + 2*u steps k16 slices
    nacc = n // 2
    regs = ", ".join(f"%{i}" for i in range(nacc))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
    return (f'asm volatile("{{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %{nacc + 6}, 0;\\nmov.b64 dd, {{%{nacc + 4}, %{nacc + 5}}};\\n'
            f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nacc}, %{nacc + 1}, %{nacc + 2}, %{nacc + 3}}}, dd, p, 1, 1, 0;\\n}}\\n"'
            f' : {outs} : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(lo), "r"(hi), "r"(scale_d));')


def _pg_wgmma_ss(n):
    nacc = n // 2
    regs = ", ".join(f"%{i}" for i in range(nacc))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 2}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nacc}, %{nacc + 1}, p, 1, 1, 0, 0;\\n}}\\n"'
            f' : {outs} : "l"(da), "l"(db), "r"(scale_d));')


_PG_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEV __device__ __forceinline__

namespace pg {
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory"); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
DEV uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DEV uint64_t pol_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEV uint64_t sdesc(uint32_t addr) {  // K-major, 128B swizzle, 8-row groups 1024 B apart
  return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
DEV void wgmma16(float* d, uint64_t da, uint64_t db, int scale_d) { WGMMA16 }
DEV void wgmma32(float* d, uint64_t da, uint64_t db, int scale_d) { WGMMA32 }
DEV void wgmma64(float* d, uint64_t da, uint64_t db, int scale_d) { WGMMA64 }
DEV void wgmma128(float* d, uint64_t da, uint64_t db, int scale_d) { WGMMA128 }
DEV void wgmma256(float* d, uint64_t da, uint64_t db, int scale_d) { WGMMA256 }
template <int NN> DEV void wgmma(float* d, uint64_t da, uint64_t db, int scale_d) {
  if constexpr (NN == 256) wgmma256(d, da, db, scale_d);
  else if constexpr (NN == 128) wgmma128(d, da, db, scale_d);
  else if constexpr (NN == 64) wgmma64(d, da, db, scale_d);
  else if constexpr (NN == 32) wgmma32(d, da, db, scale_d);
  else wgmma16(d, da, db, scale_d);
}
template <int R> DEV void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEV uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}

template <int BT, int KB, int WST, int XST, int CK, int EP = 0>
constexpr int smem_bytes() {
  // EP 1 receive slots: [CK-1][ceil(BT/8/CK)][128 threads] float4
  constexpr int R0 = (CK - 1) * ((BT + CK - 1) / CK) * 68 * 4, R1 = (CK - 1) * ((BT / 8 + CK - 1) / CK) * 128 * 16;
  return KB * (WST * 64 + XST * BT) * 128 + 16 * (WST + XST) + 32 + ((EP & 1) ? R1 : R0) + 1024;
}

// 64 weight rows x BT tokens per CTA, K split CK ways over the cluster (uneven splits allowed).
template <int BT, int KB, int WST, int XST, int CK, int EP>
__global__ void __launch_bounds__(256, 1) skc_kernel(const __grid_constant__ CUtensorMap wmap,
                                                     const __grid_constant__ CUtensorMap xmap,
                                                     __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int BW = 64, NN = BT, LD = BW + 4, TSM = (BT + CK - 1) / CK;
  constexpr int WBYTES = BW * 128 * KB, XBYTES = BT * 128 * KB, RING = WST * WBYTES + XST * XBYTES;
  static_assert(BT * LD * 4 <= RING, "partial tile must fit in the ring");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t wbase = smem_u32(smem), xbase = wbase + WST * WBYTES, bars = wbase + RING;
  auto wfull = [&](int s) { return bars + 8 * s; };
  auto wempty = [&](int s) { return bars + 8 * (WST + s); };
  auto xfull = [&](int s) { return bars + 8 * (2 * WST + s); };
  auto xempty = [&](int s) { return bars + 8 * (2 * WST + XST + s); };
  const uint32_t rbar = bars + 16 * (WST + XST);  // incoming split-K rows
  const uint32_t rbase = (rbar + 8 + 15) & ~15u;   // receive slots [CK-1][TSM][LD] fp32
  const int tid = threadIdx.x, wg = tid / 128;
  const int ks = CK > 1 ? (int)cluster_rank() : 0;
  const int w0 = blockIdx.y * BW, t0 = blockIdx.z * BT;
  const int nk = K / (64 * KB), k_lo = ks * nk / CK, k_hi = (ks + 1) * nk / CK;
  const int my_lo = ks * BT / CK, my_rows = (ks + 1) * BT / CK - my_lo;

  if (tid == 0) {
    for (int s = 0; s < WST; ++s) { mbar_init(wfull(s), 1); mbar_init(wempty(s), 1); }
    for (int s = 0; s < XST; ++s) { mbar_init(xfull(s), 1); mbar_init(xempty(s), 1); }
    if (CK > 1) {
      mbar_init(rbar, 1);
      // EP 1: 8-token group j belongs to rank j % CK; each peer pushes 128 x 16 B per group I own
      mbar_expect_tx(rbar, (EP & 1) ? (CK - 1) * ((BT / 8 - ks + CK - 1) / CK) * 128 * 16 : (CK - 1) * my_rows * LD * 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CK > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // PDL: let a dependent kernel launch early (no-op without one; it must griddepcontrol.wait before reading out).
  // Not in prz_kernel: its grid barrier needs every CTA resident, which early dependents could block.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  float acc[NN / 2];
  if (wg == 0) {
    if (tid == 0) {
      const uint64_t pw = pol_first();
      for (int it = k_lo; it < k_hi; ++it) {
        const int i = it - k_lo, s = i % WST;
        if (i >= WST) mbar_wait(wempty(s), ((i / WST) - 1) & 1);
        mbar_expect_tx(wfull(s), WBYTES);
#pragma unroll
        for (int b = 0; b < KB; ++b) tma2d(wbase + s * WBYTES + b * BW * 128, &wmap, (it * KB + b) * 64, w0, wfull(s), pw);
      }
    } else if (tid == 32) {
      const uint64_t px = pol_last();
      for (int it = k_lo; it < k_hi; ++it) {
        const int i = it - k_lo, s = i % XST;
        if (i >= XST) mbar_wait(xempty(s), ((i / XST) - 1) & 1);
        mbar_expect_tx(xfull(s), XBYTES);
#pragma unroll
        for (int b = 0; b < KB; ++b) tma2d(xbase + s * XBYTES + b * BT * 128, &xmap, (it * KB + b) * 64, t0, xfull(s), px);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < NN / 2; ++i) acc[i] = 0.f;
    int prev = -1;
    for (int it = k_lo; it < k_hi; ++it) {
      const int i = it - k_lo, sw = i % WST, sx = i % XST;
      mbar_wait(wfull(sw), (i / WST) & 1);
      mbar_wait(xfull(sx), (i / XST) & 1);
      const uint32_t wa = wbase + sw * WBYTES, xa = xbase + sx * XBYTES;
      fence_acc<NN / 2>(acc);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4 * KB; ++kk)
        wgmma<NN>(acc, sdesc(wa + (kk / 4) * BW * 128 + (kk % 4) * 32), sdesc(xa + (kk / 4) * BT * 128 + (kk % 4) * 32), 1);
      wg_commit();
      if constexpr ((EP & 2) != 0) {  // two wgmma groups in flight (Nathen qb PIPE wait_group 2): release stage i-2
        wg_wait<2>();
        fence_acc<NN / 2>(acc);
        if (i >= 2 && tid == 128) { mbar_arrive(wempty((i - 2) % WST)); mbar_arrive(xempty((i - 2) % XST)); }
      } else {
        wg_wait<1>();
        fence_acc<NN / 2>(acc);
        if (prev >= 0 && tid == 128) { mbar_arrive(wempty(prev % WST)); mbar_arrive(xempty(prev % XST)); }
      }
      prev = i;
    }
    wg_wait<0>();
    fence_acc<NN / 2>(acc);
  }
  if constexpr ((EP & 1) != 0 && CK > 1) {
    // Register reduce-scatter (Nathen v18 qb_kernel RED 5 idea, lane proj Oct 25): no partial-tile write to smem and
    // no bulk copy. Each consumer thread pushes its accumulator float4 of every 8-token group a peer owns straight to
    // that peer's receive slot by st.async (completes on the peer's mbarrier), sums the groups it owns, stages BF16
    // in the (now idle) ring and writes 16 B per store.
    constexpr int NJ = BT / 8, OWNJ = (NJ + CK - 1) / CK, TP = 72;  // TP: staged row pitch (64 rows + 8 pad)
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // peers' receive barriers are initialized
    if (wg == 1) {
      const int ct = tid - 128;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int dst = j % CK;
        if (dst == ks) continue;
        const int slot = ks < dst ? ks : ks - 1;
        const uint32_t ra = mapa(rbase + ((slot * OWNJ + j / CK) * 128 + ct) * 16, dst);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(ra), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]),
                        "r"(mapa(rbar, dst)) : "memory");
      }
      asm volatile("{\n.reg .pred P1;\nEPW:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n"
                   "@!P1 bra EPW;\n}" :: "r"(rbar) : "memory");
      const float4* R = (const float4*)(smem + (rbase - wbase));
      __nv_bfloat16* T = (__nv_bfloat16*)smem;  // [BT tokens][TP]
      const int warp = ct / 32, lane = ct % 32, g = warp * 16 + lane / 4, q = lane % 4;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        if (j % CK != ks) continue;
        float4 v = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
#pragma unroll
        for (int sl = 0; sl < CK - 1; ++sl) {
          const float4 u = R[(sl * OWNJ + j / CK) * 128 + ct];
          v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
        }
        const int t = 8 * j + 2 * q;
        T[t * TP + g] = __float2bfloat16_rn(v.x);
        T[(t + 1) * TP + g] = __float2bfloat16_rn(v.y);
        T[t * TP + g + 8] = __float2bfloat16_rn(v.z);
        T[(t + 1) * TP + g + 8] = __float2bfloat16_rn(v.w);
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      for (int e = ct; e < OWNJ * 64; e += 128) {  // (owned group, token in group, 16 B chunk of the 64 rows)
        const int jj = e / 64, tk = (e / 8) % 8, c = e % 8, j = jj * CK + ks;
        if (j >= NJ) continue;
        const int t = 8 * j + tk;
        if (t0 + t < M) *(uint4*)(out + (size_t)(t0 + t) * N + w0 + c * 8) = *(const uint4*)(T + t * TP + c * 8);
      }
    }
    return;
  }
  __syncthreads();  // every stage consumed: the ring holds the partial tile P [BT][LD] fp32
  float* P = (float*)smem;
  const float* Rl = (const float*)(smem + (rbase - wbase));
  if (wg == 1) {
    const int warp = (tid & 127) / 32, lane = tid & 31, g = warp * 16 + lane / 4, q = lane % 4;
#pragma unroll
    for (int j = 0; j < NN / 8; ++j) {
      const int t = 8 * j + 2 * q;
      P[t * LD + g] = acc[4 * j];
      P[(t + 1) * LD + g] = acc[4 * j + 1];
      P[t * LD + g + 8] = acc[4 * j + 2];
      P[(t + 1) * LD + g + 8] = acc[4 * j + 3];
    }
  }
  if constexpr (CK > 1) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // peers' receive barriers are initialized
    if (tid == 0) {
      for (int r = 0; r < CK; ++r) {
        if (r == ks) continue;
        const int slot = ks < r ? ks : ks - 1, rlo = r * BT / CK, rows = (r + 1) * BT / CK - rlo;
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(mapa(rbase + slot * TSM * LD * 4, r)), "r"(wbase + rlo * LD * 4), "r"(rows * LD * 4),
                        "r"(mapa(rbar, r)) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
    mbar_wait(rbar, 0);
  } else {
    __syncthreads();
  }
  const int items = my_rows * (BW / 4);
  for (int e = tid; e < items; e += 256) {
    const int tr = e / (BW / 4), t = my_lo + tr, w4 = (e % (BW / 4)) * 4;
    float4 v = *(const float4*)(P + t * LD + w4);
#pragma unroll
    for (int sl = 0; sl < CK - 1; ++sl) {
      const float4 u = *(const float4*)(Rl + (sl * TSM + tr) * LD + w4);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    if (t0 + t < M) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      *(uint2*)(out + (size_t)(t0 + t) * N + w0 + w4) = make_uint2(*(uint32_t*)&lo, *(uint32_t*)&hi);
    }
  }
  if (CK > 1 && tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");  // our rows left our smem
}

// Router "prz": out [M, N] fp32 = x @ (hi + lo)^T, hi/lo the exact bf16 split of the fp32 weight (fp32 accumulation).
// CTA = 64 output rows x BT tokens x 1/G of K. Weight stage = [hi 64 rows; lo 64 rows] x 64 k (16 KB, prepacked so it
// is one TMA box); both products go into ONE fp32 accumulator (2 wgmma per k16). No cluster and no workspace: every
// CTA zeroes its slice of out at start, an idle producer thread passes a grid epoch barrier (one counter per grid
// size; needs every CTA resident, so the host keeps the grid <= the SM count), and each CTA red.adds its partial
// tile into out. Measured (H200, raw graph replay incl. ~4 us launch cost): m=128 11.6 us vs torch_mm 14.5.
// CONC (concurrent-safe, `router_prz(..., concurrent=True)`): no grid barrier, so no co-residency requirement (safe
// on a side stream next to other kernels). Each CTA red.adds its partial into a workspace ws [M, N] fp32 that is all
// zero between calls, then bumps a per-output-tile counter; the last of the G arrivals reads the summed tile, writes
// out, re-zeroes its ws tile and resets the counter (a last-arriver reduce). One call in flight per (ws, cnt).
template <int BT, int S, int G, bool CONC>
__global__ void __launch_bounds__(256, 1) prz_kernel(const __grid_constant__ CUtensorMap wmap,
                                                     const __grid_constant__ CUtensorMap xmap,
                                                     float* __restrict__ out, int M, int N, int K,
                                                     unsigned* __restrict__ epoch, float* __restrict__ ws) {
  constexpr int LD = 68, WB = 128 * 128, XB = BT * 128, RING = S * (WB + XB);
  static_assert(BT * LD * 4 <= RING, "partial tile must fit in the ring");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t wbase = smem_u32(smem), xbase = wbase + S * WB, bars = wbase + RING;
  auto wfull = [&](int s) { return bars + 8 * s; };
  auto wempty = [&](int s) { return bars + 8 * (S + s); };
  auto xfull = [&](int s) { return bars + 8 * (2 * S + s); };
  auto xempty = [&](int s) { return bars + 8 * (3 * S + s); };
  const uint32_t zbar = bars + 32 * S;
  const int tid = threadIdx.x, wg = tid / 128;
  const int w0 = blockIdx.y * 64, t0 = (blockIdx.z / G) * BT, kg = blockIdx.z % G;
  const int nk = K / 64, k_lo = kg * nk / G, k_hi = (kg + 1) * nk / G;
  const unsigned nct = gridDim.x * gridDim.y * gridDim.z;
  const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (tid == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(wfull(s), 1); mbar_init(wempty(s), 1); mbar_init(xfull(s), 1); mbar_init(xempty(s), 1); }
    mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (!CONC) {
    const int tot4 = M * N / 4, per = (tot4 + (int)nct - 1) / (int)nct, hi = min(tot4, (cta + 1) * per);
    for (int i = cta * per + tid; i < hi; i += 256) ((float4*)out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __threadfence();
  }
  __syncthreads();
  float acc[BT / 2];
  if (wg == 0) {
    if (tid == 0) {
      const uint64_t pw = pol_first();
      for (int it = k_lo; it < k_hi; ++it) {
        const int i = it - k_lo, s = i % S;
        if (i >= S) mbar_wait(wempty(s), ((i / S) - 1) & 1);
        mbar_expect_tx(wfull(s), WB);
        tma2d(wbase + s * WB, &wmap, 0, (blockIdx.y * nk + it) * 128, wfull(s), pw);
      }
    } else if (tid == 32) {
      const uint64_t px = pol_last();
      for (int it = k_lo; it < k_hi; ++it) {
        const int i = it - k_lo, s = i % S;
        if (i >= S) mbar_wait(xempty(s), ((i / S) - 1) & 1);
        mbar_expect_tx(xfull(s), XB);
        tma2d(xbase + s * XB, &xmap, it * 64, t0, xfull(s), px);
      }
    } else if (!CONC && tid == 64) {  // grid epoch barrier: every CTA has zeroed its slice of out
      unsigned* ctr = epoch + nct;
      const unsigned target = (atomicAdd(ctr, 1u) / nct + 1) * nct;
      unsigned cur;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(ctr) : "memory");
        if ((int)(cur - target) >= 0) break;
        __nanosleep(64);
      }
      mbar_arrive(zbar);
    }
  } else {
#pragma unroll
    for (int i = 0; i < BT / 2; ++i) acc[i] = 0.f;
    int prev = -1;
    for (int it = k_lo; it < k_hi; ++it) {
      const int i = it - k_lo, s = i % S;
      mbar_wait(wfull(s), (i / S) & 1);
      mbar_wait(xfull(s), (i / S) & 1);
      const uint32_t wa = wbase + s * WB, xa = xbase + s * XB;
      fence_acc<BT / 2>(acc);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        wgmma<BT>(acc, sdesc(wa + kk * 32), sdesc(xa + kk * 32), 1);
        wgmma<BT>(acc, sdesc(wa + 64 * 128 + kk * 32), sdesc(xa + kk * 32), 1);
      }
      wg_commit();
      wg_wait<1>();
      fence_acc<BT / 2>(acc);
      if (prev >= 0 && tid == 128) { mbar_arrive(wempty(prev % S)); mbar_arrive(xempty(prev % S)); }
      prev = i;
    }
    wg_wait<0>();
    fence_acc<BT / 2>(acc);
  }
  __syncthreads();  // every stage consumed: the ring holds the partial tile P [BT][LD] fp32
  float* P = (float*)smem;
  if (wg == 1) {
    const int warp = (tid & 127) / 32, lane = tid & 31, g = warp * 16 + lane / 4, q = lane % 4;
#pragma unroll
    for (int j = 0; j < BT / 8; ++j) {
      const int t = 8 * j + 2 * q;
      P[t * LD + g] = acc[4 * j];
      P[(t + 1) * LD + g] = acc[4 * j + 1];
      P[t * LD + g + 8] = acc[4 * j + 2];
      P[(t + 1) * LD + g + 8] = acc[4 * j + 3];
    }
  }
  __syncthreads();
  if constexpr (CONC) {
    for (int e = tid; e < BT * 16; e += 256) {
      const int t = e / 16, w4 = (e % 16) * 4;
      if (t0 + t < M) {
        const float4 v = *(const float4*)(P + t * LD + w4);
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(ws + (size_t)(t0 + t) * N + w0 + w4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
      }
    }
    __threadfence();
    __syncthreads();
    __shared__ unsigned last;
    unsigned* cnt = epoch + 2048 + (blockIdx.z / G) * gridDim.y + blockIdx.y;
    if (tid == 0) last = atomicAdd(cnt, 1u) == G - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int e = tid; e < BT * 16; e += 256) {
      const int t = e / 16, w4 = (e % 16) * 4;
      if (t0 + t < M) {
        float4* p = (float4*)(ws + (size_t)(t0 + t) * N + w0 + w4);
        const float4 v = __ldcg(p);
        __stcg(p, make_float4(0.f, 0.f, 0.f, 0.f));
        *(float4*)(out + (size_t)(t0 + t) * N + w0 + w4) = v;
      }
    }
    if (tid == 0) *cnt = 0u;
    return;
  }
  mbar_wait(zbar, 0);
  for (int e = tid; e < BT * 16; e += 256) {
    const int t = e / 16, w4 = (e % 16) * 4;
    if (t0 + t < M) {
      const float4 v = *(const float4*)(P + t * LD + w4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)(t0 + t) * N + w0 + w4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}

static void make_map(CUtensorMap* m, const void* p, int rows, int cols, int box_rows) {
  uint64_t size[2] = {(uint64_t)cols, (uint64_t)rows};
  uint64_t stride[1] = {(uint64_t)cols * 2};
  uint32_t box[2] = {64, (uint32_t)box_rows};
  uint32_t es[2] = {1, 1};
  TORCH_CHECK(cuTensorMapEncodeTiled(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), size, stride, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "tensor map");
}

template <int BT, int KB, int WST, int XST, int CK, int EP = 0>
void launch(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(N % 64 == 0 && K % (64 * KB) == 0 && x.is_contiguous() && w.is_contiguous(), "proj_gemm shape");
  CUtensorMap wmap, xmap;
  make_map(&wmap, w.data_ptr(), N, K, 64);
  make_map(&xmap, x.data_ptr(), M, K, BT);
  auto kern = skc_kernel<BT, KB, WST, XST, CK, EP>;
  constexpr int smem = smem_bytes<BT, KB, WST, XST, CK, EP>();
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (CK > 1) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attrs[1];
  cfg.gridDim = dim3(CK, N / 64, (M + BT - 1) / BT);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = CK; attrs[0].val.clusterDim.y = 1; attrs[0].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, wmap, xmap, (__nv_bfloat16*)out.data_ptr(), M, N, K));
}
template <int BT, int S, int G, bool CONC>
void prz_launch(torch::Tensor x, torch::Tensor whl, torch::Tensor out, torch::Tensor epoch, torch::Tensor ws) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % 64 == 0 && K % 64 == 0 && whl.size(1) == 64 && x.is_contiguous() && epoch.numel() >= 1024,
              "router prz shape");
  TORCH_CHECK(!CONC || (epoch.numel() >= 2048 + (M + BT - 1) / BT * (N / 64) && ws.numel() >= (int64_t)M * N),
              "router prz concurrent state");
  CUtensorMap wmap, xmap;
  make_map(&wmap, whl.data_ptr(), whl.size(0), 64, 128);
  make_map(&xmap, x.data_ptr(), M, K, BT);
  auto kern = prz_kernel<BT, S, G, CONC>;
  constexpr int smem = S * (128 * 128 + BT * 128) + 32 * S + 64 + 1024;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  kern<<<dim3(1, N / 64, G * ((M + BT - 1) / BT)), 256, smem, at::cuda::getCurrentCUDAStream()>>>(wmap, xmap, (float*)out.data_ptr(), M, N, K,
                                                                           (unsigned*)epoch.data_ptr(),
                                                                           (float*)ws.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// ---- prs: router at m <= 256 with swapped operands (lane-1026, muse_bf16_proj/lab/prs_dev.py) ----
// prz puts the weights on wgmma's A side, so a CTA owns 64 router rows and 4 row tiles x 32 K groups red.add 32-way into
// out (m=32: 1.0 us drain). prs puts x on A (64 token slots, BTX rows loaded; rows >= M are never stored) and the weights
// on B: N = 2R columns = [hi R rows; lo R rows] per k64 stage (prepacked, one TMA box), so a CTA owns R = 32 rows and the
// same 128 CTAs split K 16 ways (half prz's red volume, from registers, no smem pass). hi and lo products sit in the same
// thread (columns j and j + R/8), summed in registers. Zero + grid epoch barrier as prz: REQUIRES CO-RESIDENCY.
// H200 paired raw us vs prz (m = 8/16/32): -0.23..-0.49 (prof/trace_prs_*.txt); all data lands at 3.3 us either way.
// M > 64: NC = BTX / 64 consumer warpgroups share each weight stage, one 64-token tile each (m = 128: -0.52 us,
// prof/trace_prs_m128.txt; m = 256 with 4 WGs loses +0.46). M > BTX: token tiles of BTX along grid z (G x tiles):
// m = 256 as 2 tiles x (32, 8, 8, 128): paired raw -0.22/-0.34/-0.43 vs tiled prz (prof/trace_prs_m256.txt).
template <int R, int G, int S, int BTX, int NC = (BTX + 63) / 64>
__global__ void __launch_bounds__(128 * (NC + 1), 1) prs_kernel(const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap xmap, float* __restrict__ out, int M, int N, int K, unsigned* __restrict__ epoch) {
  constexpr int NB = 2 * R, WB = NB * 128, XB = 64 * 128 * NC, SLOT = WB + XB;  // NC consumer WGs, one 64-token tile each
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t base = smem_u32(smem), bars = base + S * SLOT;
  auto full = [&](int s) { return bars + 8 * s; };
  auto empty = [&](int s) { return bars + 8 * (S + s); };
  const uint32_t zbar = bars + 16 * S;
  const int tid = threadIdx.x, wg = tid / 128;
  const int rt = blockIdx.y, w0 = rt * R, kg = blockIdx.z % G, t0 = (blockIdx.z / G) * BTX;  // token tiles of BTX
  const int nk = K / 64, k_lo = kg * nk / G, k_hi = (kg + 1) * nk / G;
  const unsigned nct = gridDim.x * gridDim.y * gridDim.z;
  const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (tid == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(full(s), 1); mbar_init(empty(s), NC); }
    mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  {
    const int tot4 = M * N / 4, per = (tot4 + (int)nct - 1) / (int)nct, hi = min(tot4, (cta + 1) * per);
    for (int i = cta * per + tid; i < hi; i += 128 * (NC + 1)) ((float4*)out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __threadfence();
  }
  __syncthreads();
  if (wg == 0) {
    if (tid == 0) {
      const uint64_t pw = pol_first(), px = pol_last();
      for (int it = k_lo; it < k_hi; ++it) {
        const int i = it - k_lo, s = i % S;
        if (i >= S) mbar_wait(empty(s), ((i / S) - 1) & 1);
        mbar_expect_tx(full(s), WB + BTX * 128);
        tma2d(base + s * SLOT, &wmap, 0, (rt * nk + it) * NB, full(s), pw);
        tma2d(base + s * SLOT + WB, &xmap, it * 64, t0, full(s), px);
      }
    } else if (tid == 64) {  // grid epoch barrier: every CTA has zeroed its slice of out
      unsigned* ctr = epoch + nct;
      const unsigned target = (atomicAdd(ctr, 1u) / nct + 1) * nct;
      unsigned cur;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(ctr) : "memory");
        if ((int)(cur - target) >= 0) break;
        __nanosleep(64);
      }
      mbar_arrive(zbar);
    }
    return;
  }
  float acc[NB / 2];
#pragma unroll
  for (int i = 0; i < NB / 2; ++i) acc[i] = 0.f;
  int prev = -1;
  for (int it = k_lo; it < k_hi; ++it) {
    const int i = it - k_lo, s = i % S;
    mbar_wait(full(s), (i / S) & 1);
    const uint32_t wa = base + s * SLOT, xa = wa + WB + (wg - 1) * 8192;
    fence_acc<NB / 2>(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma<NB>(acc, sdesc(xa + kk * 32), sdesc(wa + kk * 32), 1);
    wg_commit();
    wg_wait<1>();
    fence_acc<NB / 2>(acc);
    if (prev >= 0 && (tid & 127) == 0) mbar_arrive(empty(prev % S));
    prev = i;
  }
  wg_wait<0>();
  fence_acc<NB / 2>(acc);
  mbar_wait(zbar, 0);
  const int warp = (tid & 127) / 32, lane = tid & 31, q = lane % 4;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int t = t0 + (wg - 1) * 64 + warp * 16 + lane / 4 + 8 * h;
    if (t < M) {
#pragma unroll
      for (int j = 0; j < R / 8; ++j) {
        const float v0 = acc[4 * j + 2 * h] + acc[4 * (j + R / 8) + 2 * h];
        const float v1 = acc[4 * j + 2 * h + 1] + acc[4 * (j + R / 8) + 2 * h + 1];
        asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                     :: "l"(out + (size_t)t * N + w0 + 8 * j + 2 * q), "f"(v0), "f"(v1) : "memory");
      }
    }
  }
}
template <int R, int G, int S, int BTX>
void prs_launch(torch::Tensor x, torch::Tensor wsw, torch::Tensor out, torch::Tensor epoch) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % R == 0 && K % 64 == 0 && x.is_contiguous() && wsw.size(1) == 64 && epoch.numel() >= 1024,
              "router prs shape");
  CUtensorMap wmap, xmap;
  make_map(&wmap, wsw.data_ptr(), wsw.size(0), 64, 2 * R);
  make_map(&xmap, x.data_ptr(), M, K, BTX);
  auto kern = prs_kernel<R, G, S, BTX>;
  constexpr int smem = S * (2 * R * 128 + 64 * 128 * ((BTX + 63) / 64)) + 16 * S + 64 + 1024;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  kern<<<dim3(1, N / R, G * ((M + BTX - 1) / BTX)), 128 * ((BTX + 63) / 64 + 1), smem, at::cuda::getCurrentCUDAStream()>>>(wmap, xmap, (float*)out.data_ptr(), M, N, K,
                                                                           (unsigned*)epoch.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// ---- rsw: lossless 12-bit BF16 weights decoded straight into register-A wgmma (m <= 32; BEAM family 0d) ----
// Record per (64-row group, 64-k stage), RSW_RECB bytes: [sm: 4 warps x 2 k-pairs x 32 lanes x 16 B = 4096]
// [ex: 4 warps x 32 lanes x 16 B (4 k16 tiles) = 2048][unused 48][b7: 4 warps x 4 tiles x 4 B = 64]. b7 = (base << 7) in
// both 16-bit halves, or 0xFFFF0000 | byte offset of the tile's raw fragment in the slot's escape area (escaped tile).
// Escaped tiles' raw fragments are compacted per KS-record group; tab[g][it] = (offset in 512 B units, count).
constexpr int RSW_RECB = 6256;
DEV void rs_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV uint4 rs_lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
// 14 int ops per k16 tile, written as PTX so ptxas keeps the fused forms. ex nibbles: pair p at bits 4p and 16+4p.
// t1 = ex & 0x0F0F0F0F holds pairs 0 and 2, t2 = ex - t1 pairs 1 and 3; one mad per pair moves its two nibbles to
// bits 7 and 23 and adds base << 7 (mad.lo for left shifts 7/3, mad.hi for right shifts 1/5). The other pair's
// nibbles land at bits 0-2, 15-18 or 31 (outside the exponent fields) and the bit-select lop3 (sign+mantissa from the
// prmt, exponent field from the mad) drops them. No carries: nibble + base <= 255.
template <uint32_t B> DEV uint32_t rs_madlo(uint32_t a, uint32_t c) { uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r; }
template <uint32_t B> DEV uint32_t rs_madhi(uint32_t a, uint32_t c) { uint32_t r; asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r; }
template <uint32_t SEL> DEV uint32_t rs_prmt(uint32_t a) { uint32_t r; asm("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(a), "n"(SEL)); return r; }
DEV uint32_t rs_bsel(uint32_t x, uint32_t e) {  // (x & 0x807F807F) | (e & 0x7F807F80)
  uint32_t r; asm("lop3.b32 %0, %1, 0x807F807F, %2, 0xE2;" : "=r"(r) : "r"(x), "r"(e)); return r;
}
DEV uint4 rs_dec(uint32_t s0, uint32_t s1, uint32_t ex, uint32_t b7, uint32_t neg1) {
  uint32_t t1; asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(t1) : "r"(ex));
  uint32_t t2; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(t2) : "r"(t1), "r"(neg1), "r"(ex));  // ex - t1 on the FMA pipe
  uint4 a;
  a.x = rs_bsel(rs_prmt<0x1100>(s0), rs_madlo<128u>(t1, b7));
  a.y = rs_bsel(rs_prmt<0x3322>(s0), rs_madlo<8u>(t2, b7));
  a.z = rs_bsel(rs_prmt<0x1100>(s1), rs_madhi<0x80000000u>(t1, b7));
  a.w = rs_bsel(rs_prmt<0x3322>(s1), rs_madhi<0x08000000u>(t2, b7));
  return a;
}
DEV void rs_wgmma16(float* d, const uint4& a, uint32_t lo, uint32_t hi, int scale_d) { WGRS16 }
DEV void rs_wgmma32(float* d, const uint4& a, uint32_t lo, uint32_t hi, int scale_d) { WGRS32 }
DEV void rs_wgmma64(float* d, const uint4& a, uint32_t lo, uint32_t hi, int scale_d) { WGRS64 }
DEV void rs_wgmma128(float* d, const uint4& a, uint32_t lo, uint32_t hi, int scale_d) { WGRS128 }
template <int NN> DEV void rs_wgmma(float* d, const uint4& a, uint32_t lo, uint32_t hi, int scale_d) {
  if constexpr (NN == 128) rs_wgmma128(d, a, lo, hi, scale_d);
  else if constexpr (NN == 64) rs_wgmma64(d, a, lo, hi, scale_d);
  else if constexpr (NN == 32) rs_wgmma32(d, a, lo, hi, scale_d); else rs_wgmma16(d, a, lo, hi, scale_d);
}
DEV void rs_fence_a(uint4& a) { asm volatile("" : "+r"(a.x), "+r"(a.y), "+r"(a.z), "+r"(a.w) :: "memory"); }

// CTA = NW consumer warpgroups (each takes KS/NW of the KS 64-k stages of every ring group) + 1 producer warp; CTA
// row group = 64 weight rows (warp w of a WG decodes 16-row tile w straight into its wgmma A registers); x [BT x 64]
// boxes via TMA as the B operand. K split CK ways over a cluster (units of 2*KS stages), one bulk DSMEM push per peer.
// Compiler traps (all hit in lab/rsw_dev.py): a[] indexed by a runtime value spills to local memory; zero-init of the
// accumulator or a branch around the wgmma serializes it (ptxas C7515) -> scale-d = 0 on the first wgmma instead.
@@GLYD_DEV@@
// FMT bit 1: Glyd records (lib/proj_glyd.py: low byte as is + 4-bit high-byte code from one per-matrix base, exact
// XOR patches for the ~0.01% exceptions); bit 2: copies-only ladder (no decode / wgmma; same slot release protocol).
template <int BT, int NW, int KS, int S, int CK, int FMT>
__global__ void __launch_bounds__(128 * NW + 32, 1) rsw_kernel(const __grid_constant__ CUtensorMap xmap,
    const uint8_t* __restrict__ rec, const uint2* __restrict__ tab, const uint4* __restrict__ escw,
    __nv_bfloat16* __restrict__ out, int M, int N, int K, int esc_max, uint32_t base4) {
  constexpr int LD = 68, XB = BT * 128, TSM = (BT + CK - 1) / CK;
  constexpr int RB = (FMT & 1) ? 6144 : RSW_RECB, EB = (FMT & 1) ? 8 : 512;  // record bytes, bytes per escape unit
  const int SLOT = KS * XB + ((KS * RB + esc_max * EB + 1023) / 1024) * 1024;
  static_assert(KS % NW == 0, "each WG takes KS/NW stages of every group");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  float* Pw = (float*)(smem + S * SLOT);
  float* Pf = Pw + NW * BT * LD;
  float* Rl = Pf + BT * LD;
  uint2* tabs = (uint2*)(Rl + (CK - 1) * TSM * LD);
  const int nk = K / 64;
  const int ks = CK > 1 ? (int)cluster_rank() : 0;
  const int U = nk / (2 * KS), klo = (ks * U / CK) * 2 * KS, khi = ((ks + 1) * U / CK) * 2 * KS, nst = khi - klo, ng = nst / KS;
  const uint32_t bars = (smem_u32(tabs + nst) + 15) & ~15u;
  auto full = [&](int s) { return bars + 8 * s; };
  auto empty = [&](int s) { return bars + 8 * (S + s); };
  const uint32_t rbar = bars + 16 * S;
  const int tid = threadIdx.x, wg = tid / 128;
  const int rg = blockIdx.y, w0 = rg * 64;
  const int my_lo = ks * BT / CK, my_rows = (ks + 1) * BT / CK - my_lo;
  if (tid == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(full(s), 1); mbar_init(empty(s), NW); }
    if (CK > 1) { mbar_init(rbar, 1); mbar_expect_tx(rbar, (CK - 1) * my_rows * LD * 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < nst; i += blockDim.x) tabs[i] = tab[(size_t)rg * nk + klo + i];  // consumers read it (Glyd)
  __syncthreads();
  if (CK > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // PDL: let a dependent kernel launch early (no-op without one; it must griddepcontrol.wait before reading out).
  // Not in prz_kernel: its grid barrier needs every CTA resident, which early dependents could block.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (wg == NW) {  // producer warp: per group, KS x boxes + one bulk copy of KS records + one of the group's escapes
    if (tid == 128 * NW) {
      const uint64_t px = pol_last();
      for (int gi = 0; gi < ng; ++gi) {
        const int s = gi % S, it0 = klo + gi * KS;
        if (gi >= S) mbar_wait(empty(s), ((gi / S) - 1) & 1);
        uint32_t cnt = 0;
#pragma unroll
        for (int q = 0; q < KS; ++q) cnt += tabs[gi * KS + q].y;
        const uint32_t sb = smem_u32(smem + s * SLOT);
        mbar_expect_tx(full(s), KS * XB + KS * RB + cnt * EB);
#pragma unroll
        for (int q = 0; q < KS; ++q) tma2d(sb + q * XB, &xmap, (it0 + q) * 64, 0, full(s), px);
        rs_bulk(sb + KS * XB, rec + ((size_t)rg * nk + it0) * RB, KS * RB, full(s));
        if (cnt) rs_bulk(sb + KS * XB + KS * RB, (const uint8_t*)escw + (size_t)tabs[gi * KS].x * EB, cnt * EB, full(s));
      }
    }
  } else {
    const int warp = (tid & 127) / 32, lane = tid & 31;
    float acc[BT / 2];
    uint4 a[2][4];
    uint32_t neg1; asm volatile("mov.u32 %0, 0xFFFFFFFF;" : "=r"(neg1));  // opaque: keeps ex - t1 an IMAD
    for (int gi0 = 0; gi0 < ng; gi0 += 2)
#pragma unroll
    for (int h = 0; h < 2; ++h) {  // two groups per iteration so the A-buffer index stays compile-time
      const int gi = gi0 + h, s = gi % S;
      mbar_wait(full(s), (gi / S) & 1);
      const uint32_t slot = smem_u32(smem + s * SLOT);
      const uint32_t escs = slot + KS * XB + KS * RB;
#pragma unroll
      for (int qq = 0; qq < KS / NW; ++qq) {
        const int q = qq * NW + wg, ab = (h * (KS / NW) + qq) & 1;
        const uint32_t r = slot + KS * XB + q * RB;
        if constexpr ((FMT & 2) != 0) {  // copies-only ladder
          if (qq == 0 && gi > 0 && (tid & 127) == 0) mbar_arrive(empty((gi - 1) % S));
          continue;
        }
        const uint4 s0 = rs_lds128(r + (warp * 2 + 0) * 512 + lane * 16);
        const uint4 s1 = rs_lds128(r + (warp * 2 + 1) * 512 + lane * 16);
        const uint4 e4 = rs_lds128(r + 4096 + warp * 512 + lane * 16);
        if constexpr ((FMT & 1) != 0) {
          a[ab][0] = glyd_dec(s0.x, s0.y, e4.x, base4);
          a[ab][1] = glyd_dec(s0.z, s0.w, e4.y, base4);
          a[ab][2] = glyd_dec(s1.x, s1.y, e4.z, base4);
          a[ab][3] = glyd_dec(s1.z, s1.w, e4.w, base4);
          const uint2 te = tabs[gi * KS + q];
          if (te.y) {  // ~1 in 2 records has an exception: exact XOR patches (warp-uniform branch)
            const uint32_t* ex = (const uint32_t*)(smem + s * SLOT + KS * XB + KS * RB) + 2 * (te.x - tabs[gi * KS].x);
            glyd_patch(a[ab], ex, (int)te.y, warp, lane);
          }
        } else {
        const uint4 bb = rs_lds128(r + 6192 + warp * 16);
        a[ab][0] = rs_dec(s0.x, s0.y, e4.x, bb.x, neg1);
        a[ab][1] = rs_dec(s0.z, s0.w, e4.y, bb.y, neg1);
        a[ab][2] = rs_dec(s1.x, s1.y, e4.z, bb.z, neg1);
        a[ab][3] = rs_dec(s1.z, s1.w, e4.w, bb.w, neg1);
        if ((int)(bb.x | bb.y | bb.z | bb.w) < 0) {  // warp-uniform, ~5% of stages: escaped tiles are read raw
          const uint32_t eb = escs + lane * 16;
          if ((int)bb.x < 0) a[ab][0] = rs_lds128(eb + (bb.x & 0xFFFF));
          if ((int)bb.y < 0) a[ab][1] = rs_lds128(eb + (bb.y & 0xFFFF));
          if ((int)bb.z < 0) a[ab][2] = rs_lds128(eb + (bb.z & 0xFFFF));
          if ((int)bb.w < 0) a[ab][3] = rs_lds128(eb + (bb.w & 0xFFFF));
        }
        }
        const uint32_t lo = ((slot + q * XB) >> 4) | 0x10000u, hi = 0x40000040u;  // K-major 128B-swizzle descriptor
        wg_fence();
#pragma unroll
        for (int u = 0; u < 4; ++u) rs_wgmma<BT>(acc, a[ab][u], lo + 2 * u, hi, gi > 0 || qq > 0 || u > 0);
        wg_commit();
        wg_wait<1>();
#pragma unroll
        for (int u = 0; u < 4; ++u) rs_fence_a(a[ab ^ 1][u]);
        if (qq == 0 && gi > 0 && (tid & 127) == 0) mbar_arrive(empty((gi - 1) % S));  // previous group retired
      }
    }
    wg_wait<0>();
    fence_acc<BT / 2>(acc);
    const int g = warp * 16 + lane / 4, q = lane % 4;
    float* P = Pw + wg * BT * LD;
#pragma unroll
    for (int jj = 0; jj < BT / 8; ++jj) {
      const int t = 8 * jj + 2 * q;
      P[t * LD + g] = acc[4 * jj];
      P[(t + 1) * LD + g] = acc[4 * jj + 1];
      P[t * LD + g + 8] = acc[4 * jj + 2];
      P[(t + 1) * LD + g + 8] = acc[4 * jj + 3];
    }
  }
  __syncthreads();
  for (int e = tid; e < BT * 16; e += blockDim.x) {
    const int t = e / 16, w4 = (e % 16) * 4;
    float4 v = *(const float4*)(Pw + t * LD + w4);
#pragma unroll
    for (int c = 1; c < NW; ++c) {
      const float4 u = *(const float4*)(Pw + (c * BT + t) * LD + w4);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    *(float4*)(Pf + t * LD + w4) = v;
  }
  if constexpr (CK > 1) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid == 0) {
      for (int r = 0; r < CK; ++r) {
        if (r == ks) continue;
        const int sl = ks < r ? ks : ks - 1, rlo = r * BT / CK, rows = (r + 1) * BT / CK - rlo;
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(mapa(smem_u32(Rl + sl * TSM * LD), r)), "r"(smem_u32(Pf + rlo * LD)), "r"(rows * LD * 4),
                        "r"(mapa(rbar, r)) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
    mbar_wait(rbar, 0);
  } else {
    __syncthreads();
  }
  for (int e = tid; e < my_rows * 16; e += blockDim.x) {
    const int tr = e / 16, t = my_lo + tr, w4 = (e % 16) * 4;
    float4 v = *(const float4*)(Pf + t * LD + w4);
#pragma unroll
    for (int sl = 0; sl < CK - 1; ++sl) {
      const float4 u = *(const float4*)(Rl + (sl * TSM + tr) * LD + w4);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    if (t < M) {
      __nv_bfloat162 l2 = __floats2bfloat162_rn(v.x, v.y), h2 = __floats2bfloat162_rn(v.z, v.w);
      *(uint2*)(out + (size_t)t * N + w0 + w4) = make_uint2(*(uint32_t*)&l2, *(uint32_t*)&h2);
    }
  }
  if (CK > 1 && tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

template <int BT, int NW, int KS, int S, int CK, int FMT>
void rsw_launch(torch::Tensor x, torch::Tensor rec, torch::Tensor tab, torch::Tensor escw, torch::Tensor out, int esc_max,
                uint32_t base4) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % 64 == 0 && K % 64 == 0 && M <= BT && (K / 64) % (2 * KS) == 0 && K / 64 / (2 * KS) >= CK &&
              x.is_contiguous(), "rsw shape");
  CUtensorMap xmap;
  make_map(&xmap, x.data_ptr(), M, K, BT);
  auto kern = rsw_kernel<BT, NW, KS, S, CK, FMT>;
  constexpr int LD = 68, TSM = (BT + CK - 1) / CK;
  constexpr int RB = (FMT & 1) ? 6144 : RSW_RECB, EB = (FMT & 1) ? 8 : 512;
  const int SLOT = KS * BT * 128 + ((KS * RB + esc_max * EB + 1023) / 1024) * 1024;
  const int smem = S * SLOT + (NW + 1) * BT * LD * 4 + (CK - 1) * TSM * LD * 4 + (K / 64 / CK + 2 * KS) * 8 + 16 * S + 64 + 1024;
  static int attr = 0;
  if (attr < smem) { C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = smem; }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attrs[1];
  cfg.gridDim = dim3(CK, N / 64, 1);
  cfg.blockDim = dim3(128 * NW + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = CK; attrs[0].val.clusterDim.y = 1; attrs[0].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, (const uint8_t*)rec.data_ptr(), (const uint2*)tab.data_ptr(),
                                    (const uint4*)escw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K, esc_max, base4));
}
// Router at ONE token, no reduction anywhere: CTA = 1 router row x all of K (256 CTAs), 256 threads each own
// 4 chunks of 8 consecutive k; FP32 weights read directly (16 B no-allocate loads, all issued up front), x from L2,
// FP32 FMA, warp shuffles + one smem pass. No grid barrier, safe to overlap. H200 raw: 8.4 us vs prz 9.5 (m=1).
__global__ void __launch_bounds__(256) rnr1_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                                                   float* __restrict__ out, int K) {
  const int tid = threadIdx.x, r = blockIdx.x;
  float4 wv[4][2];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4* p = (const float4*)(w + (size_t)r * K + 8 * (tid + 256 * j));
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(wv[j][0].x), "=f"(wv[j][0].y), "=f"(wv[j][0].z), "=f"(wv[j][0].w) : "l"(p));
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(wv[j][1].x), "=f"(wv[j][1].y), "=f"(wv[j][1].z), "=f"(wv[j][1].w) : "l"(p + 1));
  }
  float part = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint4 xv = *(const uint4*)(x + 8 * (tid + 256 * j));
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xv;
    const float* wf = (const float*)&wv[j][0];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(xb[e]);
      part = fmaf(f.x, wf[2 * e], part);
      part = fmaf(f.y, wf[2 * e + 1], part);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
  __shared__ float red[8];
  if ((tid & 31) == 0) red[tid >> 5] = part;
  __syncthreads();
  if (tid == 0) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q) v += red[q];
    out[r] = v;
  }
}
}  // namespace pg

void proj_router_rnr1(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  TORCH_CHECK(x.size(0) == 1 && x.size(1) == 8192 && w.size(1) == 8192 && x.is_contiguous() && w.is_contiguous(), "rnr1 shape");
  pg::rnr1_kernel<<<w.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)x.data_ptr(),
      (const float*)w.data_ptr(), (float*)out.data_ptr(), 8192);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void proj_router_prz(torch::Tensor x, torch::Tensor whl, torch::Tensor out, torch::Tensor epoch, int64_t cfg) {
@@RCASES@@
  TORCH_CHECK(false, "no prz instantiation");
}

void proj_router_prs(torch::Tensor x, torch::Tensor wsw, torch::Tensor out, torch::Tensor epoch, int64_t cfg) {
@@PSCASES@@
  TORCH_CHECK(false, "no prs instantiation");
}

void proj_router_prc(torch::Tensor x, torch::Tensor whl, torch::Tensor out, torch::Tensor epoch, torch::Tensor ws,
                     int64_t cfg) {
@@RCCASES@@
  TORCH_CHECK(false, "no prz instantiation");
}

void proj_rsw(torch::Tensor x, torch::Tensor rec, torch::Tensor tab, torch::Tensor escw, torch::Tensor out, int64_t cfg,
              int64_t esc_max, int64_t base4) {
@@SCASES@@
  TORCH_CHECK(false, "no rsw instantiation");
}

void proj_gemm_skc(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t cfg) {
@@CASES@@
  TORCH_CHECK(false, "no skc instantiation");
}
"""

# (BT, KB, WST, XST, CK): instantiated configurations
_PG_CFGS = [(128, 2, 5, 4, 2), (128, 2, 4, 4, 3), (16, 4, 4, 3, 3), (32, 4, 4, 3, 3), (128, 1, 8, 8, 3),
            (128, 1, 8, 8, 3, 1), (128, 2, 4, 4, 3, 1), (128, 2, 5, 4, 2, 1), (128, 1, 8, 8, 3, 3), (128, 1, 8, 8, 3, 2),
            (128, 1, 10, 6, 3, 3)]  # 6th field EP bits: 1 = register reduce-scatter, 2 = wgmma wait_group 2
# router prz instantiations (BT, S, G): one token tile of BT >= M; G K-groups (grid N/64 * G must fit on the SMs)
_PR_CFGS = [(16, 4, 32), (32, 4, 32), (64, 4, 32), (128, 4, 32), (256, 4, 32), (128, 4, 16)]
# token-tiled (M > BT, grid z = G * tiles): half the K groups -> half the red.add volume (lane-1025, BEAM 26). H200 paired
# raw us, m=256: (128, 4, 16) 13.26-13.44 vs (256, 4, 32) 14.38-14.54; (64, 4, 8) 14.02; m=128: (64, 4, 16) +0.3, (64, 4, 8) +1.7
_PR_TILED = {256: 5}  # token bucket (129-256) -> measured token-tiled pick
# router prs instantiations (R, G, S, BTX): R router rows per CTA (B = [hi R; lo R]), G K groups, S ring slots, BTX token
# rows loaded per stage (>= M). Measured (H200 paired raw us vs prz, BEAM 28): (32, 16, 8, *) wins at m = 8/16/32;
# R = 16 (G = 8) and R = 8 (G = 4) lose (+0.4 / +1.6: 16-32 stages of tiny boxes, x re-read by more row tiles).
_PS_CFGS = [(32, 16, 8, 16), (32, 16, 8, 32), (32, 16, 8, 64), (32, 16, 8, 128), (32, 8, 8, 128)]
# rsw instantiations (BT, NW, KS, S, CK): token tile, consumer WGs, 64-k stages per ring slot, ring slots, cluster K split
# last field FMT: 0 = 12-bit records, 1 = Glyd records (lib/proj_glyd.py; measured Oct 23 on H200, same container:
# copies-only -0.9 us on pooler m=16 / unpooler m=32 but full +0.0 / +0.3 us vs 12-bit -> not dispatched; lab files
# add FMT 1/2/3 instantiations through _RS_CFGS_EXTRA)
_RS_CFGS = [(16, 4, 4, 5, 1, 0), (32, 4, 4, 4, 1, 0), (16, 4, 4, 5, 2, 0), (32, 4, 4, 4, 2, 0)]
_RS_CFGS += [c for c in globals().get("_RS_CFGS_EXTRA", []) if c not in _RS_CFGS]  # lab ladders (copies-only, FMT 2/3)
# measured picks (H200 raw graph us, same session vs cuBLAS, Oct 23): unpooler m=16 20.9 vs 22.9, m=32 21.8 vs 22.8;
# pooler (CK=2, 128 CTAs) m=16 22.2 vs 25.3, m=32 22.7 vs 26.1. (N, K, token bucket 16 = 9-16, 32 = 17-32) -> cfg
_RS_PICKS = {(8192, 4096, 16): 0, (8192, 4096, 32): 1, (4096, 8192, 16): 2, (4096, 8192, 32): 3}
# measured picks: (N, K, token bucket) -> config index; buckets 16 (2-16 tokens), 32 (17-32), 128 (65-128).
# raw graph us vs cuBLAS (Oct 23): qkv m=16 16.74 vs 18.19, m=32 16.94 vs 18.40; m=128 see above
# qkv m=128: cfg 4 (KB1, 8+8 ring) vs cfg 1 paired -0.19 us [-0.32,-0.10] raw (lane proj, Oct 24; prof/trace_skc_qkv128_anatomy.txt)
# qkv m=128: cfg 5 = cfg 4 + EP 1 register reduce-scatter epilogue, paired -0.16 [-0.29,-0.10] and -0.21 [-0.29,-0.06] raw
# (Oct 25, prof/nathen/skc_ep1_ab.txt); EP 2 (wgmma wait_group 2) +0.06..+2.3: not used; pooler CK2 EP 1 +0.30: not used
_PG_PICKS = {(4096, 8192, 128): 0, (2304, 8192, 128): 5, (2304, 8192, 16): 2, (2304, 8192, 32): 3}

_pg = None
try:
    from torch.utils.cpp_extension import load_inline as _pg_load_inline
    _pg_t0 = _time.time()
    _os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    _pg_src = (_PG_SRC.replace("WGMMA16", _pg_wgmma_ss(16)).replace("WGMMA32", _pg_wgmma_ss(32))
               .replace("WGMMA64", _pg_wgmma_ss(64)).replace("WGMMA128", _pg_wgmma_ss(128)).replace("WGMMA256", _pg_wgmma_ss(256))
               .replace("@@RCASES@@", "\n".join(
                   f"  if (cfg == {i}) {{ pg::prz_launch<{a}, {b}, {c}, false>(x, whl, out, epoch, out); return; }}"
                   for i, (a, b, c) in enumerate(_PR_CFGS)))
               .replace("@@RCCASES@@", "\n".join(
                   f"  if (cfg == {i}) {{ pg::prz_launch<{a}, {b}, {c}, true>(x, whl, out, epoch, ws); return; }}"
                   for i, (a, b, c) in enumerate(_PR_CFGS)))
               .replace("@@PSCASES@@", "\n".join(
                   f"  if (cfg == {i}) {{ pg::prs_launch<{a}, {b}, {c}, {d}>(x, wsw, out, epoch); return; }}"
                   for i, (a, b, c, d) in enumerate(_PS_CFGS)))
               .replace("WGRS16", _rs_wgmma_rs(16)).replace("WGRS32", _rs_wgmma_rs(32))
               .replace("WGRS64", _rs_wgmma_rs(64)).replace("WGRS128", _rs_wgmma_rs(128))
               .replace("@@SCASES@@", "\n".join(
                   f"  if (cfg == {i}) {{ pg::rsw_launch<{a}, {b}, {c}, {d}, {e}, {f}>(x, rec, tab, escw, out, esc_max, (uint32_t)base4); return; }}"
                   for i, (a, b, c, d, e, f) in enumerate(_RS_CFGS)))
               .replace("@@GLYD_DEV@@", GLYD_DEV)
               .replace("@@CASES@@", "\n".join(
                   f"  if (cfg == {i}) {{ pg::launch<{', '.join(map(str, c))}>(x, w, out); return; }}"
                   for i, c in enumerate(_PG_CFGS))))
    _pg = bg_build(lambda: _pg_load_inline("okc_lib_proj_gemm13", cpp_sources="void proj_gemm_skc(torch::Tensor x, torch::Tensor w, "
                          "torch::Tensor out, int64_t cfg); void proj_router_prz(torch::Tensor x, torch::Tensor whl, "
                          "torch::Tensor out, torch::Tensor epoch, int64_t cfg); void proj_router_prc(torch::Tensor x, "
                          "torch::Tensor whl, torch::Tensor out, torch::Tensor epoch, torch::Tensor ws, int64_t cfg); "
                          "void proj_rsw(torch::Tensor x, torch::Tensor rec, torch::Tensor tab, torch::Tensor escw, "
                          "torch::Tensor out, int64_t cfg, int64_t esc_max, int64_t base4); "
                          "void proj_router_rnr1(torch::Tensor x, torch::Tensor w, torch::Tensor out); "
                          "void proj_router_prs(torch::Tensor x, torch::Tensor wsw, torch::Tensor out, torch::Tensor epoch, "
                          "int64_t cfg);",
                          cuda_sources=_pg_src,
                          functions=["proj_gemm_skc", "proj_router_prz", "proj_router_prc", "proj_rsw", "proj_router_rnr1",
                                     "proj_router_prs"],
                          extra_ldflags=["-lcuda"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                          verbose=False))
    LAB_ENV_NOTES.append("proj_gemm_compile %.0fs" % (_time.time() - _pg_t0))
except Exception as _e:
    LAB_ENV_NOTES.append("proj_gemm_compile_error %s: %s" % (type(_e).__name__, str(_e)[-700:].replace("\n", " | ")))


def proj_gemm_pick(m, n, k):
    """Config index of the measured winner for this shape, or None (use cuBLAS)."""
    if _pg is None:
        return None
    bucket = 16 if 2 <= m <= 16 else 32 if 16 < m <= 32 else 128 if 64 < m <= 128 else None
    return _PG_PICKS.get((n, k, bucket))


def proj_gemm(x, w, cfg=None):
    """x [M, K] bf16 @ w.T -> [M, N] bf16 with the skc kernel; None when no pick applies (caller uses cuBLAS)."""
    m, k = x.shape
    n = w.shape[0]
    cfg = proj_gemm_pick(m, n, k) if cfg is None else cfg
    if cfg is None:
        return None
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _pg.proj_gemm_skc(x.contiguous(), w, out, cfg)
    return out


def _rs_frag(w):
    """[N, K] bf16 -> [N/16, K/16, 32, 8] in mma.m16n8k16 A-fragment order (= per-warp wgmma register-A order)."""
    N, K = w.shape
    lane = torch.arange(32).view(32, 1)
    j = torch.arange(8).view(1, 8)
    r = lane // 4 + 8 * ((j // 2) % 2)
    c = (lane % 4) * 2 + (j % 2) + 8 * (j // 4)
    idx = (r * 16 + c).reshape(-1).to(w.device)
    t = w.view(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(N // 16, K // 16, 256)
    return t[:, :, idx].contiguous()


RSW_MAX_ESCAPE = 0.08  # above this escape fraction the 12-bit stream stops paying (lib/proj_gemv CZ_MAX_ESCAPE)


def rsw_pack(w, ks=4):
    """Lossless 12-bit records for proj_rsw, or None (escape fraction too high / shape unsupported). Per (64-row group,
    64-k stage): sign+mantissa bytes, 4-bit exponent offsets from a per-(16-row, k16) tile base, b7 words (see the
    CUDA comment); escaped tiles (exponent range > 15 or inf/nan) are stored raw and compacted per ks-record group."""
    N, K = w.shape
    if N % 64 or K % (64 * 2 * ks):
        return None
    frag = _rs_frag(w.contiguous())
    T, KT = frag.shape[0], frag.shape[1]
    bits = frag.view(torch.int16).to(torch.int32) & 0xFFFF  # [T, KT, 256]: lane-major (32 x 8)
    E = (bits >> 7) & 0xFF
    emax = E.amax(dim=2)
    base = (emax - 15).clamp_min(0)
    esc = (E < base[:, :, None]).any(dim=2) | (emax == 255)
    if esc.float().mean().item() > RSW_MAX_ESCAPE:
        return None
    sm = (((bits >> 8) & 0x80) | (bits & 0x7F)).to(torch.uint8).view(T, KT, 32, 8)
    nib = (E - base[:, :, None]).clamp(0, 15).view(T, KT, 32, 8).to(torch.int64)
    jj = torch.arange(8, device=w.device)
    exw = (nib << (4 * (jj // 2) + 16 * (jj % 2))).sum(-1)  # value j's nibble at bit 4*(j//2) + 16*(j%2)
    exw = torch.where(exw >= 2 ** 31, exw - 2 ** 32, exw).to(torch.int32)  # [T, KT, 32]
    G, ST = T // 4, KT // 4
    # sm: per (g, st): [warp][k-pair][lane][16 B = tiles 2kp, 2kp+1]; ex: [warp][lane][4 tiles x 4 B]
    smr = sm.view(G, 4, ST, 2, 2, 32, 8).permute(0, 2, 1, 3, 5, 4, 6).reshape(G, ST, 4096)
    exr = exw.view(G, 4, ST, 4, 32).permute(0, 2, 1, 4, 3).contiguous().view(torch.uint8).reshape(G, ST, 2048)
    em = esc.view(G, 4, ST, 4).permute(0, 2, 1, 3)  # [G][ST][warp][tile]
    b = base.view(G, 4, ST, 4).permute(0, 2, 1, 3).to(torch.int64)
    e16 = em.reshape(G, ST // ks, ks * 16).to(torch.int64)
    gidx = (torch.cumsum(e16, -1) - e16).reshape(G, ST, 4, 4)  # escape index within its ks-record group
    b7 = torch.where(em, 0xFFFF0000 | (gidx * 512), (b << 7) | (b << 23))
    b7 = torch.where(b7 >= 2 ** 31, b7 - 2 ** 32, b7).to(torch.int32)
    rec = torch.zeros(G, ST, 6256, dtype=torch.uint8, device=w.device)
    rec[:, :, :4096] = smr
    rec[:, :, 4096:6144] = exr
    rec[:, :, 6192:6256] = b7.reshape(G, ST, 16).view(torch.uint8).reshape(G, ST, 64)
    fr = frag.view(torch.uint8).view(G, 4, ST, 4, 512).permute(0, 2, 1, 3, 4)  # [G][ST][warp][tile][512]
    escw = fr[em].contiguous()
    cnt = em.sum(dim=(2, 3)).reshape(-1).to(torch.int64)
    off = torch.cumsum(cnt, 0) - cnt
    tab = torch.stack([off, cnt], 1).to(torch.int32).contiguous()
    if escw.numel() == 0:
        escw = torch.zeros(1, 512, dtype=torch.uint8, device=w.device)
    esc_max = int(cnt.view(G, ST // ks, ks).sum(-1).max())
    return {"rec": rec.contiguous(), "tab": tab, "escw": escw, "esc_max": esc_max, "N": N, "K": K}


def proj_rsw_pick(m, n, k):
    if _pg is None:
        return None
    bucket = 16 if 9 <= m <= 16 else 32 if 16 < m <= 32 else None
    return _RS_PICKS.get((n, k, bucket))


def rsw_pack_glyd(w, ks=4):
    """Glyd records (lib/proj_glyd.py) in the dict shape proj_rsw takes, or None (too many exceptions / shape)."""
    gp = glyd_pack(w, ks=ks)
    if gp is None:
        return None
    return {"rec": gp["rec"], "tab": gp["tab"], "escw": gp["exc"], "esc_max": gp["exc_max"], "N": gp["N"], "K": gp["K"],
            "fmt": 1, "base4": gp["base"] * 0x01010101}


def proj_rsw(x, rp, cfg=None):
    """x [M, K] bf16 @ w.T -> [M, N] bf16 from rsw_pack(w) or rsw_pack_glyd(w); None when no pick applies."""
    m, k = x.shape
    if rp is None:
        return None
    fmt = rp.get("fmt", 0)
    if cfg is None:
        cfg = proj_rsw_pick(m, rp["N"], k)
        if cfg is None:
            return None
        if fmt:
            cfg = _RS_CFGS.index(_RS_CFGS[cfg][:5] + (fmt,))
    bt, nw, ks, st, ck, cf = _RS_CFGS[cfg]
    assert (cf & 1) == fmt, "record format does not match the rsw instantiation"
    rb, eb = (6144, 8) if fmt else (6256, 512)
    slot = ks * bt * 128 + (ks * rb + rp["esc_max"] * eb + 1023) // 1024 * 1024
    tsm = (bt + ck - 1) // ck
    if st * slot + (nw + 1) * bt * 272 + (ck - 1) * tsm * 272 + (k // 64 // ck + 2 * ks) * 8 + 16 * st + 1088 > 227 * 1024:
        return None  # too many escaped tiles in some record group for this ring (never on Gaussian weights)
    out = torch.empty((m, rp["N"]), dtype=torch.bfloat16, device=x.device)
    _pg.proj_rsw(x.contiguous(), rp["rec"], rp["tab"], rp["escw"], out, cfg, rp["esc_max"], rp.get("base4", 0))
    return out


_PR_SMS = None


def router_hilo(w):
    """FP32 w -> (hi, lo) bf16 with hi + lo ~= w for EVERY finite w. A plain w.to(bf16) rounds |w| > ~3.396e38 (above
    bf16 max 3.3895e38) to inf, making lo = -inf and every output NaN (lane proj, Oct 25: lab/extreme_check.py; the
    same bug is Nathen v18's disclosed overflow). Clamp hi to +-bf16 max there; lo then carries the <= 1.1e36 rest."""
    hi = w.to(torch.bfloat16)
    big = torch.isinf(hi) & torch.isfinite(w)
    if bool(big.any()):
        hi = torch.where(big, torch.full_like(hi, torch.finfo(torch.bfloat16).max).copysign(w.to(torch.bfloat16)), hi)
    lo = (w - hi.float()).to(torch.bfloat16)
    return hi, lo


def router_pack_hl(w):
    """Router fp32 [N, K] -> exact hi/lo bf16 split packed per (64-row tile, k64 block) as [hi 64 rows; lo 64 rows] x 64."""
    n, k = w.shape
    hi, lo = router_hilo(w)
    a = hi.view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3)
    b = lo.view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3)
    return torch.cat([a, b], 2).contiguous().view(-1, 64)


def router_prz_pick(m, n, k):
    """Config index for the router kernel, or None. m > 128: measured token-tiled pick; else smallest token tile >= m;
    grid must fit on the SMs (barrier)."""
    global _PR_SMS
    if _pg is None or m > 256 or n % 64 or k % 64:
        return None
    if _PR_SMS is None:
        _PR_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if m > 128 and 256 in _PR_TILED:
        bt, s, g = _PR_CFGS[_PR_TILED[256]]
        if (n // 64) * g * -(-m // bt) <= _PR_SMS:  # 8 stages through the 4-slot ring (measured correct, 2.7e-6)
            return _PR_TILED[256]
    for i, (bt, s, g) in enumerate(_PR_CFGS):
        if bt >= m and (n // 64) * g <= _PR_SMS and -(-(k // 64) // g) <= s:
            return i
    return None


def router_prz(x, whl, epoch, n, cfg=None, concurrent=False, ws=None):
    """x [M, K] bf16 @ (hi + lo).T -> [M, n] fp32 (whl from router_pack_hl, epoch = zeros(1024) int32 kept with it).

    concurrent=False (default, fastest): REQUIRES CO-RESIDENCY — a grid-wide epoch barrier spins until every CTA has
    zeroed its slice of out, so never run it overlapped with another kernel (side stream, PDL): it can hang.
    concurrent=True: last-arriver reduce, no barrier, safe on a side stream. Needs epoch with >= 2048 + (M/BT) * n/64
    int32 zeros (router_prz_state) and ws = zeros(256 * n) fp32; both stay zero between calls (the kernel restores
    them); one call in flight per (epoch, ws) pair."""
    m, k = x.shape
    cfg = router_prz_pick(m, n, k) if cfg is None else cfg
    if cfg is None:
        return None
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    if concurrent:
        _pg.proj_router_prc(x.contiguous(), whl, out, epoch, ws, cfg)
    else:
        _pg.proj_router_prz(x.contiguous(), whl, out, epoch, cfg)
    return out


def router_pack_sw(w, r=32):
    """Router fp32 [N, K] -> prs layout: per (r-row tile, k64 block) [hi r rows; lo r rows] x 64 bf16 (exact hi/lo split)."""
    n, k = w.shape
    hi, lo = router_hilo(w)
    a = hi.view(n // r, r, k // 64, 64).permute(0, 2, 1, 3)
    b = lo.view(n // r, r, k // 64, 64).permute(0, 2, 1, 3)
    return torch.cat([a, b], 2).contiguous().view(-1, 64)


def router_prs(x, wsw, epoch, n):
    """x [M, K] bf16 (2 <= M <= 256) @ router -> [M, n] fp32 with wsw = router_pack_sw(w, 32) and epoch = zeros(1024)
    int32 kept with it; None when the shape does not fit. REQUIRES CO-RESIDENCY (grid epoch barrier, n/32 * 16 CTAs):
    never run it overlapped with another kernel (side stream, PDL)."""
    global _PR_SMS
    m, k = x.shape
    if _pg is None or not 2 <= m <= 256 or n % 32 or k % 1024 or wsw.shape[0] * 64 != 2 * n * k:
        return None
    if _PR_SMS is None:
        _PR_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if (n // 32) * 16 > _PR_SMS:  # m > 128: 2 token tiles x G=8, same CTA count
        return None
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    _pg.proj_router_prs(x.contiguous(), wsw, out, epoch, 0 if m <= 16 else 1 if m <= 32 else 2 if m <= 64 else 3 if m <= 128 else 4)
    return out


def router_rnr1(x, w):
    """Router at exactly 1 token: x [1, 8192] bf16 @ w.T with w the FP32 router weight [N, 8192] -> [1, N] fp32.
    No reduction and no barrier (safe to overlap); None when the shape does not fit."""
    if _pg is None or x.shape[0] != 1 or x.shape[1] != 8192 or w.shape[1] != 8192 or w.dtype != torch.float32:
        return None
    out = torch.empty((1, w.shape[0]), dtype=torch.float32, device=x.device)
    _pg.proj_router_rnr1(x.contiguous(), w.contiguous(), out)
    return out


def router_prz_state(n, device):
    """(epoch, ws) for router_prz; epoch serves both modes (barrier counters in [0, 1024), tile counters above 2048)."""
    return (torch.zeros(4096, dtype=torch.int32, device=device), torch.zeros(256 * n, dtype=torch.float32, device=device))


if __name__ == "__main__":
    wr = torch.randn(256, 8192, device="cuda") / 8192 ** 0.5
    whl, ep = router_pack_hl(wr), torch.zeros(1024, dtype=torch.int32, device="cuda")
    ep2, ws2 = router_prz_state(256, "cuda")
    for m in (9, 16, 32, 100, 128, 200, 256):
        x = torch.randn(m, 8192, device="cuda").to(torch.bfloat16)
        x[3].zero_(); x[3, 17] = 8.0
        ref = x.double() @ wr.double().T
        for rep in range(3):
            for conc in (False, True):
                y = router_prz(x, whl, ep2, 256, concurrent=True, ws=ws2) if conc else router_prz(x, whl, ep, 256)
                err = ((y.double() - ref).norm() / ref.norm()).item()
                perr = ((y[3].double() - ref[3]).norm() / ref[3].norm()).item()
                assert err < 1e-5 and perr < 1e-5, (m, conc, err, perr)
        assert int(ep2[2048:].abs().sum()) == 0 and float(ws2.abs().sum()) == 0.0, "concurrent state not restored"
        print("router_prz ok", m, "cfg", router_prz_pick(m, 256, 8192), "rel %.1e probe %.1e" % (err, perr))
    wsw, ep3 = router_pack_sw(wr), torch.zeros(1024, dtype=torch.int32, device="cuda")
    for m in (2, 8, 9, 16, 17, 32, 33, 64, 65, 100, 128, 129, 200, 256):
        x = torch.randn(m, 8192, device="cuda").to(torch.bfloat16)
        x[1].zero_(); x[1, 17] = 8.0
        ref = x.double() @ wr.double().T
        for rep in range(3):
            y = router_prs(x, wsw, ep3, 256)
            err = ((y.double() - ref).norm() / ref.norm()).item()
            perr = ((y[1].double() - ref[1]).norm() / ref[1].norm()).item()
            assert err < 1e-5 and perr < 1e-5, (m, err, perr)
        print("router_prs ok", m, "rel %.1e probe %.1e" % (err, perr))
    torch.manual_seed(0)
    for (n, k) in sorted({(a, b) for a, b, _ in _PG_PICKS}):
        w = (torch.randn(n, k, device="cuda") / k ** 0.5).to(torch.bfloat16)
        for m in (9, 16, 20, 32, 65, 100, 128):
            if proj_gemm_pick(m, n, k) is None:
                continue
            x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
            x[3].zero_(); x[3, 17] = 8.0  # probe row: an exact weight column
            ref = x.double() @ w.double().T
            y = proj_gemm(x, w)
            err = ((y.double() - ref).norm() / ref.norm()).item()
            perr = ((y[3].double() - ref[3]).norm() / ref[3].norm()).item()
            assert err < 1e-2 and perr < 1e-3, (n, k, m, err, perr)
            print("proj_gemm ok", n, k, m, "rel %.1e probe %.1e" % (err, perr))
    for (n, k) in sorted({(a, b) for a, b, _ in _RS_PICKS}):
        w = (torch.randn(n, k, device="cuda") / k ** 0.5).to(torch.bfloat16)
        w[5, 100] = 3e4; w[70, 2000] = 1e-30  # force escaped tiles
        rp = rsw_pack(w)
        rg_ = rsw_pack_glyd(w)
        assert torch.equal(glyd_unpack(glyd_pack(w)).view(torch.int16), w.view(torch.int16)), "glyd pack not lossless"
        for m in (9, 16, 17, 32):
            x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
            x[3].zero_(); x[3, 17] = 8.0; x[4].zero_(); x[4, 2000] = 1.0; x[5].zero_(); x[5, 100] = 1.0
            ref = x.double() @ w.double().T
            for nm, pk_ in (("12-bit", rp), ("glyd", rg_)):
                if nm == "glyd" and not any(c[:5] + (1,) in _RS_CFGS for c in _RS_CFGS if c[5] == 0):
                    continue
                y = proj_rsw(x, pk_)
                err = ((y.double() - ref).norm() / ref.norm()).item()
                perr = max(((y[r].double() - ref[r]).norm() / ref[r].norm()).item() for r in (3, 4, 5))
                assert err < 1e-2 and perr < 1e-3, (nm, n, k, m, err, perr)
                print("proj_rsw ok", nm, n, k, m, "rel %.1e probe %.1e esc_max %d" % (err, perr, pk_["esc_max"]))
    for _ in range(2):
        x = torch.randn(1, 8192, device="cuda").to(torch.bfloat16)
        y = router_rnr1(x, wr)
        err = ((y.double() - x.double() @ wr.double().T).norm() / (x.double() @ wr.double().T).norm()).item()
        assert err < 1e-5, err
    print("router_rnr1 ok rel %.1e" % err)
    print("notes:", LAB_ENV_NOTES)
# ---- end lib/proj_gemm.py ----


def _pg_fn(idx):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        return proj_gemm(x, state[cfg["layer"]][: cfg["n"]], idx)
    fn.cfg = dict(pg=idx)
    return fn


for _i in range(len(_PG_CFGS)):
    VARIANTS[f"pg_{_i}"] = _pg_fn(_i)
SWEEP += [f"pg_{_i}" for _i in range(len(_PG_CFGS))]
_applicable_pg = applicable


def applicable(name, cfg):
    if not name.startswith("pg_"):
        return _applicable_pg(name, cfg)
    return (_pg is not None and cfg["layer"] != "router"
            and proj_gemm_pick(cfg["m"], cfg["n"], cfg["k"]) == int(name.split("_")[1]))


# ---- prz: lib/proj_gemm.py router kernel (wgmma, fused hi/lo, 32-way K split, in-kernel zero + red.add) ----
_prepare_pg = prepare


def prepare(weights):
    state = _prepare_pg(weights)
    if _pg is not None:
        state["router_whl"] = router_pack_hl(weights["router"].contiguous())
        state["router_epoch"] = torch.zeros(1024, dtype=torch.int32, device=weights["router"].device)
    return state


def _prz(data, state):
    x, cfg = data["x"], data["config"]
    y = router_prz(x, state["router_whl"], state["router_epoch"], cfg["n"])
    return y if y is not None else VARIANTS["torch_mm"](data, state)


VARIANTS["prz"] = _prz
SWEEP += ["prz"]
_applicable_prz = applicable


def applicable(name, cfg):
    if name != "prz":
        return _applicable_prz(name, cfg)
    return _pg is not None and cfg["layer"] == "router" and router_prz_pick(cfg["m"], cfg["n"], cfg["k"]) is not None


# ---- rsw: lib/proj_gemm.py lossless 12-bit weights decoded into register-A wgmma (9-32 tokens, pooler/unpooler) ----
_prepare_rsw = prepare


def prepare(weights):
    state = _prepare_rsw(weights)
    for layer in ("pooler", "unpooler"):
        state["rsw_" + layer] = rsw_pack(weights[layer].contiguous()) if _pg is not None else None
    return state


def _rsw(data, state):
    x, cfg = data["x"], data["config"]
    rp = state.get("rsw_" + cfg["layer"])
    y = proj_rsw(x, rp) if rp is not None and cfg["n"] == rp["N"] else None
    return y if y is not None else VARIANTS["sglang"](data, state)


VARIANTS["rsw"] = _rsw
SWEEP += ["rsw"]
_applicable_rsw = applicable


def applicable(name, cfg):
    if name != "rsw":
        return _applicable_rsw(name, cfg)
    return _pg is not None and cfg["layer"] in ("pooler", "unpooler") and proj_rsw_pick(cfg["m"], cfg["n"], cfg["k"]) is not None


# ---- rb: lib/proj_rowblk.py reduction-free 12-bit row blocks, full K per CTA (arch-proj lane, IDEAL.md change #1) ----
# ---- begin lib/proj_rowblk.py (bundled from okc/lib) ----
"""Reduction-free 12-bit row-block projection for 2-32 tokens (owner: arch-proj lane; muse_bf16_proj/IDEAL.md change #1).

Used by: muse_bf16_proj (sub_arch1). API (plain tensors, CUDA-graph capturable, no grid barrier, no atomics,
no workspace: safe to run concurrently with other kernels):
    rp = rowblk_pack(w, rows)          # prepare-time: w [N, K] bf16 -> lossless 12-bit records, rows per CTA (16/32/64)
    y  = rowblk_linear(x, rp)          # x [M, K] bf16 (M <= 32) -> [M, N] bf16, or None when no instantiation fits
Design: one CTA per contiguous block of `rows` weight rows over the FULL K (so no split-K reduce anywhere). Weights
are stored per (row block, 256-k stage) as one contiguous record in mma.m16n8k16 A-fragment order: sign+mantissa
bytes + 4-bit exponent offsets from a per-(16-row, k16) tile base (the same lossless encoding as proj_gemm's
rsw_pack; tiles whose exponents span > 15 binades, or hold inf/nan, are stored raw in a per-stage escape area).
CTA = 4 consumer warps (warp w owns k-quad w of every stage = TMA box w of x) + 1 producer warp (one bulk copy of
the record, one of the stage's escapes, 4 x TMA boxes [BT x 64] of x, 128B swizzle) on an S-slot mbarrier ring.
Consumers decode A fragments in registers (14 int ops per 16x16 tile), ldmatrix x as the B operand (tokens on N=8),
mma.sync; the 4 warps' partial sums are added in shared memory and stored as bf16.
Self-check: python lib/proj_rowblk.py (on a GPU): bit-exact probe of every weight, escapes forced.
"""
import os as _os
import time as _time

import torch

globals().setdefault("LAB_ENV_NOTES", [])

_RB_SRC = r"""
#ifndef RB_LAB
#define RB_LAB 0   // lab-only stamps / diag ladder (rowblk_linear(stamps=, diag=) builds the RB_LAB module)
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define RBD __device__ __forceinline__

namespace rb {
RBD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RBD void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory"); }
RBD void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
RBD void mbar_expect_tx_noarrive(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
// relaxed arrive: a release arrive waits for ALL of the thread's outstanding memory ops, including weight loads issued
// for later stages (register-load path), which serialises the pipeline. Safe here because every shared-memory value
// read from the slot was already consumed by the mma before the arrive.
RBD void mbar_arrive_relaxed(uint32_t bar) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
RBD void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
RBD void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nRB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra RB_DONE;\nbra RB_WAIT;\nRB_DONE:\n}" :: "r"(bar), "r"(phase) : "memory");
}
RBD void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
RBD void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
RBD void tma2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               " [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
RBD uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
RBD void mbar_arrive_cluster(uint32_t bar) {
  // release at CTA scope (CUTLASS ClusterBarrier::arrive form): .release.cluster here cost 2x on every paired stage
  // (lane-1024-proj, Oct 24: pooler m=16 copies-only CL2 37.7 -> 19.2 raw us vs CL1 18.5; output bit-identical)
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar) : "memory");
}
RBD uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
RBD unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
RBD uint4 ldg128(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
RBD uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
template <uint32_t B> RBD uint32_t madlo(uint32_t a, uint32_t c) { uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r; }
template <uint32_t B> RBD uint32_t madhi(uint32_t a, uint32_t c) { uint32_t r; asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r; }
template <uint32_t SEL> RBD uint32_t prmt(uint32_t a) { uint32_t r; asm("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(a), "n"(SEL)); return r; }
RBD uint32_t bsel(uint32_t x, uint32_t e) {  // (x & 0x807F807F) | (e & 0x7F807F80)
  uint32_t r; asm("lop3.b32 %0, %1, 0x807F807F, %2, 0xE2;" : "=r"(r) : "r"(x), "r"(e)); return r;
}
// one 16x16 A fragment: s0/s1 = 8 sign+mantissa bytes, ex = 8 exponent nibbles (pair p at bits 4p and 16+4p),
// b7 = (base << 7) | (base << 23). Same arithmetic as proj_gemm's rs_dec (see the comment there).
RBD uint4 dec(uint32_t s0, uint32_t s1, uint32_t ex, uint32_t b7, uint32_t neg1) {
  uint32_t t1; asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(t1) : "r"(ex));
  uint32_t t2; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(t2) : "r"(t1), "r"(neg1), "r"(ex));
  uint4 a;
  a.x = bsel(prmt<0x1100>(s0), madlo<128u>(t1, b7));
  a.y = bsel(prmt<0x3322>(s0), madlo<8u>(t2, b7));
  a.z = bsel(prmt<0x1100>(s1), madhi<0x80000000u>(t1, b7));
  a.w = bsel(prmt<0x3322>(s1), madhi<0x08000000u>(t2, b7));
  return a;
}

template <uint32_t B> __device__ __forceinline__ uint32_t rbg_madlo(uint32_t a, uint32_t c) {
  uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r;
}
template <uint32_t SEL> __device__ __forceinline__ uint32_t rbg_prmt(uint32_t a, uint32_t b) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SEL)); return r;
}
// high bytes for 4 values from 4 code bytes x = 8s + off: 15 * (x & 8) + x = 128 s + off, + base (no carries: <= 255)
__device__ __forceinline__ uint32_t rbg_hi4(uint32_t x, uint32_t base4) {
  uint32_t t; asm("and.b32 %0, %1, 0x08080808;" : "=r"(t) : "r"(x));
  uint32_t h; asm("add.u32 %0, %1, %2;" : "=r"(h) : "r"(rbg_madlo<15u>(t, x)), "r"(base4));
  return h;
}
// one 16x16 tile: L0 = low bytes of values 0..3, L1 = 4..7, codes = the lane's code word -> A registers a0..a3
__device__ __forceinline__ uint4 rbg_dec(uint32_t L0, uint32_t L1, uint32_t codes, uint32_t base4) {
  uint32_t x0; asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x0) : "r"(codes));
  uint32_t x1; asm("shr.b32 %0, %1, 4;" : "=r"(x1) : "r"(codes));
  asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x1) : "r"(x1));
  const uint32_t h0 = rbg_hi4(x0, base4), h1 = rbg_hi4(x1, base4);
  uint4 a;
  a.x = rbg_prmt<0x5140>(L0, h0);  // value 0: L0.b0 | h0.b0 << 8, value 1: L0.b1 | h0.b1 << 8
  a.y = rbg_prmt<0x7362>(L0, h0);
  a.z = rbg_prmt<0x5140>(L1, h1);
  a.w = rbg_prmt<0x7362>(L1, h1);
  return a;
}
// apply a record's exception patches to this warp's 4 tiles of A registers a[0..3] (call only when count > 0)
__device__ __forceinline__ void rbg_patch_unused(uint4* a, const uint32_t* ex, int count, int warp, int lane) {
  for (int i = 0; i < count; ++i) {
    const uint32_t loc = ex[2 * i], xv = ex[2 * i + 1];
    if ((loc >> 9) == (uint32_t)warp && (loc & 31) == (uint32_t)lane) {
      const uint32_t k = (loc >> 5) & 15;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (k == 4 * u + 0) a[u].x ^= xv;
        if (k == 4 * u + 1) a[u].y ^= xv;
        if (k == 4 * u + 2) a[u].z ^= xv;
        if (k == 4 * u + 3) a[u].w ^= xv;
      }
    }
  }
}

RBD void mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
RBD void ldm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
RBD void ldm2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}

// Record per (row block, 256-k stage), REC = 6208*T bytes, T = rows/16 tiles:
//   sm [quad 4][tile T][pair 2][lane 32][16 B]  (16 B = two k16 steps x 8 sign+mantissa bytes)
//   ex at 4096T: [quad][tile][lane][16 B]       (4 steps x 4 B of nibbles)
//   b7 at 6144T: [quad][tile][step 4] x 4 B      (escaped tile: 0xFFFF0000 | byte offset in the stage's escape area)
// tab[block][stage] = (offset of the stage's escapes in 512 B units, count).
// CL = 2: clusters of 2 neighbouring row blocks; each CTA TMA-multicasts half of every stage's x boxes to both, so x
// crosses L2 -> SM once per pair. Slots are freed only when both CTAs' consumers are done (they arrive on both).
// PDL: weight records for the first S stages are requested before griddepcontrol.wait; only x waits for the
// previous kernel. Without a programmatic launch the wait is a no-op.
// stamps (optional, nullptr = off): per CTA [entry, first copies issued, first stage landed, end] %globaltimer.
// LD > 0: register-load weights. Each consumer warp ldg's its own record bytes LD stages ahead (no TMA, no ring for
// weights); the copy warp only fetches x and the rare escaped tiles into an x ring of S slots.
// FMT = 1: Glyd records (lib/proj_glyd.py idea: low byte kept, high byte -> 4-bit code from one per-matrix base;
// out-of-window values fixed by exact XOR patches, (loc, xor) u32 pairs per record copied into the escape area).
template <int BT, int T, int S, int XR, int NW, int CL, int LD, int FMT>
__global__ void __launch_bounds__(32 * NW + 32, 1) rb_kernel(const __grid_constant__ CUtensorMap xmap,
    const uint8_t* __restrict__ rec, const uint2* __restrict__ tab, const uint4* __restrict__ escw,
    __nv_bfloat16* __restrict__ out, int M, int N, int K, int esc_max, unsigned long long* __restrict__ stamps,
    int flags, uint32_t base4) {
  if (RB_LAB && stamps && threadIdx.x == 0) stamps[blockIdx.x * 4 + 0] = gtime();
  // XR = 2: two extra rows per block (qkv: 2304 = 128 x 18), stored raw bf16 after the 12-bit tiles, as a 16-row
  // A fragment whose rows 2..15 are zero (lanes 0-7 carry a0/a2, 32 B per lane per stage quad).
  constexpr int NT = BT / 8, XOFF = (FMT ? 6144 : 6208) * T, REC = XOFF + (XR ? 1024 : 0), XB = BT * 128, R = 16 * T + XR,
                RP = 16 * T + (XR ? 16 : 0);
  const int SLOT = ((4 * XB + (LD ? 0 : REC) + esc_max * 512) + 1023) / 1024 * 1024;
  constexpr int EOFF = 4 * XB + (LD ? 0 : REC);   // escape area offset in a slot
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const int nst = K / 256, blk = blockIdx.x;
  float* P = (float*)(smem + S * SLOT);                 // [4 warps][BT][RP] partial sums
  uint2* tabs = (uint2*)(P + NW * BT * RP);
  const uint32_t bars = (smem_u32(tabs + nst) + 15) & ~15u;
  auto full = [&](int s) { return bars + 8 * s; };
  auto empty = [&](int s) { return bars + 8 * (S + s); };
  const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
  if (tid == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(full(s), 1); mbar_init(empty(s), NW * CL); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if ((FMT || (flags & 2)) && warp == NW) for (int i = lane; i < nst; i += 32) tabs[i] = tab[(size_t)blk * nst + i];
  __syncthreads();
  const uint32_t crank = CL > 1 ? cluster_rank() : 0, peer = crank ^ 1;
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
  if (warp == NW) {
    {
      const uint8_t* rb = rec + (size_t)blk * nst * REC;
      auto weights = [&](int i) {
        const int s = i % S;
        const uint2 te = tabs[i];
        const uint32_t sb = smem_u32(smem + s * SLOT);
        constexpr int EB = FMT ? 8 : 512;  // bytes per escape entry (raw 16x16 tile, or one (loc, xor) patch)
        mbar_expect_tx(full(s), (LD ? 0 : REC) + te.y * EB + ((RB_LAB && (flags & 16)) ? 0 : 4 * XB));
        if (!LD) bulk(sb + 4 * XB, rb + (size_t)i * REC, REC, full(s));
        if (te.y) bulk(sb + EOFF, (const uint8_t*)escw + (size_t)te.x * EB, te.y * EB, full(s));
      };
      auto xboxes = [&](int i) {
        if (RB_LAB && (flags & 16)) return;  // diagnostic: weights only
        const int s = i % S;
        const uint32_t sb = smem_u32(smem + s * SLOT);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          if constexpr (CL == 1) tma2d(sb + b * XB, &xmap, i * 256 + b * 64, 0, full(s));
          else if ((b & 1) == (int)crank) tma2d_mc(sb + b * XB, &xmap, i * 256 + b * 64, 0, full(s), (uint16_t)3);
        }
      };
      // flags (set from pdl): 0 = PDL order (all S records before griddepcontrol.wait, x after it); 3 = stage-by-stage
      // order (escape table, then per stage record + escapes + x). Measured standalone (H200, same process): the PDL
      // order costs +0.8-1.5 us when there is no predecessor to overlap (pooler m=8 20.7 vs 19.2 raw us): x for stage 0
      // queues behind S records' worth of DRAM traffic, so the first stage completes late. Issuing the first S stages
      // (record + x) before the escape table lands was also slower (+0.5-1 us), so stage by stage after the table it is.
      if (flags & 2) {  // escape table already loaded before the __syncthreads above
        if (lane == 0) {
          if (!(flags & 1)) asm volatile("griddepcontrol.wait;" ::: "memory");
          for (int i = 0; i < nst; ++i) {
            if (i >= S) mbar_wait(empty(i % S), ((i / S) - 1) & 1);
            weights(i);
            xboxes(i);
          }
        }
      } else {
      if (lane == 0) {
      const int pre = nst < S ? nst : S;
      // The first S weight records go out before anything else: they need neither the escape table (a cold global
      // read, ~1 us) nor the previous kernel. Their bytes are announced without an arrival, so no phase can complete
      // before the arrival below adds the escape and x bytes.
      if (!LD) for (int i = 0; i < pre; ++i) {
        const uint32_t sb = smem_u32(smem + i * SLOT);
        mbar_expect_tx_noarrive(full(i), REC);
        bulk(sb + 4 * XB, rb + (size_t)i * REC, REC, full(i));
      }
      if (RB_LAB && stamps) stamps[blk * 4 + 1] = gtime();
      if (!(flags & 1)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
      for (int i = lane; i < nst; i += 32) tabs[i] = tab[(size_t)blk * nst + i];
      __syncwarp();
      if (lane == 0) {
      const int pre = nst < S ? nst : S;
      for (int i = 0; i < pre; ++i) {
        const uint2 te = tabs[i];
        const uint32_t sb = smem_u32(smem + i * SLOT);
        mbar_expect_tx(full(i), te.y * 512 + 4 * XB);
        if (te.y) bulk(sb + EOFF, escw + (size_t)te.x * 32, te.y * 512, full(i));
      }
      if (!(flags & 1)) asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < pre; ++i) xboxes(i);
      for (int i = pre; i < nst; ++i) {
        mbar_wait(empty(i % S), ((i / S) - 1) & 1);
        weights(i);
        xboxes(i);
      }
      }
      }
    }
  } else {
  uint32_t neg1; asm volatile("mov.u32 %0, 0xFFFFFFFF;" : "=r"(neg1));
  // NW = 4: warp w owns k-quad w (4 k16 steps) of every stage; NW = 8: warps 2w, 2w+1 split quad w into step pairs
  constexpr int US = NW == 4 ? 4 : 2;
  const int quad = NW == 4 ? warp : warp >> 1, hh = NW == 4 ? 0 : (warp & 1);
  float acc[T][NT][4];
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[t][n][j] = 0.f;
  float accx[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int j = 0; j < 4; ++j) accx[n][j] = 0.f;
  // ldmatrix row addresses (tokens on rows, 16 B k chunks, 128B swizzle: chunk c of row r at c ^ (r & 7))
  const int mi = lane / 8, mr = lane % 8;
  if (RB_LAB && stamps && warp == 0) { mbar_wait(full(0), 0); if (lane == 0) stamps[blk * 4 + 2] = gtime(); }
  if constexpr (LD > 0) {
    static_assert(NW == 4 && CL == 1, "register-load weights: 4 consumer warps, no cluster");
    constexpr int NV = 4 * T + (XR ? 2 : 0);  // per lane per stage: T x (sm pair 0, sm pair 1, ex) + T b7 + raw
    const uint8_t* rbase = rec + (size_t)blk * nst * REC;
    auto ldw = [&](int i, uint4 (&w)[NV]) {
      if (i >= nst) return;
      const uint8_t* rb = rbase + (size_t)i * REC;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        w[3 * t + 0] = ldg128(rb + ((quad * T + t) * 2 + 0) * 512 + lane * 16);
        w[3 * t + 1] = ldg128(rb + ((quad * T + t) * 2 + 1) * 512 + lane * 16);
        w[3 * t + 2] = ldg128(rb + 4096 * T + (quad * T + t) * 512 + lane * 16);
        w[3 * T + t] = ldg128(rb + 6144 * T + (quad * T + t) * 16);
      }
      if constexpr (XR > 0) {
        w[4 * T] = ldg128(rb + XOFF + (quad * 8 + (lane & 7)) * 32);
        w[4 * T + 1] = ldg128(rb + XOFF + (quad * 8 + (lane & 7)) * 32 + 16);
      }
    };
    uint4 W[LD][NV];
#pragma unroll
    for (int d = 0; d < LD; ++d) ldw(d, W[d]);
    uint32_t sink = 0;
    for (int i0 = 0; i0 < nst; i0 += LD) {
#pragma unroll
      for (int d = 0; d < LD; ++d) {
        const int i = i0 + d;
        if (i < nst) {
          const int s = i % S;
          mbar_wait(full(s), (i / S) & 1);
          const uint32_t sb = smem_u32(smem + s * SLOT);
          uint4 (&w)[NV] = W[d];
          if (RB_LAB && (flags & 8)) {
#pragma unroll
            for (int v = 0; v < NV; ++v) sink ^= w[v].x ^ w[v].y ^ w[v].z ^ w[v].w;
          } else {
            const uint32_t xb = sb + quad * XB, esc = sb + EOFF;
            uint32_t bx[4][NT][2];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              if constexpr (NT == 1) {
                const int tok = mr, c = 2 * u + (lane / 8) % 2;
                ldm2(xb + tok * 128 + ((c ^ (tok & 7)) << 4), bx[u][0][0], bx[u][0][1]);
              } else {
#pragma unroll
                for (int np = 0; np < NT / 2; ++np) {
                  const int tok = (2 * np + mi / 2) * 8 + mr, c = 2 * u + (mi & 1);
                  ldm4(xb + tok * 128 + ((c ^ (tok & 7)) << 4), bx[u][2 * np][0], bx[u][2 * np][1], bx[u][2 * np + 1][0],
                       bx[u][2 * np + 1][1]);
                }
              }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
              const uint4 s0 = w[3 * t], s1 = w[3 * t + 1], e4 = w[3 * t + 2], bb = w[3 * T + t];
              uint4 a[4];
              a[0] = dec(s0.x, s0.y, e4.x, bb.x, neg1);
              a[1] = dec(s0.z, s0.w, e4.y, bb.y, neg1);
              a[2] = dec(s1.x, s1.y, e4.z, bb.z, neg1);
              a[3] = dec(s1.z, s1.w, e4.w, bb.w, neg1);
              if ((int)(bb.x | bb.y | bb.z | bb.w) < 0) {
                const uint32_t eb = esc + lane * 16;
                if ((int)bb.x < 0) a[0] = lds128(eb + (bb.x & 0xFFFF));
                if ((int)bb.y < 0) a[1] = lds128(eb + (bb.y & 0xFFFF));
                if ((int)bb.z < 0) a[2] = lds128(eb + (bb.z & 0xFFFF));
                if ((int)bb.w < 0) a[3] = lds128(eb + (bb.w & 0xFFFF));
              }
#pragma unroll
              for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int n = 0; n < NT; ++n) mma(acc[t][n], a[u], bx[u][n][0], bx[u][n][1]);
            }
            if constexpr (XR > 0) {
              const uint4 w0 = lane < 8 ? w[4 * T] : make_uint4(0, 0, 0, 0), w1 = lane < 8 ? w[4 * T + 1] : make_uint4(0, 0, 0, 0);
              const uint4 ax[4] = {make_uint4(w0.x, 0, w0.y, 0), make_uint4(w0.z, 0, w0.w, 0), make_uint4(w1.x, 0, w1.y, 0),
                                   make_uint4(w1.z, 0, w1.w, 0)};
#pragma unroll
              for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int n = 0; n < NT; ++n) mma(accx[n], ax[u], bx[u][n][0], bx[u][n][1]);
            }
          }
          __syncwarp();
          if (lane == 0) mbar_arrive_relaxed(empty(s));
          ldw(i + LD, W[d]);
        }
      }
    }
    if (RB_LAB && (flags & 8)) acc[0][0][0] += (float)(sink & 1);
  } else
  if (RB_LAB && (flags & 8)) {  // diagnostic: copies only (no decode, no mma; output is garbage)
    for (int i = 0; i < nst; ++i) {
      const int s = i % S;
      mbar_wait(full(s), (i / S) & 1);
      __syncwarp();
      if (lane == 0) {
        if constexpr (CL == 1) mbar_arrive(empty(s));
        else { mbar_arrive_cluster(empty(s)); mbar_arrive_cluster(mapa(empty(s), peer)); }
      }
    }
  } else
  for (int i = 0; i < nst; ++i) {
    const int s = i % S;
    mbar_wait(full(s), (i / S) & 1);
    const uint32_t sb = smem_u32(smem + s * SLOT);
    const uint32_t xb = sb + quad * XB, r0 = sb + 4 * XB, esc = r0 + REC;
    uint32_t sw[T][2 * US], exs[T][US], bbs[T][US];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const uint4 e4 = lds128(r0 + 4096 * T + (quad * T + t) * 512 + lane * 16);
      const uint4 bb = FMT ? make_uint4(0, 0, 0, 0) : lds128(r0 + 6144 * T + (quad * T + t) * 16);
      if constexpr (NW == 4) {
        const uint4 a0 = lds128(r0 + ((quad * T + t) * 2 + 0) * 512 + lane * 16);
        const uint4 a1 = lds128(r0 + ((quad * T + t) * 2 + 1) * 512 + lane * 16);
        sw[t][0] = a0.x; sw[t][1] = a0.y; sw[t][2] = a0.z; sw[t][3] = a0.w;
        sw[t][4] = a1.x; sw[t][5] = a1.y; sw[t][6] = a1.z; sw[t][7] = a1.w;
        exs[t][0] = e4.x; exs[t][1] = e4.y; exs[t][2] = e4.z; exs[t][3] = e4.w;
        bbs[t][0] = bb.x; bbs[t][1] = bb.y; bbs[t][2] = bb.z; bbs[t][3] = bb.w;
      } else {
        const uint4 a0 = lds128(r0 + ((quad * T + t) * 2 + hh) * 512 + lane * 16);
        sw[t][0] = a0.x; sw[t][1] = a0.y; sw[t][2] = a0.z; sw[t][3] = a0.w;
        exs[t][0] = hh ? e4.z : e4.x; exs[t][1] = hh ? e4.w : e4.y;
        bbs[t][0] = hh ? bb.z : bb.x; bbs[t][1] = hh ? bb.w : bb.y;
      }
    }
    uint32_t bx[US][NT][2];
#pragma unroll
    for (int ul = 0; ul < US; ++ul) {
      const int u = hh * 2 + ul;
      if constexpr (NT == 1) {
        const int tok = mr, c = 2 * u + (lane / 8) % 2;
        ldm2(xb + tok * 128 + ((c ^ (tok & 7)) << 4), bx[ul][0][0], bx[ul][0][1]);
      } else {
#pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
          const int tok = (2 * np + mi / 2) * 8 + mr, c = 2 * u + (mi & 1);
          ldm4(xb + tok * 128 + ((c ^ (tok & 7)) << 4), bx[ul][2 * np][0], bx[ul][2 * np][1], bx[ul][2 * np + 1][0],
               bx[ul][2 * np + 1][1]);
        }
      }
    }
    __syncwarp();
#pragma unroll
    for (int t = 0; t < T; ++t) {
      uint4 a[US];
      uint32_t anyesc = 0;
#pragma unroll
      for (int ul = 0; ul < US; ++ul) {
        if constexpr (FMT) a[ul] = rbg_dec(sw[t][2 * ul], sw[t][2 * ul + 1], exs[t][ul], base4);
        else { a[ul] = dec(sw[t][2 * ul], sw[t][2 * ul + 1], exs[t][ul], bbs[t][ul], neg1); anyesc |= bbs[t][ul]; }
      }
      if constexpr (FMT) {  // exact XOR patches; loc = ((quad*T + t)*16 + u*4 + reg)*32 + lane, padding loc = ~0
        const int cnt = (int)tabs[i].y;
        for (int e = 0; e < cnt; ++e) {
          const uint2 pe = *(const uint2*)(smem + s * SLOT + EOFF + 8 * e);
          if ((pe.x & 31) == (uint32_t)lane && (pe.x >> 9) == (uint32_t)(quad * T + t)) {
            const uint32_t k = (pe.x >> 5) & 15;
#pragma unroll
            for (int ul = 0; ul < US; ++ul) {
              if (k == 4 * ul + 0) a[ul].x ^= pe.y;
              if (k == 4 * ul + 1) a[ul].y ^= pe.y;
              if (k == 4 * ul + 2) a[ul].z ^= pe.y;
              if (k == 4 * ul + 3) a[ul].w ^= pe.y;
            }
          }
        }
      }
      if (!FMT && (int)anyesc < 0) {  // warp-uniform: escaped tiles are read raw
        const uint32_t eb = esc + lane * 16;
#pragma unroll
        for (int ul = 0; ul < US; ++ul) if ((int)bbs[t][ul] < 0) a[ul] = lds128(eb + (bbs[t][ul] & 0xFFFF));
      }
#pragma unroll
      for (int ul = 0; ul < US; ++ul)
#pragma unroll
        for (int n = 0; n < NT; ++n) mma(acc[t][n], a[ul], bx[ul][n][0], bx[ul][n][1]);
    }
    if constexpr (XR > 0) {
      uint32_t wv[2 * US];
#pragma unroll
      for (int j = 0; j < 2 * US; ++j) wv[j] = 0;
      if (lane < 8) {
        const uint4 w0 = lds128(r0 + XOFF + (quad * 8 + lane) * 32 + hh * 16);
        wv[0] = w0.x; wv[1] = w0.y; wv[2] = w0.z; wv[3] = w0.w;
        if constexpr (US == 4) {
          const uint4 w1 = lds128(r0 + XOFF + (quad * 8 + lane) * 32 + 16);
          wv[4] = w1.x; wv[5] = w1.y; wv[6] = w1.z; wv[7] = w1.w;
        }
      }
#pragma unroll
      for (int ul = 0; ul < US; ++ul) {
        const uint4 ax = make_uint4(wv[2 * ul], 0, wv[2 * ul + 1], 0);
#pragma unroll
        for (int n = 0; n < NT; ++n) mma(accx[n], ax, bx[ul][n][0], bx[ul][n][1]);
      }
    }
    __syncwarp();
    if (lane == 0) {
      if constexpr (CL == 1) mbar_arrive(empty(s));
      else { mbar_arrive_cluster(empty(s)); mbar_arrive_cluster(mapa(empty(s), peer)); }
    }
  }
  // partials: c0 = (row g, tok 2q), c1 = (g, 2q+1), c2 = (g+8, 2q), c3 = (g+8, 2q+1)
  const int g = lane / 4, q = lane % 4;
  float* Pw = P + warp * BT * RP;
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int tok = n * 8 + 2 * q, row = t * 16 + g;
      Pw[tok * RP + row] = acc[t][n][0];
      Pw[(tok + 1) * RP + row] = acc[t][n][1];
      Pw[tok * RP + row + 8] = acc[t][n][2];
      Pw[(tok + 1) * RP + row + 8] = acc[t][n][3];
    }
  if constexpr (XR > 0) {
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int tok = n * 8 + 2 * q, row = 16 * T + g;
      Pw[tok * RP + row] = accx[n][0];
      Pw[(tok + 1) * RP + row] = accx[n][1];
    }
  }
  asm volatile("bar.sync 1, %0;" :: "n"(32 * NW) : "memory");
  const int n0 = blk * R;
  for (int e = tid; e < M * (R / 2); e += 32 * NW) {
    const int tok = e / (R / 2), c = (e % (R / 2)) * 2;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) { v0 += P[(w * BT + tok) * RP + c]; v1 += P[(w * BT + tok) * RP + c + 1]; }
    *(__nv_bfloat162*)(out + (size_t)tok * N + n0 + c) = __floats2bfloat162_rn(v0, v1);
  }
  if (RB_LAB && stamps && tid == 0) stamps[blk * 4 + 3] = gtime();
  }  // consumers
  if constexpr (CL > 1) {  // the peer may still multicast into / arrive on this CTA's shared memory
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}

static void make_map(CUtensorMap* m, const void* p, int rows, int cols, int box_rows) {
  uint64_t size[2] = {(uint64_t)cols, (uint64_t)rows};
  uint64_t stride[1] = {(uint64_t)cols * 2};
  uint32_t box[2] = {64, (uint32_t)box_rows};
  uint32_t es[2] = {1, 1};
  TORCH_CHECK(cuTensorMapEncodeTiled(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), size, stride, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "rowblk tensor map");
}

template <int BT, int T, int S, int XR, int NW, int CL, int LD, int FMT>
int smem_need(int K, int esc_max) {
  const int SLOT = ((4 * BT * 128 + (LD ? 0 : (FMT ? 6144 : 6208) * T + (XR ? 1024 : 0)) + esc_max * 512) + 1023) / 1024 * 1024;
  return S * SLOT + NW * BT * (16 * T + (XR ? 16 : 0)) * 4 + (K / 256) * 8 + 16 * S + 64 + 1024;
}

template <int BT, int T, int S, int XR, int NW, int CL, int LD, int FMT>
void launch(torch::Tensor x, torch::Tensor rec, torch::Tensor tab, torch::Tensor escw, torch::Tensor out, int esc_max,
            int64_t mode, torch::Tensor stamps, int64_t base) {
  const bool pdl = mode & 1;
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(M <= BT && K % 256 == 0 && N % (16 * T + XR) == 0 && x.is_contiguous(), "rowblk shape");
  CUtensorMap xmap;
  make_map(&xmap, x.data_ptr(), M, K, BT);
  auto kern = rb_kernel<BT, T, S, XR, NW, CL, LD, FMT>;
  const int smem = smem_need<BT, T, S, XR, NW, CL, LD, FMT>(K, esc_max);
  const int grid = N / (16 * T + XR);
  TORCH_CHECK(grid % CL == 0, "rowblk cluster");
  static int attr = 0;
  if (attr < smem) { C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = smem; }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attrs[2];
  int na = 0;
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(32 * NW + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  if (CL > 1) {
    attrs[na].id = cudaLaunchAttributeClusterDimension;
    attrs[na].val.clusterDim.x = CL; attrs[na].val.clusterDim.y = 1; attrs[na].val.clusterDim.z = 1; ++na;
  }
  if (pdl) { attrs[na].id = cudaLaunchAttributeProgrammaticStreamSerialization; attrs[na].val.programmaticStreamSerializationAllowed = 1; ++na; }
  cfg.attrs = attrs;
  cfg.numAttrs = na;
  unsigned long long* sp = stamps.numel() ? (unsigned long long*)stamps.data_ptr<int64_t>() : nullptr;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, (const uint8_t*)rec.data_ptr(), (const uint2*)tab.data_ptr(),
                                    (const uint4*)escw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K, esc_max, sp,
                                    (pdl ? 0 : 3) | (int)(mode & 0x18), (uint32_t)base * 0x01010101u));
}
}  // namespace rb

int64_t rowblk_smem(int64_t cfg, int64_t K, int64_t esc_max) {
@@SMEM@@
  return -1;
}

void rowblk_run(torch::Tensor x, torch::Tensor rec, torch::Tensor tab, torch::Tensor escw, torch::Tensor out, int64_t cfg,
                int64_t esc_max, int64_t mode, torch::Tensor stamps, int64_t base) {
@@CASES@@
  TORCH_CHECK(false, "no rowblk instantiation");
}
"""

# (BT, T, S, XR): token tile (8/16/32), 16-row tiles per CTA, ring slots, extra raw rows (rows = 16T + XR)
def _rb_smem_est(bt, t, st, xr, nw):
    return st * ((4 * bt * 128 + 6208 * t + (1024 if xr else 0) + 8 * 512 + 1023) // 1024 * 1024) + nw * bt * (16 * t + 16 * (xr > 0)) * 4


# (BT, T, S, XR, NW, CL): ..., NW consumer warps (4: one k-quad each; 8: half a quad each), CL cluster size (2: x
# multicast over neighbouring row blocks)
_RB_CFGS = [(bt, t, st, xr, nw, 1, 0, 0) for (t, xr) in ((1, 0), (1, 2), (2, 0), (4, 0)) for bt in (8, 16, 32)
            for st, nw in ((2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (8, 4), (3, 8), (4, 8), (5, 8))
            if _rb_smem_est(bt, t, st, xr, nw) <= 220 * 1024]
_RB_CFGS += [(bt, t, st, xr, 4, 2, 0, 0) for (t, xr) in ((1, 2), (2, 0), (4, 0)) for bt in (16, 32) for st in (3, 4, 5)
             if _rb_smem_est(bt, t, st, xr, 4) <= 220 * 1024]
# register-load weights (LD = stages in flight per warp; S = x ring slots)
_RB_CFGS += [(bt, t, st, xr, 4, 1, ld, 0) for (t, xr) in ((1, 2), (2, 0), (4, 0)) for bt in (8, 16, 32) for st in (6,)
             for ld in (2, 3, 4)]
# Glyd format (FMT=1) for the dispatched shapes
_RB_CFGS += [(bt, t, st, xr, 4, 1, 0, 1) for (t, xr, st) in ((1, 2, 4), (1, 0, 4), (2, 0, 5), (2, 0, 4), (4, 0, 3), (4, 0, 4)) for bt in (8, 16, 32)]
# ring slots per (rows, token tile), measured (H200 judge-style ABBA vs sub_v11, Oct 23): shallow rings win because
# the whole ring is requested at once and DRAM returns it out of order (stage 0 lands only as the burst drains).
_RB_DEFAULT_S = {}

_rb = None
try:
    from torch.utils.cpp_extension import load_inline as _rb_load_inline
    _rb_t0 = _time.time()
    _os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    _rb_src = (_RB_SRC.replace("@@CASES@@", "\n".join(
        f"  if (cfg == {i}) {{ rb::launch<{a}, {b}, {c}, {d}, {e}, {f}, {g}, {h}>(x, rec, tab, escw, out, esc_max, mode, stamps, base); return; }}"
        for i, (a, b, c, d, e, f, g, h) in enumerate(_RB_CFGS)))
        .replace("@@SMEM@@", "\n".join(f"  if (cfg == {i}) return rb::smem_need<{a}, {b}, {c}, {d}, {e}, {f}, {g}, {h}>(K, esc_max);"
                                       for i, (a, b, c, d, e, f, g, h) in enumerate(_RB_CFGS))))
    def _rb_build(lab=False):
        return _rb_load_inline("okc_lib_proj_rowblk19" + ("_lab" if lab else ""), cpp_sources="void rowblk_run(torch::Tensor x, torch::Tensor rec, "
                               "torch::Tensor tab, torch::Tensor escw, torch::Tensor out, int64_t cfg, int64_t esc_max, int64_t mode, torch::Tensor stamps, int64_t base); "
                               "int64_t rowblk_smem(int64_t cfg, int64_t K, int64_t esc_max);",
                               cuda_sources=("#define RB_LAB 1\n" if lab else "") + _rb_src, functions=["rowblk_run", "rowblk_smem"], extra_ldflags=["-lcuda"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"], verbose=False)
    _rb = bg_build(lambda: _rb_build())
    LAB_ENV_NOTES.append("proj_rowblk_compile %.0fs" % (_time.time() - _rb_t0))
except Exception as _e:
    LAB_ENV_NOTES.append("proj_rowblk_compile_error %s: %s" % (type(_e).__name__, str(_e)[-700:].replace("\n", " | ")))

_RB_NOSTAMP = {}
ROWBLK_MAX_ESCAPE = 0.08  # above this escaped-tile fraction the 12-bit stream stops paying


def _rb_frag(w):
    """[N, K] bf16 -> [N/16, K/16, 256] in mma.m16n8k16 A-fragment order (lane-major 32 x 8)."""
    N, K = w.shape
    lane = torch.arange(32).view(32, 1)
    j = torch.arange(8).view(1, 8)
    r = lane // 4 + 8 * ((j // 2) % 2)
    c = (lane % 4) * 2 + (j % 2) + 8 * (j // 4)
    idx = (r * 16 + c).reshape(-1).to(w.device)
    t = w.view(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(N // 16, K // 16, 256)
    return t[:, :, idx].contiguous()


def rowblk_pack(w, rows):
    """Lossless 12-bit records for rowblk_linear with `rows` weight rows per CTA (16, 32, 64, or 18 = 16 + 2 raw rows),
    or None."""
    N, K = w.shape
    T, XR = (1, 2) if rows == 18 else (rows // 16, 0)
    if rows not in (16, 18, 32, 64) or N % rows or K % 256:
        return None
    B, NS = N // rows, K // 256
    wb = w.contiguous().view(B, rows, K)
    frag = _rb_frag(wb[:, :16 * T].reshape(B * 16 * T, K))   # [B*T, KT, 256]
    NT16, KT = frag.shape[0], frag.shape[1]
    bits = frag.view(torch.int16).to(torch.int32) & 0xFFFF
    E = (bits >> 7) & 0xFF
    emax = E.amax(dim=2)
    base = (emax - 15).clamp_min(0)
    esc = (E < base[:, :, None]).any(dim=2) | (emax == 255)   # [NT16, KT]
    if esc.float().mean().item() > ROWBLK_MAX_ESCAPE:
        return None
    sm = (((bits >> 8) & 0x80) | (bits & 0x7F)).to(torch.uint8).view(NT16, KT, 32, 8)
    nib = (E - base[:, :, None]).clamp(0, 15).view(NT16, KT, 32, 8).to(torch.int64)
    jj = torch.arange(8, device=w.device)
    exw = (nib << (4 * (jj // 2) + 16 * (jj % 2))).sum(-1)
    exw = torch.where(exw >= 2 ** 31, exw - 2 ** 32, exw).to(torch.int32)    # [NT16, KT, 32]
    # tile index (block b, tile t); k16 step = stage*16 + quad*4 + u
    sm6 = sm.view(B, T, NS, 4, 2, 2, 32, 8)              # [b][t][st][quad][pair][step-in-pair][lane][8]
    smr = sm6.permute(0, 2, 3, 1, 4, 6, 5, 7).reshape(B, NS, 4096 * T)
    ex5 = exw.view(B, T, NS, 4, 4, 32)                   # [b][t][st][quad][u][lane]
    exr = ex5.permute(0, 2, 3, 1, 5, 4).contiguous().view(torch.uint8).reshape(B, NS, 2048 * T)
    em = esc.view(B, T, NS, 4, 4).permute(0, 2, 3, 1, 4)    # [b][st][quad][t][u]
    bs = base.view(B, T, NS, 4, 4).permute(0, 2, 3, 1, 4).to(torch.int64)
    e_flat = em.reshape(B, NS, 16 * T).to(torch.int64)
    gidx = (torch.cumsum(e_flat, -1) - e_flat).reshape(B, NS, 4, T, 4)
    b7 = torch.where(em, 0xFFFF0000 | (gidx * 512), (bs << 7) | (bs << 23))
    b7 = torch.where(b7 >= 2 ** 31, b7 - 2 ** 32, b7).to(torch.int32)
    REC = 6208 * T + (1024 if XR else 0)
    rec = torch.empty(B, NS, REC, dtype=torch.uint8, device=w.device)
    rec[:, :, :4096 * T] = smr
    rec[:, :, 4096 * T:6144 * T] = exr
    rec[:, :, 6144 * T:6208 * T] = b7.reshape(B, NS, 16 * T).contiguous().view(torch.uint8).reshape(B, NS, 64 * T)
    if XR:
        # raw rows 16T, 16T+1: [b][st][quad][lane = g*4 + q][u][k 2q, 2q+1, 2q+8, 2q+9] bf16
        ex = wb[:, 16 * T:].reshape(B, 2, NS, 4, 4, 16)
        qq = torch.arange(4, device=w.device).view(4, 1)
        cols = (2 * qq + torch.tensor([0, 1, 8, 9], device=w.device).view(1, 4)).reshape(-1)
        xv = ex[..., cols].view(B, 2, NS, 4, 4, 4, 4)       # [b][g][st][quad][u][q][v]
        xv = xv.permute(0, 2, 3, 1, 5, 4, 6).contiguous()   # [b][st][quad][g][q][u][v]
        rec[:, :, 6208 * T:] = xv.view(torch.uint8).reshape(B, NS, 1024)
    fr = frag.view(torch.uint8).view(B, T, NS, 4, 4, 512).permute(0, 2, 3, 1, 4, 5)  # [b][st][quad][t][u][512]
    escw = fr[em].contiguous()
    cnt = em.sum(dim=(2, 3, 4)).reshape(-1).to(torch.int64)
    off = torch.cumsum(cnt, 0) - cnt
    tab = torch.stack([off, cnt], 1).to(torch.int32).contiguous()
    if escw.numel() == 0:
        escw = torch.zeros(1, 512, dtype=torch.uint8, device=w.device)
    return {"rec": rec.contiguous(), "tab": tab, "escw": escw.view(-1, 512).contiguous(), "esc_max": int(cnt.max()),
            "N": N, "K": K, "T": T, "XR": XR, "esc_frac": float(esc.float().mean())}


def rowblk_pack_glyd(w, rows, max_exc_frac=1e-3):
    """Glyd-format records for rowblk_linear (same block geometry as rowblk_pack): per (block, 256-k stage),
    low bytes [quad][tile][pair][lane][16 B] (4096T) + 4-bit codes [quad][tile][lane][4 steps x u32] (2048T)
    (+ the raw rows for rows = 18). One per-matrix base; out-of-window values become exact XOR patches
    (loc = ((quad*T + t)*16 + u*4 + reg)*32 + lane, xor) per record, lists padded to even counts. None when the
    exception fraction is above max_exc_frac."""
    N, K = w.shape
    T, XR = (1, 2) if rows == 18 else (rows // 16, 0)
    if w.dtype != torch.bfloat16 or rows not in (16, 18, 32, 64) or N % rows or K % 256:
        return None
    B, NS = N // rows, K // 256
    wb = w.contiguous().view(B, rows, K)
    frag = _rb_frag(wb[:, :16 * T].reshape(B * 16 * T, K))
    NT16, KT = frag.shape[0], frag.shape[1]
    bits = frag.view(torch.int16).to(torch.int32) & 0xFFFF
    h7 = (bits >> 8) & 0x7F
    hist = torch.bincount(h7.flatten(), minlength=128)
    win = torch.stack([hist[q:q + 8].sum() for q in range(121)])
    base = int(win.argmax())
    off = h7 - base
    exc = (off < 0) | (off > 7)
    if float(exc.float().mean()) > max_exc_frac:
        return None
    code = torch.where(exc, torch.zeros_like(off), 8 * (bits >> 15) + off)
    lowb = (bits & 0xFF).to(torch.uint8).view(NT16, KT, 32, 8)
    cj = code.view(NT16, KT, 32, 8).to(torch.int64)
    jj = torch.arange(8, device=w.device)
    cw = (cj << torch.where(jj < 4, 8 * jj, 8 * (jj - 4) + 4)).sum(-1)
    cw = torch.where(cw >= 2 ** 31, cw - 2 ** 32, cw).to(torch.int32)          # [NT16, KT, 32]
    lr = lowb.view(B, T, NS, 4, 2, 2, 32, 8).permute(0, 2, 3, 1, 4, 6, 5, 7).reshape(B, NS, 4096 * T)
    cr = cw.view(B, T, NS, 4, 4, 32).permute(0, 2, 3, 1, 5, 4).contiguous().view(torch.uint8).reshape(B, NS, 2048 * T)
    REC = 6144 * T + (1024 if XR else 0)
    rec = torch.empty(B, NS, REC, dtype=torch.uint8, device=w.device)
    rec[:, :, :4096 * T] = lr
    rec[:, :, 4096 * T:6144 * T] = cr
    if XR:
        ex = wb[:, 16 * T:].reshape(B, 2, NS, 4, 4, 16)
        qq = torch.arange(4, device=w.device).view(4, 1)
        cols = (2 * qq + torch.tensor([0, 1, 8, 9], device=w.device).view(1, 4)).reshape(-1)
        xv = ex[..., cols].view(B, 2, NS, 4, 4, 4, 4).permute(0, 2, 3, 1, 5, 4, 6).contiguous()
        rec[:, :, 6144 * T:] = xv.view(torch.uint8).reshape(B, NS, 1024)
    ti, ki, pi = torch.nonzero(exc, as_tuple=True)
    true = bits[ti, ki, pi]
    dec = (base << 8) | (true & 0xFF)
    lane, j = pi // 8, pi % 8
    xorv = (dec ^ true).to(torch.int64) << (16 * (j % 2))
    b, t = ti // T, ti % T
    st, quad, u = ki // 16, (ki // 4) % 4, ki % 4
    loc = ((quad * T + t) * 16 + u * 4 + j // 2) * 32 + lane
    recid = (b * NS + st).to(torch.int64)
    order = torch.argsort(recid * 65536 + loc, stable=True)
    recid, loc, xorv = recid[order], loc[order], xorv[order]
    cnt = torch.bincount(recid, minlength=B * NS)
    pcnt = cnt + (cnt % 2)
    start = torch.cumsum(pcnt, 0) - pcnt
    entries = torch.zeros(max(int(pcnt.sum()), 2), 2, dtype=torch.int64, device=w.device)
    entries[:, 0] = 0xFFFFFFFF
    if recid.numel():
        first = torch.cumsum(cnt, 0) - cnt
        pos = start[recid] + (torch.arange(recid.numel(), device=w.device) - first[recid])
        entries[pos, 0] = loc.to(torch.int64)
        entries[pos, 1] = xorv
    entries = torch.where(entries >= 2 ** 31, entries - 2 ** 32, entries).to(torch.int32).contiguous()
    tab = torch.stack([start, pcnt], 1).to(torch.int32).contiguous()
    emax = int(pcnt.max()) if pcnt.numel() else 0
    return {"rec": rec.contiguous(), "tab": tab, "escw": entries.view(torch.uint8).contiguous(),
            "esc_max": (emax * 8 + 511) // 512, "N": N, "K": K, "T": T, "XR": XR, "FMT": 1, "base": base,
            "esc_frac": float(exc.float().mean())}


def rowblk_cfg(m, T, S=None, XR=0, NW=None, CL=1, LD=0, FMT=0):
    """Instantiation index for m tokens, T tiles per CTA (token tile 8/16/32), ring slots S (None: deepest), extra
    rows XR, or None."""
    bt = 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else None
    if S is None or NW is None:
        dS, dNW = _RB_DEFAULT_S.get((16 * T + XR, bt), (4, 4))
        S = dS if S is None else S
        NW = dNW if NW is None else NW
    for i, (a, b, c, d, e, f, g, h) in enumerate(_RB_CFGS):
        if a == bt and b == T and d == XR and c == S and e == NW and f == CL and g == LD and h == FMT:
            return i
    return None


def rowblk_linear(x, rp, cfg=None, S=None, NW=None, CL=1, pdl=False, stamps=None, diag=0, LD=0):
    """x [M, K] bf16 @ w.T -> [M, N] bf16 from rowblk_pack(w, rows); None when no instantiation applies.
    diag (diagnostics only): 8 = copies only (no decode/mma), 16 = no x copies.
    CL = 2: x multicast over clusters of 2 row blocks. pdl = True: programmatic dependent launch (weights for the first
    S stages stream before the previous kernel finishes; only x waits). stamps: int64 [4 * CTAs] globaltimer probe.
    S = ring slots (None: the deep 1-CTA/SM ring; the small rings let 2 CTAs share an SM)."""
    if _rb is None or rp is None:
        return None
    m, k = x.shape
    if k != rp["K"]:
        return None
    fmt = rp.get("FMT", 0)
    if fmt and (pdl or LD or CL != 1):
        return None  # Glyd records: stage-by-stage TMA path only (consumers read the patch counts from smem)
    cfg = rowblk_cfg(m, rp["T"], S if not LD else (S or 6), rp["XR"], NW, CL, LD, fmt) if cfg is None else cfg
    if cfg is None or _rb.rowblk_smem(cfg, k, rp["esc_max"]) > 227 * 1024:
        return None
    out = torch.empty((m, rp["N"]), dtype=torch.bfloat16, device=x.device)
    rb_mod = _rb
    if stamps is not None or diag:  # lab probes: their own RB_LAB build (release kernels carry no stamp / diag code)
        if "lab" not in _RB_NOSTAMP:
            _RB_NOSTAMP["lab"] = _rb_build(lab=True)
        rb_mod = _RB_NOSTAMP["lab"]
    rb_mod.rowblk_run(x.contiguous(), rp["rec"], rp["tab"], rp["escw"], out, cfg, rp["esc_max"], int(bool(pdl)) | int(diag),
                   stamps if stamps is not None else _RB_NOSTAMP.setdefault(
                       x.device, torch.empty(0, dtype=torch.int64, device=x.device)), int(rp.get("base", 0)))
    return out


def _rb_selfcheck():
    """Bit-exact: every weight probed (x = scaled unit rows), escapes forced; plus random-x relative error. Both formats."""
    torch.manual_seed(0)
    for (n, k, rows) in ((2304, 8192, 18), (4096, 8192, 32), (8192, 4096, 64), (2304, 8192, 16), (8192, 1024, 64)):
        w = (torch.randn(n, k, device="cuda") / k ** 0.5).to(torch.bfloat16)
        w[5, 100] = 3e4; w[70, min(2000, k - 1)] = 1e-30; w[n - 1, k - 1] = 1e-38  # force escaped tiles
        w[17, 300] = -0.0
        for fmt in (0, 1):
            rp = rowblk_pack(w, rows) if fmt == 0 else rowblk_pack_glyd(w, rows)
            assert rp is not None, (n, k, rows, fmt)
            for m in (16, 32, 9, 8, 2):
                # probe: token t carries a single 2^p at column c -> out[t] is an exact (scaled) weight column
                bad = 0
                for c0 in range(0, k, m):
                    x = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
                    cols = torch.arange(c0, c0 + m, device="cuda").clamp_max(k - 1)
                    x[torch.arange(m, device="cuda"), cols] = 4.0
                    alt = (c0 // m) % 3
                    y = rowblk_linear(x, rp, NW=8 if alt == 1 else 4, CL=2 if alt == 2 and m > 8 else 1, pdl=alt == 2)
                    if alt == 0 and (c0 // m) % 2 == 0:
                        y = rowblk_linear(x, rp, LD=3)
                    if y is None:
                        y = rowblk_linear(x, rp)
                    ref = (w[:, cols].t().float() * 4.0).to(torch.bfloat16)
                    bad += int((y.float() != ref.float()).sum())  # +-0 compare equal
                    if m != 16:
                        break  # full sweep at m=16 only (cost); other m check the first block
                x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
                ref = x.double() @ w.double().T
                y = rowblk_linear(x, rp)
                err = float((y.double() - ref).norm() / ref.norm())
                print(f"rowblk fmt {fmt} {n}x{k} rows {rows} m {m}: probe mismatches {bad}, rel {err:.2e}, "
                      f"esc {rp['esc_frac']:.5f} max/stage {rp['esc_max']}", flush=True)
                assert bad == 0 and err < 1e-2, (n, k, rows, m, fmt, bad, err)
    print("notes:", LAB_ENV_NOTES)


if __name__ == "__main__":
    _rb_selfcheck()
# ---- end lib/proj_rowblk.py ----
_RB_PACKS = (("qkv_gate", 18), ("pooler", 32), ("unpooler", 64), ("o", 32))
_prepare_rb = prepare


def prepare(weights):
    state = _prepare_rb(weights)
    for layer, rows in _RB_PACKS:
        w = weights["unpooler"][:1024] if layer == "unpooler_slice" else weights[layer]
        state[f"rb_{layer}_{rows}"] = rowblk_pack(w.contiguous(), rows) if _rb is not None else None
    return state


def _rb_fn(rows, slots=None, nw=None, cl=1):
    def fn(data, state):
        x, cfg = data["x"], data["config"]
        layer = "unpooler_slice" if cfg["layer"] == "unpooler" and cfg["n"] == 1024 else cfg["layer"]
        rp = state.get(f"rb_{layer}_{rows}")
        y = rowblk_linear(x, rp, S=slots, NW=nw, CL=cl) if rp is not None and rp["N"] == cfg["n"] else None
        return y if y is not None else VARIANTS["sglang"](data, state)
    fn.cfg = dict(rb=rows, S=slots)
    return fn


for _r in (16, 18, 32, 64):
    VARIANTS[f"rb{_r}"] = _rb_fn(_r)
    for _s in (2, 3, 4, 5, 6, 8):
        VARIANTS[f"rb{_r}s{_s}"] = _rb_fn(_r, _s, 4)
    for _s in (3, 4, 5):
        VARIANTS[f"rb{_r}s{_s}w8"] = _rb_fn(_r, _s, 8)
        VARIANTS[f"rb{_r}s{_s}c2"] = _rb_fn(_r, _s, 4, 2)
_applicable_rb = applicable


def applicable(name, cfg):
    if not (name.startswith("rb") and name[2:4].isdigit()):
        return _applicable_rb(name, cfg)
    layer = "unpooler_slice" if cfg["layer"] == "unpooler" and cfg["n"] == 1024 else cfg["layer"]
    return _rb is not None and cfg["m"] <= 32 and (layer, int(name[2:4])) in _RB_PACKS


# ---- bench contract ----
_N = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096), "router": (256, 8192)}
_LOADS = [("decode 1", 1), ("decode 16", 16), ("decode 32", 32), ("verify 1", 8), ("verify 16", 128), ("verify 32", 256)]


def _cfg(layer, m):
    n, k = _N[layer]
    if layer == "unpooler" and m <= 8:
        n = 1024
    return {"m": m, "n": n, "k": k, "layer": layer}


def bench_cases():
    g = torch.Generator(device="cuda").manual_seed(0)
    out = []
    for load, m in _LOADS:
        for layer in _N:
            cfg = _cfg(layer, m)
            x = torch.randn((m, cfg["k"]), generator=g, device="cuda").to(torch.bfloat16)
            out.append((f"layer={layer} load={load} m={m}", {"x": x, "config": cfg}))
    return out


def reference(data, state):
    cfg = data["config"]
    return data["x"].double() @ state[cfg["layer"]][: cfg["n"]].double().T


def tolerance(cfg):
    return 1e-4 if cfg["layer"] == "router" else 1e-2  # coarse; the judge's per-row checks are stricter


def case_key(cfg):
    return cfg["layer"], cfg["m"]


# ---- generated by lab/okclab.py compose from cand_cuda.py: best measured variant per case_key ----
_DISPATCH = {
 "o:1": "cu_r2_w8_u4_s1",
 "o:16": "sglang",
 "o:32": "sglang",
 "o:8": "sglang",
 "o:128": "torch_mm",
 "o:256": "lt_0",
 "pooler:1": "cy_r1_w16_p2_s1",
 "pooler:16": "rsw",
 "pooler:32": "rsw",
 "pooler:8": "cy_r1_w16_p2_s1",
 "pooler:128": "pg_0",
 "pooler:256": "lt_3",
 "qkv_gate:1": "cl_r1_w8_u4_k2",
 "qkv_gate:16": "pg_2",
 "qkv_gate:32": "pg_3",
 "qkv_gate:8": "pg_2",
 "qkv_gate:128": "pg_1",
 "qkv_gate:256": "sglang",
 "router:1": "prz",
 "router:16": "prz",
 "router:32": "prz",
 "router:8": "prz",
 "router:128": "prz",
 "router:256": "prz",
 "unpooler:1": "tg_n8_s16_u4",
 "unpooler:16": "rsw",
 "unpooler:32": "rsw",
 "unpooler:8": "tg_n8_s16_u4",
 "unpooler:128": "sglang",
 "unpooler:256": "sglang"
}

# arch-proj (lib/proj_rowblk.py): reduction-free 12-bit row blocks where they beat v11 in a same-process ABBA bench
# (H200, Oct 23; v11-pick/rowblk judge-us): pooler m=1 16.3/15.5, m=8 17.9/15.4, m=16 17.2/15.8, m=32 18.1/16.3;
# unpooler m=16 16.7/15.7, m=32 18.0/16.4; qkv m=1 12.7/12.2, m=8 12.2/12.0; o m=8 6.7/6.3, m=16 6.7/6.5.
_DISPATCH.update({"pooler:1": "rb32s5", "pooler:8": "rb32s5", "pooler:16": "rb32s5", "pooler:32": "rb32s5",
                  "unpooler:16": "rb64s3", "unpooler:32": "rb64s3", "qkv_gate:1": "rb18s4", "qkv_gate:8": "rb18s4",
                  "o:8": "rb32s4", "o:16": "rb32s4"})


# projections-5: router at 1 token = lib/proj_gemm.py router_rnr1 (one FP32 row per CTA over all K, no reduction;
# local judge 4.24 vs prz 5.22-5.39 calibrated us)
def _rnr1(data, state):
    y = router_rnr1(data["x"], state["router"])
    return y if y is not None else VARIANTS["prz"](data, state)


VARIANTS["rnr1"] = _rnr1
_DISPATCH["router:1"] = "rnr1"


def _pick(cfg, _cache={}):
    """The measured winner for this (group, size); else the nearest measured size in the group; else SAFE."""
    g, s = case_key(cfg)
    hit = _cache.get((g, s))
    if hit is None:
        near = [(abs(int(k.rsplit(":", 1)[1]) - s), v) for k, v in _DISPATCH.items() if k.rsplit(":", 1)[0] == g]
        hit = _cache[(g, s)] = min(near)[1] if near else SAFE
    return hit


def kernel_fn(data, state):
    return VARIANTS[_pick(data["config"])](data, state)


# ---- lane-1024-proj: stream-floor GEMV (lib/proj_sf.py): K-permuted x, no smem ring, full K per CTA ----
# ---- begin lib/proj_sf.py (bundled from okc/lib) ----
"""Stream-floor GEMV for 1-16 tokens (owner: muse_bf16_proj lane-1024-proj; BEAM.md "How could #1 be at 1.561x" 6-7).

Used by: muse_bf16_proj (sub_v14). API (plain tensors, CUDA-graph capturable, no workspace, no atomics, no grid barrier):
    pk = sf_pack(w, g12=False)       # prepare(): w [N, K] bf16 -> K-permuted A-fragment stream (bf16, or Glyd 12-bit)
    y  = sf_linear(x, pk, cfg)       # x [M, K] bf16 (M <= 8*NT) -> [M, N] bf16, or None when cfg does not apply
cfg = (W, NU, R, NT): W warps per CTA (each owns K/W), NU 4-tile units of loads in flight per lane, R 16-row tiles per
CTA (x reuse), NT token groups of 8. Grid N/(16R), FULL K per CTA: no split-K.
Why it is fast: the loading threads consume their own data (no smem ring: a one-thread bulk ring costs 2.2-2.7 us fixed
vs 1.75-1.9 for this stream, lab/c0_bench.py), and W's K order is permuted in prepare() so each lane's x for 4 k16 tiles
is one contiguous 32 B run (2 x LDG.128) instead of 8 scattered 4 B L2 loads, which cost 1.3-3.4 us (lab/sf_gemv.py).
12-bit (g12): Glyd byte split (lib/proj_glyd.py format idea; low byte kept, high byte as a 4-bit code from one
per-matrix base), 1536 B per (row tile, 4 tiles); out-of-window values are exact fp32 deltas applied in the epilogue
(delta * x precomputed into smem at kernel start; exact on one-hot probe rows). Bit-exact weights.
Measured (H200, judge-calibrated us, one process, lab/g5_gemv.py): qkv m=1/8/16 bf16 10.9/11.2/11.8 vs cuBLAS
14.4/14.7/14.3; o m=1/8/16 5.8/5.8/6.2 vs 7.0/6.9/6.9; unpooler slice m=1/8 4.5/4.5 vs 7.1/7.2; pooler m=1 g12 14.75
vs 21.8. Loses at m=32 (x L2 re-reads) and g12 loses to bf16 on qkv (decode chain shortens bytes in flight).
"""
import os as _os
import time as _time

import torch

globals().setdefault("LAB_ENV_NOTES", [])

SF_CFGS_BF16 = [(16, 2, 1, 1), (8, 2, 1, 1), (8, 4, 1, 1), (16, 2, 2, 2), (8, 2, 2, 2)]
SF_CFGS_G12 = [(16, 2, 1, 1), (8, 2, 1, 1), (8, 4, 1, 1)]
_SF_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace sfp {
__device__ __forceinline__ uint4 sfp_ldw(const uint4* p){uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p)); return r;}
__device__ __forceinline__ void sfp_mma(float (&d)[4], uint4 a, uint32_t b0, uint32_t b1){
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1)); }
template<int W,int NU,int R,int NT,bool PDL>
__global__ void __launch_bounds__(W*32) sfp_bf16_k(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int M, int N, int K){
  constexpr int P=4;
  const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2, t=lane&3;
  const int KT=K>>4, per=KT/W, kt0=warp*per, units=per/P;
  const uint4* wp=w+((size_t)blockIdx.x*R*KT+kt0)*32+lane;
  const uint4* xr[NT]; bool ok[NT];
  #pragma unroll
  for(int n=0;n<NT;n++){ const int tok=g+8*n; ok[n]=tok<M; xr[n]=reinterpret_cast<const uint4*>(x+(size_t)(ok[n]?tok:0)*K+kt0*16+16*t); }
  float acc[R][NT][4];
  #pragma unroll
  for(int r=0;r<R;r++)
  #pragma unroll
  for(int n=0;n<NT;n++){ acc[r][n][0]=acc[r][n][1]=acc[r][n][2]=acc[r][n][3]=0.f; }
  uint4 a[NU][R][P]; uint4 xx[NU][NT][2];
  auto loadw=[&](int slot,int u){
    #pragma unroll
    for(int r=0;r<R;r++)
    #pragma unroll
    for(int j=0;j<P;j++) a[slot][r][j]=sfp_ldw(wp+((size_t)r*KT+u*P+j)*32); };
  auto loadx=[&](int slot,int u){
    #pragma unroll
    for(int n=0;n<NT;n++){ if(ok[n]){ xx[slot][n][0]=__ldg(xr[n]+u*8); xx[slot][n][1]=__ldg(xr[n]+u*8+1);} else { xx[slot][n][0]=make_uint4(0,0,0,0); xx[slot][n][1]=xx[slot][n][0]; } } };
  auto load=[&](int slot,int u){ loadw(slot,u); loadx(slot,u); };
  auto use=[&](int slot){
    #pragma unroll
    for(int n=0;n<NT;n++){ const uint32_t* xv=reinterpret_cast<const uint32_t*>(&xx[slot][n][0]);
      #pragma unroll
      for(int r=0;r<R;r++)
      #pragma unroll
      for(int j=0;j<P;j++) sfp_mma(acc[r][n],a[slot][r][j],xv[2*j],xv[2*j+1]); } };
  if constexpr (PDL) {  // decode-7: PDL dependent - release the successor, issue the first weights, then wait for x
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    #pragma unroll
    for(int d=0;d<NU-1;d++) if(d<units) loadw(d,d);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    #pragma unroll
    for(int d=0;d<NU-1;d++) if(d<units) loadx(d,d);
  } else {
    #pragma unroll
    for(int d=0;d<NU-1;d++) if(d<units) load(d,d);
  }
  for(int u0=0;u0<units;u0+=NU){
    #pragma unroll
    for(int d=0;d<NU;d++){ const int u=u0+d; if(u>=units) break;
      if(u+NU-1<units) load((d+NU-1)%NU,u+NU-1);
      use(d); }
  }
  extern __shared__ float red[];  // [W][R*NT*4][32]
  #pragma unroll
  for(int r=0;r<R;r++)
  #pragma unroll
  for(int n=0;n<NT;n++)
  #pragma unroll
  for(int q=0;q<4;q++) red[((warp*R+r)*NT*4+n*4+q)*32+lane]=acc[r][n][q];
  __syncthreads();
  for(int i=warp;i<R*NT*4;i+=W){
    float s=0.f;
    for(int ww=0;ww<W;ww++) s+=red[(ww*R*NT*4+i)*32+lane];
    const int r=i/(NT*4), n=(i/4)%NT, q=i%4;
    const int feat=(blockIdx.x*R+r)*16+g+8*(q>>1), tok=8*n+2*t+(q&1);
    if(tok<M) out[(size_t)tok*N+feat]=__float2bfloat16(s);
  }
}
}  // namespace sfp
using namespace sfp;
template <typename F, typename... A>
static void sfp_pdl_launch(F f, int grid, int threads, int smem, cudaStream_t s, A... args) {
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(grid); cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = smem; cfg.stream = s;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1; cfg.attrs = at; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, f, args...)); }
void sfp_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor out, int W, int NU, int R, int NT, int64_t pdl){
  int M=x.size(0), K=x.size(1), N=out.size(1); auto s=at::cuda::getCurrentCUDAStream();
  auto xp=(const __nv_bfloat16*)x.data_ptr(); auto wp=(const uint4*)w.data_ptr(); auto op=(__nv_bfloat16*)out.data_ptr();
  int smem=W*R*NT*4*32*4;
  @@CASES_BF16@@
  TORCH_CHECK(false,"no sfp_bf16 variant");
}

template <uint32_t B> __device__ __forceinline__ uint32_t sfp_madlo(uint32_t a, uint32_t c) {
  uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r; }
template <uint32_t SEL> __device__ __forceinline__ uint32_t sfp_prmt(uint32_t a, uint32_t b) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SEL)); return r; }
__device__ __forceinline__ uint32_t sfp_hi4(uint32_t x, uint32_t base4) {
  uint32_t t; asm("and.b32 %0, %1, 0x08080808;" : "=r"(t) : "r"(x));
  uint32_t h; asm("add.u32 %0, %1, %2;" : "=r"(h) : "r"(sfp_madlo<15u>(t, x)), "r"(base4)); return h; }
__device__ __forceinline__ uint4 sfp_gdec(uint32_t L0, uint32_t L1, uint32_t codes, uint32_t base4) {
  uint32_t x0; asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x0) : "r"(codes));
  uint32_t x1; asm("shr.b32 %0, %1, 4;" : "=r"(x1) : "r"(codes));
  asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x1) : "r"(x1));
  const uint32_t h0 = sfp_hi4(x0, base4), h1 = sfp_hi4(x1, base4);
  uint4 a; a.x = sfp_prmt<0x5140>(L0, h0); a.y = sfp_prmt<0x7362>(L0, h0); a.z = sfp_prmt<0x5140>(L1, h1); a.w = sfp_prmt<0x7362>(L1, h1);
  return a; }
// 12-bit Glyd stream GEMV: per (row tile, 4-tile group) 1536 B = [lo: 32 lanes x 32 B][codes: 32 lanes x 16 B].
// Exceptions (code 0, decoded != true): per-CTA list (row_local, real k, fp32 delta), cap EXC; delta*x precomputed
// into smem at kernel start, added in the epilogue (exact for one-hot probe rows).
template<int W,int NU,int R,int NT>
__global__ void __launch_bounds__(W*32) sfp_g12_k(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ w,
    const int4* __restrict__ exc, const int* __restrict__ excn, __nv_bfloat16* __restrict__ out, int M, int N, int K, uint32_t base4){
  constexpr int P=4, EXC=64;
  const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2, t=lane&3;
  const int KT=K>>4, per=KT/W, kt0=warp*per, units=per/P, G=KT/4;
  const uint4* wp=w+((size_t)blockIdx.x*R*G+kt0/4)*96+lane*2;   // 1536 B = 96 uint4 per group
  __shared__ float corr[EXC*16]; __shared__ int crow[EXC];
  const int ne=excn[blockIdx.x];
  for(int i=threadIdx.x;i<ne*16;i+=W*32){ const int e=i>>4, tok=i&15; const int4 ex=exc[blockIdx.x*EXC+e];
    if(tok==0) crow[e]=ex.x; corr[i]= tok<M ? __int_as_float(ex.z)*__bfloat162float(x[(size_t)tok*K+ex.y]) : 0.f; }
  const uint4* xr[NT]; bool ok[NT];
  #pragma unroll
  for(int n=0;n<NT;n++){ const int tok=g+8*n; ok[n]=tok<M; xr[n]=reinterpret_cast<const uint4*>(x+(size_t)(ok[n]?tok:0)*K+kt0*16+16*t); }
  float acc[R][NT][4];
  #pragma unroll
  for(int r=0;r<R;r++)
  #pragma unroll
  for(int n=0;n<NT;n++){ acc[r][n][0]=acc[r][n][1]=acc[r][n][2]=acc[r][n][3]=0.f; }
  uint4 a[NU][R][3]; uint4 xx[NU][NT][2];
  auto load=[&](int slot,int u){
    #pragma unroll
    for(int r=0;r<R;r++){ const uint4* q=wp+((size_t)r*G+u)*96;
      a[slot][r][0]=sfp_ldw(q); a[slot][r][1]=sfp_ldw(q+1); a[slot][r][2]=sfp_ldw(q+64-lane*2+lane); }
    #pragma unroll
    for(int n=0;n<NT;n++){ if(ok[n]){ xx[slot][n][0]=__ldg(xr[n]+u*8); xx[slot][n][1]=__ldg(xr[n]+u*8+1);} else { xx[slot][n][0]=make_uint4(0,0,0,0); xx[slot][n][1]=xx[slot][n][0]; } } };
  auto use=[&](int slot){
    #pragma unroll
    for(int r=0;r<R;r++){
      const uint32_t* lo=reinterpret_cast<const uint32_t*>(&a[slot][r][0]); const uint32_t* cd=reinterpret_cast<const uint32_t*>(&a[slot][r][2]);
      #pragma unroll
      for(int j=0;j<P;j++){ const uint4 wa=sfp_gdec(lo[2*j],lo[2*j+1],cd[j],base4);
        #pragma unroll
        for(int n=0;n<NT;n++){ const uint32_t* xv=reinterpret_cast<const uint32_t*>(&xx[slot][n][0]); sfp_mma(acc[r][n],wa,xv[2*j],xv[2*j+1]); } } } };
  #pragma unroll
  for(int d=0;d<NU-1;d++) if(d<units) load(d,d);
  for(int u0=0;u0<units;u0+=NU){
    #pragma unroll
    for(int d=0;d<NU;d++){ const int u=u0+d; if(u>=units) break;
      if(u+NU-1<units) load((d+NU-1)%NU,u+NU-1);
      use(d); }
  }
  extern __shared__ float red[];
  #pragma unroll
  for(int r=0;r<R;r++)
  #pragma unroll
  for(int n=0;n<NT;n++)
  #pragma unroll
  for(int q=0;q<4;q++) red[((warp*R+r)*NT*4+n*4+q)*32+lane]=acc[r][n][q];
  __syncthreads();
  for(int i=warp;i<R*NT*4;i+=W){
    float s=0.f;
    for(int ww=0;ww<W;ww++) s+=red[(ww*R*NT*4+i)*32+lane];
    const int r=i/(NT*4), n=(i/4)%NT, q=i%4;
    const int rl=r*16+g+8*(q>>1), feat=blockIdx.x*R*16+rl, tok=8*n+2*t+(q&1);
    for(int e=0;e<ne;e++) if(crow[e]==rl && tok<16) s+=corr[e*16+tok];
    if(tok<M) out[(size_t)tok*N+feat]=__float2bfloat16(s);
  }
}
void sfp_g12(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor excn, torch::Tensor out, int W, int NU, int R, int NT, int64_t base4){
  int M=x.size(0), K=x.size(1), N=out.size(1); auto s=at::cuda::getCurrentCUDAStream();
  auto xp=(const __nv_bfloat16*)x.data_ptr(); auto wp=(const uint4*)w.data_ptr(); auto op=(__nv_bfloat16*)out.data_ptr();
  auto ep=(const int4*)exc.data_ptr(); auto np=(const int*)excn.data_ptr();
  int smem=W*R*NT*4*32*4;
  @@CASES_G12@@
  TORCH_CHECK(false,"no sfp_g12 variant");
}
"""
_SF_SRC = _SF_SRC.replace("@@CASES_BF16@@", "\n".join(
    f"  if(W=={a}&&NU=={b}&&R=={c}&&NT=={d}&&!pdl){{ auto f=sfp_bf16_k<{a},{b},{c},{d},false>; if(smem>48*1024) cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); f<<<N/(16*{c}),{a}*32,smem,s>>>(xp,wp,op,M,N,K); return; }}\n"
    f"  if(W=={a}&&NU=={b}&&R=={c}&&NT=={d}&&pdl){{ auto f=sfp_bf16_k<{a},{b},{c},{d},true>; if(smem>48*1024) cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); sfp_pdl_launch(f,N/(16*{c}),{a}*32,smem,s,xp,wp,op,M,N,K); return; }}"
    for a, b, c, d in SF_CFGS_BF16)).replace("@@CASES_G12@@", "\n".join(
    f"  if(W=={a}&&NU=={b}&&R=={c}&&NT=={d}){{ auto f=sfp_g12_k<{a},{b},{c},{d}>; if(smem>48*1024) cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); f<<<N/(16*{c}),{a}*32,smem,s>>>(xp,wp,ep,np,op,M,N,K,(uint32_t)base4); return; }}"
    for a, b, c, d in SF_CFGS_G12))
_sf = None
try:
    from torch.utils.cpp_extension import load_inline as _sf_load_inline
    _sf_t0 = _time.time()
    _os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    _sf = bg_build(lambda: _sf_load_inline("okc_lib_proj_sf2", cpp_sources="void sfp_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor out, int W, int NU, int R, int NT, int64_t pdl); "
                          "void sfp_g12(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor excn, torch::Tensor out, int W, int NU, int R, int NT, int64_t base4);",
                          cuda_sources=_SF_SRC, functions=["sfp_bf16", "sfp_g12"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
    LAB_ENV_NOTES.append("proj_sf_compile %.0fs" % (_time.time() - _sf_t0))
except Exception as _e:  # noqa: BLE001
    LAB_ENV_NOTES.append("proj_sf_compile_error %s: %s" % (type(_e).__name__, str(_e)[-700:].replace("\n", " | ")))


def sf_kperm(K):
    idx = []
    for base in range(0, K, 64):
        for j in range(4):
            for kv in range(16):
                idx.append(base + 16 * ((kv % 8) // 2) + 4 * j + 2 * (kv >= 8) + kv % 2)
    return torch.tensor(idx)


def sf_repack(w):
    N, K = w.shape
    lane = torch.arange(32).view(32, 1); j = torch.arange(8).view(1, 8)
    r = lane // 4 + 8 * ((j // 2) % 2); c = (lane % 4) * 2 + (j % 2) + 8 * (j // 4)
    idx = (r * 16 + c).reshape(-1).to(w.device)
    return w.view(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(N // 16, K // 16, 256)[:, :, idx].contiguous()


def sf_pack_g12(w, R, EXC=64):
    """w [N, K] bf16 -> Glyd 12-bit stream (K-permuted, A-fragment order, 1536 B per (row tile, 4-tile group)) +
    per-CTA exception list (row_local, real k, fp32 delta). Returns None if any CTA has > EXC exceptions."""
    N, K = w.shape
    perm = sf_kperm(K).to(w.device)
    wp = w[:, perm].contiguous()
    f = sf_repack(wp).view(torch.int16).to(torch.int32) & 0xFFFF            # [NT16, KT, 256] (lane-major 32 x 8)
    hi, lo = f >> 8, f & 0xFF
    e71 = hi & 127
    hist = torch.bincount(e71.flatten(), minlength=128)
    win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    off = e71 - base
    inw = (off >= 0) & (off <= 7)
    code = torch.where(inw, (hi >> 7) * 8 + off, torch.zeros_like(off))
    dec = torch.where(inw, f, (base << 8) | lo)
    T16, KT = f.shape[0], f.shape[1]
    G = KT // 4
    lo8 = lo.to(torch.uint8).view(T16, G, 4, 32, 8).permute(0, 1, 3, 2, 4).reshape(T16, G, 32 * 32)   # lane: 4 tiles x 8 B
    c = code.view(T16, G, 4, 32, 8)
    cw = (c[..., 0] | (c[..., 1] << 8) | (c[..., 2] << 16) | (c[..., 3] << 24) | (c[..., 4] << 4) | (c[..., 5] << 12)
          | (c[..., 6] << 20) | (c[..., 7] << 28))                                                   # [T16, G, 4, 32]
    cw = cw.permute(0, 1, 3, 2).contiguous().to(torch.int64)
    cw = torch.where(cw >= 2 ** 31, cw - 2 ** 32, cw).to(torch.int32).view(torch.uint8).view(T16, G, 512)
    stream = torch.cat([lo8, cw], dim=2).contiguous()                                                  # [T16, G, 1536]
    # exceptions in matrix coordinates: rebuild the decoded matrix (virtual k) and diff
    lane = torch.arange(32).view(32, 1); j = torch.arange(8).view(1, 8)
    rr = (lane // 4 + 8 * ((j // 2) % 2)).reshape(-1).to(w.device); cc = ((lane % 4) * 2 + (j % 2) + 8 * (j // 4)).reshape(-1).to(w.device)
    bad = (dec != f).nonzero()                                                                         # (tile, kt, pos)
    ncta = N // (16 * R)
    exc = torch.zeros(ncta, EXC, 4, dtype=torch.int32, device=w.device)
    excn = torch.zeros(ncta, dtype=torch.int32, device=w.device)
    if len(bad):
        tl, kt, pos = bad[:, 0], bad[:, 1], bad[:, 2]
        row = tl * 16 + rr[pos]; kv = kt * 16 + cc[pos]
        kreal = perm[kv]
        tv = f[tl, kt, pos].to(torch.int16).view(torch.bfloat16).float() if False else None
        true = w[row, kreal].float()
        dv = (dec[tl, kt, pos] << 16).view(torch.float32)
        delta = true - dv
        cta = row // (16 * R)
        counts = torch.bincount(cta, minlength=ncta)
        if int(counts.max()) > EXC:
            return None
        order = torch.argsort(cta)
        cta, row, kreal, delta = cta[order], row[order], kreal[order], delta[order]
        start = torch.cumsum(counts, 0) - counts
        slot = torch.arange(len(cta), device=w.device) - start[cta]
        exc[cta, slot, 0] = (row - cta * 16 * R).int()
        exc[cta, slot, 1] = kreal.int()
        exc[cta, slot, 2] = delta.view(torch.int32)
        excn = counts.int()
    return dict(stream=stream, exc=exc, excn=excn, base4=base * 0x01010101, nexc=len(bad))



def sf_pack(w, g12=False, R=1):
    """Prepare-time pack. bf16: {"w": K-permuted fragments}. g12: Glyd 12-bit stream + exceptions, or None when a CTA
    has more than 64 exceptions (then use the bf16 pack)."""
    N, K = w.shape
    if N % 16 or K % 64:
        return None
    if g12:
        q = sf_pack_g12(w.contiguous(), R)
        if q is None:
            return None
        q.update(N=N, K=K, g12=True, R=R)
        return q
    return dict(w=sf_repack(w[:, sf_kperm(K).to(w.device)].contiguous()), N=N, K=K, g12=False)


def sf_linear(x, pk, cfg, pdl=False):
    """x [M, K] bf16 -> [M, N] bf16 with cfg = (W, NU, R, NT); None when it does not apply (fall back).
    pdl=True (bf16 only, decode-7): launched as a PDL dependent; releases its successor at entry and issues its first
    NU-1 weight units before griddepcontrol.wait (x is read after it)."""
    if _sf is None or pk is None:
        return None
    W, NU, R, NT = cfg
    M, K = x.shape
    N = pk["N"]
    if K != pk["K"] or M > 8 * NT or N % (16 * R) or (K // 16) % (W * 4) or (K // 16) // W // 4 < max(1, NU - 1):
        return None
    if pk["g12"] and (pdl or cfg not in SF_CFGS_G12 or pk["R"] != R):
        return None
    if not pk["g12"] and cfg not in SF_CFGS_BF16:
        return None
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    x = x.contiguous()
    if pk["g12"]:
        _sf.sfp_g12(x, pk["stream"], pk["exc"], pk["excn"], out, W, NU, R, NT, pk["base4"])
    else:
        _sf.sfp_bf16(x, pk["w"], out, W, NU, R, NT, int(pdl))
    return out


def _sf_selfcheck():
    torch.manual_seed(1)
    for N, K in ((2304, 8192), (8192, 1024), (1024, 4096), (4096, 8192)):
        w = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
        for g12 in (False, True):
            pk = sf_pack(w, g12)
            for M in (1, 5, 8, 9, 16):
                for cfg in (SF_CFGS_G12 if g12 else SF_CFGS_BF16):
                    x = torch.randn(M, K, device="cuda").to(torch.bfloat16)
                    y = sf_linear(x, pk, cfg)
                    if y is None:
                        continue
                    if not g12:
                        assert torch.equal(sf_linear(x, pk, cfg, pdl=True), y), (N, K, M, cfg, "pdl")
                    ref = x.double() @ w.double().T
                    err = float((y.double() - ref).norm() / ref.norm())
                    xp = torch.zeros(M, K, device="cuda", dtype=torch.bfloat16); kk = torch.randint(0, K, (M,))
                    xp[torch.arange(M), kk] = 1.0
                    exact = torch.equal(sf_linear(xp, pk, cfg).float(), w[:, kk].T.float())
                    assert err < 1e-2 and exact, (N, K, g12, M, cfg, err, exact)
    print("proj_sf selfcheck ok", LAB_ENV_NOTES)


if __name__ == "__main__":
    _sf_selfcheck()
# ---- end lib/proj_sf.py ----
_prepare_sf = prepare


def prepare(weights):
    state = _prepare_sf(weights)
    if _sf is not None:
        state["sf_qkv_gate"] = sf_pack(weights["qkv_gate"].contiguous())
        state["sf_o"] = sf_pack(weights["o"].contiguous())
        state["sf_unpooler_slice"] = sf_pack(weights["unpooler"][:1024].contiguous())
        state["sf_pooler_g12"] = sf_pack(weights["pooler"].contiguous(), g12=True)
    return state


def _sf_fn(cfg, g12, fallback):
    def fn(data, state):
        x, c = data["x"], data["config"]
        layer = "unpooler_slice" if c["layer"] == "unpooler" and c["n"] == 1024 else c["layer"]
        pk = state.get(f"sf_{layer}{'_g12' if g12 else ''}")
        y = sf_linear(x, pk, cfg) if pk is not None and pk["N"] == c["n"] else None
        return y if y is not None else VARIANTS[fallback](data, state)
    return fn


# H200 judge-calibrated us, one process vs cuBLAS (lab/g5_gemv.py): qkv m=1/8/16 10.9/11.2/11.8 (cuBLAS 14.4/14.7/14.3),
# o m=1/8/16 5.8/5.8/6.2 (7.0/6.9/6.9), unpooler slice m=1/8 4.5/4.5 (7.1/7.2), pooler m=1 12-bit 14.75 (21.8).
for _key, _cfg, _g in (("qkv_gate:1", (16, 2, 1, 1), False), ("qkv_gate:8", (16, 2, 1, 1), False),
                       ("qkv_gate:16", (16, 2, 2, 2), False), ("o:1", (8, 2, 1, 1), False), ("o:8", (8, 2, 1, 1), False),
                       ("o:16", (8, 2, 2, 2), False), ("unpooler:1", (16, 2, 1, 1), False),
                       ("unpooler:8", (16, 2, 1, 1), False), ("pooler:1", (16, 2, 1, 1), True)):
    VARIANTS["sf_" + _key] = _sf_fn(_cfg, _g, _DISPATCH[_key])
    _DISPATCH[_key] = "sf_" + _key


# ---- lane-1024-proj: Guild t/5 #p14 orientation for o at 32 tokens: out^T = W @ x^T, BN64/BK128, 4 warps, 6 stages ----
# (lab/wxt_bench.py, H200 cal us one process: o m=32 6.08 vs cuBLAS 6.67; loses to proj_sf at m=16 and on qkv m=32)
import triton as _wxt_triton
import triton.language as _wxt_tl


@_wxt_triton.jit
def _wxt_kernel(w_ptr, x_ptr, o_ptr, M, N, K, BN: _wxt_tl.constexpr, BM: _wxt_tl.constexpr, BK: _wxt_tl.constexpr):
    pid = _wxt_tl.program_id(0)
    rn = pid * BN + _wxt_tl.arange(0, BN)
    rm = _wxt_tl.arange(0, BM)
    rk = _wxt_tl.arange(0, BK)
    acc = _wxt_tl.zeros((BN, BM), dtype=_wxt_tl.float32)
    wp = w_ptr + rn[:, None] * K + rk[None, :]
    xp = x_ptr + rm[None, :] * K + rk[:, None]
    for k in range(0, K, BK):
        a = _wxt_tl.load(wp + k)
        b = _wxt_tl.load(xp + k, mask=rm[None, :] < M, other=0.0)
        acc = _wxt_tl.dot(a, b, acc)
    _wxt_tl.store(o_ptr + rm[None, :] * N + rn[:, None], acc.to(_wxt_tl.bfloat16), mask=rm[None, :] < M)


def _wxt_o(data, state):
    x, c = data["x"], data["config"]
    M, K = x.shape
    w = state["wxt_o"]
    if M > 32 or M < 17 or c["layer"] != "o" or K != w.shape[1] or c["n"] != w.shape[0]:
        return VARIANTS["sglang"](data, state)
    o = torch.empty(M, w.shape[0], dtype=torch.bfloat16, device=x.device)
    _wxt_kernel[(w.shape[0] // 64,)](w, x.contiguous(), o, M, w.shape[0], K, BN=64, BM=32, BK=128, num_warps=4, num_stages=6)
    return o


_prepare_wxt = prepare


def prepare(weights):
    state = _prepare_wxt(weights)
    state["wxt_o"] = weights["o"].contiguous()
    return state


VARIANTS["wxt_o"] = _wxt_o
_DISPATCH["o:32"] = "wxt_o"


# ---- lane-1026-proj: router m = 2..32 on lib/proj_gemm.py router_prs (x on wgmma A, weights [hi 32; lo 32] on B: a CTA
# owns 32 router rows, K split 16 ways -> half prz's red.add volume, reds straight from registers). H200 paired raw us vs
# prz, m = 8/16/32: -0.23..-0.49 (lab/prs_dev.py, prof/trace_prs_*.txt; BEAM 28).
_prepare_prs = prepare


def prepare(weights):
    state = _prepare_prs(weights)
    if _pg is not None:
        state["router_wsw"] = router_pack_sw(weights["router"].contiguous())
        state["router_prs_epoch"] = torch.zeros(1024, dtype=torch.int32, device=weights["router"].device)
    return state


def _prs(data, state):
    x, cfg = data["x"], data["config"]
    y = router_prs(x, state["router_wsw"], state["router_prs_epoch"], cfg["n"]) if "router_wsw" in state else None
    return y if y is not None else VARIANTS["prz"](data, state)


VARIANTS["prs"] = _prs
for _key in ("router:8", "router:16", "router:32", "router:128", "router:256"):
    _DISPATCH[_key] = "prs"


# ---- lane proj (Oct 25): pinned cuBLASLt algorithms from an exhaustive search (lib/proj_lt.py) ----
# H200 one process, cold L2, raw us (muse_bf16_proj/lab/prof/nathen/lt_search_1.txt): ours(v21) -> pin
# pooler m=128 25.60 -> 23.65, m=256 32.32 -> 27.89; unpooler m=128 23.38 -> 22.67, m=256 28.62 -> 27.86;
# qkv m=256 23.33 -> 21.66. (qkv m=128 skc 19.68 ties the best pin 19.58; o m=128/256 no pin beats ours.)
# ---- begin lib/proj_lt.py (bundled from okc/lib) ----
"""Pinned cuBLASLt algorithms for the projections at 128/256 tokens (owner: muse_bf16_proj lane proj, Oct 24).

Used by: muse_bf16_proj (sub_v22+). Offered to decode_layer / prefill (same weights, same verify-load token counts).
API (plain tensors, CUDA-graph capturable, no atomics, no grid barrier):
    st = plt_prepare(weights)            # prepare(): {"qkv_gate": W [N, K] bf16, ...}; restores PLT_PINS, untimed
    y  = plt_linear(x, name, n, st)      # x [M, K] bf16 -> [M, N] bf16 = x @ W.T, or None when (M, name) is not pinned
Mechanism (learned from NathenFernandes/muse-bf16-proj v18, MIT, submission.py:2314 tt_lt; our own implementation):
SGLang's cuBLAS call takes the default heuristic's first algorithm for W [N, K] as an op-T operand. cuBLASLt offers
far more kernels than its heuristic ranks, and a different weight orientation (W^T stored [K, N] contiguous, op N, the
"NN" layouts) exposes nvjet tiles the TN problem never gets (e.g. 128x64 "v" kernels, coopA/coopB). We search every
(algo id x tile x stage x cluster x layout) offline on the H200 (muse_bf16_proj/lab/lt_search.py, cold L2, paired)
and pin the winner's 9 config fields here; prepare() rebuilds exactly that algorithm (cublasLtMatmulAlgoInit +
ConfigSetAttribute), refuses it unless cublasLtMatmulAlgoCheck passes with FP32 accumulation and no TF32 inputs, and
checks the output against the default path on a random x. Any refusal leaves the shape on the caller's fallback.
Numerics: FP32 accumulate, BF16 out, split-K only with an FP32 (compute-type) reduction: the same contract as
cuBLAS's default path; finite for every input whose exact product is finite in FP32.
Config fields (cublasLtMatmulAlgoConfigAttributes_t 0..8): algo id, tile id, split-K, reduction scheme, CTA swizzle,
custom option, stages id, inner shape id, cluster shape id. Layouts: bit 0 = row-order descriptors, bit 1 = W^T stored.
"""
import torch
from torch.utils.cpp_extension import load_inline

_PLT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <vector>
#include <set>
#include <array>
#define PLTCK(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, #x)
using Cfg = std::array<int64_t, 9>;
static cublasLtHandle_t PH = nullptr;
struct Plt {
  cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c;
  int64_t M, N, K, layout;
  std::vector<cublasLtMatmulAlgo_t> algos; std::vector<size_t> ws; std::set<Cfg> seen;
};
static std::vector<Plt> PL;
static int64_t PLT_WS = 0;

static Cfg cfg_of(const cublasLtMatmulAlgo_t& a) {
  Cfg c{};
  for (int i = 0; i < 9; ++i) {
    size_t wr = 0;
    if (i >= 7) { uint16_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, 2, &wr); c[i] = v; }
    else { uint32_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, 4, &wr); c[i] = v; }
  }
  return c;
}
static bool cfg_set(cublasLtMatmulAlgo_t& a, int i, int64_t val) {
  if (i >= 7) { uint16_t v = val; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, 2) == CUBLAS_STATUS_SUCCESS; }
  uint32_t v = val; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, 4) == CUBLAS_STATUS_SUCCESS;
}
static std::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t at) {
  size_t bytes = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, at, nullptr, 0, &bytes);
  if (!bytes) return {0};
  std::vector<uint32_t> v(bytes / 4);
  if (cublasLtMatmulAlgoCapGetAttribute(&a, at, v.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS) return {0};
  return v;
}

// row-major out[M,N] = x[M,K] @ W^T. layout bit1: weight tensor holds W^T [K,N]; bit0: row-order descriptors.
int64_t plt_new(int64_t M, int64_t N, int64_t K, int64_t layout, int64_t ws_bytes) {
  if (!PH) PLTCK(cublasLtCreate(&PH));
  PLT_WS = ws_bytes;
  Plt p; p.M = M; p.N = N; p.K = K; p.layout = layout;
  PLTCK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const bool row = layout & 1, wt = layout & 2;
  cublasOperation_t ta = (!row && !wt) ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t tb = (row && !wt) ? CUBLAS_OP_T : CUBLAS_OP_N;
  PLTCK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  PLTCK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (row) {  // A = x [M,K], B = W ([N,K] op T, or W^T [K,N] op N), D [M,N], all row order
    PLTCK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, M, K, K));
    PLTCK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, wt ? K : N, wt ? N : K, wt ? N : K));
    PLTCK(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, M, N, N));
    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    for (auto d : {p.a, p.b, p.c}) PLTCK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o)));
  } else {    // column-major D^T [N,M] = W-side [N,K] * x^T [K,M]
    PLTCK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, wt ? N : K, wt ? K : N, wt ? N : K));
    PLTCK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K));
    PLTCK(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, N));
  }
  PL.push_back(p);
  return PL.size() - 1;
}

// Admit an algorithm: FP32 accumulator, no TF32, split-K only with an FP32 reduction, passes AlgoCheck within PLT_WS.
static int64_t admit(Plt& p, const cublasLtMatmulAlgo_t& a) {
  Cfg c = cfg_of(a);
  if (p.seen.count(c)) return -1;
  p.seen.insert(c);
  if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
  if (c[2] <= 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
  uint64_t fl = 0; size_t wr = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &fl, sizeof(fl), &wr) != CUBLAS_STATUS_SUCCESS) return -1;
  if ((fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F) return -1;
  if (fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32) return -1;
  cublasLtMatmulHeuristicResult_t r{};
  if (cublasLtMatmulAlgoCheck(PH, p.op, p.a, p.b, p.c, p.c, &a, &r) != CUBLAS_STATUS_SUCCESS) return -1;
  if (r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > (size_t)PLT_WS) return -1;
  p.algos.push_back(a); p.ws.push_back(r.workspaceSize);
  return p.algos.size() - 1;
}

// Rebuild one algorithm from its 9 config fields; returns its index or -1.
int64_t plt_restore(int64_t pid, std::vector<int64_t> v) {
  Plt& p = PL.at(pid);
  cublasLtMatmulAlgo_t a{};
  if (cublasLtMatmulAlgoInit(PH, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             (int)v.at(0), &a) != CUBLAS_STATUS_SUCCESS) return -1;
  for (int i = 1; i < 9; ++i) if (!cfg_set(a, i, v[i]) && v[i] != 0) return -1;
  int64_t idx = admit(p, a);
  if (idx < 0) return -1;
  return cfg_of(p.algos[idx]) == Cfg{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]} ? idx : -1;
}

// Lab search: heuristic list (several workspace caps) + every algo id x tile x stage (x cluster shapes when the
// algorithm takes them) + split-K / swizzle / custom-option expansions of the heuristic's picks. Returns the count.
int64_t plt_enumerate(int64_t pid, int64_t exhaustive) {
  Plt& p = PL.at(pid);
  cublasLtMatmulPreference_t pref;
  PLTCK(cublasLtMatmulPreferenceCreate(&pref));
  std::vector<cublasLtMatmulAlgo_t> heur;
  for (uint64_t w : {uint64_t(0), uint64_t(4 << 20), uint64_t(PLT_WS)}) {
    PLTCK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &w, sizeof(w)));
    std::vector<cublasLtMatmulHeuristicResult_t> r(128);
    int got = 0;
    if (cublasLtMatmulAlgoGetHeuristic(PH, p.op, p.a, p.b, p.c, p.c, pref, 128, r.data(), &got) != CUBLAS_STATUS_SUCCESS) continue;
    for (int i = 0; i < got; ++i) if (r[i].state == CUBLAS_STATUS_SUCCESS) { heur.push_back(r[i].algo); admit(p, r[i].algo); }
  }
  cublasLtMatmulPreferenceDestroy(pref);
  if (!exhaustive) return p.algos.size();
  for (auto a : heur) {
    for (int sk : {2, 3, 4, 6, 8}) { auto b = a; if (cfg_set(b, 2, sk) && cfg_set(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) admit(p, b); }
    for (int sw = 0; sw <= 1; ++sw) for (int cu = 0; cu <= 7; ++cu) for (int cl : {0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
      auto b = a; if (cfg_set(b, 4, sw) && cfg_set(b, 5, cu) && cfg_set(b, 8, cl)) admit(p, b);
    }
  }
  int ids[256]; int nid = 0;
  PLTCK(cublasLtMatmulAlgoGetIds(PH, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                 256, ids, &nid));
  for (int i = 0; i < nid; ++i) {
    cublasLtMatmulAlgo_t a{};
    if (cublasLtMatmulAlgoInit(PH, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                               ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
    auto tiles = cap_list(a, CUBLASLT_ALGO_CAP_TILE_IDS), stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
    for (auto t : tiles) for (auto s : stages) {
      auto b = a;
      if (!cfg_set(b, 1, t) || !cfg_set(b, 6, s)) continue;
      admit(p, b);
      if (tiles.size() > 100) for (int cl : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) { auto c = b; if (cfg_set(c, 8, cl)) admit(p, c); }
    }
  }
  return p.algos.size();
}

std::vector<int64_t> plt_cfg(int64_t pid, int64_t idx) {
  Cfg c = cfg_of(PL.at(pid).algos.at(idx));
  std::vector<int64_t> v(c.begin(), c.end());
  v.push_back(PL[pid].ws[idx]);
  return v;
}

int64_t plt_run(int64_t pid, int64_t idx, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor work) {
  Plt& p = PL.at(pid);
  const float one = 1.f, zero = 0.f;
  const void* A = (p.layout & 1) ? x.data_ptr() : w.data_ptr();
  const void* B = (p.layout & 1) ? w.data_ptr() : x.data_ptr();
  return (int64_t)cublasLtMatmul(PH, p.op, &one, A, p.a, B, p.b, &zero, out.data_ptr(), p.c, out.data_ptr(), p.c,
                                 &p.algos.at(idx), work.data_ptr(), p.ws.at(idx), at::cuda::getCurrentCUDAStream(x.get_device()));
}
int64_t plt_version() { return (int64_t)cublasLtGetVersion(); }
"""

_PLT_MOD = None


def _plt_ext():
    global _PLT_MOD
    if _PLT_MOD is None:
        _PLT_MOD = load_inline("okc_proj_lt_v1", cpp_sources=_PLT_SRC,
                               functions=["plt_new", "plt_restore", "plt_enumerate", "plt_cfg", "plt_run", "plt_version"],
                               extra_ldflags=["-lcublasLt"], with_cuda=True, verbose=False)
    return _PLT_MOD


PLT_WORKSPACE = 32 << 20
PLT_VERSION = 130101  # cuBLASLt the pins were searched on (judge image); another version -> no pins, fallback
# (M, layer) -> (layout, 9 config fields). Filled from muse_bf16_proj/lab/lt_search.py (H200, cold L2, paired).
PLT_PINS = {}


def plt_prepare(weights, pins=None):
    """Restore every pin whose layer is in `weights`. Returns {"work", "plans": {(M, layer): (pid, idx, wmat)}, "log"}."""
    pins = PLT_PINS if pins is None else pins
    st = {"plans": {}, "log": []}
    if not pins:
        return st
    m = _plt_ext()
    dev = next(iter(weights.values())).device
    if torch.cuda.get_device_capability(dev) != (9, 0) or m.plt_version() != PLT_VERSION:
        st["log"].append(f"proj_lt: no pins (cc {torch.cuda.get_device_capability(dev)}, cuBLASLt {m.plt_version()})")
        return st
    st["work"] = torch.empty(PLT_WORKSPACE, dtype=torch.uint8, device=dev)
    wt = {}
    g = torch.Generator(device=dev).manual_seed(7)
    for (M, name), (layout, cfg) in pins.items():
        if name not in weights:
            continue
        w = weights[name].contiguous()
        N, K = w.shape
        if layout & 2:
            if name not in wt:
                wt[name] = w.t().contiguous()
            wm = wt[name]
        else:
            wm = w
        pid = m.plt_new(M, N, K, layout, PLT_WORKSPACE)
        idx = m.plt_restore(pid, list(cfg))
        if idx < 0:
            st["log"].append(f"proj_lt: {name} M={M} pin refused")
            continue
        x = torch.randn((M, K), device=dev, generator=g).to(torch.bfloat16)
        out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
        rc = m.plt_run(pid, idx, x, wm, out, st["work"])
        ref = (x.float() @ w.float().T)
        err = ((out.float() - ref).norm() / ref.norm()).item() if rc == 0 else float("inf")
        if rc != 0 or not err < 1e-2 or not torch.isfinite(out).all():
            st["log"].append(f"proj_lt: {name} M={M} pin rc={rc} err={err:.2e} refused")
            continue
        st["plans"][(M, name)] = (pid, idx, wm, N)
    torch.cuda.synchronize(dev)
    return st


def plt_linear(x, name, n, st):
    """x [M, K] bf16 @ W.T through the pinned algorithm for (M, name), else None."""
    hit = st["plans"].get((x.shape[0], name)) if st else None
    if hit is None or hit[3] != n or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 256:
        return None  # pins were checked with 256 B-aligned operands (fresh allocations are)
    pid, idx, wm, _ = hit
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = _plt_ext().plt_run(pid, idx, x, wm, out, st["work"])
    if rc:
        raise RuntimeError(f"proj_lt: cublasLtMatmul status {rc}")
    return out
# ---- end lib/proj_lt.py ----
PLT_PINS.update({
    (256, "qkv_gate"): (0, [66, 124, 1, 0, 0, 0, 35, 0, 2]),
    (128, "pooler"): (3, [66, 15, 1, 0, 0, 6, 35, 0, 5]),
    (256, "pooler"): (2, [66, 18, 1, 0, 0, 0, 35, 0, 2]),
    (128, "unpooler"): (2, [66, 18, 1, 0, 0, 4, 35, 0, 5]),
    (256, "unpooler"): (3, [66, 20, 1, 0, 1, 4, 35, 0, 2]),
})
# winners lane agent d (Oct 28): o m=256 on a pinned nvjet config instead of heuristic slot 0 (lab/d_lt_sweep.py, H200 one
# process, graphs, cold L2: prof/w1028_d_lt_sweep1.txt; best ~0.980-0.986 vs lt_0). 
PLT_PINS[(256, "o")] = (2, [66, 21, 1, 0, 0, 4, 35, 0, 5])
_prepare_plt = prepare


def prepare(weights):
    state = _prepare_plt(weights)
    state["plt"] = plt_prepare({k: weights[k] for k in ("qkv_gate", "pooler", "unpooler", "o")})
    return state


def _plt_fn(fallback):
    def fn(data, state):
        c = data["config"]
        y = plt_linear(data["x"], c["layer"], c["n"], state.get("plt"))
        return y if y is not None else VARIANTS[fallback](data, state)
    return fn


for _key in ("qkv_gate:256", "pooler:128", "pooler:256", "unpooler:128", "unpooler:256", "o:256"):
    VARIANTS["plt_" + _key] = _plt_fn(_DISPATCH[_key])
    _DISPATCH[_key] = "plt_" + _key


# ---- lane proj (Oct 25): exact-finite inputs. proj_sf g12 (pooler m=1) applies out-of-window weights as fp32 deltas after
# the decoded in-window value, so x huge on a tiny-weight column cancels the row (lab/extreme_check.py rel err 1.0).
# rb32s5 restores escapes by XOR in the A register before the MMA (exact). Cost ~+0.3-0.5 us on pooler m=1 (BEAM 7-8).
_DISPATCH["pooler:1"] = "rb32s5"


# ---- lane proj (Oct 25): lib/proj_rd.py at the small-m shapes where it beat our pick (lab/rd_sweep.py, one process,
# cold L2, raw us ours -> rd; prof/nathen/rd_sweep_1.txt): qkv m=1 14.82 -> 13.86, m=8 15.31 -> 13.84, m=16 16.03 -> 14.40;
# pooler m=1 19.14 -> 17.94, m=8 18.86 -> 17.90; o m=1 9.78 -> 9.39, m=8 9.79 -> 9.46, m=16 10.10 -> 9.84.
# ---- begin lib/proj_rd.py (bundled from okc/lib) ----
"""Register-direct 12-bit GEMV with a cluster split-K reduce, 1-32 tokens (owner: muse_bf16_proj lane proj, Oct 25).

Used by: muse_bf16_proj (sub_v24+). Offered to decode_layer / prefill (same weights at decode/verify token counts).
API (plain tensors, CUDA-graph capturable, no workspace, no atomics, no grid barrier; clusters only):
    pk = rd_pack(w, cfg)          # prepare(): w [N, K] bf16 -> lossless 12-bit stream for one launch geometry (or bf16
                                  #   when a warp's escape list would overflow); exactness proven against w before use
    y  = rd_linear(x, pk)         # x [M, K] bf16 (M <= 8*MT) -> [M, N] bf16, or None when it does not apply
cfg = (MT, WR, WK, KU, S, ST[, CP, XS, P, O]): MT n8 token tiles, WR 16-row tiles per CTA (one per warp row), WK warps along K per row
tile, KU k64 units per warp, S CTAs along K in a cluster (S = 1: no cluster), ST units in flight per warp in registers, CP more in a per-warp cp.async smem ring
(0 = none), XS x staging (0 with the weights, 1 CTA slice in smem, 2 at use, 9 next unit's x right after this unit's MMAs), P reduce-scatter ranks, O option bits (rd_gemv comment; template parameter). Grid
(N/16/WR, S) (O & 2: (S*N/16/WR) with cluster (S,1,1)), WR*WK warps; K = S*WK*KU*64.
Mechanism (learned from NathenFernandes/muse-bf16-proj v18, MIT: submission.py v18d_native_gemv / sm_dec; this is our
own implementation): every warp streams its own weight units straight into mma.sync A registers (no smem ring), x is
read with 2 x LDG.128 per unit because the unit's K order matches the B fragment (lane t holds k = 16t..16t+15 of each
k64 chunk), and K is split over enough warps (S*WK) to keep ~2300 warps of loads in flight. Weights: low byte as is,
high byte = sign + 3-bit offset from one per-matrix exponent base (12 bits/value, 1536 B per 16x64 unit); a value
outside the 8-binade window is stored with offset 0 and fixed by an exact XOR of its exponent bits in the A register
BEFORE the MMA (per-warp list of <= 32 patches, one u32 per lane, broadcast by shfl). Never an epilogue delta: that
form loses whole rows when x is huge on a tiny-weight column (lab/extreme_check.py). Decode: 2 LOP + 2 IADD + 1 SHF +
4 PRMT per 8 weights. Partials: per-warp fp32 in smem, summed per CTA, pushed to cluster rank 0 by st.async with one
mbarrier transaction count; rank 0 adds and stores bf16.
"""
import torch
from torch.utils.cpp_extension import load_inline

RD_ESC_CAP = 32
# router (FP32 weights, hi/lo): N = 256 rows -> 16 row tiles; K split over a cluster of S CTAs x WK warps (Nathen's
# routertail: S = 16, WK = 8, KU = 1)
RD_CFGS_HILO = [(1, 1, 8, 1, 16, 1), (2, 1, 8, 1, 16, 1), (4, 1, 8, 1, 16, 1), (1, 1, 4, 2, 16, 1), (2, 1, 4, 2, 16, 1),
                (1, 1, 8, 2, 8, 1), (2, 1, 8, 2, 8, 1), (4, 1, 8, 2, 8, 1), (4, 1, 4, 4, 8, 1),
                # P > 1: reduce-scatter onto P ranks (Nathen routertail S:5424 uses P = 4)
                (1, 1, 8, 1, 16, 1, 0, 0, 4), (2, 1, 8, 1, 16, 1, 0, 0, 4), (4, 1, 8, 1, 16, 1, 0, 0, 4),
                (1, 1, 8, 1, 16, 1, 0, 0, 2), (2, 1, 8, 1, 16, 1, 0, 0, 8), (4, 1, 4, 4, 8, 1, 0, 0, 4),
                # O (10th field, Oct 26 lane proj, muse_bf16_proj/lab/prof/rdo/): m16 O7 = loads pinned before the cluster
                # init + cluster on x + split hi/lo accumulators (-5% vs O0, 1.5-2% behind routertail); m32 O2 P8 = cluster on
                # x (-9% vs O0 P4; ties prs and routertail)
                (2, 1, 8, 1, 16, 1, 0, 0, 8, 7), (4, 1, 8, 1, 16, 1, 0, 0, 8, 2),
                # O 16 (decx/pdl): router m1/m8 as a PDL dependent of the post-attention boundary
                (1, 1, 8, 1, 16, 1, 0, 0, 1, 16)]
# FMT 3 (both router halves 12-bit; lane proj-1027b, BEAM N7): only the decode/verify T=32 and T=16 picks
RD_CFGS_HILO12 = []  # killed (+0.9 us at m32, +0.64 at m16 vs FMT 2); rd_sweep --hilo12 "[(4,1,8,1,16,1,0,0,8,2)]" rebuilds them

_RD_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define RDD __device__ __forceinline__

RDD int4 rd_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
RDD uint4 rd_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
RDD void rd_ldx4(uint4& a, uint4& b, uint4& c, uint4& d, const void* pa, const void* pb, const void* pc, const void* pd) {
  // N9: four x fragments in one asm statement, so ptxas keeps them in flight together (no register-saving serialization)
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%16];\n\tld.global.nc.v4.u32 {%4,%5,%6,%7}, [%17];\n\t"
               "ld.global.nc.v4.u32 {%8,%9,%10,%11}, [%18];\n\tld.global.nc.v4.u32 {%12,%13,%14,%15}, [%19];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w),
                 "=r"(c.x), "=r"(c.y), "=r"(c.z), "=r"(c.w), "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
               : "l"(pa), "l"(pb), "l"(pc), "l"(pd));
}
RDD uint32_t rd_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
RDD void rd_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// One k16 step = 8 values: L0/L1 low bytes of values 0-3 / 4-7; C byte j: value j (bits 0-2 offset, bit 7 sign) and value
// j+4's offset (bits 4-6); value j+4's sign sits at bit 3 of byte j+1 (mod 4), so rotr(C, 4) lines values 4-7 up the same way. High byte = sign | (base + offset); T = base * 0x01010101 (base <= 120: no carry).
RDD void rd_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T, uint32_t* a) {
  uint32_t r; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(C));
  const uint32_t h0 = (C & 0x87878787u) + T, h1 = (r & 0x87878787u) + T;
  a[0] = rd_prmt(L0, h0, 0x5140u); a[1] = rd_prmt(L0, h0, 0x7362u);
  a[2] = rd_prmt(L1, h1, 0x5140u); a[3] = rd_prmt(L1, h1, 0x7362u);
}
// rd2 lane escape slots: values 0-3 take Ta, values 4-7 take Tb (an escape adds its exponent delta to one byte of T)
RDD void rd_dec2(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Ta, uint32_t Tb, uint32_t* a) {
  uint32_t r; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(C));
  const uint32_t h0 = (C & 0x87878787u) + Ta, h1 = (r & 0x87878787u) + Tb;
  a[0] = rd_prmt(L0, h0, 0x5140u); a[1] = rd_prmt(L0, h0, 0x7362u);
  a[2] = rd_prmt(L1, h1, 0x5140u); a[3] = rd_prmt(L1, h1, 0x7362u);
}
RDD uint32_t rd_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RDD uint32_t rd_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
RDD uint32_t rd_mapa(uint32_t a, uint32_t rank) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank)); return d;
}

// Escape entry: seq << 18 | lane << 13 | reg << 8 | half << 7 | xor7 (exponent bits 8..14 of that 16-bit half).
// EP 1 (decode lane s8, rd_linear(..., epi=(w, ss)); S 1 only): stores bf16(y_bf16 * w[row]) and red.adds each token's
// sum of y_bf16^2 into ss[token] (one global add per CTA and token), so the consumer applies the RMSNorm scale itself.
template <int FMT, int MT, int WR, int WK, int KU, int S, int ST, int CP, int XS, int P, int O, int EP>
__global__ void __launch_bounds__(WR * WK * 32) rd_gemv(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
    void* __restrict__ outp, const uint32_t* __restrict__ esc, int m, int N, int K, uint32_t T,
    const __nv_bfloat16* __restrict__ ew, float* __restrict__ ess) {
  // FMT 0 bf16, 1 12-bit, 2 = FP32 router weights as bf16 hi + lo units (two MMAs per unit, fp32 output), 3 = FMT 2 with
  // both halves 12-bit (hi base T & 255, lo base (T >> 8) & 255; one escape list, reg 16..31 = the lo half)
  // O (bitmask, Nathen routertail's structure): 1 = issue the prologue loads (weights + x) before the mbarrier init and
  // pin them with __syncthreads, so ptxas cannot sink them behind the MMAs; 2 = cluster along x (grid S*GX, cluster
  // (S,1,1), rank = blockIdx.x % S); 4 = FMT 2 hi and lo MMAs into separate accumulators (two independent chains);
  // 8 = the owner rank's own slice also goes by st.async (mbarrier counts all S slices), so no __syncthreads before the wait.
  // 16 = PDL dependent: launched with programmatic stream serialization; the weights (not produced upstream) stream before
  // griddepcontrol.wait, x only after it (XS 0 only). 32 = PDL primary: griddepcontrol.launch_dependents at entry, so a
  // PDL-launched consumer can issue its own independent loads under this kernel (decode layer: sliding attention after qkv).
  if constexpr ((O & 32) != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int NL = FMT == 1 ? 3 : FMT == 2 ? 8 : FMT == 3 ? 6 : 4, NW = WR * WK;
  constexpr bool HL = FMT == 2 || FMT == 3;
  constexpr int SLOT = WR * MT * 32;  // float4 per CTA-level partial
  // P > 1 (Nathen routertail reduce-scatter): ranks 0..P-1 each own SLOT/P of the outputs and receive only that slice,
  // so the cluster's DSMEM traffic lands on P SMs instead of one and the final sums/stores run P-wide.
  constexpr int OWN = SLOT / P;
  static_assert(SLOT % P == 0 && P <= S, "rd_gemv: P must divide the CTA slot and not exceed S");
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  static_assert(!EP || (S == 1 && !HL && SLOT <= WR * WK * 32), "rd_gemv: EP needs S 1, bf16 output, one emit pass");
  // EP: each emit thread's two output rows' w, loaded before the main loop (off the epilogue's tail)
  float ew0 = 0.f, ew1 = 0.f;
  if constexpr (EP != 0) {
    if ((int)threadIdx.x < SLOT) {
      const int rA = (O & 2 ? blockIdx.x / S : blockIdx.x) * WR * 16 + ((threadIdx.x >> 5) / MT) * 16 + ((threadIdx.x & 31) >> 2);
      ew0 = __bfloat162float(ew[rA]); ew1 = __bfloat162float(ew[rA + 8]);
    }
  }
  float4* part = reinterpret_cast<float4*>(smem);          // [NW][MT][32]
  float4* recv = part + NW * MT * 32;                       // [S][WR][MT][32] (rank 0 only uses it)
  int4* ring = reinterpret_cast<int4*>(recv + S * SLOT);    // CP > 0: per-warp weight ring [CP][NW][NL][32]
  constexpr int XW = WK * KU * 64 + 8;                     // XS: the CTA's K slice of x, row pitch +16 B (no bank conflicts)
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(ring + CP * NW * NL * 32);  // [8*MT][XW]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int bx = O & 2 ? (int)blockIdx.x / S : (int)blockIdx.x, by = O & 2 ? (int)blockIdx.x % S : (int)blockIdx.y;
  const int GX = O & 2 ? (int)gridDim.x / S : (int)gridDim.x, G = GX * S * NW;
  const int gw = (by * GX + bx) * NW + warp;
  const int c0 = (by * WK + wk) * KU;
  const uint32_t bar = rd_smem(&s_bar);
  uint32_t rank = 0;
  auto cluster_init = [&]() {
    if constexpr (S > 1) {
      rank = O & 2 ? (uint32_t)by : rd_rank();
      if (rank < P && tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"((uint32_t)((O & 8 ? S : S - 1) * OWN * 16)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
  };
  if constexpr (!(O & 1)) cluster_init();
  uint32_t my_e = 0xFFFFFFFFu, nxt = 0xFFFFFFFFu;
  int ep = 0;
  if constexpr (FMT == 1 || FMT == 3) {
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(my_e) : "l"(esc + (size_t)gw * 32 + lane));
    nxt = __shfl_sync(0xffffffffu, my_e, 0);
  }
  if constexpr (XS == 1) {  // m32x idea (Nathen v18): x for all tokens of this CTA's K slice, one cp.async burst up front
    const int ks = WK * KU * 64;
    for (int v = tid; v < 8 * MT * (ks / 8); v += NW * 32) {
      const int t = v / (ks / 8), c = v % (ks / 8);
      const void* src = x + (size_t)min(t, m - 1) * K + (size_t)by * ks + c * 8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(rd_smem(sx + t * XW + c * 8)), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  const int4* wq = wp + (size_t)gw * (NL * 32) + lane;
  const size_t sstride = (size_t)G * (NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  // CP > 0 (cpssm idea, Nathen v18): weights also go global -> smem by cp.async, CP units ahead of the registers, so
  // more bytes are in flight without more registers. Each lane reads back only what it copied: wait_group, no barrier.
  auto stage = [&](int slot, int si) {
    if constexpr (CP > 0) {
      if (si < KU) {
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const uint32_t dst = rd_smem(ring + ((slot * NW + warp) * NL + l) * 32 + lane);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(wq + (size_t)si * sstride + l * 32) : "memory");
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  };
#pragma unroll
  for (int q = 0; q < CP; ++q) stage(q, q);
  int4 w[ST][NL];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
    if constexpr (CP == 0) {
#pragma unroll
      for (int l = 0; l < NL; ++l) w[slot][l] = rd_ldw(wq + (size_t)s * sstride + l * 32);
    }
    if constexpr (XS == 0) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = rd_ldx(xp); xv[slot][n][1] = rd_ldx(xp + 8);
      }
    }
  };
  if constexpr ((O & 16) != 0) {
    static_assert(XS == 0, "rd_gemv O&16: x must not be staged before the wait");
    if constexpr (CP == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[s][l] = rd_ldw(wq + (size_t)s * sstride + l * 32);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
    for (int s = 0; s < ST; ++s)
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[s][n][0] = rd_ldx(xp); xv[s][n][1] = rd_ldx(xp + 8);
      }
  } else {
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
  }
  if constexpr (XS == 9) {  // N11: x of unit 0 up front; unit si + 1's x is loaded right after unit si's MMAs (see below)
    static_assert(CP == 0, "rd XS 9: no weight ring");
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K;
      xv[0][n][0] = rd_ldx(xp); xv[0][n][1] = rd_ldx(xp + 8);
    }
  }
  if constexpr (O & 1) {
    __syncthreads();
    cluster_init();
  }
  if constexpr (XS == 1) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");  // XS and CP never combine (both use groups)
    __syncthreads();
  }
  constexpr bool SPLIT = HL && (O & 4);
  float acc[MT][4], acc2[SPLIT ? MT : 1][4];
#pragma unroll
  for (int n = 0; n < MT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
  for (int n = 0; n < (SPLIT ? MT : 1); ++n) acc2[n][0] = acc2[n][1] = acc2[n][2] = acc2[n][3] = 0.f;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      if constexpr (CP > 0) {
        asm volatile("cp.async.wait_group %0;" ::"n"(CP - 1) : "memory");
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          int4& v = w[s][l];
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                       : "r"(rd_smem(ring + (((si % CP) * NW + warp) * NL + l) * 32 + lane)) : "memory");
        }
        stage(si % CP, si + CP);
      }
      uint32_t A[FMT == 3 ? 32 : 16];
      if constexpr (FMT == 3) {
        const uint32_t Th = (T & 255u) * 0x01010101u, Tl = ((T >> 8) & 255u) * 0x01010101u;
        rd_dec(w[s][0].x, w[s][0].y, w[s][2].x, Th, A + 0);
        rd_dec(w[s][0].z, w[s][0].w, w[s][2].y, Th, A + 4);
        rd_dec(w[s][1].x, w[s][1].y, w[s][2].z, Th, A + 8);
        rd_dec(w[s][1].z, w[s][1].w, w[s][2].w, Th, A + 12);
        rd_dec(w[s][3].x, w[s][3].y, w[s][5].x, Tl, A + 16);
        rd_dec(w[s][3].z, w[s][3].w, w[s][5].y, Tl, A + 20);
        rd_dec(w[s][4].x, w[s][4].y, w[s][5].z, Tl, A + 24);
        rd_dec(w[s][4].z, w[s][4].w, w[s][5].w, Tl, A + 28);
      } else if constexpr (FMT == 1) {
        rd_dec(w[s][0].x, w[s][0].y, w[s][2].x, T, A + 0);
        rd_dec(w[s][0].z, w[s][0].w, w[s][2].y, T, A + 4);
        rd_dec(w[s][1].x, w[s][1].y, w[s][2].z, T, A + 8);
        rd_dec(w[s][1].z, w[s][1].w, w[s][2].w, T, A + 12);
      } else {
#pragma unroll
        for (int l = 0; l < 4; ++l) { A[4*l] = w[s][l].x; A[4*l+1] = w[s][l].y; A[4*l+2] = w[s][l].z; A[4*l+3] = w[s][l].w; }
      }
      uint32_t A2[FMT == 2 ? 16 : 1];
      if constexpr (FMT == 2) {
#pragma unroll
        for (int l = 0; l < 4; ++l) { A2[4*l] = w[s][4+l].x; A2[4*l+1] = w[s][4+l].y; A2[4*l+2] = w[s][4+l].z; A2[4*l+3] = w[s][4+l].w; }
      }
      if constexpr (XS == 9) {  // one live x slot (xv[0]) whatever ST is
#pragma unroll
        for (int n = 0; n < MT; ++n) { xv[s][n][0] = xv[0][n][0]; xv[s][n][1] = xv[0][n][1]; }
      }
      uint32_t b[MT][8];
      if constexpr (XS == 2) {  // m32x XM 7 idea: x loaded at use (L2 hits), so registers go to weight prefetch
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          xv[s][n][0] = rd_ldx(xp); xv[s][n][1] = rd_ldx(xp + 8);
        }
      }
      if constexpr (XS == 1) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const uint32_t a0 = rd_smem(sx + (n * 8 + (lane >> 2)) * XW + (wk * KU + si) * 64 + (lane & 3) * 16);
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(xv[s][n][0].x), "=r"(xv[s][n][0].y), "=r"(xv[s][n][0].z), "=r"(xv[s][n][0].w) : "r"(a0));
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(xv[s][n][1].x), "=r"(xv[s][n][1].y), "=r"(xv[s][n][1].z), "=r"(xv[s][n][1].w) : "r"(a0 + 16));
        }
      }
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
        b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
      }
      if (si + ST < KU) load(s, si + ST);
      if constexpr (FMT == 1 || FMT == 3) {
        while ((nxt >> 18) == (uint32_t)si) {  // warp-uniform
          if (lane == (int)((nxt >> 13) & 31u)) {
            const uint32_t reg = (nxt >> 8) & 31u, xr = (nxt & 0x7Fu) << (8 + ((nxt >> 7) & 1u) * 16);
#pragma unroll
            for (int r = 0; r < (FMT == 3 ? 32 : 16); ++r) if (reg == (uint32_t)r) A[r] ^= xr;
          }
          ++ep;
          nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
        }
      }
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          rd_mma(acc[n], A + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
          if constexpr (XS == 9) {  // N11: the next unit's x into this token tile's b registers, after its last MMA, so
            // the x round trip runs under the next weight wait instead of on each unit's chain (qkv m32 -0.8 us, BEAM N11)
            if (q == 3 && si + 1 < KU) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + (si + 1) * 64;
              xv[0][n][0] = rd_ldx(xp); xv[0][n][1] = rd_ldx(xp + 8);
            }
          }
          if constexpr (SPLIT) rd_mma(acc2[n], (FMT == 3 ? A + 16 : A2) + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
          else if constexpr (HL) rd_mma(acc[n], (FMT == 3 ? A + 16 : A2) + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
        }
    }
  }
  // per-CTA reduce over the WK warps of each row tile
#pragma unroll
  for (int n = 0; n < MT; ++n) {
    if constexpr (SPLIT) part[(warp * MT + n) * 32 + lane] = make_float4(acc[n][0] + acc2[n][0], acc[n][1] + acc2[n][1], acc[n][2] + acc2[n][2], acc[n][3] + acc2[n][3]);
    else part[(warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
  }
  __syncthreads();
  const int row0 = bx * WR * 16;
  auto emit = [&](int idx, float4 v) {  // idx = (wr * MT + n) * 32 + ln
    const int ln = idx & 31, n = (idx >> 5) % MT, r = (idx >> 5) / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + r * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) {
        if constexpr (HL) reinterpret_cast<float*>(outp)[(size_t)tok * N + row] = vv[c];
        else if constexpr (EP != 0) {
          reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)tok * N + row] =
              __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(vv[c])) * ((c >> 1) ? ew1 : ew0));
        }
        else reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
      }
    }
    if constexpr (EP != 0) {  // tokens t0, t0 + 1: the 8 lanes of equal (ln & 3) hold this CTA's 16 rows of them
      float q[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const float a0 = __bfloat162float(__float2bfloat16_rn(vv[u])), a1 = __bfloat162float(__float2bfloat16_rn(vv[2 + u]));
        q[u] = a0 * a0 + a1 * a1;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) q[u] += __shfl_xor_sync(0xffffffffu, q[u], o);
      }
      const int t0 = n * 8 + 2 * (ln & 3);
      if (ln < 4) {
        if (t0 < m) atomicAdd(ess + t0, q[0]);
        if (t0 + 1 < m) atomicAdd(ess + t0 + 1, q[1]);
      }
    }
  };
  if constexpr (S == 1) {
    for (int idx = tid; idx < SLOT; idx += NW * 32) {
      const int r = (idx >> 5) / MT, rest = idx - r * MT * 32;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
      for (int k = 0; k < WK; ++k) { const float4 p = part[((k * WR + r) * MT) * 32 + rest]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
      emit(idx, v);
    }
  } else {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    for (int idx = tid; idx < SLOT; idx += NW * 32) {
      const int r = (idx >> 5) / MT, rest = idx - r * MT * 32;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
      for (int k = 0; k < WK; ++k) { const float4 p = part[((k * WR + r) * MT) * 32 + rest]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
      const uint32_t dr = (uint32_t)(idx / OWN);  // owner rank of this output slot
      float4* dst = recv + (size_t)rank * OWN + (idx % OWN);
      if (!(O & 8) && dr == rank) *dst = v;
      else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                        ::"r"(rd_mapa(rd_smem(dst), dr)), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rd_mapa(bar, dr)) : "memory");
    }
    if (rank >= (uint32_t)P) return;
    if constexpr (!(O & 8)) __syncthreads();
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                   " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
    for (int idx = tid; idx < OWN; idx += NW * 32) {
      float4 v = recv[idx];
#pragma unroll
      for (int q = 1; q < S; ++q) { const float4 p = recv[(size_t)q * OWN + idx]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
      emit((int)rank * OWN + idx, v);
    }
  }
}

template <int FMT, int MT, int WR, int WK, int KU, int S, int ST, int CP, int XS, int P, int O, int EP = 0>
static int rd_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, uint32_t T, int64_t stream,
                       int64_t ew = 0, int64_t ess = 0) {
  auto kern = rd_gemv<FMT, MT, WR, WK, KU, S, ST, CP, XS, P, O, EP>;
  if (N % (16 * WR) || (int64_t)S * WK * KU * 64 != K || KU % ST || m < 1 || m > 8 * MT) return -1;
  const int sm = (WR * WK * MT * 32 + S * WR * MT * 32 / P) * 16 + CP * WR * WK * (FMT == 1 ? 3 : FMT == 2 ? 8 : FMT == 3 ? 6 : 4) * 32 * 16 +
                 (XS == 1 ? 8 * MT * (WK * KU * 64 + 8) * 2 : 0);
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) return -2;
    if (S > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = O & 2 ? dim3(N / (16 * WR) * S, 1, 1) : dim3(N / (16 * WR), S, 1);
  lc.blockDim = dim3(WR * WK * 32, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (S > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = O & 2 ? S : 1; at[0].val.clusterDim.y = O & 2 ? 1 : S; at[0].val.clusterDim.z = 1;
    lc.attrs = at; lc.numAttrs = 1;
  }
  if (O & 16) {  // PDL dependent
    at[lc.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[lc.numAttrs].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at; lc.numAttrs += 1;
  }
  cudaLaunchKernelEx(&lc, kern, (const int4*)wp, (const __nv_bfloat16*)x, (void*)out, (const uint32_t*)esc, m, N, K, T,
                     (const __nv_bfloat16*)ew, (float*)ess);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

// ---- rd2 (lane proj-1027d/e, BEAM N9): RT row tiles per warp (the warp's RT units of one k chunk share each x fragment load), FMT 1 only,
// escapes as per-lane slots (E per lane per row tile, loaded first, applied in T before the MMA, gated per unit by a
// warp-uniform mask); Stream + slots = rd2_pack(w, cfg). Exact: bitwise equal to rd_gemv's XOR patch (rd_selfcheck).
template <int MT, int RT, int WK, int KU, int S, int ST, int XS, int E, int PT = 0>
__global__ void __launch_bounds__(WK * 32) rd2_gemv(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, int m, int N, int K, uint32_t T) {
  // PT 1 = PDL primary (rd_gemv O & 32): let a PDL-launched consumer start its independent loads at once
  if constexpr (PT != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int NL = 3, NW = RT * WK, SLOT = RT * MT * 32;
  static_assert(E > 0, "rd2_gemv: E = 0 would ignore escapes (lab oracle only)");
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  float4* part = reinterpret_cast<float4*>(smem);  // [NW][MT][32]
  float4* recv = part + NW * MT * 32;              // [S][SLOT]
  // XS 4/5 (N10): x for unit si + XD - 1 goes global -> a per-warp smem ring by cp.async.ca (L1-allocating) while unit si
  // computes; x then comes from smem at use. Keeps the x round trip off each unit's chain without holding x in registers
  // (XS 0 at MT 4 needs 128 regs = 2 waves at 576 CTAs; XS 2/3 expose one L2 round trip per unit, BEAM N10).
  constexpr int XD = XS == 4 ? 2 : XS == 5 ? 3 : 0;
  uint4* xr = reinterpret_cast<uint4*>(recv + S * SLOT);  // [WK][XD][MT][2][32]
  const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31;
  const int bx = blockIdx.x, by = blockIdx.y, GX = gridDim.x, G = GX * S * NW;
  const int gw0 = (by * GX + bx) * NW + wk * RT;
  const int c0 = (by * WK + wk) * KU;
  const uint32_t bar = rd_smem(&s_bar);
  uint32_t lev[E ? RT * E : 1];
  if constexpr (E > 0) {
#pragma unroll
    for (int q = 0; q < RT * E; ++q)
      asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(lev[q]) : "l"(esc + ((size_t)(gw0 + q / E) * E + q % E) * 32 + lane));
  }
  uint32_t rank = 0;
  if constexpr (S > 1) {
    rank = rd_rank();
    if (rank == 0 && tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"((uint32_t)((S - 1) * SLOT * 16)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int4* wq = wp + (size_t)gw0 * (NL * 32) + lane;
  const size_t sstride = (size_t)G * (NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  auto cpx = [&](int s) {
    if constexpr (XD > 0) {
      if (s < KU) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          const uint32_t d = rd_smem(xr + (((wk * XD + s % XD) * MT + n) * 2) * 32 + lane);
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(d), "l"(xp) : "memory");
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(d + 512), "l"(xp + 8) : "memory");
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  };
#pragma unroll
  for (int q = 0; q < XD - 1; ++q) cpx(q);
  int4 w[ST][RT][NL];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int l = 0; l < NL; ++l) w[slot][r][l] = rd_ldw(wq + (size_t)s * sstride + (r * NL + l) * 32);
    if constexpr (XS == 0) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = rd_ldx(xp); xv[slot][n][1] = rd_ldx(xp + 8);
      }
    }
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  uint32_t lei[E ? RT * E : 1], lk[E ? RT * E : 1], ldd[E ? RT * E : 1], um[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) um[r] = 0;
  if constexpr (E > 0) {
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      uint32_t mm = 0;
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const uint32_t v = lev[r * E + e];
        lei[r * E + e] = v >> 16; lk[r * E + e] = (v >> 8) & 7u;
        ldd[r * E + e] = (uint32_t)((int32_t)(v << 24) >> 24) << (8 * ((v >> 11) & 3u));
        mm |= (v >> 16) < 32u ? 1u << (v >> 16) : 0u;
      }
      um[r] = __reduce_or_sync(0xffffffffu, mm);
    }
  }
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int n = 0; n < MT; ++n) acc[r][n][0] = acc[r][n][1] = acc[r][n][2] = acc[r][n][3] = 0.f;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      uint32_t A[RT][16];
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if (E > 0 && ((um[r] >> si) & 1u)) {
          uint32_t Tk[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            uint32_t t = T;
#pragma unroll
            for (int e = 0; e < E; ++e) t += (lei[r * E + e] == (uint32_t)si && lk[r * E + e] == (uint32_t)k) ? ldd[r * E + e] : 0u;
            Tk[k] = t;
          }
          rd_dec2(w[s][r][0].x, w[s][r][0].y, w[s][r][2].x, Tk[0], Tk[1], A[r] + 0);
          rd_dec2(w[s][r][0].z, w[s][r][0].w, w[s][r][2].y, Tk[2], Tk[3], A[r] + 4);
          rd_dec2(w[s][r][1].x, w[s][r][1].y, w[s][r][2].z, Tk[4], Tk[5], A[r] + 8);
          rd_dec2(w[s][r][1].z, w[s][r][1].w, w[s][r][2].w, Tk[6], Tk[7], A[r] + 12);
        } else {
          rd_dec(w[s][r][0].x, w[s][r][0].y, w[s][r][2].x, T, A[r] + 0);
          rd_dec(w[s][r][0].z, w[s][r][0].w, w[s][r][2].y, T, A[r] + 4);
          rd_dec(w[s][r][1].x, w[s][r][1].y, w[s][r][2].z, T, A[r] + 8);
          rd_dec(w[s][r][1].z, w[s][r][1].w, w[s][r][2].w, T, A[r] + 12);
        }
      }
      if constexpr (XS == 2) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          xv[s][n][0] = rd_ldx(xp); xv[s][n][1] = rd_ldx(xp + 8);
        }
      }
      if constexpr (XD > 0) {
        cpx(si + XD - 1);
        asm volatile("cp.async.wait_group %0;" ::"n"(XD - 1) : "memory");
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            uint4& v = xv[s][n][h];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "r"(rd_smem(xr + (((wk * XD + si % XD) * MT + n) * 2 + h) * 32 + lane)) : "memory");
          }
      }
      if constexpr (XS == 3) {  // x at use, issued in batches of 4 fragments (MT even)
#pragma unroll
        for (int n = 0; n < MT; n += 2) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          const __nv_bfloat16* xq = x0 + (size_t)min(n * 8 + 8 + (lane >> 2), m - 1) * K + si * 64;
          rd_ldx4(xv[s][n][0], xv[s][n][1], xv[s][n + 1][0], xv[s][n + 1][1], xp, xp + 8, xq, xq + 8);
        }
      }
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
        b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
      }
      if (si + ST < KU) load(s, si + ST);
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int q = 0; q < 4; ++q) rd_mma(acc[r][n], A[r] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
    }
  }
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int n = 0; n < MT; ++n) part[((wk * RT + r) * MT + n) * 32 + lane] = make_float4(acc[r][n][0], acc[r][n][1], acc[r][n][2], acc[r][n][3]);
  __syncthreads();
  const int row0 = bx * RT * 16;
  auto emit = [&](int idx, float4 v) {
    const int ln = idx & 31, n = (idx >> 5) % MT, r = (idx >> 5) / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + r * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
    }
  };
  auto csum = [&](int idx) {
    const int r = (idx >> 5) / MT, rest = idx - r * MT * 32;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
    for (int k = 0; k < WK; ++k) { const float4 p = part[((k * RT + r) * MT) * 32 + rest]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
    return v;
  };
  if constexpr (S == 1) {
    for (int idx = tid; idx < SLOT; idx += WK * 32) emit(idx, csum(idx));
  } else {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    for (int idx = tid; idx < SLOT; idx += WK * 32) {
      const float4 v = csum(idx);
      float4* dst = recv + (size_t)rank * SLOT + idx;
      if (rank == 0) *dst = v;
      else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                        ::"r"(rd_mapa(rd_smem(dst), 0)), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rd_mapa(bar, 0)) : "memory");
    }
    if (rank != 0) return;
    __syncthreads();
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                   " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
    for (int idx = tid; idx < SLOT; idx += WK * 32) {
      float4 v = recv[idx];
#pragma unroll
      for (int q = 1; q < S; ++q) { const float4 p = recv[(size_t)q * SLOT + idx]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
      emit(idx, v);
    }
  }
}

template <int MT, int RT, int WK, int KU, int S, int ST, int XS, int E, int PT = 0>
static int rd2_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, uint32_t T, int64_t stream) {
  auto kern = rd2_gemv<MT, RT, WK, KU, S, ST, XS, E, PT>;
  if (N % (16 * RT) || (int64_t)S * WK * KU * 64 != K || KU % ST || m < 1 || m > 8 * MT) return -1;
  const int sm = (RT * WK * MT * 32 + S * RT * MT * 32) * 16 + (XS >= 4 ? WK * (XS == 4 ? 2 : 3) * MT * 2 * 32 * 16 : 0);
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) return -2;
    if (S > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / (16 * RT), S, 1);
  lc.blockDim = dim3(WK * 32, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (S > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = S; at[0].val.clusterDim.z = 1;
    lc.attrs = at; lc.numAttrs = 1;
  }
  cudaLaunchKernelEx(&lc, kern, (const int4*)wp, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, (const uint32_t*)esc, m, N, K, T);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int rd2_launch(int mt, int rt, int wk, int ku, int s, int st, int xs, int e, int pt, int64_t wp, int64_t x, int64_t out, int64_t esc,
               int m, int N, int K, int64_t T, int64_t stream) {
@@RD2CASES@@
  return -99;
}

int rd_launch(int fmt, int mt, int wr, int wk, int ku, int s, int st, int cp, int xs, int p, int o, int64_t wp, int64_t x, int64_t out,
              int64_t esc, int m, int N, int K, int64_t T, int64_t stream) {
@@CASES@@
  return -99;
}

int rd_launch_ep(int fmt, int mt, int wr, int wk, int ku, int s, int st, int cp, int xs, int p, int o, int64_t wp, int64_t x, int64_t out,
                 int64_t esc, int m, int N, int K, int64_t T, int64_t stream, int64_t ew, int64_t ess) {
@@EPCASES@@
  return -99;
}
"""

# (MT, WR, WK, KU, S, ST) instantiated for K = 8192 / 4096 / 1024; both formats each.
RD_CFGS = [
    (1, 1, 4, 8, 4, 2), (1, 1, 4, 8, 4, 1), (2, 1, 4, 8, 4, 1), (2, 1, 4, 8, 4, 2), (4, 1, 4, 8, 4, 1),
    (1, 2, 16, 8, 1, 1), (1, 2, 16, 8, 1, 2), (1, 1, 16, 8, 1, 2), (2, 2, 16, 8, 1, 1), (2, 1, 16, 8, 1, 2),
    (1, 1, 8, 8, 2, 2), (2, 1, 8, 8, 2, 1), (2, 1, 8, 4, 4, 1),
    (1, 1, 4, 4, 4, 2), (2, 1, 4, 4, 4, 1), (1, 2, 8, 8, 1, 2), (2, 2, 8, 8, 1, 1), (2, 1, 8, 8, 1, 1),
    (1, 1, 8, 2, 1, 2), (1, 2, 4, 4, 1, 2), (2, 1, 4, 4, 1, 1), (1, 1, 4, 4, 1, 2),
    (2, 1, 8, 16, 1, 2), (2, 2, 4, 16, 1, 2), (2, 1, 8, 16, 1, 1), (2, 2, 4, 16, 1, 1), (2, 2, 8, 8, 1, 2),
    (2, 1, 4, 16, 1, 2), (2, 2, 8, 4, 1, 2),
    (2, 1, 8, 16, 1, 1, 2), (2, 1, 8, 16, 1, 1, 3), (2, 2, 4, 16, 1, 1, 2), (2, 1, 4, 16, 1, 1, 2), (1, 2, 16, 8, 1, 1, 2),
    (1, 1, 4, 8, 4, 1, 2), (2, 1, 4, 8, 4, 1, 2), (1, 1, 8, 2, 1, 1, 2),
    # XS (x slice staged in smem): m = 17..32
    (4, 1, 4, 8, 4, 1, 0, 1), (4, 1, 4, 8, 4, 2, 0, 1), (4, 1, 8, 4, 4, 1, 0, 1), (4, 2, 4, 8, 4, 1, 0, 1), (4, 1, 8, 8, 2, 1, 0, 1),
    (4, 1, 4, 4, 4, 1, 0, 1), (4, 1, 4, 4, 4, 2, 0, 1), (4, 2, 4, 4, 4, 1, 0, 1), (4, 1, 8, 2, 4, 1, 0, 1), (4, 1, 4, 2, 1, 1, 0, 1),
    (4, 2, 4, 2, 1, 1, 0, 1), (4, 1, 8, 2, 1, 1, 0, 1), (2, 1, 4, 8, 4, 1, 0, 1), (2, 1, 4, 4, 4, 1, 0, 1),
    # XS 2 (x at use)
    (4, 1, 4, 8, 4, 2, 0, 2), (4, 1, 4, 8, 4, 1, 0, 2), (4, 1, 8, 4, 4, 2, 0, 2), (4, 1, 8, 8, 2, 2, 0, 2), (4, 2, 16, 8, 1, 1, 0, 2),
    (4, 1, 8, 16, 1, 2, 0, 2), (4, 1, 4, 4, 4, 2, 0, 2), (4, 2, 4, 16, 1, 2, 0, 2), (4, 1, 4, 16, 1, 2, 0, 2), (4, 1, 8, 2, 1, 2, 0, 2),
    (4, 1, 4, 4, 1, 2, 0, 2), (2, 1, 4, 8, 4, 2, 0, 2), (2, 1, 8, 16, 1, 2, 0, 2), (2, 2, 4, 16, 1, 2, 0, 2),
    # XS 9 (N11: next unit's x loaded right after this unit's MMAs): qkv m32 pick; pooler/unpooler m32 ST1 (decode layer)
    (4, 1, 4, 8, 4, 1, 0, 9), (4, 1, 8, 16, 1, 1, 0, 9), (4, 1, 4, 16, 1, 1, 0, 9),
]


def _cfg7(c):
    """(MT, WR, WK, KU, S, ST[, CP, XS, P, O]) -> all 10 fields (CP 0, XS 0, P 1, O 0 by default)."""
    c = tuple(c) + (0,) * (8 - len(c))
    c = c if len(c) >= 9 else c + (1,)
    return c if len(c) == 10 else c + (0,)


# EP 1 instances (rd_linear epi=): the decode layer's pooler picks (T=16; T=32 XS 2)
RD_CFGS_EP = [(2, 1, 8, 16, 1, 2), (4, 1, 8, 16, 1, 2, 0, 2), (4, 1, 8, 16, 1, 1, 0, 9)]


def _rd_ep_cases():
    out = []
    for fmt in (0, 1):
        for c in RD_CFGS_EP:
            mt, wr, wk, ku, s, st, cp, xs, p, o = _cfg7(c)
            out.append(f"  if (fmt=={fmt}&&mt=={mt}&&wr=={wr}&&wk=={wk}&&ku=={ku}&&s=={s}&&st=={st}&&cp=={cp}&&xs=={xs}&&p=={p}&&o=={o}) return "
                       f"rd_launch_t<{fmt},{mt},{wr},{wk},{ku},{s},{st},{cp},{xs},{p},{o},1>(wp, x, out, esc, m, N, K, (uint32_t)T, stream, ew, ess);")
    return "\n".join(out)


# rd2 (lane escape slots, RT row tiles per warp; BEAM N9/N10): (MT, RT, WK, KU, S, ST, XS, E). Only the picks are built
# (muse_bf16_proj/lab/prof/n10_*.txt, judged us list kernel -> rd2): qkv m1/m8 9.5 -> 9.0-9.2; qkv m16 (XS 4 x ring, ST 2)
# 10.1 -> 9.5-9.7; o m16 5.55 -> 5.3-5.5. qkv m32 RT 2 ties the list kernel (not built).
# 9th field PT (default 0): 1 = PDL primary trigger at entry (decode layer qkv m16 -> sliding attention, decx comb)
RD2_CFGS = [(1, 1, 4, 8, 4, 2, 0, 2), (2, 1, 4, 8, 4, 2, 4, 2), (2, 1, 4, 4, 1, 1, 0, 2), (2, 1, 4, 8, 4, 2, 4, 2, 1),
            (1, 1, 8, 2, 1, 1, 4, 2)]  # o m1/m8 (coordinator Oct 27: sw/us lanes -0.10/-0.18 us paired)


def _c9(c):
    return tuple(c) + (0,) * (9 - len(c))


def _rd2_cases():
    return "\n".join(f"  if (mt=={c[0]}&&rt=={c[1]}&&wk=={c[2]}&&ku=={c[3]}&&s=={c[4]}&&st=={c[5]}&&xs=={c[6]}&&e=={c[7]}&&pt=={c[8]}) return "
                     f"rd2_launch_t<{','.join(map(str, c))}>(wp, x, out, esc, m, N, K, (uint32_t)T, stream);" for c in map(_c9, RD2_CFGS))


def _rd_cases():
    out = []
    for fmt in (0, 1, 2, 3):
        for c in (RD_CFGS if fmt < 2 else RD_CFGS_HILO if fmt == 2 else RD_CFGS_HILO12):
            mt, wr, wk, ku, s, st, cp, xs, p, o = _cfg7(c)
            out.append(f"  if (fmt=={fmt}&&mt=={mt}&&wr=={wr}&&wk=={wk}&&ku=={ku}&&s=={s}&&st=={st}&&cp=={cp}&&xs=={xs}&&p=={p}&&o=={o}) return "
                       f"rd_launch_t<{fmt},{mt},{wr},{wk},{ku},{s},{st},{cp},{xs},{p},{o}>(wp, x, out, esc, m, N, K, (uint32_t)T, stream);")
    return "\n".join(out)


_RD_MOD = None


def _rd_ext():
    global _RD_MOD
    if _RD_MOD is None:
        cpp = ("#include <stdint.h>\nint rd_launch(int fmt, int mt, int wr, int wk, int ku, int s, int st, int cp, int xs, int p, int o, "
               "int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int64_t T, int64_t stream);\n"
               "int rd_launch_ep(int fmt, int mt, int wr, int wk, int ku, int s, int st, int cp, int xs, int p, int o, "
               "int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int64_t T, int64_t stream, int64_t ew, int64_t ess);\n"
               "int rd2_launch(int mt, int rt, int wk, int ku, int s, int st, int xs, int e, int pt, int64_t wp, int64_t x, int64_t out, "
               "int64_t esc, int m, int N, int K, int64_t T, int64_t stream);")
        _RD_MOD = load_inline("okc_proj_rd_v11", cpp, cuda_sources=_RD_SRC.replace("@@CASES@@", _rd_cases()).replace("@@EPCASES@@", _rd_ep_cases())
                              .replace("@@RD2CASES@@", _rd2_cases()), functions=["rd_launch", "rd_launch_ep", "rd2_launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                              verbose=False)
    return _RD_MOD


def rd_units(w):
    """bf16 [N, K] -> int32 16-bit patterns [N/16, K/64, 32 lanes, 32 values] in A-fragment order. Unit value index =
    q*8 + khalf*4 + rowhalf*2 + pair (k16 step q, A register khalf*2+rowhalf); lane = g*4 + t; actual k within the
    k64 chunk = 16t + 4q + 2*khalf + pair (matches lane t loading x[16t .. 16t+15] as the B fragment)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)


def _i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def rd_encode12(v):
    """units -> (bytes [R, C, 1536] = [low bytes v0-15 | low bytes v16-31 | 4 code words] x 32 lanes, base,
    escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    eh = (v >> 8) & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    sign = (v >> 15) & 1
    # value j < 4: offset bits 8j..8j+2, sign bit 8j+7; value j >= 4 (i = j-4): offset bits 8i+4.., sign bit (8i+11) % 32,
    # so rotating the word right by 4 puts values 4-7 in the same places as values 0-3 (rd_dec)
    dpos = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    spos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << dpos) + (sign.view(r, c, 32, 4, 8).long() << spos)).sum(-1)
    code = _i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo = (v & 255).to(torch.uint8)
    data = torch.stack([lo[..., :16], lo[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    return data, base, (er, ec, el, ev, eh[er, ec, el, ev] ^ base)


def rd_decode12(data, base, esc):
    """Host inverse of rd_encode12 (proves the pack exact before use)."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    dpos = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    spos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = ((code[..., None] >> dpos) & 7).reshape(r, c, 32, 32)
    s = ((code[..., None] >> spos) & 1).reshape(r, c, 32, 32)
    val = ((s << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, x7 = esc
    val[er, ec, el, ev] ^= (x7 << 8).to(torch.int32)
    return val


def rd_pack(w, cfg, allow12=True, hilo12=False):
    """Stream for one geometry. Returns dict(wp, esc, T, fmt, cfg, N, K) or None (geometry does not fit)."""
    mt, wr, wk, ku, s, st, cp, xs, p, o = _cfg7(cfg)
    N, K = w.shape
    if (wr * mt * 32) % p or p > s:
        return None
    if N % (16 * wr) or s * wk * ku * 64 != K or ku % st:
        return None
    if xs == 1 and 8 * mt * (wk * ku * 64 + 8) * 2 > 200 * 1024:
        return None  # the staged x slice would not fit in shared memory
    R, C = N // 16, K // 64
    v = rd_units(w) if w.dtype == torch.bfloat16 else None
    gx, nw = R // wr, wr * wk
    G = gx * s * nw
    dev = w.device
    fmt, base, escl = 0, 0, None
    if w.dtype == torch.float32:  # router: hi/lo units (router_hilo: exact-finite split, hi clamped to +-bf16 max)
        hi = w.to(torch.bfloat16)
        big = torch.isinf(hi) & torch.isfinite(w)
        hi = torch.where(big, torch.full_like(hi, torch.finfo(torch.bfloat16).max).copysign(w.to(torch.bfloat16)), hi)
        lo = (w - hi.float()).to(torch.bfloat16)
        parts = []
        for h in (hi, lo):
            u = rd_units(h).view(R, C, 32, 4, 8).permute(0, 1, 3, 2, 4)
            parts.append(torch.where(u >= 32768, u - 65536, u).to(torch.int16).contiguous().view(torch.uint8).view(R, C, 2048))
        data, fmt, allow12 = torch.cat(parts, -1).contiguous(), 2, False
        if hilo12 and _cfg7(cfg) in {_cfg7(c) for c in RD_CFGS_HILO12}:
            enc = [rd_encode12(rd_units(h)) for h in (hi, lo)]
            if all(torch.equal(rd_decode12(*e), rd_units(h)) for e, h in zip(enc, (hi, lo))):
                data = torch.cat([enc[0][0], enc[1][0]], -1).contiguous()
                base = enc[0][1] | (enc[1][1] << 8)
                escl = tuple(torch.cat([a, b + (16 * 2 if i == 3 else 0)]) for i, (a, b) in enumerate(zip(enc[0][2], enc[1][2])))
                fmt = 3
    if allow12:
        data, base, escl = rd_encode12(v)
        if not torch.equal(rd_decode12(data, base, escl), v):
            data = None
        else:
            fmt = 1
    if fmt == 0:
        data = v.view(R, C, 32, 4, 8).permute(0, 1, 3, 2, 4)
        data = torch.where(data >= 32768, data - 65536, data).to(torch.int16).contiguous().view(torch.uint8).view(R, C, 2048)
    B = data.shape[-1]
    # stream order: [stage si][global warp gw] units; gw = (by*gx + bx)*nw + wk_i*wr + wr_i
    si = torch.arange(ku, device=dev).view(ku, 1)
    gw = torch.arange(G, device=dev).view(1, G)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = bx * wr + wri
    chunk = (by * wk + wki) * ku + si
    wp = data.view(R * C, B)[(tile * C + chunk).reshape(-1)].contiguous().view(-1)
    esc = torch.full((G, RD_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if fmt in (1, 3) and escl[0].numel():
        er, ec, el, ev, x7 = escl
        bx_e, wr_e = er // wr, er % wr
        by_e, rem = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem // ku, rem % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > RD_ESC_CAP:
            return rd_pack(w, cfg, allow12=False)  # too many escapes for one warp's list: bf16 / FMT 2 stream (still exact)
        order = torch.argsort(g_e * 4096 + s_e)
        g_s, s_s = g_e[order], s_e[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2                         # A register 0..15 within the unit (k16 step q = reg // 4)
        half = ev[order] % 2
        entry = (s_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (half.long() << 7) | x7[order].long()
        esc[g_s, rank] = _i32(entry)
    return {"wp": wp, "esc": esc, "T": base if fmt == 3 else base * 0x01010101, "fmt": fmt, "cfg": cfg, "N": N, "K": K}


def rd2_pack(w, c):
    """rd2 stream + per-lane escape slots for c = (MT, RT, WK, KU, S, ST, XS, E), or None when it does not apply (not
    12-bit, or some lane of some warp holds more than E escapes: use rd_pack's list kernel then). Slot word (one per
    (warp, slot e, lane), -1 = empty): unit si << 16 | j << 11 | k << 8 | (exponent - base) & 255, k = rd_dec2 T index
    (A register pair), j = byte. The slots are decoded back on the host and compared with the escape list before use."""
    mt, rt, wk, ku, s_, st, xs, E = tuple(c)[:8]
    if E < 1 or _c9(c) not in {_c9(q) for q in RD2_CFGS}:
        return None
    pk = rd_pack(w, (mt, rt, wk, ku, s_, st, 0, xs))
    if pk is None or pk["fmt"] != 1:
        return None
    N, K = w.shape
    dev = w.device
    _, base, escl = rd_encode12(rd_units(w))
    gx, nw = (N // 16) // rt, rt * wk
    G = gx * s_ * nw
    slots = torch.full((G, E, 32), -1, dtype=torch.int32, device=dev)
    er, ec, el, ev, x7 = escl
    if er.numel():
        by_e, rem = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem // ku, rem % ku
        g_e = (by_e * gx + er // rt) * nw + wk_e * rt + er % rt
        gl = g_e * 32 + el
        o2 = torch.argsort(gl)
        gls = gl[o2]
        rk = torch.arange(len(gls), device=dev) - torch.searchsorted(gls, gls)
        if int(rk.max()) >= E:
            return None
        evo = ev[o2]
        reg, half = evo // 2, evo % 2
        k, j = reg // 2, (reg % 2) * 2 + half
        delta = (x7[o2] ^ base) - base
        word = (s_e[o2].long() << 16) | (j.long() << 11) | (k.long() << 8) | (delta.long() & 0xFF)
        slots[g_e[o2], rk, el[o2]] = _i32(word)
        # host proof: decode every slot back to (warp, unit, lane, value, exponent) and match the escape list
        q = slots.view(-1).long() & 0xFFFFFFFF
        live = q != 0xFFFFFFFF
        gi = torch.arange(G, device=dev).view(G, 1, 1).expand(G, E, 32).reshape(-1)[live]
        li = torch.arange(32, device=dev).view(1, 1, 32).expand(G, E, 32).reshape(-1)[live]
        q = q[live]
        d = ((q & 0xFF) ^ 0x80) - 0x80
        vi = ((q >> 8) & 7) * 4 + ((q >> 11) & 3)
        got = torch.stack([gi, q >> 16, li, vi, (base + d) & 127], 1)
        want = torch.stack([g_e, s_e, el, ev, x7 ^ base], 1).long()
        if got.shape != want.shape or not torch.equal(torch.unique(got, dim=0), torch.unique(want, dim=0)):
            return None
    return dict(pk, esc=slots.view(-1), rd2=_c9(c))


def rd_linear(x, pk, out=None, epi=None):
    """epi = (w [N] bf16, ss [>= m] fp32): EP build, out = bf16(y * w) and ss[t] += sum_n y[t, n]^2 (ss pre-zeroed by the
    caller); None when the cfg has no EP instance."""
    if epi is not None and pk is not None and (_cfg7(pk["cfg"]) not in {_cfg7(c) for c in RD_CFGS_EP} or pk["fmt"] in (2, 3)):
        return None
    if pk is None or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.shape[1] != pk["K"] or x.data_ptr() % 16:
        return None
    m = x.shape[0]
    mt = pk["cfg"][0]
    if m < 1 or m > 8 * mt:
        return None
    if out is None:
        out = torch.empty((m, pk["N"]), device=x.device, dtype=torch.float32 if pk["fmt"] in (2, 3) else torch.bfloat16)
    if "rd2" in pk:
        if epi is not None:
            return None
        rc = _rd_ext().rd2_launch(*pk["rd2"], pk["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), pk["esc"].data_ptr(), m,
                                  pk["N"], pk["K"], pk["T"], torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"proj_rd: rd2 launch failed {rc} cfg {pk['rd2']}")
        return out
    if epi is not None:
        rc = _rd_ext().rd_launch_ep(pk["fmt"], *_cfg7(pk["cfg"]), pk["wp"].data_ptr(), x.data_ptr(), out.data_ptr(),
                                    pk["esc"].data_ptr(), m, pk["N"], pk["K"], pk["T"], torch.cuda.current_stream().cuda_stream,
                                    epi[0].data_ptr(), epi[1].data_ptr())
    else:
        rc = _rd_ext().rd_launch(pk["fmt"], *_cfg7(pk["cfg"]), pk["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), pk["esc"].data_ptr(),
                                m, pk["N"], pk["K"], pk["T"], torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"proj_rd: launch failed {rc} cfg {pk['cfg']}")
    return out


def rd_selfcheck():
    """Bit-exact one-hot probes (every weight reproduced), random rows vs fp64, forced escapes and extreme values."""
    torch.manual_seed(0)
    for (N, K) in ((2304, 8192), (1024, 4096), (8192, 1024)):
        w = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
        w[5, 100] = 3e38; w[70, 2000 % K] = 1e-30; w[71, 3 % K] = -9.2e-41; w[N - 1, K - 1] = -2.5e30
        for cfg in RD_CFGS:
            pk = rd_pack(w, cfg)
            if pk is None:
                continue
            mt = cfg[0]
            for m in sorted({1, 8 * mt - 3, 8 * mt}):
                x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
                y = rd_linear(x, pk)
                ref = x.double() @ w.double().T
                fin = ref.abs() < 1e37  # products of the planted 3e38 overflow fp32 by design
                err = ((y.double() - ref)[fin].norm() / ref[fin].norm()).item()
                assert err < 5e-3, (N, K, cfg, m, err)
            eye = torch.zeros(8, K, device="cuda", dtype=torch.bfloat16)
            for k0 in range(0, K, K // 4):  # one-hot columns: output row must equal the weight column exactly
                eye.zero_()
                for i in range(min(8, 8 * mt)):
                    eye[i, (k0 + 37 * i) % K] = 1
                y = rd_linear(eye[:min(8, 8 * mt)], pk)
                cols = [(k0 + 37 * i) % K for i in range(min(8, 8 * mt))]
                assert torch.equal(y, w[:, cols].t().contiguous()), (N, K, cfg, k0)
        for c in RD2_CFGS:
            pk = rd2_pack(w, c)
            if pk is None:
                continue
            mt = c[0]
            ref_pk = rd_pack(w, (mt, 1, c[2], c[3], c[4], c[5], 0, c[6]))  # list kernel, WR 1 (same per-row MMA order)
            for m in sorted({1, 8 * mt - 3, 8 * mt}):
                x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
                x[:, 100] = 3e38 / 64
                assert torch.equal(rd_linear(x, pk), rd_linear(x, ref_pk)), (N, K, c, m)  # same MMAs as the XOR patch
            eh = (w.view(torch.int16).to(torch.int32) >> 8) & 127
            b7 = pk["T"] & 127
            cols = torch.nonzero(((eh - b7) < 0).any(0) | ((eh - b7) > 7).any(0)).flatten().tolist()[:512]
            for j in range(0, len(cols), min(8, 8 * mt)):
                cc = cols[j:j + min(8, 8 * mt)]
                eye = torch.zeros(len(cc), K, device="cuda", dtype=torch.bfloat16)
                eye[torch.arange(len(cc)), torch.tensor(cc)] = 1
                assert torch.equal(rd_linear(eye, pk), w[:, cc].t().contiguous()), (N, K, c, cc)
        print(f"proj_rd selfcheck ok N={N} K={K}")
    w = torch.randn(256, 8192, device="cuda") / 8192 ** 0.5  # router: FP32 weights, hi/lo
    w[3, 5] = 3.4e38; w[9, 7] = -3.39e38; w[100, 4000] = 1e-45
    for cfg, h12 in [(c, False) for c in RD_CFGS_HILO] + [(c, True) for c in RD_CFGS_HILO12]:
        pk = rd_pack(w, cfg, hilo12=h12)
        if pk is None:
            continue
        assert pk["fmt"] == (3 if h12 else 2), (cfg, pk["fmt"])
        for m in sorted({1, 8 * cfg[0]}):
            x = torch.randn(m, 8192, device="cuda").to(torch.bfloat16)
            x[:, 5] = 2.0 ** -120; x[:, 7] = 2.0 ** -120
            y = rd_linear(x, pk)
            ref = x.double() @ w.double().T
            err = ((y.double() - ref).norm() / ref.norm()).item()
            assert torch.isfinite(y).all() and err < 2e-5, (cfg, m, err)
            if h12:  # FMT 3 re-encodes FMT 2's bf16 halves losslessly: same MMAs, bitwise equal output
                assert torch.equal(y, rd_linear(x, rd_pack(w, cfg))), (cfg, m)
    print("proj_rd selfcheck ok router hi/lo")


if __name__ == "__main__":
    rd_selfcheck()
# ---- end lib/proj_rd.py ----
_RD_PICKS = {"qkv_gate:1": (1, 1, 4, 8, 4, 2), "qkv_gate:8": (1, 1, 4, 8, 4, 2), "qkv_gate:16": (2, 1, 4, 8, 4, 1),
             "pooler:1": (1, 2, 16, 8, 1, 1), "pooler:8": (1, 2, 16, 8, 1, 1),
             "o:1": (1, 1, 8, 2, 1, 2), "o:8": (1, 1, 8, 2, 1, 2), "o:16": (2, 1, 4, 4, 1, 1),
             "unpooler:16": (2, 2, 4, 16, 1, 2), "pooler:16": (2, 1, 8, 16, 1, 2),
             "qkv_gate:32": (4, 1, 4, 8, 4, 1, 0, 9), "router:8": (1, 1, 8, 1, 16, 1)}
# lane proj-1027f (Oct 27, BEAM N11): qkv m32 XS 9 (next unit's x loaded right after this unit's MMAs, so the x round trip
# leaves each unit's chain): paired 11.9 -> 11.1 judged us, bitwise equal to XS 2.
_prepare_rd = prepare


def prepare(weights):
    state = _prepare_rd(weights)
    streams, picks = {}, {}
    for key, cfg in _RD_PICKS.items():
        layer = key.split(":")[0]
        geo = (layer,) + cfg[1:5]  # the stream depends on (WR, WK, KU, S) only
        if geo not in streams:
            streams[geo] = rd_pack(weights[layer].contiguous(), cfg)
        pk = streams[geo]
        picks[key] = None if pk is None else dict(pk, cfg=cfg)
    state["rd"] = picks
    return state


def _rd_fn(key, fallback):
    def fn(data, state):
        c = data["config"]
        pk = state.get("rd", {}).get(key)
        y = rd_linear(data["x"], pk) if pk is not None and pk["N"] == c["n"] else None
        return y if y is not None else VARIANTS[fallback](data, state)
    return fn


for _key in _RD_PICKS:
    VARIANTS["rd_" + _key] = _rd_fn(_key, _DISPATCH[_key])
    _DISPATCH[_key] = "rd_" + _key


# ---- lane proj (Oct 26): Nathen v18 kernels adopted where they beat ours in one process (MIT; lib/proj_nf.py is
# generated from his source by lab/nf_extract.py, router hi clamped to +-bf16 max). Paired, same container, A/A'
# control (prof/nathen/h2h_v26_nathen.txt, judge us ours -> his): router m=1 4.45 -> 4.00 (rr_scalar), m=8 4.70 -> 4.37
# and m=16 5.18 -> 4.54 (routertail, 16-CTA cluster reduce-scatter), m=128 6.94 -> 6.40 and m=256 8.53 -> 7.98 (rwdl
# wgmma); unpooler m=1 4.58 -> 4.16 and m=8 4.67 -> 4.38 (smtrace 12-bit); qkv m=128 15.62 -> 14.02 (qb_kernel);
# o m=128 7.36 -> 6.98 (ol_projection), o m=32 6.26 -> 5.95 (ol_projection direct).
# ---- begin lib/proj_nf.py (bundled from okc/lib) ----
"""Kernels adopted from NathenFernandes/muse-bf16-proj v18 (MIT License, Copyright (c) Nathen Fernandes;
github.com/NathenFernandes/muse-bf16-proj @86aff75). GENERATED by muse_bf16_proj/lab/nf_extract.py from his
expanded submission: verbatim code, top-level names prefixed nf_. Only edit: router hi/lo packers clamp hi to
+-bf16 max (7 sites) so |w| > 3.3895e38 stays finite (lab/extreme_check.py).
Owner: muse_bf16_proj lane proj (Oct 26). Used by: muse_bf16_proj sub_v28+.
"""
import hashlib
import torch
from torch.utils.cpp_extension import load_inline

nf_BF16_MAX = 3.3895313892515355e38
def nf__mma(n):
    regs = ', '.join((f'%{i}' for i in range(n // 2)))
    outs = ', '.join((f'"+f"(d[{i}])' for i in range(n // 2)))
    return f'__device__ __forceinline__ void rr_mma_{n}(float* d, uint64_t a, uint64_t b) {{\n    asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(a), "l"(b));\n}}'
nf_ROUTER_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t rr_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void rr_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD void rr_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
RD uint32_t rr_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void rr_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD float4 rr_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
RD void rr_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t rr_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void rr_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
@@MMA@@

template<int BN,int S,int ST,int SW,int RED,int PIPE>
__global__ __launch_bounds__((PIPE&2)?256:128) void rr_kernel(const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap tx, float* out, int m) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int WB=NR*128, XB=TM*128, SB=WB*2+XB;
  constexpr int NF=64*BN, NV=NF/4, OWN=NV/S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, rank=blockIdx.x%S;
  const int row=blockIdx.x/S*NR, tok=blockIdx.y*TM;
  const uint32_t base=rr_smem(sm), bars=base+ST*SB, empty=bars+ST*8, rb=(empty+((PIPE&2)?ST*8:0)+15)&~15u;
  const uint32_t recv=rb+16;
  const int kb=rank*(128/S);
  auto load=[&](int i) {
    const int st=i%ST;
    const uint32_t b=bars+st*8, d=base+st*SB;
    rr_expect(b,SB);
    rr_tma(d,&tw,0,((row/NR)*128+kb+i)*NR*2,b);
    rr_tma(d+2*WB,&tx,(kb+i)*64,tok,b);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) { rr_init(bars+i*8,1); if constexpr(PIPE&2) rr_init(empty+i*8,4); }
    asm volatile("fence.proxy.async.shared::cta;" :::"memory");
    if constexpr(PIPE&4) {
    if constexpr(RED>=1) {
      rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rr_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
#pragma unroll
    for(int i=0;i<ST && i<128/S;i++) load(i);
    if constexpr(!(PIPE&4)) {
    if constexpr(RED>=1) {
      rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rr_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
  }
  __syncthreads();
  if constexpr(RED>=1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) {
        for(int i=ST;i<128/S;i++) {
          rr_wait(empty+(i%ST)*8,((i/ST)-1)&1);
          load(i);
        }
      }
      if constexpr(RED>=1) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
      if constexpr(RED!=2) rr_sync();
      return;
    }
  }
  float acc[BN/2];
#pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(acc[j]));
  int prev=0;
#pragma unroll 1
  for(int i=0;i<128/S;i++) {
    const int st=i%ST;
    rr_wait(bars+st*8,(i/ST)&1);
    const uint32_t w=base+st*SB, x=w+2*WB;
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" :::"memory");
#pragma unroll
    for(int q=0;q<4;q++) {
      const uint64_t dx=rr_desc(x+q*32),dh=rr_desc(w+q*32),dl=rr_desc(w+WB+q*32);
      if constexpr(SW) { @@CALL_H@@; @@CALL_L@@; }
      else { @@CALL_NH@@; @@CALL_NL@@; }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" :::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" :::"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    if constexpr(PIPE&2) {
      if constexpr(PIPE&1) {
        if(i>0 && prev+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+(prev%ST)*8):"memory");
      } else {
        if(i+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+st*8):"memory");
      }
    } else if constexpr(PIPE&1) {
      if(i>0 && prev+ST<128/S && tid==0) load(prev+ST);
    } else {
      if(i+ST<128/S && tid==0) load(i+ST);
    }
    prev=i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
  auto emit=[&](int v,float4 z) {
    const int t=v%128, j=v/128, ln=t&31, wr=t>>5;
    const int ar=wr*16+(ln>>2),bc=j*8+(ln&3)*2;
    const float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      const int a=ar+(c/2)*8, b=bc+(c&1);
      const int tr=tok+(SW?b:a), wc=row+(SW?a:b);
      if(tr<m) out[tr*256+wc]=vv[c];
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int j=0;j<BN/8;j++) emit(j*128+tid,make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]));
  } else if constexpr(RED==0) {
    float4* part=(float4*)sm;
#pragma unroll
    for(int j=0;j<BN/8;j++) part[j*128+tid]=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
    rr_sync();
    for(int t=tid;t<OWN;t+=128) {
      const int v=rank*OWN+t;
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rr_add(sum,rr_pull(rr_map(base+v*16,r)));
      emit(v,sum);
    }
    rr_sync();
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/8;j++) {
      const int v=j*128+tid, dst=v/OWN, local=v%OWN;
      const float4 val=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
      const uint32_t addr=recv+(rank*OWN+local)*16;
      if(dst==rank) *(float4*)(sm+(addr-base))=val;
      else rr_push(rr_map(addr,dst),val,rr_map(rb,dst));
    }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;" :::"memory"); else __syncthreads();
    rr_wait(rb,0);
    for(int t=tid;t<OWN;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rr_add(sum,*(float4*)(sm+recv-base+(r*OWN+t)*16));
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED!=2) rr_sync();
  }
}

typedef CUresult (*RR_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int rr_map_host(CUtensorMap* tm,int64_t p,int inner,int outer,int box) {
  static RR_Encode enc=nullptr;
  if(!enc) { cudaDriverEntryPointQueryResult q; if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q)!=cudaSuccess||!enc) return -100; }
  cuuint64_t dims[2]={(uint64_t)inner,(uint64_t)outer},stride[1]={(uint64_t)inner*2};
  cuuint32_t sz[2]={64,(uint32_t)box},es[2]={1,1};
  return (int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,sz,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template<int BN,int S,int ST,int SW,int RED,int PIPE>
int rr_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int bytes=ST*(2*NR+TM)*128+ST*8*((PIPE&2)?2:1)+48+(RED>=1?64*BN*4:0);
  auto fn=rr_kernel<BN,S,ST,SW,RED,PIPE>;
  static bool configured=false;
  if(!configured) {
    cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(e!=cudaSuccess)return -(int)e;
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(256/NR*S,(m+TM-1)/TM,1);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};
  if(S>1){cfg.attrs=attr;cfg.numAttrs=1;}
  if(query==1){int n=0;cudaError_t e=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);return e==cudaSuccess?n:-(int)e;}
  CUtensorMap tw,tx;
  int e=rr_map_host(&tw,w,64,256*128*2,NR*2);if(e)return e;
  e=rr_map_host(&tx,x,8192,m,TM);if(e)return e;
  cudaError_t err=cudaLaunchKernelEx(&cfg,fn,tw,tx,(float*)out,m);
  return err==cudaSuccess?0:(int)err;
}
int rr_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
 switch(id){@@CASES@@ default:return -99;}
}
@@SCALAR@@
'''
nf_ROUTER_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint rr_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\nint rr_scalar(int64_t,int64_t,int64_t,int,int64_t,int);\nint rr_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);\n'

def nf_build_router(configs):
    src = nf_ROUTER_CUDA.replace('@@MMA@@', '\n'.join((nf__mma(n) for n in sorted({c[0] for c in configs}))))
    for (tag, a, b) in [('H', 'dh', 'dx'), ('L', 'dl', 'dx'), ('NH', 'dx', 'dh'), ('NL', 'dx', 'dl')]:
        src = src.replace('@@CALL_' + tag + '@@', ' '.join((f'if constexpr(BN=={n}) rr_mma_{n}(acc,{a},{b});' for n in sorted({c[0] for c in configs}))))
    cases = '\n'.join((f"case {i}: return rr_launch_t<{','.join(map(str, c))}>(w,x,out,m,stream,query);" for (i, c) in enumerate(configs)))
    src = src.replace('@@CASES@@', cases).replace('@@SCALAR@@', nf_ROUTER_SCALAR + nf_ROUTER_SMALL)
    name = 'router_' + hashlib.sha256(src.encode()).hexdigest()[:12]
    return load_inline(name, nf_ROUTER_CPP, cuda_sources=src, functions=['rr_launch', 'rr_scalar', 'rr_small'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def nf_pack_router(w, nr):
    hi = w.clamp(-nf_BF16_MAX, nf_BF16_MAX).to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    return torch.stack([p.view(256 // nr, nr, 128, 64).permute(0, 2, 1, 3) for p in (hi, lo)], dim=2).contiguous().view(-1, 64)

def nf_prepare_candidates(weights, configs):
    w = weights['router'].contiguous()
    return {'ext': nf_build_router(configs), 'configs': configs, 'weight': w, 'packed': {nr: nf_pack_router(w, nr) for nr in {64 if c[3] else c[0] for c in configs}}}

def nf_run_candidate(x, st, index):
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    stream = torch.cuda.current_stream().cuda_stream
    if index == -1:
        rc = st['ext'].rr_scalar(st['weight'].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], stream, 0)
    else:
        cfg = st['configs'][index]
        w = st['packed'][64 if cfg[3] else cfg[0]]
        rc = st['ext'].rr_launch(index, w.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], stream, 0)
    if rc:
        raise RuntimeError(f'router launch failed: config={index}, rc={rc}')
    return out
nf_ROUTER_CONFIGS = [(32, 16, 4, 1, 2, 1), (32, 8, 4, 0, 2, 1), (64, 4, 8, 1, 2, 3)]
nf_ROUTER_SCALAR = r'''
template<int M, int NT, int ST>
__global__ void rr_scalar_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                float* __restrict__ y, int m) {
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}

int rr_scalar(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=rr_scalar_kernel<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
'''
nf_ROUTER_SMALL = r'''
template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void rr_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+S*NI;
  const uint32_t rb=rr_smem(sm+(S+WK)*NI*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank==0 && tid==0) {rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  if(rank==0 && warp==0) __syncwarp();
  if(rank==0 && tid==0) {rr_expect(rb,(S-1)*NI*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  for(int v=tid;v<NI;v+=WK*32) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) rr_add(sum,part[k*NI+v]);
    if(rank==0)recv[v]=sum;
    else rr_push(rr_map(rr_smem(recv+rank*NI+v),0),sum,rr_map(rb,0));
  }
  if(rank==0) {
    __syncthreads();rr_wait(rb,0);
    for(int v=tid;v<NI;v+=WK*32) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int s=0;s<S;s++) rr_add(sum,recv[s*NI+v]);
      const int ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
      if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
      if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
    }
  }
}

template<int MT,int S,int WK>
int rr_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=rr_small_kernel<MT,S,WK>;
  constexpr int bytes=(S+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int rr_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {
#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return rr_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return rr_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=32)return rr_small_t<4,S,W>(w,x,out,m,stream,query);}
RSM(8,8) RSM(16,8) RSM(16,4)
return -99;
}

'''
nf_OLAYER_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
'''
nf_OLAYER_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'

def nf_olayer_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join((f'%{i}' for i in range(n // 2)))
        outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
        functions.append(f'OD void ol_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
    cases = '\n'.join((f"case {i}: return ol_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for (i, c) in enumerate(configs)))
    calls = '\n'.join((f'if constexpr(BN=={n}) ol_mma{n}(a,aw,ax);' for n in ns))
    return nf_OLAYER_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)

def nf_build_olayer(configs):
    for cfg in configs:
        (bn, bk, st, pipe, pack, hint, *groups) = cfg
        tw = groups[0] if groups else 1
        if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (0, 1, 2, 3)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
            raise ValueError(f'unsupported olayer configuration: {cfg}')
    source = nf_olayer_source(configs)
    name = 'olayer_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name, nf_OLAYER_CPP, cuda_sources=source, functions=['ol_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)

def nf_pack_olayer(weight) -> torch.Tensor:
    columns = torch.arange(64, device=weight.device)[None, :] ^ (torch.arange(64, device=weight.device)[:, None] & 7) * 8
    tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()
nf_OLAYER_PRIMARY_CONFIGS = [(16, 256, 3, 3, 1, 1), (32, 128, 8, 1, 1, 1), (64, 128, 4, 3, 1, 1), (128, 128, 4, 3, 1, 1), (128, 64, 5, 3, 1, 1, 2)]
nf_OLAYER_NEARBY_CONFIGS = {bn: (bn, 128, 4, 3, 1, 1) if bn <= 128 else (bn, 64, min(8, 227000 // ((64 + bn) * 128 + 16)), 3, 1, 1) for bn in range(72, 249, 8)}
nf_OLAYER_CONFIGS = list(dict.fromkeys(nf_OLAYER_PRIMARY_CONFIGS + list(nf_OLAYER_NEARBY_CONFIGS.values())))

def nf_prepare_olayer_candidates(weights, configs) -> dict:
    weight = weights['o'].contiguous()
    return {'enabled': True, 'ext': nf_build_olayer(configs), 'configs': configs, 'weight': weight, 'packed': nf_pack_olayer(weight) if any((c[4] == 1 for c in configs)) else None, 'tiled32': weight.reshape(256, 32, 16, 64).permute(0, 2, 1, 3).contiguous() if any((c[4] == 2 for c in configs)) else None}

def nf_run_olayer_candidate(x, st, index) -> torch.Tensor:
    pack = st['configs'][index][4]
    weight = st['tiled32'] if pack == 2 else st['packed'] if pack == 1 else st['weight']
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    rc = st['ext'].ol_launch(index, x.data_ptr(), weight.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, 0)
    if rc:
        raise RuntimeError(f"olayer launch failed: {rc}, config={st['configs'][index]}")
    return out

def nf_prepare_olayer(weights) -> dict:
    weight = weights.get('o')
    if weight is None or weight.shape != (8192, 1024) or weight.dtype != torch.bfloat16 or (not weight.is_cuda):
        return {'enabled': False}
    if torch.cuda.get_device_capability(weight.device) != (9, 0):
        return {'enabled': False}
    st = nf_prepare_olayer_candidates(weights, nf_OLAYER_CONFIGS)
    st['token_configs'] = {bn: nf_OLAYER_CONFIGS.index(cfg) for (bn, cfg) in nf_OLAYER_NEARBY_CONFIGS.items()}
    for (index, cfg) in enumerate(nf_OLAYER_CONFIGS):
        m = cfg[0] * (cfg[6] if len(cfg) > 6 else 1)
        nf_run_olayer_candidate(torch.zeros((m, 1024), dtype=torch.bfloat16, device=weight.device), st, index)
    torch.cuda.synchronize(weight.device)
    return st

def nf_run_olayer(x, layer, n, st) -> torch.Tensor | None:
    if not st.get('enabled') or layer != 'o' or n != 8192:
        return None
    if x.ndim != 2 or x.shape[1] != 1024 or x.dtype != torch.bfloat16 or (not x.is_cuda) or (not x.is_contiguous()):
        return None
    if x.device != st['weight'].device or x.data_ptr() % 16 or (not 1 <= x.shape[0] <= 256):
        return None
    m = x.shape[0]
    if 65 <= m <= 224:
        index = st['token_configs'][(m + 7) // 8 * 8]
        return nf_run_olayer_candidate(x, st, index)
    return None
nf_tt_v12_smtrace1_SMTRACE_CUDA_TEMPLATE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SMD __device__ __forceinline__

SMD int4 smtrace_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint4 smtrace_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint32_t smtrace_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SMD uint32_t smtrace_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SMD void smtrace_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
SMD void smtrace_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = smtrace_prmt(T0, T1, cm);
  const uint32_t hhi = smtrace_prmt(T0, T1, cm >> 16);
  a[0] = smtrace_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = smtrace_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = smtrace_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = smtrace_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void smtrace_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
SMD void smtrace_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) smtrace_never(p);
}

SMD uint32_t smtrace_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMD uint32_t smtrace_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SMD uint32_t smtrace_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SMD void smtrace_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SMD void smtrace_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SMD void smtrace_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMD void smtrace_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void smtrace_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SMD void smtrace_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SMD bool smtrace_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

SMD uint64_t smtrace_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
SMD void smtrace_wait_bar(uint32_t bar) {
  if (smtrace_mbar_try(bar)) return;
#ifdef NF_WATCHDOG   // lab: 20 ms timeout + trap (release: plain spin)
  const uint64_t t0 = smtrace_gtime();
  while (!smtrace_mbar_try(bar))
    if (smtrace_gtime() - t0 > 20000000ull) __trap();
#else
  while (!smtrace_mbar_try(bar)) {}
#endif
}

SMD void smtrace_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SMD float4 smtrace_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SMD void smtrace_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMD void smtrace_store(float* p, float v) { *p = v; }

template <int FMT> struct SmFmt;
template <> struct SmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct SmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct SmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct SmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SMD void smtrace_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < SmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < SmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      smtrace_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      smtrace_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      smtrace_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      smtrace_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
SMD void smtrace_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
SMD void smtrace_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) smtrace_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
__global__ void __launch_bounds__(NTMAX) smtrace_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = SmFmt<FMT>::NL, NA = SmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = smtrace_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = smtrace_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        smtrace_mbar_init(bar, 1);
        smtrace_fence_init();
      }
      if (rank == 0) {
        __syncthreads();
        if(tid==0) {
          const uint32_t parts=RED==2?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);
          smtrace_mbar_expect(bar,parts*RT*TV*128u);
        }
      }
      smtrace_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = smtrace_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = smtrace_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = smtrace_ldx(xp);
          xv[slot][n][1] = smtrace_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    smtrace_order_point(m, outp);

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          smtrace_order_point(m, outp);
        } else {
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) smtrace_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          smtrace_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) smtrace_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  smtrace_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) smtrace_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          smtrace_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) smtrace_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                smtrace_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) smtrace_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) smtrace_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            smtrace_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            smtrace_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) smtrace_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2) {
            smtrace_cl_wait();
            if (t < TV) {
              const uint32_t rbar = smtrace_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else smtrace_st_async4(smtrace_mapa(smtrace_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            smtrace_wait_bar(bar);
            smtrace_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            smtrace_cl_wait();
            const uint32_t rbar = smtrace_mapa(bar, 0);
            smtrace_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else smtrace_st_async4(smtrace_mapa(smtrace_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            smtrace_wait_bar(bar);
            smtrace_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int smtrace_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
static int smtrace_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = smtrace_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = smtrace_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int smtrace_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
'''
nf_tt_v12_smtrace1_SMTRACE_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint smtrace_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'
nf_tt_v12_smtrace1_SMTRACE_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
nf_tt_v12_smtrace1_SMTRACE_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
nf_tt_v12_smtrace1_SMTRACE_ESC_CAP = 32

def nf_tt_v12_smtrace1_smtrace_cuda_source(instances):
    cases = []
    for (i, inst) in enumerate(instances):
        args = ', '.join((str(v) for v in (inst if len(inst) > 7 else inst + (0,) * 7)))
        cases.append(f'    case {i}: return smtrace_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
    return nf_tt_v12_smtrace1_SMTRACE_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))

def nf_tt_v12_smtrace1_smtrace_build(instances, name='small_m_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
    return load_inline(name, nf_tt_v12_smtrace1_SMTRACE_CPP + extra_cpp, cuda_sources=nf_tt_v12_smtrace1_smtrace_cuda_source(instances) + extra_cuda, functions=['smtrace_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def nf_tt_v12_smtrace1_smtrace_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    (n, k) = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def nf_tt_v12_smtrace1__smtrace_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def nf_tt_v12_smtrace1__smtrace_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def nf_tt_v12_smtrace1_smtrace_bf16_bytes(v):
    (r, c) = v.shape[:2]
    words = nf_tt_v12_smtrace1__smtrace_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def nf_tt_v12_smtrace1_smtrace_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    (r, c) = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(nf_tt_v12_smtrace1_SMTRACE_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = nf_tt_v12_smtrace1__smtrace_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    (er, ec, el, ev) = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def nf_tt_v12_smtrace1_smtrace_c12_unpack(data, base, esc):
    """Inverse of smtrace_c12_bytes, used to prove the packing is exact."""
    (r, c) = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(nf_tt_v12_smtrace1_SMTRACE_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    (er, ec, el, ev, xor7) = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def nf_tt_v12_smtrace1_smtrace_table(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def nf_tt_v12_smtrace1_smtrace_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.clamp(-nf_BF16_MAX, nf_BF16_MAX).to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [nf_tt_v12_smtrace1_smtrace_units(hi), nf_tt_v12_smtrace1_smtrace_units(lo)]
    else:
        mats = [nf_tt_v12_smtrace1_smtrace_units(w)]
    if fmt in (0, 2):
        data = torch.cat([nf_tt_v12_smtrace1_smtrace_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    (parts, tabs, escs) = ([], [], [])
    for (h, v) in enumerate(mats):
        (data, base, esc) = nf_tt_v12_smtrace1_smtrace_c12_bytes(v)
        if not torch.equal(nf_tt_v12_smtrace1_smtrace_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(nf_tt_v12_smtrace1_smtrace_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def nf_tt_v12_smtrace1_smtrace_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def nf_tt_v12_smtrace1_smtrace_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    (R, C, B) = data.shape
    geo = nf_tt_v12_smtrace1_smtrace_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    (gx, nw, G) = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    (cta, warp) = (gw // nw, gw % nw)
    (by, bx) = (cta // gx, cta % gx)
    (wri, wki) = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, nf_tt_v12_smtrace1_SMTRACE_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        (er, ec, el, ev, x7, half) = pk['esc']
        (bx_e, rem) = (er // (wr * rt), er % (wr * rt))
        (wr_e, j_e) = (rem // rt, rem % rt)
        (by_e, rem2) = (ec // (wk * ku), ec % (wk * ku))
        (wk_e, s_e) = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > nf_tt_v12_smtrace1_SMTRACE_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        (g_s, seq_s) = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = nf_tt_v12_smtrace1__smtrace_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def nf_tt_v12_smtrace1_smtrace_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    (wr, wk, ku, s) = cfg
    (m, k) = x.shape
    return ext.smtrace_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)
nf_tt_v12_smtrace1_SMTRACE_TABLE_M = {('router', 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8))}
nf_tt_v12_smtrace1_SMTRACE_TABLE_MT = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)), ('qkv_gate', 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)), ('o', 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('o', 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('unpooler', 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)), ('router', 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8))}
nf_tt_v12_smtrace1_SMTRACE_MAX_M = 32
nf_tt_v12_smtrace1_SMTRACE_TABLE_MT['pooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))
nf_tt_v12_smtrace1_SMTRACE_TABLE_MT['pooler', 4] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))
nf_tt_v12_smtrace1_SMTRACE_TABLE_MT['qkv_gate', 2] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))
nf_tt_v12_smtrace1_SMTRACE_TABLE_MT['unpooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))

def nf_tt_v12_smtrace1_smtrace_mt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0

def nf_tt_v12_smtrace1_smtrace_rows(layer, m, n_full):
    return 1024 if layer == 'unpooler' and m <= 8 else n_full

def nf_tt_v12_smtrace1_smtrace_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def nf_tt_v12_smtrace1_smtrace_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    (n, k) = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if nf_tt_v12_smtrace1_smtrace_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def nf_tt_v12_smtrace1_smtrace_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    (n, k) = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if nf_tt_v12_smtrace1_smtrace_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True

def nf_tt_v12_smtrace1_smtrace_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.clamp(-nf_BF16_MAX, nf_BF16_MAX).to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def nf_tt_v12_smtrace1_smtrace_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = nf_tt_v12_smtrace1_smtrace_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = nf_tt_v12_smtrace1_smtrace_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = nf_tt_v12_smtrace1_smtrace_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = nf_tt_v12_smtrace1_smtrace_verify_onehot(ext, inst_id[inst], sp, nf_tt_v12_smtrace1_smtrace_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and nf_tt_v12_smtrace1_smtrace_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)

def nf_tt_v12_smtrace1_smtrace_prepare_core(weights, table_m=None, table_mt=None, name='small_m_gemv'):
    table_m = dict(nf_tt_v12_smtrace1_SMTRACE_TABLE_M if table_m is None else table_m)
    table_mt = dict(nf_tt_v12_smtrace1_SMTRACE_TABLE_MT if table_mt is None else table_mt)
    entries = [((layer, 'm', m), v) for ((layer, m), v) in table_m.items()] + [((layer, 'mt', mt), v) for ((layer, mt), v) in table_mt.items()]
    specialized = []
    for (key, (inst, cfg)) in entries:
        if len(inst) == 7:
            (layer, kind, m) = key
            fixed_m = m if kind == 'm' else 0
            rows = nf_tt_v12_smtrace1_smtrace_rows(layer, m if fixed_m else inst[1] * 8, weights[layer].shape[0])
            inst = inst + (fixed_m, rows, nf_tt_v12_smtrace1_SMTRACE_LAYER_K[layer], *cfg)
        specialized.append((key, (inst, cfg)))
    entries = specialized
    instances = []
    for (_, (inst, _)) in entries:
        instances.append(inst)
        if nf_tt_v12_smtrace1_smtrace_bf16_twin(inst):
            instances.append(nf_tt_v12_smtrace1_smtrace_bf16_twin(inst))
    instances = list(dict.fromkeys(instances))
    st = {'plans': {}}
    if not instances:
        return st
    ext = nf_tt_v12_smtrace1_smtrace_build(instances, name)
    st['ext'] = ext
    inst_id = {inst: i for (i, inst) in enumerate(instances)}
    (packs, streams) = ({}, {})
    for (key, (inst, cfg)) in sorted(entries):
        layer = key[0]
        plan = nf_tt_v12_smtrace1_smtrace_plan(ext, inst_id, packs, streams, weights[layer], layer, key, inst, cfg)
        if plan is None and nf_tt_v12_smtrace1_smtrace_bf16_twin(inst):
            plan = nf_tt_v12_smtrace1_smtrace_plan(ext, inst_id, packs, streams, weights[layer], layer, key, nf_tt_v12_smtrace1_smtrace_bf16_twin(inst), cfg)
        if plan is not None:
            st['plans'][key] = plan
    del packs
    return st

def nf_tt_v12_smtrace1_smtrace_run_core(x, layer, n, st):
    m = x.shape[0]
    if not 1 <= m <= nf_tt_v12_smtrace1_SMTRACE_MAX_M:
        return None
    sp = st['plans'].get((layer, 'm', m)) or st['plans'].get((layer, 'mt', nf_tt_v12_smtrace1_smtrace_mt(m)))
    if sp is None or n != sp['rows'] or x.dtype != torch.bfloat16 or (x.shape[1] != nf_tt_v12_smtrace1_SMTRACE_LAYER_K[layer]) or (not x.is_cuda):
        return None
    x = x.contiguous()
    if x.data_ptr() % 16:
        return None
    out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
    if nf_tt_v12_smtrace1_smtrace_launch_raw(st['ext'], sp['inst_id'], sp, x, out, n, sp['cfg']) != 0:
        return None
    return out
nf_tt_v12_smtrace1_SMTRACE_ROUTES = {('unpooler', 1): ((1, 1, 1, 2, 2, 0, 256, 1, 1024, 4096, 1, 8, 2, 4), (1, 8, 2, 4)), ('unpooler', 8): ((1, 1, 1, 2, 2, 0, 512, 8, 1024, 4096, 1, 16, 2, 2), (1, 16, 2, 2))}

def nf_tt_v12_smtrace1_prepare_smtrace(weights):
    usable = {}
    for ((layer, m), (inst, cfg)) in nf_tt_v12_smtrace1_SMTRACE_ROUTES.items():
        w = weights.get(layer)
        if w is not None and w.is_cuda and (w.dtype == torch.bfloat16) and (w.ndim == 2) and (w.shape[1] == inst[9]) and (w.shape[0] >= inst[8]) and (torch.cuda.get_device_capability(w.device) == (9, 0)):
            usable[layer] = w
    routes = {key: value for (key, value) in nf_tt_v12_smtrace1_SMTRACE_ROUTES.items() if key[0] in usable}
    return nf_tt_v12_smtrace1_smtrace_prepare_core(usable, table_m=routes, table_mt={}, name='smtrace_final_3c2c50fe46c8')

def nf_tt_v12_smtrace1_run_smtrace(x, layer, n, st):
    if (layer, x.shape[0]) not in nf_tt_v12_smtrace1_SMTRACE_ROUTES:
        return None
    return nf_tt_v12_smtrace1_smtrace_run_core(x, layer, n, st)

def nf_tt_v14_qkv_qbig_mma(n):
    regs = ','.join((f'%{i}' for i in range(n // 2)))
    outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
    return f'__device__ __forceinline__ void q_mma_{n}(float* a,uint64_t x,uint64_t w) {{\n      asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(x),"l"(w));\n    }}'
nf_tt_v14_qkv_QKVBIG_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void* p) {return (uint32_t)__cvta_generic_to_shared(p);}
QD void q_init(uint32_t p,int n) {asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_expect(uint32_t p,int n) {asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_wait(uint32_t p,int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
QD void q_sync() {asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;":::"memory");}
QD uint32_t q_map(uint32_t p,int rank) {uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}
QD void q_push(uint32_t p,float4 v,uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
QD uint64_t q_desc(uint32_t p) {return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
QD uint64_t q_time() {uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;}
QD void q_tma(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");
}
QD void q_tma3(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k/64),"r"(r),"r"(b),"l"(policy):"memory");
}
@@MMA@@
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
__global__ __launch_bounds__((PIPE&2)?256:128) void qb_kernel(const __grid_constant__ CUtensorMap tw,
    const __grid_constant__ CUtensorMap tx,__nv_bfloat16* out,int m,unsigned long long* stamps) {
  constexpr int KT=(PIPE&32)?2:1, LR=(2304+G-1)/G, WB=NR*128, XB=TM*128, SB=KT*(WB+XB);
  constexpr int NV=NR*TM/4, OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int RB=ST*SB+ST*16, RECV=RED==3?0:RB+16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, rank=blockIdx.x%S, group=blockIdx.x/S;
  const int tok=blockIdx.y*TM, row=group*2304/G, rows=(group+1)*2304/G-row;
  const int kb=(128/KT)*rank/S, nkb=(128/KT)*(rank+1)/S-kb, own=RED>=4?((NV/128+S-1-rank)/S)*128:min(OWN,NV-rank*OWN);
  const uint32_t base=q_addr(sm), bars=base+ST*SB, empty=bars+ST*8, rb=base+RB;
  uint64_t begin=0, stream_end=0;
  if constexpr(PROFILE) begin=q_time();
  if constexpr(LR<NR) {
    for(int i=tid;i<ST*(NR-LR)*32;i+=blockDim.x) {
      int stage=i/((NR-LR)*32), j=i%((NR-LR)*32);
      ((uint32_t*)(sm+stage*SB+LR*128))[j]=0;
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
  }
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));
  auto tma=[&](uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
    if constexpr(PIPE&2048)q_tma3(p,tm,k,r,b,policy);else q_tma(p,tm,k,r,b,policy);
  };
  if constexpr(PIPE&4096)asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pw));
  auto load=[&](int i) {
    const int stage=i%ST;
    q_expect(bars+stage*8,KT*(LR*128+XB));
    if constexpr(KT==2)tma(base+stage*SB,&tw,0,(group*128+(kb+i)*KT)*NR,bars+stage*8,pw);
    else tma(base+stage*SB,&tw,(kb+i)*64,group*LR,bars+stage*8,pw);
#pragma unroll
    for(int q=0;q<KT;q++)tma(base+stage*SB+KT*WB+q*XB,&tx,((kb+i)*KT+q)*64,tok,bars+stage*8,px);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) {q_init(bars+i*8,1);if constexpr(PIPE&2)q_init(empty+i*8,4);}
    if constexpr(S>1) q_init(rb,1);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    if constexpr(S>1 && RED<4) {q_expect(rb,(S-1)*own*16);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
#pragma unroll
    for(int i=0;i<ST;i++) if(i<nkb)load(i);
  }
  __syncthreads();
  if constexpr(S>1 && RED>=4) {
    if(tid==((PIPE&2)?128:0)) {
      q_expect(rb,(S-1)*own*16);
      asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    }
    __syncthreads();
  }
  if constexpr(S>1 && RED!=3) asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) for(int i=ST;i<nkb;i++) {q_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
      if constexpr(S>1) {
        if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
        if constexpr(RED==1 || RED==3) q_sync();
      }
      return;
    }
  }
  float a[(TM/64)*(NR/2)];
#pragma unroll
  for(int h=0;h<TM/64;h++)
#pragma unroll
    for(int j=0;j<NR/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(a[h*(NR/2)+j]));
if constexpr(PIPE&64) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll 1
  for(int i=0;i<nkb;i++) {
    const int stage=i%ST;
    q_wait(bars+stage*8,(i/ST)&1);
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    if constexpr(!(PIPE&64)) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
    for(int k=0;k<4*KT;k++) {
      if constexpr(PIPE&8) {
        uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
        @@SWAP@@
      } else {
#pragma unroll
        for(int h=0;h<TM/64;h++) {
          uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+h*8192+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
          @@CALL@@
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(((PIPE>>8)&7)?((PIPE>>8)&7):1):"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    int done=i-((PIPE&1)?(((PIPE>>8)&7)?((PIPE>>8)&7):1):0);
    if(done>=0 && done+ST<nkb) {
      if constexpr(PIPE&2) {if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");}
      else if(tid==0)load(done+ST);
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  if constexpr(PROFILE) stream_end=q_time();
  auto emit=[&](int v,float4 z) {
    int t=v%128, j=(v/128)%(NR/8), h=(v/128)/(NR/8);
    int rr=h*64+(t/32)*16+(t%32)/4, cc=j*8+(t%4)*2;
    float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      int tr,wc;
      if constexpr(PIPE&8) {tr=tok+(v/128)*8+(t%4)*2+(c&1);wc=(t/32)*16+(t%32)/4+(c/2)*8;}
      else {tr=tok+rr+(c/2)*8;wc=cc+(c&1);}
      if(tr<m && wc<rows)out[tr*2304+row+wc]=__float2bfloat16_rn(vv[c]);
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/8;j++)emit((h*(NR/8)+j)*128+tid,make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]));
  } else if constexpr(RED>=4) {
    static_assert(NR==64 && (PIPE&8));
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
    for(int j=0;j<TM/8;j++) {
      int dst=j%S,local=(j/S)*128+tid,slot=rank-(rank>dst);
      if(dst!=rank) q_push(q_map(base+RECV+(slot*OWN+local)*16,dst),
        make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),q_map(rb,dst));
    }
    q_wait(rb,0);
#pragma unroll
    for(int j=0;j<TM/8;j++) if(j%S==rank) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) {
        float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):
          *(float4*)(sm+RECV+((r-(r>rank))*OWN+(j/S)*128+tid)*16);
        sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
      }
      if constexpr(RED==4) emit(j*128+tid,sum);
      else {
        a[4*j]=sum.x;a[4*j+1]=sum.y;a[4*j+2]=sum.z;a[4*j+3]=sum.w;
      }
    }
    if constexpr(RED==5) {
      asm volatile("bar.sync 1,128;":::"memory");
#pragma unroll
      for(int j=0;j<TM/8;j++) if(j%S==rank) {
        __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]),hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
        int rr=(tid/32)*16+((tid%16)/8)*8,cc=8*j+tid%8;
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
          "r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
      }
      asm volatile("bar.sync 1,128;":::"memory");
      for(int q=tid;q<(own/128)*64;q+=128) {
        int token=(rank+(q/64)*S)*8+(q/8)%8,rr=(q%8)*8;
        if(tok+token<m) *(uint4*)(out+(tok+token)*2304+row+rr)=*(uint4*)((__nv_bfloat16*)sm+token*72+rr);
      }
    }
  } else {
    if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/8;j++) {
        int v=(h*(NR/8)+j)*128+tid,dst=v/OWN,local=v%OWN;
        float4 z=make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]);
        uint32_t p=base+RECV+(rank*OWN+local)*16;
        if(dst==rank)*(float4*)(sm+RECV+(rank*OWN+local)*16)=z;
        else q_push(q_map(p,dst),z,q_map(rb,dst));
      }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;":::"memory");else __syncthreads();
    q_wait(rb,0);
    for(int t=tid;t<own;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) {
        float4 z=*(float4*)(sm+RECV+(r*OWN+t)*16);
        sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
      }
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED==1 || RED==3) q_sync();
  }
  if constexpr(PROFILE) if(lane==0) {
    unsigned smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));
    int idx=((blockIdx.y*gridDim.x+blockIdx.x)*4+tid/32)*4;
    stamps[idx]=smid;stamps[idx+1]=begin;stamps[idx+2]=stream_end;stamps[idx+3]=q_time();
  }
}
using QEncode=decltype(&cuTensorMapEncodeTiled);
int q_tensor_map(CUtensorMap* tm,int64_t p,int inner,int rows,int box,bool map3) {
  static QEncode encode=nullptr;
  if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return -100;}
  if(map3) {
    uint64_t dims[3]={64,(uint64_t)inner/64,(uint64_t)rows},stride[2]={128,(uint64_t)inner*2};
    uint32_t box3[3]={64,1,(uint32_t)box},es[3]={1,1,1};
    return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)p,dims,stride,box3,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  }
  uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
int qb_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  constexpr int LR=(2304+G-1)/G,NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int KT=(PIPE&32)?2:1;
  constexpr int bytes=ST*KT*(NR+TM)*128+ST*16+16+(S>1 && RED!=3?(RED>=4?S-1:S)*OWN*16:0);
  auto fn=qb_kernel<NR,G,TM,S,ST,PIPE,RED,PROFILE>;
  static bool ready=false;
  if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return -(int)e;ready=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,(m+TM-1)/TM);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={S,1,1};if(S>1){cfg.attrs=&attr;cfg.numAttrs=1;}
  if(query==1){int v=0;cudaError_t e=S>1?cudaOccupancyMaxActiveClusters(&v,fn,&cfg):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,fn,cfg.blockDim.x,bytes);return e==cudaSuccess?v:-(int)e;}
  CUtensorMap tw,tx;int e=q_tensor_map(&tw,w,KT==2?64:8192,KT==2?G*128*NR:G*LR,KT==2?KT*NR:LR,PIPE&2048);if(e)return e;e=q_tensor_map(&tx,x,8192,m,TM,PIPE&2048);if(e)return e;
  return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(__nv_bfloat16*)out,m,(unsigned long long*)stats));
}
int qb_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  switch(id){@@CASES@@ default:return -99;}
}
'''

def nf_tt_v14_qkv_build_qkv(configs, profile=False):
    ns = sorted({c[0] for c in configs} | {c[2] for c in configs if c[5] & 8})
    source = nf_tt_v14_qkv_QKVBIG_CUDA.replace('@@MMA@@', '\n'.join((nf_tt_v14_qkv_qbig_mma(n) for n in ns)))
    source = source.replace('@@CALL@@', ' '.join((f'if constexpr(NR=={n})q_mma_{n}(a+h*(NR/2),dx,dw);' for n in ns)))
    source = source.replace('@@SWAP@@', ' '.join((f'if constexpr(TM=={n})q_mma_{n}(a,dw,dx);' for n in ns)))
    source = source.replace('@@CASES@@', '\n'.join((f"case {i}: return qb_launch_t<{','.join(map(str, c))},{str(profile).lower()}>(w,x,out,m,stream,query,stats);" for (i, c) in enumerate(configs))))
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    namespace = 'qb_' + digest
    begin = source.index('#define QD')
    args = 'int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats'
    source = source[:begin] + f'namespace {namespace} {{\n' + source[begin:] + f'\n}}\nint qb_launch({args}) {{return {namespace}::qb_launch(id,w,x,out,m,stream,query,stats);}}'
    cpp = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint qb_launch(int,int64_t,int64_t,int64_t,int,int64_t,int,int64_t);'
    return load_inline('qbig_' + hashlib.sha256(source.encode()).hexdigest()[:16], cpp, cuda_sources=source, functions=['qb_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'])

def nf_tt_v14_qkv_qbig_pack(w, groups, kt=1):
    rows = (2304 + groups - 1) // groups
    if kt == 2:
        return w.view(groups, rows, 128, 64).permute(0, 2, 1, 3).contiguous().reshape(-1, 64)
    if 2304 % groups == 0:
        return w.contiguous()
    out = torch.zeros((groups, rows, 8192), dtype=torch.bfloat16, device=w.device)
    for g in range(groups):
        (lo, hi) = (g * 2304 // groups, (g + 1) * 2304 // groups)
        out[g, :hi - lo].copy_(w[lo:hi])
    return out.reshape(-1, 8192)

def nf_tt_v14_qkv_prepare_qbig_candidates(weights, configs, profile=False):
    w = weights['qkv_gate']
    return {'ext': nf_tt_v14_qkv_build_qkv(configs, profile), 'configs': list(configs), 'packed': {(g, kt): nf_tt_v14_qkv_qbig_pack(w, g, kt) for (g, kt) in {(c[1], 2 if c[5] & 32 else 1) for c in configs}}, 'device': w.device}

def nf_tt_v14_qkv_run_qbig_candidate(x, st, index, stats=None, query=0):
    out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
    cfg = st['configs'][index]
    rc = st['ext'].qb_launch(index, st['packed'][cfg[1], 2 if cfg[5] & 32 else 1].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, query, stats.data_ptr() if stats is not None else 0)
    if query:
        return rc
    if rc:
        raise RuntimeError(f'qkv launch {cfg} failed: {rc}')
    return out
nf_tt_v14_qkv_EXPERIMENT_CONFIGS = [(64, 36, 128, 3, 8, 539, 5), (64, 36, 128, 3, 8, 6683, 5), (64, 36, 256, 3, 4, 219, 5)]
nf_tt_v14_qkv_ENABLED_ROUTES = {128: 0}

def nf_tt_v14_qkv_prepare_qkvbig(weights: dict) -> dict:
    w = weights.get('qkv_gate')
    if w is None or w.shape != (2304, 8192) or w.dtype != torch.bfloat16 or (not w.is_cuda):
        return {'routes': {}}
    if torch.cuda.get_device_capability(w.device) != (9, 0) or 'H200' not in torch.cuda.get_device_name(w.device):
        return {'routes': {}}
    if not nf_tt_v14_qkv_ENABLED_ROUTES:
        return {'routes': {}}
    state = nf_tt_v14_qkv_prepare_qbig_candidates(weights, nf_tt_v14_qkv_EXPERIMENT_CONFIGS)
    state['routes'] = dict(nf_tt_v14_qkv_ENABLED_ROUTES)
    for (m, index) in state['routes'].items():
        x = torch.zeros((m, 8192), device=w.device, dtype=torch.bfloat16)
        nf_tt_v14_qkv_run_qbig_candidate(x, state, index)
    torch.cuda.synchronize(w.device)
    return state

def nf_tt_v14_qkv_run_qkvbig(x: torch.Tensor, layer: str, n: int, st: dict) -> torch.Tensor | None:
    if layer != 'qkv_gate' or n != 2304 or x.ndim != 2 or (x.shape[1] != 8192):
        return None
    index = st.get('routes', {}).get(x.shape[0])
    if index is None or not x.is_cuda or x.dtype != torch.bfloat16 or (not x.is_contiguous()):
        return None
    if x.device != st['device'] or x.data_ptr() % 16:
        return None
    return nf_tt_v14_qkv_run_qbig_candidate(x, st, index)
nf_dd_decodediet_CPS32_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
nf_dd_decodediet_CPS32_TABLE_MT = {('qkv_gate', 4): ((1, 4, 1, 1, 4, 0, 256, 0, 2304, 8192, 1, 4, 8, 4, 7, 1), (1, 4, 8, 4)), ('o', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 1024, 1, 4, 4, 1, 8, 1), (1, 4, 4, 1)), ('pooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 7, 1), (1, 8, 16, 1)), ('unpooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 4096, 1, 4, 16, 1, 8, 1), (1, 4, 16, 1)), ('o', 2): ((1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), (2, 4, 4, 1))}

def nf_dd_decodediet_dd_cap2_b_cps32_mt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0
nf_dd_decodediet_CPSSM_CUDA_TEMPLATE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define CPSSD __device__ __forceinline__

CPSSD int4 dd_cap2_b_cpssm_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

CPSSD uint4 dd_cap2_b_cpssm_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

CPSSD uint32_t dd_cap2_b_cpssm_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

CPSSD uint32_t dd_cap2_b_cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

CPSSD void dd_cap2_b_cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
CPSSD void dd_cap2_b_cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x5140u);
  a[1] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x7362u);
  a[2] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x5140u);
  a[3] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x7362u);
}

__device__ __noinline__ void dd_cap2_b_cpssm_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
CPSSD void dd_cap2_b_cpssm_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) dd_cap2_b_cpssm_never(p);
}

CPSSD uint32_t dd_cap2_b_cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

CPSSD uint32_t dd_cap2_b_cpssm_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

CPSSD uint32_t dd_cap2_b_cpssm_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

CPSSD void dd_cap2_b_cpssm_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

CPSSD void dd_cap2_b_cpssm_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

CPSSD void dd_cap2_b_cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

CPSSD void dd_cap2_b_cpssm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

CPSSD bool dd_cap2_b_cpssm_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

CPSSD uint64_t dd_cap2_b_cpssm_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
CPSSD void dd_cap2_b_cpssm_wait_bar(uint32_t bar) {
  if (dd_cap2_b_cpssm_mbar_try(bar)) return;
#ifdef NF_WATCHDOG   // lab: 20 ms timeout + trap (release: plain spin)
  const uint64_t t0 = dd_cap2_b_cpssm_gtime();
  while (!dd_cap2_b_cpssm_mbar_try(bar))
    if (dd_cap2_b_cpssm_gtime() - t0 > 20000000ull) __trap();
#else
  while (!dd_cap2_b_cpssm_mbar_try(bar)) {}
#endif
}

CPSSD void dd_cap2_b_cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

CPSSD float4 dd_cap2_b_cpssm_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

CPSSD void dd_cap2_b_cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
CPSSD void dd_cap2_b_cpssm_store(float* p, float v) { *p = v; }

template <int FMT> struct CpsSmFmt;
template <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
CPSSD void dd_cap2_b_cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < CpsSmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < CpsSmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      dd_cap2_b_cpssm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      dd_cap2_b_cpssm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      dd_cap2_b_cpssm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      dd_cap2_b_cpssm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
CPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = dd_cap2_b_cpssm_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        dd_cap2_b_cpssm_mbar_init(bar, 1);
        dd_cap2_b_cpssm_mbar_expect(bar, parts * RT * TV * 128u);
        dd_cap2_b_cpssm_fence_init();
      }
      dd_cap2_b_cpssm_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4* rawring = reinterpret_cast<int4*>(smem);
    auto stage_weights = [&](int slot, int si) {
      if constexpr (CP > 0) {
        if (si < KU) {
#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t dst=dd_cap2_b_cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);
          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    dd_cap2_b_cpssm_order_point(m, outp);

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
        } else {
          if constexpr (CP > 0) {
            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
            for (int j=0; j<RT; ++j)
#pragma unroll
              for (int l=0; l<NL; ++l) {
                const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
                int4& v=w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
              }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if constexpr (CP > 0) stage_weights(si%CP,si+CP);
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  dd_cap2_b_cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) dd_cap2_b_cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          dd_cap2_b_cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) dd_cap2_b_cpssm_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + rawbytes);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) dd_cap2_b_cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2) {
            dd_cap2_b_cpssm_cl_wait();
            if (t < TV) {
              const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            dd_cap2_b_cpssm_cl_wait();
            const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
            dd_cap2_b_cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int dd_cap2_b_cpssm_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = dd_cap2_b_cpssm_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
    lc.numAttrs = 2;
  }
  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
  if (query == 4) return (int)sm;
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
'''
nf_dd_decodediet_CPSSM_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'
nf_dd_decodediet_CPSSM_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
nf_dd_decodediet_CPSSM_ESC_CAP = 32

def nf_dd_decodediet_dd_cap2_b_cpssm_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    (n, k) = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def nf_dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v):
    (r, c) = v.shape[:2]
    words = nf_dd_decodediet_cpstage___to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def nf_dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    (r, c) = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = nf_dd_decodediet_cpstage___to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    (er, ec, el, ev) = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def nf_dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc):
    """Inverse of dd_cap2_b_cpssm_c12_bytes, used to prove the packing is exact."""
    (r, c) = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    (er, ec, el, ev, xor7) = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def nf_dd_decodediet_dd_cap2_b_cpssm_table(base):
    return base * 16843009

def nf_dd_decodediet_dd_cap2_b_cpssm_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.clamp(-nf_BF16_MAX, nf_BF16_MAX).to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [nf_dd_decodediet_dd_cap2_b_cpssm_units(hi), nf_dd_decodediet_dd_cap2_b_cpssm_units(lo)]
    else:
        mats = [nf_dd_decodediet_dd_cap2_b_cpssm_units(w)]
    if fmt in (0, 2):
        data = torch.cat([nf_dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    (parts, tabs, escs) = ([], [], [])
    for (h, v) in enumerate(mats):
        (data, base, esc) = nf_dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v)
        if not torch.equal(nf_dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(nf_dd_decodediet_dd_cap2_b_cpssm_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def nf_dd_decodediet_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def nf_dd_decodediet_dd_cap2_b_cpssm_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    (R, C, B) = data.shape
    geo = nf_dd_decodediet_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    (gx, nw, G) = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    (cta, warp) = (gw // nw, gw % nw)
    (by, bx) = (cta // gx, cta % gx)
    (wri, wki) = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, nf_dd_decodediet_CPSSM_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        (er, ec, el, ev, x7, half) = pk['esc']
        (bx_e, rem) = (er // (wr * rt), er % (wr * rt))
        (wr_e, j_e) = (rem // rt, rem % rt)
        (by_e, rem2) = (ec // (wk * ku), ec % (wk * ku))
        (wk_e, s_e) = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > nf_dd_decodediet_CPSSM_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        (g_s, seq_s) = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = nf_dd_decodediet_cpstage___to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def nf_dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    (wr, wk, ku, s) = cfg
    (m, k) = x.shape
    return ext.dd_cap2_b_cpssm_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)
nf_dd_decodediet_CPSSM_TABLE_M = {('router', 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8))}
nf_dd_decodediet_CPSSM_TABLE_MT = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)), ('qkv_gate', 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)), ('o', 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('o', 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('unpooler', 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)), ('router', 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8))}
nf_dd_decodediet_CPSSM_TABLE_MT['pooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))
nf_dd_decodediet_CPSSM_TABLE_MT['pooler', 4] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))
nf_dd_decodediet_CPSSM_TABLE_MT['qkv_gate', 2] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))
nf_dd_decodediet_CPSSM_TABLE_MT['unpooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))

def nf_dd_decodediet_dd_cap2_b_cpssm_rows(layer, m, n_full):
    return 1024 if layer == 'unpooler' and m <= 8 else n_full

def nf_dd_decodediet_dd_cap2_b_cpssm_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def nf_dd_decodediet_dd_cap2_b_cpssm_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    (n, k) = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if nf_dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def nf_dd_decodediet_dd_cap2_b_cpssm_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    (n, k) = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if nf_dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True

def nf_dd_decodediet_dd_cap2_b_cpssm_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.clamp(-nf_BF16_MAX, nf_BF16_MAX).to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def nf_dd_decodediet_dd_cap2_b_cpssm_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = nf_dd_decodediet_dd_cap2_b_cpssm_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = nf_dd_decodediet_dd_cap2_b_cpssm_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = nf_dd_decodediet_dd_cap2_b_cpssm_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = nf_dd_decodediet_dd_cap2_b_cpssm_verify_onehot(ext, inst_id[inst], sp, nf_dd_decodediet_dd_cap2_b_cpssm_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and nf_dd_decodediet_dd_cap2_b_cpssm_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)

def nf_dd_decodediet_cpstage___to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def nf_dd_decodediet_cpstage___to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
nf_dd_decodediet_CPS_LAYERS = ('qkv_gate', 'pooler', 'unpooler')

def nf_dd_decodediet_cps_build(family, instances, depth):
    is32 = False
    prefix = 'dd_cap2_b_cpssm_'
    template = nf_dd_decodediet_CPSSM_CUDA_TEMPLATE
    cpp = nf_dd_decodediet_CPSSM_CPP
    cases = []
    for (i, inst) in enumerate(instances):
        full = inst if len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, depth)))
        cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    source = template.replace('@@CASES@@', '\n'.join(cases))
    name = 'cps_' + family + '_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name, cpp, cuda_sources=source, functions=[prefix + 'launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def nf_dd_decodediet_prepare_cps(weights, depth=None, layers=nf_dd_decodediet_CPS_LAYERS, buckets=(2, 4), include_policy=False):
    if depth is None:
        st = {'plans': {}, 'depth': 'selected', 'policy': 0}
        selected_layers = tuple((layer for layer in layers if layer in ('pooler', 'unpooler')))
        for (bucket, selected_depth) in ((2, 2), (4, 1)):
            if bucket in buckets and selected_layers:
                part = nf_dd_decodediet_prepare_cps(weights, selected_depth, selected_layers, (bucket,))
                st['plans'].update(part['plans'])
        return st
    if depth not in (0, 1, 2, 3):
        raise ValueError('ring depth must be 0, 1, 2 or 3')
    st = {'plans': {}, 'depth': depth, 'policy': 0}
    for family in ('sm',):
        table = nf_dd_decodediet_CPSSM_TABLE_MT
        entries = []
        for ((layer, bucket), (inst, cfg)) in table.items():
            is_policy = include_policy and family == 'sm' and (layer in nf_dd_decodediet_CPS_LAYERS) and (bucket == 1) and (inst[4] in (2, 3))
            if layer not in weights or (not is_policy and (layer not in layers or bucket not in buckets)):
                continue
            if not is_policy and family == 'sm' and ((layer, bucket) in nf_dd_decodediet_CPS32_TABLE_MT):
                continue
            if len(inst) == 7:
                rows = 1024 if layer == 'unpooler' and bucket == 1 else weights[layer].shape[0]
                inst = inst + (0, rows, nf_dd_decodediet_CPSSM_LAYER_K[layer], *cfg)
            entries.append(((layer, 'mt', bucket), (inst, cfg)))
        if include_policy and family == 'sm':
            for ((layer, m), (inst, cfg)) in nf_dd_decodediet_CPSSM_TABLE_M.items():
                if layer not in nf_dd_decodediet_CPS_LAYERS or layer not in weights or inst[4] not in (2, 3):
                    continue
                rows = 1024 if layer == 'unpooler' and m <= 8 else weights[layer].shape[0]
                if len(inst) == 7:
                    inst = inst + (m, rows, nf_dd_decodediet_CPSSM_LAYER_K[layer], *cfg)
                entries.append(((layer, 'm', m), (inst, cfg)))
        if not entries:
            continue
        twin = nf_dd_decodediet_dd_cap2_b_cpssm_bf16_twin
        instances = list(dict.fromkeys((inst for (_, (inst, _)) in entries for inst in (inst, twin(inst)) if inst is not None)))
        ext = nf_dd_decodediet_cps_build(family, instances, depth)
        ids = {inst: i for (i, inst) in enumerate(instances)}
        plan_fn = nf_dd_decodediet_dd_cap2_b_cpssm_plan
        (packs, streams) = ({}, {})
        for (key, (inst, cfg)) in entries:
            sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, inst, cfg)
            chosen = inst
            if sp is None and twin(inst) is not None:
                chosen = twin(inst)
                sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, chosen, cfg)
            if sp is not None:
                st['plans'][key] = dict(sp, ext=ext, family=family, inst=chosen, depth=depth)
    return st

def nf_dd_decodediet_cps_launch(sp, x, out, n, policy=0, query=0):
    fn = nf_dd_decodediet_dd_cap2_b_cpssm_launch_raw
    return fn(sp['ext'], sp['inst_id'], sp, x, out, n, sp['cfg'], query + policy * 100)

def nf_dd_decodediet_run_cps(x, layer, n, st):
    if x.ndim != 2 or not 1 <= x.shape[0] <= 32:
        return None
    m = x.shape[0]
    sp = st['plans'].get((layer, 'm', m)) or st['plans'].get((layer, 'mt', nf_dd_decodediet_dd_cap2_b_cps32_mt(m)))
    if sp is None or n != sp['rows'] or x.dtype != torch.bfloat16 or (x.shape[1] != nf_dd_decodediet_CPS32_LAYER_K[layer]) or (not x.is_cuda):
        return None
    if not x.is_contiguous() or x.data_ptr() % 16 or x.device != sp['wp'].device:
        return None
    out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
    rc = nf_dd_decodediet_cps_launch(sp, x, out, n, st.get('policy', 0))
    if rc:
        raise RuntimeError(f'cpstage launch failed: {rc}')
    return out

def nf_dd_decodediet_tt_mw_mma(n):
    nr = n // 2
    regs = ','.join((f'%{i}' for i in range(nr)))
    outs = ','.join((f'"+f"(d[{i}])' for i in range(nr)))
    inputs = ','.join([f'"r"(a[{i}])' for i in range(16)] + [f'"l"(b+{2 * i})' for i in range(4)])
    ops = ['wgmma.fence.sync.aligned;']
    for kk in range(4):
        ar = ','.join((f'%{nr + 4 * kk + i}' for i in range(4)))
        ops.append(f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{ar}}}, %{nr + 16 + kk}, 1, 1, 1, 0;')
    ops.append('wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;')
    return f'D void mma{n}(float* d,uint32_t* a,uint64_t b) {{asm volatile("' + ' '.join(ops) + f'" : {outs} : {inputs} : "memory");}}'
nf_dd_decodediet_tt_mw_CUDA_PREFIX = '// dd_cap2_b_\n' + r'''

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define D __device__ __forceinline__
D uint32_t addr(void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
D void waitbar(uint32_t b,int p) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(p) : "memory");
}
D void arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
D void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
D uint64_t desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
D void tma(uint32_t d,const void* map,int k,int row,uint32_t b,uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(k),"r"(row),"r"(b),"l"(pol) : "memory");
}
D uint4 ldw(const uint4* p,uint64_t policy) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p),"l"(policy));
  return v;
}
D uint32_t prmt(uint32_t a,uint32_t b,uint32_t s) {
  uint32_t d;asm("prmt.b32 %0,%1,%2,%3;":"=r"(d):"r"(a),"r"(b),"r"(s));return d;
}
D void dec(uint32_t L0,uint32_t L1,uint32_t C,uint32_t T0,uint32_t T1,uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = prmt(L0, low_high, 0x5140u);
  a[1] = prmt(L0, low_high, 0x7362u);
  a[2] = prmt(L1, high_high, 0x5140u);
  a[3] = prmt(L1, high_high, 0x7362u);
}
D void patch(uint32_t* a,uint32_t e) {
  uint32_t reg=(e>>8)&31u,xr=(e&127u)<<(8+((e>>7)&1u)*16);
  #pragma unroll
  for(int r=0;r<16;r++) if(reg==r)a[r]^=xr;
}

'''
nf_dd_decodediet_tt_mw_CUDA_CORE = r'''

template<int BN,int R,int WK,int PF,int Q,bool C12,int CAP>
__global__ __launch_bounds__(128*WK,CAP) void m32w_gemm(
    const __grid_constant__ CUtensorMap tx,const uint4* __restrict__ w,
    const uint32_t* __restrict__ esc,__nv_bfloat16* out,int m,int n,int k,int split,uint32_t t0,uint32_t t1) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int RW=R/16,NT=128*WK,RP=R+4,SB=BN*128,WS=(Q*(SB+8)+1023)/1024*1024,NL=C12?3:4;
  int tid=threadIdx.x,wg=tid/128,warp=tid%128/32,lane=tid%32;
  uint32_t base0=addr(sm),base=base0+wg*WS,full=base+Q*SB;
  int rank=blockIdx.x%split,nt=blockIdx.x/split,mt=blockIdx.y;
  int kb0=(k/64)*(rank*WK+wg)/(split*WK),nkb=(k/64)*(rank*WK+wg+1)/(split*WK)-kb0;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0,1.0;":"=l"(px));
  if(tid%128==0) {
    for(int s=0;s<Q;s++)asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  auto loadx=[&](int i) {
    if(tid%128==0 && i<nkb) {
      int s=i%Q;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
      tma(base+s*SB,&tx,(kb0+i)*64,mt*BN,full+s*8,px);
    }
  };
  #pragma unroll
  for(int s=0;s<Q;s++)loadx(s);
  uint32_t e0=0xffffffffu,e1=0xffffffffu,nxt=0xffffffffu;int ep=0;
  if(C12 && warp<RW) {
    const uint32_t* el=esc+((nt*split*WK+rank*WK+wg)*RW+warp)*64;
    e0=el[lane];e1=el[lane+32];nxt=__shfl_sync(0xffffffffu,e0,0);
  }
  uint4 raw[PF][NL]={};
  auto load=[&](int slot,int i) {
    if(i<nkb && warp<RW) {
      const uint4* src=w+((long)(nt*(k/64)+kb0+i)*RW+warp)*NL*32+lane;
      #pragma unroll
      for(int l=0;l<NL;l++)raw[slot][l]=ldw(src+l*32,pw);
    }
  };
  #pragma unroll
  for(int p=0;p<PF;p++)load(p,p);
  float acc[BN/2];
  #pragma unroll
  for(int j=0;j<BN/2;j++)asm volatile("mov.b32 %0,0;":"=f"(acc[j]));
  #pragma unroll 1
  for(int ib=0;ib<nkb;ib+=PF) {
    #pragma unroll
    for(int p=0;p<PF;p++) {
      int i=ib+p;if(i>=nkb)break;
      uint32_t a[16];
      if constexpr(C12) {
        dec(raw[p][0].x,raw[p][0].y,raw[p][2].x,t0,t1,a);
        dec(raw[p][0].z,raw[p][0].w,raw[p][2].y,t0,t1,a+4);
        dec(raw[p][1].x,raw[p][1].y,raw[p][2].z,t0,t1,a+8);
        dec(raw[p][1].z,raw[p][1].w,raw[p][2].w,t0,t1,a+12);
      } else {
        #pragma unroll
        for(int l=0;l<4;l++) {
          a[4*l]=raw[p][l].x;a[4*l+1]=raw[p][l].y;a[4*l+2]=raw[p][l].z;a[4*l+3]=raw[p][l].w;
        }
      }
      load(p,i+PF);
      if constexpr(C12) {
        while((nxt>>18)==uint32_t(i)) {
          if(lane==int((nxt>>13)&31u))patch(a,nxt);
          ++ep;
          uint32_t ev=ep<32?e0:e1;
          nxt=__shfl_sync(0xffffffffu,ev,ep&31);
          if(ep>=64)nxt=0xffffffffu;
        }
      }
      int s=i%Q;
      waitbar(full+s*8,(i/Q)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++)asm volatile("":"+f"(acc[j])::"memory");
      if constexpr(BN==16)mma16(acc,a,desc(base+s*SB));
      if constexpr(BN==32)mma32(acc,a,desc(base+s*SB));
      if constexpr(BN==64)mma64(acc,a,desc(base+s*SB));
      #pragma unroll
      for(int j=0;j<BN/2;j++)asm volatile("":"+f"(acc[j])::"memory");
      loadx(i+Q);
    }
  }
  __syncthreads();
  if(tid%128==0) {
    for(int s=0;s<Q;s++)asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(full+s*8) : "memory");
  }
  __syncthreads();
  int row=warp*16+lane/4,col=2*(lane%4);
  #pragma unroll
  for(int j=0;j<BN/8;j++) {
    #pragma unroll
    for(int h=0;h<2;h++) {
      if(warp>=RW)continue;
      ((float*)sm)[(wg*BN+col+8*j)*RP+row+8*h]=acc[4*j+2*h];
      ((float*)sm)[(wg*BN+col+8*j+1)*RP+row+8*h]=acc[4*j+2*h+1];
    }
  }
  __syncthreads();
  if(split>1)cluster_sync();
  for(int q=tid+rank*NT;q<BN*(R/4);q+=NT*split) {
    int token=q/(R/4),row=(q%(R/4))*4;
    if(mt*BN+token>=m)continue;
    float4 sum=make_float4(0,0,0,0);
    for(int pp=0;pp<split*WK;pp++) {
      int s=pp/WK;
      uint32_t remote=base0+((pp%WK*BN+token)*RP+row)*4;
      if(split>1)asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(remote):"r"(remote),"r"(s));
      float4 v;
      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(remote):"memory");
      sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
    }
    __nv_bfloat162 lo=__floats2bfloat162_rn(sum.x,sum.y),hi=__floats2bfloat162_rn(sum.z,sum.w);
    *(uint2*)(out+(long)(mt*BN+token)*n+nt*R+row)=make_uint2(*(uint32_t*)&lo,*(uint32_t*)&hi);
  }
  __syncthreads();
  if(split>1)cluster_sync();
}

'''
nf_dd_decodediet_tt_mw_CUDA_MAP = r'''
using EncodeFn=decltype(&cuTensorMapEncodeTiled);
int map(CUtensorMap* tm,const void* ptr,int rows,int k,int box) {
  static EncodeFn encode=nullptr;
  if(!encode) {cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);}
  uint64_t dims[]={uint64_t(k),uint64_t(rows)},stride[]={uint64_t(k)*2};uint32_t b[]={64,uint32_t(box)},es[]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

'''
nf_dd_decodediet_tt_mw_CUDA_HOST = r'''
template<int BN,int R,int WK,int PF,int Q,bool C12,int CAP>
int launch_t(const void* x,const void* w,const void* e,void* out,int m,int n,int k,int split,uint64_t tab,cudaStream_t st) {
  CUtensorMap tx;int rc=map(&tx,x,m,k,BN);if(rc)return rc;
  constexpr int a=WK*((Q*(BN*128+8)+1023)/1024*1024),b=WK*BN*(R+4)*4,smem=a>b?a:b;
  auto kern=m32w_gemm<BN,R,WK,PF,Q,C12,CAP>;
  static bool ready=false;
  if(!ready) {
    rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));if(rc)return rc;
    rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1));if(rc)return rc;
    ready=true;
  }
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((n/R)*split,(m+BN-1)/BN);cfg.blockDim=dim3(128*WK);cfg.dynamicSmemBytes=smem;cfg.stream=st;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={unsigned(split),1,1};
  if(split>1){cfg.attrs=&attr;cfg.numAttrs=1;}
  return int(cudaLaunchKernelEx(&cfg,kern,tx,(const uint4*)w,(const uint32_t*)e,(__nv_bfloat16*)out,m,n,k,split,uint32_t(tab),uint32_t(tab>>32)));
}
int launch(int id,uint64_t x,uint64_t w,uint64_t e,uint64_t out,int m,int n,int k,int split,uint64_t tab,uint64_t st) {
  switch(id) {DISPATCH}
  return -1;
}
int info(int id){cudaFuncAttributes fa={};switch(id){INFO}return fa.numRegs*10000+fa.localSizeBytes;}
'''
nf_dd_decodediet_tt_mw_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint launch(int,uint64_t,uint64_t,uint64_t,uint64_t,int,int,int,int,uint64_t,uint64_t);\nint info(int);\n'

def nf_dd_decodediet_tt_mw_cuda_source(instances):
    cases = []
    attrs = []
    for (i, inst) in enumerate(instances):
        (bn, r, wk, pf, q, c, cap) = inst
        params = f'{bn},{r},{wk},{pf},{q},{str(c).lower()},{cap}'
        cases.append(f'case {i}: return launch_t<{params}>((void*)x,(void*)w,(void*)e,(void*)out,m,n,k,split,tab,(cudaStream_t)st);')
        attrs.append(f'case {i}:cudaFuncGetAttributes(&fa,m32w_gemm<{params}>);break;')
    return nf_dd_decodediet_tt_mw_CUDA_PREFIX + '\n'.join((nf_dd_decodediet_tt_mw_mma(n) for n in (16, 32, 64))) + nf_dd_decodediet_tt_mw_CUDA_CORE + nf_dd_decodediet_tt_mw_CUDA_MAP + nf_dd_decodediet_tt_mw_CUDA_HOST.replace('DISPATCH', '\n'.join(cases)).replace('INFO', '\n'.join(attrs))

def nf_dd_decodediet_tt_mw_build(instances):
    src = nf_dd_decodediet_tt_mw_cuda_source(instances)
    name = 'dd_cap2_b_m32w_' + hashlib.sha256(src.encode()).hexdigest()[:12]
    return load_inline(name, nf_dd_decodediet_tt_mw_CPP, cuda_sources=src, functions=['launch', 'info'], no_implicit_headers=True, with_pytorch_error_handling=False, extra_cuda_cflags=['-O3', '-std=c++20', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'])

def nf_dd_decodediet_tt_mw__to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def nf_dd_decodediet_tt_mw__to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def nf_dd_decodediet_tt_mw_sm_bf16_bytes(v):
    (r, c) = v.shape[:2]
    words = nf_dd_decodediet_tt_mw__to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def nf_dd_decodediet_tt_mw_sm_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    (r, c) = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = nf_dd_decodediet_tt_mw__to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    (er, ec, el, ev) = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def nf_dd_decodediet_tt_mw_sm_c12_unpack(data, base, esc):
    """Inverse of dd_cap2_b_sm_c12_bytes, used to prove the packing is exact."""
    (r, c) = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    (er, ec, el, ev, xor7) = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def nf_dd_decodediet_tt_mw_sm_table(base):
    return base * 16843009

def nf_dd_decodediet_tt_mw_pack_weight(w, r, wk, split, compressed=True):
    (n, k) = w.shape
    total = wk * split
    rw = r // 16
    if w.dtype != torch.bfloat16 or r not in (32, 64) or n % r or k % 64 or (k // 64 < total):
        return None
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(n // 16, k // 64, 32, 32)
    esc = torch.full((n // r * total * rw, 64), -1, dtype=torch.int32, device=w.device)
    (table, max_esc, escapes) = (0, 0, 0)
    if compressed:
        (data, b, entries) = nf_dd_decodediet_tt_mw_sm_c12_bytes(v)
        if not torch.equal(nf_dd_decodediet_tt_mw_sm_c12_unpack(data, b, entries), v):
            return None
        table = nf_dd_decodediet_tt_mw_sm_table(b) & 18446744073709551615
        (er, ec, el, ev, xor7) = entries
        escapes = er.numel()
        if escapes:
            boundaries = torch.tensor([k // 64 * s // total for s in range(1, total)], device=w.device)
            rank = torch.bucketize(ec, boundaries, right=True)
            seq = ec - k // 64 * rank // total
            group = (er // rw * total + rank) * rw + er % rw
            max_esc = int(torch.bincount(group, minlength=esc.shape[0]).max())
            if max_esc > 64 or int(seq.max()) >= (1 << 14) - 1:
                return None
            order = torch.argsort(group * (1 << 14) + seq)
            gs = group[order]
            ss = seq[order]
            pos = torch.arange(len(gs), device=w.device) - torch.searchsorted(gs, gs)
            entry = ss.long() << 18 | el[order].long() << 13 | (ev[order] // 2).long() << 8 | (ev[order] % 2).long() << 7 | xor7[order].long()
            esc[gs, pos] = nf_dd_decodediet_tt_mw__to_i32(entry)
    else:
        data = nf_dd_decodediet_tt_mw_sm_bf16_bytes(v)
    payload = data.view(n // r, rw, k // 64, -1).permute(0, 2, 1, 3).contiguous().view(-1)
    return dict(w=payload, esc=esc, table=table, r=r, wk=wk, split=split, compressed=compressed, n=n, k=k, escapes=escapes, max_esc=max_esc, pack_exact=True)

def nf_dd_decodediet_tt_mw_launch_raw(ext, idx, pk, x, out):
    return ext.launch(idx, x.data_ptr(), pk['w'].data_ptr(), pk['esc'].data_ptr(), out.data_ptr(), x.shape[0], pk['n'], pk['k'], pk['split'], pk['table'], torch.cuda.current_stream().cuda_stream)

def nf_dd_decodediet_tt_mw_verify_onehot(ext, idx, pk, w, m=32):
    (n, k) = w.shape
    eye = torch.eye(k, device=w.device, dtype=torch.bfloat16)
    out = torch.empty((k, n), device=w.device, dtype=torch.bfloat16)
    for start in range(0, k, m):
        if nf_dd_decodediet_tt_mw_launch_raw(ext, idx, pk, eye[start:start + m], out[start:start + m]):
            return False
    return bool(torch.equal(out.view(torch.int16), w.T.contiguous().view(torch.int16)))
nf_dd_decodediet_tt_mw_CONFIGS = {(16, 'pooler'): ((16, 64, 1, 2, 2, True, 1), 8), (16, 'unpooler'): ((16, 64, 4, 2, 2, True, 1), 1), (16, 'qkv_gate'): ((16, 64, 1, 2, 2, True, 1), 8), (32, 'pooler'): ((32, 64, 1, 2, 2, True, 1), 8), (32, 'unpooler'): ((32, 64, 4, 2, 2, True, 1), 1), (32, 'qkv_gate'): ((32, 64, 1, 2, 2, True, 1), 8)}

def nf_dd_decodediet_tt_mw_prepare_m32w(weights, configs=None) -> dict:
    configs = nf_dd_decodediet_tt_mw_CONFIGS if configs is None else configs
    device = next(iter(weights.values())).device
    state = {'plans': {}, 'device': device}
    if device.type != 'cuda' or torch.cuda.get_device_capability(device) != (9, 0):
        return state
    instances = []
    for (inst, split) in configs.values():
        for c in (inst[5], False):
            twin = inst[:5] + (c,) + inst[6:]
            if twin not in instances:
                instances.append(twin)
    ext = nf_dd_decodediet_tt_mw_build(instances)
    state['ext'] = ext
    packs = {}
    for ((m, layer), (inst, split)) in configs.items():
        if layer not in weights:
            continue
        w = weights[layer]
        for compressed in (inst[5], False):
            actual = inst[:5] + (compressed,) + inst[6:]
            idx = instances.index(actual)
            if ext.info(idx) % 10000:
                continue
            key = (layer, inst[1], inst[2], split, compressed)
            if key not in packs:
                packs[key] = nf_dd_decodediet_tt_mw_pack_weight(w, inst[1], inst[2], split, compressed)
            pk = packs[key]
            if pk is None or not nf_dd_decodediet_tt_mw_verify_onehot(ext, idx, pk, w, m):
                continue
            if m == 32 and (not nf_dd_decodediet_tt_mw_verify_onehot(ext, idx, pk, w, 33)):
                continue
            state['plans'][m, layer] = (idx, pk)
            break
    return state

def nf_dd_decodediet_tt_mw_run_m32w(x: torch.Tensor, layer: str, n: int, st: dict) -> torch.Tensor | None:
    if x.ndim != 2 or x.dtype != torch.bfloat16 or (not x.is_cuda) or (x.device != st['device']):
        return None
    m = x.shape[0]
    if not 16 <= m <= 33 or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    key = (16 if m <= 16 else 32, layer)
    plan = st['plans'].get(key)
    if plan is None:
        return None
    (idx, pk) = plan
    if n != pk['n'] or x.shape[1] != pk['k']:
        return None
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    rc = nf_dd_decodediet_tt_mw_launch_raw(st['ext'], idx, pk, x, out)
    if rc:
        raise RuntimeError(f'm32w launch failed: {rc}')
    return out
nf_dd_DECODEDIET_ROUTES = (('pooler', 16), ('unpooler', 16))

def nf_dd_prepare_decodediet(weights) -> dict:
    routes = nf_dd_DECODEDIET_ROUTES
    state = {'routes': frozenset(routes)}
    if not routes:
        return state
    if any((m == 16 and layer in ('pooler', 'unpooler') for (layer, m) in routes)):
        layers = tuple((layer for (layer, m) in routes if m == 16 and layer in ('pooler', 'unpooler')))
        state['cps'] = nf_dd_decodediet_prepare_cps(weights, layers=layers, buckets=(2,))
    return state

def nf_dd_run_decodediet(x, layer, n, state) -> torch.Tensor | None:
    m = x.shape[0] if x.ndim == 2 else 0
    if (layer, m) not in state.get('routes', ()):
        return None
    return nf_dd_decodediet_run_cps(x, layer, n, state['cps'])
nf_rw_SOURCES = {128: r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define rwdl_128_RD __device__ __forceinline__
rwdl_128_RD uint32_t rwdl_128_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
rwdl_128_RD void rwdl_128_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
rwdl_128_RD void rwdl_128_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
rwdl_128_RD void rwdl_128_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
rwdl_128_RD void rwdl_128_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
rwdl_128_RD uint32_t rwdl_128_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
rwdl_128_RD void rwdl_128_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
rwdl_128_RD float4 rwdl_128_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
rwdl_128_RD void rwdl_128_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
rwdl_128_RD uint64_t rwdl_128_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
rwdl_128_RD void rwdl_128_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
__device__ __forceinline__ void rwdl_128_mma_64(float* d,uint64_t a,uint64_t b) { asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a),"l"(b)); }

template<int BN,int S,int ST,int SW,int RED,int PIPE>
__global__ __launch_bounds__((PIPE&2)?256:128) void rwdl_128_kernel(const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap tx, float* out, int m) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int WB=NR*128, XB=TM*128, SB=WB*2+XB;
  constexpr int NF=64*BN, NV=NF/4, OWN=NV/S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, rank=blockIdx.x%S;
  const int row=blockIdx.x/S*NR, tok=blockIdx.y*TM;
  const uint32_t base=rwdl_128_smem(sm), bars=base+ST*SB, empty=bars+ST*8, rb=(empty+((PIPE&2)?ST*8:0)+15)&~15u;
  const uint32_t recv=rb+16;
  const int kb=rank*(128/S);
  auto load=[&](int i) {
    const int st=i%ST;
    const uint32_t b=bars+st*8, d=base+st*SB;
    rwdl_128_expect(b,SB);
    rwdl_128_tma(d,&tw,0,((row/NR)*128+kb+i)*NR*2,b);
    rwdl_128_tma(d+2*WB,&tx,(kb+i)*64,tok,b);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) { rwdl_128_init(bars+i*8,1); if constexpr(PIPE&2) rwdl_128_init(empty+i*8,4); }
    asm volatile("fence.proxy.async.shared::cta;" :::"memory");
    if constexpr(PIPE&4) {
    if constexpr(RED>=1) {
      rwdl_128_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rwdl_128_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
#pragma unroll
    for(int i=0;i<ST && i<128/S;i++) load(i);
    if constexpr(!(PIPE&4)) {
    if constexpr(RED>=1) {
      rwdl_128_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rwdl_128_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
  }
  __syncthreads();
  if constexpr(RED>=1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) {
        for(int i=ST;i<128/S;i++) {
          rwdl_128_wait(empty+(i%ST)*8,((i/ST)-1)&1);
          load(i);
        }
      }
      if constexpr(RED>=1) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
      if constexpr(RED!=2) rwdl_128_sync();
      return;
    }
  }
  float acc[BN/2];
#pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(acc[j]));
  int prev=0;
#pragma unroll 1
  for(int i=0;i<128/S;i++) {
    const int st=i%ST;
    rwdl_128_wait(bars+st*8,(i/ST)&1);
    const uint32_t w=base+st*SB, x=w+2*WB;
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" :::"memory");
#pragma unroll
    for(int q=0;q<4;q++) {
      const uint64_t dx=rwdl_128_desc(x+q*32),dh=rwdl_128_desc(w+q*32),dl=rwdl_128_desc(w+WB+q*32);
      if constexpr(SW) { rwdl_128_mma_64(acc,dh,dx);; rwdl_128_mma_64(acc,dl,dx);; }
      else { rwdl_128_mma_64(acc,dx,dh);; rwdl_128_mma_64(acc,dx,dl);; }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" :::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" :::"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    if constexpr(PIPE&2) {
      if constexpr(PIPE&1) {
        if(i>0 && prev+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+(prev%ST)*8):"memory");
      } else {
        if(i+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+st*8):"memory");
      }
    } else if constexpr(PIPE&1) {
      if(i>0 && prev+ST<128/S && tid==0) load(prev+ST);
    } else {
      if(i+ST<128/S && tid==0) load(i+ST);
    }
    prev=i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
  auto emit=[&](int v,float4 z) {
    const int t=v%128, j=v/128, ln=t&31, wr=t>>5;
    const int ar=wr*16+(ln>>2),bc=j*8+(ln&3)*2;
    const float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      const int a=ar+(c/2)*8, b=bc+(c&1);
      const int tr=tok+(SW?b:a), wc=row+(SW?a:b);
      if(tr<m) out[tr*256+wc]=vv[c];
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int j=0;j<BN/8;j++) emit(j*128+tid,make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]));
  } else if constexpr(RED==0) {
    float4* part=(float4*)sm;
#pragma unroll
    for(int j=0;j<BN/8;j++) part[j*128+tid]=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
    rwdl_128_sync();
    for(int t=tid;t<OWN;t+=128) {
      const int v=rank*OWN+t;
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rwdl_128_add(sum,rwdl_128_pull(rwdl_128_map(base+v*16,r)));
      emit(v,sum);
    }
    rwdl_128_sync();
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/8;j++) {
      const int v=j*128+tid, dst=v/OWN, local=v%OWN;
      const float4 val=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
      const uint32_t addr=recv+(rank*OWN+local)*16;
      if(dst==rank) *(float4*)(sm+(addr-base))=val;
      else rwdl_128_push(rwdl_128_map(addr,dst),val,rwdl_128_map(rb,dst));
    }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;" :::"memory"); else __syncthreads();
    rwdl_128_wait(rb,0);
    for(int t=tid;t<OWN;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rwdl_128_add(sum,*(float4*)(sm+recv-base+(r*OWN+t)*16));
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED!=2) rwdl_128_sync();
  }
}

typedef CUresult (*rwdl_128_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int rwdl_128_map_host(CUtensorMap* tm,int64_t p,int inner,int outer,int box,int promo) {
  static rwdl_128_Encode enc=nullptr;
  if(!enc) { cudaDriverEntryPointQueryResult q; if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q)!=cudaSuccess||!enc) return -100; }
  cuuint64_t dims[2]={(uint64_t)inner,(uint64_t)outer},stride[1]={(uint64_t)inner*2};
  cuuint32_t sz[2]={64,(uint32_t)box},es[2]={1,1};
  return (int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,sz,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B,(promo==64?CU_TENSOR_MAP_L2_PROMOTION_L2_64B:promo==128?CU_TENSOR_MAP_L2_PROMOTION_L2_128B:promo==0?CU_TENSOR_MAP_L2_PROMOTION_NONE:CU_TENSOR_MAP_L2_PROMOTION_L2_256B),CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template<int BN,int S,int ST,int SW,int RED,int PIPE,int WP=256,int XP=256>
int rwdl_128_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int bytes=ST*(2*NR+TM)*128+ST*8*((PIPE&2)?2:1)+48+(RED>=1?64*BN*4:0);
  auto fn=rwdl_128_kernel<BN,S,ST,SW,RED,PIPE>;
  static bool configured=false;
  if(!configured) {
    cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(e!=cudaSuccess)return -(int)e;
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(256/NR*S,(m+TM-1)/TM,1);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};
  if(S>1){cfg.attrs=attr;cfg.numAttrs=1;}
  if(query==1){int n=0;cudaError_t e=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);return e==cudaSuccess?n:-(int)e;}
  CUtensorMap tw,tx;
  int e=rwdl_128_map_host(&tw,w,64,256*128*2,NR*2,WP);if(e)return e;
  e=rwdl_128_map_host(&tx,x,8192,m,TM,XP);if(e)return e;
  cudaError_t err=cudaLaunchKernelEx(&cfg,fn,tw,tx,(float*)out,m);
  return err==cudaSuccess?0:(int)err;
}
int rwdl_128_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
 switch(id){case 0:return rwdl_128_launch_t<64,8,8,1,2,1,64,64>(w,x,out,m,stream,query); default:return -99;}
}

''', 256: r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define rwdl_256_RD __device__ __forceinline__
rwdl_256_RD uint32_t rwdl_256_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
rwdl_256_RD void rwdl_256_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
rwdl_256_RD void rwdl_256_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
rwdl_256_RD void rwdl_256_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
rwdl_256_RD void rwdl_256_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
rwdl_256_RD uint32_t rwdl_256_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
rwdl_256_RD void rwdl_256_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
rwdl_256_RD float4 rwdl_256_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
rwdl_256_RD void rwdl_256_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
rwdl_256_RD uint64_t rwdl_256_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
rwdl_256_RD void rwdl_256_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
__device__ __forceinline__ void rwdl_256_mma_64(float* d,uint64_t a,uint64_t b) { asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a),"l"(b)); }

__device__ __forceinline__ void rwdl_256_mma_128(float* d,uint64_t a,uint64_t b) { asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(a),"l"(b)); }

template<int BN,int S,int ST,int SW,int RED,int PIPE,int KC,int STACK>
__global__ __launch_bounds__((PIPE&2)?256:128) void rwdl_256_kernel(const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap tx, float* out, int m) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int WB=NR*128, XB=TM*128, SB=(WB*(STACK?1:2)+XB)*KC;
  constexpr int NF=64*BN, NV=NF/4, OWN=(NV+S-1)/S, NK=STACK?256:128;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, rank=blockIdx.x%S;
  const int row=blockIdx.x/S*NR, tok=blockIdx.y*TM;
  const uint32_t base=rwdl_256_smem(sm), bars=base+ST*SB, empty=bars+ST*8, rb=(empty+((PIPE&2)?ST*8:0)+15)&~15u;
  const uint32_t recv=rb+16;
  const int kb=(NK/KC*rank/S)*KC, IT=(NK%(S*KC)==0)?NK/(S*KC):NK/KC*(rank+1)/S-NK/KC*rank/S;
  const int owned=min(OWN,NV-rank*OWN);
  auto load=[&](int i) {
    const int st=i%ST;
    const uint32_t b=bars+st*8, d=base+st*SB;
    rwdl_256_expect(b,SB);
    rwdl_256_tma(d,&tw,0,((row/NR)*NK+kb+i*KC)*NR*(STACK?1:2),b);
#pragma unroll
    for(int v=0;v<KC;v++) rwdl_256_tma(d+WB*(STACK?1:2)*KC+v*XB,&tx,((kb+i*KC+v)%128)*64,tok,b);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) { rwdl_256_init(bars+i*8,1); if constexpr(PIPE&2) rwdl_256_init(empty+i*8,4); }
    asm volatile("fence.proxy.async.shared::cta;" :::"memory");
    if constexpr(PIPE&4) {
    if constexpr(RED>=1) {
      rwdl_256_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rwdl_256_expect(rb,(S-1)*owned*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
#pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
    if constexpr(!(PIPE&4)) {
    if constexpr(RED>=1) {
      rwdl_256_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rwdl_256_expect(rb,(S-1)*owned*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
  }
  __syncthreads();
  if constexpr(RED>=1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) {
        for(int i=ST;i<IT;i++) {
          rwdl_256_wait(empty+(i%ST)*8,((i/ST)-1)&1);
          load(i);
        }
      }
      if constexpr(RED>=1) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
      if constexpr(RED!=2) rwdl_256_sync();
      return;
    }
  }
  float acc[BN];
#pragma unroll
  for(int j=0;j<BN;j++) asm volatile("mov.b32 %0, 0;":"=f"(acc[j]));
  int prev=0;
#pragma unroll 1
  for(int i=0;i<IT;i++) {
    const int st=i%ST;
    rwdl_256_wait(bars+st*8,(i/ST)&1);
    const uint32_t w=base+st*SB, x=w+WB*(STACK?1:2)*KC;
#pragma unroll
    for(int j=0;j<BN;j++) asm volatile("":"+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" :::"memory");
#pragma unroll
    for(int q=0;q<4*KC;q++) {
      const uint64_t dx=rwdl_256_desc(x+(q/4)*XB+(q%4)*32),dh=rwdl_256_desc(w+(q/4)*WB*(STACK?1:2)+(q%4)*32),dl=rwdl_256_desc(w+(q/4)*WB*(STACK?1:2)+WB+(q%4)*32);
      if constexpr(BN==64) rwdl_256_mma_128(acc,dx,dh);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" :::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" :::"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
#pragma unroll
    for(int j=0;j<BN;j++) asm volatile("":"+f"(acc[j])::"memory");
    if constexpr(PIPE&2) {
      if constexpr(PIPE&1) {
        if(i>0 && prev+ST<IT && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+(prev%ST)*8):"memory");
      } else {
        if(i+ST<IT && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+st*8):"memory");
      }
    } else if constexpr(PIPE&1) {
      if(i>0 && prev+ST<IT && tid==0) load(prev+ST);
    } else {
      if(i+ST<IT && tid==0) load(i+ST);
    }
    prev=i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
  for(int j=0;j<BN/2;j++) acc[j]+=acc[j+BN/2];
  auto emit=[&](int v,float4 z) {
    const int t=v%128, j=v/128, ln=t&31, wr=t>>5;
    const int ar=wr*16+(ln>>2),bc=j*8+(ln&3)*2;
    const float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      const int a=ar+(c/2)*8, b=bc+(c&1);
      const int tr=tok+(SW?b:a), wc=row+(SW?a:b);
      if(tr<m) out[tr*256+wc]=vv[c];
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int j=0;j<BN/8;j++) emit(j*128+tid,make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]));
  } else if constexpr(RED==0) {
    float4* part=(float4*)sm;
#pragma unroll
    for(int j=0;j<BN/8;j++) part[j*128+tid]=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
    rwdl_256_sync();
    for(int t=tid;t<owned;t+=128) {
      const int v=rank*OWN+t;
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rwdl_256_add(sum,rwdl_256_pull(rwdl_256_map(base+v*16,r)));
      emit(v,sum);
    }
    rwdl_256_sync();
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/8;j++) {
      const int v=j*128+tid, dst=v/OWN, local=v%OWN;
      const float4 val=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
      const uint32_t addr=recv+(rank*OWN+local)*16;
      if(dst==rank) *(float4*)(sm+(addr-base))=val;
      else rwdl_256_push(rwdl_256_map(addr,dst),val,rwdl_256_map(rb,dst));
    }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;" :::"memory"); else __syncthreads();
    rwdl_256_wait(rb,0);
    for(int t=tid;t<owned;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rwdl_256_add(sum,*(float4*)(sm+recv-base+(r*OWN+t)*16));
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED!=2) rwdl_256_sync();
  }
}

typedef CUresult (*rwdl_256_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int rwdl_256_map_host(CUtensorMap* tm,int64_t p,int inner,int outer,int box,int promo) {
  static rwdl_256_Encode enc=nullptr;
  if(!enc) { cudaDriverEntryPointQueryResult q; if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q)!=cudaSuccess||!enc) return -100; }
  cuuint64_t dims[2]={(uint64_t)inner,(uint64_t)outer},stride[1]={(uint64_t)inner*2};
  cuuint32_t sz[2]={64,(uint32_t)box},es[2]={1,1};
  return (int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,sz,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B,(promo==64?CU_TENSOR_MAP_L2_PROMOTION_L2_64B:promo==128?CU_TENSOR_MAP_L2_PROMOTION_L2_128B:promo==0?CU_TENSOR_MAP_L2_PROMOTION_NONE:CU_TENSOR_MAP_L2_PROMOTION_L2_256B),CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template<int BN,int S,int ST,int SW,int RED,int PIPE,int KC,int STACK,int WP=64,int XP=64>
int rwdl_256_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int bytes=ST*((STACK?1:2)*NR+TM)*128*KC+ST*8*((PIPE&2)?2:1)+48+(RED>=1?((64*BN/4+S-1)/S)*S*16:0);
  auto fn=rwdl_256_kernel<BN,S,ST,SW,RED,PIPE,KC,STACK>;
  static bool configured=false;
  if(!configured) {
    cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(e!=cudaSuccess)return -(int)e;
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(256/NR*S,(m+TM-1)/TM,1);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};
  if(S>1){cfg.attrs=attr;cfg.numAttrs=1;}
  if(query==1){int n=0;cudaError_t e=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);return e==cudaSuccess?n:-(int)e;}
  CUtensorMap tw,tx;
  int e=rwdl_256_map_host(&tw,w,64,256*128*2,NR*(STACK?1:2)*KC,WP);if(e)return e;
  e=rwdl_256_map_host(&tx,x,8192,m,TM,XP);if(e)return e;
  cudaError_t err=cudaLaunchKernelEx(&cfg,fn,tw,tx,(float*)out,m);
  return err==cudaSuccess?0:(int)err;
}
int rwdl_256_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
 switch(id){case 0:return rwdl_256_launch_t<64,4,8,0,2,3,1,0,64,64>(w,x,out,m,stream,query); default:return -99;}
}

'''}

def nf_rw__prepare(weights: dict, arms: tuple) -> dict:
    w = weights.get('router')
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or (not w.is_cuda):
        return {'enabled': False}
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        return {'enabled': False}
    hi = w.clamp(-nf_BF16_MAX, nf_BF16_MAX).to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    packed = torch.stack([p.view(4, 64, 128, 64).permute(0, 2, 1, 3) for p in (hi, lo)], dim=2).contiguous().view(-1, 64)
    state = {'enabled': True, 'weight': w, 'packed': packed, 'arms': {}}
    for arm in arms:
        label = 'rwdl_' + str(arm)
        source = nf_rw_SOURCES[arm]
        cpp = '#include <stdint.h>\n#include <pybind11/pybind11.h>\nint ' + label + '_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);'
        ext = load_inline('routerwide_' + hashlib.sha256(source.encode()).hexdigest()[:14], cpp, cuda_sources=source, functions=[label + '_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
        state['arms'][arm] = (ext, getattr(ext, label + '_launch'))
        x = torch.zeros((arm, 8192), device=w.device, dtype=torch.bfloat16)
        nf_rw_run_routerwide_candidate(x, state, arm)
    torch.cuda.synchronize(w.device)
    return state

def nf_rw_prepare_routerwide_candidates(weights: dict) -> dict:
    return nf_rw__prepare(weights, (128, 256))

def nf_rw_run_routerwide_candidate(x: torch.Tensor, state: dict, arm: int) -> torch.Tensor:
    out = torch.empty((x.shape[0], 256), device=x.device, dtype=torch.float32)
    rc = state['arms'][arm][1](0, state['packed'].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream(x.device).cuda_stream, 0)
    if rc:
        raise RuntimeError(f'routerwide launch failed: {rc}')
    return out
nf_rt__CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t routertail_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void routertail_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD void routertail_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
RD uint32_t routertail_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void routertail_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD float4 routertail_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
RD void routertail_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t routertail_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void routertail_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}

template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void routertail_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32, P=4, OWN=NI/P, PARTS=S*1;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+PARTS*OWN;
  const uint32_t rb=routertail_smem(sm+(PARTS*OWN+WK*NI)*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank<P && tid==0) {routertail_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  __syncthreads();
  if(rank<P && tid==0) {routertail_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  if(tid<NI) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) routertail_add(sum,part[k*NI+tid]);
    const int dst=tid/OWN,local=tid%OWN;
    routertail_push(routertail_map(routertail_smem(recv+rank*OWN+local),dst),sum,routertail_map(rb,dst));
  }

  if(rank<P && tid<OWN) {
    routertail_wait(rb,0);
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<PARTS;k++) routertail_add(sum,recv[k*OWN+tid]);
    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
  }

}

template<int MT,int S,int WK>
int routertail_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=routertail_small_kernel<MT,S,WK>;
  constexpr int bytes=(S*1/4+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int routertail_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {
#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return routertail_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return routertail_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=32)return routertail_small_t<4,S,W>(w,x,out,m,stream,query);}
RSM(8,8) RSM(16,8) RSM(16,4)
return -99;
}

'''
nf_rt__CPP = '#include <stdint.h>\n#include <pybind11/pybind11.h>\nint routertail_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);\n'

def nf_rt__pack(w, s=16, wk=8):
    import torch
    hi = w.clamp(-nf_BF16_MAX, nf_BF16_MAX).to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)

    def units(v):
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        return v.permute(0, 1, 3, 2, 4)
    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()

def nf_rt_prepare_routertail_candidates(weights) -> dict:
    import torch
    from torch.utils.cpp_extension import load_inline
    w = weights.get('router')
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or (not w.is_cuda):
        return {'enabled': False}
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        return {'enabled': False}
    name = 'routertail_' + hashlib.sha256(nf_rt__CUDA.encode()).hexdigest()[:12]
    ext = load_inline(name, nf_rt__CPP, cuda_sources=nf_rt__CUDA, functions=['routertail_small'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)
    st = {'enabled': True, 'ext': ext, 'weight': w.contiguous(), 'packed': nf_rt__pack(w)}
    for m in (8, 16, 17):
        x = torch.zeros((m, 8192), device=w.device, dtype=torch.bfloat16)
        nf_rt_run_routertail_candidate(x, st)
    torch.cuda.synchronize(w.device)
    return st

def nf_rt_run_routertail_candidate(x, st):
    import torch
    if not st.get('enabled') or x.ndim != 2 or x.shape[1] != 8192 or (not 2 <= len(x) <= 32):
        return None
    if x.dtype != torch.bfloat16 or not x.is_cuda or x.device != st['weight'].device:
        return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        return None
    out = torch.empty((len(x), 256), device=x.device, dtype=torch.float32)
    rc = st['ext'].routertail_small(st['packed'].data_ptr(), x.data_ptr(), out.data_ptr(), len(x), 16, 8, torch.cuda.current_stream().cuda_stream, 0)
    if rc:
        raise RuntimeError(f'routertail launch failed: {rc}')
    return out
nf_dd_DECODEDIET_ROUTES = (('pooler', 16), ('unpooler', 16))
nf_b2o_OLAYER_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t r3_o32_o_direct_a_ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void r3_o32_o_direct_a_ol_wait(uint32_t b,int ph) {

#ifdef NF_WATCHDOG   // lab: a 20 ms globaltimer timeout + trap per wait (release: the plain spin, as ol_wait)
  asm volatile("{ .reg .pred ready, expired; .reg .b64 start, now, elapsed;\n"
    "mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\n"
    "mov.u64 start, %%globaltimer;\n"
    "WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\n"
    "mov.u64 now, %%globaltimer; sub.u64 elapsed,now,start;\n"
    "setp.gt.u64 expired,elapsed,20000000; @expired trap; bra WAIT;\n"
    "DONE: }" :: "r"(b), "r"(ph) : "memory");
#else
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
#endif

}
OD void r3_o32_o_direct_a_ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t r3_o32_o_direct_a_ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void r3_o32_o_direct_a_ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void r3_o32_o_direct_a_ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=r3_o32_o_direct_a_ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) r3_o32_o_direct_a_ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else r3_o32_o_direct_a_ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    r3_o32_o_direct_a_ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {r3_o32_o_direct_a_ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      r3_o32_o_direct_a_ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=r3_o32_o_direct_a_ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=r3_o32_o_direct_a_ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) r3_o32_o_direct_a_ol_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    int row=(tid%128/32)*16+(tid%32)/4;
    int col=2*(tid%4);
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      #pragma unroll
      for(int h=0;h<2;h++) {
        int token=mt*T+(tid/128)*BN+col+8*j;
        if(token<m) out[(long)token*8192+nt*R+row+8*h]=__float2bfloat16_rn(a[4*j+2*h]);
        if(token+1<m) out[(long)(token+1)*8192+nt*R+row+8*h]=__float2bfloat16_rn(a[4*j+2*h+1]);
      }
    }
  }

}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
int r3_o32_o_direct_a_ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int r3_o32_o_direct_a_ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=r3_o32_o_direct_a_ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=r3_o32_o_direct_a_ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=r3_o32_o_direct_a_ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int r3_o32_o_direct_a_ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
'''
nf_b2o_OLAYER_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint r3_o32_o_direct_a_ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'

def nf_b2o_olayer_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join((f'%{i}' for i in range(n // 2)))
        outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
        functions.append(f'OD void r3_o32_o_direct_a_ol_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
    cases = '\n'.join((f"case {i}: return r3_o32_o_direct_a_ol_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for (i, c) in enumerate(configs)))
    calls = '\n'.join((f'if constexpr(BN=={n}) r3_o32_o_direct_a_ol_mma{n}(a,aw,ax);' for n in ns))
    return nf_b2o_OLAYER_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)

def nf_b2o_build_olayer(configs):
    for cfg in configs:
        (bn, bk, st, pipe, pack, hint, *groups) = cfg
        tw = groups[0] if groups else 1
        if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (0, 1, 2, 3)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
            raise ValueError(f'unsupported olayer configuration: {cfg}')
    source = nf_b2o_olayer_source(configs)
    name = 'olayer_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name, nf_b2o_OLAYER_CPP, cuda_sources=source, functions=['r3_o32_o_direct_a_ol_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v', '-Xcompiler', '-fno-gnu-unique'], no_implicit_headers=True, with_pytorch_error_handling=False)

def nf_b2o_pack_olayer(weight) -> torch.Tensor:
    columns = torch.arange(64, device=weight.device)[None, :] ^ (torch.arange(64, device=weight.device)[:, None] & 7) * 8
    tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()

def nf_b2o_prepare_olayer_candidates(weights, configs) -> dict:
    weight = weights['o'].contiguous()
    return {'enabled': True, 'ext': nf_b2o_build_olayer(configs), 'configs': configs, 'weight': weight, 'packed': nf_b2o_pack_olayer(weight) if any((c[4] == 1 for c in configs)) else None, 'tiled32': weight.reshape(256, 32, 16, 64).permute(0, 2, 1, 3).contiguous() if any((c[4] == 2 for c in configs)) else None}

def nf_b2o_run_olayer_candidate(x, st, index) -> torch.Tensor:
    pack = st['configs'][index][4]
    weight = st['tiled32'] if pack == 2 else st['packed'] if pack == 1 else st['weight']
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    rc = st['ext'].r3_o32_o_direct_a_ol_launch(index, x.data_ptr(), weight.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, 0)
    if rc:
        raise RuntimeError(f"olayer launch failed: {rc}, config={st['configs'][index]}")
    return out
# ---- end lib/proj_nf.py ----
import concurrent.futures as _nf_cf
import sys as _nf_sys
import time as _nf_time

_NF_FAMILIES = {
    "rr": lambda w: nf_prepare_candidates(w, nf_ROUTER_CONFIGS),
    "rt": nf_rt_prepare_routertail_candidates,
    "rw": nf_rw_prepare_routerwide_candidates,
    "sm": nf_tt_v12_smtrace1_prepare_smtrace,
    "qb": nf_tt_v14_qkv_prepare_qkvbig,
    "ol": nf_prepare_olayer,
    "o32": lambda w: nf_b2o_prepare_olayer_candidates(w, [(32, 128, 8, 1, 1, 1)]),
    "dd": nf_dd_prepare_decodediet,
    "mw": lambda w: nf_dd_decodediet_tt_mw_prepare_m32w(w, configs={(32, "unpooler"): nf_dd_decodediet_tt_mw_CONFIGS[32, "unpooler"]}),
}
_NF_RUN = {
    "router:1": ("rr", lambda x, n, st: nf_run_candidate(x, st, -1) if x.shape[0] == 1 and n == 256 else None),
    "router:8": ("rt", lambda x, n, st: nf_rt_run_routertail_candidate(x, st) if n == 256 else None),
    "router:16": ("rt", lambda x, n, st: nf_rt_run_routertail_candidate(x, st) if n == 256 else None),
    "router:128": ("rw", lambda x, n, st: nf_rw_run_routerwide_candidate(x, st, 128) if x.shape[0] == 128 and n == 256 else None),
    "router:256": ("rw", lambda x, n, st: nf_rw_run_routerwide_candidate(x, st, 256) if x.shape[0] == 256 and n == 256 else None),
    "unpooler:1": ("sm", lambda x, n, st: nf_tt_v12_smtrace1_run_smtrace(x, "unpooler", n, st)),
    "unpooler:8": ("sm", lambda x, n, st: nf_tt_v12_smtrace1_run_smtrace(x, "unpooler", n, st)),
    "qkv_gate:128": ("qb", lambda x, n, st: nf_tt_v14_qkv_run_qkvbig(x, "qkv_gate", n, st)),
    "o:128": ("ol", lambda x, n, st: nf_run_olayer(x, "o", n, st)),
    "o:32": ("o32", lambda x, n, st: nf_b2o_run_olayer_candidate(x, st, 0) if x.shape[0] == 32 and n == 8192 else None),
    "pooler:16": ("dd", lambda x, n, st: nf_dd_run_decodediet(x, "pooler", n, st)),
    "unpooler:16": ("dd", lambda x, n, st: nf_dd_run_decodediet(x, "unpooler", n, st)),
    "unpooler:32": ("mw", lambda x, n, st: nf_dd_decodediet_tt_mw_run_m32w(x, "unpooler", n, st)),
}
_prepare_nf = prepare


def prepare(weights):
    t0 = _nf_time.time()

    def one(name):
        t = _nf_time.time()
        try:
            return name, _NF_FAMILIES[name](weights), _nf_time.time() - t
        except Exception as e:  # noqa: BLE001  (a family that cannot build falls back to our kernels)
            print(f"proj_nf {name} disabled: {type(e).__name__}: {e}", file=_nf_sys.stderr)
            return name, None, _nf_time.time() - t
    with _nf_cf.ThreadPoolExecutor(len(_NF_FAMILIES)) as ex:
        futs = [ex.submit(one, k) for k in _NF_FAMILIES]
        state = _prepare_nf(weights)
        t1 = _nf_time.time() - t0
        done = [f.result() for f in futs]
    torch.cuda.synchronize()
    state["nf"] = {k: v for k, v, _ in done}
    print(f"prepare: ours {t1:.1f}s, total {_nf_time.time() - t0:.1f}s; nf " +
          " ".join(f"{k} {dt:.0f}s{'' if v is not None else ' OFF'}" for k, v, dt in done), file=_nf_sys.stderr)
    return state


def _nf_fn(key, fallback):
    fam, run = _NF_RUN[key]

    def fn(data, state):
        st = state.get("nf", {}).get(fam)
        y = run(data["x"], data["config"]["n"], st) if st is not None else None
        return y if y is not None else VARIANTS[fallback](data, state)
    return fn


for _key in _NF_RUN:
    VARIANTS["nf_" + _key] = _nf_fn(_key, _DISPATCH[_key])
    _DISPATCH[_key] = "nf_" + _key


# ---- lane proj-1027e (Oct 27, BEAM N10): rd2 = per-lane escape slots (exact; bitwise equal to the list kernel's XOR patch)
# where it beat the list kernel paired (judged us): qkv m1/m8 9.5 -> 9.0-9.2, qkv m16 10.1 -> 9.5-9.7 (XS 4 x ring, ST 2),
# o m16 5.55 -> 5.3-5.5. A shape whose weights put more than E escapes on one lane keeps the list kernel (rd2_pack None).
_RD2_PICKS = {"qkv_gate:1": (1, 1, 4, 8, 4, 2, 0, 2), "qkv_gate:8": (1, 1, 4, 8, 4, 2, 0, 2),
              "qkv_gate:16": (2, 1, 4, 8, 4, 2, 4, 2), "o:16": (2, 1, 4, 4, 1, 1, 0, 2),
               # coordinator Oct 27 (agents sw + us, 3 re-captures each): o m1 -0.10, o m8 -0.18..-0.26 us vs rd list
               "o:1": (1, 1, 8, 2, 1, 1, 4, 2), "o:8": (1, 1, 8, 2, 1, 1, 4, 2)}
_prepare_rd2 = prepare


def prepare(weights):
    state = _prepare_rd2(weights)
    packs = {}
    for key, c in _RD2_PICKS.items():
        layer = key.split(":")[0]
        if (layer, c) not in packs:
            packs[layer, c] = rd2_pack(weights[layer].contiguous(), c)
        if packs[layer, c] is not None:
            state["rd"][key] = packs[layer, c]
    torch.cuda.synchronize()
    return state


# ---- lane sw (Oct 27): pooler m=1 / m=8 on Nathen's dd cpssm (bucket-1 table entry, ring depth 2) instead of rd.
# lab/sw_sweep.py (prof/sw_h200_1.txt, sw_h200_2.txt; judged us, same process, cold L2, 3 re-captures, A/A 0.996-0.998):
# pooler m1 13.86 -> 13.60 (ratio 0.9805), m8 13.84 -> 13.63 (0.9850). Same family and exactness path as the m16 pick.
_NF_FAMILIES["ddp1"] = lambda w: nf_dd_decodediet_prepare_cps(w, depth=2, layers=("pooler",), buckets=(1,))


def _ddp1_fn(fallback):
    def fn(data, state):
        st = state.get("nf", {}).get("ddp1")
        y = nf_dd_decodediet_run_cps(data["x"], "pooler", data["config"]["n"], st) if st is not None else None
        return y if y is not None else VARIANTS[fallback](data, state)
    return fn


for _key in ("pooler:1", "pooler:8"):
    VARIANTS["ddp1_" + _key] = _ddp1_fn(_DISPATCH[_key])
    _DISPATCH[_key] = "ddp1_" + _key


# ---- lane proj (Oct 27): chenwainuo's narrow WGMMA rq kernel (Apache-2.0, lib/proj_cw.py verbatim with a name prefix) at
# the shapes where it beat ours paired on fresh inputs (prof/cw/pair_v31_cw1.txt, A/A within +-1%): qkv m32 0.948,
# qkv m128 0.935, pooler m128 0.944, pooler m32 0.978, unpooler m32 0.976. Build on a thread beside ours; exact pack or
# the shape keeps our kernel. Requires co-residency (see lib/proj_cw_rq.py).
_prepare_cwrq = prepare


def prepare(weights):
    state = _prepare_cwrq(weights)
    state["cwrq"] = cwrq_prepare(weights, thread=_CWRQ_T)
    return state


def _cwrq_fn(fallback):
    def fn(data, state):
        c = data["config"]
        y = cwrq_linear(data["x"], c["layer"], c["n"], state.get("cwrq"))
        return y if y is not None else VARIANTS[fallback](data, state)
    return fn


for _key in CWRQ_PICKS:
    VARIANTS["cwrq_" + _key] = _cwrq_fn(_DISPATCH[_key])
    _DISPATCH[_key] = "cwrq_" + _key


# ---- projw agent e (Oct 28): m=128 qkv/pooler/unpooler on lib/proj_m128 (rq + divergence-free escape fix-up,
# prof/w1028_e_prof3-5.txt); falls back to the earlier dispatch when the build or pack refuses.
_prepare_m128 = prepare


def prepare(weights):
    state = _prepare_m128(weights)
    state["m128"] = m128_prepare(weights, thread=_M128_T)
    return state


def _m128_fn(fallback):
    def fn(data, state):
        c = data["config"]
        y = m128_linear(data["x"], c["layer"], c["n"], state.get("m128"))
        return y if y is not None else VARIANTS[fallback](data, state)
    return fn


for _key in M128_PICKS:
    VARIANTS["m128_" + _key] = _m128_fn(_DISPATCH[_key])
    _DISPATCH[_key] = "m128_" + _key


# ---- lane proj (Oct 27): chenwainuo's gv (o m1/m8, 12-bit c12 register GEMV) and rr (router m1, fp32 direct) where they
# beat ours paired on fresh inputs (prof/cw/pair_v31_cw1.txt): o m8 0.970, o m1 0.988, router m1 0.973.
_prepare_cwgv = prepare


def prepare(weights):
    state = _prepare_cwgv(weights)
    state["cwgv"] = cwgv_prepare(weights, thread=_CWGV_T)
    return state


def _cwgv_fn(fallback):
    def fn(data, state):
        c = data["config"]
        y = cwgv_linear(data["x"], c["layer"], c["n"], state.get("cwgv"))
        return y if y is not None else VARIANTS[fallback](data, state)
    return fn


for _key in CWGV_PICKS:
    VARIANTS["cwgv_" + _key] = _cwgv_fn(_DISPATCH[_key])
    _DISPATCH[_key] = "cwgv_" + _key


# ---- lane proj (Oct 27): every extension build of this file runs on lib/proj_bgbuild's pool from import on (the five
# import-time builds are wrapped in bg_build; the lazy rd and cuBLASLt-pin builds are kicked here, after every cfg table
# is final). Cold compile was ~374 s of serial nvcc at import (prof/cw/build_times_*.txt).
_RD_BG = _BGB_POOL.submit(_rd_ext)
_PLT_BG = _BGB_POOL.submit(_plt_ext)
