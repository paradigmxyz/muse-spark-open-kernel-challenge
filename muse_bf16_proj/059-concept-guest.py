# okc: problem=muse_bf16_proj
# E2 gen_bgb.py: + the ten import-time extension builds on background threads (decode file's _Lazy pattern), joined at the end of the module; sources, flags, names and routes unchanged
# bf16-C gen_gvqr.py: bfC_zrkxs + qkv_gate m 2..8 on chenwainuo's public gv (Apache-2.0) with per-row exponent windows, when every warp's escape list holds <= 8 entries
# bf16-C gen_zrks.py on bfN_xs1 56ebe1e82b07: BFZS K-split remainder on the reducing rank at CS 3 (qkv m 2..32); zz extension + namespaces 'k'
# bf16-C SYMB (sym/gen_symb.py on 5f8118d28e67; prefill-C's SYMX mechanism): this load_inline links every extension with a version
# script exporting only PyInit_* (no cross-library binding or unification of same-named C++ symbols); objects unchanged, names + '_sv1'.
def _pfc_symx_wrap(fn):
    import os, tempfile
    m = os.path.join(tempfile.gettempdir(), "pfc_sym_v1.map")
    if not os.path.exists(m):
        part = "%s.%d" % (m, os.getpid())
        with open(part, "w") as f:
            f.write("{ global: PyInit_*; local: *; };" + chr(10))
        os.replace(part, m)

    def load_inline(*args, **kw):
        if len(args) > 6:   # extra_ldflags itself passed positionally: not handled
            raise TypeError("bf16-C SYMB: pass extra_ldflags by keyword")
        if args:
            args = (args[0] + "_sv1",) + tuple(args[1:])
        else:
            kw["name"] = kw["name"] + "_sv1"
        kw["extra_ldflags"] = list(kw.get("extra_ldflags") or []) + ["-Wl,--version-script=" + m]
        return fn(*args, **kw)
    return load_inline
# bf16-N gen_bfn_xs.py: + BFCZ (unpooler 33 <= m <= 128) pair exchange split by tokens: both warpgroups push 16 KB, add, stage and TMA-store a 64 x 64 box (same FP32 order, bitwise); zz extension and its six namespaces renamed
# E2 gen_e2qp8.py: + the router's m 129..256 rk (E2's pack-mode copy) on an 8-stage ring instead of 6 (same products and FP32 red.add combine); e2tp namespace renamed
# E2 gen_e2qp6.py: e2qp5 + DZR (router m 2..16 off m16) with its cluster wait at entry (bitwise) and, at MT 8, its 16 mma.sync on 4 accumulators (FP32, summation order only); zz extension renamed
# bf16-C gen_zsr.py: e2qp5 + BFZS at CS 1 (o / unpooler m 17..32) issuing its first 2 stages before the CTA sync (bitwise)
# E2 gen_e2qp5.py: e2qp4 + qkv m128's qkvbig running its split-K exchange in rounds (PIPE | 524288 | 2097152; bitwise)
# bf16-C gen_q1mb.py (composed by E2 gen_e2qp4.py): + qkv_gate m = 1 on a copy of cgemv with a min-blocks launch bound of 4
# E2 gen_e2qp3.py: e2qp2 + router 17 <= m <= 128 on e2tp (TPC pairs share W, 128 CTAs) + o m128 on olayer (128, 64, 8)
# E2 gen_e2qp2.py: e2qp + the router at 17 <= m <= 256 on rk with a pre-swizzled round-robin hi | lo pack (second extension, pack built last)
# E2 gen_e2qp.py: c28f + qkv m128's qkvbig reading W from a pre-swizzled round-robin pack (PIPE 25115), built last in prepare()
# bf16-C gen_c28f.py: c28c + o at m 9..16 on the public vjeux sk2 kernel (its config o16t_r68, per-row windows) instead of NathenFernandes's m16trace
# bf16-C gen_c28c.py: c28b + RKV, the router at 17 <= m <= 256 on vjeux's public rk kernel (in _vjx, Apache-2.0) instead of rkc
# bf16-C gen_c28.py: c25 + NFR, NathenFernandes (MIT) 12-bit families ['bundleqkv', 'decodediet', 'm16trace', 'smallm2'] with per-row exponent bases on ['o:16', 'pooler:16', 'pooler:8', 'qkv_gate:8']
# bf16-C gen_c25.py: c25 = c24 + NFX, NathenFernandes (MIT) families ['olayer', 'qkvbig', 'routertail', 'v10tune'] on ['o:128', 'o:256', 'qkv_gate:128', 'router:16']
# bf16-C gen_c24.py: c24 = c22 + VJXR (c23 routes + qkv_gate m1 cgemv), public vjeux f35a41e sk2 / cgemv (Apache-2.0) with per-row exponent windows on ['pooler:16:sk2', 'pooler:1:cgemv', 'pooler:32:sk2', 'qkv_gate:1:cgemv', 'router:1:rgemv', 'unpooler:16:sk2', 'unpooler:1:cgemv']
# bf16-C gen_c22.py: c22 = c19 + NFLT, NathenFernandes's (MIT) pinned cuBLASLt plans at pooler / unpooler / qkv_gate / o m = 256
# bf16-C gen_c19.py: c17 + RKC, the router at 17 <= m <= 256 on 128 co-resident CTAs with an FP32 red.add tail (RKC_S {1: 16, 2: 16, 3: 11, 4: 8})
# bf16-C BFCZ (ops/clean-max/bf16-C/gen_uz1.py): unpooler m = 128 on a z12 register-A split-K wgmma kernel (bgz5.py)
# bf16-C BFZS (ops/clean-max/bf16-C/gen_c1.py): small-m shapes o m8, o m32, pooler m32, qkv_gate m1, qkv_gate m8, qkv_gate m16, qkv_gate m32, unpooler m16, unpooler m32 on a z12 register-A wgmma kernel (zs2.py)
# bf16-C gen_c2.py: the BFCZ + BFZS kernels build as one extension (bfc_bf16_zz_v1)
# bf16-C gen_c3.py: + BFCQ, pooler m = 128 on a 4-CTA-cluster grid and a PDL grid on the SMs it leaves free (bgq.py)
# bf16-C gen_c4.py added DZO (o at m = 1 / 8, escape-free o only); gen_c13.py removes it again (main 05:54: not real-weight-valid)
# bf16-C gen_c5.py: + DZR, router at 2 <= m <= 16 on BF16 hi + lo fragments requested at entry (dzr.py)
# bf16-C gen_c6.py: pooler m = 16 on zrow with pooler m 8's config (12.125-bit SBK 4 pack, FX 1); one more zrow4 instantiation
# bf16-C gen_c9.py: lean consumer loop (incremental ring slot / phase, warp-uniform stage addresses and wgmma descriptors, zs3lean.py) in BFZS and BFZQ; the lean kernels are bit-identical to c8's, and ZS_CFG (line above) moves more rows onto BFZS
# bf16-C gen_c11.py: the same incremental ring slot / phase in BFCZ (unpooler m 128) and BFCQ (pooler m 128); outputs bit-identical
# bf16-C gen_c12.py: zrow's x TMA box = m rows when m < 8 * NJ (no out-of-bounds zero fill; pooler m1 -0.48 us, bitwise)
# bf16-C gen_c13.py: DZO removed; o m8 on BFZS lean; capped packers (BFZS / BFZQ / BFCZ / BFCQ) fall back per layer instead of asserting
# bf16-C gen_c16.py: range dispatch (nearby m use their scored neighbour's kernel; scored m unchanged, bit-identical)
# bf16-C gen_c17.py: x boxes of min(m, 128) rows in BFZQ / BFCQ / BFCZ (no zero fill at nearby m; scored m unchanged)
# bf16-C gen_c14.py: + DZOF, o at m = 1 / 8 on DZO's at-entry z12 kernel with exact escape corrections (valid on any weights)
# bf16-C gen_c8.py: + BFZQ, qkv_gate m = 128 on a z12 register-A wgmma kernel at 128 tokens, 3-CTA cluster split-K (zsq.py)
# prefill-A UFE (bf16/gen_ufe.py): unpooler slice at m = 1 and 8 on UFE (64 CTAs x 16 rows, x straight into B fragments), replacing UF: pfA_bf16_oru_b7.py
# prefill-A UF (bf16/gen_uf.py): unpooler slice at m = 8 on an own full-K kernel (all weight loads at entry): pfA_bf16_or_b7.py
# prefill-A OR (bf16/gen_or.py): o at m = 16 on an own row-parallel kernel (all weight loads at entry): pfB_bf16_lw0_b7.py
# prefill-B LW0 (bf16/make_lw0.py): zero-workspace cuBLASLt picks qkv_gate@128=t92, pooler@128=t134, qkv_gate@256=t134, pooler@256=t183
"""Dense projections: split-K swap-AB streaming kernels for small m (mma.sync, or TMA + wgmma), cuBLAS elsewhere.

Two variants of the kernel: split-K partials reduced through a global workspace by the last CTA (g), or
through distributed shared memory inside a thread-block cluster (c); each shape uses the faster.

Weights (rows) are the MMA's M side, tokens the N side (8 per n-tile). Each warp streams 16 weight
rows x a K slice through its own cp.async ring in shared memory (2 KB per stage, swizzled so the
fragment reads are conflict-free); the K order inside each 32-wide step is permuted the same way for
weights and activations, so fragments are plain 16-byte reads. The CTA's activation slice is staged
in shared memory while the first weight stages are in flight. Split-K partials are reduced with
fp32 red.add into a workspace; the last warp to finish a row tile (per-tile counter) writes the
output and re-zeroes its workspace and counter, so each call is one self-contained kernel.
The router runs as BF16 hi + lo halves of its FP32 weights (concatenated along K) with FP32
accumulation.
bf16-A (Oct 25): router m 2..16 uses rq: 128 CTAs (16 row groups of 16 experts x 8 K-splits), hi/lo stacked as the rows
of one mma.sync m16n8k16 tile (hi+lo combine lane-local), weights pre-permuted so every warp load is 512 contiguous B,
all weight and activation loads issued at entry, split-K partials pushed into the owner CTA through DSMEM (one cluster barrier).
router m17..256 uses rtp: rt_kernel's TMA + wgmma mainloop with the same push tail (partials straight from registers to the
owner's dedicated inbox, one cluster barrier, owner sums the S slices in fixed order); m <= 8 uses one 16-row rq tile per CTA.
bf16-A (Oct 26): pooler m65..128 uses pg: weights repacked so each CTA's 64-k stage is one contiguous bulk copy, a deep weight ring
and a separate x ring (TMA), wgmma m64n128k16, 2-way split-K in a 2-CTA cluster with 16-B pushes into the owner's inbox; the router
rtp kernel keeps its smem base in the shared window and uses a 4-deep ring at m<=32; router m==1 uses r1 (every load issued at entry, one expert per CTA).
bf16-B (Oct 26): zrow reads each 8-token x fragment group in the order 0,4,1,5,2,6,3,7 so the two token rows of every 8-lane phase
fall in different halves of the 128B-swizzled rows (no bank conflicts; mma column n holds token t + 4c, mapped back when stored),
keeps the ring pointer in the shared address space (LDS instead of generic loads), and streams pooler m16/m32 and qkv m32 with one
bulk copy per stage from a [row group][k block][tile] repack. qkv m32 runs on zrow (3-CTA cluster split-K) instead of wgemm.
Where an extra helper warp computes the rare escape corrections during the main loop (pooler m32, qkv m8), the final store adds them
(otherwise their dependent loads after the loop made those CTAs finish last). qkv m1 runs zr with a 2-CTA cluster split-K.
pooler m8 also runs zrow, and pooler m8/m32 read a z format with one exponent table per row per four 128-k blocks (12.125 bit/w).
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline
load_inline = _pfc_symx_wrap(load_inline)   # bf16-C SYMB

# E2 gen_bgb.py (T-1209, Oct 30): the import-time load_inline builds run on background threads (the decode file's _Lazy pattern).
# Each starts at its own call site with its usual arguments; the end of this module joins them all, so prepare() and kernel_fn()
# see the same extensions as before and a build error still raises during the import. Sources, flags and names are unchanged.
import threading as _bgb_threading
_BGB_JOBS = []


class _BgbLazy:
    def __init__(self, fn, a, kw):
        self._r, self._e = None, None
        self._t = _bgb_threading.Thread(target=self._run, args=(fn, a, kw), daemon=True)
        _BGB_JOBS.append(self)
        self._t.start()

    def _run(self, fn, a, kw):
        try:
            self._r = fn(*a, **kw)
        except BaseException as e:   # re-raised by _bgb_get(): at the end of this module, or on first use
            self._e = e

    def _bgb_get(self):
        self._t.join()
        if self._e is not None:
            raise self._e
        return self._r

    def __getattr__(self, name):
        return getattr(self._bgb_get(), name)


def _bgb_inline(*a, **kw):   # load_inline (the SYMB-wrapped one above) on a background thread
    return _BgbLazy(load_inline, a, kw)

CUDA_SRC = r"""#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
namespace cg = cooperative_groups;

#undef L
#undef LL
#undef R
namespace kg {


__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void red_add(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
__device__ __forceinline__ int swz(int c, int r) { return c ^ ((r & 1) << 2) ^ ((r >> 1) & 3); }

// CTA-wide multistage split-K swap-AB GEMM. grid (S, Y): x = K split, y = group of 16*WARPS rows.
// Stage = W [16*WARPS rows][KQ] (swizzled 16B chunks) + X [TOK][KQ] (padded rows).
template <int NJ, int WARPS, int STAGES, int KQ, int RT, bool OUTF32>
__global__ void __launch_bounds__(WARPS * 32)
skinny_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
              float* __restrict__ ws, int* __restrict__ cnt, int N, int KA, int KX, int m, int Ks, int RPW) {
  constexpr int TOK = NJ * 8;
  constexpr int ROWS = 16 * WARPS * RT;
  constexpr int WB = ROWS * KQ * 2;
  constexpr int XST = KQ + 32;           // padded x row (bf16)
  constexpr int XB = TOK * XST * 2;
  constexpr int SB = WB + XB;
  constexpr int CPR = KQ / 8;
  constexpr int NTH = WARPS * 32;
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int last_flag;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int s = blockIdx.x, S = gridDim.x;
  const int k0 = s * Ks;
  const int row_base = blockIdx.y * ROWS;
  const int kiters = Ks / KQ;
  const int kx0 = k0 % KX;

  auto issue = [&](int it) {
    if (it < kiters) {
      uint8_t* st = smem + (it % STAGES) * SB;
      const int kk = k0 + it * KQ;
#pragma unroll
      for (int i = threadIdx.x; i < ROWS * CPR; i += NTH) {
        int r = i / CPR, c = i % CPR;
        cp_async16(st + r * (KQ * 2) + swz(c, r) * 16, W + (size_t)(row_base + r) * KA + kk + c * 8);
      }
      __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(st + WB);
      const int kxx = kx0 + it * KQ;
      for (int i = threadIdx.x; i < TOK * CPR; i += NTH) {
        int r = i / CPR, c = i % CPR;
        uint32_t d = (uint32_t)__cvta_generic_to_shared(xs + r * XST + c * 8);
        int ok = r < m;
        const __nv_bfloat16* src = x + (size_t)(ok ? r : 0) * KX + kxx + c * 8;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(ok ? 16 : 0));
      }
    }
    cp_commit();
  };
#pragma unroll
  for (int i = 0; i < STAGES - 1; i++) issue(i);

  float acc[RT][NJ][4];
#pragma unroll
  for (int q = 0; q < RT; q++)
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[q][j][0] = acc[q][j][1] = acc[q][j][2] = acc[q][j][3] = 0.f;
  for (int it = 0; it < kiters; it++) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    issue(it + STAGES - 1);
    const uint8_t* st = smem + (it % STAGES) * SB;
    const uint8_t* wt = st + warp * 16 * RT * (KQ * 2);
    const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(st + WB);
#pragma unroll
    for (int h = 0; h < KQ / 32; h++) {
      int po = swz(4 * h + t, g) * 16;
      uint4 b[NJ];
#pragma unroll
      for (int j = 0; j < NJ; j++) b[j] = *reinterpret_cast<const uint4*>(xs + (j * 8 + g) * XST + 32 * h + 8 * t);
#pragma unroll
      for (int q = 0; q < RT; q++) {
        uint4 ag = *reinterpret_cast<const uint4*>(wt + (q * 16 + g) * (KQ * 2) + po);
        uint4 a8 = *reinterpret_cast<const uint4*>(wt + (q * 16 + g + 8) * (KQ * 2) + po);
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          mma16816(acc[q][j], ag.x, a8.x, ag.y, a8.y, b[j].x, b[j].y);
          mma16816(acc[q][j], ag.z, a8.z, ag.w, a8.w, b[j].z, b[j].w);
        }
      }
    }
  }
  cp_wait<0>();
  if (S == 1) {
#pragma unroll
    for (int q = 0; q < RT; q++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int tok = j * 8 + 2 * t + (i & 1);
        int row = row_base + (warp * RT + q) * 16 + g + 8 * (i >> 1);
        if (tok < m) {
          if (OUTF32) reinterpret_cast<float*>(out)[(size_t)tok * N + row] = acc[q][j][i];
          else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + row] = __float2bfloat16(acc[q][j][i]);
        }
      }
    return;
  }
  float* wss = ws + (size_t)s * N * TOK;
#pragma unroll
  for (int q = 0; q < RT; q++) {
    const int row0 = row_base + (warp * RT + q) * 16 + g;
#pragma unroll
    for (int j = 0; j < NJ; j++) {
      *reinterpret_cast<float2*>(wss + (size_t)row0 * TOK + j * 8 + 2 * t) = make_float2(acc[q][j][0], acc[q][j][1]);
      *reinterpret_cast<float2*>(wss + (size_t)(row0 + 8) * TOK + j * 8 + 2 * t) = make_float2(acc[q][j][2], acc[q][j][3]);
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last_flag = atomicAdd(cnt + blockIdx.y, 1) == S - 1;
  __syncthreads();
  if (!last_flag) return;
  __threadfence();
  constexpr int G4 = ROWS * TOK / 4;
  constexpr int PER = (G4 + NTH - 1) / NTH;
  float4 a[PER];
#pragma unroll
  for (int p = 0; p < PER; p++) a[p] = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s0 = 0; s0 < S; s0 += 4) {
    float4 v[4][PER];
#pragma unroll
    for (int u = 0; u < 4; u++)
#pragma unroll
      for (int p = 0; p < PER; p++) {
        int q = threadIdx.x + NTH * p;
        v[u][p] = (s0 + u < S && q < G4)
            ? __ldcg(reinterpret_cast<const float4*>(ws + (size_t)(s0 + u) * N * TOK + (size_t)row_base * TOK + q * 4))
            : make_float4(0.f, 0.f, 0.f, 0.f);
      }
#pragma unroll
    for (int u = 0; u < 4; u++)
#pragma unroll
      for (int p = 0; p < PER; p++) {
        a[p].x += v[u][p].x; a[p].y += v[u][p].y; a[p].z += v[u][p].z; a[p].w += v[u][p].w;
      }
  }
#pragma unroll
  for (int p = 0; p < PER; p++) {
    int q = threadIdx.x + NTH * p;
    if (q >= G4) continue;
    int r = (q * 4) / TOK, tl = (q * 4) % TOK;
    int row = row_base + r;
    float av[4] = {a[p].x, a[p].y, a[p].z, a[p].w};
#pragma unroll
    for (int e = 0; e < 4; e++) {
      int tok = tl + e;
      if (tok < m) {
        if (OUTF32) reinterpret_cast<float*>(out)[(size_t)tok * N + row] = av[e];
        else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + row] = __float2bfloat16(av[e]);
      }
    }
  }
  if (threadIdx.x == 0) cnt[blockIdx.y] = 0;
}

// raw read bandwidth probe
__global__ void readbw_kernel(const uint4* __restrict__ p, size_t n, unsigned* __restrict__ sink) {
  unsigned acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x12345678u) sink[0] = acc;
}
void readbw(at::Tensor buf, at::Tensor sink, int64_t blocks, int64_t threads) {
  readbw_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(buf.data_ptr()), buf.numel() * buf.element_size() / 16, (unsigned*)sink.data_ptr());
}

template <int NJ, int WARPS, int STAGES, int KQ, int RT, bool F32>
static void launch(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, at::Tensor& ws, at::Tensor& cnt,
                   int N, int KA, int KX, int m, int S, int RPW) {
  int Ks = KA / S;
  int R = N / 16;
  int Y = R / (WARPS * RT);
  size_t smem = (size_t)STAGES * (16 * WARPS * RT * KQ * 2 + NJ * 8 * (KQ + 32) * 2);
  auto kern = skinny_kernel<NJ, WARPS, STAGES, KQ, RT, F32>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024); attr = true; }
  kern<<<dim3(S, Y), WARPS * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      out.data_ptr(), ws.data_ptr<float>(), cnt.data_ptr<int>(), N, KA, KX, m, Ks, RPW);
}

void skinny_g(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt,
            int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps,
            int64_t stages, int64_t kq) {
  bool f32 = out.scalar_type() == at::kFloat;
#define L(NJ_, W_, ST_, KQ_, RT_) \
  if (nj == NJ_ && warps == W_ && stages == ST_ && kq == KQ_ && RPW == RT_) { \
    TORCH_CHECK(!f32, "fp32 output not built"); \
    launch<NJ_, W_, ST_, KQ_, RT_, false>(W, x, out, ws, cnt, N, KA, KX, m, S, RPW); \
    return; }
L(1, 4, 3, 128, 1) L(2, 4, 3, 128, 2)
  TORCH_CHECK(false, "bad config");
}

}  // namespace kg

#undef L
#undef LL
#undef R
namespace kc {


__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void red_add(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
__device__ __forceinline__ int swz(int c, int r) { return c ^ ((r & 1) << 2) ^ ((r >> 1) & 3); }

// CTA-wide multistage split-K swap-AB GEMM. grid (S, Y): x = K split, y = group of 16*WARPS rows.
// Stage = W [16*WARPS rows][KQ] (swizzled 16B chunks) + X [TOK][KQ] (padded rows).
template <int NJ, int WARPS, int STAGES, int KQ, int RT, bool OUTF32>
__global__ void __launch_bounds__(WARPS * 32)
skinny_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
              float* __restrict__ ws, int* __restrict__ cnt, int N, int KA, int KX, int m, int Ks, int RPW) {
  constexpr int TOK = NJ * 8;
  constexpr int ROWS = 16 * WARPS * RT;
  constexpr int WB = ROWS * KQ * 2;
  constexpr int XST = KQ + 32;           // padded x row (bf16)
  constexpr int XB = TOK * XST * 2;
  constexpr int SB = WB + XB;
  constexpr int CPR = KQ / 8;
  constexpr int NTH = WARPS * 32;
  extern __shared__ __align__(128) uint8_t smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int s = blockIdx.x, S = gridDim.x;
  const int k0 = s * Ks;
  const int row_base = blockIdx.y * ROWS;
  const int kiters = Ks / KQ;
  const int kx0 = k0 % KX;

  auto issue = [&](int it) {
    if (it < kiters) {
      uint8_t* st = smem + (it % STAGES) * SB;
      const int kk = k0 + it * KQ;
#pragma unroll
      for (int i = threadIdx.x; i < ROWS * CPR; i += NTH) {
        int r = i / CPR, c = i % CPR;
        cp_async16(st + r * (KQ * 2) + swz(c, r) * 16, W + (size_t)(row_base + r) * KA + kk + c * 8);
      }
      __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(st + WB);
      const int kxx = kx0 + it * KQ;
      for (int i = threadIdx.x; i < TOK * CPR; i += NTH) {
        int r = i / CPR, c = i % CPR;
        uint32_t d = (uint32_t)__cvta_generic_to_shared(xs + r * XST + c * 8);
        int ok = r < m;
        const __nv_bfloat16* src = x + (size_t)(ok ? r : 0) * KX + kxx + c * 8;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(ok ? 16 : 0));
      }
    }
    cp_commit();
  };
#pragma unroll
  for (int i = 0; i < STAGES - 1; i++) issue(i);

  float acc[RT][NJ][4];
#pragma unroll
  for (int q = 0; q < RT; q++)
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[q][j][0] = acc[q][j][1] = acc[q][j][2] = acc[q][j][3] = 0.f;
  for (int it = 0; it < kiters; it++) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    issue(it + STAGES - 1);
    const uint8_t* st = smem + (it % STAGES) * SB;
    const uint8_t* wt = st + warp * 16 * RT * (KQ * 2);
    const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(st + WB);
#pragma unroll
    for (int h = 0; h < KQ / 32; h++) {
      int po = swz(4 * h + t, g) * 16;
      uint4 b[NJ];
#pragma unroll
      for (int j = 0; j < NJ; j++) b[j] = *reinterpret_cast<const uint4*>(xs + (j * 8 + g) * XST + 32 * h + 8 * t);
#pragma unroll
      for (int q = 0; q < RT; q++) {
        uint4 ag = *reinterpret_cast<const uint4*>(wt + (q * 16 + g) * (KQ * 2) + po);
        uint4 a8 = *reinterpret_cast<const uint4*>(wt + (q * 16 + g + 8) * (KQ * 2) + po);
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          mma16816(acc[q][j], ag.x, a8.x, ag.y, a8.y, b[j].x, b[j].y);
          mma16816(acc[q][j], ag.z, a8.z, ag.w, a8.w, b[j].z, b[j].w);
        }
      }
    }
  }
  cp_wait<0>();
  if (S == 1) {
#pragma unroll
    for (int q = 0; q < RT; q++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int tok = j * 8 + 2 * t + (i & 1);
        int row = row_base + (warp * RT + q) * 16 + g + 8 * (i >> 1);
        if (tok < m) {
          if (OUTF32) reinterpret_cast<float*>(out)[(size_t)tok * N + row] = acc[q][j][i];
          else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + row] = __float2bfloat16(acc[q][j][i]);
        }
      }
    return;
  }
  // cluster DSMEM split-K reduction: partial tile P[ROWS][TOK] in each CTA's smem
  __syncthreads();
  float* P = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int q = 0; q < RT; q++) {
    const int lr = (warp * RT + q) * 16 + g;
#pragma unroll
    for (int j = 0; j < NJ; j++) {
      *reinterpret_cast<float2*>(P + lr * TOK + j * 8 + 2 * t) = make_float2(acc[q][j][0], acc[q][j][1]);
      *reinterpret_cast<float2*>(P + (lr + 8) * TOK + j * 8 + 2 * t) = make_float2(acc[q][j][2], acc[q][j][3]);
    }
  }
  cg::cluster_group cluster = cg::this_cluster();
  cluster.sync();
  constexpr int E4 = ROWS * TOK / 4;
  const int per = E4 / S;  // host guarantees divisibility
  const int q0 = s * per;
  for (int q = q0 + threadIdx.x; q < q0 + per; q += NTH) {
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int rk = 0; rk < S; rk++) {
      const float4* rp = reinterpret_cast<const float4*>(cluster.map_shared_rank(P, rk));
      float4 v = rp[q];
      a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    int r = (q * 4) / TOK, tl = (q * 4) % TOK;
    int row = row_base + r;
    float av[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
    for (int e = 0; e < 4; e++) {
      int tok = tl + e;
      if (tok < m) {
        if (OUTF32) reinterpret_cast<float*>(out)[(size_t)tok * N + row] = av[e];
        else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + row] = __float2bfloat16(av[e]);
      }
    }
  }
  cluster.sync();
}

// raw read bandwidth probe
__global__ void readbw_kernel(const uint4* __restrict__ p, size_t n, unsigned* __restrict__ sink) {
  unsigned acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x12345678u) sink[0] = acc;
}
void readbw(at::Tensor buf, at::Tensor sink, int64_t blocks, int64_t threads) {
  readbw_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(buf.data_ptr()), buf.numel() * buf.element_size() / 16, (unsigned*)sink.data_ptr());
}

template <int NJ, int WARPS, int STAGES, int KQ, int RT, bool F32>
static void launch(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, at::Tensor& ws, at::Tensor& cnt,
                   int N, int KA, int KX, int m, int S, int RPW) {
  int Ks = KA / S;
  int R = N / 16;
  int Y = R / (WARPS * RT);
  size_t smem = (size_t)STAGES * (16 * WARPS * RT * KQ * 2 + NJ * 8 * (KQ + 32) * 2);
  auto kern = skinny_kernel<NJ, WARPS, STAGES, KQ, RT, F32>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  TORCH_CHECK(((16 * WARPS * RT * NJ * 8 / 4) % S) == 0, "tile not divisible by S");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S, Y);
  cfg.blockDim = dim3(WARPS * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern,
      reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      out.data_ptr(), ws.data_ptr<float>(), cnt.data_ptr<int>(), N, KA, KX, m, Ks, RPW);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}

void skinny_c(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt,
            int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps,
            int64_t stages, int64_t kq) {
  bool f32 = out.scalar_type() == at::kFloat;
#define L(NJ_, W_, ST_, KQ_, RT_) \
  if (nj == NJ_ && warps == W_ && stages == ST_ && kq == KQ_ && RPW == RT_) { \
    TORCH_CHECK(!f32, "fp32 output not built"); \
    launch<NJ_, W_, ST_, KQ_, RT_, false>(W, x, out, ws, cnt, N, KA, KX, m, S, RPW); \
    return; }
L(1, 2, 4, 128, 1) L(1, 2, 6, 128, 1) L(2, 4, 3, 128, 1)
  TORCH_CHECK(false, "bad config");
}

}  // namespace kc

#undef L
#undef LL
#undef R
namespace kt {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t make_desc(const void* p) {
  uint32_t a = smem_u32(p);
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int parity) {
  asm volatile("{ .reg .pred p; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra WAIT_%=; }"
               :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cluster(uint64_t* b, int rank) {
  asm volatile("{ .reg .b32 ra; mapa.shared::cluster.u32 ra, %0, %1; mbarrier.arrive.shared::cluster.b64 _, [ra]; }"
               :: "r"(smem_u32(b)), "r"(rank) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tma2d_mc(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)), "h"(mask) : "memory");
}
__device__ __forceinline__ void wgmma_n8(float* d, uint64_t da, uint64_t db) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n16(float* d, uint64_t da, uint64_t db) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint64_t da, uint64_t db) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint64_t da, uint64_t db) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n256(float* d, uint64_t da, uint64_t db) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "l"(da), "l"(db));
}



// out[m, N] = x[m, KX..] @ W[N, KA]^T. grid (S, Y), cluster (S, C): S CTAs split K (DSMEM reduction), C CTAs with
// different row tiles share each X stage via TMA multicast. WGS consumer warpgroups (64 rows each) + 1 producer warp.
template <int NT, int WGS, int STAGES, int C, bool OUTF32, int RT>
__global__ void __launch_bounds__(WGS * 128 + 32)
wgt_kernel(const __grid_constant__ CUtensorMap mw, const __grid_constant__ CUtensorMap mx, void* __restrict__ out,
           int N, int KX, int m, int Ks) {
  constexpr int ROWS = 64 * WGS * RT;
  constexpr int WB = ROWS * 128;
  constexpr int XB = NT * 128;
  constexpr int SB = WB + XB;
  constexpr int XPART = NT / C;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * SB);
  uint64_t* empty = full + STAGES;
  const int tid = threadIdx.x;
  const int s = blockIdx.x, S = gridDim.x;
  const int cy = blockIdx.y % C;  // rank along the multicast dimension
  const int k0 = s * Ks;
  const int row_base = blockIdx.y * ROWS;
  const int kiters = Ks / 64;
  cg::cluster_group cluster = cg::this_cluster();
  if (tid == 0) {
    for (int i = 0; i < STAGES; i++) { mbar_init(full + i, 1); mbar_init(empty + i, WGS * C); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster.sync();
  const int wg = tid >> 7;
  if (wg == WGS) {  // producer warp
    if ((tid & 31) == 0) {
      uint16_t mask = 0;
      for (int y = 0; y < C; y++) mask |= (uint16_t)(1u << (s + y * S));
      for (int it = 0; it < kiters; it++) {
        int st = it % STAGES;
        if (it >= STAGES) mbar_wait(empty + st, ((it / STAGES) - 1) & 1);
        uint8_t* base = smem + st * SB;
        mbar_expect(full + st, SB);
        int kk = k0 + it * 64;
        tma2d(base, &mw, kk, row_base, full + st);
        int kx = kk % KX;
        if (C == 1) tma2d(base + WB, &mx, kx, 0, full + st);
        else tma2d_mc(base + WB + cy * XPART * 128, &mx, kx, cy * XPART, full + st, mask);
      }
    }
  } else {
    float d[RT][NT / 2];
#pragma unroll
    for (int q = 0; q < RT; q++)
#pragma unroll
      for (int i = 0; i < NT / 2; i++) d[q][i] = 0.f;
    auto release = [&](int st) {
      if ((tid & 127) == 0) {
        if (C == 1) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty + st)) : "memory");
        else for (int y = 0; y < C; y++) mbar_arrive_cluster(empty + st, s + y * S);
      }
    };
    for (int it = 0; it < kiters; it++) {
      int st = it % STAGES;
      mbar_wait(full + st, (it / STAGES) & 1);
      const uint8_t* base = smem + st * SB;
      uint64_t db = make_desc(base + WB);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int q = 0; q < RT; q++) {
        uint64_t da = make_desc(base + (wg * RT + q) * 64 * 128);
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
          if constexpr (NT == 8) wgmma_n8(d[q], da + 2 * kk, db + 2 * kk);
          else if constexpr (NT == 16) wgmma_n16(d[q], da + 2 * kk, db + 2 * kk);
          else if constexpr (NT == 32) wgmma_n32(d[q], da + 2 * kk, db + 2 * kk);
          else if constexpr (NT == 64) wgmma_n64(d[q], da + 2 * kk, db + 2 * kk);
          else if constexpr (NT == 128) wgmma_n128(d[q], da + 2 * kk, db + 2 * kk);
          else wgmma_n256(d[q], da + 2 * kk, db + 2 * kk);
        }
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (it > 0) release((it - 1) % STAGES);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    // stash accumulators for the epilogue in registers until the pipeline smem is free
    asm volatile("bar.sync 1, %0;" :: "r"(WGS * 128));
    constexpr int CW = (ROWS * NT * 4 > STAGES * SB) ? 64 : NT;
    float* P = reinterpret_cast<float*>(smem);
    const int wt = tid & 127, warp = wt >> 5, lane = tid & 31;
    const int lrow0 = warp * 16 + (lane >> 2);
    for (int c0 = 0; c0 < NT; c0 += CW) {
      if (c0 >= m) break;
#pragma unroll
      for (int q = 0; q < RT; q++)
#pragma unroll
      for (int i = 0; i < NT / 2; i++) {
        int col = (i >> 2) * 8 + (lane & 3) * 2 + (i & 1);
        int row = (wg * RT + q) * 64 + lrow0 + 8 * ((i >> 1) & 1);
        if (col >= c0 && col < c0 + CW) P[(col - c0) * ROWS + row] = d[q][i];
      }
      asm volatile("bar.sync 1, %0;" :: "r"(WGS * 128));
      if (S > 1) cluster.sync();  // all S partners have written P
      constexpr int E4 = ROWS * CW / 4;
      const int per = (E4 + S - 1) / S;
      const int q0 = s * per, q1 = min(E4, q0 + per);
      for (int q = q0 + tid; q < q1; q += WGS * 128) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int rk = 0; rk < S; rk++) {
          const float4* rp = reinterpret_cast<const float4*>(S > 1 ? cluster.map_shared_rank(P, rk + cy * S) : P);
          float4 v = rp[q];
          a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        int col = (q * 4) / ROWS + c0, r = (q * 4) % ROWS;
        if (col < m) {
          size_t o = (size_t)col * N + row_base + r;
          if (OUTF32) *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + o) = a;
          else {
            __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
            uint2 u; u.x = *reinterpret_cast<uint32_t*>(&lo); u.y = *reinterpret_cast<uint32_t*>(&hi);
            *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + o) = u;
          }
        }
      }
      if (S > 1) cluster.sync();
      else asm volatile("bar.sync 1, %0;" :: "r"(WGS * 128));
    }
  }
  if (wg == WGS && S > 1) {  // producer warp mirrors the epilogue's cluster barriers
    __syncwarp();
    constexpr int CW = (ROWS * NT * 4 > STAGES * SB) ? 64 : NT;
    for (int c0 = 0; c0 < NT && c0 < m; c0 += CW) { cluster.sync(); cluster.sync(); }
  }
  if (S * C > 1) cluster.sync();
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint64_t row_bytes, uint32_t box_rows) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode, "no cuTensorMapEncodeTiled");
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {row_bytes};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  return m;
}

template <int NT, int WGS, int STAGES, int C, bool F32, int RT>
static void launch(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int N, int KA, int KX, int m, int S) {
  constexpr int ROWS = 64 * WGS * RT;
  int Ks = KA / S;
  CUtensorMap mw = make_map(W.data_ptr(), N, KA, (uint64_t)KA * 2, ROWS);
  CUtensorMap mx = make_map(x.data_ptr(), m, KX, (uint64_t)KX * 2, NT / C);
  size_t smem = (size_t)STAGES * (ROWS * 128 + NT * 128) + 2048;
  auto kern = wgt_kernel<NT, WGS, STAGES, C, F32, RT>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S, N / ROWS);
  cfg.blockDim = dim3(WGS * 128 + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = C; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, mw, mx, out.data_ptr(), N, KX, m, Ks);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}

void wgemm(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S,
           int64_t nt, int64_t wgs, int64_t stages, int64_t c, int64_t rt) {
  bool f32 = out.scalar_type() == at::kFloat;
#define L(NT_, WG_, ST_, C_, RT_) \
  if (nt == NT_ && wgs == WG_ && stages == ST_ && c == C_ && rt == RT_) { \
    TORCH_CHECK(!f32, "fp32 output not built"); \
    launch<NT_, WG_, ST_, C_, false, RT_>(W, x, out, N, KA, KX, m, S); return; }
  L(32, 1, 16, 1, 1) L(32, 1, 6, 1, 1) L(128, 1, 8, 1, 1)
  TORCH_CHECK(false, "bad config");
}

__device__ __forceinline__ void red_add(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
// Router: out[m, 256] (fp32) = x[m, 8192] @ hi[256, 8192]^T + x @ lo^T, W = [hi | lo] as [256, 16384] bf16.
// grid (S, 4 row tiles of 64 experts, T token tiles of NT), cluster (S, 1, 1): each CTA covers K range [s*Ks, (s+1)*Ks)
// of the 8192 activation dims; one stage = hi box + lo box (64 x 64 k each) + one x box (NT x 64 k); per k16 two
// wgmmas (hi, lo) into one fp32 accumulator. Split-K partials reduced through distributed shared memory.
template <int NT, int STAGES, bool GL>
__global__ void __launch_bounds__(160)
rt_kernel(const __grid_constant__ CUtensorMap mw, const __grid_constant__ CUtensorMap mx, float* __restrict__ out, int m, int Ks,
          float* __restrict__ ws, int* __restrict__ cnt) {
  constexpr int WB = 64 * 128;
  constexpr int XB = NT * 128;
  constexpr int SB = 2 * WB + XB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * SB);
  uint64_t* empty = full + STAGES;
  const int tid = threadIdx.x;
  const int s = blockIdx.x, S = gridDim.x;
  const int row_base = blockIdx.y * 64;
  const int tok0 = blockIdx.z * NT;
  const int k0 = s * Ks;
  const int kiters = Ks / 64;
  cg::cluster_group cluster = cg::this_cluster();
  if (tid == 0) {
    for (int i = 0; i < STAGES; i++) { mbar_init(full + i, 1); mbar_init(empty + i, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int wg = tid >> 7;
  float d[NT / 2];
  if (wg == 1) {
    if ((tid & 31) == 0) {
      for (int it = 0; it < kiters; it++) {
        int st = it % STAGES;
        if (it >= STAGES) mbar_wait(empty + st, ((it / STAGES) - 1) & 1);
        uint8_t* base = smem + st * SB;
        mbar_expect(full + st, SB);
        int kk = k0 + it * 64;
        tma2d(base, &mw, kk, row_base, full + st);
        tma2d(base + WB, &mw, 8192 + kk, row_base, full + st);
        tma2d(base + 2 * WB, &mx, kk, tok0, full + st);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < NT / 2; i++) d[i] = 0.f;
    for (int it = 0; it < kiters; it++) {
      int st = it % STAGES;
      mbar_wait(full + st, (it / STAGES) & 1);
      const uint8_t* base = smem + st * SB;
      uint64_t dh = make_desc(base), dl = make_desc(base + WB), db = make_desc(base + 2 * WB);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        if constexpr (NT == 128) { wgmma_n128(d, dh + 2 * kk, db + 2 * kk); wgmma_n128(d, dl + 2 * kk, db + 2 * kk); }
        else if constexpr (NT == 64) { wgmma_n64(d, dh + 2 * kk, db + 2 * kk); wgmma_n64(d, dl + 2 * kk, db + 2 * kk); }
        else if constexpr (NT == 32) { wgmma_n32(d, dh + 2 * kk, db + 2 * kk); wgmma_n32(d, dl + 2 * kk, db + 2 * kk); }
        else if constexpr (NT == 16) { wgmma_n16(d, dh + 2 * kk, db + 2 * kk); wgmma_n16(d, dl + 2 * kk, db + 2 * kk); }
        else { wgmma_n256(d, dh + 2 * kk, db + 2 * kk); wgmma_n256(d, dl + 2 * kk, db + 2 * kk); }
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (it > 0 && tid == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty + (it - 1) % STAGES)) : "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    asm volatile("bar.sync 1, 128;" ::: "memory");
  }
  __syncthreads();
  if constexpr (GL) {
    // global split-K tail: add partials into ws (kept zeroed); the last CTA of this (row tile, token tile) writes out
    __shared__ int s_last;
    const int warp = (tid >> 5) & 3, lane = tid & 31;
    if (wg == 0) {
#pragma unroll
      for (int i = 0; i < NT / 2; i++) {
        int col = (i >> 2) * 8 + (lane & 3) * 2 + (i & 1);
        int row = warp * 16 + (lane >> 2) + 8 * ((i >> 1) & 1);
        if (tok0 + col < m) red_add(ws + (size_t)(tok0 + col) * 256 + row_base + row, d[i]);
      }
    }
    __threadfence();
    __syncthreads();
    const int ci = blockIdx.y + 4 * blockIdx.z;
    if (tid == 0) s_last = atomicAdd(cnt + ci, 1) == S - 1;
    __syncthreads();
    if (s_last) {
      __threadfence();
      const int ncol = min(NT, m - tok0);
      for (int q = tid; q < ncol * 16; q += 160) {
        int col = q >> 4, r = (q & 15) * 4;
        float4* p = reinterpret_cast<float4*>(ws + (size_t)(tok0 + col) * 256 + row_base + r);
        float4 v = __ldcg(p);
        *reinterpret_cast<float4*>(out + (size_t)(tok0 + col) * 256 + row_base + r) = v;
        __stcg(p, make_float4(0.f, 0.f, 0.f, 0.f));
      }
      if (tid == 0) cnt[ci] = 0;
    }
    return;
  }
  // epilogue in column passes of CW tokens: P[col][row] (64 rows)
  constexpr int CW = NT > 128 ? 128 : NT;
  float* P = reinterpret_cast<float*>(smem);
  const int warp = (tid >> 5) & 3, lane = tid & 31;
  for (int c0 = 0; c0 < NT; c0 += CW) {
    if (tok0 + c0 >= m) break;
    if (wg == 0) {
#pragma unroll
      for (int i = 0; i < NT / 2; i++) {
        int col = (i >> 2) * 8 + (lane & 3) * 2 + (i & 1);
        int row = warp * 16 + (lane >> 2) + 8 * ((i >> 1) & 1);
        if (col >= c0 && col < c0 + CW) P[(col - c0) * 64 + row] = d[i];
      }
    }
    if (S > 1) cluster.sync(); else __syncthreads();
    constexpr int E4 = 64 * CW / 4;
    const int per = (E4 + S - 1) / S;
    const int q0 = s * per, q1 = min(E4, q0 + per);
    for (int q = q0 + tid; q < q1; q += 160) {
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int rk = 0; rk < S; rk++) {
        const float4* rp = reinterpret_cast<const float4*>(S > 1 ? cluster.map_shared_rank(P, rk) : P);
        float4 v = rp[q];
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
      }
      int col = (q * 4) / 64 + c0, r = (q * 4) % 64;
      if (tok0 + col < m) *reinterpret_cast<float4*>(out + (size_t)(tok0 + col) * 256 + row_base + r) = a;
    }
    if (S > 1) cluster.sync(); else __syncthreads();
  }
}

template <int NT, int STAGES, bool GL>
static void rt_launch(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int m, int S, at::Tensor& ws, at::Tensor& cnt) {
  CUtensorMap mw = make_map(W.data_ptr(), 256, 16384, 16384 * 2, 64);
  CUtensorMap mx = make_map(x.data_ptr(), m, 8192, 8192 * 2, NT);
  size_t smem = (size_t)STAGES * (2 * 64 * 128 + NT * 128) + 2048;
  if ((size_t)64 * (NT > 128 ? 128 : NT) * 4 + 1024 > smem) smem = (size_t)64 * 128 * 4 + 2048;
  auto kern = rt_kernel<NT, STAGES, GL>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S, 4, (m + NT - 1) / NT);
  cfg.blockDim = dim3(160);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = GL ? 1 : S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, mw, mx, out.data_ptr<float>(), m, 8192 / S, ws.data_ptr<float>(), cnt.data_ptr<int>());
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}

void router(at::Tensor W, at::Tensor x, at::Tensor out, int64_t m, int64_t S, int64_t nt, int64_t stages, at::Tensor ws, at::Tensor cnt, int64_t gl) {
#define R(NT_, ST_) if (nt == NT_ && stages == ST_) { if (gl) return rt_launch<NT_, ST_, true>(W, x, out, m, S, ws, cnt); return rt_launch<NT_, ST_, false>(W, x, out, m, S, ws, cnt); }
  if (gl && nt == 16 && stages == 4) return rt_launch<16, 4, true>(W, x, out, m, S, ws, cnt);
  if (gl && nt == 16 && stages == 8) return rt_launch<16, 8, true>(W, x, out, m, S, ws, cnt);
  if (gl && nt == 32 && stages == 8) return rt_launch<32, 8, true>(W, x, out, m, S, ws, cnt);
  if (!gl && nt == 64 && stages == 6) return rt_launch<64, 6, false>(W, x, out, m, S, ws, cnt);
  if (!gl && nt == 128 && stages == 6) return rt_launch<128, 6, false>(W, x, out, m, S, ws, cnt);
  TORCH_CHECK(false, "bad router config");
}

}  // namespace kt

namespace kr {


__device__ __forceinline__ float2 bf2f(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ float dot8(uint4 w, const float* xf) {
  float2 a = bf2f(w.x), b = bf2f(w.y), c = bf2f(w.z), d = bf2f(w.w);
  float s = a.x * xf[0];
  s = fmaf(a.y, xf[1], s); s = fmaf(b.x, xf[2], s); s = fmaf(b.y, xf[3], s);
  s = fmaf(c.x, xf[4], s); s = fmaf(c.y, xf[5], s); s = fmaf(d.x, xf[6], s); s = fmaf(d.y, xf[7], s);
  return s;
}
// K-slice per unit = 1024 weights (2 KB): 4 x 16 B per lane. XK: x length (x index = k % XK, router hi|lo).
template <int R, int Q, bool F32OUT, int UN>
__global__ void __launch_bounds__(256, 1) rp1_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                      void* __restrict__ out, int K, int XK) {
  constexpr int QW = (Q >= 8) ? Q / 8 : 1;        // K-slices per warp
  constexpr int RG = (Q >= 8) ? 1 : 8 / Q;        // row groups (warps sharing a slice)
  __shared__ float red[R][Q];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row0 = blockIdx.x * R;
  const int rg = (Q >= 8) ? 0 : warp / Q;
#pragma unroll
  for (int qi = 0; qi < QW; qi++) {
    const int q = (Q >= 8) ? warp + 8 * qi : warp % Q;
    // this lane's 8 x chunks: k = q*1024 + (lane + 32 j) * 8
    float xf[4][8];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int k = (q * 1024 + (lane + 32 * j) * 8) % XK;
      uint4 xv = *reinterpret_cast<const uint4*>(x + k);
      float2 a = bf2f(xv.x), b = bf2f(xv.y), c = bf2f(xv.z), d = bf2f(xv.w);
      xf[j][0] = a.x; xf[j][1] = a.y; xf[j][2] = b.x; xf[j][3] = b.y;
      xf[j][4] = c.x; xf[j][5] = c.y; xf[j][6] = d.x; xf[j][7] = d.y;
    }
    constexpr int NR = R / RG;
#pragma unroll 1
    for (int r0 = 0; r0 < NR; r0 += UN) {
      uint4 wv[UN][4];
#pragma unroll
      for (int u = 0; u < UN; u++) {
        const int r = rg + min(r0 + u, NR - 1) * RG;
        const uint4* src = reinterpret_cast<const uint4*>(W + (size_t)(row0 + r) * K + q * 1024) + lane;
#pragma unroll
        for (int j = 0; j < 4; j++) wv[u][j] = ldg_stream(src + 32 * j);
      }
#pragma unroll
      for (int u = 0; u < UN; u++) {
        if (r0 + u >= NR) break;
        const int r = rg + (r0 + u) * RG;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) s += dot8(wv[u][j], xf[j]);
#pragma unroll
        for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
        if (lane == 0) red[r][q] = s;
      }
    }
    if (false) for (int ri = 0; ri < NR; ri++) {
      const int r = rg + ri * RG;
      const uint4* src = reinterpret_cast<const uint4*>(W + (size_t)(row0 + r) * K + q * 1024) + lane;
      uint4 wv[4];
#pragma unroll
      for (int j = 0; j < 4; j++) wv[j] = ldg_stream(src + 32 * j);
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) s += dot8(wv[j], xf[j]);
#pragma unroll
      for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
      if (lane == 0) red[r][q] = s;
    }
  }
  __syncthreads();
  for (int r = threadIdx.x; r < R; r += 256) {
    float s = 0.f;
#pragma unroll
    for (int q = 0; q < Q; q++) s += red[r][q];
    if (F32OUT) reinterpret_cast<float*>(out)[row0 + r] = s;
    else reinterpret_cast<__nv_bfloat16*>(out)[row0 + r] = __float2bfloat16(s);
  }
}

void rp1(at::Tensor W, at::Tensor x, at::Tensor out, int64_t n, int64_t K, int64_t XK, int64_t R, int64_t UNR) {
  auto st = at::cuda::getCurrentCUDAStream();
  const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(W.data_ptr());
  const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  int Q = K / 1024;
  dim3 grid(n / R);
#define L1(RR, QQ, F, U) if (R == RR && Q == QQ && UNR == U && (out.scalar_type() == at::kFloat) == F) { rp1_kernel<RR, QQ, F, U><<<grid, 256, 0, st>>>(w, xp, out.data_ptr(), K, XK); return; }
#define L(RR, QQ, F) L1(RR, QQ, F, 2) L1(RR, QQ, F, 4) L1(RR, QQ, F, 6) L1(RR, QQ, F, 9)
  L(18, 8, false) L(32, 8, false) L(64, 1, false) L(8, 4, false) L(16, 8, false) L(2, 16, true) L(4, 16, true)
  TORCH_CHECK(false, "no rp1 config");
}
}  // namespace kr
namespace zr {
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ uint32_t lopf2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r; asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];"
                        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint2 ldt(const void* p) {
  uint2 r; asm volatile("ld.global.nc.v2.u32 {%0,%1},[%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
__device__ __forceinline__ uint4 ldx(const void* p) {
  uint4 r; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }

struct Blk { uint4 lo[4]; uint4 cd[2]; uint2 tg, th; };
__device__ __forceinline__ void ldblk(Blk& b, const uint8_t* p, int lane, int g) {
#pragma unroll
  for (int j = 0; j < 4; j++) b.lo[j] = ldw(p + j * 512 + lane * 16);
#pragma unroll
  for (int j = 0; j < 2; j++) b.cd[j] = ldw(p + 2048 + j * 512 + lane * 16);
  b.tg = ldt(p + 3072 + g * 8);
  b.th = ldt(p + 3072 + 64 + g * 8);
}

template <int NJ, int MODE>
__device__ __forceinline__ void consume(const Blk& b, const uint4 (&xb)[4][NJ], float (&acc)[NJ][4]) {
#pragma unroll
  for (int p = 0; p < 4; p++) {
    const uint4 cw = b.cd[p >> 1];
#pragma unroll
    for (int f = 0; f < 2; f++) {
      const uint32_t L0 = f ? b.lo[p].z : b.lo[p].x, L1 = f ? b.lo[p].w : b.lo[p].y;
      const uint32_t C = (p & 1) ? (f ? cw.w : cw.z) : (f ? cw.y : cw.x);
      uint32_t a0, a1, a2, a3;
      if (MODE == 0) {
        const uint32_t ch = C >> 16;
        const uint32_t mg = prmt(b.tg.x, b.tg.y, C & 0x7777u), mh = prmt(b.th.x, b.th.y, ch & 0x7777u);
        const uint32_t pg = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, C), ph = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, ch);
        const uint32_t hg = lopf2(mg, pg << 1, 0x80808080u), hh = lopf2(mh, ph << 1, 0x80808080u);
        a0 = prmt(L0, hg, 0x5140); a2 = prmt(L0, hg, 0x7362);
        a1 = prmt(L1, hh, 0x5140); a3 = prmt(L1, hh, 0x7362);
      } else {
        a0 = L0; a1 = L1; a2 = C; a3 = b.tg.x;
      }
#pragma unroll
      for (int j = 0; j < NJ; j++) mma(acc[j], a0, a1, a2, a3, f ? xb[p][j].z : xb[p][j].x, f ? xb[p][j].w : xb[p][j].y);
    }
  }
}

template <int NJ, int RT, int UK, int MODE>
__global__ void __launch_bounds__(256, 1) zr_kernel(const uint8_t* __restrict__ Wc, const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out, const int* __restrict__ fptr, const int* __restrict__ fpos,
    const float* __restrict__ fval, int N, int K, int m) {
  extern __shared__ float red[];  // [8 warps][RT*16 rows][8*NJ n]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int KB = K / 128, T0 = blockIdx.x * RT;
  int fb[RT], fe[RT];
#pragma unroll
  for (int r = 0; r < RT; r++) { fb[r] = __ldg(fptr + T0 + r); fe[r] = __ldg(fptr + T0 + r + 1); }
  float acc[RT][NJ][4];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  for (int kb0 = warp; kb0 < KB; kb0 += 8 * UK) {
    Blk b[UK][RT];
    uint4 xb[UK][4][NJ];
#pragma unroll
    for (int u = 0; u < UK; u++) {
      const int kb = min(kb0 + 8 * u, KB - 1);
#pragma unroll
      for (int r = 0; r < RT; r++) ldblk(b[u][r], Wc + ((size_t)(T0 + r) * KB + kb) * 3200, lane, g);
#pragma unroll
      for (int p = 0; p < 4; p++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          const int n = 8 * j + g;
          xb[u][p][j] = n < m ? ldx(x + (size_t)n * K + kb * 128 + 32 * p + 8 * t) : make_uint4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int u = 0; u < UK; u++) {
      if (kb0 + 8 * u < KB) {
#pragma unroll
        for (int r = 0; r < RT; r++) consume<NJ, MODE>(b[u][r], xb[u], acc[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RT; r++) {  // exact fixups: acc += x*w_true - x*w_coded; entries (row in tile << 13 | k)
    for (int e = fb[r]; e < fe[r]; e++) {
      const int pos = __ldg(fpos + e), rr = pos >> 13, k = pos & 8191;
      if (((k >> 7) & 7) != warp || (rr & 7) != g) continue;
      const float wv = __ldg(fval + 2 * e), cv = __ldg(fval + 2 * e + 1);
      const int h = rr >> 3;
#pragma unroll
      for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int c = 0; c < 2; c++) {
          const int n = 8 * j + 2 * t + c;
          if (n < m) {
            const float xv = __bfloat162float(x[(size_t)n * K + k]);
            acc[r][j][2 * h + c] = fmaf(xv, wv, fmaf(-xv, cv, acc[r][j][2 * h + c]));
          }
        }
    }
  }
  constexpr int R = RT * 16, NN = 8 * NJ;
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int c = 0; c < 2; c++) red[(warp * R + r * 16 + g + 8 * h) * NN + 8 * j + 2 * t + c] = acc[r][j][2 * h + c];
  __syncthreads();
  for (int i = threadIdx.x; i < R * m; i += 256) {
    const int n = i / R, rr = i - n * R;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) s += red[(w * R + rr) * NN + n];
    out[(size_t)n * N + T0 * 16 + rr] = __float2bfloat16(s);
  }
}

template <int NJ, int RT, int UK, int MODE>
void launch(const at::Tensor& Wc, const at::Tensor& x, at::Tensor& out, const at::Tensor& fptr, const at::Tensor& fpos,
            const at::Tensor& fval, int N, int K, int m) {
  const int smem = 8 * RT * 16 * 8 * NJ * 4;
  auto fn = zr_kernel<NJ, RT, UK, MODE>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); attr = true; }
  fn<<<N / 16 / RT, 256, smem, at::cuda::getCurrentCUDAStream()>>>(Wc.data_ptr<uint8_t>(),
      (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), fptr.data_ptr<int>(), fpos.data_ptr<int>(),
      fval.data_ptr<float>(), N, K, m);
}
}  // namespace zr

void zrg(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval,
         int64_t N, int64_t K, int64_t m, int64_t UK) {
  const int NJ = m <= 8 ? 1 : 2;
  TORCH_CHECK(m <= 16 && N % 16 == 0 && K % 128 == 0 && K <= 8192, "zrg shape");
  if (NJ == 1 && UK == 1) { zr::launch<1, 1, 1, 0>(Wc, x, out, fptr, fpos, fval, N, K, m); return; }
  if (NJ == 1 && UK == 4) { zr::launch<1, 1, 4, 0>(Wc, x, out, fptr, fpos, fval, N, K, m); return; }
  if (NJ == 2 && UK == 1) { zr::launch<2, 1, 1, 0>(Wc, x, out, fptr, fpos, fval, N, K, m); return; }
  TORCH_CHECK(false, "no zrg config");
}

void skinny_g(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt, int64_t N, int64_t KA, int64_t KX,
              int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps, int64_t stages, int64_t kq) {
  kg::skinny_g(W, x, out, ws, cnt, N, KA, KX, m, S, RPW, nj, warps, stages, kq);
}
void skinny_c(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt, int64_t N, int64_t KA, int64_t KX,
              int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps, int64_t stages, int64_t kq) {
  kc::skinny_c(W, x, out, ws, cnt, N, KA, KX, m, S, RPW, nj, warps, stages, kq);
}
void wgemm(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S,
           int64_t nt, int64_t wgs, int64_t stages, int64_t c, int64_t rt) {
  kt::wgemm(W, x, out, N, KA, KX, m, S, nt, wgs, stages, c, rt);
}
void router(at::Tensor W, at::Tensor x, at::Tensor out, int64_t m, int64_t S, int64_t nt, int64_t stages, at::Tensor ws,
            at::Tensor cnt, int64_t gl) {
  kt::router(W, x, out, m, S, nt, stages, ws, cnt, gl);
}
void rp1(at::Tensor W, at::Tensor x, at::Tensor out, int64_t n, int64_t K, int64_t XK, int64_t R, int64_t UNR) {
  kr::rp1(W, x, out, n, K, XK, R, UNR);
}

namespace rq {
__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint4 ldx(const void* p) {
  uint4 r; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void st_cluster(uint32_t a, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }

// Wp: [RG][S][8 warps][KW][AT][2 (hi, lo)][32 lanes] x 16 B. AT 16-row tiles per CTA, NJ 8-token tiles, KW 32-k steps per warp.
template <int AT, int NJ, int KW, int XPF, int TAIL>
__global__ void __launch_bounds__(256, 1) rq_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int m) {
  constexpr int E = AT * 8 * NJ * 8;  // CTA partial entries: (token, row) pairs
  __shared__ __align__(16) float red[8][E];
  __shared__ __align__(16) float inbox[E];  // [source rank][E/S owned entries]: S sources x E/S = E floats
  __shared__ __align__(8) uint64_t inbar;   // TAIL >= 1: completes when all E*4 inbox bytes have landed (st.async complete_tx)
  const int s = blockIdx.x, S = gridDim.x, rg = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  if (TAIL && S > 1 && threadIdx.x == 0) {  // init before the entry arrive: a peer's wait then implies our inbar is live
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(&inbar)));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(&inbar)), "r"(E * 4) : "memory");
  }
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int kw0 = s * (8192 / S) + warp * (KW * 32);
  const uint4* wp = Wp + ((((size_t)rg * S + s) * 8 + warp) * KW) * (AT * 64) + lane;
  uint4 wv[KW][AT][2];
#pragma unroll
  for (int i = 0; i < KW; i++)
#pragma unroll
    for (int a = 0; a < AT; a++) {
      wv[i][a][0] = ldw(wp + ((i * AT + a) * 2 + 0) * 32);
      wv[i][a][1] = ldw(wp + ((i * AT + a) * 2 + 1) * 32);
    }
  float acc[AT][NJ][4];
#pragma unroll
  for (int a = 0; a < AT; a++)
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
  uint4 xa[XPF ? KW : 1][NJ];
  if (XPF) {
#pragma unroll
    for (int i = 0; i < KW; i++)
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        const int n = 8 * j + g;
        xa[XPF ? i : 0][j] = n < m ? ldx(x + (size_t)n * 8192 + kw0 + 32 * i + 8 * t) : make_uint4(0u, 0u, 0u, 0u);
      }
  }
#pragma unroll
  for (int i = 0; i < KW; i++) {
    uint4 xv[NJ];
#pragma unroll
    for (int j = 0; j < NJ; j++) {
      const int n = 8 * j + g;
      if (XPF) xv[j] = xa[XPF ? i : 0][j];
      else xv[j] = n < m ? ldx(x + (size_t)n * 8192 + kw0 + 32 * i + 8 * t) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int a = 0; a < AT; a++)
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        mma(acc[a][j], wv[i][a][0].x, wv[i][a][1].x, wv[i][a][0].y, wv[i][a][1].y, xv[j].x, xv[j].y);
        mma(acc[a][j], wv[i][a][0].z, wv[i][a][1].z, wv[i][a][0].w, wv[i][a][1].w, xv[j].z, xv[j].w);
      }
  }
  // hi + lo (lane-local), entry e = token * (8*AT) + row
#pragma unroll
  for (int a = 0; a < AT; a++)
#pragma unroll
    for (int j = 0; j < NJ; j++) {
      const int n0 = 8 * j + 2 * t, r = 8 * a + g;
      red[warp][n0 * (8 * AT) + r] = acc[a][j][0] + acc[a][j][2];
      red[warp][(n0 + 1) * (8 * AT) + r] = acc[a][j][1] + acc[a][j][3];
    }
  __syncthreads();
  const int per = E / S;  // entries owned by each rank of the cluster
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // all peers started: DSMEM is safe
  if (TAIL == 2 && S > 1) {  // 4 consecutive entries per thread (same owner: per % 4 == 0), one 16-B st.async each
    for (int e = 4 * threadIdx.x; e < E; e += 1024) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < 8; w++) {
        const float4 q = *reinterpret_cast<const float4*>(&red[w][e]);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
      }
      const int owner = e / per;
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(mapa(su32(&inbox[s * per + (e - owner * per)]), owner)), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w),
                      "r"(mapa(su32(&inbar), owner)) : "memory");
    }
  }
  for (int e = threadIdx.x; e < (TAIL == 2 && S > 1 ? 0 : E); e += 256) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) v += red[w][e];
    const int owner = e / per;
    if (S > 1 && TAIL) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                                    :: "r"(mapa(su32(&inbox[s * per + (e - owner * per)]), owner)), "f"(v), "r"(mapa(su32(&inbar), owner)) : "memory");
    else if (S > 1) st_cluster(mapa(su32(&inbox[s * per + (e - owner * per)]), owner), v);
    else inbox[e] = v;
  }
  if (S > 1 && TAIL) {  // own inbox complete: every peer's slice landed and nobody writes our smem afterwards
    asm volatile("{ .reg .pred p; IW_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra IW_%=; }"
                 :: "r"(su32(&inbar)) : "memory");
  } else if (S > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    __syncthreads();
  }
  for (int q = threadIdx.x; q < per; q += 256) {
    float v = 0.f;
    for (int src = 0; src < S; src++) v += inbox[src * per + q];
    const int e = s * per + q, n = e / (8 * AT), r = e % (8 * AT);
    if (n < m) out[(size_t)n * 256 + rg * 8 * AT + r] = v;
  }
}

template <int AT, int NJ, int KW, int XPF, int TAIL>
static void launch(const at::Tensor& Wp, const at::Tensor& x, at::Tensor& out, int m, int S) {
  auto kern = rq_kernel<AT, NJ, KW, XPF, TAIL>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); attr = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S, 256 / (8 * AT));
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)Wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
                                     out.data_ptr<float>(), m);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
}  // namespace rq

void rqgemm(at::Tensor Wp, at::Tensor x, at::Tensor out, int64_t m, int64_t S, int64_t AT, int64_t NJ, int64_t XPF) {
  TORCH_CHECK(x.is_contiguous() && x.size(1) == 8192 && (x.data_ptr<at::BFloat16>() != nullptr) && ((uintptr_t)x.data_ptr() % 16 == 0), "rq x");
  TORCH_CHECK(m <= 8 * NJ && 256 % (8 * AT) == 0 && (256 / (8 * AT)) * S <= 1024, "rq cfg");
  const int KW = 8192 / ((int)S * 256);
#define RQ(at_, nj_, kw_, xp_, tl_) if (AT == at_ && NJ == nj_ && KW == kw_ && XPF == xp_) { TORCH_CHECK(tl_ != 2 || ((at_ * 64 * nj_) / S) % 4 == 0, "rq tail"); rq::launch<at_, nj_, kw_, xp_, tl_>(Wp, x, out, (int)m, (int)S); return; }
  RQ(1, 1, 4, 1, 2) RQ(2, 1, 4, 1, 2) RQ(2, 2, 4, 1, 2)
  TORCH_CHECK(false, "no rq config");
}
namespace rtp {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t make_desc(const void* p) {
  uint32_t a = smem_u32(p);
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, int parity) {
  asm volatile("{ .reg .pred p; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra WAIT_%=; }" :: "r"(smem_u32(b)), "r"(parity) : "memory"); }
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void wgmma_n32(float* d, uint64_t da, uint64_t db) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint64_t da, uint64_t db) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}

template <int NT, int STAGES, int S, int TAIL>
__global__ void __launch_bounds__(160)
rtp_kernel(const __grid_constant__ CUtensorMap mw, const __grid_constant__ CUtensorMap mx, float* __restrict__ out, int m, int Ks) {
  constexpr int WB = 64 * 128, XB = NT * 128, SB = 2 * WB + XB, CPO = NT / S;
  static_assert(CPO >= 2 && CPO % 2 == 0, "cols per owner");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);  // stays a __shared__ address (LS)
  float* inbox = reinterpret_cast<float*>(smem + STAGES * SB);  // [S][64][CPO]
  uint64_t* full = reinterpret_cast<uint64_t*>(inbox + 64 * NT);
  uint64_t* empty = full + STAGES;
  uint64_t* inbar = empty + STAGES;  // TAIL 1: completes when all S * 64 * CPO * 4 inbox bytes have landed
  const int tid = threadIdx.x;
  const int s = blockIdx.x;
  const int row_base = blockIdx.y * 64;
  const int tok0 = blockIdx.z * NT;
  const int k0 = s * Ks;
  const int kiters = Ks / 64;
  if (!TAIL) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int wg = tid >> 7;
  if (TAIL) {  // peers signal our inbar remotely: init it before our entry arrive (CUTLASS order init, fence, arrive)
    if (tid == 128) {
      mbar_init(inbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect(inbar, S * 64 * CPO * 4);
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  if (tid == 128) {
    for (int i = 0; i < STAGES; i++) { mbar_init(full + i, 1); mbar_init(empty + i, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int it = 0; it < STAGES && it < kiters; it++) {  // first stages before the CTA barrier
      uint8_t* base = smem + it * SB;
      mbar_expect(full + it, SB);
      const int kk = k0 + it * 64;
      tma2d(base, &mw, kk, row_base, full + it);
      tma2d(base + WB, &mw, 8192 + kk, row_base, full + it);
      tma2d(base + 2 * WB, &mx, kk, tok0, full + it);
    }
  }
  __syncthreads();
  float d[NT / 2];
  if (wg == 1) {
    if (tid == 128) {
      for (int it = STAGES; it < kiters; it++) {
        const int st = it % STAGES;
        mbar_wait(empty + st, ((it / STAGES) - 1) & 1);
        uint8_t* base = smem + st * SB;
        mbar_expect(full + st, SB);
        const int kk = k0 + it * 64;
        tma2d(base, &mw, kk, row_base, full + st);
        tma2d(base + WB, &mw, 8192 + kk, row_base, full + st);
        tma2d(base + 2 * WB, &mx, kk, tok0, full + st);
      }
    }
    __syncwarp();
  } else {
#pragma unroll
    for (int i = 0; i < NT / 2; i++) d[i] = 0.f;
    for (int it = 0; it < kiters; it++) {
      const int st = it % STAGES;
      mbar_wait(full + st, (it / STAGES) & 1);
      const uint8_t* base = smem + st * SB;
      const uint64_t dh = make_desc(base), dl = make_desc(base + WB), db = make_desc(base + 2 * WB);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        if constexpr (NT == 128) { wgmma_n128(d, dh + 2 * kk, db + 2 * kk); wgmma_n128(d, dl + 2 * kk, db + 2 * kk); }
        else if constexpr (NT == 64) { wgmma_n64(d, dh + 2 * kk, db + 2 * kk); wgmma_n64(d, dl + 2 * kk, db + 2 * kk); }
        else { wgmma_n32(d, dh + 2 * kk, db + 2 * kk); wgmma_n32(d, dl + 2 * kk, db + 2 * kk); }
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (it > 0 && tid == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty + (it - 1) % STAGES)) : "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every peer has started: its inbox is live
  if (wg == 0) {
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int i = 0; i < NT / 2; i += 2) {
      const int c0 = (i >> 2) * 8 + (lane & 3) * 2;
      const int row = warp * 16 + (lane >> 2) + 8 * ((i >> 1) & 1);
      const int owner = c0 / CPO, lc = c0 - owner * CPO;
      const uint32_t a = mapa(smem_u32(inbox + ((s * 64 + row) * CPO + lc)), owner);
      if (TAIL) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                             :: "r"(a), "f"(d[i]), "f"(d[i + 1]), "r"(mapa(smem_u32(inbar), owner)) : "memory");
      else asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(d[i]), "f"(d[i + 1]) : "memory");
    }
  }
  if (TAIL) {  // own inbox complete = every peer's slice landed; nobody writes this CTA's smem afterwards
    asm volatile("{ .reg .pred p; IW_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra IW_%=; }"
                 :: "r"(smem_u32(inbar)) : "memory");
  } else {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
  for (int idx = tid; idx < 64 * CPO; idx += 160) {
    const int row = idx / CPO, lc = idx - row * CPO;
    float v = 0.f;
#pragma unroll
    for (int src = 0; src < S; src++) v += inbox[(src * 64 + row) * CPO + lc];
    const int tok = tok0 + s * CPO + lc;
    if (tok < m) out[(size_t)tok * 256 + row_base + row] = v;
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint64_t row_bytes, uint32_t box_rows) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode, "no cuTensorMapEncodeTiled");
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {row_bytes};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  return mp;
}

template <int NT, int STAGES, int S, int TAIL>
static void launch(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int m) {
  CUtensorMap mw = make_map(W.data_ptr(), 256, 16384, 16384 * 2, 64);
  CUtensorMap mx = make_map(x.data_ptr(), m, 8192, 8192 * 2, NT);
  const size_t smem = (size_t)STAGES * (2 * 64 * 128 + NT * 128) + 64 * NT * 4 + 16 * STAGES + 8 + 1024;
  auto kern = rtp_kernel<NT, STAGES, S, TAIL>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  TORCH_CHECK(smem <= 227 * 1024 && (8192 / S) % 64 == 0, "rtp cfg");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S, 4, (m + NT - 1) / NT);
  cfg.blockDim = dim3(160);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, mw, mx, out.data_ptr<float>(), m, 8192 / S);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
}  // namespace rtp

void rtpgemm(at::Tensor W, at::Tensor x, at::Tensor out, int64_t m, int64_t NT, int64_t STAGES, int64_t S) {
  TORCH_CHECK(x.is_contiguous() && x.size(1) == 8192 && ((uintptr_t)x.data_ptr() % 16 == 0), "rtp x");
#define RP(nt, st, s) if (NT == nt && STAGES == st && S == s) { rtp::launch<nt, st, s, (nt <= 64 ? 1 : 0)>(W, x, out, (int)m); return; }
  RP(32, 4, 16) RP(64, 6, 16) RP(128, 5, 16) RP(128, 6, 8)
  TORCH_CHECK(false, "no rtp config");
}
namespace pg4 {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t make_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint32_t b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t b, int par) {
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }" :: "r"(b), "r"(par) : "memory"); }
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory"); }
__device__ __forceinline__ void tma2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory"); }
__device__ __forceinline__ void mbar_arrive_rank(uint32_t b, int rank) {
  asm volatile("{ .reg .b32 ra; mapa.shared::cluster.u32 ra, %0, %1; mbarrier.arrive.shared::cluster.b64 _, [ra]; }" :: "r"(b), "r"(rank) : "memory"); }
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, int bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ void bulk_s2g(void* dst, uint32_t src, int bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes) : "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}

// smem map (from a 1024-aligned base): W ring [WST][WB] | x ring [XST][XB] | inbox (S>1) [S][CPOM][BN] f32 | barriers.
// Staging P [NT][PS] f32 and bf16 output tile Q [NT][BN] reuse the W + x rings (contiguous) after the mainloop (own CTA only).
template <int WGS, int NT, int WST, int XST, int EPI, int MODE, int C>
__global__ void __launch_bounds__(WGS * 128 + 64, 1)
pg4_kernel(const __grid_constant__ CUtensorMap mx, const uint8_t* __restrict__ Wp, __nv_bfloat16* __restrict__ out,
           int N, int K, int m, unsigned long long* __restrict__ dbg) {
  static_assert(NT == 128, "NT");
  constexpr int BN = 64 * WGS, WB = BN * 128, XB = NT * 128, NTH = WGS * 128 + 64, PS = BN + 4;
  static_assert(NT * PS * 4 + (EPI == 2 ? NT * BN * 2 : 0) <= WST * WB + XST * XB, "staging must fit in the W + x rings");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);  // stays a __shared__ address
  unsigned long long T0 = 0, T1 = 0, T3 = 0;
  if (dbg && threadIdx.x == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(T0));
  const int S = gridDim.x, s = blockIdx.x, r = blockIdx.y, tok0 = blockIdx.z * NT;
  const int KB = K / 64, kb0 = s * KB / S, kb1 = (s + 1) * KB / S, kiters = kb1 - kb0;
  const int row_base = r * BN;
  const int CPOM = (NT + S - 1) / S;
  uint8_t* wring = smem;
  uint8_t* xring = smem + WST * WB;
  float* inbox = reinterpret_cast<float*>(xring + XST * XB);
  const int inbox_bytes = S > 1 ? S * CPOM * BN * 4 : 0;
  uint64_t* bars = reinterpret_cast<uint64_t*>(xring + XST * XB + inbox_bytes);
  uint64_t *fw = bars, *ew = bars + WST, *fx = bars + 2 * WST, *ex = bars + 2 * WST + XST;
  const int tid = threadIdx.x, wg = tid >> 7;
  constexpr bool CL = true;  // every launch is a cluster launch (dims (S, C, 1)); S == 1 && C == 1 is a 1-CTA cluster
  const int cy = blockIdx.y % C;  // rank inside the x multicast group (same K range, consecutive row tiles)
  // A1 (cluster arrive) comes after barrier init + __syncthreads below, so a peer's W1 implies our mbarriers are initialized.
  const uint8_t* wsrc = Wp + ((size_t)r * KB + kb0) * WB;

  if (tid == WGS * 128) {  // W producer thread also initializes every barrier, then issues its first slots
    for (int i = 0; i < WST; i++) { mbar_init(su32(fw + i), 1); mbar_init(su32(ew + i), WGS); }
    for (int i = 0; i < XST; i++) { mbar_init(su32(fx + i), 1); mbar_init(su32(ex + i), WGS * C); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int it = 0; it < WST && it < kiters; it++) {
      mbar_expect(su32(fw + it), WB); bulk_g2s(su32(wring + it * WB), wsrc + (size_t)it * WB, WB, su32(fw + it));
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // A1: our barriers are initialized (fence.mbarrier_init above)
  float d[NT / 2];
  if (tid >= WGS * 128) {
    if (tid == WGS * 128) {
      for (int it = WST; it < kiters; it++) {
        const int sl = it % WST;
        mbar_wait(su32(ew + sl), ((it / WST) - 1) & 1);
        mbar_expect(su32(fw + sl), WB); bulk_g2s(su32(wring + sl * WB), wsrc + (size_t)it * WB, WB, su32(fw + sl));
      }
    }
    __syncwarp();
    if (tid >= WGS * 128 + 32) {  // x-producer warp: wait until every peer of the multicast group has initialized its barriers
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // W1 (x-producer warp)
      if (tid == WGS * 128 + 32 && MODE != 4) {
        uint16_t mask = 0;
        for (int y = 0; y < C; y++) mask |= (uint16_t)(1u << (s + y * S));
        for (int it = 0; it < kiters; it++) {
          const int sl = it % XST;
          if (it >= XST) mbar_wait(su32(ex + sl), ((it / XST) - 1) & 1);
          mbar_expect(su32(fx + sl), XB);
          if (C == 1) tma2d(su32(xring + sl * XB), &mx, (kb0 + it) * 64, tok0, su32(fx + sl));
          else tma2d_mc(su32(xring + sl * XB + cy * (XB / C)), &mx, (kb0 + it) * 64, tok0 + cy * (NT / C), su32(fx + sl), mask);
        }
      }
      __syncwarp();
    }
  } else {
#pragma unroll
    for (int i = 0; i < NT / 2; i++) d[i] = 0.f;
    for (int it = 0; it < kiters; it++) {
      const int sw = it % WST, sx = it % XST;
      mbar_wait(su32(fw + sw), (it / WST) & 1);
      if (MODE == 0) {
        mbar_wait(su32(fx + sx), (it / XST) & 1);
        const uint64_t da = make_desc(su32(wring + sw * WB + wg * 8192)), db = make_desc(su32(xring + sx * XB));
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int kk = 0; kk < 4; kk++) wgmma_n128(d, da + 2 * kk, db + 2 * kk);
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        if (it > 0 && (tid & 127) == 0) {
          mbar_arrive(su32(ew + (it - 1) % WST));
          for (int y = 0; y < C; y++) mbar_arrive_rank(su32(ex + (it - 1) % XST), s + y * S);
        }
      } else if (MODE == 6) {
        mbar_wait(su32(fx + sx), (it / XST) & 1);
        if ((tid & 127) == 0) { mbar_arrive(su32(ew + sw)); for (int y = 0; y < C; y++) mbar_arrive_rank(su32(ex + sx), s + y * S); }
      } else {
        if ((tid & 127) == 0) mbar_arrive(su32(ew + sw));
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if (dbg && tid == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(T1));
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // W1 (consumers; all peers' barriers live)
  }
  if (tid >= WGS * 128 && tid < WGS * 128 + 32) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // W1 (W-producer warp)
  if (MODE == 4 || MODE == 6) {  // diagnostics: no tail; final barrier so no CTA leaves while peers may still arrive remotely
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  const int warp = (tid >> 5) & 3, lane = tid & 31;
  float* P = reinterpret_cast<float*>(wring);
  __nv_bfloat16* Q = reinterpret_cast<__nv_bfloat16*>(wring + NT * PS * 4);
  __syncthreads();  // every wgmma drained, every load landed: the W ring is free
  if (wg < WGS) {
#pragma unroll
    for (int i = 0; i < NT / 2; i++) {
      const int col = (i >> 2) * 8 + (lane & 3) * 2 + (i & 1);
      const int row = wg * 64 + warp * 16 + (lane >> 2) + 8 * ((i >> 1) & 1);
      P[col * PS + row] = d[i];
    }
  }
  __syncthreads();
  int c0 = 0, cpo = NT;
  const float* src_base = P;  // S == 1: sum source is P itself
  int src_stride = PS, src_count = 1, src_slice = 0;
  if (S > 1) {
    for (int q = tid; q < NT * (BN / 4); q += NTH) {
      const int col = q / (BN / 4), r4 = q - col * (BN / 4);
      const float4 v = *reinterpret_cast<const float4*>(P + col * PS + 4 * r4);
      const int owner = ((col + 1) * S - 1) / NT;
      const int lc = col - owner * NT / S;
      const uint32_t a = mapa(su32(inbox + ((s * CPOM + lc) * BN + 4 * r4)), owner + cy * S);
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");  // A2
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");    // W2
    c0 = s * NT / S; cpo = (s + 1) * NT / S - c0;
    src_base = inbox; src_stride = BN; src_count = S; src_slice = CPOM * BN;
  }
  else {  // S == 1: A2/W2 so no CTA leaves while multicast peers may still arrive on its x barriers
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
  if (dbg && tid == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(T3));
  const int ntok = min(cpo, m - tok0 - c0);
  if (EPI == 2) {
    for (int idx = tid; idx < cpo * (BN / 8); idx += NTH) {  // 8 rows per thread -> one 16-B bf16 chunk of Q
      const int lc = idx / (BN / 8), r8 = idx - lc * (BN / 8);
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = 0.f;
      for (int sc = 0; sc < src_count; sc++) {
        const float4 a = *reinterpret_cast<const float4*>(src_base + sc * src_slice + lc * src_stride + 8 * r8);
        const float4 b = *reinterpret_cast<const float4*>(src_base + sc * src_slice + lc * src_stride + 8 * r8 + 4);
        v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w; v[4] += b.x; v[5] += b.y; v[6] += b.z; v[7] += b.w;
      }
      __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]), h1 = __floats2bfloat162_rn(v[2], v[3]);
      __nv_bfloat162 h2 = __floats2bfloat162_rn(v[4], v[5]), h3 = __floats2bfloat162_rn(v[6], v[7]);
      uint4 u; u.x = *reinterpret_cast<uint32_t*>(&h0); u.y = *reinterpret_cast<uint32_t*>(&h1);
      u.z = *reinterpret_cast<uint32_t*>(&h2); u.w = *reinterpret_cast<uint32_t*>(&h3);
      *reinterpret_cast<uint4*>(Q + lc * BN + 8 * r8) = u;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      for (int lc = 0; lc < ntok; lc++)
        bulk_s2g(out + (size_t)(tok0 + c0 + lc) * N + row_base, su32(Q + lc * BN), BN * 2);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  } else {
    for (int idx = tid; idx < cpo * (BN / 8); idx += NTH) {
      const int lc = idx / (BN / 8), r8 = idx - lc * (BN / 8);
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = 0.f;
      for (int sc = 0; sc < src_count; sc++) {
        const float4 a = *reinterpret_cast<const float4*>(src_base + sc * src_slice + lc * src_stride + 8 * r8);
        const float4 b = *reinterpret_cast<const float4*>(src_base + sc * src_slice + lc * src_stride + 8 * r8 + 4);
        v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w; v[4] += b.x; v[5] += b.y; v[6] += b.z; v[7] += b.w;
      }
      if (lc < ntok) {
        __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]), h1 = __floats2bfloat162_rn(v[2], v[3]);
        __nv_bfloat162 h2 = __floats2bfloat162_rn(v[4], v[5]), h3 = __floats2bfloat162_rn(v[6], v[7]);
        uint4 u; u.x = *reinterpret_cast<uint32_t*>(&h0); u.y = *reinterpret_cast<uint32_t*>(&h1);
        u.z = *reinterpret_cast<uint32_t*>(&h2); u.w = *reinterpret_cast<uint32_t*>(&h3);
        *reinterpret_cast<uint4*>(out + (size_t)(tok0 + c0 + lc) * N + row_base + 8 * r8) = u;
      }
    }
  }
  if (dbg && tid == 0) {
    unsigned long long T4; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(T4));
    const int b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    dbg[4 * b] = T0; dbg[4 * b + 1] = T1; dbg[4 * b + 2] = T3; dbg[4 * b + 3] = T4;
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode, "no cuTensorMapEncodeTiled");
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult res = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(res == CUDA_SUCCESS, "tensor map encode failed ", (int)res);
  return mp;
}

template <int WGS, int NT, int WST, int XST, int EPI, int MODE, int C>
static void launch(const at::Tensor& Wp, const at::Tensor& x, at::Tensor& out, int N, int K, int m, int S, unsigned long long* dbg) {
  constexpr int BN = 64 * WGS, WB = BN * 128, XB = NT * 128;
  const int CPOM = (NT + S - 1) / S;
  const size_t smem = (size_t)WST * WB + (size_t)XST * XB + (S > 1 ? (size_t)S * CPOM * BN * 4 : 0) + 16 * (WST + XST) + 1024;
  TORCH_CHECK(smem <= 227 * 1024 && N % BN == 0 && K % 64 == 0 && K / 64 >= S, "pg4 cfg smem ", smem);
  CUtensorMap mx = make_map(x.data_ptr(), m, K, NT / C);
  auto kern = pg4_kernel<WGS, NT, WST, XST, EPI, MODE, C>;
  TORCH_CHECK((N / BN) % C == 0 && S * C <= 8, "pg7 cluster");
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S, N / BN, (m + NT - 1) / NT);
  cfg.blockDim = dim3(WGS * 128 + 64);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = C; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, mx, (const uint8_t*)Wp.data_ptr(), (__nv_bfloat16*)out.data_ptr(), N, K, m, dbg);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
}  // namespace pg4

void pg4gemm(at::Tensor Wp, at::Tensor x, at::Tensor out, int64_t N, int64_t K, int64_t m, int64_t S,
             int64_t WGS, int64_t NT, int64_t WST, int64_t XST, int64_t EPI, int64_t MODE, int64_t C, at::Tensor dbg) {
  TORCH_CHECK(x.is_contiguous() && ((uintptr_t)x.data_ptr() % 16 == 0) && ((uintptr_t)out.data_ptr() % 16 == 0), "pg4 inputs");
  unsigned long long* dp = dbg.numel() ? (unsigned long long*)dbg.data_ptr() : nullptr;
#define PG4L(a, b, c, d, e, f, g) if (WGS == a && NT == b && WST == c && XST == d && EPI == e && MODE == f && C == g) { pg4::launch<a, b, c, d, e, f, g>(Wp, x, out, (int)N, (int)K, (int)m, (int)S, dp); return; }
  PG4L(1, 128, 10, 6, 1, 0, 1)
  TORCH_CHECK(false, "no pg4 config");
}

namespace r1 {
__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ float2 bf2f(uint32_t u) { return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)); }
__device__ __forceinline__ float dot8(const uint4 w, const float* xf, float s) {
  float2 a = bf2f(w.x), b = bf2f(w.y), c = bf2f(w.z), d = bf2f(w.w);
  s = fmaf(a.x, xf[0], s); s = fmaf(a.y, xf[1], s); s = fmaf(b.x, xf[2], s); s = fmaf(b.y, xf[3], s);
  s = fmaf(c.x, xf[4], s); s = fmaf(c.y, xf[5], s); s = fmaf(d.x, xf[6], s); s = fmaf(d.y, xf[7], s);
  return s;
}
template <int EPC>
__global__ void __launch_bounds__(256, 1) r1_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, float* __restrict__ out) {
  __shared__ float red[8][EPC];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, e0 = blockIdx.x * EPC;
  uint4 wv[EPC][2][4], xv[4];
#pragma unroll
  for (int e = 0; e < EPC; e++)
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int j = 0; j < 4; j++) wv[e][h][j] = ldw(W + (size_t)(e0 + e) * 16384 + h * 8192 + warp * 1024 + (lane + 32 * j) * 8);
#pragma unroll
  for (int j = 0; j < 4; j++) xv[j] = *reinterpret_cast<const uint4*>(x + warp * 1024 + (lane + 32 * j) * 8);
  float s[EPC];
#pragma unroll
  for (int e = 0; e < EPC; e++) s[e] = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float xf[8];
    float2 a = bf2f(xv[j].x), b = bf2f(xv[j].y), c = bf2f(xv[j].z), d = bf2f(xv[j].w);
    xf[0] = a.x; xf[1] = a.y; xf[2] = b.x; xf[3] = b.y; xf[4] = c.x; xf[5] = c.y; xf[6] = d.x; xf[7] = d.y;
#pragma unroll
    for (int e = 0; e < EPC; e++) { s[e] = dot8(wv[e][0][j], xf, s[e]); s[e] = dot8(wv[e][1][j], xf, s[e]); }
  }
#pragma unroll
  for (int e = 0; e < EPC; e++) {
#pragma unroll
    for (int o = 16; o; o >>= 1) s[e] += __shfl_xor_sync(0xffffffffu, s[e], o);
    if (lane == 0) red[warp][e] = s[e];
  }
  __syncthreads();
  if (threadIdx.x < EPC) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) v += red[w][threadIdx.x];
    out[e0 + threadIdx.x] = v;
  }
}
}  // namespace r1
void r1gemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t EPC) {
  TORCH_CHECK(W.is_contiguous() && x.is_contiguous() && W.size(0) == 256 && W.size(1) == 16384 && x.numel() == 8192, "r1 shapes");
  auto st = at::cuda::getCurrentCUDAStream();
  auto w = (const __nv_bfloat16*)W.data_ptr(); auto xp = (const __nv_bfloat16*)x.data_ptr(); auto o = out.data_ptr<float>();
  if (EPC == 1) r1::r1_kernel<1><<<256, 256, 0, st>>>(w, xp, o);
  else if (EPC == 2) r1::r1_kernel<2><<<128, 256, 0, st>>>(w, xp, o);
  else if (EPC == 4) r1::r1_kernel<4><<<64, 256, 0, st>>>(w, xp, o);
  else TORCH_CHECK(false, "EPC");
}"""

_ext = _bgb_inline(name="okc_bf16_c5b", cpp_sources="void pg4gemm(at::Tensor Wp, at::Tensor x, at::Tensor out, int64_t N, int64_t K, int64_t m, int64_t S, int64_t WGS, int64_t NT, int64_t WST, int64_t XST, int64_t EPI, int64_t MODE, int64_t C, at::Tensor dbg);void r1gemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t EPC);void rtpgemm(at::Tensor W, at::Tensor x, at::Tensor out, int64_t m, int64_t NT, int64_t STAGES, int64_t S);void rqgemm(at::Tensor Wp, at::Tensor x, at::Tensor out, int64_t m, int64_t S, int64_t AT, int64_t NJ, int64_t XPF);void zrg(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K, int64_t m, int64_t UK);void skinny_g(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt, int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps, int64_t stages, int64_t kq);void skinny_c(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt, int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps, int64_t stages, int64_t kq);void wgemm(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t nt, int64_t wgs, int64_t stages, int64_t c, int64_t rt);void router(at::Tensor W, at::Tensor x, at::Tensor out, int64_t m, int64_t S, int64_t nt, int64_t stages, at::Tensor ws, at::Tensor cnt, int64_t gl);void rp1(at::Tensor W, at::Tensor x, at::Tensor out, int64_t n, int64_t K, int64_t XK, int64_t R, int64_t UNR);",
                   cuda_sources=CUDA_SRC, functions=["skinny_g", "skinny_c", "wgemm", "router", "rp1", "zrg", "rqgemm", "rtpgemm", "pg4gemm", "r1gemv"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
_g = _c = _t = _rp = _ext


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


# (layer, m bucket) -> (kernel, S, row tiles per warp, warps, stages, k per stage); m bucket 1, 8, 16, 32
CFG = {

    ("qkv_gate", 32): ("t", 4, 32, 1, 6, 1), ("pooler", 32): ("t", 2, 32, 1, 16, 1),
    ("pooler", 128): ("t", 2, 128, 1, 8, 1),
    ("pooler", 1): ("g", 4, 1, 4, 3, 128), ("pooler", 8): ("g", 4, 1, 4, 3, 128), ("pooler", 16): ("g", 4, 2, 4, 3, 128),
    ("unpooler", 1): ("c", 8, 1, 2, 6, 128), ("unpooler", 8): ("c", 8, 1, 2, 4, 128),
    ("qkv_gate", 1): ("c", 8, 1, 2, 4, 128), ("qkv_gate", 8): ("c", 8, 1, 2, 4, 128), ("qkv_gate", 16): ("c", 8, 1, 4, 3, 128),
}


def bucket(m):
    return 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else (128 if m <= 128 else (256 if m <= 256 else 0)))))



# ---- m = 1: row-parallel GEMV (in the single extension, namespace kr) -- T-1209 op fork
RP1_CFG = {"qkv_gate": (18, 9), "o": (64, 9), "pooler": (16, 4), "unpooler": (8, 4), "router": (2, 6)}

# ---- lossless 12.5-bit BF16 format + row-parallel decode kernel (namespace zr), T-1209 BF16 lane
# Per (16-row tile, 128-k block), 3200 B: each weight's low byte (exponent LSB + mantissa) raw; a 4-bit code
# (sign << 3 | index into the row's 8-entry table of exponent >> 1 values); the 8-byte table per row. Weights whose
# exponent >> 1 is not among the block's 8 most common values (about 1 block in 20k for N(0, 1/K) weights) are
# coded to the nearest entry and corrected exactly in the fp32 accumulator from a per-tile list (true, coded).
# prepare() verifies that every weight decodes exactly; a layer with many corrections keeps the raw paths.
def _zpack(W):
    """BF16 [N, K] -> compressed tiles wc [N/16, K/128, 3200] + per-tile fixup CSR. Checks every weight decodes exactly."""
    N, K = W.shape
    assert W.dtype == torch.bfloat16 and N % 16 == 0 and K % 128 == 0
    dev = W.device
    u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo, e1, s = u & 0xFF, (u >> 8) & 0x7F, u >> 15
    KB, T = K // 128, N // 16
    e1b = e1.view(N, KB, 128).long()
    cnt = torch.zeros(N, KB, 128, dtype=torch.int32, device=dev)
    cnt.scatter_add_(2, e1b, torch.ones_like(e1b, dtype=torch.int32))
    tab = cnt.topk(8, dim=2).indices  # [N, KB, 8] distinct exponent>>1 values
    idx = torch.empty_like(e1b)
    esc = torch.empty(N, KB, 128, dtype=torch.bool, device=dev)
    for r0 in range(0, N, 1024):  # chunked to bound the [.., 128, 8] temporaries
        eb, tb = e1b[r0:r0 + 1024].unsqueeze(-1), tab[r0:r0 + 1024].unsqueeze(-2)
        eq = eb == tb
        found = eq.any(-1)
        near = (eb - tb).abs().argmin(-1)
        idx[r0:r0 + 1024] = torch.where(found, eq.int().argmax(-1), near)
        esc[r0:r0 + 1024] = ~found
    e1d = tab.gather(2, idx).view(N, K)
    ud = (s << 15) | (e1d.int() << 8) | lo
    vd = (ud - (ud >= 32768).int() * 65536).to(torch.int16).view(torch.bfloat16)
    escv = esc.view(N, K)
    assert torch.equal(vd[~escv], W[~escv]), "table decode not exact"
    rows, ks = escv.nonzero(as_tuple=True)
    fd = torch.stack([W[rows, ks].float(), vd[rows, ks].float()], 1).contiguous()  # true, coded
    if rows.numel() == 0:
        fd = torch.zeros(2, dtype=torch.float32, device=dev)
    code = (s << 3) | idx.view(N, K).int()
    lo8 = lo.view(T, 2, 8, KB, 4, 4, 2, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(T, KB, 2048)
    c = code.view(T, 2, 8, KB, 2, 2, 4, 2, 4).permute(0, 3, 4, 2, 6, 5, 7, 1, 8).reshape(T, KB, 1024, 2)
    cb = c[..., 0] | (c[..., 1] << 4)
    tabb = tab.view(T, 2, 8, KB, 8).permute(0, 3, 1, 2, 4).reshape(T, KB, 128).int()
    wc = torch.cat([lo8, cb, tabb], -1).to(torch.uint8).contiguous()
    fptr_t = torch.zeros(T + 1, dtype=torch.int32, device=dev)  # per-tile CSR of fixups (row in tile << 13 | k)
    if rows.numel():
        fptr_t[1:] = torch.cumsum(torch.bincount(rows // 16, minlength=T), 0).int()
        fpos = (((rows % 16) << 13) | ks).int().contiguous()
    else:
        fpos = torch.zeros(1, dtype=torch.int32, device=dev)
    return {"wc": wc, "fptr": fptr_t, "fpos": fpos, "fval": fd, "nfix": int(rows.numel()), "N": N, "K": K}



# (layer, m bucket) -> UK for the compressed row-parallel kernel (shapes where it beat the raw kernels)
ZCFG = {("pooler", 1): 1, ("pooler", 8): 1, ("pooler", 16): 1, ("qkv_gate", 8): 1, ("o", 1): 1, ("o", 8): 1,
        ("unpooler", 8): 4}


# ===== db9 (T-1209, Oct 25): pinned cuBLASLt algo for pooler m256 (x_ltpin screen, log/out-bf16-ltpin.txt)
# The plan is built once in prepare() by a FIXED heuristic index (no timing):
# pooler m256 = default list #3. If the heuristic list doesn't have the screened length (8), the pin is skipped and the shape
# keeps its normal path. Same BF16 x BF16 -> FP32-accumulate -> BF16 math as cuBLAS/torch.mm.
_LT_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <torch/extension.h>
#include <vector>
static cublasLtHandle_t lt = nullptr;
struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; std::vector<cublasLtMatmulHeuristicResult_t> al; };
static std::vector<Plan*> plans;
static void setord(cublasLtMatrixLayout_t l, cublasLtOrder_t o) { cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o)); }
// variant 0: standard (C^T[n, m] = op_T(W) x^T, all col-major) ; 1: rowA ; 2: rowB
int64_t plan(int64_t var, int64_t m, int64_t n, int64_t k, int64_t wsb, int64_t redmask) {
  if (!lt) cublasLtCreate(&lt);
  Plan* p = new Plan();
  cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta, tb;
  if (var == 0) {
    ta = CUBLAS_OP_T; tb = CUBLAS_OP_N;
    cublasLtMatrixLayoutCreate(&p->a, CUDA_R_16BF, k, n, k);
    cublasLtMatrixLayoutCreate(&p->b, CUDA_R_16BF, k, m, k);
    cublasLtMatrixLayoutCreate(&p->c, CUDA_R_16BF, n, m, n);
  } else if (var == 1) {
    ta = CUBLAS_OP_N; tb = CUBLAS_OP_T;
    cublasLtMatrixLayoutCreate(&p->a, CUDA_R_16BF, m, k, k); setord(p->a, CUBLASLT_ORDER_ROW);
    cublasLtMatrixLayoutCreate(&p->b, CUDA_R_16BF, n, k, k); setord(p->b, CUBLASLT_ORDER_ROW);
    cublasLtMatrixLayoutCreate(&p->c, CUDA_R_16BF, m, n, n); setord(p->c, CUBLASLT_ORDER_ROW);
  } else {
    ta = CUBLAS_OP_N; tb = CUBLAS_OP_N;
    cublasLtMatrixLayoutCreate(&p->a, CUDA_R_16BF, m, k, k); setord(p->a, CUBLASLT_ORDER_ROW);
    cublasLtMatrixLayoutCreate(&p->b, CUDA_R_16BF, k, n, k);
    cublasLtMatrixLayoutCreate(&p->c, CUDA_R_16BF, m, n, n); setord(p->c, CUBLASLT_ORDER_ROW);
  }
  cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
  size_t ws = wsb; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  if (redmask) { uint32_t rm = (uint32_t)redmask; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &rm, sizeof(rm)); }
  p->al.resize(16); int na = 0;
  cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(lt, p->op, p->a, p->b, p->c, p->c, pref, 16, p->al.data(), &na);
  if (s != CUBLAS_STATUS_SUCCESS) na = 0;
  p->al.resize(na);
  plans.push_back(p);
  return (int64_t)(plans.size() - 1) * 100 + na;
}
void run(int64_t pid, int64_t ai, int64_t var, at::Tensor x, at::Tensor W, at::Tensor out, at::Tensor ws) {
  Plan* p = plans[pid]; float alpha = 1.f, beta = 0.f;
  const void* A = var == 0 ? W.data_ptr() : x.data_ptr();
  const void* B = var == 0 ? x.data_ptr() : W.data_ptr();
  cublasStatus_t s = cublasLtMatmul(lt, p->op, &alpha, A, p->a, B, p->b, &beta, out.data_ptr(), p->c, out.data_ptr(), p->c,
                                    &p->al[ai].algo, ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "matmul ", (int)s);
}

int64_t algo_info(int64_t pid, int64_t ai, int64_t attr) {
  // attr: 0 ALGO_ID, 1 TILE_ID, 2 SPLITK_NUM, 3 REDUCTION_SCHEME, 4 STAGES_ID, 5 CTA_SWIZZLING
  static const cublasLtMatmulAlgoConfigAttributes_t A[] = {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID,
      CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING};
  uint32_t v = 0; size_t w = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&plans[pid]->al[ai].algo, A[attr], &v, sizeof(v), &w);
  return (int64_t)v;
}
"""
_lt = _bgb_inline(name="okc_bf16_z1lt1", cpp_sources=_LT_SRC, functions=["plan", "run", "algo_info"], with_cuda=True,
                  extra_ldflags=["-lcublasLt"], verbose=False)


# ===== db9 (T-1209, Oct 25, ZROW2/ZROW3): row-parallel bulk-ring compressed consumer (x_zk 12.5-bit tile-major blocks, TMA x,
# mma.sync), escape fixups hoisted out of the K loop with static accumulator indices (exact up to fp32 summation order), and
# cluster split-K with a DSMEM reduce for qkv (144 tiles). Screens: log/out-bf16-zrow3ext.txt, out-bf16-zrow4.txt.
_ZROW_SRC = r"""

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
namespace zwm {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ uint32_t lopf2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r; asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, int par) {
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }"
               :: "r"(su32(b)), "r"(par) : "memory"); }
__device__ __forceinline__ void bulk(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)) : "memory"); }
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(su32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(su32(bar)) : "memory"); }

__device__ __forceinline__ uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t cl_id() { uint32_t r; asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ void cl_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }

// x_zrow4: x_zrow2 mode 7 with (a) static accumulator indexing in the hoisted fixup (x_zrow2's acc[j][2*h+c] with runtime h
// put acc in local memory: local_B = NJ*16), (b) optional cluster split-K over CS CTAs (one row group per cluster; ranks
// stream disjoint K ranges; ranks != 0 push their reduced partial into rank 0's smem over DSMEM + remote mbarrier).
// MODE 0 stream only, 1 + x and smem reads (sink), 2 + decode (sink), 5 MMA only (no fixups/reduce; wrong output), 7 full exact.
template <int NJ, int NT, int KC, int ST, int MODE, int CS, int SG, int PK, int LS, int FX, int SBK, int DA, int SA, int WF>
__global__ void __launch_bounds__(8 * 32 + 32 + FX * 32) zrow_kernel(const __grid_constant__ CUtensorMap mx,
    const uint8_t* __restrict__ Wc, __nv_bfloat16* __restrict__ out, const int* __restrict__ tptr,
    const int* __restrict__ tpos, const float* __restrict__ tval, const __nv_bfloat16* __restrict__ xg, int N, int K, int m, int xsb) {
  constexpr int CW = 8, KS = CW / NT;
  constexpr int XB = 2 * 8 * NJ * 128;
  constexpr int SBB = SBK * 3072 + 128;  // SBK blocks (lo 2048 + codes 1024 each) share one 128 B table per 16-row tile
  static_assert(KC % SBK == 0, "stage must hold whole table groups");
  constexpr int XS = KC * XB, WS = NT * (KC / SBK) * SBB;
  constexpr int SB = (XS + WS + 1023) / 1024 * 1024;
  static_assert(KC % KS == 0 || KS % KC == 0, "warp/block split");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // LS: align by pointer arithmetic on the shared array so the compiler keeps the shared address space (LDS/STS, not generic LD/ST)
  uint8_t* smem = LS ? (smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u))
                     : (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + ST * SB);
  uint64_t* empty = full + ST;
  uint64_t* cbar = empty + ST;
  float* red = (float*)(cbar + 2);                 // [CW][32][NJ*4]
  float* cbuf = red + CW * 32 * NJ * 4;            // [CS-1][NT][32][NJ*4] (rank 0's copy is the target)
  float* fxb = cbuf + (CS - 1) * NT * 32 * NJ * 4;  // FX: [NT][16][8*NJ] escape corrections
  uint64_t* fxbar = cbar + 1;
  const int KB = K / 128, NKC = KB / KC, NRG = N / (16 * NT);
  const int rank = CS > 1 ? (int)cl_rank() : 0;
  const int rg0 = CS > 1 ? (int)cl_id() : (int)blockIdx.x;
  const int rgs = CS > 1 ? NRG : (int)gridDim.x;
  const int kc0 = rank * NKC / CS, kc1 = (rank + 1) * NKC / CS;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < ST; s++) { mbar_init(full + s, 1); mbar_init(empty + s, CW); }
    if (CS > 1) mbar_init(cbar, SA ? 1 : (CS - 1) * NT * 32);
    if (FX) mbar_init(fxbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (CS > 1 && SA && rank == 0) mbar_expect(cbar, (CS - 1) * NT * 32 * NJ * 16);  // bf16-B SA: the one arrival + all pushed bytes
  }
  if (CS > 1 && !DA) cl_sync();
  else { __syncthreads(); if (CS > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }  // bf16-B DA
  if (FX && warp == CW + 1) {  // FX helper: escape corrections of this CTA's row group (rank 0 applies all of them)
    if (rank == 0 && rg0 < NRG) {
      constexpr int NN = 8 * NJ;
      for (int i = lane; i < NT * 16 * NN; i += 32) fxb[i] = 0.f;
      __syncwarp();
      for (int tl2 = 0; tl2 < NT; tl2++) {
        const int T2 = rg0 * NT + tl2;
        const int e0 = __ldg(tptr + T2), e1 = __ldg(tptr + T2 + 1);
        for (int e = e0; e < e1; e++) {
          const int pos = __ldg(tpos + e), r = pos >> 16, kk = pos & 0xFFFF;
          const float wv = __ldg(tval + 2 * e), cv = __ldg(tval + 2 * e + 1);
          if (lane < NN && lane < m) {  // lane = token
            const float xv = __bfloat162float(xg[(size_t)lane * K + kk]);
            fxb[(tl2 * 16 + r) * NN + lane] += fmaf(xv, wv, -xv * cv);  // x*w_true - x*w_coded
          }
        }
      }
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(fxbar)) : "memory");
    }
    if (CS > 1 && DA) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    return;
  }
  if (warp == CW) {  // producer
    if (lane == 0) {
      int li = 0;
      for (int rg = rg0; rg < NRG; rg += rgs)
        for (int kc = kc0; kc < kc1; kc++, li++) {
          const int s = li % ST;
          if (li >= ST) mbar_wait(empty + s, ((li / ST) - 1) & 1);
          uint8_t* st = smem + s * SB;
          mbar_expect(full + s, (MODE >= 1 ? xsb : 0) + WS);   // bf16-C c12: xsb = box bytes
          if (MODE >= 1 && !WF)
            for (int b = 0; b < KC; b++) {
              tma2d(st + b * XB, &mx, (kc * KC + b) * 128, 0, full + s);
              tma2d(st + b * XB + XB / 2, &mx, (kc * KC + b) * 128 + 64, 0, full + s);
            }
          if (PK) bulk(st + XS, Wc + ((size_t)rg * (KB / SBK) + kc * (KC / SBK)) * NT * SBB, WS, full + s);  // [rg][kb/SBK][tile] pack
          else for (int tl = 0; tl < NT; tl++)
            bulk(st + XS + tl * (KC / SBK) * SBB, Wc + ((size_t)(rg * NT + tl) * (KB / SBK) + kc * (KC / SBK)) * SBB, (KC / SBK) * SBB, full + s);
          if (MODE >= 1 && WF)  // bf16-B WF: W bulk first in the SM's in-order bulk/TMA queue, x boxes after
            for (int b = 0; b < KC; b++) {
              tma2d(st + b * XB, &mx, (kc * KC + b) * 128, 0, full + s);
              tma2d(st + b * XB + XB / 2, &mx, (kc * KC + b) * 128 + 64, 0, full + s);
            }
        }
    }
    if (CS > 1 && DA) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    return;
  }
  const int g = lane >> 2, t = lane & 3;
  const int gs = SG ? ((g >> 1) | ((g & 1) << 2)) : g;  // SG: x token row within the 8-group (conflict-free with the 128B swizzle)
  const int tl = warp % NT, ksl = warp / NT;
  uint32_t sink = 0;
  int li = 0;
  for (int rg = rg0; rg < NRG; rg += rgs) {
    float acc[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int T = rg * NT + tl;
    for (int kc = kc0; kc < kc1; kc++, li++) {
      const int s = li % ST;
      mbar_wait(full + s, (li / ST) & 1);
      const uint8_t* st = smem + s * SB;
      if (MODE >= 1) {
        for (int b = ksl; b < KC; b += KS) {
          const uint8_t* sbp = st + XS + (PK ? ((b / SBK) * NT + tl) : (tl * (KC / SBK) + b / SBK)) * SBB;
          const uint8_t* wb = sbp + (b % SBK) * 3072;  // block planes; the shared table sits after the SBK blocks
          const uint8_t* tb = sbp + SBK * 3072;
          const uint8_t* xs = st + b * XB;
          const uint2 tg = *(const uint2*)(tb + g * 8), th = *(const uint2*)(tb + 64 + g * 8);
#pragma unroll
          for (int p = 0; p < 4; p++) {
            const uint4 lo = *(const uint4*)(wb + p * 512 + lane * 16);
            const uint4 cw = *(const uint4*)(wb + 2048 + (p >> 1) * 512 + lane * 16);
            uint4 xb[NJ];
            const int q = (4 * (p & 1) + t) ^ gs;
#pragma unroll
            for (int j = 0; j < NJ; j++) xb[j] = *(const uint4*)(xs + (p >> 1) * (XB / 2) + (8 * j + gs) * 128 + q * 16);
#pragma unroll
            for (int f = 0; f < 2; f++) {
              const uint32_t L0 = f ? lo.z : lo.x, L1 = f ? lo.w : lo.y;
              const uint32_t C = (p & 1) ? (f ? cw.w : cw.z) : (f ? cw.y : cw.x);
              if (MODE == 1) {
                sink ^= L0 ^ L1 ^ C ^ tg.x ^ th.y;
#pragma unroll
                for (int j = 0; j < NJ; j++) sink ^= (f ? xb[j].z ^ xb[j].w : xb[j].x ^ xb[j].y);
                continue;
              }
              const uint32_t ch = C >> 16;
              const uint32_t mg = prmt(tg.x, tg.y, C & 0x7777u), mh = prmt(th.x, th.y, ch & 0x7777u);
              const uint32_t pg = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, C), ph = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, ch);
              const uint32_t hg = lopf2(mg, pg << 1, 0x80808080u), hh = lopf2(mh, ph << 1, 0x80808080u);
              const uint32_t a0 = prmt(L0, hg, 0x5140), a2 = prmt(L0, hg, 0x7362);
              const uint32_t a1 = prmt(L1, hh, 0x5140), a3 = prmt(L1, hh, 0x7362);
              if (MODE == 2) {
                sink ^= a0 ^ a1 ^ a2 ^ a3;
#pragma unroll
                for (int j = 0; j < NJ; j++) sink ^= (f ? xb[j].z ^ xb[j].w : xb[j].x ^ xb[j].y);
                continue;
              }
#pragma unroll
              for (int j = 0; j < NJ; j++) mma(acc[j], a0, a1, a2, a3, f ? xb[j].z : xb[j].x, f ? xb[j].w : xb[j].y);
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + s);
    }
    if (MODE == 7 && !FX && ksl == 0 && rank == 0) {  // hoisted fixups, static accumulator indices
      const int e0 = __ldg(tptr + T), e1 = __ldg(tptr + T + 1);
      for (int e = e0; e < e1; e++) {
        const int pos = __ldg(tpos + e), r = pos >> 16, kk = pos & 0xFFFF;
        if ((r & 7) == g) {
          const bool hi = (r >> 3) != 0;
          const float wv = __ldg(tval + 2 * e), cv = __ldg(tval + 2 * e + 1);
#pragma unroll
          for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
              const int n = 8 * j + (SG ? (t + 4 * c) : (2 * t + c));  // mma column -> token
              const float xv = n < m ? __bfloat162float(xg[(size_t)n * K + kk]) : 0.f;
              if (hi) acc[j][2 + c] = fmaf(xv, wv, fmaf(-xv, cv, acc[j][2 + c]));
              else acc[j][c] = fmaf(xv, wv, fmaf(-xv, cv, acc[j][c]));
            }
        }
      }
    }
    if (MODE == 5) {
      if (ksl == 0) {
        const int row0 = T * 16 + g;
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
          for (int c = 0; c < 2; c++) {
            const int n = 8 * j + (SG ? (t + 4 * c) : (2 * t + c));  // mma column -> token
            if (n < m) { out[(size_t)n * N + row0] = __float2bfloat16(acc[j][c]); out[(size_t)n * N + row0 + 8] = __float2bfloat16(acc[j][2 + c]); }
          }
      } else if (acc[0][0] == 1.2345e-30f) out[1] = __float2bfloat16(acc[NJ - 1][3]);
    }
    if (MODE == 7) {
      float* myr = red + (warp * 32 + lane) * (NJ * 4);
#pragma unroll
      for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int c = 0; c < 4; c++) myr[j * 4 + c] = acc[j][c];
      if (CS > 1 && DA) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // bf16-B DA: all CTAs arrived at entry long ago
      asm volatile("bar.sync 1, %0;" :: "r"(CW * 32));
      if (ksl == 0) {
        for (int k2 = 1; k2 < KS; k2++) {
          const float* o = red + ((tl + k2 * NT) * 32 + lane) * (NJ * 4);
#pragma unroll
          for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[j][c] += o[j * 4 + c];
        }
        bool write = true;
        if (CS > 1) {
          if (rank != 0) {
            float* dst = cbuf + (((rank - 1) * NT + tl) * 32 + lane) * (NJ * 4);
            uint32_t ra, rb;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(su32(dst)), "r"(0));
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(su32(cbar)), "r"(0));
            if (SA) {  // bf16-B SA: st.async push, completes rank 0's expect_tx
#pragma unroll
              for (int j = 0; j < NJ; j++)
                asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                             :: "r"(ra + j * 16), "f"(acc[j][0]), "f"(acc[j][1]), "f"(acc[j][2]), "f"(acc[j][3]), "r"(rb) : "memory");
            } else {
#pragma unroll
              for (int j = 0; j < NJ; j++)
                asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};"
                             :: "r"(ra + j * 16), "f"(acc[j][0]), "f"(acc[j][1]), "f"(acc[j][2]), "f"(acc[j][3]) : "memory");
              asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rb) : "memory");
            }
            write = false;
          } else {
            asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }"
                         :: "r"(su32(cbar)), "r"(0) : "memory");
            for (int r2 = 1; r2 < CS; r2++) {
              const float* o = cbuf + (((r2 - 1) * NT + tl) * 32 + lane) * (NJ * 4);
#pragma unroll
              for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int c = 0; c < 4; c++) acc[j][c] += o[j * 4 + c];
            }
          }
        }
        if (write) {
          const int row0 = T * 16 + g;
          if (FX) asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }"
                               :: "r"(su32(fxbar)), "r"(0) : "memory");
#pragma unroll
          for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
              const int n = 8 * j + (SG ? (t + 4 * c) : (2 * t + c));  // mma column -> token
              if (n < m) {
                float lo = acc[j][c], hi = acc[j][2 + c];
                if (FX) { lo += fxb[(tl * 16 + g) * (8 * NJ) + n]; hi += fxb[(tl * 16 + g + 8) * (8 * NJ) + n]; }
                out[(size_t)n * N + row0] = __float2bfloat16(lo); out[(size_t)n * N + row0 + 8] = __float2bfloat16(hi);
              }
            }
        }
      }
      asm volatile("bar.sync 1, %0;" :: "r"(CW * 32));
    }
  }
  if (MODE < 3 && sink == 0x9e3779b9u) out[0] = __float2bfloat16(1.f);
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode, "no cuTensorMapEncodeTiled");
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  return mp;
}

template <int NJ, int NT, int KC, int ST, int MODE, int CS, int SG, int PK, int LS, int FX, int SBK, int DA, int SA, int WF>
int64_t launch(const at::Tensor& Wc, const at::Tensor& x, at::Tensor& out, const at::Tensor& tptr, const at::Tensor& tpos,
               const at::Tensor& tval, int N, int K, int m) {
  constexpr int XB = 2 * 8 * NJ * 128, XS = KC * XB, WS = NT * (KC / SBK) * (SBK * 3072 + 128), SB = (XS + WS + 1023) / 1024 * 1024;
  const int smem = ST * SB + 1024 + (2 * ST + 2) * 8 + 8 * 32 * NJ * 16 + (CS - 1) * NT * 32 * NJ * 16 + (FX ? NT * 16 * 8 * NJ * 4 : 0);
  auto fn = zrow_kernel<NJ, NT, KC, ST, MODE, CS, SG, PK, LS, FX, SBK, DA, SA, WF>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  int per = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, fn, 8 * 32 + 32 + FX * 32, smem);
  const int NRG = N / (16 * NT);
  const int xr = m < 8 * NJ ? m : 8 * NJ;   // bf16-C c12: x box of m rows (no out-of-bounds zero fill)
  CUtensorMap mx = make_map(x.data_ptr(), m, K, xr);
  const int xsb = KC * 2 * xr * 128;
  cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, fn);
  int G, ncl = 0;
  auto stream = at::cuda::getCurrentCUDAStream();
  const uint8_t* wc = Wc.data_ptr<uint8_t>();
  __nv_bfloat16* o = (__nv_bfloat16*)out.data_ptr();
  const int* tp = tptr.data_ptr<int>(); const int* tq = tpos.data_ptr<int>(); const float* tv = tval.data_ptr<float>();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  if (CS == 1) {
    G = per * 132; if (G > NRG) G = NRG;
    TORCH_CHECK(!FX || G == NRG, "zrow FX needs one row group per CTA");
    fn<<<G, 8 * 32 + 32 + FX * 32, smem, stream>>>(mx, wc, o, tp, tq, tv, xp, N, K, m, xsb);
  } else {
    G = NRG * CS;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(8 * 32 + 32 + FX * 32); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaOccupancyMaxActiveClusters(&ncl, fn, &cfg);
    TORCH_CHECK(ncl >= NRG, "zrow4: only ", ncl, " co-resident clusters of ", CS, " for ", NRG, " row groups");
    cudaError_t e = cudaLaunchKernelEx(&cfg, fn, mx, wc, o, tp, tq, tv, xp, N, K, m, xsb);
    TORCH_CHECK(e == cudaSuccess, "zrow4 launch: ", cudaGetErrorString(e));
  }
  return ((int64_t)ncl << 48) | ((int64_t)per << 40) | ((int64_t)fa.localSizeBytes << 24) | ((int64_t)fa.numRegs << 12) | G;
}
}  // namespace zwm

int64_t zrow4(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor tptr, at::Tensor tpos, at::Tensor tval,
              int64_t N, int64_t K, int64_t m, int64_t NT, int64_t KC, int64_t ST, int64_t CS, int64_t mode, int64_t SGN, int64_t PKN, int64_t LSN, int64_t FXN, int64_t SBKN, int64_t DAN, int64_t SAN, int64_t WFN) {
  const int NJ = m <= 8 ? 1 : (m <= 16 ? 2 : 4);
  TORCH_CHECK(m <= 32 && N % (16 * NT) == 0 && K % (128 * KC) == 0, "zrow4 shape");
#define ZL(nj, nt, kc, st, md, cs, sg, pk, ls, fx, sbk, da, sa, wf) if (NJ == nj && NT == nt && KC == kc && ST == st && mode == md && CS == cs && SGN == sg && PKN == pk && LSN == ls && FXN == fx && SBKN == sbk && DAN == da && SAN == sa && WFN == wf) return zwm::launch<nj, nt, kc, st, md, cs, sg, pk, ls, fx, sbk, da, sa, wf>(Wc, x, out, tptr, tpos, tval, N, K, m);
  ZL(2, 4, 2, 4, 7, 1, 1, 0, 1, 0, 1, 0, 0, 1) ZL(2, 2, 4, 4, 7, 1, 1, 1, 1, 0, 1, 0, 0, 1) ZL(2, 2, 4, 4, 7, 1, 1, 1, 1, 1, 4, 0, 0, 1) ZL(2, 4, 2, 4, 7, 3, 1, 0, 1, 0, 1, 0, 1, 1) ZL(4, 2, 4, 3, 7, 1, 1, 1, 1, 1, 4, 0, 0, 1)
  ZL(1, 4, 2, 4, 7, 3, 1, 0, 1, 1, 1, 0, 1, 1) ZL(4, 4, 2, 4, 7, 1, 1, 1, 1, 1, 1, 0, 0, 1) ZL(4, 4, 2, 4, 7, 3, 1, 1, 1, 1, 1, 1, 1, 1) ZL(1, 2, 4, 4, 7, 1, 1, 1, 1, 1, 4, 0, 0, 1) ZL(1, 1, 8, 2, 7, 2, 1, 0, 1, 1, 1, 1, 1, 1) ZL(1, 4, 2, 4, 7, 1, 1, 0, 1, 1, 1, 0, 0, 1) ZL(2, 4, 2, 6, 7, 1, 1, 0, 1, 1, 1, 0, 0, 1)
  TORCH_CHECK(false, "no zrow4 config");
  return 0;
}

// ---- zr2: zr (row-parallel compressed kernel) with a CS-CTA cluster split-K, DSMEM reduction into rank 0 (bf16-B)
namespace zr2 {
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ uint32_t lopf2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r; asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];"
                        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint2 ldt(const void* p) {
  uint2 r; asm volatile("ld.global.nc.v2.u32 {%0,%1},[%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
__device__ __forceinline__ uint4 ldx(const void* p) {
  uint4 r; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_rel() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

struct Blk { uint4 lo[4]; uint4 cd[2]; uint2 tg, th; };
__device__ __forceinline__ void ldblk(Blk& b, const uint8_t* p, int lane, int g) {
#pragma unroll
  for (int j = 0; j < 4; j++) b.lo[j] = ldw(p + j * 512 + lane * 16);
#pragma unroll
  for (int j = 0; j < 2; j++) b.cd[j] = ldw(p + 2048 + j * 512 + lane * 16);
  b.tg = ldt(p + 3072 + g * 8);
  b.th = ldt(p + 3072 + 64 + g * 8);
}
template <int NJ>
__device__ __forceinline__ void consume(const Blk& b, const uint4 (&xb)[4][NJ], float (&acc)[NJ][4]) {
#pragma unroll
  for (int p = 0; p < 4; p++) {
    const uint4 cw = b.cd[p >> 1];
#pragma unroll
    for (int f = 0; f < 2; f++) {
      const uint32_t L0 = f ? b.lo[p].z : b.lo[p].x, L1 = f ? b.lo[p].w : b.lo[p].y;
      const uint32_t C = (p & 1) ? (f ? cw.w : cw.z) : (f ? cw.y : cw.x);
      const uint32_t ch = C >> 16;
      const uint32_t mg = prmt(b.tg.x, b.tg.y, C & 0x7777u), mh = prmt(b.th.x, b.th.y, ch & 0x7777u);
      const uint32_t pg = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, C), ph = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, ch);
      const uint32_t hg = lopf2(mg, pg << 1, 0x80808080u), hh = lopf2(mh, ph << 1, 0x80808080u);
      const uint32_t a0 = prmt(L0, hg, 0x5140), a2 = prmt(L0, hg, 0x7362);
      const uint32_t a1 = prmt(L1, hh, 0x5140), a3 = prmt(L1, hh, 0x7362);
#pragma unroll
      for (int j = 0; j < NJ; j++) mma(acc[j], a0, a1, a2, a3, f ? xb[p][j].z : xb[p][j].x, f ? xb[p][j].w : xb[p][j].y);
    }
  }
}

template <int NJ, int RT, int UK, int CS, int MINB>
__global__ void __launch_bounds__(256, MINB) zr2_kernel(const uint8_t* __restrict__ Wc, const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out, const int* __restrict__ fptr, const int* __restrict__ fpos,
    const float* __restrict__ fval, int N, int K, int m) {
  extern __shared__ float red[];  // [8 warps][RT*16 rows][8*NJ n], then CS x [RT*16*m] partial slots (rank 0's are read)
  constexpr int R = RT * 16, NN = 8 * NJ;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int KB = K / 128;
  const int rank = CS > 1 ? (int)(blockIdx.x % CS) : 0;
  const int T0 = (int)(blockIdx.x / CS) * RT;
  const int kb_lo = rank * KB / CS, kb_hi = (rank + 1) * KB / CS;
  if (CS > 1) cl_arrive();  // phase 1: every CTA of the cluster has started before anyone writes DSMEM
  int fb[RT], fe[RT];
#pragma unroll
  for (int r = 0; r < RT; r++) { fb[r] = __ldg(fptr + T0 + r); fe[r] = __ldg(fptr + T0 + r + 1); }
  float acc[RT][NJ][4];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  for (int kb0 = kb_lo + warp; kb0 < kb_hi; kb0 += 8 * UK) {
    Blk b[UK][RT];
    uint4 xb[UK][4][NJ];
#pragma unroll
    for (int u = 0; u < UK; u++) {
      const int kb = min(kb0 + 8 * u, kb_hi - 1);
#pragma unroll
      for (int r = 0; r < RT; r++) ldblk(b[u][r], Wc + ((size_t)(T0 + r) * KB + kb) * 3200, lane, g);
#pragma unroll
      for (int p = 0; p < 4; p++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          const int n = 8 * j + g;
          xb[u][p][j] = n < m ? ldx(x + (size_t)n * K + kb * 128 + 32 * p + 8 * t) : make_uint4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int u = 0; u < UK; u++) {
      if (kb0 + 8 * u < kb_hi) {
#pragma unroll
        for (int r = 0; r < RT; r++) consume<NJ>(b[u][r], xb[u], acc[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RT; r++) {  // exact fixups in this CTA's K range: acc += x*w_true - x*w_coded; pos = row in tile << 13 | k
    for (int e = fb[r]; e < fe[r]; e++) {
      const int pos = __ldg(fpos + e), rr = pos >> 13, k = pos & 8191, kb = k >> 7;
      if (kb < kb_lo || kb >= kb_hi || ((kb - kb_lo) & 7) != warp || (rr & 7) != g) continue;
      const float wv = __ldg(fval + 2 * e), cv = __ldg(fval + 2 * e + 1);
      const int h = rr >> 3;
#pragma unroll
      for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int c = 0; c < 2; c++) {
          const int n = 8 * j + 2 * t + c;
          if (n < m) {
            const float xv = __bfloat162float(x[(size_t)n * K + k]);
            acc[r][j][2 * h + c] = fmaf(xv, wv, fmaf(-xv, cv, acc[r][j][2 * h + c]));
          }
        }
    }
  }
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int c = 0; c < 2; c++) red[(warp * R + r * 16 + g + 8 * h) * NN + 8 * j + 2 * t + c] = acc[r][j][2 * h + c];
  __syncthreads();
  if (CS == 1) {
    for (int i = threadIdx.x; i < R * m; i += 256) {
      const int n = i / R, rr = i - n * R;
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) s += red[(w * R + rr) * NN + n];
      out[(size_t)n * N + T0 * 16 + rr] = __float2bfloat16(s);
    }
  } else {
    float* slots = red + 8 * R * NN;  // [CS][R*m]
    cl_wait();  // phase 1 complete: all CTAs of the cluster are running
    uint32_t dst0 = 0;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst0) : "r"(su32(slots + rank * R * m)), "r"(0));
    for (int i = threadIdx.x; i < R * m; i += 256) {
      const int n = i / R, rr = i - n * R;
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) s += red[(w * R + rr) * NN + n];
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(dst0 + 4u * i), "f"(s) : "memory");
    }
    cl_arrive_rel();  // phase 2: partials written into rank 0
    cl_wait_acq();
    if (rank == 0) {
      for (int i = threadIdx.x; i < R * m; i += 256) {
        const int n = i / R, rr = i - n * R;
        float s = slots[i];
#pragma unroll
        for (int q = 1; q < CS; q++) s += slots[q * R * m + i];
        out[(size_t)n * N + T0 * 16 + rr] = __float2bfloat16(s);
      }
    }
  }
}

template <int NJ, int RT, int UK, int CS, int MINB>
int64_t launch(const at::Tensor& Wc, const at::Tensor& x, at::Tensor& out, const at::Tensor& fptr, const at::Tensor& fpos,
               const at::Tensor& fval, int N, int K, int m) {
  constexpr int R = RT * 16;
  const int smem = 8 * R * 8 * NJ * 4 + (CS > 1 ? CS * R * m * 4 : 0);
  auto fn = zr2_kernel<NJ, RT, UK, CS, MINB>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
    if (CS > 1) cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  TORCH_CHECK(N % R == 0 && K % 128 == 0 && K <= 8192 && m <= 8 * NJ && (K / 128) >= CS, "zr2 shape");
  const int G = N / R * CS;
  cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, fn);
  int per = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, fn, 256, smem);
  auto stream = at::cuda::getCurrentCUDAStream();
  int ncl = 0;
  if (CS == 1) {
    fn<<<G, 256, smem, stream>>>(Wc.data_ptr<uint8_t>(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
                                 fptr.data_ptr<int>(), fpos.data_ptr<int>(), fval.data_ptr<float>(), N, K, m);
  } else {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaOccupancyMaxActiveClusters(&ncl, fn, &cfg);
    cudaError_t e = cudaLaunchKernelEx(&cfg, fn, Wc.data_ptr<uint8_t>(), (const __nv_bfloat16*)x.data_ptr(),
                                       (__nv_bfloat16*)out.data_ptr(), fptr.data_ptr<int>(), fpos.data_ptr<int>(),
                                       fval.data_ptr<float>(), N, K, m);
    TORCH_CHECK(e == cudaSuccess, "zr2 launch: ", cudaGetErrorString(e));
  }
  return ((int64_t)ncl << 48) | ((int64_t)per << 40) | ((int64_t)fa.localSizeBytes << 24) | ((int64_t)fa.numRegs << 12) | G;
}
}  // namespace zr2

int64_t zr2run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval,
            int64_t N, int64_t K, int64_t m, int64_t NJ, int64_t RT, int64_t UK, int64_t CS, int64_t MINB) {
#undef ZL
#define ZL(nj, rt, uk, cs, mb) if (NJ == nj && RT == rt && UK == uk && CS == cs && MINB == mb) return zr2::launch<nj, rt, uk, cs, mb>(Wc, x, out, fptr, fpos, fval, N, K, m);
  ZL(1, 1, 1, 2, 2)
  TORCH_CHECK(false, "no zr2 config ", NJ, " ", RT, " ", UK, " ", CS, " ", MINB);
  return 0;
}
"""
_zrow = _bgb_inline(name="okc_bf16_b7zrow_c12", cpp_sources="int64_t zrow4(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor tptr, at::Tensor tpos, at::Tensor tval, int64_t N, int64_t K, int64_t m, int64_t NT, int64_t KC, int64_t ST, int64_t CS, int64_t mode, int64_t SGN, int64_t PKN, int64_t LSN, int64_t FXN, int64_t SBKN, int64_t DAN, int64_t SAN, int64_t WFN);"
                    "int64_t zr2run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K, int64_t m, int64_t NJ, int64_t RT, int64_t UK, int64_t CS, int64_t MINB);",
                    cuda_sources=_ZROW_SRC, functions=["zrow4", "zr2run"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)


def _zk_pack(W, natural=False):
    """BF16 [N, K] -> dict(wc uint8 [N/16, K/128, 3200], fptr, fk, fd). Verifies exactness of every weight."""
    N, K = W.shape
    assert W.dtype == torch.bfloat16 and N % 16 == 0 and K % 128 == 0
    dev = W.device
    u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo, e1, s = u & 0xFF, (u >> 8) & 0x7F, u >> 15
    KB, T = K // 128, N // 16
    e1b = e1.view(N, KB, 128).long()
    cnt = torch.zeros(N, KB, 128, dtype=torch.int32, device=dev)
    cnt.scatter_add_(2, e1b, torch.ones_like(e1b, dtype=torch.int32))
    tab = cnt.topk(8, dim=2).indices  # [N, KB, 8] distinct exponent>>1 values
    idx = torch.empty_like(e1b)
    esc = torch.empty(N, KB, 128, dtype=torch.bool, device=dev)
    for r0 in range(0, N, 1024):  # chunked to bound the [.., 128, 8] temporaries
        eb, tb = e1b[r0:r0 + 1024].unsqueeze(-1), tab[r0:r0 + 1024].unsqueeze(-2)
        eq = eb == tb
        found = eq.any(-1)
        near = (eb - tb).abs().argmin(-1)
        idx[r0:r0 + 1024] = torch.where(found, eq.int().argmax(-1), near)
        esc[r0:r0 + 1024] = ~found
    e1d = tab.gather(2, idx).view(N, K)
    ud = (s << 15) | (e1d.int() << 8) | lo
    vd = (ud - (ud >= 32768).int() * 65536).to(torch.int16).view(torch.bfloat16)
    escv = esc.view(N, K)
    assert torch.equal(vd[~escv], W[~escv]), "table decode not exact"
    rows, ks = escv.nonzero(as_tuple=True)
    fptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
    fptr[1:] = torch.cumsum(torch.bincount(rows, minlength=N), 0).int()
    fk = ks.int().contiguous()
    fd = torch.stack([W[rows, ks].float(), vd[rows, ks].float()], 1).contiguous()  # true, coded
    if fk.numel() == 0:
        fk = torch.zeros(1, dtype=torch.int32, device=dev); fd = torch.zeros(2, dtype=torch.float32, device=dev)
    code = (s << 3) | idx.view(N, K).int()
    if natural:  # fragment s = 2p+f of a block covers k 16s..16s+15 in mma order (wgmma register A, x unpermuted)
        lo8 = lo.view(T, 2, 8, KB, 4, 2, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).reshape(T, KB, 2048)
        c = code.view(T, 2, 8, KB, 2, 2, 2, 2, 4, 2).permute(0, 3, 4, 2, 8, 5, 6, 1, 7, 9).reshape(T, KB, 1024, 2)
    else:
        lo8 = lo.view(T, 2, 8, KB, 4, 4, 2, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(T, KB, 2048)
        c = code.view(T, 2, 8, KB, 2, 2, 4, 2, 4).permute(0, 3, 4, 2, 6, 5, 7, 1, 8).reshape(T, KB, 1024, 2)
    cb = c[..., 0] | (c[..., 1] << 4)
    tabb = tab.view(T, 2, 8, KB, 8).permute(0, 3, 1, 2, 4).reshape(T, KB, 128).int()
    wc = torch.cat([lo8, cb, tabb], -1).to(torch.uint8).contiguous()
    return {"wc": wc, "fptr": fptr, "fk": fk, "fd": fd, "nfix": int(rows.numel()), "N": N, "K": K,
            "fix_rows": rows, "fix_ks": ks}



def _zrow_pack(W):
    """x_zk tile-major blocks [N/16, K/128, 3200] + per-(tile, kb) fixup CSR (pos = (row%16)<<7 | k%128, val = true, coded)."""
    P = _zk_pack(W)
    N, K = W.shape
    T, KB = N // 16, K // 128
    dev = W.device
    rows, ks = P["fix_rows"], P["fix_ks"]
    tb = (rows // 16) * KB + ks // 128
    order = torch.argsort(tb, stable=True)
    tb, rows, ks = tb[order], rows[order], ks[order]
    fptr = torch.zeros(T * KB + 1, dtype=torch.int32, device=dev)
    if rows.numel():
        fptr[1:] = torch.cumsum(torch.bincount(tb, minlength=T * KB), 0).int()
        fpos = (((rows % 16) << 7) | (ks % 128)).int().contiguous()
        fval = P["fd"][order].contiguous()
    else:
        fpos = torch.zeros(1, dtype=torch.int32, device=dev); fval = torch.zeros(2, dtype=torch.float32, device=dev)
    # per-tile list for hoisted fixups: pos = (row % 16) << 16 | k (absolute), same (true, coded) values
    tt = rows // 16
    tptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
    if rows.numel():
        tptr[1:] = torch.cumsum(torch.bincount(tt, minlength=T), 0).int()
        tpos = (((rows % 16) << 16) | ks).int().contiguous()
        tval = fval
    else:
        tpos = torch.zeros(1, dtype=torch.int32, device=dev); tval = torch.zeros(2, dtype=torch.float32, device=dev)
    return {"wc": P["wc"].contiguous(), "fptr": fptr, "fpos": fpos, "fval": fval, "tptr": tptr, "tpos": tpos, "tval": tval,
            "nfix": P["nfix"], "N": N, "K": K}

def _zrow_pack_sb(W, SBK):
    """BF16 [N, K] -> superblock z format (one 8-entry exp>>1 table per row per SBK 128-k blocks) + escape lists for zrow (tptr/tpos/tval,
    pos = row<<16 | k) and zr (fptr/fpos/fval, pos = row<<13 | k). Asserts every non-escape weight decodes exactly."""
    N, K = W.shape
    assert W.dtype == torch.bfloat16 and N % 16 == 0 and K % (128 * SBK) == 0
    dev = W.device
    u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo, e1, s = u & 0xFF, (u >> 8) & 0x7F, u >> 15
    KB, T, NSB = K // 128, N // 16, K // (128 * SBK)
    e1b = e1.view(N, NSB, 128 * SBK).long()
    cnt = torch.zeros(N, NSB, 128, dtype=torch.int32, device=dev)
    cnt.scatter_add_(2, e1b, torch.ones_like(e1b, dtype=torch.int32))
    tab = cnt.topk(8, dim=2).indices  # [N, NSB, 8]
    idx = torch.empty_like(e1b)
    esc = torch.empty(N, NSB, 128 * SBK, dtype=torch.bool, device=dev)
    for r0 in range(0, N, 512):
        eb, tb = e1b[r0:r0 + 512].unsqueeze(-1), tab[r0:r0 + 512].unsqueeze(-2)
        eq = eb == tb
        found = eq.any(-1)
        near = (eb - tb).abs().argmin(-1)
        idx[r0:r0 + 512] = torch.where(found, eq.int().argmax(-1), near)
        esc[r0:r0 + 512] = ~found
    e1d = tab.gather(2, idx).view(N, K)
    ud = (s << 15) | (e1d.int() << 8) | lo
    vd = (ud - (ud >= 32768).int() * 65536).to(torch.int16).view(torch.bfloat16)
    escv = esc.view(N, K)
    assert torch.equal(vd[~escv], W[~escv]), "table decode not exact"
    rows, ks = escv.nonzero(as_tuple=True)
    code = (s << 3) | idx.view(N, K).int()
    lo8 = lo.view(T, 2, 8, KB, 4, 4, 2, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(T, KB, 2048)
    c = code.view(T, 2, 8, KB, 2, 2, 4, 2, 4).permute(0, 3, 4, 2, 6, 5, 7, 1, 8).reshape(T, KB, 1024, 2)
    cb = c[..., 0] | (c[..., 1] << 4)
    blk = torch.cat([lo8, cb], -1).view(T, NSB, SBK * 3072)
    tabb = tab.view(T, 2, 8, NSB, 8).permute(0, 3, 1, 2, 4).reshape(T, NSB, 128).int()
    wc = torch.cat([blk, tabb], -1).to(torch.uint8).contiguous()  # [T, NSB, SBK*3072 + 128]
    fd = torch.stack([W[rows, ks].float(), vd[rows, ks].float()], 1).contiguous()
    tile = rows // 16
    ptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
    if rows.numel():
        order = torch.argsort(tile, stable=True)
        rows, ks, fd, tile = rows[order], ks[order], fd[order], tile[order]
        ptr[1:] = torch.cumsum(torch.bincount(tile, minlength=T), 0).int()
        tpos = (((rows % 16) << 16) | ks).int().contiguous()
        fpos = (((rows % 16) << 13) | ks).int().contiguous()
    else:
        tpos = torch.zeros(1, dtype=torch.int32, device=dev); fpos = tpos.clone(); fd = torch.zeros(2, dtype=torch.float32, device=dev)
    return {"wc": wc, "tptr": ptr, "tpos": tpos, "tval": fd, "fptr": ptr, "fpos": fpos, "fval": fd, "nfix": int(rows.numel()),
            "N": N, "K": K, "SBK": SBK}


LT_PIN = {("pooler", 256): (0, 3)}   # (reduction mask, heuristic index); m256 only (x_z1lt A/B: m128 pin showed no gain)
LT_LIST_LEN = 8
LT_WS_BYTES = 32 << 20
LT_DISPATCH = True
ZR7_DISPATCH = True
# (layer, exact m) -> (NT, KC, ST, CS); measured only at these m (x_zrow4drv); other m keep the held paths
# (layer, exact m) -> (NT, KC, ST, CS, SG, PK, LS, FX, SBK, DA, SA, WF); bf16-B b4: DA/SA = zrow cluster-tail options (qkv CS3 shapes); b5: WF = W bulk issued before the stage's x boxes; b6: + qkv/pooler m1 on zrow, unpooler m32 PK1, WF on unpooler m16/m32 + pooler m16; b7: FX1 at qkv/unpooler m32, unpooler-slice m8 / o m8 / o m16 on zrow; bf16-B: SG/LS, PK where measured best, FX = helper-warp escape corrections,
# SBK = 128-k blocks per shared exponent table (1 = held 12.5 bit/w format, 4 = 12.125)
ZR7_CFG = {('unpooler', 16): (4, 2, 4, 1, 1, 0, 1, 0, 1, 0, 0, 1), ('pooler', 16): (2, 4, 4, 1, 1, 1, 1, 1, 4, 0, 0, 1), ('qkv_gate', 16): (4, 2, 4, 3, 1, 0, 1, 0, 1, 0, 1, 1), ('pooler', 32): (2, 4, 3, 1, 1, 1, 1, 1, 4, 0, 0, 1), ('qkv_gate', 8): (4, 2, 4, 3, 1, 0, 1, 1, 1, 0, 1, 1), ('unpooler', 32): (4, 2, 4, 1, 1, 1, 1, 1, 1, 0, 0, 1), ('qkv_gate', 32): (4, 2, 4, 3, 1, 1, 1, 1, 1, 1, 1, 1), ('pooler', 8): (2, 4, 4, 1, 1, 1, 1, 1, 4, 0, 0, 1), ('qkv_gate', 1): (4, 2, 4, 3, 1, 0, 1, 1, 1, 0, 1, 1), ('pooler', 1): (2, 4, 4, 1, 1, 1, 1, 1, 4, 0, 0, 1), ('unpooler', 8): (1, 8, 2, 2, 1, 0, 1, 1, 1, 1, 1, 1), ('o', 8): (4, 2, 4, 1, 1, 0, 1, 1, 1, 0, 0, 1), ('o', 16): (4, 2, 6, 1, 1, 0, 1, 1, 1, 0, 0, 1)}




# (layer, exact m) -> zr2 (NJ, RT, UK, CS, MINB): zr with a CS-CTA cluster split-K (bf16-B bfB-sweep1: qkv m1 vs rp1)
ZR2_CFG = {("qkv_gate", 1): (1, 1, 1, 2, 2)}

# ===== component LW0 (prefill-B, BF16 board, Oct 27): zero-workspace cuBLASLt picks for verify-16 / verify-32 (see bf16/make_lw0.py)
_LW0_SRC = r"""
#include <torch/extension.h>
#include <cublasLt.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
namespace lw0 {
static cublasLtHandle_t H = nullptr;
struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; std::vector<cublasLtMatmulHeuristicResult_t> res; };
static std::vector<Plan> plans;
}
int64_t lw0_plan(int64_t M, int64_t N, int64_t K, int64_t want) {
  using namespace lw0;
  if (!H) cublasLtCreate(&H);
  Plan p;
  cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t t = CUBLAS_OP_T, n = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t));
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &n, sizeof(n));
  cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, N);
  cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
  size_t w = 0; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &w, sizeof(w));
  p.res.resize(want); int got = 0;
  cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(H, p.op, p.a, p.b, p.c, p.c, pref, (int)want, p.res.data(), &got);
  if (s != CUBLAS_STATUS_SUCCESS) got = 0;
  p.res.resize(got);
  cublasLtMatmulPreferenceDestroy(pref);
  plans.push_back(p);
  return ((int64_t)(plans.size() - 1) << 16) | got;
}
void lw0_run(int64_t pid, int64_t ai, torch::Tensor x, torch::Tensor W, torch::Tensor y) {
  using namespace lw0;
  Plan& p = plans[pid];
  float one = 1.f, zero = 0.f;
  cublasStatus_t s = cublasLtMatmul(H, p.op, &one, W.data_ptr(), p.a, x.data_ptr(), p.b, &zero, y.data_ptr(), p.c,
                                    y.data_ptr(), p.c, &p.res[ai].algo, nullptr, 0, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "lw0 cublasLtMatmul failed ", (int)s);
}
std::vector<int64_t> lw0_info(int64_t pid, int64_t ai) {
  using namespace lw0;
  Plan& p = plans[pid]; int v[3] = {0, 0, 0}; size_t sz;
  cublasLtMatmulAlgoConfigGetAttribute(&p.res[ai].algo, CUBLASLT_ALGO_CONFIG_ID, &v[0], sizeof(int), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&p.res[ai].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &v[1], sizeof(int), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&p.res[ai].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &v[2], sizeof(int), &sz);
  return {v[0], v[1], v[2], (int64_t)p.res[ai].workspaceSize};
}
"""
_lw0 = _bgb_inline(name="pfb_bf16_lw0_v1", cpp_sources=_LW0_SRC, functions=["lw0_plan", "lw0_run", "lw0_info"], with_cuda=True,
                   extra_ldflags=["-lcublasLt"], extra_cflags=["-O2"], verbose=False)
LW0_PICKS = {('qkv_gate', 128): 92, ('pooler', 128): 134, ('qkv_gate', 256): 134, ('pooler', 256): 183}   # (layer, m) -> cuBLASLt tile id (split-K 1, zero workspace); pfB-e68 / e69


def _lw0_prepare(state, weights):
    pins = {}
    dev = weights["pooler"].device
    g = torch.Generator(device=dev).manual_seed(20261027)
    for (layer, m), tile in LW0_PICKS.items():
        w = state.get(layer)
        if w is None or w.dtype != torch.bfloat16:
            continue
        n, k = w.shape
        code = _lw0.lw0_plan(m, n, k, 128)
        pid, got = code >> 16, code & 0xFFFF
        ai = next((a for a in range(got) if list(_lw0.lw0_info(pid, a))[1:4] == [tile, 1, 0]), None)
        if ai is None:
            print("lw0: tile", tile, "not offered for", layer, m, "(keeps its path)", flush=True)
            continue
        x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
        x[0].zero_(); x[0, 17] = 32.0   # one-hot row: its output is exactly 32 x column 17 of W
        y = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        _lw0.lw0_run(pid, ai, x, w, y)
        ref = (x.double() @ w.double().t())
        err = ((y.double() - ref).norm() / ref.norm()).item()
        rows = ((y.double() - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30))
        ok = err < 5e-3 and rows.max().item() < 2e-2 and torch.equal(y[0], (w[:, 17].double() * 32.0).to(torch.bfloat16))
        if ok:
            pins[(layer, m)] = (pid, ai, n, k)
        print("lw0 pin" if ok else "lw0 REJECTED", layer, m, "tile", tile, "algo", list(_lw0.lw0_info(pid, ai)), "rel", round(err, 6), flush=True)
    state["lw0_pins"] = pins


def _lt_prepare(state, weights):
    state["lt_ws"] = torch.zeros(LT_WS_BYTES, dtype=torch.uint8, device=weights["pooler"].device)
    pins = {}
    for (layer, m), (mask, ai) in LT_PIN.items():
        w = state[layer]
        n, k = w.shape
        code = _lt.plan(0, m, n, k, LT_WS_BYTES, mask)
        pid, na = code // 100, code % 100
        if na == LT_LIST_LEN and ai < na:
            pins[(layer, m)] = (pid, ai, n, k)
            print("db9-lt pin", layer, m, "algo", [_lt.algo_info(pid, ai, a) for a in range(6)], flush=True)
        else:
            print("db9-lt pin unavailable (falls back to the normal path):", layer, m, "list", na, flush=True)
    state["lt_pins"] = pins


# ===== component OR (prefill-A, BF16 board, Oct 27): o projection at m = 16, all weight bytes requested at entry (see bf16/gen_or.py)
_OR_SRC = r"""
#include <cuda_bf16.h>
#include <stdint.h>
namespace pfaor {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
constexpr int XS = 1032;   // padded x row (bf16): 2064 B, consecutive rows 4 banks apart
constexpr int PR = 68;     // partial row stride: 64 W rows + 4
template <int M, int KG>
__global__ void __launch_bounds__(128 * KG, 1) or_k(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y) {
  extern __shared__ __align__(16) uint8_t sm[];
  constexpr int NT = 128 * KG, KS = 64 / KG;   // threads, k-steps per warp
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(sm);                       // [M][XS]
  float* part = reinterpret_cast<float*>(sm + M * XS * 2);                        // [KG][M][PR]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rt = warp & 3, kg = warp >> 2;
  constexpr int XCH = M * 128;                                                    // 16-B chunks of x
  uint4 xv[XCH / NT];
#pragma unroll
  for (int i = 0; i < XCH / NT; i++) xv[i] = __ldg(reinterpret_cast<const uint4*>(x) + tid + NT * i);
  const uint4* wp = Wp + (size_t)(blockIdx.x * (4 * KG) + warp) * KS * 32 + lane;   // [c][warp][s][lane]
  uint4 wa[KS];
#pragma unroll
  for (int s = 0; s < KS; s++) wa[s] = __ldg(wp + 32 * s);
#pragma unroll
  for (int i = 0; i < XCH / NT; i++) {
    const int ch = tid + NT * i, row = ch >> 7, col = ch & 127;
    *reinterpret_cast<uint4*>(xs + row * XS + col * 8) = xv[i];
  }
  __syncthreads();
  const int mi = lane >> 3, mr = lane & 7;   // ldmatrix.x4: matrix mi = (token block mi / 2, k half mi % 2), row mr
#pragma unroll
  for (int grp = 0; grp < M / 16; grp++) {
    float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint32_t base = su32(xs + (16 * grp + 8 * (mi >> 1) + mr) * XS + (1024 / KG) * kg + 8 * (mi & 1));
#pragma unroll
    for (int s = 0; s < KS; s++) {
      uint32_t b0, b1, b2, b3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(base + 32 * s));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3])
                   : "r"(wa[s].x), "r"(wa[s].y), "r"(wa[s].z), "r"(wa[s].w), "r"(b0), "r"(b1));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3])
                   : "r"(wa[s].x), "r"(wa[s].y), "r"(wa[s].z), "r"(wa[s].w), "r"(b2), "r"(b3));
    }
    float* pp = part + kg * M * PR + 16 * rt;   // C: c0 (row g, token 2t), c1 (g, 2t + 1), c2 / c3 rows g + 8
#pragma unroll
    for (int n = 0; n < 2; n++) {
      const int tk = 16 * grp + 8 * n + 2 * t;
      pp[tk * PR + g] = c[n][0]; pp[(tk + 1) * PR + g] = c[n][1];
      pp[tk * PR + g + 8] = c[n][2]; pp[(tk + 1) * PR + g + 8] = c[n][3];
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 64 * M / NT; i++) {
    const int o = tid + NT * i, tok = o >> 6, r = o & 63;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int k = 0; k < KG; k += 2) { s0 += part[(k * M + tok) * PR + r]; s1 += part[((k + 1) * M + tok) * PR + r]; }
    y[(size_t)tok * 8192 + blockIdx.x * 64 + r] = __float2bfloat16(s0 + s1);
  }
}
}
namespace pfaufe {
__device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
constexpr int PR = 20;   // partial row stride: 16 rows + 4
// 64 CTAs x 1024 threads; CTA c owns W rows [16 c, 16 c + 16), warp w takes k [128 w, 128 w + 128). Lane (g, t)'s LDG.128 of x row g at
// k0 = 128 w + 32 j + 8 t holds (k0 + 0,1 | 2,3 | 4,5 | 6,7): the B fragments (b0, b1) of k-step 2 j (.x, .y) and 2 j + 1 (.z, .w) in a
// virtual k order; prepare() packs the A fragments (rows g, g + 8) in the same order.
__global__ void __launch_bounds__(1024, 1) ufe_k(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x, int m, __nv_bfloat16* __restrict__ y) {
  __shared__ __align__(16) float part[32 * 8 * PR];   // [warp][token][row]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const __nv_bfloat16* xp = x + (size_t)g * 4096 + warp * 128 + 8 * t;
  uint4 xr[4];
#pragma unroll
  for (int j = 0; j < 4; j++) xr[j] = g < m ? __ldg(reinterpret_cast<const uint4*>(xp + 32 * j)) : make_uint4(0u, 0u, 0u, 0u);
  const uint4* wp = Wp + ((size_t)blockIdx.x * 32 + warp) * 8 * 32 + lane;   // [c][warp][j][u][lane]
  uint4 wa[8];
#pragma unroll
  for (int s = 0; s < 8; s++) wa[s] = __ldg(wp + 32 * s);
  float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 4; j++) {
    mma(c, wa[2 * j].x, wa[2 * j].y, wa[2 * j].z, wa[2 * j].w, xr[j].x, xr[j].y);
    mma(c, wa[2 * j + 1].x, wa[2 * j + 1].y, wa[2 * j + 1].z, wa[2 * j + 1].w, xr[j].z, xr[j].w);
  }
  float* pp = part + warp * 8 * PR;   // C: c0 (row g, token 2t), c1 (g, 2t + 1), c2 / c3 rows g + 8
  pp[(2 * t) * PR + g] = c[0]; pp[(2 * t + 1) * PR + g] = c[1]; pp[(2 * t) * PR + g + 8] = c[2]; pp[(2 * t + 1) * PR + g + 8] = c[3];
  __syncthreads();
  if (tid < 128) {
    const int tok = tid >> 4, row = tid & 15;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
    for (int w = 0; w < 32; w += 4) {
      s0 += part[(w * 8 + tok) * PR + row]; s1 += part[((w + 1) * 8 + tok) * PR + row];
      s2 += part[((w + 2) * 8 + tok) * PR + row]; s3 += part[((w + 3) * 8 + tok) * PR + row];
    }
    if (tok < m) y[(size_t)tok * 1024 + blockIdx.x * 16 + row] = __float2bfloat16((s0 + s1) + (s2 + s3));
  }
}
}
void pfa_ufe_launch(const void* w, const void* x, int m, void* y, cudaStream_t st) {   // unpooler slice, m <= 8
  pfaufe::ufe_k<<<64, 1024, 0, st>>>(reinterpret_cast<const uint4*>(w), reinterpret_cast<const __nv_bfloat16*>(x), m, reinterpret_cast<__nv_bfloat16*>(y));
}

void pfa_or_launch(const void* w, const void* x, void* y, cudaStream_t st) {   // plain CUDA launcher: no torch headers in this .cu (cold build 22 s vs 39)
  constexpr int SMEM = 16 * pfaor::XS * 2 + 8 * 16 * pfaor::PR * 4;
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(pfaor::or_k<16, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); set = true; }
  pfaor::or_k<16, 8><<<128, 1024, SMEM, st>>>(reinterpret_cast<const uint4*>(w), reinterpret_cast<const __nv_bfloat16*>(x),
                                              reinterpret_cast<__nv_bfloat16*>(y));
}
"""
_OR_CPP = r"""
#include <ATen/cuda/CUDAContext.h>
void pfa_or_launch(const void* w, const void* x, void* y, cudaStream_t st);
void or_run(torch::Tensor Wp, torch::Tensor x, torch::Tensor y) { pfa_or_launch(Wp.data_ptr(), x.data_ptr(), y.data_ptr(), at::cuda::getCurrentCUDAStream().stream()); }
void pfa_ufe_launch(const void* w, const void* x, int m, void* y, cudaStream_t st);
void ufe_run(torch::Tensor Wp, torch::Tensor x, torch::Tensor y, int64_t m) { pfa_ufe_launch(Wp.data_ptr(), x.data_ptr(), (int)m, y.data_ptr(), at::cuda::getCurrentCUDAStream().stream()); }
"""
_or = _bgb_inline(name="pfa_bf16_orue_v1", cpp_sources=_OR_CPP, cuda_sources=_OR_SRC, functions=["or_run", "ufe_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def _ufe_pack(Ws):
    """unpooler slice [1024, 4096] bf16 -> [c 64][warp 32][j 4][u 2][g 8][t 4][q 2][hi 2] words = W[16 c + 8 hi + g][word 64 warp + 16 j + 4 t + 2 u + q]
    (lane = 4 g + t; uint4 (q, hi) = the mma A fragment of k-step 2 j + u in the virtual k order of x's B fragments)."""
    w = Ws.contiguous().view(torch.int32).view(64, 2, 8, 32, 4, 4, 2, 2)   # [c][hi][g][warp][j][t][u][q]
    return w.permute(0, 3, 4, 6, 2, 5, 7, 1).contiguous().view(-1).view(torch.uint8)


def _or_pack(W):
    """o W [8192, 1024] bf16 -> [c 128][kg 8][rt 4][s 8][g 8][t 4][h 2][hi 2] words = W[64 c + 16 rt + 8 hi + g][word 64 kg + 8 s + 4 h + t]
    (lane = 4 g + t; uint4 (h, hi) = mma A fragment (a0, a1, a2, a3); one coalesced LDG.128 per warp and k-step)."""
    w = W.contiguous().view(torch.int32).view(128, 4, 2, 8, 8, 8, 2, 4)   # [c][rt][hi][g][kg][s][h][t]
    return w.permute(0, 4, 1, 5, 3, 7, 6, 2).contiguous().view(-1).view(torch.uint8)


# ===== component BFCZ (bf16-C, BF16 board, Oct 27): unpooler at m = 128 on a z12 register-A split-K wgmma kernel
# (ops/clean-max/bf16-C/bgz5.py + gen_uz1.py). 128 W rows x 128 tokens per CTA, 2 consumer warpgroups decode lossless 12.5-bit
# weights into wgmma A registers; K split in two across a 2-CTA cluster, partials swapped through DSMEM; FP32 accumulation;
# the ~7 escapes are added exactly in FP32 (x * w_true - x * w_coded).
def _bfcz_wg(n):
    nd = n // 2
    d = ",".join(f"%{i}" for i in range(nd))
    a = ",".join(f"%{nd + i}" for i in range(4))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return (f'__device__ __forceinline__ void wgrs{n}(float* d, const uint32_t* a, uint64_t db) {{\n'
            f'  asm volatile("{{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 '
            f'{{{d}}}, {{{a}}}, %{nd + 4}, p, 1, 1, 0; }}"\n'
            f'    : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));\n}}\n')


_BFCZ_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
namespace bfczlxrnk {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ uint32_t lopf2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r; asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, int par) {
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }" :: "r"(su32(b)), "r"(par) : "memory"); }
__device__ __forceinline__ void bulk(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)) : "memory"); }
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(su32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(su32(bar)) : "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
@@WG@@
template <int NT> __device__ __forceinline__ void wgr(float* d, const uint32_t* a, uint64_t db) {
  if constexpr (NT == 128) wgrs128(d, a, db); else wgrs256(d, a, db);
}
template <int NT> __device__ __forceinline__ void fence_d(float* d) {
#pragma unroll
  for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void keep4(uint32_t (&a)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; i++) asm volatile("" :: "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]));
}
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// 4 k16 A fragments (one 64-k half block of a 16-row tile) from natural-k z units: lo bytes [pp][lane][16], codes [lane][16]
template <int MODE>
__device__ __forceinline__ void decode4(const uint8_t* lob, const uint8_t* cdb, uint2 tg, uint2 th, int lane, uint32_t (&a)[4][4], uint32_t& sink) {
#pragma unroll
  for (int pp = 0; pp < 2; pp++) {
    const uint4 lo = *(const uint4*)(lob + pp * 512 + lane * 16);
    if (MODE == 1) { a[2 * pp][0] = lo.x; a[2 * pp][1] = lo.y; a[2 * pp][2] = lo.z; a[2 * pp][3] = lo.w;
                     a[2 * pp + 1][0] = lo.y; a[2 * pp + 1][1] = lo.z; a[2 * pp + 1][2] = lo.w; a[2 * pp + 1][3] = lo.x; continue; }
    const uint4 cw = *(const uint4*)(cdb + lane * 16);
#pragma unroll
    for (int f = 0; f < 2; f++) {
      const uint32_t L0 = f ? lo.z : lo.x, L1 = f ? lo.w : lo.y;
      const uint32_t C = pp ? (f ? cw.w : cw.z) : (f ? cw.y : cw.x);
      const uint32_t ch = C >> 16;
      const uint32_t mg = prmt(tg.x, tg.y, C & 0x7777u), mh = prmt(th.x, th.y, ch & 0x7777u);
      const uint32_t pg = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, C), ph = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, ch);
      const uint32_t hg = lopf2(mg, pg << 1, 0x80808080u), hh = lopf2(mh, ph << 1, 0x80808080u);
      if (MODE == 3) {
        sink ^= prmt(L0, hg, 0x5140) ^ prmt(L0, hg, 0x7362) ^ prmt(L1, hh, 0x5140) ^ prmt(L1, hh, 0x7362);
        a[2 * pp + f][0] = L0; a[2 * pp + f][1] = L1; a[2 * pp + f][2] = C; a[2 * pp + f][3] = ch;
      } else {
        a[2 * pp + f][0] = prmt(L0, hg, 0x5140); a[2 * pp + f][2] = prmt(L0, hg, 0x7362);
        a[2 * pp + f][1] = prmt(L1, hh, 0x5140); a[2 * pp + f][3] = prmt(L1, hh, 0x7362);
      }
    }
  }
}

constexpr int MAXF = 8;   // escape corrections per CTA (pack() asserts every 128-row tile has at most MAXF escapes)
template <int NT, int ST, int MODE, int L1B, int OUT>
__global__ void __launch_bounds__(384, 1) bgz_kernel(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mo, const uint8_t* __restrict__ Wc,
    __nv_bfloat16* __restrict__ out, float* __restrict__ ws, int* __restrict__ sy, const int* __restrict__ fptr,
    const int* __restrict__ fpos, const float* __restrict__ fval, const __nv_bfloat16* __restrict__ xg, int N, int K, int m, int S,
    long long* __restrict__ stamps) {
  constexpr int G = 8, XB = NT * 128, W0 = G * 1664, W1 = G * 1536, SB = (XB + W0 + 1023) / 1024 * 1024, NV = NT / 2, IB = 64 * NT * 4;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* inbox = smem + ST * SB;
  uint64_t* full = reinterpret_cast<uint64_t*>(inbox + IB);
  uint64_t* empty = full + ST;
  uint64_t* ibar = empty + ST;
  uint64_t* xbar = ibar + 1;   // helper warp: fixups ready
  uint64_t* ibar1 = xbar + 1;   // bf16-N XS: inbox barrier of warpgroup 1
  int* s_tk = reinterpret_cast<int*>(ibar1 + 1);   // [0..1] ticket, [2] fixup count, [4..4+MAXF) fixup rows
  float* fixbuf = reinterpret_cast<float*>(s_tk + 4 + MAXF);   // [MAXF][NT]
  long long* stp = stamps + 8 * (size_t)((blockIdx.z * gridDim.y + blockIdx.y) * 2 + blockIdx.x);
  static_assert(OUT == 1, "bf16-N XS: token-split exchange, TMA store only");
  if (threadIdx.x == 0) (void)0;
  const int tid = threadIdx.x, wg = tid >> 7;
  const int rank = blockIdx.x & 1, tile = blockIdx.y, pair = blockIdx.z;
  const int s = 2 * pair + rank, KB = K / 128, nblk = KB / S, kb0 = s * nblk, nk = 2 * nblk, row_base = tile * 128;
  if (tid == 0) {
    for (int i = 0; i < ST; i++) { mbar_init(full + i, 1); mbar_init(empty + i, 8); }
    mbar_init(ibar, 1);
    mbar_init(xbar, 1);
    mbar_init(ibar1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect(ibar, IB / 2); mbar_expect(ibar1, IB / 2);   // bf16-N XS: 16 KB per warpgroup inbox
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (tid == 256) {
      const uint8_t* wsrc = Wc + ((size_t)tile * KB + kb0) * (G * 3200);
      for (int i = 0; i < nk; i++) {
        const int sl = i % ST, h = i & 1;
        if (i >= ST) mbar_wait(empty + sl, ((i / ST) - 1) & 1);
        uint8_t* st = smem + sl * SB;
        mbar_expect(full + sl, (m < NT ? m : NT) * 128 + (h ? W1 : W0));   // bf16-C c17: x box of min(m, NT) rows
        bulk(st + XB, wsrc + (size_t)(i >> 1) * (G * 3200) + (h ? W0 : 0), h ? W1 : W0, full + sl);   // W first: from DRAM
        tma2d(st, &mx, (kb0 + (i >> 1)) * 128 + 64 * h, 0, full + sl);
      }
      (void)0;
    } else if (MODE == 0 && (tid >> 5) == 9) {   // helper warp: this CTA's escapes (<= MAXF per 128-row tile) -> fixbuf
      const int lane = tid & 31;
      const int e0 = __ldg(fptr + tile), ne = __ldg(fptr + tile + 1) - e0;
      int pos = 0; float wv = 0.f, cv = 0.f;
      if (lane < ne) { pos = __ldg(fpos + e0 + lane); wv = __ldg(fval + 2 * (e0 + lane)); cv = __ldg(fval + 2 * (e0 + lane) + 1); }
      const int kk = pos & 8191;
      unsigned msk = __ballot_sync(0xffffffffu, lane < ne && (kk >> 7) >= kb0 && (kk >> 7) < kb0 + nblk);
      int cnt = 0;
      while (msk) {
        const int j = __ffs(msk) - 1;
        msk &= msk - 1;
        const int pj = __shfl_sync(0xffffffffu, pos, j);
        const float wj = __shfl_sync(0xffffffffu, wv, j), cj = __shfl_sync(0xffffffffu, cv, j);
        const int kj = pj & 8191;
#pragma unroll
        for (int i = 0; i < NT / 32; i++) {
          const int n = lane + 32 * i;
          const float xv = n < m ? __bfloat162float(xg[(size_t)n * K + kj]) : 0.f;
          fixbuf[cnt * NT + n] = fmaf(xv, wj, -xv * cj);   // x * w_true - x * w_coded, exact products
        }
        if (lane == 0) s_tk[4 + cnt] = pj >> 13;   // row within the CTA's 128
        cnt++;
      }
      __syncwarp();
      if (lane == 0) {
        s_tk[2] = cnt;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(xbar)) : "memory");
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int t = tid & 127, warp = t >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3, tl = wg * 4 + warp;
  float d[NV];
#pragma unroll
  for (int i = 0; i < NV; i++) d[i] = 0.f;
  uint32_t a0[4][4], a1[4][4];
  uint32_t sink = 0;
  uint2 tg = make_uint2(0, 0), th = make_uint2(0, 0);
  int sl_ = 0, ph_ = 0, sp_ = 0;   // bf16-C lean loop: ring slot, phase and previous slot advanced incrementally
#define BZ_STEP(I, A, AP) do { \
    const int sl = sl_, h = (I) & 1; \
    mbar_wait(full + sl, ph_); \
    if ((I) == 0 && t == 0) (void)0; \
    const uint8_t* stg_ = smem + sl * SB; \
    if (MODE != 2) { \
      const uint8_t* wp = stg_ + XB + tl * (h ? 1536 : 1664); \
      if (h == 0) { tg = *(const uint2*)(wp + 1536 + g * 8); th = *(const uint2*)(wp + 1536 + 64 + g * 8); } \
      decode4<MODE>(wp, wp + 1024, tg, th, lane, A, sink); \
      fence_d<NT>(d); \
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); \
      const uint64_t db = make_desc(su32(stg_)); \
      wgr<NT>(d, A[0], db); wgr<NT>(d, A[1], db + 2); wgr<NT>(d, A[2], db + 4); wgr<NT>(d, A[3], db + 6); \
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); \
      fence_d<NT>(d); \
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); \
      keep4(AP); fence_d<NT>(d); \
      if ((I) > 0 && lane == 0) mbar_arrive(empty + sp_); \
    } else { __syncwarp(); if (lane == 0) mbar_arrive(empty + sl); } \
    sp_ = sl_; if (++sl_ == ST) { sl_ = 0; ph_ ^= 1; } \
  } while (0)
  for (int i = 0; i + 1 < nk; i += 2) { BZ_STEP(i, a0, a1); BZ_STEP(i + 1, a1, a0); }
#undef BZ_STEP
  if (MODE != 2) { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); keep4(a0); keep4(a1); fence_d<NT>(d); }
  if (MODE == 3 && sink == 0x9E3779B9u) d[0] += 1.f;
  if (MODE == 0) {   // escape corrections (computed by the helper warp during the main loop)
    asm volatile("{ .reg .pred p; XW_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], 0; @!p bra XW_%=; }" :: "r"(su32(xbar)) : "memory");
    const int nf = s_tk[2];
    for (int e = 0; e < nf; e++) {
      const int r = s_tk[4 + e];   // row within the CTA's 128
      if ((r >> 6) == wg && ((r >> 4) & 3) == warp && (r & 7) == g) {
        const int hh = (r >> 3) & 1;
#pragma unroll
        for (int c = 0; c < NT / 8; c++)
#pragma unroll
          for (int b = 0; b < 2; b++) {
            const float v = fixbuf[e * NT + 8 * c + 2 * tq + b];
            if (hh) d[4 * c + 2 + b] += v; else d[4 * c + b] += v;
          }
      }
    }
  }
  if (t == 0) (void)0;
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the peer has started: its inbox barrier is live
  if (L1B) asm volatile("bar.sync 3, 256;" ::: "memory");      // both warpgroups are done with the ring
  if (wg != rank && L1B) {   // stage the partial in our (free) ring, then one bulk copy into the peer's inbox
    float4* sg = reinterpret_cast<float4*>(smem);
#pragma unroll
    for (int j = 0; j < NV / 4; j++) sg[j * 128 + t] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    wg_bar(1 + wg);
    if (t == 0) {
      const uint32_t dst = mapa(su32(inbox), rank ^ 1), bb = mapa(su32(ibar), rank ^ 1);
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(dst), "r"(su32(smem)), "r"(IB), "r"(bb) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    return;
  }
  {   // bf16-N XS: keep tokens [64 rank, +64) of this warpgroup's rows, push the other 64 tokens to the peer's same warpgroup
    uint8_t* myin = inbox + wg * (IB / 2);
    const uint32_t ib = mapa(su32(myin), rank ^ 1), bb = mapa(su32(wg ? ibar1 : ibar), rank ^ 1);
#define XS_PUSH(OFF) _Pragma("unroll") for (int jj = 0; jj < NV / 8; jj++) { \
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" \
                   :: "r"(ib + (jj * 128 + t) * 16), "f"(d[4 * ((OFF) + jj)]), "f"(d[4 * ((OFF) + jj) + 1]), "f"(d[4 * ((OFF) + jj) + 2]), \
                      "f"(d[4 * ((OFF) + jj) + 3]), "r"(bb) : "memory"); }
    if (rank == 0) { XS_PUSH(NV / 8) } else { XS_PUSH(0) }
#undef XS_PUSH
    asm volatile("{ .reg .pred p; IX_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra IX_%=; }"
                 :: "r"(su32(wg ? ibar1 : ibar)) : "memory");
    const float4* ip = reinterpret_cast<const float4*>(myin);
#define XS_ADD(OFF) _Pragma("unroll") for (int jj = 0; jj < NV / 8; jj++) { const float4 v = ip[jj * 128 + t]; \
      d[4 * ((OFF) + jj)] += v.x; d[4 * ((OFF) + jj) + 1] += v.y; d[4 * ((OFF) + jj) + 2] += v.z; d[4 * ((OFF) + jj) + 3] += v.w; }
    if (rank == 0) { XS_ADD(0) } else { XS_ADD(NV / 8) }
#undef XS_ADD
  }
  if (S > 2) {
    const int key = tile * 2 + rank;
    int* tick = sy + key;
    int* flag = sy + 4096 + key;
    float4* wsp = reinterpret_cast<float4*>(ws) + (size_t)key * (NV / 4) * 128;
    if (t == 0) s_tk[0] = atomicAdd(tick, 1);
    wg_bar(1 + wg);
    if (s_tk[0] == 0) {
#pragma unroll
      for (int j = 0; j < NV / 4; j++) __stcg(wsp + j * 128 + t, make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]));
      __threadfence();
      wg_bar(1 + wg);
      if (t == 0) { __threadfence(); asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(flag), "r"(1) : "memory"); }
      return;
    }
    if (t == 0) {
      int v;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory"); } while (v == 0);
    }
    wg_bar(1 + wg);
#pragma unroll
    for (int j = 0; j < NV / 4; j++) {
      const float4 v = __ldcg(wsp + j * 128 + t);
      d[4 * j] += v.x; d[4 * j + 1] += v.y; d[4 * j + 2] += v.z; d[4 * j + 3] += v.w;
    }
    if (t == 0) { flag[0] = 0; tick[0] = 0; }
  }
  wg_bar(1 + wg);
  const int row0 = row_base + 64 * wg;   // bf16-N XS: this warpgroup's rows, tokens [64 rank, +64)
  if (OUT == 1) {   // [64 tokens][64 rows] bf16, 128 B per token row, 16-B chunks swizzled (chunk ^ token % 8) = TMA SWIZZLE_128B; one TMA store
    uint8_t* T = inbox + wg * (IB / 2);
    const int r = 16 * warp + g;
#define XS_STAGE(OFF) _Pragma("unroll") for (int jj = 0; jj < NV / 8; jj++) _Pragma("unroll") for (int b = 0; b < 2; b++) { \
        const int n = 8 * jj + 2 * tq + b; \
        _Pragma("unroll") for (int hh = 0; hh < 2; hh++) { \
          const int rr = r + 8 * hh, ch = (rr >> 3) ^ (n & 7); \
          *reinterpret_cast<__nv_bfloat16*>(T + n * 128 + ch * 16 + (rr & 7) * 2) = __float2bfloat16(d[4 * ((OFF) + jj) + 2 * hh + b]); } }
    if (rank == 0) { XS_STAGE(0) } else { XS_STAGE(NV / 8) }
#undef XS_STAGE
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    wg_bar(1 + wg);
    if (t == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"(&mo), "r"(row0), "r"(64 * rank), "r"(su32(T)) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  } else {
    __nv_bfloat16* T = reinterpret_cast<__nv_bfloat16*>(inbox);
    {
      const int r = 16 * warp + g;
#pragma unroll
      for (int j = 0; j < NV / 4; j++)
#pragma unroll
        for (int b = 0; b < 2; b++) {
          const int n = 8 * j + 2 * tq + b;
          T[n * 72 + r] = __float2bfloat16(d[4 * j + b]);
          T[n * 72 + r + 8] = __float2bfloat16(d[4 * j + 2 + b]);
        }
    }
    wg_bar(1 + wg);
    for (int idx = t; idx < NT * 8; idx += 128) {
      const int n = idx >> 3, c = idx & 7;
      if (n < m) *reinterpret_cast<uint4*>(out + (size_t)n * N + row0 + c * 8) = *reinterpret_cast<const uint4*>(T + n * 72 + c * 8);
    }
  }
  wg_bar(1 + wg);
  if (t == 0) (void)0;
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t box_cols = 64) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode, "no cuTensorMapEncodeTiled");
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {box_cols, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  return mp;
}

template <int NT, int ST, int MODE, int L1B, int OUT>
void launch(const at::Tensor& Wc, const at::Tensor& x, at::Tensor& out, at::Tensor& ws, at::Tensor& sy, const at::Tensor& fptr,
            const at::Tensor& fpos, const at::Tensor& fval, int N, int K, int S, at::Tensor& stamps) {
  constexpr int SB = (NT * 128 + 8 * 1664 + 1023) / 1024 * 1024, IB = 64 * NT * 4;
  const int m = x.size(0);
  TORCH_CHECK(N % 128 == 0 && (S == 2 || S == 4) && K % (S * 128) == 0 && m <= NT && x.size(1) == K && K <= 8192, "bgz shape");
  TORCH_CHECK((N / 128) * S <= 132 && ws.numel() >= (N / 128) * 2 * (NT / 2) * 128, "bgz grid");
  const int smem = 1024 + ST * SB + IB + 16 * ST + 16 + 16 + 16 + 4 * (4 + bfczlxrnk::MAXF) + 4 * bfczlxrnk::MAXF * NT + 16;
  TORCH_CHECK(smem <= 227 * 1024 && (!L1B || ST * SB >= IB), "bgz smem");
  TORCH_CHECK(stamps.numel() >= 8 * 2 * (N / 128) * (S / 2), "bgz stamps");
  auto kern = bgz_kernel<NT, ST, MODE, L1B, OUT>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  CUtensorMap mx = make_map(x.data_ptr(), m, K, m < NT ? m : NT), mo = make_map(out.data_ptr(), m, N, 64);   // bf16-C c17; bf16-N XS: [64 tokens][64 rows] output boxes
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2, N / 128, S / 2);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, mx, mo, Wc.data_ptr<uint8_t>(), (__nv_bfloat16*)out.data_ptr(), ws.data_ptr<float>(),
                                     sy.data_ptr<int>(), fptr.data_ptr<int>(), fpos.data_ptr<int>(), fval.data_ptr<float>(),
                                     (const __nv_bfloat16*)x.data_ptr(), N, K, m, S, (long long*)stamps.data_ptr<int64_t>());
  TORCH_CHECK(e == cudaSuccess, "bgz launch: ", cudaGetErrorString(e));
}
}  // namespace bfczlxrnk

void bfcz_run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor sy, at::Tensor fptr, at::Tensor fpos, at::Tensor fval,
             int64_t N, int64_t K, int64_t NT, int64_t ST, int64_t S, int64_t MODE, int64_t L1B, at::Tensor stamps, int64_t OUT) {
#define ZL(nt, st, md, lb, ot) if (NT == nt && ST == st && MODE == md && L1B == lb && OUT == ot) { \
    bfczlxrnk::launch<nt, st, md, lb, ot>(Wc, x, out, ws, sy, fptr, fpos, fval, (int)N, (int)K, (int)S, stamps); return; }
  ZL(128, 6, 0, 0, 1)
#undef ZL
  TORCH_CHECK(false, "no bgz config");
}
"""
_BFCZ_SRC = _BFCZ_SRC.replace("@@WG@@", _bfcz_wg(128) + _bfcz_wg(256))


def _bfcz_zk_pack(W):
    """BF16 [N, K] -> natural-k z units [N/16, K/128, 3200] (lo bytes, 4-bit codes, 8-entry exponent tables) + escapes.
    Asserts every non-escape weight decodes exactly (same format and check as the scored file's _zk_pack(natural=True))."""
    N, K = W.shape
    assert W.dtype == torch.bfloat16 and N % 16 == 0 and K % 128 == 0
    dev = W.device
    u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo, e1, s = u & 0xFF, (u >> 8) & 0x7F, u >> 15
    KB, T = K // 128, N // 16
    e1b = e1.view(N, KB, 128).long()
    cnt = torch.zeros(N, KB, 128, dtype=torch.int32, device=dev)
    cnt.scatter_add_(2, e1b, torch.ones_like(e1b, dtype=torch.int32))
    tab = cnt.topk(8, dim=2).indices
    idx = torch.empty_like(e1b)
    esc = torch.empty(N, KB, 128, dtype=torch.bool, device=dev)
    for r0 in range(0, N, 1024):
        eb, tb = e1b[r0:r0 + 1024].unsqueeze(-1), tab[r0:r0 + 1024].unsqueeze(-2)
        eq = eb == tb
        found = eq.any(-1)
        near = (eb - tb).abs().argmin(-1)
        idx[r0:r0 + 1024] = torch.where(found, eq.int().argmax(-1), near)
        esc[r0:r0 + 1024] = ~found
    e1d = tab.gather(2, idx).view(N, K)
    ud = (s << 15) | (e1d.int() << 8) | lo
    vd = (ud - (ud >= 32768).int() * 65536).to(torch.int16).view(torch.bfloat16)
    escv = esc.view(N, K)
    assert torch.equal(vd[~escv], W[~escv]), "table decode not exact"
    rows, ks = escv.nonzero(as_tuple=True)
    code = (s << 3) | idx.view(N, K).int()
    lo8 = lo.view(T, 2, 8, KB, 4, 2, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).reshape(T, KB, 2048)
    c = code.view(T, 2, 8, KB, 2, 2, 2, 2, 4, 2).permute(0, 3, 4, 2, 8, 5, 6, 1, 7, 9).reshape(T, KB, 1024, 2)
    cb = c[..., 0] | (c[..., 1] << 4)
    tabb = tab.view(T, 2, 8, KB, 8).permute(0, 3, 1, 2, 4).reshape(T, KB, 128).int()
    wc = torch.cat([lo8, cb, tabb], -1).to(torch.uint8).contiguous()
    fd = torch.stack([W[rows, ks].float(), vd[rows, ks].float()], 1).contiguous()
    return wc, rows, ks, fd


def _bfcz_pack(W):
    """-> dict: wc [N/128][K/128][8 x 3200] (per 128-k block: half 0 of the 8 tiles (lo k0-63, codes, table: 1664 B each), then
    half 1 (lo k64-127, codes: 1536 B each)), per-16-row-tile escape CSR (pos = row in tile << 13 | k; val = true, coded)."""
    N, K = W.shape
    wc, rows, ks, fd = _bfcz_zk_pack(W)
    T, KB, G = N // 16, K // 128, 8
    blk = wc.view(T // G, G, KB, 3200).permute(0, 2, 1, 3)
    h0 = torch.cat([blk[..., 0:1024], blk[..., 2048:2560], blk[..., 3072:3200]], -1).reshape(T // G, KB, G * 1664)
    h1 = torch.cat([blk[..., 1024:2048], blk[..., 2560:3072]], -1).reshape(T // G, KB, G * 1536)
    wcp = torch.cat([h0, h1], -1).contiguous()
    dev = W.device
    T128 = N // 128
    fptr = torch.zeros(T128 + 1, dtype=torch.int32, device=dev)
    if rows.numel():
        order = torch.argsort(rows // 128, stable=True)
        rows, ks, fd = rows[order], ks[order], fd[order]
        fptr[1:] = torch.cumsum(torch.bincount(rows // 128, minlength=T128), 0).int()
        fpos = (((rows % 128) << 13) | ks).int().contiguous()
        fval = fd.contiguous()
        assert int(torch.bincount(rows // 128).max()) <= 8, "more escapes in one 128-row tile than the kernel's MAXF"
    else:
        fpos = torch.zeros(1, dtype=torch.int32, device=dev); fval = torch.zeros(2, dtype=torch.float32, device=dev)
    return {"wc": wcp, "fptr": fptr, "fpos": fpos, "fval": fval, "nfix": int(rows.numel()), "N": N, "K": K}




# ===== component BFZS (bf16-C, BF16 board, Oct 28): small-m shapes on a z12 register-A wgmma kernel (ops/clean-max/bf16-C/zs2.py +
# gen_c1.py). 64 W rows per CTA; both consumer warpgroups decode lossless 12.5-bit weights into wgmma A registers and take
# alternate 128-k blocks; x is the shared-memory B operand (read once per 64 rows); split-K over a CS-CTA cluster summed in rank
# order on rank 0; FP32 accumulation; escapes added exactly in FP32.
ZS_CFG = {('unpooler', 32): (32, 16, 1), ('o', 32): (32, 16, 1), ('pooler', 32): (32, 16, 2), ('qkv_gate', 32): (32, 16, 3), ('unpooler', 16): (16, 18, 1), ('qkv_gate', 16): (16, 18, 3), ('qkv_gate', 1): (8, 24, 3), ('qkv_gate', 8): (8, 24, 3), ('o', 8): (8, 24, 1)}   # (layer, m) -> (tokens per wgmma NT, ring stages ST, cluster split-K CS)
def _bfzs_wg(n):
    nd = n // 2
    d = ",".join(f"%{i}" for i in range(nd))
    a = ",".join(f"%{nd + i}" for i in range(4))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return (f'__device__ __forceinline__ void wgrs{n}(float* d, const uint32_t* a, uint64_t db) {{\n'
            f'  asm volatile("{{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 '
            f'{{{d}}}, {{{a}}}, %{nd + 4}, p, 1, 1, 0; }}"\n'
            f'    : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));\n}}\n')


_BFZS_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
namespace bfzsrnk {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ uint32_t lopf2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r; asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, int par) {
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }" :: "r"(su32(b)), "r"(par) : "memory"); }
__device__ __forceinline__ void bulk(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)) : "memory"); }
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(su32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(su32(bar)) : "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
@@WG@@
template <int NT> __device__ __forceinline__ void wgr(float* d, const uint32_t* a, uint64_t db) {
  if constexpr (NT == 8) wgrs8(d, a, db); else if constexpr (NT == 16) wgrs16(d, a, db); else wgrs32(d, a, db);
}
template <int NT> __device__ __forceinline__ void fence_d(float* d) {
#pragma unroll
  for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void keep4(uint32_t (&a)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; i++) asm volatile("" :: "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]));
}
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void decode4(const uint8_t* lob, const uint8_t* cdb, uint2 tg, uint2 th, int lane, uint32_t (&a)[4][4]) {
#pragma unroll
  for (int pp = 0; pp < 2; pp++) {
    const uint4 lo = *(const uint4*)(lob + pp * 512 + lane * 16);
    const uint4 cw = *(const uint4*)(cdb + lane * 16);
#pragma unroll
    for (int f = 0; f < 2; f++) {
      const uint32_t L0 = f ? lo.z : lo.x, L1 = f ? lo.w : lo.y;
      const uint32_t C = pp ? (f ? cw.w : cw.z) : (f ? cw.y : cw.x);
      const uint32_t ch = C >> 16;
      const uint32_t mg = prmt(tg.x, tg.y, C & 0x7777u), mh = prmt(th.x, th.y, ch & 0x7777u);
      const uint32_t pg = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, C), ph = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, ch);
      const uint32_t hg = lopf2(mg, pg << 1, 0x80808080u), hh = lopf2(mh, ph << 1, 0x80808080u);
      a[2 * pp + f][0] = prmt(L0, hg, 0x5140); a[2 * pp + f][2] = prmt(L0, hg, 0x7362);
      a[2 * pp + f][1] = prmt(L1, hh, 0x5140); a[2 * pp + f][3] = prmt(L1, hh, 0x7362);
    }
  }
}

// zs3: decode4 with the lane offsets already folded into lob / cdb (same math as decode4)
__device__ __forceinline__ void decode4l(const uint8_t* lob, const uint8_t* cdb, uint2 tg, uint2 th, uint32_t (&a)[4][4]) {
  const uint4 cw = *(const uint4*)cdb;
#pragma unroll
  for (int pp = 0; pp < 2; pp++) {
    const uint4 lo = *(const uint4*)(lob + pp * 512);
#pragma unroll
    for (int f = 0; f < 2; f++) {
      const uint32_t L0 = f ? lo.z : lo.x, L1 = f ? lo.w : lo.y;
      const uint32_t C = pp ? (f ? cw.w : cw.z) : (f ? cw.y : cw.x);
      const uint32_t ch = C >> 16;
      const uint32_t mg = prmt(tg.x, tg.y, C & 0x7777u), mh = prmt(th.x, th.y, ch & 0x7777u);
      const uint32_t pg = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, C), ph = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, ch);
      const uint32_t hg = lopf2(mg, pg << 1, 0x80808080u), hh = lopf2(mh, ph << 1, 0x80808080u);
      a[2 * pp + f][0] = prmt(L0, hg, 0x5140); a[2 * pp + f][2] = prmt(L0, hg, 0x7362);
      a[2 * pp + f][1] = prmt(L1, hh, 0x5140); a[2 * pp + f][3] = prmt(L1, hh, 0x7362);
    }
  }
}
__device__ __forceinline__ void mbar_wait_a(uint32_t b, int par) {
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }" :: "r"(b), "r"(par) : "memory"); }
__device__ __forceinline__ void mbar_arrive_a(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
constexpr int MAXF = 8;   // escapes per 64-row tile (pack() asserts it)
template <int NT, int ST, int CS, int MODE, int EI = 0, int RK = 0>
__global__ void __launch_bounds__(384, 1) zs_kernel(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mo,
    const uint8_t* __restrict__ Wc, const int* __restrict__ fptr, const int* __restrict__ fpos, const float* __restrict__ fval,
    const __nv_bfloat16* __restrict__ xg, int N, int K, int m, long long* __restrict__ stamps) {
  constexpr int G = 4, XB = NT * 128, W0 = G * 1664, W1 = G * 1536, SB = (XB + W0 + 1023) / 1024 * 1024, NV = NT / 2, PB = 64 * NT * 4;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* inbox = smem + ST * SB;                     // [CS - 1][PB] partials of ranks 1.. (rank 0); staging for the TMA store
  uint8_t* wgx = inbox + (CS > 1 ? (CS - 1) : 1) * PB;  // WG1 -> WG0 partial; at least NT * 128 B for the output tile
  uint64_t* full = reinterpret_cast<uint64_t*>(wgx + (PB > NT * 128 ? PB : NT * 128));
  uint64_t* empty = full + ST;
  uint64_t* ibar = empty + ST;
  uint64_t* xbar = ibar + 1;
  int* s_tk = reinterpret_cast<int*>(xbar + 1);
  float* fixbuf = reinterpret_cast<float*>(s_tk + 4 + MAXF);
  const int tid = threadIdx.x, wg = tid >> 7;
  const int rank = CS > 1 ? (int)(blockIdx.x % CS) : 0, tile = blockIdx.y;
  long long* stp = stamps + 8 * (size_t)(blockIdx.y * CS + rank);
  if (tid == 0) (void)0;
  // bf16-C zrk: RK 1 (CS 3) puts the split's remainder blocks on the reducing rank 0 (qkv K 8192: 22 / 21 / 21, not 21 / 21 / 22),
  // so the peers' pushes land while rank 0 streams its last block; RK 0 is the original split
  const int KB = K / 128, q_ = KB / CS, r_ = KB - q_ * CS;
  const int kb0 = RK ? (rank == 0 ? 0 : r_ + rank * q_) : rank * KB / CS, kb1 = RK ? r_ + (rank + 1) * q_ : (rank + 1) * KB / CS;
  const int nk = 2 * (kb1 - kb0), row_base = tile * 64;
  static_assert(EI <= ST, "zsr: EI <= ST");
  if (EI > 0 && tid == 256) {   // bf16-C zsr: the producer's own full barriers, then its first EI stages, before the sync
    for (int i = 0; i < ST; i++) mbar_init(full + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    const uint8_t* wsrc0 = Wc + ((size_t)tile * KB + kb0) * (G * 3200);
    for (int i = 0; i < EI && i < nk; i++) {
      const int h = i & 1;
      uint8_t* st0 = smem + i * SB;
      mbar_expect(full + i, XB + (h ? W1 : W0));
      bulk(st0 + XB, wsrc0 + (size_t)(i >> 1) * (G * 3200) + (h ? W0 : 0), h ? W1 : W0, full + i);
      tma2d(st0, &mx, (kb0 + (i >> 1)) * 128 + 64 * h, 0, full + i);
    }
  }
  if (tid == 0) {
    for (int i = 0; i < ST; i++) { if (EI == 0) mbar_init(full + i, 1); mbar_init(empty + i, 4); }
    mbar_init(ibar, 1);
    mbar_init(xbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (CS > 1 && rank == 0) mbar_expect(ibar, (CS - 1) * PB);
  }
  __syncthreads();
  if (CS > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (wg == 2) {
    if (tid == 256) {
      const uint8_t* wsrc = Wc + ((size_t)tile * KB + kb0) * (G * 3200);
      for (int i = (EI > 0 ? (EI < nk ? EI : nk) : 0); i < nk; i++) {   // bf16-C zsr: stages 0 .. EI-1 went out before the sync
        const int sl = i % ST, h = i & 1;
        if (i >= ST) mbar_wait(empty + sl, ((i / ST) - 1) & 1);
        uint8_t* st = smem + sl * SB;
        mbar_expect(full + sl, XB + (h ? W1 : W0));
        bulk(st + XB, wsrc + (size_t)(i >> 1) * (G * 3200) + (h ? W0 : 0), h ? W1 : W0, full + sl);
        tma2d(st, &mx, (kb0 + (i >> 1)) * 128 + 64 * h, 0, full + sl);
      }
      (void)0;
    } else if (MODE == 0 && (tid >> 5) == 9) {   // helper warp: escapes of this 64-row tile in this K slice -> fixbuf
      const int lane = tid & 31;
      const int e0 = __ldg(fptr + tile), ne = __ldg(fptr + tile + 1) - e0;
      int pos = 0; float wv = 0.f, cv = 0.f;
      if (lane < ne) { pos = __ldg(fpos + e0 + lane); wv = __ldg(fval + 2 * (e0 + lane)); cv = __ldg(fval + 2 * (e0 + lane) + 1); }
      const int kk = pos & 8191;
      unsigned msk = __ballot_sync(0xffffffffu, lane < ne && (kk >> 7) >= kb0 && (kk >> 7) < kb1);
      int cnt = 0;
      while (msk) {
        const int j = __ffs(msk) - 1;
        msk &= msk - 1;
        const int pj = __shfl_sync(0xffffffffu, pos, j);
        const float wj = __shfl_sync(0xffffffffu, wv, j), cj = __shfl_sync(0xffffffffu, cv, j);
        const int kj = pj & 8191;
        if (lane < NT) {
          const float xv = lane < m ? __bfloat162float(xg[(size_t)lane * K + kj]) : 0.f;
          fixbuf[cnt * NT + lane] = fmaf(xv, wj, -xv * cj);
        }
        if (lane == 0) s_tk[4 + cnt] = pj >> 13;
        cnt++;
      }
      __syncwarp();
      if (lane == 0) {
        s_tk[2] = cnt;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(xbar)) : "memory");
      }
    }
    return;
  }
  const int t = tid & 127, warp = t >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3, tl = warp;
  float d[NV];
#pragma unroll
  for (int i = 0; i < NV; i++) d[i] = 0.f;
  uint32_t a0[4][4], a1[4][4];
  uint2 tg = make_uint2(0, 0), th = make_uint2(0, 0);
  // bf16-C zs3 lean loop: WG w takes blocks w, w + 2, ... (both halves), as zs2; slot s0 / phase ph of the block's half 0 advance by
  // 4 stages per block with one compare (ST even, so half 1 = slot s0 + 1, same phase); warp-uniform wg -> uniform stage addresses
  static_assert(ST % 2 == 0 && ST >= 4, "zs3 needs an even ring depth");
  const int wgu = __shfl_sync(0xffffffffu, wg, 0);
  const uint32_t sm0 = su32(smem), fb0 = su32(full), eb0 = su32(empty);
  const uint32_t o0 = XB + tl * 1664 + lane * 16, o1 = XB + tl * 1536 + lane * 16, ot = XB + tl * 1664 + 1536 + g * 8;
  int s0 = 2 * wgu, ph = 0, sp = -1;
  const int nb = nk >> 1;
#define ZS3_HALF(SL, H, A, AP, ARR) do { \
    mbar_wait_a(fb0 + 8 * (SL), ph); \
    const uint8_t* sg = smem + (SL) * SB; \
    if (MODE == 0) { \
      if ((H) == 0) { tg = *(const uint2*)(sg + ot); th = *(const uint2*)(sg + ot + 64); } \
      const uint8_t* wp = sg + ((H) ? o1 : o0); \
      decode4l(wp, wp + 1024, tg, th, A); \
      fence_d<NT>(d); \
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); \
      const uint64_t db = make_desc(sm0 + (SL) * SB); \
      wgr<NT>(d, A[0], db); wgr<NT>(d, A[1], db + 2); wgr<NT>(d, A[2], db + 4); wgr<NT>(d, A[3], db + 6); \
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); \
      fence_d<NT>(d); \
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); \
      keep4(AP); fence_d<NT>(d); \
      if ((ARR) >= 0 && lane == 0) mbar_arrive_a(eb0 + 8 * (ARR)); \
    } else { __syncwarp(); if (lane == 0) mbar_arrive_a(eb0 + 8 * (SL)); } \
  } while (0)
  for (int b = wgu; b < nb; b += 2) {
    ZS3_HALF(s0, 0, a0, a1, sp);
    ZS3_HALF(s0 + 1, 1, a1, a0, s0);
    sp = s0 + 1;
    s0 += 4;
    if (s0 >= ST) { s0 -= ST; ph ^= 1; }
  }
#undef ZS3_HALF
  if (MODE == 0) { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); keep4(a0); keep4(a1); fence_d<NT>(d); }
  if (MODE == 0 && sp >= 0 && lane == 0) mbar_arrive_a(eb0 + 8 * sp);
  // the two warpgroups' partials: WG1 -> smem -> WG0
  float4* wx = reinterpret_cast<float4*>(wgx);
  if (wg == 1) {
#pragma unroll
    for (int j = 0; j < NV / 4; j++) wx[j * 128 + t] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
  }
  asm volatile("bar.sync 3, 256;" ::: "memory");
  if (wg == 1) return;
#pragma unroll
  for (int j = 0; j < NV / 4; j++) {
    const float4 v = wx[j * 128 + t];
    d[4 * j] += v.x; d[4 * j + 1] += v.y; d[4 * j + 2] += v.z; d[4 * j + 3] += v.w;
  }
  if (MODE == 0) {
    asm volatile("{ .reg .pred p; XW_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], 0; @!p bra XW_%=; }" :: "r"(su32(xbar)) : "memory");
    const int nf = s_tk[2];
    for (int e = 0; e < nf; e++) {
      const int r = s_tk[4 + e];
      if (((r >> 4) & 3) == warp && (r & 7) == g) {
        const int hh = (r >> 3) & 1;
#pragma unroll
        for (int c = 0; c < NT / 8; c++)
#pragma unroll
          for (int b = 0; b < 2; b++) {
            const float v = fixbuf[e * NT + 8 * c + 2 * tq + b];
            if (hh) d[4 * c + 2 + b] += v; else d[4 * c + b] += v;
          }
      }
    }
  }
  if (t == 0) (void)0;
  if (CS > 1) {
    if (rank != 0) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      const uint32_t ib = mapa(su32(inbox + (rank - 1) * PB), 0), bb = mapa(su32(ibar), 0);
#pragma unroll
      for (int j = 0; j < NV / 4; j++)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(ib + (j * 128 + t) * 16), "f"(d[4 * j]), "f"(d[4 * j + 1]), "f"(d[4 * j + 2]), "f"(d[4 * j + 3]), "r"(bb) : "memory");
      return;
    }
    asm volatile("{ .reg .pred p; IW_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra IW_%=; }"
                 :: "r"(su32(ibar)) : "memory");
    if (t == 0) (void)0;
    for (int r2 = 0; r2 < CS - 1; r2++) {
      const float4* ip = reinterpret_cast<const float4*>(inbox + r2 * PB);
#pragma unroll
      for (int j = 0; j < NV / 4; j++) {
        const float4 v = ip[j * 128 + t];
        d[4 * j] += v.x; d[4 * j + 1] += v.y; d[4 * j + 2] += v.z; d[4 * j + 3] += v.w;
      }
    }
  }
  // BF16 out: [NT tokens][64 rows] (128 B per token row, 16-B chunks swizzled with token % 8) -> one TMA store
  wg_bar(1);
  uint8_t* T = wgx;
  {
    const int r = 16 * warp + g;
#pragma unroll
    for (int j = 0; j < NV / 4; j++)
#pragma unroll
      for (int b = 0; b < 2; b++) {
        const int n = 8 * j + 2 * tq + b;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          const int rr = r + 8 * hh, ch = (rr >> 3) ^ (n & 7);
          *reinterpret_cast<__nv_bfloat16*>(T + n * 128 + ch * 16 + (rr & 7) * 2) = __float2bfloat16(d[4 * j + 2 * hh + b]);
        }
      }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  wg_bar(1);
  if (t == 0) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" :: "l"(&mo), "r"(row_base), "r"(0), "r"(su32(T)) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    (void)0;
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t box_cols) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode, "no cuTensorMapEncodeTiled");
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {box_cols, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  return mp;
}

template <int NT, int ST, int CS, int MODE>
void launch(const at::Tensor& Wc, const at::Tensor& x, at::Tensor& out, const at::Tensor& fptr, const at::Tensor& fpos,
            const at::Tensor& fval, int N, int K, at::Tensor& stamps) {
  constexpr int SB = (NT * 128 + 4 * 1664 + 1023) / 1024 * 1024, PB = 64 * NT * 4;
  const int m = x.size(0);
  TORCH_CHECK(N % 64 == 0 && K % 128 == 0 && (K / 128) >= 2 * CS && m <= NT && x.size(1) == K && K <= 8192, "zs shape");
  TORCH_CHECK((N / 64) * CS <= 132, "zs grid");
  const int smem = 1024 + ST * SB + (CS > 1 ? CS - 1 : 1) * PB + (PB > NT * 128 ? PB : NT * 128) + 16 * ST + 16 + 16 + 4 * (4 + bfzsrnk::MAXF) + 4 * bfzsrnk::MAXF * NT + 16;
  TORCH_CHECK(smem <= 227 * 1024, "zs smem");
  TORCH_CHECK(stamps.numel() >= 8 * (N / 64) * CS, "zs stamps");
  auto kern = zs_kernel<NT, ST, CS, MODE, (CS == 1 ? 2 : 0), (CS == 3 ? 1 : 0)>;   // bf16-C zsr: early first issue without a cluster only; zrk: K-split remainder on rank 0 at CS 3
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (CS > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  CUtensorMap mx = make_map(x.data_ptr(), m, K, NT, 64), mo = make_map(out.data_ptr(), m, N, NT, 64);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CS, N / 64, 1);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, mx, mo, (const uint8_t*)Wc.data_ptr<uint8_t>(), (const int*)fptr.data_ptr<int>(),
                                     (const int*)fpos.data_ptr<int>(), (const float*)fval.data_ptr<float>(),
                                     (const __nv_bfloat16*)x.data_ptr(), N, K, m, (long long*)stamps.data_ptr<int64_t>());
  TORCH_CHECK(e == cudaSuccess, "zs launch: ", cudaGetErrorString(e));
}
}  // namespace bfzsrnk

void bfzs_run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K,
            int64_t NT, int64_t ST, int64_t CS, int64_t MODE, at::Tensor stamps) {
#define ZL(nt, st, cs, md) if (NT == nt && ST == st && CS == cs && MODE == md) { bfzsrnk::launch<nt, st, cs, md>(Wc, x, out, fptr, fpos, fval, (int)N, (int)K, stamps); return; }
  ZL(8, 24, 1, 0) ZL(8, 24, 3, 0) ZL(16, 18, 1, 0) ZL(16, 18, 3, 0) ZL(32, 16, 1, 0) ZL(32, 16, 2, 0) ZL(32, 16, 3, 0)
#undef ZL
  TORCH_CHECK(false, "no zs config");
}
"""
_BFZS_SRC = _BFZS_SRC.replace("@@WG@@", _bfzs_wg(8) + _bfzs_wg(16) + _bfzs_wg(32))
# ===== component BFCQ (bf16-C, BF16 board, Oct 28): pooler at m = 128 (ops/clean-max/bf16-C/bgq.py + gen_c3.py). Grid A: 128 W
# rows x 128 tokens per CTA on BFCZ's z12 register-A mainloop, K quarters in a 4-CTA cluster, FP32 partials reduce-scattered
# through DSMEM (each CTA owns 32 tokens, sums the 4 parts in rank order). As many tiles as 4-CTA clusters co-reside go to A;
# grid B takes the rest on the SMs A leaves free (K split S_B ways, FP32 partials through L2 behind a release counter, same
# rank-order sum), launched with programmatic stream serialization so it starts once A is resident. Escapes exact in FP32.
_BFCQ_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
namespace bfcqlxrnk {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ uint32_t lopf2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r; asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, int par) {
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }" :: "r"(su32(b)), "r"(par) : "memory"); }
__device__ __forceinline__ void bulk(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)) : "memory"); }
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(su32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(su32(bar)) : "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
@@WG@@
template <int NT> __device__ __forceinline__ void wgr(float* d, const uint32_t* a, uint64_t db) {
  if constexpr (NT == 128) wgrs128(d, a, db); else wgrs256(d, a, db);
}
template <int NT> __device__ __forceinline__ void fence_d(float* d) {
#pragma unroll
  for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void keep4(uint32_t (&a)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; i++) asm volatile("" :: "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]));
}
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// 4 k16 A fragments (one 64-k half block of a 16-row tile) from natural-k z units: lo bytes [pp][lane][16], codes [lane][16]
template <int MODE>
__device__ __forceinline__ void decode4(const uint8_t* lob, const uint8_t* cdb, uint2 tg, uint2 th, int lane, uint32_t (&a)[4][4], uint32_t& sink) {
#pragma unroll
  for (int pp = 0; pp < 2; pp++) {
    const uint4 lo = *(const uint4*)(lob + pp * 512 + lane * 16);
    if (MODE == 1) { a[2 * pp][0] = lo.x; a[2 * pp][1] = lo.y; a[2 * pp][2] = lo.z; a[2 * pp][3] = lo.w;
                     a[2 * pp + 1][0] = lo.y; a[2 * pp + 1][1] = lo.z; a[2 * pp + 1][2] = lo.w; a[2 * pp + 1][3] = lo.x; continue; }
    const uint4 cw = *(const uint4*)(cdb + lane * 16);
#pragma unroll
    for (int f = 0; f < 2; f++) {
      const uint32_t L0 = f ? lo.z : lo.x, L1 = f ? lo.w : lo.y;
      const uint32_t C = pp ? (f ? cw.w : cw.z) : (f ? cw.y : cw.x);
      const uint32_t ch = C >> 16;
      const uint32_t mg = prmt(tg.x, tg.y, C & 0x7777u), mh = prmt(th.x, th.y, ch & 0x7777u);
      const uint32_t pg = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, C), ph = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, ch);
      const uint32_t hg = lopf2(mg, pg << 1, 0x80808080u), hh = lopf2(mh, ph << 1, 0x80808080u);
      if (MODE == 3) {
        sink ^= prmt(L0, hg, 0x5140) ^ prmt(L0, hg, 0x7362) ^ prmt(L1, hh, 0x5140) ^ prmt(L1, hh, 0x7362);
        a[2 * pp + f][0] = L0; a[2 * pp + f][1] = L1; a[2 * pp + f][2] = C; a[2 * pp + f][3] = ch;
      } else {
        a[2 * pp + f][0] = prmt(L0, hg, 0x5140); a[2 * pp + f][2] = prmt(L0, hg, 0x7362);
        a[2 * pp + f][1] = prmt(L1, hh, 0x5140); a[2 * pp + f][3] = prmt(L1, hh, 0x7362);
      }
    }
  }
}


constexpr int MAXF = 4;   // escapes per 128-row tile (pack() asserts)
constexpr int NT = 128;
template <int S> __host__ __device__ constexpr int ulo(int o) { return (o * 16 + S - 1) / S; }
template <int S> __host__ __device__ constexpr int nuo() {
  int mx = 0;
  for (int o = 0; o < S; o++) { const int n = ulo<S>(o + 1) - ulo<S>(o); mx = n > mx ? n : mx; }
  return mx;
}
template <int ST, int ROLE, int S> struct Cfg {
  static constexpr int G = 8, XB = NT * 128, W0 = G * 1664, W1 = G * 1536, SB = (XB + W0 + 1023) / 1024 * 1024, NUO = nuo<S>();
  static constexpr int IB = ROLE == 0 ? (S - 1) * NUO * 256 * 16 : 0;
  static constexpr int SMEM = 1024 + ST * SB + IB + 8 * (2 * ST + 2) + 4 * (4 + MAXF) + 4 * MAXF * NT;
};

template <int ST, int ROLE, int S>
__global__ void __launch_bounds__(384, 1) bfcq_kernel(const __grid_constant__ CUtensorMap mx, const uint8_t* __restrict__ Wc,
    __nv_bfloat16* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt, const int* __restrict__ fptr,
    const int* __restrict__ fpos, const float* __restrict__ fval, const __nv_bfloat16* __restrict__ xg, int N, int K, int m, int tile0,
    long long* __restrict__ stamps, int flags) {
  using C = Cfg<ST, ROLE, S>;
  constexpr int G = C::G, XB = C::XB, W0 = C::W0, W1 = C::W1, SB = C::SB, NV = NT / 2, NUO = C::NUO, IB = C::IB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* inbox = smem + ST * SB;
  uint64_t* full = reinterpret_cast<uint64_t*>(inbox + IB);
  uint64_t* empty = full + ST;
  uint64_t* ibar = empty + ST;
  uint64_t* xbar = ibar + 1;   // helper warp: fixups ready
  int* s_tk = reinterpret_cast<int*>(xbar + 1);   // [2] fixup count, [4..4+MAXF) fixup rows
  float* fixbuf = reinterpret_cast<float*>(s_tk + 4 + MAXF);   // [MAXF][NT]
  if (ROLE == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (ROLE == 1 && (flags & 2)) return;
  const int tid = threadIdx.x, wg = tid >> 7;
  const int s = blockIdx.x, tl = blockIdx.y, tile = tile0 + tl;
  long long* stp = stamps + 8 * (size_t)(tl * S + s);
  if (tid == 0) (void)0;
  const int KB = K / 128, kb0 = s * KB / S, kb1 = (s + 1) * KB / S, nk = 2 * (kb1 - kb0), row_base = tile * 128;
  const int my0 = ulo<S>(s), myn = ulo<S>(s + 1) - my0;
  if (tid == 0) {
    for (int i = 0; i < ST; i++) { mbar_init(full + i, 1); mbar_init(empty + i, 8); }
    mbar_init(ibar, 1);
    mbar_init(xbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (ROLE == 0) mbar_expect(ibar, (S - 1) * myn * 256 * 16);
  }
  __syncthreads();
  if (ROLE == 0) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (tid == 256) {
      const uint8_t* wsrc = Wc + ((size_t)tile * KB + kb0) * (G * 3200);
      for (int i = 0; i < nk; i++) {
        const int sl = i % ST, h = i & 1;
        if (i >= ST) mbar_wait(empty + sl, ((i / ST) - 1) & 1);
        uint8_t* st = smem + sl * SB;
        mbar_expect(full + sl, (m < NT ? m : NT) * 128 + (h ? W1 : W0));   // bf16-C c17: x box of min(m, NT) rows
        bulk(st + XB, wsrc + (size_t)(i >> 1) * (G * 3200) + (h ? W0 : 0), h ? W1 : W0, full + sl);   // W first: from DRAM
        tma2d(st, &mx, (kb0 + (i >> 1)) * 128 + 64 * h, 0, full + sl);
      }
      (void)0;
    } else if ((tid >> 5) == 9) {   // helper warp: this CTA's escapes (<= MAXF per 128-row tile) -> fixbuf
      const int lane = tid & 31;
      const int e0 = __ldg(fptr + tile), ne = __ldg(fptr + tile + 1) - e0;
      int pos = 0; float wv = 0.f, cv = 0.f;
      if (lane < ne) { pos = __ldg(fpos + e0 + lane); wv = __ldg(fval + 2 * (e0 + lane)); cv = __ldg(fval + 2 * (e0 + lane) + 1); }
      const int kk = pos & 8191;
      unsigned msk = __ballot_sync(0xffffffffu, lane < ne && (kk >> 7) >= kb0 && (kk >> 7) < kb1);
      int cnt_ = 0;
      while (msk) {
        const int j = __ffs(msk) - 1;
        msk &= msk - 1;
        const int pj = __shfl_sync(0xffffffffu, pos, j);
        const float wj = __shfl_sync(0xffffffffu, wv, j), cj = __shfl_sync(0xffffffffu, cv, j);
        const int kj = pj & 8191;
#pragma unroll
        for (int i = 0; i < NT / 32; i++) {
          const int n = lane + 32 * i;
          const float xv = n < m ? __bfloat162float(xg[(size_t)n * K + kj]) : 0.f;
          fixbuf[cnt_ * NT + n] = fmaf(xv, wj, -xv * cj);   // x * w_true - x * w_coded, exact products
        }
        if (lane == 0) s_tk[4 + cnt_] = pj >> 13;   // row within the CTA's 128
        cnt_++;
      }
      __syncwarp();
      if (lane == 0) {
        s_tk[2] = cnt_;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(xbar)) : "memory");
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int t = tid & 127, warp = t >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3, tlw = wg * 4 + warp;
  float d[NV];
#pragma unroll
  for (int i = 0; i < NV; i++) d[i] = 0.f;
  uint32_t a0[4][4], a1[4][4];
  uint32_t sink = 0;
  uint2 tg = make_uint2(0, 0), th = make_uint2(0, 0);
  int sl_ = 0, ph_ = 0, sp_ = 0;   // bf16-C lean loop: ring slot, phase and previous slot advanced incrementally
#define BQ_STEP(I, A, AP) do { \
    const int sl = sl_, h = (I) & 1; \
    mbar_wait(full + sl, ph_); \
    if ((I) == 0 && t == 0) (void)0; \
    const uint8_t* stg_ = smem + sl * SB; \
    const uint8_t* wp = stg_ + XB + tlw * (h ? 1536 : 1664); \
    if (h == 0) { tg = *(const uint2*)(wp + 1536 + g * 8); th = *(const uint2*)(wp + 1536 + 64 + g * 8); } \
    decode4<0>(wp, wp + 1024, tg, th, lane, A, sink); \
    fence_d<NT>(d); \
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); \
    const uint64_t db = make_desc(su32(stg_)); \
    wgr<NT>(d, A[0], db); wgr<NT>(d, A[1], db + 2); wgr<NT>(d, A[2], db + 4); wgr<NT>(d, A[3], db + 6); \
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); \
    fence_d<NT>(d); \
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); \
    keep4(AP); fence_d<NT>(d); \
    if ((I) > 0 && lane == 0) mbar_arrive(empty + sp_); \
    sp_ = sl_; if (++sl_ == ST) { sl_ = 0; ph_ ^= 1; } \
  } while (0)
  for (int i = 0; i + 1 < nk; i += 2) { BQ_STEP(i, a0, a1); BQ_STEP(i + 1, a1, a0); }
#undef BQ_STEP
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); keep4(a0); keep4(a1); fence_d<NT>(d);
  {   // escape corrections of this CTA's K range (computed by the helper warp during the main loop)
    asm volatile("{ .reg .pred p; XW_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], 0; @!p bra XW_%=; }" :: "r"(su32(xbar)) : "memory");
    const int nf = s_tk[2];
    for (int e = 0; e < nf; e++) {
      const int r = s_tk[4 + e];
      if ((r >> 6) == wg && ((r >> 4) & 3) == warp && (r & 7) == g) {
        const int hh = (r >> 3) & 1;
#pragma unroll
        for (int c = 0; c < NT / 8; c++)
#pragma unroll
          for (int b = 0; b < 2; b++) {
            const float v = fixbuf[e * NT + 8 * c + 2 * tq + b];
            if (hh) d[4 * c + 2 + b] += v; else d[4 * c + b] += v;
          }
      }
    }
  }
  if (t == 0) (void)0;
  const int ct = tid;   // consumer thread 0..255
  if (ROLE == 0) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every peer has started: its inbox barrier is live
#pragma unroll
    for (int u = 0; u < 16; u++) {
      const int o = u * S / 16;
      if (o == s) continue;
      const int slot = (s - o - 1 + S) % S, ul = u - ulo<S>(o);
      const uint32_t a = mapa(su32(inbox + ((size_t)(slot * NUO + ul) * 256 + ct) * 16), o), bb = mapa(su32(ibar), o);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(a), "f"(d[4 * u]), "f"(d[4 * u + 1]), "f"(d[4 * u + 2]), "f"(d[4 * u + 3]), "r"(bb) : "memory");
    }
    asm volatile("{ .reg .pred p; IW_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra IW_%=; }"
                 :: "r"(su32(ibar)) : "memory");
    const float4* ip = reinterpret_cast<const float4*>(inbox);
#pragma unroll
    for (int u = 0; u < 16; u++) {
      if (u * S / 16 != s) continue;
      const int ul = u - my0;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      bool first = true;
#pragma unroll
      for (int src = 0; src < S; src++) {
        float4 v;
        if (src == s) v = make_float4(d[4 * u], d[4 * u + 1], d[4 * u + 2], d[4 * u + 3]);
        else v = ip[(size_t)(((src - s - 1 + S) % S) * NUO + ul) * 256 + ct];
        if (first) { acc = v; first = false; } else { acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; }
      }
      d[4 * u] = acc.x; d[4 * u + 1] = acc.y; d[4 * u + 2] = acc.z; d[4 * u + 3] = acc.w;
    }
  } else {
    const int tb = tl;
#pragma unroll
    for (int u = 0; u < 16; u++) {
      const int o = u * S / 16;
      if (o == s) continue;
      const int ul = u - ulo<S>(o);
      __stcg(reinterpret_cast<float4*>(ws) + ((((size_t)tb * S + o) * S + s) * NUO + ul) * 256 + ct,
             make_float4(d[4 * u], d[4 * u + 1], d[4 * u + 2], d[4 * u + 3]));
    }
    __syncwarp();
    if (lane == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      for (int o = 0; o < S; o++)
        if (o != s) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(cnt + 32 * (tb * S + o)) : "memory");
    }
    if (ct == 0) {
      int c;
      do { asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(cnt + 32 * (tb * S + s)) : "memory"); } while (c != 8 * (S - 1));
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      cnt[32 * (tb * S + s)] = 0;
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (int u = 0; u < 16; u++) {
      if (u * S / 16 != s) continue;
      const int ul = u - my0;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      bool first = true;
#pragma unroll
      for (int src = 0; src < S; src++) {
        float4 v;
        if (src == s) v = make_float4(d[4 * u], d[4 * u + 1], d[4 * u + 2], d[4 * u + 3]);
        else v = __ldcg(reinterpret_cast<const float4*>(ws) + ((((size_t)tb * S + s) * S + src) * NUO + ul) * 256 + ct);
        if (first) { acc = v; first = false; } else { acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; }
      }
      d[4 * u] = acc.x; d[4 * u + 1] = acc.y; d[4 * u + 2] = acc.z; d[4 * u + 3] = acc.w;
    }
  }
  if (ct == 0) (void)0;
  asm volatile("bar.sync 1, 256;" ::: "memory");   // both warpgroups are done with the ring: stage the output there
  __nv_bfloat16* T = reinterpret_cast<__nv_bfloat16*>(smem);   // [owned tokens][128 rows + 8 pad]
  {
    const int r = 64 * wg + 16 * warp + g;
#pragma unroll
    for (int u = 0; u < 16; u++) {
      if (u * S / 16 != s) continue;
      const int ul = u - my0;
#pragma unroll
      for (int e = 0; e < 4; e++) T[(8 * ul + 2 * tq + (e & 1)) * 136 + r + 8 * (e >> 1)] = __float2bfloat16(d[4 * u + e]);
    }
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  for (int idx = ct; idx < 8 * myn * 16; idx += 256) {
    const int tk = idx >> 4, ch = idx & 15, tok = 8 * my0 + tk;
    if (tok < m) *reinterpret_cast<uint4*>(out + (size_t)tok * N + row_base + ch * 8) = *reinterpret_cast<const uint4*>(T + tk * 136 + ch * 8);
  }
  if (ct == 0) (void)0;
  if (ROLE == 1 && !(flags & 1)) asm volatile("griddepcontrol.wait;" ::: "memory");
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t box_cols = 64) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode, "no cuTensorMapEncodeTiled");
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {box_cols, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  return mp;
}

template <int ST, int ROLE, int S>
static void launch(const CUtensorMap& mx, const at::Tensor& Wc, at::Tensor& out, at::Tensor& ws, at::Tensor& cnt, const at::Tensor& fptr,
                   const at::Tensor& fpos, const at::Tensor& fval, const at::Tensor& x, int N, int K, int m, int tile0, int ntiles,
                   at::Tensor& stamps, bool pdl, int flags = 0) {
  using C = Cfg<ST, ROLE, S>;
  auto kern = bfcq_kernel<ST, ROLE, S>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM); attr = true; }
  TORCH_CHECK(C::SMEM <= 227 * 1024 && stamps.numel() >= 8 * S * ntiles, "bgq smem / stamps");
  TORCH_CHECK(ROLE == 0 || ws.numel() >= (int64_t)ntiles * S * S * C::NUO * 256 * 4, "bgq ws");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S, ntiles, 1);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  if (ROLE == 0) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  } else {
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
  }
  cfg.attrs = at; cfg.numAttrs = (ROLE == 0 || pdl) ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, mx, Wc.data_ptr<uint8_t>(), (__nv_bfloat16*)out.data_ptr(), ws.data_ptr<float>(),
                                     cnt.data_ptr<int>(), fptr.data_ptr<int>(), fpos.data_ptr<int>(), fval.data_ptr<float>(),
                                     (const __nv_bfloat16*)x.data_ptr(), N, K, m, tile0, (long long*)stamps.data_ptr<int64_t>(), flags);
  TORCH_CHECK(e == cudaSuccess, "bgq launch: ", cudaGetErrorString(e));
}
}  // namespace bfcqlxrnk

int64_t bfcq_cap() {   // co-resident 4-CTA clusters of the A kernel
  using C = bfcqlxrnk::Cfg<6, 0, 4>;
  auto kern = bfcqlxrnk::bfcq_kernel<6, 0, 4>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(4, 64, 1); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = C::SMEM;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 4; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = -1;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)kern, &cfg);
  TORCH_CHECK(e == cudaSuccess, "bgq cap: ", cudaGetErrorString(e));
  return n;
}

void bfcq_run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt, at::Tensor fptr, at::Tensor fpos, at::Tensor fval,
             int64_t N, int64_t K, int64_t nA, int64_t SB, int64_t MODE, at::Tensor sta, at::Tensor stb) {
  const int m = x.size(0), ntile = N / 128;
  TORCH_CHECK(x.is_contiguous() && x.size(1) == K && m <= 128 && N % 128 == 0 && K % 512 == 0 && K <= 8192 && nA >= 1 && nA <= ntile, "bgq shape");
  const CUtensorMap mx = bfcqlxrnk::make_map(x.data_ptr(), m, K, m < 128 ? m : 128);   // bf16-C c17
  if (MODE == 1) { bfcqlxrnk::launch<6, 0, 4>(mx, Wc, out, ws, cnt, fptr, fpos, fval, x, N, K, m, 0, ntile, sta, false); return; }
  bfcqlxrnk::launch<6, 0, 4>(mx, Wc, out, ws, cnt, fptr, fpos, fval, x, N, K, m, 0, (int)nA, sta, false);
  if (MODE == 2 || nA == ntile) return;
  const bool pdl = MODE != 3;
  const int tB = ntile - (int)nA, fl = MODE == 5 ? 1 : MODE == 4 ? 3 : 0;
#define BL(sb) if (SB == sb) { bfcqlxrnk::launch<7, 1, sb>(mx, Wc, out, ws, cnt, fptr, fpos, fval, x, N, K, m, (int)nA, tB, stb, pdl, fl); return; }
  BL(5) BL(6) BL(8)
#undef BL
  TORCH_CHECK(false, "no bgq B config");
}
"""
_BFCQ_SRC = _BFCQ_SRC.replace("@@WG@@", _bfcz_wg(128) + _bfcz_wg(256))
# ===== component DZR (bf16-C, BF16 board, Oct 28): router at 2 <= m <= 16 (ops/clean-max/bf16-C/dzr.py + gen_c5.py). The FP32
# weights as BF16 hi + lo in mma.sync A-fragment order, every byte requested at entry; a 4-CTA cluster per 16-expert tile (K
# quarters), x's slice by bulk copies issued first; mma(hi) + mma(lo) into one FP32 accumulator; rank-order sum over DSMEM.
_BFDZR_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#include <torch/extension.h>
namespace bfdzr6nk {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void mma(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
constexpr int XSR = 2048 + 8;   // padded x row (bf16): 4112 B
template <int MT>
__global__ void __launch_bounds__(512, 1) dzr_k(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x, int m, float* __restrict__ out) {
  constexpr int NG = MT / 8;   // token groups of 8
  extern __shared__ __align__(16) uint8_t sm[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(sm);                        // [MT][XSR]
  float* part = reinterpret_cast<float*>(sm + MT * XSR * 2);                         // [16 warps][MT][16]
  float* inbox = part + 16 * MT * 16;                                                // [3][MT][16] (rank 0)
  uint64_t* bars = reinterpret_cast<uint64_t*>(inbox + 3 * MT * 16);                 // [0] x, [1] inbox
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = blockIdx.x, rt = blockIdx.y;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(bars)));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(bars + 1)));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bars)), "r"(m * 4096) : "memory");
    for (int j = 0; j < m; j++)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 4096, [%2];"
                   :: "r"(su32(xs + j * XSR)), "l"(x + (size_t)j * 8192 + 2048 * rank), "r"(su32(bars)) : "memory");
    if (rank == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bars + 1)), "r"(3 * MT * 16 * 4) : "memory");
  }
  const uint4* wp = Wp + ((size_t)(rt * 512 + 128 * rank + 8 * warp) * 2) * 32 + lane;   // [rt][s][hl][lane]
  uint4 wh[8], wl[8];
#pragma unroll
  for (int i = 0; i < 8; i++) { wh[i] = __ldg(wp + (2 * i) * 32); wl[i] = __ldg(wp + (2 * i + 1) * 32); }
  for (int i = tid; i < (MT - m) * (XSR / 8); i += 512)   // zero the unused token rows
    reinterpret_cast<uint4*>(xs + m * XSR)[i] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // E2 gen_e2qp6: wait here (every rank arrives at entry), not after the MMA
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W_%=; }" :: "r"(su32(bars)) : "memory");
  float c[NG][4];
#pragma unroll
  for (int q = 0; q < NG; q++) { c[q][0] = c[q][1] = c[q][2] = c[q][3] = 0.f; }
  const int mi = lane >> 3, mr = lane & 7;
  if constexpr (NG == 1) {   // E2 gen_e2qp6: all x fragments first, then 4 independent accumulator chains (hi / lo x even / odd step)
    uint32_t bb[8][2];
#pragma unroll
    for (int i = 0; i < 8; i++)
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(bb[i][0]), "=r"(bb[i][1])
                   : "r"(su32(xs + mr * XSR + 16 * (8 * warp + i) + 8 * (mi & 1))));
    float acc[4][4];
#pragma unroll
    for (int q = 0; q < 4; q++) { acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f; }
#pragma unroll
    for (int i = 0; i < 8; i++) { mma(acc[(i & 1) * 2], wh[i], bb[i][0], bb[i][1]); mma(acc[(i & 1) * 2 + 1], wl[i], bb[i][0], bb[i][1]); }
#pragma unroll
    for (int e = 0; e < 4; e++) c[0][e] = (acc[0][e] + acc[1][e]) + (acc[2][e] + acc[3][e]);
  } else {
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int k0 = 16 * (8 * warp + i);
    if (NG == 1) {
      uint32_t b0, b1;
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(su32(xs + mr * XSR + k0 + 8 * (mi & 1))));
      mma(c[0], wh[i], b0, b1); mma(c[0], wl[i], b0, b1);
    } else {
#pragma unroll
      for (int q2 = 0; q2 < NG / 2; q2++) {
        uint32_t b0, b1, b2, b3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                     : "r"(su32(xs + (16 * q2 + 8 * (mi >> 1) + mr) * XSR + k0 + 8 * (mi & 1))));
        mma(c[2 * q2], wh[i], b0, b1); mma(c[2 * q2], wl[i], b0, b1);
        mma(c[2 * q2 + 1], wh[i], b2, b3); mma(c[2 * q2 + 1], wl[i], b2, b3);
      }
    }
  }
  }   // E2 gen_e2qp6: end of the NG > 1 branch
  {   // C: c0 (row g, token 2t), c1 (g, 2t + 1), c2 / c3 rows g + 8 -> part[warp][token][row]
    float* pp = part + warp * MT * 16;
#pragma unroll
    for (int q = 0; q < NG; q++) {
      const int tk = 8 * q + 2 * t;
      pp[tk * 16 + g] = c[q][0]; pp[(tk + 1) * 16 + g] = c[q][1]; pp[tk * 16 + g + 8] = c[q][2]; pp[(tk + 1) * 16 + g + 8] = c[q][3];
    }
  }
  __syncthreads();
  if (tid < MT * 4) {   // thread = (token, 4 rows)
    const int tok = tid >> 2, r4 = 4 * (tid & 3);
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < 16; w++) {
      const float4 v = *reinterpret_cast<const float4*>(part + (w * MT + tok) * 16 + r4);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    if (rank != 0) {
      const uint32_t a = mapa(su32(inbox + ((rank - 1) * MT + tok) * 16 + r4), 0), bb = mapa(su32(bars + 1), 0);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(a), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w), "r"(bb) : "memory");
    } else {
      asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra W_%=; }" :: "r"(su32(bars + 1)) : "memory");
#pragma unroll
      for (int src = 0; src < 3; src++) {
        const float4 v = *reinterpret_cast<const float4*>(inbox + (src * MT + tok) * 16 + r4);
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
      }
      if (tok < m) *reinterpret_cast<float4*>(out + (size_t)tok * 256 + 16 * rt + r4) = s;
    }
  }
}
template <int MT>
void launch(const at::Tensor& Wp, const at::Tensor& x, at::Tensor& out, int m) {
  constexpr int SMEM = MT * XSR * 2 + 16 * MT * 16 * 4 + 3 * MT * 16 * 4 + 16;
  auto kern = dzr_k<MT>;
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); set = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(4, 16, 1); cfg.blockDim = dim3(512); cfg.dynamicSmemBytes = SMEM; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 4; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const uint4*>(Wp.data_ptr()), (const __nv_bfloat16*)x.data_ptr(), m, out.data_ptr<float>());
  TORCH_CHECK(e == cudaSuccess, "dzr launch: ", cudaGetErrorString(e));
}
}  // namespace bfdzr6nk

void bfdzr_run(at::Tensor Wp, at::Tensor x, at::Tensor out, int64_t MT) {
  const int m = x.size(0);
  TORCH_CHECK(x.is_contiguous() && x.size(1) == 8192 && m >= 1 && m <= MT && out.size(0) == m && out.size(1) == 256 && (((uintptr_t)x.data_ptr()) % 16) == 0, "dzr shape");
  if (MT == 8) { bfdzr6nk::launch<8>(Wp, x, out, m); return; }
  if (MT == 16) { bfdzr6nk::launch<16>(Wp, x, out, m); return; }
  TORCH_CHECK(false, "no dzr config");
}
"""
# ===== component BFZQ (bf16-C, BF16 board, Oct 28): qkv_gate at m = 128 (ops/clean-max/bf16-C/zsq.py + gen_c8.py). BFZS's z12
# register-A wgmma at 128 tokens: 64 W rows per CTA, two consumer warpgroups on alternate 128-k blocks, x as the shared-memory B
# operand (each CTA reads only its third of K); K split over a 3-CTA cluster, the FP32 partials reduce-scattered over 8-token units
# (every rank sums its own units in rank order and stores them). Escapes exact in FP32; reuses BFZS's qkv pack.
_BFZQ_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
namespace bfzqlxrnk {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ uint32_t lopf2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r; asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, int par) {
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }" :: "r"(su32(b)), "r"(par) : "memory"); }
__device__ __forceinline__ void bulk(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)) : "memory"); }
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(su32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(su32(bar)) : "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
@@WG@@
template <int NT> __device__ __forceinline__ void wgr(float* d, const uint32_t* a, uint64_t db) {
  if constexpr (NT == 128) wgrs128(d, a, db); else wgrs64(d, a, db);
}
template <int NT> __device__ __forceinline__ void fence_d(float* d) {
#pragma unroll
  for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void keep4(uint32_t (&a)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; i++) asm volatile("" :: "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]));
}
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void decode4(const uint8_t* lob, const uint8_t* cdb, uint2 tg, uint2 th, int lane, uint32_t (&a)[4][4]) {
#pragma unroll
  for (int pp = 0; pp < 2; pp++) {
    const uint4 lo = *(const uint4*)(lob + pp * 512 + lane * 16);
    const uint4 cw = *(const uint4*)(cdb + lane * 16);
#pragma unroll
    for (int f = 0; f < 2; f++) {
      const uint32_t L0 = f ? lo.z : lo.x, L1 = f ? lo.w : lo.y;
      const uint32_t C = pp ? (f ? cw.w : cw.z) : (f ? cw.y : cw.x);
      const uint32_t ch = C >> 16;
      const uint32_t mg = prmt(tg.x, tg.y, C & 0x7777u), mh = prmt(th.x, th.y, ch & 0x7777u);
      const uint32_t pg = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, C), ph = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, ch);
      const uint32_t hg = lopf2(mg, pg << 1, 0x80808080u), hh = lopf2(mh, ph << 1, 0x80808080u);
      a[2 * pp + f][0] = prmt(L0, hg, 0x5140); a[2 * pp + f][2] = prmt(L0, hg, 0x7362);
      a[2 * pp + f][1] = prmt(L1, hh, 0x5140); a[2 * pp + f][3] = prmt(L1, hh, 0x7362);
    }
  }
}


// zs3: decode4 with the lane offsets already folded into lob / cdb (same math as decode4)
__device__ __forceinline__ void decode4l(const uint8_t* lob, const uint8_t* cdb, uint2 tg, uint2 th, uint32_t (&a)[4][4]) {
  const uint4 cw = *(const uint4*)cdb;
#pragma unroll
  for (int pp = 0; pp < 2; pp++) {
    const uint4 lo = *(const uint4*)(lob + pp * 512);
#pragma unroll
    for (int f = 0; f < 2; f++) {
      const uint32_t L0 = f ? lo.z : lo.x, L1 = f ? lo.w : lo.y;
      const uint32_t C = pp ? (f ? cw.w : cw.z) : (f ? cw.y : cw.x);
      const uint32_t ch = C >> 16;
      const uint32_t mg = prmt(tg.x, tg.y, C & 0x7777u), mh = prmt(th.x, th.y, ch & 0x7777u);
      const uint32_t pg = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, C), ph = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, ch);
      const uint32_t hg = lopf2(mg, pg << 1, 0x80808080u), hh = lopf2(mh, ph << 1, 0x80808080u);
      a[2 * pp + f][0] = prmt(L0, hg, 0x5140); a[2 * pp + f][2] = prmt(L0, hg, 0x7362);
      a[2 * pp + f][1] = prmt(L1, hh, 0x5140); a[2 * pp + f][3] = prmt(L1, hh, 0x7362);
    }
  }
}
__device__ __forceinline__ void mbar_wait_a(uint32_t b, int par) {
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }" :: "r"(b), "r"(par) : "memory"); }
__device__ __forceinline__ void mbar_arrive_a(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
constexpr int MAXF = 8;   // escapes per 64-row tile (pack() asserts it)
template <int NU, int CS> __host__ __device__ constexpr int owner_of(int c) { int o = 0; while (o + 1 < CS && (o + 1) * NU / CS <= c) o++; return o; }
// zsq: zs2's mainloop at NT = 128 tokens (m 128); CS-CTA cluster split-K reduced by a reduce-scatter over 8-token units (each rank
// sums its own units in rank order and stores them), WG combine and output staging in the (free) ring.
template <int NT, int ST, int CS>
__global__ void __launch_bounds__(384, 1) zsq_kernel(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mo8,
    const uint8_t* __restrict__ Wc, const int* __restrict__ fptr, const int* __restrict__ fpos, const float* __restrict__ fval,
    const __nv_bfloat16* __restrict__ xg, int N, int K, int m, long long* __restrict__ stamps) {
  constexpr int G = 4, XB = NT * 128, W0 = G * 1664, W1 = G * 1536, SB = (XB + W0 + 1023) / 1024 * 1024, NV = NT / 2, NU = NT / 8;
  constexpr int NUO = (NU + CS - 1) / CS;
  constexpr int IB = CS > 1 ? (CS - 1) * NUO * 128 * 16 : 16;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  float4* inbox = reinterpret_cast<float4*>(smem + ST * SB);   // [src slot][owned unit][thread]
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + ST * SB + IB);
  uint64_t* empty = full + ST;
  uint64_t* ibar = empty + ST;
  uint64_t* xbar = ibar + 1;
  int* s_tk = reinterpret_cast<int*>(xbar + 1);
  float* fixbuf = reinterpret_cast<float*>(s_tk + 4 + MAXF);   // [MAXF][NT]
  const int tid = threadIdx.x, wg = tid >> 7;
  const int rank = CS > 1 ? (int)(blockIdx.x % CS) : 0, tile = blockIdx.y;
  long long* stp = stamps + 8 * (size_t)(blockIdx.y * CS + rank);
  if (tid == 0) (void)0;
  const int KB = K / 128, kb0 = rank * KB / CS, kb1 = (rank + 1) * KB / CS, nk = 2 * (kb1 - kb0), row_base = tile * 64;
  const int u_lo = rank * NU / CS, u_hi = (rank + 1) * NU / CS, myn = u_hi - u_lo;
  if (tid == 0) {
    for (int i = 0; i < ST; i++) { mbar_init(full + i, 1); mbar_init(empty + i, 4); }
    mbar_init(ibar, 1);
    mbar_init(xbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (CS > 1) mbar_expect(ibar, (CS - 1) * myn * 128 * 16);
  }
  __syncthreads();
  if (CS > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (wg == 2) {
    if (tid == 256) {
      const uint8_t* wsrc = Wc + ((size_t)tile * KB + kb0) * (G * 3200);
      for (int i = 0; i < nk; i++) {
        const int sl = i % ST, h = i & 1;
        if (i >= ST) mbar_wait(empty + sl, ((i / ST) - 1) & 1);
        uint8_t* st = smem + sl * SB;
        mbar_expect(full + sl, (m < NT ? m : NT) * 128 + (h ? W1 : W0));   // bf16-C c17: x box of min(m, NT) rows
        bulk(st + XB, wsrc + (size_t)(i >> 1) * (G * 3200) + (h ? W0 : 0), h ? W1 : W0, full + sl);
        tma2d(st, &mx, (kb0 + (i >> 1)) * 128 + 64 * h, 0, full + sl);
      }
      (void)0;
    } else if ((tid >> 5) == 9) {   // helper warp: escapes of this 64-row tile in this K slice -> fixbuf
      const int lane = tid & 31;
      const int e0 = __ldg(fptr + tile), ne = __ldg(fptr + tile + 1) - e0;
      int pos = 0; float wv = 0.f, cv = 0.f;
      if (lane < ne) { pos = __ldg(fpos + e0 + lane); wv = __ldg(fval + 2 * (e0 + lane)); cv = __ldg(fval + 2 * (e0 + lane) + 1); }
      const int kk = pos & 8191;
      unsigned msk = __ballot_sync(0xffffffffu, lane < ne && (kk >> 7) >= kb0 && (kk >> 7) < kb1);
      int cnt = 0;
      while (msk) {
        const int j = __ffs(msk) - 1;
        msk &= msk - 1;
        const int pj = __shfl_sync(0xffffffffu, pos, j);
        const float wj = __shfl_sync(0xffffffffu, wv, j), cj = __shfl_sync(0xffffffffu, cv, j);
        const int kj = pj & 8191;
#pragma unroll
        for (int i = 0; i < NT / 32; i++) {
          const int n = lane + 32 * i;
          const float xv = n < m ? __bfloat162float(xg[(size_t)n * K + kj]) : 0.f;
          fixbuf[cnt * NT + n] = fmaf(xv, wj, -xv * cj);   // x * w_true - x * w_coded, exact products
        }
        if (lane == 0) s_tk[4 + cnt] = pj >> 13;
        cnt++;
      }
      __syncwarp();
      if (lane == 0) {
        s_tk[2] = cnt;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(xbar)) : "memory");
      }
    }
    return;
  }
  const int t = tid & 127, warp = t >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3, tl = warp;
  float d[NV];
#pragma unroll
  for (int i = 0; i < NV; i++) d[i] = 0.f;
  uint32_t a0[4][4], a1[4][4];
  uint2 tg = make_uint2(0, 0), th = make_uint2(0, 0);
  // bf16-C zs3 lean loop: WG w takes blocks w, w + 2, ... (both halves), as zs2; slot s0 / phase ph of the block's half 0 advance by
  // 4 stages per block with one compare (ST even, so half 1 = slot s0 + 1, same phase); warp-uniform wg -> uniform stage addresses
  static_assert(ST % 2 == 0 && ST >= 4, "zs3 needs an even ring depth");
  const int wgu = __shfl_sync(0xffffffffu, wg, 0);
  const uint32_t sm0 = su32(smem), fb0 = su32(full), eb0 = su32(empty);
  const uint32_t o0 = XB + tl * 1664 + lane * 16, o1 = XB + tl * 1536 + lane * 16, ot = XB + tl * 1664 + 1536 + g * 8;
  int s0 = 2 * wgu, ph = 0, sp = -1;
  const int nb = nk >> 1;
#define ZS3_HALF(SL, H, A, AP, ARR) do { \
    mbar_wait_a(fb0 + 8 * (SL), ph); \
    const uint8_t* sg = smem + (SL) * SB; \
    if (true) { \
      if ((H) == 0) { tg = *(const uint2*)(sg + ot); th = *(const uint2*)(sg + ot + 64); } \
      const uint8_t* wp = sg + ((H) ? o1 : o0); \
      decode4l(wp, wp + 1024, tg, th, A); \
      fence_d<NT>(d); \
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); \
      const uint64_t db = make_desc(sm0 + (SL) * SB); \
      wgr<NT>(d, A[0], db); wgr<NT>(d, A[1], db + 2); wgr<NT>(d, A[2], db + 4); wgr<NT>(d, A[3], db + 6); \
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); \
      fence_d<NT>(d); \
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); \
      keep4(AP); fence_d<NT>(d); \
      if ((ARR) >= 0 && lane == 0) mbar_arrive_a(eb0 + 8 * (ARR)); \
    } else { __syncwarp(); if (lane == 0) mbar_arrive_a(eb0 + 8 * (SL)); } \
  } while (0)
  for (int b = wgu; b < nb; b += 2) {
    ZS3_HALF(s0, 0, a0, a1, sp);
    ZS3_HALF(s0 + 1, 1, a1, a0, s0);
    sp = s0 + 1;
    s0 += 4;
    if (s0 >= ST) { s0 -= ST; ph ^= 1; }
  }
#undef ZS3_HALF
  if (true) { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); keep4(a0); keep4(a1); fence_d<NT>(d); }
  if (true && sp >= 0 && lane == 0) mbar_arrive_a(eb0 + 8 * sp);
  // WG combine through the ring: every stage was consumed by both WGs, so nothing writes the ring any more
  asm volatile("bar.sync 3, 256;" ::: "memory");
  float4* wx = reinterpret_cast<float4*>(smem);
  if (wg == 1) {
#pragma unroll
    for (int j = 0; j < NV / 4; j++) wx[j * 128 + t] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
  }
  asm volatile("bar.sync 3, 256;" ::: "memory");
  if (wg == 1) return;
#pragma unroll
  for (int j = 0; j < NV / 4; j++) {
    const float4 v = wx[j * 128 + t];
    d[4 * j] += v.x; d[4 * j + 1] += v.y; d[4 * j + 2] += v.z; d[4 * j + 3] += v.w;
  }
  {   // escape corrections (computed by the helper warp during the main loop)
    asm volatile("{ .reg .pred p; XW_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], 0; @!p bra XW_%=; }" :: "r"(su32(xbar)) : "memory");
    const int nf = s_tk[2];
    for (int e = 0; e < nf; e++) {
      const int r = s_tk[4 + e];
      if (((r >> 4) & 3) == warp && (r & 7) == g) {
        const int hh = (r >> 3) & 1;
#pragma unroll
        for (int c = 0; c < NT / 8; c++)
#pragma unroll
          for (int b = 0; b < 2; b++) {
            const float v = fixbuf[e * NT + 8 * c + 2 * tq + b];
            if (hh) d[4 * c + 2 + b] += v; else d[4 * c + b] += v;
          }
      }
    }
  }
  if (t == 0) (void)0;
  if (CS > 1) {   // reduce-scatter over 8-token units: push every unit to its owner, own units summed in rank order
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every peer has started: its inbox barrier is live
#pragma unroll
    for (int c = 0; c < NU; c++) {
      const int o = owner_of<NU, CS>(c);
      if (o == rank) continue;
      const int slot = rank < o ? rank : rank - 1, ul = c - o * NU / CS;
      const uint32_t a = mapa(su32(inbox + ((size_t)(slot * NUO + ul) * 128 + t)), o), bb = mapa(su32(ibar), o);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(a), "f"(d[4 * c]), "f"(d[4 * c + 1]), "f"(d[4 * c + 2]), "f"(d[4 * c + 3]), "r"(bb) : "memory");
    }
    asm volatile("{ .reg .pred p; IW_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra IW_%=; }"
                 :: "r"(su32(ibar)) : "memory");
    if (t == 0) (void)0;
#pragma unroll
    for (int c = 0; c < NU; c++) {
      if (owner_of<NU, CS>(c) != rank) continue;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int s = 0; s < CS; s++) {
        const float4 v = s == rank ? make_float4(d[4 * c], d[4 * c + 1], d[4 * c + 2], d[4 * c + 3])
                                   : inbox[(size_t)(((s < rank ? s : s - 1) * NUO) + (c - u_lo)) * 128 + t];
        if (s == 0) acc = v; else { acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; }
      }
      d[4 * c] = acc.x; d[4 * c + 1] = acc.y; d[4 * c + 2] = acc.z; d[4 * c + 3] = acc.w;
    }
  }
  // BF16 out for my units: per unit an [8 tokens][64 rows] tile (128 B per token row, 16-B chunks swizzled with token % 8) and one TMA store
  wg_bar(1);   // all WG0 threads are done reading wx: the ring can hold the output tiles
  uint8_t* T = smem;
  {
    const int r = 16 * warp + g;
#pragma unroll
    for (int c = 0; c < NU; c++) {
      if (CS > 1 && owner_of<NU, CS>(c) != rank) continue;
#pragma unroll
      for (int b = 0; b < 2; b++) {
        const int n = 2 * tq + b;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          const int rr = r + 8 * hh, ch = (rr >> 3) ^ n;
          *reinterpret_cast<__nv_bfloat16*>(T + (c - u_lo) * 1024 + n * 128 + ch * 16 + (rr & 7) * 2) = __float2bfloat16(d[4 * c + 2 * hh + b]);
        }
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  wg_bar(1);
  if (t == 0) {
    for (int c = u_lo; c < u_hi; c++)
      if (8 * c < m)
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" :: "l"(&mo8), "r"(row_base), "r"(8 * c), "r"(su32(T + (c - u_lo) * 1024)) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    (void)0;
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t box_cols) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode, "no cuTensorMapEncodeTiled");
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {box_cols, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  return mp;
}

template <int NT, int ST, int CS>
void launch(const at::Tensor& Wc, const at::Tensor& x, at::Tensor& out, const at::Tensor& fptr, const at::Tensor& fpos,
            const at::Tensor& fval, int N, int K, at::Tensor& stamps) {
  constexpr int SB = (NT * 128 + 4 * 1664 + 1023) / 1024 * 1024, NU = NT / 8, NUO = (NU + CS - 1) / CS;
  constexpr int IB = CS > 1 ? (CS - 1) * NUO * 128 * 16 : 16;
  const int m = x.size(0);
  TORCH_CHECK(N % 64 == 0 && K % 128 == 0 && (K / 128) >= 2 * CS && m <= NT && x.size(1) == K && K <= 8192, "zsq shape");
  TORCH_CHECK((N / 64) * CS <= 132 && ST * SB >= NT * 64 * 4 && ST * SB >= NU * 1024, "zsq grid / ring");
  const int smem = 1024 + ST * SB + IB + 16 * ST + 16 + 16 + 4 * (4 + bfzqlxrnk::MAXF) + 4 * bfzqlxrnk::MAXF * NT + 16;
  TORCH_CHECK(smem <= 227 * 1024, "zsq smem ", smem);
  TORCH_CHECK(stamps.numel() >= 8 * (N / 64) * CS, "zsq stamps");
  auto kern = zsq_kernel<NT, ST, CS>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (CS > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  CUtensorMap mx = make_map(x.data_ptr(), m, K, m < NT ? m : NT, 64), mo8 = make_map(out.data_ptr(), m, N, 8, 64);   // bf16-C c17
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CS, N / 64, 1);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, mx, mo8, (const uint8_t*)Wc.data_ptr<uint8_t>(), (const int*)fptr.data_ptr<int>(),
                                     (const int*)fpos.data_ptr<int>(), (const float*)fval.data_ptr<float>(),
                                     (const __nv_bfloat16*)x.data_ptr(), N, K, m, (long long*)stamps.data_ptr<int64_t>());
  TORCH_CHECK(e == cudaSuccess, "zsq launch: ", cudaGetErrorString(e));
}
}  // namespace bfzqlxrnk

void bfzq_run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K,
             int64_t NT, int64_t ST, int64_t CS, at::Tensor stamps) {
#define ZQ(nt, st, cs) if (NT == nt && ST == st && CS == cs) { bfzqlxrnk::launch<nt, st, cs>(Wc, x, out, fptr, fpos, fval, (int)N, (int)K, stamps); return; }
  ZQ(128, 8, 3)
#undef ZQ
  TORCH_CHECK(false, "no zsq config");
}
"""
_BFZQ_SRC = _BFZQ_SRC.replace("@@WG@@", _bfcz_wg(64) + _bfcz_wg(128))
# ===== component DZOF (bf16-C, BF16 board, Oct 28): o at m = 1 and 8 (ops/clean-max/bf16-C/dzo.py + dzof.py + gen_c14.py). DZO's
# structure (128 CTAs x 512 threads, every z12 weight byte requested at entry, decoded in registers into mma.sync fragments, 4
# k-group partials summed in a fixed order) plus exact FP32 escape corrections from a per-CTA shared-memory list with per-row offsets,
# so it is valid on any weights (the pack refuses > 128 escapes per 64-row CTA; prepare then keeps o's other paths).
_BFDZOF_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
namespace bfdzofrnk {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ uint32_t lopf2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r; asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
// one 64-k half of a 16-row tile: 4 k16 A fragments from the lane's two low-byte words, its code word and its rows' tables
template <int MODE>
__device__ __forceinline__ void dec_half(uint4 lo0, uint4 lo1, uint4 cw, uint2 tg, uint2 th, uint32_t (&a)[4][4]) {
#pragma unroll
  for (int pp = 0; pp < 2; pp++) {
    const uint4 lo = pp ? lo1 : lo0;
#pragma unroll
    for (int f = 0; f < 2; f++) {
      const uint32_t L0 = f ? lo.z : lo.x, L1 = f ? lo.w : lo.y;
      const uint32_t C = pp ? (f ? cw.w : cw.z) : (f ? cw.y : cw.x);
      if (MODE == 1) { a[2 * pp + f][0] = L0; a[2 * pp + f][1] = L1; a[2 * pp + f][2] = C; a[2 * pp + f][3] = L0 ^ C; continue; }
      const uint32_t ch = C >> 16;
      const uint32_t mg = prmt(tg.x, tg.y, C & 0x7777u), mh = prmt(th.x, th.y, ch & 0x7777u);
      const uint32_t pg = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, C), ph = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, ch);
      const uint32_t hg = lopf2(mg, pg << 1, 0x80808080u), hh = lopf2(mh, ph << 1, 0x80808080u);
      a[2 * pp + f][0] = prmt(L0, hg, 0x5140); a[2 * pp + f][2] = prmt(L0, hg, 0x7362);
      a[2 * pp + f][1] = prmt(L1, hh, 0x5140); a[2 * pp + f][3] = prmt(L1, hh, 0x7362);
    }
  }
}
__device__ __forceinline__ void mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
constexpr int XS = 1032;   // padded x row (bf16)
constexpr int PR = 68;     // partial row stride: 64 W rows + 4
constexpr int MAXE = 128;  // bf16-C dzof: escapes per 64-row CTA held in smem (pack() refuses more)
// KG k-groups of 1024 / KG k per warp (BPW = 8 / KG z records of 128 k each); 4 * KG warps; every weight load issued at entry
template <int M, int KG, int MODE, int XF = 0>
__global__ void __launch_bounds__(128 * KG, 1) dzo_k(const uint8_t* __restrict__ Wc, const __nv_bfloat16* __restrict__ x, int m,
                                                     __nv_bfloat16* __restrict__ y, const int* __restrict__ fptr,
                                                     const int* __restrict__ fpos, const float* __restrict__ fval,
                                                     const int* __restrict__ rofs) {
  constexpr int NT = 128 * KG, BPW = 8 / KG;
  extern __shared__ __align__(16) uint8_t sm[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(sm);          // [M][XS]
  float* part = reinterpret_cast<float*>(sm + M * XS * 2);           // [KG][M][PR]
  int* s_fpos = reinterpret_cast<int*>(part + KG * M * PR);           // bf16-C dzof: [MAXE] escape positions of this CTA
  float* s_fval = reinterpret_cast<float*>(s_fpos + MAXE);           // [MAXE][2] true, coded
  int* s_rofs = reinterpret_cast<int*>(s_fval + 2 * MAXE);           // [65] row offsets into this CTA's list
  const int e0_ = __ldg(fptr + blockIdx.x), ne_ = __ldg(fptr + blockIdx.x + 1) - e0_;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rt = warp & 3, kg = warp >> 2;
  constexpr int XCH = M * 128, XPT = (XCH + NT - 1) / NT;   // 16-B chunks of x [M][1024], per thread
  uint4 xv[XPT];
  if (XF) {
#pragma unroll
    for (int i = 0; i < XPT; i++) {
      const int ch = tid + NT * i, row = ch >> 7, col = ch & 127;
      xv[i] = (ch < XCH && row < m) ? __ldg(reinterpret_cast<const uint4*>(x) + (size_t)row * 128 + col) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  uint4 L[BPW][4], Cw[BPW][2];
  uint2 TG[BPW], TH[BPW];
#pragma unroll
  for (int b = 0; b < BPW; b++) {
    const uint8_t* rec = Wc + ((size_t)(blockIdx.x * 4 + rt) * 8 + kg * BPW + b) * 3200;
#pragma unroll
    for (int q = 0; q < 4; q++) L[b][q] = __ldg(reinterpret_cast<const uint4*>(rec + 512 * q + lane * 16));
    Cw[b][0] = __ldg(reinterpret_cast<const uint4*>(rec + 2048 + lane * 16));
    Cw[b][1] = __ldg(reinterpret_cast<const uint4*>(rec + 2560 + lane * 16));
    TG[b] = __ldg(reinterpret_cast<const uint2*>(rec + 3072 + g * 8));
    TH[b] = __ldg(reinterpret_cast<const uint2*>(rec + 3072 + 64 + g * 8));
  }
#pragma unroll
  for (int i = 0; i < XPT; i++) {
    const int ch = tid + NT * i;
    if (ch < XCH) {
      const int row = ch >> 7, col = ch & 127;
      const uint4 v = XF ? xv[i] : (row < m ? __ldg(reinterpret_cast<const uint4*>(x) + (size_t)row * 128 + col) : make_uint4(0u, 0u, 0u, 0u));
      *reinterpret_cast<uint4*>(xs + row * XS + col * 8) = v;
    }
  }
  for (int i = threadIdx.x; i < ne_; i += blockDim.x) {   // bf16-C dzof
    s_fpos[i] = __ldg(fpos + e0_ + i); s_fval[2 * i] = __ldg(fval + 2 * (e0_ + i)); s_fval[2 * i + 1] = __ldg(fval + 2 * (e0_ + i) + 1);
  }
  if (threadIdx.x < 65) s_rofs[threadIdx.x] = __ldg(rofs + blockIdx.x * 65 + threadIdx.x) - e0_;
  __syncthreads();
  const int mi = lane >> 3, mr = lane & 7;
  constexpr int NG = M >= 16 ? M / 16 : 1;
  float c[NG][2][4];
#pragma unroll
  for (int q = 0; q < NG; q++)
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) c[q][n][e] = 0.f;
#pragma unroll
  for (int b = 0; b < BPW; b++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      uint32_t a[4][4];
      dec_half<MODE>(L[b][2 * h], L[b][2 * h + 1], Cw[b][h], TG[b], TH[b], a);
      const int k0 = 128 * (kg * BPW + b) + 64 * h;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        if (M >= 16) {
#pragma unroll
          for (int q = 0; q < NG; q++) {
            uint32_t b0, b1, b2, b3;
            const uint32_t base = su32(xs + (16 * q + 8 * (mi >> 1) + mr) * XS + k0 + 16 * s + 8 * (mi & 1));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(base));
            mma(c[q][0], a[s], b0, b1);
            mma(c[q][1], a[s], b2, b3);
          }
        } else {
          uint32_t b0, b1;
          const uint32_t base = su32(xs + mr * XS + k0 + 16 * s + 8 * (mi & 1));
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(base));
          mma(c[0][0], a[s], b0, b1);
        }
      }
    }
  float* pp = part + kg * M * PR + 16 * rt;   // C: c0 (row g, token 2t), c1 (g, 2t + 1), c2 / c3 rows g + 8
#pragma unroll
  for (int q = 0; q < NG; q++)
#pragma unroll
    for (int n = 0; n < (M >= 16 ? 2 : 1); n++) {
      const int tk = 16 * q + 8 * n + 2 * t;
      pp[tk * PR + g] = c[q][n][0]; pp[(tk + 1) * PR + g] = c[q][n][1];
      pp[tk * PR + g + 8] = c[q][n][2]; pp[(tk + 1) * PR + g + 8] = c[q][n][3];
    }
  __syncthreads();
  for (int o = tid; o < 64 * M; o += NT) {
    const int tok = o >> 6, r = o & 63;
    if (tok >= m) continue;
    float s = part[tok * PR + r];
#pragma unroll
    for (int k = 1; k < KG; k++) s += part[(k * M + tok) * PR + r];
    for (int e = s_rofs[r], e1 = s_rofs[r + 1]; e < e1; e++) {   // bf16-C dzof: this row's escapes, exact FP32, list order
      const float xv = __bfloat162float(xs[tok * XS + (s_fpos[e] & 0xFFFF)]);
      s += fmaf(xv, s_fval[2 * e], -xv * s_fval[2 * e + 1]);   // x * w_true - x * w_coded
    }
    y[(size_t)tok * 8192 + blockIdx.x * 64 + r] = __float2bfloat16(s);
  }
}
template <int M, int KG, int MODE, int XF = 0>
void launch(const at::Tensor& Wc, const at::Tensor& x, at::Tensor& y, int m, const at::Tensor& fptr, const at::Tensor& fpos,
            const at::Tensor& fval, const at::Tensor& rofs) {
  constexpr int SMEM = M * XS * 2 + KG * M * PR * 4 + MAXE * 12 + 65 * 4;
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(dzo_k<M, KG, MODE, XF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); set = true; }
  dzo_k<M, KG, MODE, XF><<<128, 128 * KG, SMEM, at::cuda::getCurrentCUDAStream()>>>(Wc.data_ptr<uint8_t>(), (const __nv_bfloat16*)x.data_ptr(), m,
                                                                                (__nv_bfloat16*)y.data_ptr(), fptr.data_ptr<int>(), fpos.data_ptr<int>(), fval.data_ptr<float>(),
                                                                                rofs.data_ptr<int>());
}
}  // namespace bfdzofrnk

void bfdzof_run(at::Tensor Wc, at::Tensor x, at::Tensor y, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, at::Tensor rofs, int64_t M, int64_t KG,
              int64_t MODE) {   // MODE 2 = full decode, x loads first
  const int m = x.size(0);
  TORCH_CHECK(x.is_contiguous() && x.size(1) == 1024 && m <= M && y.size(0) == m && y.size(1) == 8192 && Wc.numel() == 512 * 8 * 3200, "dzof shape");
  TORCH_CHECK(fptr.numel() == 129 && rofs.numel() == 128 * 65 && fpos.dtype() == at::kInt && fval.dtype() == at::kFloat, "dzof escapes");
  if (M == 8 && KG == 4 && MODE == 2) { bfdzofrnk::launch<8, 4, 0, 1>(Wc, x, y, m, fptr, fpos, fval, rofs); return; }
  TORCH_CHECK(false, "no dzof config");
}
"""


def _bfdzof_pack(W):
    """o W [8192, 1024] BF16 -> DZO's raw z records + a CSR of escapes per 64-row CTA (sorted by row, then k)."""
    wc, rows, ks, fd = _bfcz_zk_pack(W)   # BFCZ's natural-k z records (the format DZO / DZOF decode)
    dev = W.device
    fptr = torch.zeros(129, dtype=torch.int32, device=dev)
    if rows.numel():
        key = (rows // 64) * (1 << 30) + (rows % 64) * (1 << 16) + ks
        order = torch.argsort(key)
        rows, ks, fd = rows[order], ks[order], fd[order]
        cnt = torch.bincount(rows // 64, minlength=128)
        assert int(cnt.max()) <= 128, "dzof: more than MAXE = 128 escapes in one 64-row CTA"
        fptr[1:] = torch.cumsum(cnt, 0).int()
        fpos = (((rows % 64) << 16) | ks).int().contiguous()
        fval = fd.float().contiguous().view(-1)
    else:
        fpos = torch.zeros(1, dtype=torch.int32, device=dev)
        fval = torch.zeros(2, dtype=torch.float32, device=dev)
    rofs = torch.zeros(128, 65, dtype=torch.int32, device=dev)   # rofs[c][r] = first escape of row r of CTA c (absolute), rofs[c][64] = end
    if rows.numel():
        rc = torch.bincount(rows.long(), minlength=8192).view(128, 64)
        rofs[:, 1:] = torch.cumsum(rc, 1).int()
        rofs += fptr[:-1].view(128, 1)
    else:
        rofs += 0
    return {"wc": wc.contiguous().view(-1), "fptr": fptr, "fpos": fpos, "fval": fval, "rofs": rofs.contiguous().view(-1),
            "nfix": int(rows.numel())}



_bfzz = _bgb_inline(name="bfc_bf16_zzqdrq_lqc14xbzr_e2dz6nk", cpp_sources="void bfdzof_run(at::Tensor Wc, at::Tensor x, at::Tensor y, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, at::Tensor rofs, int64_t M, int64_t KG, int64_t MODE); void bfzq_run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K, int64_t NT, int64_t ST, int64_t CS, at::Tensor stamps); void bfdzr_run(at::Tensor Wp, at::Tensor x, at::Tensor out, int64_t MT); void bfcq_run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K, int64_t nA, int64_t SB, int64_t MODE, at::Tensor sta, at::Tensor stb); int64_t bfcq_cap(); void bfcz_run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor sy, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K, int64_t NT, int64_t ST, int64_t S, int64_t MODE, int64_t L1B, at::Tensor stamps, int64_t OUT); void bfzs_run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K, int64_t NT, int64_t ST, int64_t CS, int64_t MODE, at::Tensor stamps);",
                    cuda_sources=_BFCZ_SRC + "\n" + _BFZS_SRC + "\n" + _BFCQ_SRC + "\n" + _BFDZR_SRC + "\n" + _BFZQ_SRC + "\n" + _BFDZOF_SRC, functions=["bfdzof_run", "bfcz_run", "bfzs_run", "bfcq_run", "bfcq_cap", "bfdzr_run", "bfzq_run"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
_bfcz = _bfzs = _bfcq = _bfdzr = _bfzq = _bfdzof = _bfzz


# ======================================================================================================================
# Component NFX (bf16-C c25, gen_c25.py). PUBLIC CODE: https://github.com/NathenFernandes/muse-bf16-proj, branch 'solution',
# submission.py (sha256 111630ff363e...), Copyright (c) 2026 Nathen Fernandes, MIT License (its text: _LICENSE_NATHEN above, carried since
# c22). Changes made by bf16-C (Concept, T-1209), Oct 28 2026:
#   1. a slice of its top-level statements (ops/clean-max/bf16-C/nfslice.py; 34 statements, verbatim, original order) for the
#      families olayer, qkvbig, routertail, v10tune, except that each of its zlib + base64 packed source strings (_zsrc(...), 40 in the file) is
#      replaced by its decompressed text, byte for byte, so no packed source remains; its layered prepare / kernel_fn chain, its
#      prepare's thread pool and its SGLang fallback are not carried;
#   2. embedded as the string _NFX_SRC with its three-single-quote strings stored as @@TSQ@@ (restored before exec) and executed as
#      the separate module _nfx;
#   3. _nfx_bundle_qkv_prepare / _nfx_bundle_qkv_run: the qkv_gate m = 8 lines of its prepare_bundle / run_bundle, names qualified;
#      _nfx_qkvbig_prepare / _nfx_olayer_prepare / _nfx_olayer_run: its qkvbig and olayer prepares with only the config it uses at
#      m = 128 (one kernel build each instead of 3 / 27), its own checks and warm-up kept;
#   4. called from prepare() (each routed family's own prepare, once) and kernel_fn (NFX_ROUTES, exactly the scored m).
#   5. by E2 (Concept, T-1209), Oct 30 2026 (ops/clean-max/E2/q128/gen_e2qp.py): in tt_v14_qkv_QKVBIG_CUDA's load, PIPE bit 8192 takes
#      the W stage from a pre-swizzled pack by one 8 KB cp.async.bulk (bit 16384: chunks in round-robin order) instead of a TMA box
#      of the row-major W, its address passed in the kernel's stamps argument; _nfx_qkvbig_prepare uses _E2_QBIG_CFG and no warm-up;
#      _e2_qbig_late builds the pack last in prepare() and warms up; _e2_qbig_run keeps tt_v14_qkv_run_qkvbig's checks.
#   6. by E2 (Concept, T-1209), Oct 30 2026 (ops/clean-max/E2/rk/gen_e2qp3.py): _nfx_olayer_prepare builds olayer at the config
#      (128, 64, 8, 3, 1, 1) instead of OLAYER_NEARBY_CONFIGS[128] = (128, 128, 4, 3, 1, 1) (same kernel, same k order).
#   7. by E2 (Concept, T-1209), Oct 30 2026 (ops/clean-max/E2/q128/gen_e2qp5.py): with PIPE bit 524288 tt_v14_qkv_QKVBIG_CUDA's RED 5
#      split-K exchange runs in rounds of three float4 columns, each on its own inbox mbarrier, each CTA summing, staging and
#      storing its own column of a round as soon as it lands (bit 2097152: push round t, then process round t - 2); same sums in
#      the same order.
# ======================================================================================================================
_NFX_SRC = r'''# bf16-C SYMB (sym/gen_symb.py on 5f8118d28e67; prefill-C's SYMX mechanism): this load_inline links every extension with a version
# script exporting only PyInit_* (no cross-library binding or unification of same-named C++ symbols); objects unchanged, names + '_sv1'.
def _pfc_symx_wrap(fn):
    import os, tempfile
    m = os.path.join(tempfile.gettempdir(), "pfc_sym_v1.map")
    if not os.path.exists(m):
        part = "%s.%d" % (m, os.getpid())
        with open(part, "w") as f:
            f.write("{ global: PyInit_*; local: *; };" + chr(10))
        os.replace(part, m)

    def load_inline(*args, **kw):
        if len(args) > 6:   # extra_ldflags itself passed positionally: not handled
            raise TypeError("bf16-C SYMB: pass extra_ldflags by keyword")
        if args:
            args = (args[0] + "_sv1",) + tuple(args[1:])
        else:
            kw["name"] = kw["name"] + "_sv1"
        kw["extra_ldflags"] = list(kw.get("extra_ldflags") or []) + ["-Wl,--version-script=" + m]
        return fn(*args, **kw)
    return load_inline
from typing import TypedDict

import torch

class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]

OLAYER_CUDA = r"""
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
"""

OLAYER_CPP = @@TSQ@@#include <pybind11/pybind11.h>
#include <stdint.h>
int ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
@@TSQ@@

def olayer_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join(f'%{i}' for i in range(n // 2))
        outs = ','.join(f'"+f"(a[{i}])' for i in range(n // 2))
        functions.append(f@@TSQ@@OD void ol_mma{n}(float* a,uint64_t w,uint64_t x) {{
          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n//2}, %{n//2+1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));
        }}@@TSQ@@)
    cases = '\n'.join(f'case {i}: return ol_launch_t<{",".join(map(str,tuple(c)+(1,) if len(c)==6 else c))}>(x,w,out,m,stream,query);' for i,c in enumerate(configs))
    calls = '\n'.join(f'if constexpr(BN=={n}) ol_mma{n}(a,aw,ax);' for n in ns)
    return OLAYER_CUDA.replace('@@MMA@@','\n'.join(functions)).replace('@@CASES@@',cases).replace('@@CALL@@',calls)

def build_olayer(configs):
    for cfg in configs:
        bn,bk,st,pipe,pack,hint,*groups = cfg
        tw = groups[0] if groups else 1
        if (bn<16 or bn>256 or bn%8 or bk not in (64,128,256) or st<1
                or st*((64+bn*tw)*bk*2+16)>227000 or pipe not in (0,1,2,3)
                or (pipe&1 and st<2) or pack not in (0,1,2) or hint not in (0,1)
                or tw not in (1,2) or bn*tw>256 or (tw>1 and not pipe&2)):
            raise ValueError(f'unsupported olayer configuration: {cfg}')
    source = olayer_source(configs)
    name = 'olayer_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name,OLAYER_CPP,cuda_sources=source,functions=['ol_launch'],
                       extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],
                       no_implicit_headers=True,with_pytorch_error_handling=False)

def pack_olayer(weight) -> torch.Tensor:
    columns = torch.arange(64,device=weight.device)[None,:] ^ ((torch.arange(64,device=weight.device)[:,None]&7)*8)
    tiled = weight.reshape(128,64,16,64).permute(0,2,1,3)
    return tiled.gather(-1,columns.expand(128,16,64,64)).contiguous()

OLAYER_NEARBY_CONFIGS = {
    bn: (bn,128,4,3,1,1) if bn<=128 else (bn,64,min(8,227000//((64+bn)*128+16)),3,1,1)
    for bn in range(72,249,8)
}

def prepare_olayer_candidates(weights,configs) -> dict:
    weight = weights['o'].contiguous()
    return {'enabled':True,'ext':build_olayer(configs),'configs':configs,'weight':weight,
            'packed':pack_olayer(weight) if any(c[4]==1 for c in configs) else None,
            'tiled32':weight.reshape(256,32,16,64).permute(0,2,1,3).contiguous() if any(c[4]==2 for c in configs) else None}

def run_olayer_candidate(x,st,index) -> torch.Tensor:
    pack = st['configs'][index][4]
    weight = st['tiled32'] if pack==2 else st['packed'] if pack==1 else st['weight']
    out = torch.empty((x.shape[0],8192),device=x.device,dtype=torch.bfloat16)
    rc = st['ext'].ol_launch(index,x.data_ptr(),weight.data_ptr(),out.data_ptr(),x.shape[0],torch.cuda.current_stream().cuda_stream,0)
    if rc:
        raise RuntimeError(f'olayer launch failed: {rc}, config={st["configs"][index]}')
    return out

def tt_v10_tune_pack_weight(w: torch.Tensor, rows: int) -> torch.Tensor:
    n, k = w.shape
    col = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(rows, device=w.device)[:, None] & 7) * 8
    return w.reshape(n // rows, rows, k // 64, 64).permute(0, 2, 1, 3).gather(-1, col.expand(n // rows, k // 64, rows, 64)).reshape(n, k).contiguous()

tt_v10_tune_RL_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t rl_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void rl_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void rl_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t rl_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void rl_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void rl_early_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=rl_addr(sm),full=base+ST*SB,empty=full+ST*8;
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
    } else if constexpr(PACK==2) rl_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else rl_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    rl_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr(PIPE&4) __syncthreads();
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  if constexpr(!(PIPE&4)) __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {rl_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      rl_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=rl_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=rl_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) rl_arrive(empty+(done%ST)*8);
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
int rl_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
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
int rl_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=rl_early_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=rl_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=rl_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int rl_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
"""

tt_v10_tune_RL_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint rl_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'

def tt_v10_tune_rl_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join((f'%{i}' for i in range(n // 2)))
        outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
        functions.append(f'OD void rl_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
    cases = '\n'.join((f"case {i}: return rl_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for i, c in enumerate(configs)))
    calls = '\n'.join((f'if constexpr(BN=={n}) rl_mma{n}(a,aw,ax);' for n in ns))
    return tt_v10_tune_RL_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)

def tt_v10_tune_build_rl(configs):
    for cfg in configs:
        bn, bk, st, pipe, pack, hint, *groups = cfg
        tw = groups[0] if groups else 1
        if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (2, 3, 6, 7, 14, 15)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
            raise ValueError(f'unsupported rl configuration: {cfg}')
    tt_v10_tune_source = tt_v10_tune_rl_source(configs)
    name = 'rl_' + hashlib.sha256(tt_v10_tune_source.encode()).hexdigest()[:12]
    return load_inline(name, tt_v10_tune_RL_CPP, cuda_sources=tt_v10_tune_source, functions=['rl_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)

def prepare_v10_tune(weights: Weights) -> dict:
    weight = weights.get('o')
    if weight is None or not weight.is_cuda or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (8192, 1024):
        return {}
    if torch.cuda.get_device_capability(weight.device) != (9, 0):
        return {}
    return {'ext': tt_v10_tune_build_rl([(256, 64, 5, 7, 1, 1, 1)]),
            'weight': tt_v10_tune_pack_weight(weight.contiguous(), 64)}

def run_v10_tune(x: torch.Tensor, layer: str, n: int, state: dict) -> torch.Tensor | None:
    if layer != 'o' or n != 8192 or not state or x.ndim != 2 or tuple(x.shape) != (256, 1024):
        return None
    if x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16 or x.device != state['weight'].device:
        return None
    output = torch.empty((256, 8192), device=x.device, dtype=torch.bfloat16)
    rc = state['ext'].rl_launch(0, x.data_ptr(), state['weight'].data_ptr(), output.data_ptr(),
                                256, torch.cuda.current_stream(x.device).cuda_stream, 0)
    if rc:
        raise RuntimeError(f'm256tune O launch failed: {rc}')
    return output

def tt_v14_qkv_qbig_mma(n):
    regs = ','.join((f'%{i}' for i in range(n // 2)))
    outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
    return f'__device__ __forceinline__ void q_mma_{n}(float* a,uint64_t x,uint64_t w) {{\n      asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(x),"l"(w));\n    }}'

tt_v14_qkv_QKVBIG_CUDA = r"""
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
  constexpr int RB=ST*SB+ST*16, RECV=RED==3?0:RB+((PIPE&524288)?64:16);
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
    else if constexpr(PIPE&8192) {   // E2 Oct 30: W stage from the pre-swizzled pack (bit 16384: round-robin chunk order)
      const size_t ch=(PIPE&16384)?((size_t)(kb+i)*G+group):((size_t)group*128+kb+i);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;"
        ::"r"(base+stage*SB),"l"(reinterpret_cast<const unsigned char*>(stamps)+ch*8192),"r"(8192),"r"(bars+stage*8),"l"(pw):"memory");
    }
    else tma(base+stage*SB,&tw,(kb+i)*64,group*LR,bars+stage*8,pw);
#pragma unroll
    for(int q=0;q<KT;q++)tma(base+stage*SB+KT*WB+q*XB,&tx,((kb+i)*KT+q)*64,tok,bars+stage*8,px);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) {q_init(bars+i*8,1);if constexpr(PIPE&2)q_init(empty+i*8,4);}
    if constexpr(S>1) {q_init(rb,1);if constexpr(PIPE&524288){for(int k=1;k<(TM/8+S-1)/S;k++)q_init(rb+k*8,1);}}
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    if constexpr(S>1 && RED<4) {q_expect(rb,(S-1)*own*16);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
#pragma unroll
    for(int i=0;i<ST;i++) if(i<nkb)load(i);
  }
  __syncthreads();
  if constexpr(S>1 && RED>=4) {
    if(tid==((PIPE&2)?128:0)) {
      if constexpr(PIPE&524288) {for(int k=0;k<(TM/8+S-1)/S;k++) if(k*S+rank<TM/8) q_expect(rb+k*8,(S-1)*128*16);}
      else q_expect(rb,(S-1)*own*16);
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
    if constexpr(RED==5 && (PIPE&524288)) {   // E2 Oct 30: per-round inboxes; each own round summed, staged and stored as it lands
      constexpr int NK=(TM/8+S-1)/S, LAG=(PIPE&2097152)?2:NK;
#pragma unroll
      for(int t=0;t<NK+LAG;t++) {
        if(t<NK) {
#pragma unroll
          for(int i=0;i<S;i++) {
            const int j=t*S+i;
            if(j<TM/8 && i!=rank) q_push(q_map(base+RECV+((rank-(rank>i))*OWN+t*128+tid)*16,i),
              make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),q_map(rb+t*8,i));
          }
        }
        if(t>=LAG) {
          const int k=t-LAG;
#pragma unroll
          for(int i=0;i<S;i++) {
            const int j=k*S+i;
            if(j<TM/8 && i==rank) {
              q_wait(rb+k*8,0);
              float4 sum=make_float4(0,0,0,0);
#pragma unroll
              for(int r=0;r<S;r++) {
                float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):
                  *(float4*)(sm+RECV+((r-(r>rank))*OWN+k*128+tid)*16);
                sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
              }
              __nv_bfloat162 lo=__floats2bfloat162_rn(sum.x,sum.y),hi=__floats2bfloat162_rn(sum.z,sum.w);
              const int rr=(tid/32)*16+((tid%16)/8)*8,cc=8*j+tid%8;
              asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
                "r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
              asm volatile("bar.sync 1,128;":::"memory");
              if(tid<64) {
                const int token=8*j+tid/8,r8=(tid%8)*8;
                if(tok+token<m) *(uint4*)(out+(tok+token)*2304+row+r8)=*(uint4*)((__nv_bfloat16*)sm+token*72+r8);
              }
            }
          }
        }
      }
    } else {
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
  constexpr int bytes=ST*KT*(NR+TM)*128+ST*16+((PIPE&524288)?64:16)+(S>1 && RED!=3?(RED>=4?S-1:S)*OWN*16:0);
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
"""

def tt_v14_qkv_build_qkv(configs, profile=False):
    ns = sorted({c[0] for c in configs} | {c[2] for c in configs if c[5] & 8})
    source = tt_v14_qkv_QKVBIG_CUDA.replace('@@MMA@@', '\n'.join((tt_v14_qkv_qbig_mma(n) for n in ns)))
    source = source.replace('@@CALL@@', ' '.join((f'if constexpr(NR=={n})q_mma_{n}(a+h*(NR/2),dx,dw);' for n in ns)))
    source = source.replace('@@SWAP@@', ' '.join((f'if constexpr(TM=={n})q_mma_{n}(a,dw,dx);' for n in ns)))
    source = source.replace('@@CASES@@', '\n'.join((f"case {i}: return qb_launch_t<{','.join(map(str, c))},{str(profile).lower()}>(w,x,out,m,stream,query,stats);" for i, c in enumerate(configs))))
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    namespace = 'qb_' + digest
    begin = source.index('#define QD')
    args = 'int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats'
    source = source[:begin] + f'namespace {namespace} {{\n' + source[begin:] + f'\n}}\nint qb_launch({args}) {{return {namespace}::qb_launch(id,w,x,out,m,stream,query,stats);}}'
    cpp = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint qb_launch(int,int64_t,int64_t,int64_t,int,int64_t,int,int64_t);'
    return load_inline('qbig_' + hashlib.sha256(source.encode()).hexdigest()[:16], cpp, cuda_sources=source, functions=['qb_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'])

def tt_v14_qkv_qbig_pack(w, groups, kt=1):
    rows = (2304 + groups - 1) // groups
    if kt == 2:
        return w.view(groups, rows, 128, 64).permute(0, 2, 1, 3).contiguous().reshape(-1, 64)
    if 2304 % groups == 0:
        return w.contiguous()
    out = torch.zeros((groups, rows, 8192), dtype=torch.bfloat16, device=w.device)
    for g in range(groups):
        lo, hi = (g * 2304 // groups, (g + 1) * 2304 // groups)
        out[g, :hi - lo].copy_(w[lo:hi])
    return out.reshape(-1, 8192)

def tt_v14_qkv_prepare_qbig_candidates(weights, configs, profile=False):
    w = weights['qkv_gate']
    return {'ext': tt_v14_qkv_build_qkv(configs, profile), 'configs': list(configs), 'packed': {(g, kt): tt_v14_qkv_qbig_pack(w, g, kt) for g, kt in {(c[1], 2 if c[5] & 32 else 1) for c in configs}}, 'device': w.device}

def tt_v14_qkv_run_qbig_candidate(x, st, index, stats=None, query=0):
    out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
    cfg = st['configs'][index]
    rc = st['ext'].qb_launch(index, st['packed'][cfg[1], 2 if cfg[5] & 32 else 1].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, query, stats.data_ptr() if stats is not None else 0)
    if query:
        return rc
    if rc:
        raise RuntimeError(f'qkv launch {cfg} failed: {rc}')
    return out

tt_v14_qkv_EXPERIMENT_CONFIGS = [(64, 36, 128, 3, 8, 539, 5), (64, 36, 128, 3, 8, 6683, 5), (64, 36, 256, 3, 4, 219, 5)]

def tt_v14_qkv_run_qkvbig(x: torch.Tensor, layer: str, n: int, st: dict) -> torch.Tensor | None:
    if layer != 'qkv_gate' or n != 2304 or x.ndim != 2 or (x.shape[1] != 8192):
        return None
    index = st.get('routes', {}).get(x.shape[0])
    if index is None or not x.is_cuda or x.dtype != torch.bfloat16 or (not x.is_contiguous()):
        return None
    if x.device != st['device'] or x.data_ptr() % 16:
        return None
    return tt_v14_qkv_run_qbig_candidate(x, st, index)

import hashlib

rt__CUDA = r"""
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

"""

rt__CPP = '#include <stdint.h>\n#include <pybind11/pybind11.h>\nint routertail_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);\n'

def rt__pack(w, s=16, wk=8):
    import torch
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)

    def units(v):
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        return v.permute(0, 1, 3, 2, 4)
    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()

def rt_prepare_routertail_candidates(weights) -> dict:
    import torch
    from torch.utils.cpp_extension import load_inline
    load_inline = _pfc_symx_wrap(load_inline)   # bf16-C SYMB
    w = weights.get('router')
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or (not w.is_cuda):
        return {'enabled': False}
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        return {'enabled': False}
    name = 'routertail_' + hashlib.sha256(rt__CUDA.encode()).hexdigest()[:12]
    ext = load_inline(name, rt__CPP, cuda_sources=rt__CUDA, functions=['routertail_small'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)
    st = {'enabled': True, 'ext': ext, 'weight': w.contiguous(), 'packed': rt__pack(w)}
    for m in (8, 16, 17):
        x = torch.zeros((m, 8192), device=w.device, dtype=torch.bfloat16)
        rt_run_routertail_candidate(x, st)
    torch.cuda.synchronize(w.device)
    return st

def rt_run_routertail_candidate(x, st):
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

import torch

from torch.utils.cpp_extension import load_inline
load_inline = _pfc_symx_wrap(load_inline)   # bf16-C SYMB
'''
import types as _bfc_types_nfx
import hashlib as _bfc_hashlib_nfx
_nfx = _bfc_types_nfx.ModuleType("bfc_nfx_nathen")
_nfx.__file__ = "NathenFernandes_muse-bf16-proj_solution_submission.py"
exec(compile(_NFX_SRC.replace("@@TSQ@@", "'" * 3), _nfx.__file__, "exec"), _nfx.__dict__)
NFX_ROUTES = {('o', 128): 'olayer', ('o', 256): 'v10tune', ('qkv_gate', 128): 'qkvbig', ('router', 16): 'routertail'}   # (layer, scored m) -> NathenFernandes family (bfC-nf3)
_NFX_USED = ['olayer', 'qkvbig', 'routertail', 'v10tune']


def _nfx_qkvbig_prepare(weights):
    """bf16-C c25: NathenFernandes's tt_v14_qkv_prepare_qkvbig with only the config its ENABLED_ROUTES use (index 0), so prepare
    builds one kernel instead of three; checks and warm-up as in its source."""
    w = weights.get('qkv_gate')
    if w is None or w.shape != (2304, 8192) or w.dtype != torch.bfloat16 or (not w.is_cuda):
        return None
    if torch.cuda.get_device_capability(w.device) != (9, 0) or 'H200' not in torch.cuda.get_device_name(w.device):
        return None
    state = _nfx.tt_v14_qkv_prepare_qbig_candidates(weights, [_E2_QBIG_CFG])   # E2 Oct 30: packed-W config; warm-up in _e2_qbig_late
    state['routes'] = {128: 0}
    return state


_E2_QBIG_CFG = (64, 36, 128, 3, 8, 25115 | 524288 | 2097152, 5)   # E2 Oct 30: c28f's qkvbig config (539) + bit 8192 (W from the pack) / 16384 (round-robin) + 524288 / 2097152 (gen_e2qp5: exchange in rounds, lag 2)


def _e2_qbig_late(state):
    """E2 (Oct 30): qkvbig's W as a pre-swizzled pack, [128 k-chunks][36 row groups][64 rows][64] in round-robin chunk order (bit 16384)
    or [36][128][64][64] otherwise, with the 128B XOR swizzle the TMA box applied. Built after everything else in prepare(), then one
    warm-up launch. On any failure the pack is dropped and qkv m128 takes this file's other path."""
    st = state.get("nfx", {}).get("qkvbig")
    if not st:
        return
    try:
        w = st["packed"][(36, 1)]
        col = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(64, device=w.device)[:, None] & 7) * 8
        v = w.view(36, 64, 128, 64)
        v = v.permute(2, 0, 1, 3) if _E2_QBIG_CFG[5] & 16384 else v.permute(0, 2, 1, 3)
        st["e2pk"] = v.gather(-1, col.expand(v.shape[0], v.shape[1], 64, 64))
        _nfx.tt_v14_qkv_run_qbig_candidate(torch.zeros((128, 8192), device=w.device, dtype=torch.bfloat16), st, 0, stats=st["e2pk"])
        torch.cuda.synchronize(w.device)
    except Exception as e:   # noqa: BLE001
        st.pop("e2pk", None)
        print("E2 qkvbig pack off:", type(e).__name__, str(e)[:120], flush=True)


def _e2_qbig_run(x, layer, n, st):
    """E2 (Oct 30): NathenFernandes's tt_v14_qkv_run_qkvbig checks, then its launch with the W pack passed through the kernel's stamps
    argument (PROFILE off, so the kernel reads it only as the pack)."""
    pk = st.get("e2pk")
    if pk is None or layer != 'qkv_gate' or n != 2304 or x.ndim != 2 or x.shape[1] != 8192:
        return None
    index = st.get('routes', {}).get(x.shape[0])
    if index is None or not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return None
    if x.device != st['device'] or x.data_ptr() % 16:
        return None
    return _nfx.tt_v14_qkv_run_qbig_candidate(x, st, index, stats=pk)


def _nfx_olayer_prepare(weights):
    """bf16-C c25: NathenFernandes's prepare_olayer with only its m = 128 config (OLAYER_NEARBY_CONFIGS[128]) instead of all 27;
    checks and warm-up as in its source."""
    weight = weights.get('o')
    if weight is None or weight.shape != (8192, 1024) or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        return None
    if torch.cuda.get_device_capability(weight.device) != (9, 0):
        return None
    st = _nfx.prepare_olayer_candidates(weights, [(128, 64, 8, 3, 1, 1)])   # E2 gen_e2qp3: BK 64 x 8 stages (was its OLAYER_NEARBY_CONFIGS[128] = (128, 128, 4, 3, 1, 1)); bitwise equal
    _nfx.run_olayer_candidate(torch.zeros((128, 1024), dtype=torch.bfloat16, device=weight.device), st, 0)
    torch.cuda.synchronize(weight.device)
    return st


def _nfx_olayer_run(x, layer, n, st):
    """bf16-C c25: NathenFernandes's run_olayer checks, for m == 128 only."""
    if not st.get('enabled') or layer != 'o' or n != 8192:
        return None
    if x.ndim != 2 or tuple(x.shape) != (128, 1024) or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        return None
    if x.device != st['weight'].device or x.data_ptr() % 16:
        return None
    return _nfx.run_olayer_candidate(x, st, 0)




def _nfx_prepare(weights, state):
    """bf16-C c25: each routed family's own prepare on the board weights (BF16 / FP32 tensors as given); a family that raises keeps its rows
    on this file's paths."""
    w = {k: v.contiguous() for k, v in weights.items()}
    out = {}
    if 'olayer' in _NFX_USED:
        try:
            out['olayer'] = _nfx_olayer_prepare(w)
        except Exception as e:   # noqa: BLE001
            print('bf16-C c25: NFX family olayer off:', type(e).__name__, str(e)[:120], flush=True)
    if 'qkvbig' in _NFX_USED:
        try:
            out['qkvbig'] = _nfx_qkvbig_prepare(w)
        except Exception as e:   # noqa: BLE001
            print('bf16-C c25: NFX family qkvbig off:', type(e).__name__, str(e)[:120], flush=True)
    if 'routertail' in _NFX_USED:
        try:
            out['routertail'] = _nfx.rt_prepare_routertail_candidates(w)
        except Exception as e:   # noqa: BLE001
            print('bf16-C c25: NFX family routertail off:', type(e).__name__, str(e)[:120], flush=True)
    if 'v10tune' in _NFX_USED:
        try:
            out['v10tune'] = _nfx.prepare_v10_tune(w)
        except Exception as e:   # noqa: BLE001
            print('bf16-C c25: NFX family v10tune off:', type(e).__name__, str(e)[:120], flush=True)
    state["nfx"] = out


def _nfx_run(x, layer, m, n, state):
    fam = NFX_ROUTES.get((layer, m))
    st = state.get("nfx", {}).get(fam) if fam else None
    if st is None:
        return None
    if fam == 'olayer':
        return _nfx_olayer_run(x, layer, n, st)
    if fam == 'qkvbig':
        return _e2_qbig_run(x, layer, n, st)   # E2 Oct 30: packed W
    if fam == 'routertail':
        return _nfx.rt_run_routertail_candidate(x, st) if n == 256 else None
    if fam == 'v10tune':
        return _nfx.run_v10_tune(x, layer, n, st)
    return None


# ======================================================================================================================
# Component NFR (bf16-C c27 / c28, gen_c28.py). PUBLIC CODE: https://github.com/NathenFernandes/muse-bf16-proj, branch 'solution',
# submission.py (sha256 111630ff363e...), Copyright (c) 2026 Nathen Fernandes, MIT License (its text: _LICENSE_NATHEN above, carried since
# c22). Changes made by bf16-C (Concept, T-1209), Oct 29 2026:
#   1. a slice of its top-level statements (ops/clean-max/bf16-C/nfslice.py; 102 statements, original order) for the
#      families bundleqkv, decodediet, m16trace, smallm2, its packed source strings (40 in the file) replaced by their decompressed text, byte for byte;
#   2. PER-ROW exponent bases (was one window per matrix): each family's c12_bytes / c12_unpack take one 8-value window per weight row
#      (_bfc_nfr_bases); its table becomes a per-(16-row tile, row) word tensor (_bfc_nfr_words5 / _bfc_nfr_words_dd) whose pointer
#      rides in the kernel's (T0, T1) argument pair; its pack_format / stream carry that tensor ('rtab'); FMT 1 / decode 5 only;
#   3. in every gemv kernel: the per-lane load of its rows' words before the main loop (prb), passed to its decode in place of
#      (T0, T1); the bundle family's decode 5 adds T0 to a0 / a2 and T1 to a1 / a3; smallm2's table decode is replaced by that
#      decode 5 and its pack by decode 5's code layout, and m16trace's table decode likewise (its route's decode 0 -> 5); the
#      smallm2 / o1sm2 / m16trace extensions are renamed (bfc_c27_smallm2_v1, bfc_c28_smallm2_o1_v1, bfc_c28_mt_...);
#   4. _nfr_bundle_qkv_prepare / _run: its prepare_bundle / run_bundle qkv_gate m = 8 lines plus a one-hot sweep of every column and a
#      random check; a route whose pack is refused or falls back to the BF16 twin is dropped (that row keeps c25's path);
#   5. embedded as the string _NFR_SRC (three-single-quote strings stored as @@TSQ@@) and executed as the separate module _nfr;
#      called from prepare() and kernel_fn (NFR_ROUTES, exactly the scored m).
# ======================================================================================================================
_NFR_SRC = r'''# bf16-C SYMB (sym/gen_symb.py on 5f8118d28e67; prefill-C's SYMX mechanism): this load_inline links every extension with a version
# script exporting only PyInit_* (no cross-library binding or unification of same-named C++ symbols); objects unchanged, names + '_sv1'.
def _pfc_symx_wrap(fn):
    import os, tempfile
    m = os.path.join(tempfile.gettempdir(), "pfc_sym_v1.map")
    if not os.path.exists(m):
        part = "%s.%d" % (m, os.getpid())
        with open(part, "w") as f:
            f.write("{ global: PyInit_*; local: *; };" + chr(10))
        os.replace(part, m)

    def load_inline(*args, **kw):
        if len(args) > 6:   # extra_ldflags itself passed positionally: not handled
            raise TypeError("bf16-C SYMB: pass extra_ldflags by keyword")
        if args:
            args = (args[0] + "_sv1",) + tuple(args[1:])
        else:
            kw["name"] = kw["name"] + "_sv1"
        kw["extra_ldflags"] = list(kw.get("extra_ldflags") or []) + ["-Wl,--version-script=" + m]
        return fn(*args, **kw)
    return load_inline
import torch

def _bfc_nfr_rows(r, dev):
    """bf16-C c27: the weight row of every value of a unit tensor [r, *, 32 lanes, 32 values] in NathenFernandes's layout-0 A-fragment order
    (value = 8 q + 4 kh + 2 h8 + e, lane = 4 g + t): row = 16 tile + 8 h8 + g. Returns int64 [r, 1, 32, 32]."""
    tile = torch.arange(r, device=dev).view(r, 1, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 32, 1)
    val = torch.arange(32, device=dev).view(1, 1, 1, 32)
    return tile * 16 + ((val % 8) // 2 % 2) * 8 + lane // 4


def _bfc_nfr_bases(v):
    """bf16-C c27: per weight row the base b of the 8-value window [b, b + 7] of high-byte exponent bits (bits 8-14) that covers most of
    that row's weights (ties: the lowest b; b <= 120), and that base broadcast to every value of the units v [r, c, 32, 32]."""
    r = v.shape[0]
    eh = (v >> 8) & 127
    rows = _bfc_nfr_rows(r, v.device).expand_as(eh)
    nr = r * 16
    hist = torch.bincount((rows * 128 + eh).flatten(), minlength=nr * 128).view(nr, 128)
    cs = torch.nn.functional.pad(hist.cumsum(1), (1, 0))
    win = cs[:, 8:129] - cs[:, 0:121]
    base = win.argmax(1)
    return base, base[rows]


def _bfc_nfr_bv(base, r, c):
    """bf16-C c27: per-row bases broadcast to units [r, c, 32, 32]."""
    return base[_bfc_nfr_rows(r, base.device).expand(r, c, 32, 32)]


def _bfc_nfr_words5(base):
    """bf16-C c27: per (16-row tile, row g) the two words decode 5 adds to the A registers, rows g (a0, a2) and g + 8 (a1, a3), each with
    the row's base in the high byte of both BF16 halves. int32 [tiles * 8, 2] on base's device."""
    b = base.view(-1, 2, 8).to(torch.int64)
    w = (b << 8) | (b << 24)
    return torch.stack([w[:, 0], w[:, 1]], -1).reshape(-1, 2).to(torch.int32).contiguous()


def _bfc_nfr_words_dd(base):
    """bf16-C c27: per (16-row tile, row g) decodediet's byte-wise base word: bytes (b_g, b_g, b_{g+8}, b_{g+8}) for values 0-3 / 4-7
    of each k16 step (rows g, g, g + 8, g + 8); second word unused (0). int32 [tiles * 8, 2] on base's device."""
    b = base.view(-1, 2, 8).to(torch.int64)
    w = b[:, 0] | (b[:, 0] << 8) | (b[:, 1] << 16) | (b[:, 1] << 24)
    return torch.stack([w, torch.zeros_like(w)], -1).reshape(-1, 2).to(torch.int32).contiguous()

SM_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int sm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""

SM_ESC_CAP = 32

def _to_i32(v):
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)

def sm_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return gx, wr * wk, gx * s * wr * wk

def sm_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk["data"]
    R, C, B = data.shape
    geo = sm_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, SM_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk["esc"] is not None and pk["esc"][0].numel():
        er, ec, el, ev, x7, half = pk["esc"]
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > SM_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
            (ev[order] % 2).long() << 7) | x7[order].long()
        esc[g_s, rank] = _to_i32(entry)
    return {"wp": wp, "esc": esc, "t01": pk["t01"], "rtab": pk.get("rtab"), "u01": pk["u01"], "fmt": pk["fmt"],
            "max_esc": int((esc != -1).sum(1).max())}

tt_v10_sm2_SMALLM2_CUDA_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SMALLM2D __device__ __forceinline__

SMALLM2D int4 smallm2_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMALLM2D uint4 smallm2_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMALLM2D uint32_t smallm2_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SMALLM2D uint32_t smallm2_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SMALLM2D void smallm2_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
SMALLM2D void smallm2_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  // bf16-C c27: NathenFernandes's decode 5 (the bundle family's dec, DC2_DECODE 5) with per-row bases, rows g (a0, a2) add T0 and
  // rows g + 8 (a1, a3) add T1 (was: this family's per-matrix 8-entry table lookup)
  uint32_t hi;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
  a[0] = smallm2_prmt(L0, C, 0x5140u);
  a[1] = smallm2_prmt(L0, C, 0x7362u);
  a[2] = smallm2_prmt(L1, hi, 0x5140u);
  a[3] = smallm2_prmt(L1, hi, 0x7362u);
#pragma unroll
  for (int q = 0; q < 4; ++q) a[q] = (a[q] & 0x87ff87ffu) + ((q & 1) ? T1 : T0);
}

__device__ __noinline__ void smallm2_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
SMALLM2D void smallm2_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) smallm2_never(p);
}

SMALLM2D uint32_t smallm2_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMALLM2D uint32_t smallm2_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SMALLM2D uint32_t smallm2_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SMALLM2D void smallm2_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SMALLM2D void smallm2_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SMALLM2D void smallm2_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMALLM2D void smallm2_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMALLM2D void smallm2_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SMALLM2D void smallm2_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SMALLM2D bool smallm2_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

SMALLM2D uint64_t smallm2_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
SMALLM2D void smallm2_wait_bar(uint32_t bar) {
  if (smallm2_mbar_try(bar)) return;
  const uint64_t t0 = smallm2_gtime();
  while (!smallm2_mbar_try(bar))
    if (smallm2_gtime() - t0 > 20000000ull) __trap();
}

SMALLM2D void smallm2_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SMALLM2D float4 smallm2_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SMALLM2D void smallm2_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMALLM2D void smallm2_store(float* p, float v) { *p = v; }

template <int FMT> struct Smallm2Fmt;
template <> struct Smallm2Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Smallm2Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Smallm2Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Smallm2Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SMALLM2D void smallm2_decode(const int4 (&w)[Smallm2Fmt<FMT>::NL], uint32_t (&A)[Smallm2Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < Smallm2Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < Smallm2Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      smallm2_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      smallm2_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      smallm2_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      smallm2_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
SMALLM2D void smallm2_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
SMALLM2D void smallm2_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) smallm2_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) smallm2_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Smallm2Fmt<FMT>::NL, NA = Smallm2Fmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  static_assert(FMT != 3, "bf16-C c27: per-row bases are wired for FMT 1 only");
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
    // bf16-C c27: per-row exponent bases. For FMT 1 the (T0, T1) argument pair carries a pointer to one uint2 per (16-row tile, row g)
    // of this matrix, the base words of rows g and g + 8; each lane loads its rows' words once, here.
    uint2 prb[RT];
#pragma unroll
    for (int j = 0; j < RT; ++j) prb[j] = make_uint2(T0, T1);
    if constexpr (FMT == 1 && !RO) {
      const uint2* prb_p = reinterpret_cast<const uint2*>((uint64_t)T0 | ((uint64_t)T1 << 32));
#pragma unroll
      for (int j = 0; j < RT; ++j) prb[j] = __ldg(prb_p + (size_t)(rt0 + j) * 8 + (lane >> 2));
    }
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = smallm2_smem_u32(&s_bar);
    uint32_t rank = 0, my_e = 0xFFFFFFFFu;
    if constexpr (!(OPT & 1)) {
    if constexpr (PUSH) {
      rank = smallm2_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        smallm2_mbar_init(bar, 1);
        smallm2_mbar_expect(bar, parts * RT * TV * 128u);
        smallm2_fence_init();
      }
      smallm2_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = smallm2_lde(esc + (size_t)gw * 32 + lane);

    }

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = smallm2_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && !(OPT & 2)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = smallm2_ldx(xp);
          xv[slot][n][1] = smallm2_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    if constexpr (!(OPT & 4)) smallm2_order_point(m, outp);
    if constexpr (OPT & 1) {
    if constexpr (PUSH) {
      rank = smallm2_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        smallm2_mbar_init(bar, 1);
        smallm2_mbar_expect(bar, parts * RT * TV * 128u);
        smallm2_fence_init();
      }
      smallm2_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = smallm2_lde(esc + (size_t)gw * 32 + lane);

    }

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
          if constexpr (!(OPT & 4)) smallm2_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr (OPT & 2) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
              uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
              b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
              b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], prb[j].x, prb[j].y, U0, U1);   // bf16-C c27: per-row bases
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) smallm2_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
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
                  smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) smallm2_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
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
          smallm2_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) smallm2_store(out, 1.f);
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
                smallm2_store(out + (size_t)tok * N + row, r[j][n][c]);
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
            if (tok < m) smallm2_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          if constexpr (OPT & 8) { emit_full(idx, v); return; }
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) smallm2_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
              part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            smallm2_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            smallm2_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) smallm2_add4(v, *cl.map_shared_rank(csum + idx, q));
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
            smallm2_cl_wait();
            if (t < TV) {
              const uint32_t rbar = smallm2_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g);
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else smallm2_st_async4(smallm2_mapa(smallm2_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            smallm2_wait_bar(bar);
            smallm2_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + n * 4 + t) * 8 + g)] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            smallm2_cl_wait();
            const uint32_t rbar = smallm2_mapa(bar, 0);
            smallm2_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else smallm2_st_async4(smallm2_mapa(smallm2_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            smallm2_wait_bar(bar);
            smallm2_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int smallm2_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int smallm2_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = smallm2_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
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
  const int TV = (OPT & 8) ? 4 * MT : std::min(4 * MT, (m + 1) / 2);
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
    max_dyn = smallm2_smem_optin() - (int)fa.sharedSizeBytes;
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

int smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

template<int M, int NT, int ST>
__global__ void smallm2_router_scalar(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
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

int smallm2_router_launch(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=smallm2_router_scalar<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
"""

tt_v10_sm2_SMALLM2_CPP = '\nint smallm2_router_launch(long,long,long,int,long,int);\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'

tt_v10_sm2_SMALLM2_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

tt_v10_sm2_SMALLM2_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}

tt_v10_sm2_SMALLM2_ESC_CAP = 32

def tt_v10_sm2_smallm2_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ', '.join((str(v) for v in inst + (0,) * (15 - len(inst))))
        cases.append(f'    case {i}: return smallm2_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
    return tt_v10_sm2_SMALLM2_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))

def tt_v10_sm2_smallm2_build(instances, name='smallm2_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
    return load_inline(name, tt_v10_sm2_SMALLM2_CPP + extra_cpp, cuda_sources=tt_v10_sm2_smallm2_cuda_source(instances) + extra_cuda, functions=['smallm2_launch', 'smallm2_router_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def tt_v10_sm2_smallm2_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def tt_v10_sm2_smallm2_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def tt_v10_sm2_smallm2_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def tt_v10_sm2_smallm2_bf16_bytes(v):
    r, c = v.shape[:2]
    words = tt_v10_sm2_smallm2_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def tt_v10_sm2_smallm2_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    base, bv = _bfc_nfr_bases(v)   # bf16-C c27: one 8-value window per weight row (was: one per matrix)
    d = eh - bv
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()   # bf16-C c27: decode 5's byte-wise code layout
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = tt_v10_sm2_smallm2_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ bv[er, ec, el, ev]
    return (data, base, (er, ec, el, ev, xor7))

def tt_v10_sm2_smallm2_c12_unpack(data, base, esc):
    """Inverse of smallm2_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()   # bf16-C c27: decode 5's byte-wise code layout
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | _bfc_nfr_bv(base, r, c) + d << 8).to(torch.int32) | lo   # bf16-C c27: per-row bases
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def tt_v10_sm2_smallm2_table(base):
    return _bfc_nfr_words5(base)   # bf16-C c27: decode 5's per-row words (was: one 8-entry table)

def tt_v10_sm2_smallm2_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [tt_v10_sm2_smallm2_units(hi), tt_v10_sm2_smallm2_units(lo)]
    else:
        mats = [tt_v10_sm2_smallm2_units(w)]
    if fmt in (0, 2):
        data = torch.cat([tt_v10_sm2_smallm2_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    assert fmt == 1, 'bf16-C c27: per-row bases cover FMT 1 only'
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = tt_v10_sm2_smallm2_c12_bytes(v)
        if not torch.equal(tt_v10_sm2_smallm2_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(tt_v10_sm2_smallm2_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0].data_ptr(), 'rtab': tabs[0], 'u01': 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def tt_v10_sm2_smallm2_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def tt_v10_sm2_smallm2_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    R, C, B = data.shape
    geo = tt_v10_sm2_smallm2_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, tt_v10_sm2_SMALLM2_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > tt_v10_sm2_SMALLM2_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = tt_v10_sm2_smallm2_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'rtab': pk.get('rtab'), 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def tt_v10_sm2_smallm2_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    if sp['fmt'] == 4:
        return ext.smallm2_router_launch(sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, query)
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.smallm2_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)

def tt_v10_sm2_smallm2_rows(layer, m, n_full):
    return 1024 if layer == 'unpooler' and m <= 8 else n_full

def tt_v10_sm2_smallm2_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def tt_v10_sm2_smallm2_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if tt_v10_sm2_smallm2_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def tt_v10_sm2_smallm2_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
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
        if tt_v10_sm2_smallm2_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True

def tt_v10_sm2_smallm2_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def tt_v10_sm2_smallm2_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = tt_v10_sm2_smallm2_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = tt_v10_sm2_smallm2_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = tt_v10_sm2_smallm2_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = tt_v10_sm2_smallm2_verify_onehot(ext, inst_id[inst], sp, tt_v10_sm2_smallm2_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and tt_v10_sm2_smallm2_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)

tt_v10_sm2_SMALLM2_ROUTES = {('o', 1): ((1, 1, 1, 2, 0, 0, 1024, 0, 8192, 1024, 4, 8, 2, 1, 7), (4, 8, 2, 1)), ('pooler', 8): ((1, 1, 1, 1, 0, 0, 1024, 0, 4096, 8192, 2, 16, 8, 1, 6), (2, 16, 8, 1))}

def tt_v10_sm2_prepare_smallm2(weights) -> dict:
    st = {'plans': {}}
    entries = []
    for (layer, m), (inst, cfg) in tt_v10_sm2_SMALLM2_ROUTES.items():
        w = weights.get(layer)
        if w is None or w.dtype != torch.bfloat16 or (not w.is_cuda):
            continue
        if tuple(w.shape) != (inst[8], inst[9]) or torch.cuda.get_device_capability(w.device) != (9, 0):
            continue
        entries.append(((layer, 'm', m), inst, cfg))
    if not entries:
        return st
    instances = list(dict.fromkeys((v for _, inst, _ in entries for v in (inst, tt_v10_sm2_smallm2_bf16_twin(inst)))))
    ext = tt_v10_sm2_smallm2_build(instances, 'bfc_c27_smallm2_v1')
    st['ext'] = ext
    ids = {inst: i for i, inst in enumerate(instances)}
    packs, streams = ({}, {})
    for key, inst, cfg in entries:
        layer = key[0]
        w = weights[layer]
        plan = tt_v10_sm2_smallm2_plan(ext, ids, packs, streams, w, layer, key, inst, cfg)
        if plan is None:
            plan = tt_v10_sm2_smallm2_plan(ext, ids, packs, streams, w, layer, key, tt_v10_sm2_smallm2_bf16_twin(inst), cfg)
        if plan is not None:
            st['plans'][layer, key[2]] = plan
    return st

def tt_v10_sm2_run_smallm2(x, layer, n, st) -> torch.Tensor | None:
    if x.ndim != 2 or not x.is_cuda or x.dtype != torch.bfloat16 or (not x.is_contiguous()):
        return None
    plan = st['plans'].get((layer, x.shape[0]))
    if plan is None or n != plan['rows'] or x.shape[1] != tt_v10_sm2_SMALLM2_LAYER_K[layer]:
        return None
    if x.device != plan['wp'].device or x.data_ptr() % 16:
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = tt_v10_sm2_smallm2_launch_raw(st['ext'], plan['inst_id'], plan, x, out, n, plan['cfg'])
    return out if rc == 0 else None

tt_v10_sm2_SMALLM2_ROUTES = {key: value for key, value in tt_v10_sm2_SMALLM2_ROUTES.items() if key == ('pooler', 8)}

tt_v10_m32x_M32X_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

def tt_v10_m32x_m32x_units(w, layout=0):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    if layout == 9:
        v = bits.view(n // 16, 2, 8, k // 64, 2, 4, 2, 2, 2).permute(0, 3, 2, 5, 4, 6, 7, 1, 8)
    elif layout == 5:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def tt_v10_m32x_m32x_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def tt_v10_m32x_m32x_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def tt_v10_m32x_m32x_bf16_bytes(v):
    r, c = v.shape[:2]
    words = tt_v10_m32x_m32x_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def tt_v10_m32x_m32x_c12_bytes(v, decode=0):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    base, bv = _bfc_nfr_bases(v)   # bf16-C c27: one 8-value window per weight row (was: one per matrix)
    d = eh - bv
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else tt_v10_m32x_M32X_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = tt_v10_m32x_m32x_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ bv[er, ec, el, ev]
    return (data, base, (er, ec, el, ev, xor7))

def tt_v10_m32x_m32x_c12_unpack(data, base, esc, decode=0):
    """Inverse of m32x_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else tt_v10_m32x_M32X_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | _bfc_nfr_bv(base, r, c) + d << 8).to(torch.int32) | lo   # bf16-C c27: per-row bases
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def tt_v10_m32x_m32x_table(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def tt_v10_m32x_m32x_pack_format(w, fmt, layout=0, decode=2):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [tt_v10_m32x_m32x_units(hi), tt_v10_m32x_m32x_units(lo)]
    else:
        mats = [tt_v10_m32x_m32x_units(w, layout)]
    if fmt in (0, 2):
        data = torch.cat([tt_v10_m32x_m32x_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    assert fmt == 1, 'bf16-C c27: per-row bases cover FMT 1 only'
    assert decode == 5, 'bf16-C c27: per-row bases are wired for decode 5 only'
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = tt_v10_m32x_m32x_c12_bytes(v, decode)
        if not torch.equal(tt_v10_m32x_m32x_c12_unpack(data, base, esc, decode), v):
            return None
        if decode in (1, 2, 4) and (not 1 <= base <= 119):
            return None
        parts.append(data)
        if decode in (1, 2, 4):
            scale = 127 + 2 * (base - 64) << 7
            tabs.append(scale | scale << 16)
        elif decode in (3, 5):
            tabs.append(_bfc_nfr_words5(base))   # bf16-C c27: per-row words
        else:
            tabs.append(tt_v10_m32x_m32x_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0].data_ptr(), 'rtab': tabs[0], 'u01': 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

dd_decodediet_CPS32_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}

dd_decodediet_CPS32_TABLE_MT = {('qkv_gate', 4): ((1, 4, 1, 1, 4, 0, 256, 0, 2304, 8192, 1, 4, 8, 4, 7, 1), (1, 4, 8, 4)), ('o', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 1024, 1, 4, 4, 1, 8, 1), (1, 4, 4, 1)), ('pooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 7, 1), (1, 8, 16, 1)), ('unpooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 4096, 1, 4, 16, 1, 8, 1), (1, 4, 16, 1)), ('o', 2): ((1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), (2, 4, 4, 1))}

def dd_decodediet_dd_cap2_b_cps32_mt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0

dd_decodediet_CPSSM_CUDA_TEMPLATE = r"""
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
  const uint64_t t0 = dd_cap2_b_cpssm_gtime();
  while (!dd_cap2_b_cpssm_mbar_try(bar))
    if (dd_cap2_b_cpssm_gtime() - t0 > 20000000ull) __trap();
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
  static_assert(FMT != 3, "bf16-C c27: per-row bases are wired for FMT 1 only");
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
    // bf16-C c27: per-row exponent bases. For FMT 1 the (T0, T1) argument pair carries a pointer to one uint2 per (16-row tile, row g)
    // of this matrix, the base words of rows g and g + 8; each lane loads its rows' words once, here.
    uint2 prb[RT];
#pragma unroll
    for (int j = 0; j < RT; ++j) prb[j] = make_uint2(T0, T1);
    if constexpr (FMT == 1 && !RO) {
      const uint2* prb_p = reinterpret_cast<const uint2*>((uint64_t)T0 | ((uint64_t)T1 << 32));
#pragma unroll
      for (int j = 0; j < RT; ++j) prb[j] = __ldg(prb_p + (size_t)(rt0 + j) * 8 + (lane >> 2));
    }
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
          for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], prb[j].x, prb[j].y, U0, U1);   // bf16-C c27: per-row bases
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
"""

dd_decodediet_CPSSM_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'

dd_decodediet_CPSSM_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}

dd_decodediet_CPSSM_ESC_CAP = 32

def dd_decodediet_dd_cap2_b_cpssm_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v):
    r, c = v.shape[:2]
    words = dd_decodediet_cpstage___to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    base, bv = _bfc_nfr_bases(v)   # bf16-C c27: one 8-value window per weight row (was: one per matrix)
    d = eh - bv
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = dd_decodediet_cpstage___to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ bv[er, ec, el, ev]
    return (data, base, (er, ec, el, ev, xor7))

def dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc):
    """Inverse of dd_cap2_b_cpssm_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | _bfc_nfr_bv(base, r, c) + d << 8).to(torch.int32) | lo   # bf16-C c27: per-row bases
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def dd_decodediet_dd_cap2_b_cpssm_table(base):
    return _bfc_nfr_words_dd(base)   # bf16-C c27: per-row words (was: one base byte replicated)

def dd_decodediet_dd_cap2_b_cpssm_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [dd_decodediet_dd_cap2_b_cpssm_units(hi), dd_decodediet_dd_cap2_b_cpssm_units(lo)]
    else:
        mats = [dd_decodediet_dd_cap2_b_cpssm_units(w)]
    if fmt in (0, 2):
        data = torch.cat([dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    assert fmt == 1, 'bf16-C c27: per-row bases cover FMT 1 only'
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v)
        if not torch.equal(dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(dd_decodediet_dd_cap2_b_cpssm_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0].data_ptr(), 'rtab': tabs[0], 'u01': 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def dd_decodediet_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def dd_decodediet_dd_cap2_b_cpssm_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    R, C, B = data.shape
    geo = dd_decodediet_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, dd_decodediet_CPSSM_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > dd_decodediet_CPSSM_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = dd_decodediet_cpstage___to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'rtab': pk.get('rtab'), 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.dd_cap2_b_cpssm_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)

dd_decodediet_CPSSM_TABLE_M = {('router', 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8))}

dd_decodediet_CPSSM_TABLE_MT = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)), ('qkv_gate', 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)), ('o', 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('o', 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('unpooler', 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)), ('router', 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8))}

dd_decodediet_CPSSM_TABLE_MT['pooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))

dd_decodediet_CPSSM_TABLE_MT['pooler', 4] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))

dd_decodediet_CPSSM_TABLE_MT['qkv_gate', 2] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))

dd_decodediet_CPSSM_TABLE_MT['unpooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))

def dd_decodediet_dd_cap2_b_cpssm_rows(layer, m, n_full):
    return 1024 if layer == 'unpooler' and m <= 8 else n_full

def dd_decodediet_dd_cap2_b_cpssm_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def dd_decodediet_dd_cap2_b_cpssm_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def dd_decodediet_dd_cap2_b_cpssm_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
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
        if dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True

def dd_decodediet_dd_cap2_b_cpssm_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def dd_decodediet_dd_cap2_b_cpssm_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = dd_decodediet_dd_cap2_b_cpssm_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = dd_decodediet_dd_cap2_b_cpssm_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = dd_decodediet_dd_cap2_b_cpssm_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = dd_decodediet_dd_cap2_b_cpssm_verify_onehot(ext, inst_id[inst], sp, dd_decodediet_dd_cap2_b_cpssm_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and dd_decodediet_dd_cap2_b_cpssm_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)

def dd_decodediet_cpstage___to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def dd_decodediet_cpstage___to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

dd_decodediet_CPS_LAYERS = ('qkv_gate', 'pooler', 'unpooler')

def dd_decodediet_cps_build(family, instances, depth):
    is32 = False
    prefix = 'dd_cap2_b_cpssm_'
    template = dd_decodediet_CPSSM_CUDA_TEMPLATE
    cpp = dd_decodediet_CPSSM_CPP
    cases = []
    for i, inst in enumerate(instances):
        full = inst if len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, depth)))
        cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    source = template.replace('@@CASES@@', '\n'.join(cases))
    name = 'cps_' + family + '_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name, cpp, cuda_sources=source, functions=[prefix + 'launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def dd_decodediet_prepare_cps(weights, depth=None, layers=dd_decodediet_CPS_LAYERS, buckets=(2, 4), include_policy=False):
    if depth is None:
        st = {'plans': {}, 'depth': 'selected', 'policy': 0}
        selected_layers = tuple((layer for layer in layers if layer in ('pooler', 'unpooler')))
        for bucket, selected_depth in ((2, 2), (4, 1)):
            if bucket in buckets and selected_layers:
                part = dd_decodediet_prepare_cps(weights, selected_depth, selected_layers, (bucket,))
                st['plans'].update(part['plans'])
        return st
    if depth not in (0, 1, 2, 3):
        raise ValueError('ring depth must be 0, 1, 2 or 3')
    st = {'plans': {}, 'depth': depth, 'policy': 0}
    for family in ('sm',):
        table = dd_decodediet_CPSSM_TABLE_MT
        entries = []
        for (layer, bucket), (inst, cfg) in table.items():
            is_policy = include_policy and family == 'sm' and (layer in dd_decodediet_CPS_LAYERS) and (bucket == 1) and (inst[4] in (2, 3))
            if layer not in weights or (not is_policy and (layer not in layers or bucket not in buckets)):
                continue
            if not is_policy and family == 'sm' and ((layer, bucket) in dd_decodediet_CPS32_TABLE_MT):
                continue
            if len(inst) == 7:
                rows = 1024 if layer == 'unpooler' and bucket == 1 else weights[layer].shape[0]
                inst = inst + (0, rows, dd_decodediet_CPSSM_LAYER_K[layer], *cfg)
            entries.append(((layer, 'mt', bucket), (inst, cfg)))
        if include_policy and family == 'sm':
            for (layer, m), (inst, cfg) in dd_decodediet_CPSSM_TABLE_M.items():
                if layer not in dd_decodediet_CPS_LAYERS or layer not in weights or inst[4] not in (2, 3):
                    continue
                rows = 1024 if layer == 'unpooler' and m <= 8 else weights[layer].shape[0]
                if len(inst) == 7:
                    inst = inst + (m, rows, dd_decodediet_CPSSM_LAYER_K[layer], *cfg)
                entries.append(((layer, 'm', m), (inst, cfg)))
        if not entries:
            continue
        twin = dd_decodediet_dd_cap2_b_cpssm_bf16_twin
        instances = list(dict.fromkeys((inst for _, (inst, _) in entries for inst in (inst, twin(inst)) if inst is not None)))
        ext = dd_decodediet_cps_build(family, instances, depth)
        ids = {inst: i for i, inst in enumerate(instances)}
        plan_fn = dd_decodediet_dd_cap2_b_cpssm_plan
        packs, streams = ({}, {})
        for key, (inst, cfg) in entries:
            sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, inst, cfg)
            chosen = inst
            if sp is None and twin(inst) is not None:
                chosen = twin(inst)
                sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, chosen, cfg)
            if sp is not None:
                st['plans'][key] = dict(sp, ext=ext, family=family, inst=chosen, depth=depth)
    return st

def dd_decodediet_cps_launch(sp, x, out, n, policy=0, query=0):
    fn = dd_decodediet_dd_cap2_b_cpssm_launch_raw
    return fn(sp['ext'], sp['inst_id'], sp, x, out, n, sp['cfg'], query + policy * 100)

def dd_decodediet_run_cps(x, layer, n, st):
    if x.ndim != 2 or not 1 <= x.shape[0] <= 32:
        return None
    m = x.shape[0]
    sp = st['plans'].get((layer, 'm', m)) or st['plans'].get((layer, 'mt', dd_decodediet_dd_cap2_b_cps32_mt(m)))
    if sp is None or n != sp['rows'] or x.dtype != torch.bfloat16 or (x.shape[1] != dd_decodediet_CPS32_LAYER_K[layer]) or (not x.is_cuda):
        return None
    if not x.is_contiguous() or x.data_ptr() % 16 or x.device != sp['wp'].device:
        return None
    out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
    rc = dd_decodediet_cps_launch(sp, x, out, n, st.get('policy', 0))
    if rc:
        raise RuntimeError(f'cpstage launch failed: {rc}')
    return out

def dd_prepare_decodediet(weights) -> dict:
    routes = dd_DECODEDIET_ROUTES
    state = {'routes': frozenset(routes)}
    if not routes:
        return state
    if any((m == 16 and layer in ('pooler', 'unpooler') for layer, m in routes)):
        layers = tuple((layer for layer, m in routes if m == 16 and layer in ('pooler', 'unpooler')))
        state['cps'] = dd_decodediet_prepare_cps(weights, layers=layers, buckets=(2,))
    return state

def dd_run_decodediet(x, layer, n, state) -> torch.Tensor | None:
    m = x.shape[0] if x.ndim == 2 else 0
    if (layer, m) not in state.get('routes', ()):
        return None
    return dd_decodediet_run_cps(x, layer, n, state['cps'])

import hashlib

import torch

from torch.utils.cpp_extension import load_inline
load_inline = _pfc_symx_wrap(load_inline)   # bf16-C SYMB

mt_W0_DC2_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

mt_W0_DC2_ESC_CAP = 32

def mt_wp0_units(w, layout=0):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    if layout == 9:
        v = bits.view(n // 16, 2, 8, k // 64, 2, 4, 2, 2, 2).permute(0, 3, 2, 5, 4, 6, 7, 1, 8)
    elif layout == 5:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def mt_wp0_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def mt_wp0_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def mt_wp0_bf16_bytes(v):
    r, c = v.shape[:2]
    words = mt_wp0_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def mt_wp0_c12_bytes(v, decode=0):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    base, bv = _bfc_nfr_bases(v)   # bf16-C c27: one 8-value window per weight row (was: one per matrix)
    d = eh - bv
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else mt_W0_DC2_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = mt_wp0_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ bv[er, ec, el, ev]
    return (data, base, (er, ec, el, ev, xor7))

def mt_wp0_c12_unpack(data, base, esc, decode=0):
    """Inverse of wp0_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else mt_W0_DC2_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | _bfc_nfr_bv(base, r, c) + d << 8).to(torch.int32) | lo   # bf16-C c27: per-row bases
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def mt_wp0_table(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def mt_wp0_pack_format(w, fmt, layout=0, decode=2):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [mt_wp0_units(hi), mt_wp0_units(lo)]
    else:
        mats = [mt_wp0_units(w, layout)]
    if fmt in (0, 2):
        data = torch.cat([mt_wp0_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    assert fmt == 1, 'bf16-C c27: per-row bases cover FMT 1 only'
    assert decode == 5, 'bf16-C c27: per-row bases are wired for decode 5 only'
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = mt_wp0_c12_bytes(v, decode)
        if not torch.equal(mt_wp0_c12_unpack(data, base, esc, decode), v):
            return None
        if decode in (1, 2, 4) and (not 1 <= base <= 119):
            return None
        parts.append(data)
        if decode in (1, 2, 4):
            scale = 127 + 2 * (base - 64) << 7
            tabs.append(scale | scale << 16)
        elif decode in (3, 5):
            tabs.append(_bfc_nfr_words5(base))   # bf16-C c27: per-row words
        else:
            tabs.append(mt_wp0_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0].data_ptr(), 'rtab': tabs[0], 'u01': 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def mt_wp0_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def mt_wp0_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    R, C, B = data.shape
    geo = mt_wp0_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, mt_W0_DC2_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > mt_W0_DC2_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = mt_wp0_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'rtab': pk.get('rtab'), 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

mt_M16TRACE_ROUTES = {'o': {'cfg': (2, 4, 4, 1), 'inst': (1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), 'decode': 5, 'rows': 8192, 'k': 1024, 'variant': 'next_early'}}

mt_M16TRACE_SOURCES = {'o': ('\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint m16trace_59fcb5b72994_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n', r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define M32D __device__ __forceinline__

M32D int4 m16trace_59fcb5b72994_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

M32D uint4 m16trace_59fcb5b72994_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

M32D uint32_t m16trace_59fcb5b72994_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

M32D uint32_t m16trace_59fcb5b72994_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

M32D void m16trace_59fcb5b72994_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
M32D void m16trace_59fcb5b72994_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  // bf16-C c27: NathenFernandes's decode 5 (the bundle family's dec, DC2_DECODE 5) with per-row bases, rows g (a0, a2) add T0 and
  // rows g + 8 (a1, a3) add T1 (was: this family's per-matrix 8-entry table lookup)
  uint32_t hi;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
  a[0] = m16trace_59fcb5b72994_prmt(L0, C, 0x5140u);
  a[1] = m16trace_59fcb5b72994_prmt(L0, C, 0x7362u);
  a[2] = m16trace_59fcb5b72994_prmt(L1, hi, 0x5140u);
  a[3] = m16trace_59fcb5b72994_prmt(L1, hi, 0x7362u);
#pragma unroll
  for (int q = 0; q < 4; ++q) a[q] = (a[q] & 0x87ff87ffu) + ((q & 1) ? T1 : T0);
}

__device__ __noinline__ void m16trace_59fcb5b72994_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
M32D void m16trace_59fcb5b72994_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) m16trace_59fcb5b72994_never(p);
}

M32D uint32_t m16trace_59fcb5b72994_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

M32D uint32_t m16trace_59fcb5b72994_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

M32D uint32_t m16trace_59fcb5b72994_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

M32D void m16trace_59fcb5b72994_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

M32D void m16trace_59fcb5b72994_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

M32D void m16trace_59fcb5b72994_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
M32D void m16trace_59fcb5b72994_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
M32D void m16trace_59fcb5b72994_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

M32D void m16trace_59fcb5b72994_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

M32D bool m16trace_59fcb5b72994_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

M32D uint64_t m16trace_59fcb5b72994_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
M32D void m16trace_59fcb5b72994_wait_bar(uint32_t bar) {
  if (m16trace_59fcb5b72994_mbar_try(bar)) return;
  const uint64_t t0 = m16trace_59fcb5b72994_gtime();
  while (!m16trace_59fcb5b72994_mbar_try(bar))
    if (m16trace_59fcb5b72994_gtime() - t0 > 20000000ull) __trap();
}

M32D void m16trace_59fcb5b72994_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

M32D float4 m16trace_59fcb5b72994_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

M32D void m16trace_59fcb5b72994_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
M32D void m16trace_59fcb5b72994_store(float* p, float v) { *p = v; }

template <int FMT> struct M32Fmt;
template <> struct M32Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct M32Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
M32D void m16trace_59fcb5b72994_decode(const int4 (&w)[M32Fmt<FMT>::NL], uint32_t (&A)[M32Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < M32Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < M32Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      m16trace_59fcb5b72994_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      m16trace_59fcb5b72994_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      m16trace_59fcb5b72994_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      m16trace_59fcb5b72994_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
M32D void m16trace_59fcb5b72994_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
M32D void m16trace_59fcb5b72994_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) m16trace_59fcb5b72994_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>
__global__ void __launch_bounds__(NTMAX) m16trace_59fcb5b72994_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = M32Fmt<FMT>::NL, NA = M32Fmt<FMT>::NA, MTT = MT * TG;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  static_assert(FMT != 3, "bf16-C c27: per-row bases are wired for FMT 1 only");
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 4) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int xbytes = (XM == 2 || XM == 3 || XM == 5) ? MTT * 8 * (K / (CS ? CS : gridDim.y) + 8) * 2 : 0;
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem);
  const int wbytes = XM == 4 ? CWR * CWK * RT * NA * 2048 : 0;
  int4* sw = reinterpret_cast<int4*>(smem + xbytes);
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, pw = tid >> 5, warp = pw / TG, tg = pw % TG, lane = tid & 31;
    const int nt = CWR ? CWR * CWK * TG * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    // bf16-C c27: per-row exponent bases. For FMT 1 the (T0, T1) argument pair carries a pointer to one uint2 per (16-row tile, row g)
    // of this matrix, the base words of rows g and g + 8; each lane loads its rows' words once, here.
    uint2 prb[RT];
#pragma unroll
    for (int j = 0; j < RT; ++j) prb[j] = make_uint2(T0, T1);
    if constexpr (FMT == 1 && !RO) {
      const uint2* prb_p = reinterpret_cast<const uint2*>((uint64_t)T0 | ((uint64_t)T1 << 32));
#pragma unroll
      for (int j = 0; j < RT; ++j) prb[j] = __ldg(prb_p + (size_t)(rt0 + j) * 8 + (lane >> 2));
    }
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MTT, (m + 1) >> 1);
    const uint32_t bar = m16trace_59fcb5b72994_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = m16trace_59fcb5b72994_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        m16trace_59fcb5b72994_mbar_init(bar, 1);
        m16trace_59fcb5b72994_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
        m16trace_59fcb5b72994_fence_init();
      }
      m16trace_59fcb5b72994_cl_arrive();
    }

    if constexpr (XM == 2 || XM == 3 || XM == 5) {
      const int ks = K / S;
      for (int v = tid; v < MTT * 8 * ks / 8; v += nt) {
        const int t = v / (ks / 8), c = v % (ks / 8);
        const void* src = x + (size_t)min(t, m - 1) * K + blockIdx.y * ks + c * 8;
        void* dst = sx + t * (ks + 8) + c * 8;
        if constexpr (XM == 3 || XM == 5) {
          const uint32_t sa = m16trace_59fcb5b72994_smem_u32(dst);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");
        } else *reinterpret_cast<uint4*>(dst) = m16trace_59fcb5b72994_ldx(src);
      }
      if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
      else __syncthreads();
    }
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = m16trace_59fcb5b72994_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if (XM != 4 || tg == 0) w[slot][j][l] = m16trace_59fcb5b72994_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && (XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = m16trace_59fcb5b72994_ldx(xp);
          xv[slot][n][1] = m16trace_59fcb5b72994_ldx(xp + (XM >= 9 ? 32 : 8));
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    m16trace_59fcb5b72994_order_point(m, outp);
    if constexpr (XM == 3 || XM == 5) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    }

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
          m16trace_59fcb5b72994_order_point(m, outp);
        } else {
          int4 current[RT][NL];
#pragma unroll
          for(int j=0;j<RT;++j)
#pragma unroll
            for(int z=0;z<NL;++z)current[j][z]=w[s][j][z];
          if(si+ST<KU)load(s,si+ST);
          uint32_t b[MT][8];
          if constexpr (XM == 7 || XM == 8 || XM == 11) {
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;
              const uint4 z0=m16trace_59fcb5b72994_ldx(xp), z1=m16trace_59fcb5b72994_ldx(xp+(XM >= 9 ? 32 : 8));
              b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;
              b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;
            }
            m16trace_59fcb5b72994_order_point(m, outp);
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) if (XM != 4 || tg == 0) m16trace_59fcb5b72994_decode<FMT>(current[j], A[j], prb[j].x, prb[j].y, U0, U1);   // bf16-C c27: per-row bases
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr ((XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }

          m16trace_59fcb5b72994_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) m16trace_59fcb5b72994_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
          if constexpr (XM == 4) {
            if (tg == 0) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q)
                  sw[((warp * RT + j) * NA * 4 + q) * 32 + lane] =
                    make_int4(A[j][q*4], A[j][q*4+1], A[j][q*4+2], A[j][q*4+3]);
            }
            __syncthreads();
            if (tg != 0) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q) {
                  const int4 v = sw[((warp * RT + j) * NA * 4 + q) * 32 + lane];
                  A[j][q*4]=v.x; A[j][q*4+1]=v.y; A[j][q*4+2]=v.z; A[j][q*4+3]=v.w;
                }
            }
          }
          if constexpr (XM == 6 || XM == 8 || XM == 10) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int n = 0; n < MT; ++n)
#pragma unroll
                for (int j = 0; j < RT; ++j)
                  m16trace_59fcb5b72994_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
          } else if constexpr (XM == 5) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
              for (int np = 0; np < (MT + 1) / 2; ++np) {
                const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);
                const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;
                const uint32_t addr = m16trace_59fcb5b72994_smem_u32(sx + tok * (K / S + 8) + col);
                uint32_t b0,b1,b2,b3;
                if constexpr (MT == 1)
                  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                else
                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                  m16trace_59fcb5b72994_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
                  if constexpr (MT > 1) m16trace_59fcb5b72994_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
                }
              }
            }
          } else {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              uint32_t bx[8];
              if constexpr (XM >= 1 && XM <= 4 && !NOX) {
                const int tok = min((tg * MT + n) * 8 + (lane >> 2), m - 1);
                const __nv_bfloat16* xp;
                if constexpr (XM == 2 || XM == 3 || XM == 5)
                  xp = sx + (size_t)tok * (K / S + 8) + (wk * KU + si) * 64 + (lane & 3) * 16;
                else xp = x0 + (size_t)tok * K + si * 64;
                uint4 z0, z1;
                if constexpr (XM == 2 || XM == 3 || XM == 5) {
                  z0 = *reinterpret_cast<const uint4*>(xp);
                  z1 = *reinterpret_cast<const uint4*>(xp + 8);
                } else {
                  z0 = m16trace_59fcb5b72994_ldx(xp); z1 = m16trace_59fcb5b72994_ldx(xp + (XM >= 9 ? 32 : 8));
                }
                bx[0]=z0.x; bx[1]=z0.y; bx[2]=z0.z; bx[3]=z0.w;
                bx[4]=z1.x; bx[5]=z1.y; bx[6]=z1.z; bx[7]=z1.w;
              }
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]) ^ ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]);
                } else {
                  m16trace_59fcb5b72994_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                  if constexpr (HILO) m16trace_59fcb5b72994_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                }
              }
            }
          }
          if constexpr (XM == 4) __syncthreads();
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
          m16trace_59fcb5b72994_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) m16trace_59fcb5b72994_store(out, 1.f);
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
              const int tok = (tg * MT + n) * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          const int NI = WR * RT * MTT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[(((size_t)warp * RT + j) * MTT + tg * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            m16trace_59fcb5b72994_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MTT * 32;
            m16trace_59fcb5b72994_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) m16trace_59fcb5b72994_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = RED == 4 ? WR * RT * MTT * 32 : WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2 || RED == 4) {
            m16trace_59fcb5b72994_cl_wait();
            if (RED == 4 || t < TV) {
              const uint32_t rbar = m16trace_59fcb5b72994_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = (tg * MT + n) * 4 + t;
                  if (RED == 4 || tn < TV) {
                    const int idx = RED == 4 ? ((wr * RT + j) * MTT + tg * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else m16trace_59fcb5b72994_st_async4(m16trace_59fcb5b72994_mapa(m16trace_59fcb5b72994_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            m16trace_59fcb5b72994_wait_bar(bar);
            if constexpr (RED == 4) m16trace_59fcb5b72994_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
            else m16trace_59fcb5b72994_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (RED == 4 || t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if ((tg * MT + n) * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + (tg * MT + n) * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            m16trace_59fcb5b72994_cl_wait();
            const uint32_t rbar = m16trace_59fcb5b72994_mapa(bar, 0);
            m16trace_59fcb5b72994_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else m16trace_59fcb5b72994_st_async4(m16trace_59fcb5b72994_mapa(m16trace_59fcb5b72994_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            m16trace_59fcb5b72994_wait_bar(bar);
            m16trace_59fcb5b72994_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int m16trace_59fcb5b72994_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>
static int m16trace_59fcb5b72994_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = m16trace_59fcb5b72994_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * TG * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * TG * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT * TG, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * TG * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * TG * 512;
    else if (RED == 2 || RED == 4) sm = (size_t)S * NW * RT * (RED == 4 ? MT * TG * 4 : TV) * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;
  if (XM == 4) sm += (size_t)WR * WK * RT * M32Fmt<FMT>::NA * 2048;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = m16trace_59fcb5b72994_smem_optin() - (int)fa.sharedSizeBytes;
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

int m16trace_59fcb5b72994_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
case 0: return m16trace_59fcb5b72994_launch_t<1,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1: return m16trace_59fcb5b72994_launch_t<0,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
    default: return -99;
  }
}
""", 'm16trace_59fcb5b72994_launch')}

def mt__launch(fn, index, plan, x, out, query=0) -> int:
    return fn(index, plan['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), plan['esc'].data_ptr(), x.shape[0], plan['rows'], plan['k'], *plan['cfg'], plan['t01'], plan['u01'], torch.cuda.current_stream().cuda_stream, query)

def mt__onehot(fn, index, plan, weight) -> bool:
    x = torch.zeros((16, plan['k']), device=weight.device, dtype=torch.bfloat16)
    out = torch.empty((16, plan['rows']), device=weight.device, dtype=torch.bfloat16)
    ids = torch.arange(16, device=weight.device)
    for column in range(0, plan['k'], 16):
        x.zero_()
        x[ids, column + ids] = 1
        if mt__launch(fn, index, plan, x, out):
            return False
        if not torch.equal(out, weight[:, column:column + 16].t()):
            return False
    return True

def mt_prepare_m16trace(weights) -> dict:
    state = {'plans': {}}
    for layer, route in mt_M16TRACE_ROUTES.items():
        weight = weights.get(layer)
        if weight is None or not weight.is_cuda or weight.dtype != torch.bfloat16:
            continue
        if weight.ndim != 2 or tuple(weight.shape) != (route['rows'], route['k']):
            continue
        if torch.cuda.get_device_capability(weight.device) != (9, 0):
            continue
        cpp, cuda, name = mt_M16TRACE_SOURCES[layer]
        ext = load_inline('bfc_c28_mt_' + name, cpp, cuda_sources=cuda, functions=[name], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
        fn = getattr(ext, name)
        for index, fmt in enumerate((1, 0)):
            pk = mt_wp0_pack_format(weight, fmt, decode=route['decode'])
            if pk is None:
                continue
            sp = mt_wp0_stream(pk, 1, *route['cfg'])
            if sp is None:
                continue
            plan = dict(sp, **route, fn=fn, index=index)
            x = torch.empty((16, route['k']), device=weight.device, dtype=torch.bfloat16)
            out = torch.empty((16, route['rows']), device=weight.device, dtype=torch.bfloat16)
            attr = mt__launch(fn, index, plan, x, out, 2)
            if attr < 0 or attr % 1000:
                continue
            if not mt__onehot(fn, index, plan, weight):
                continue
            state['plans'][layer] = plan
            break
    return state

def mt_run_m16trace(x, layer, n, state) -> torch.Tensor | None:
    if x.ndim != 2 or x.shape[0] != 16 or (not x.is_cuda) or (x.dtype != torch.bfloat16) or (not x.is_contiguous()):
        return None
    plan = state['plans'].get(layer)
    if plan is None or n != plan['rows'] or x.shape[1] != plan['k']:
        return None
    if x.device != plan['wp'].device or x.data_ptr() % 16:
        return None
    out = torch.empty((16, n), device=x.device, dtype=torch.bfloat16)
    rc = mt__launch(plan['fn'], plan['index'], plan, x, out)
    if rc:
        raise RuntimeError(f'm16trace launch failed: {rc}')
    return out

BUNDLE_QKV_CUDA = r"""#define DC2_DECODE 5

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SMD __device__ __forceinline__

SMD int4 qs_literal_owner5_decode5_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint4 qs_literal_owner5_decode5_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint32_t qs_literal_owner5_decode5_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SMD uint32_t qs_literal_owner5_decode5_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SMD void qs_literal_owner5_decode5_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
SMD void qs_literal_owner5_decode5_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = qs_literal_owner5_decode5_prmt(T0, T1, cm);
  const uint32_t hhi = qs_literal_owner5_decode5_prmt(T0, T1, cm >> 16);
  a[0] = qs_literal_owner5_decode5_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = qs_literal_owner5_decode5_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = qs_literal_owner5_decode5_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = qs_literal_owner5_decode5_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

SMD uint32_t qs_literal_owner5_decode5_mul(uint32_t a, uint32_t scale) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(scale));
  return d;
}

SMD uint32_t qs_literal_owner5_decode5_mask_bias(uint32_t a) {
  uint32_t d;
  asm("lop3.b32 %0, %1, 0x87ff87ff, 0x40004000, 0xea;" : "=r"(d) : "r"(a));
  return d;
}

SMD void qs_literal_owner5_decode5_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
#if DC2_DECODE == 0
  qs_literal_owner5_decode5_dec_old(L0, L1, C, T0, T1, a);
#elif DC2_DECODE == 1
  qs_literal_owner5_decode5_dec_old(L0, L1, C, 0x43424140u, 0x47464544u, a);
#pragma unroll
  for (int q = 0; q < 4; ++q) a[q] = qs_literal_owner5_decode5_mul(a[q], T0);
#else
#if DC2_DECODE >= 4
  uint32_t hi;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
#else
  const uint32_t hi = ((C >> 4) & 0x07070707u) | ((C << 4) & 0x80808080u);
#endif
  a[0] = qs_literal_owner5_decode5_prmt(L0, C, 0x5140u);
  a[1] = qs_literal_owner5_decode5_prmt(L0, C, 0x7362u);
  a[2] = qs_literal_owner5_decode5_prmt(L1, hi, 0x5140u);
  a[3] = qs_literal_owner5_decode5_prmt(L1, hi, 0x7362u);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
#if DC2_DECODE == 2 || DC2_DECODE == 4
    a[q] = qs_literal_owner5_decode5_mul(qs_literal_owner5_decode5_mask_bias(a[q]), T0);
#else
    a[q] = (a[q] & 0x87ff87ffu) + ((q & 1) ? T1 : T0);   // bf16-C c27: rows g (a0, a2) add T0, rows g + 8 (a1, a3) add T1
#endif
  }
#endif
}

__device__ __noinline__ void qs_literal_owner5_decode5_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
SMD void qs_literal_owner5_decode5_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) qs_literal_owner5_decode5_never(p);
}

SMD uint32_t qs_literal_owner5_decode5_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMD uint32_t qs_literal_owner5_decode5_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SMD uint32_t qs_literal_owner5_decode5_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SMD void qs_literal_owner5_decode5_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SMD void qs_literal_owner5_decode5_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SMD void qs_literal_owner5_decode5_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMD void qs_literal_owner5_decode5_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void qs_literal_owner5_decode5_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SMD void qs_literal_owner5_decode5_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SMD bool qs_literal_owner5_decode5_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

SMD uint64_t qs_literal_owner5_decode5_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
SMD void qs_literal_owner5_decode5_wait_bar(uint32_t bar) {
  if (qs_literal_owner5_decode5_mbar_try(bar)) return;
  const uint64_t t0 = qs_literal_owner5_decode5_gtime();
  while (!qs_literal_owner5_decode5_mbar_try(bar))
    if (qs_literal_owner5_decode5_gtime() - t0 > 20000000ull) __trap();
}

SMD void qs_literal_owner5_decode5_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SMD float4 qs_literal_owner5_decode5_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SMD void qs_literal_owner5_decode5_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMD void qs_literal_owner5_decode5_store(float* p, float v) { *p = v; }

template <int FMT> struct SmFmt;
template <> struct SmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct SmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct SmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct SmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SMD void qs_literal_owner5_decode5_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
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
      qs_literal_owner5_decode5_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      qs_literal_owner5_decode5_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      qs_literal_owner5_decode5_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      qs_literal_owner5_decode5_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
SMD void qs_literal_owner5_decode5_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
SMD void qs_literal_owner5_decode5_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) qs_literal_owner5_decode5_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
__global__ void __launch_bounds__(NTMAX) qs_literal_owner5_decode5_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = SmFmt<FMT>::NL, NA = SmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  static_assert(FMT != 3, "bf16-C c27: per-row bases are wired for FMT 1 only");
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 5 || RED == 6) && !NORED && !RO && !EMPTY;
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
    // bf16-C c27: per-row exponent bases. For FMT 1 the (T0, T1) argument pair carries a pointer to one uint2 per (16-row tile, row g)
    // of this matrix, the base words of rows g and g + 8; each lane loads its rows' words once, here.
    uint2 prb[RT];
#pragma unroll
    for (int j = 0; j < RT; ++j) prb[j] = make_uint2(T0, T1);
    if constexpr (FMT == 1 && !RO) {
      const uint2* prb_p = reinterpret_cast<const uint2*>((uint64_t)T0 | ((uint64_t)T1 << 32));
#pragma unroll
      for (int j = 0; j < RT; ++j) prb[j] = __ldg(prb_p + (size_t)(rt0 + j) * 8 + (lane >> 2));
    }
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = qs_literal_owner5_decode5_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = qs_literal_owner5_decode5_rank();
      if (RED >= 5 || rank == 0) {
        if (tid == 0) qs_literal_owner5_decode5_mbar_init(bar, 1);
        __syncthreads();
        if (tid == 0) {
          const int parts = (RED == 2 || RED == 5) ? (S-1)*NW : (S-1)*WR;
          qs_literal_owner5_decode5_mbar_expect(bar, parts * RT * TV * 128u / (RED >= 5 ? S : 1));
          qs_literal_owner5_decode5_fence_init();
        }
      }
      qs_literal_owner5_decode5_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = qs_literal_owner5_decode5_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = qs_literal_owner5_decode5_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = qs_literal_owner5_decode5_ldx(xp);
          xv[slot][n][1] = qs_literal_owner5_decode5_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    qs_literal_owner5_decode5_order_point(m, outp);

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
          qs_literal_owner5_decode5_order_point(m, outp);
        } else {
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) qs_literal_owner5_decode5_decode<FMT>(w[s][j], A[j], prb[j].x, prb[j].y, U0, U1);   // bf16-C c27: per-row bases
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
          qs_literal_owner5_decode5_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) qs_literal_owner5_decode5_patch<NA * 16>(A[j], nxt);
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
                  qs_literal_owner5_decode5_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) qs_literal_owner5_decode5_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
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
          qs_literal_owner5_decode5_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) qs_literal_owner5_decode5_store(out, 1.f);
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
                qs_literal_owner5_decode5_store(out + (size_t)tok * N + row, r[j][n][c]);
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
            if (tok < m) qs_literal_owner5_decode5_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) qs_literal_owner5_decode5_store(out + (size_t)tok * N + row, vv[c]);
          }
        };

        if constexpr (RED == 5 || RED == 6) {
          const int NI = WR * RT * TV * 8, OWN = NI / S;
          float4* recv = reinterpret_cast<float4*>(smem);
          const int t = lane & 3, g = lane >> 2;
          qs_literal_owner5_decode5_cl_wait();
          auto push = [&](int idx, int part, float4 v) {
            const int owner = idx / OWN, local = idx % OWN;
            float4* dst = recv + (size_t)part * OWN + local;
            if (rank == owner) *dst = v;
            else qs_literal_owner5_decode5_st_async4(qs_literal_owner5_decode5_mapa(qs_literal_owner5_decode5_smem_u32(dst), owner), v, qs_literal_owner5_decode5_mapa(bar, owner));
          };
          if constexpr (RED == 5) {
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j) {
                const int idx = ((wr * RT + j) * TV + t) * 8 + g;
                push(idx, rank * WK + wk, make_float4(r[j][0][0],r[j][0][1],r[j][0][2],r[j][0][3]));
              }
            }
          } else {
            float4* part = recv + S * OWN;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
                part[wk * NI + ((wr * RT + j) * TV + t) * 8 + g] =
                  make_float4(r[j][0][0],r[j][0][1],r[j][0][2],r[j][0][3]);
            }
            __syncthreads();
            qs_literal_owner5_decode5_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) {push(idx, rank, v);});
          }
          __syncthreads();
          qs_literal_owner5_decode5_wait_bar(bar);
          qs_literal_owner5_decode5_reduce(recv, OWN, S * (RED == 5 ? WK : 1), OWN, tid, nt,
                    [&](int idx, float4 v) {emit_compact(rank * OWN + idx, v);});
        } else if constexpr (RED == 0 || RED == 1) {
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
            qs_literal_owner5_decode5_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            qs_literal_owner5_decode5_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) qs_literal_owner5_decode5_add4(v, *cl.map_shared_rank(csum + idx, q));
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
            qs_literal_owner5_decode5_cl_wait();
            if (t < TV) {
              const uint32_t rbar = qs_literal_owner5_decode5_mapa(bar, 0);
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
                    else qs_literal_owner5_decode5_st_async4(qs_literal_owner5_decode5_mapa(qs_literal_owner5_decode5_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            qs_literal_owner5_decode5_wait_bar(bar);
            qs_literal_owner5_decode5_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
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
            qs_literal_owner5_decode5_cl_wait();
            const uint32_t rbar = qs_literal_owner5_decode5_mapa(bar, 0);
            qs_literal_owner5_decode5_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else qs_literal_owner5_decode5_st_async4(qs_literal_owner5_decode5_mapa(qs_literal_owner5_decode5_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            qs_literal_owner5_decode5_wait_bar(bar);
            qs_literal_owner5_decode5_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int qs_literal_owner5_decode5_smem_optin() {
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
static int qs_literal_owner5_decode5_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = qs_literal_owner5_decode5_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS>;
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
    else if (RED == 5) sm = (size_t)NW * RT * TV * 128;
    else if (RED == 6) sm = (size_t)(1 + WK) * WR * RT * TV * 128;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = qs_literal_owner5_decode5_smem_optin() - (int)fa.sharedSizeBytes;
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

int qs_literal_owner5_decode5_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
    case 0: return qs_literal_owner5_decode5_launch_t<1, 1, 1, 2, 5, 0, 256, 0, 2304, 8192, 1, 4, 8, 4>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    case 1: return qs_literal_owner5_decode5_launch_t<1, 1, 1, 2, 5, 0, 256, 8, 2304, 8192, 1, 4, 8, 4>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    default: return -99;
  }
}
"""

dd_DECODEDIET_ROUTES = (('pooler', 16),)   # bf16-C c27: routed rows only
'''
import types as _bfc_types_nfr
import hashlib as _bfc_hashlib_nfr
_nfr = _bfc_types_nfr.ModuleType("bfc_nfr_nathen")
_nfr.__file__ = "NathenFernandes_muse-bf16-proj_solution_submission_rows.py"
exec(compile(_NFR_SRC.replace("@@TSQ@@", "'" * 3), _nfr.__file__, "exec"), _nfr.__dict__)
NFR_ROUTES = {('pooler', 8): 'smallm2', ('pooler', 16): 'decodediet', ('qkv_gate', 8): 'bundleqkv'}   # (layer, scored m) -> NathenFernandes family with per-row bases (bf16-C c27)
_NFR_USED = ['bundleqkv', 'decodediet', 'smallm2']   # bf16-C c28f: m16trace (o m16) no longer routed or prepared


def _nfr_bundle_qkv_prepare(weights):
    """bf16-C c25 / c27: the qkv_gate m = 8 part of NathenFernandes's prepare_bundle, line for line (names qualified with _nfr), then
    (c27) a one-hot sweep of every column and a random-input check, which its other families' plans already do; None if either fails."""
    symbol = 'qs_literal_owner5_decode5_launch'
    cpp = _nfr.SM_CPP.replace('sm_launch', symbol)
    ext = load_inline('bundle_owner_' + _bfc_hashlib_nfr.sha256(_nfr.BUNDLE_QKV_CUDA.encode()).hexdigest()[:12], cpp, cuda_sources=_nfr.BUNDLE_QKV_CUDA,
                      functions=[symbol], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)
    pk = _nfr.tt_v10_m32x_m32x_pack_format(weights['qkv_gate'], 1, 0, 5)
    sp = None if pk is None else _nfr.sm_stream(pk, 1, 1, 4, 8, 4)
    if sp is None:
        return None
    sp = dict(sp, fn=getattr(ext, symbol))
    w = weights['qkv_gate']
    eye = torch.eye(8192, dtype=torch.bfloat16, device=w.device).view(1024, 8, 8192)
    got = torch.empty((1024, 8, 2304), dtype=torch.bfloat16, device=w.device)
    for i in range(1024):
        if _nfr_bundle_qkv_launch(eye[i], got[i], sp):
            return None
    if not torch.equal(got.view(8192, 2304), w.t()):
        print('bf16-C c27: NFR bundle qkv one-hot sweep FAILED; route off', flush=True)
        return None
    g = torch.Generator(device=w.device).manual_seed(11)
    x = torch.randn((8, 8192), generator=g, device=w.device).to(torch.bfloat16)
    o = torch.empty((8, 2304), dtype=torch.bfloat16, device=w.device)
    ref = x.double() @ w.double().t()
    if _nfr_bundle_qkv_launch(x, o, sp) or float((o.double() - ref).norm() / ref.norm()) > 2.5e-3:
        print('bf16-C c27: NFR bundle qkv random check FAILED; route off', flush=True)
        return None
    return sp


def _nfr_bundle_qkv_launch(x, out, sp):
    return sp['fn'](1, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), x.shape[0], 2304, 8192, 1, 4, 8, 4, sp['t01'],
                    sp['u01'], torch.cuda.current_stream(x.device).cuda_stream, 0)


def _nfr_bundle_qkv_run(x, layer, n, sp):
    """bf16-C c25 / c27: the qkv_gate m = 8 branch of NathenFernandes's run_bundle, line for line."""
    m = x.shape[0]
    if layer != 'qkv_gate' or m != 8:
        return None
    if sp is None or n != 2304 or x.shape[1] != 8192 or (x.dtype != torch.bfloat16) or (not x.is_cuda) or (not x.is_contiguous()):
        return None
    if x.device != sp['wp'].device or x.data_ptr() % 16:
        return None
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    rc = _nfr_bundle_qkv_launch(x, out, sp)
    if rc:
        raise RuntimeError(f'bundle qkv launch failed: {rc}')
    return out


def _nfr_fmt(fam, st):
    """bf16-C c27: {(layer, m): FMT} of the plans a family built (1 = 12-bit with per-row bases, 0 = its BF16 twin)."""
    if fam == 'decodediet':
        return {(k[0], 16): p.get('fmt') for k, p in st.get('cps', {}).get('plans', {}).items() if k[1] == 'mt' and k[2] == 2}
    if fam in ('smallm2', 'o1sm2'):
        return {k: p.get('fmt') for k, p in st.get('plans', {}).items()}
    if fam == 'm16trace':
        return {(k, 16): p.get('fmt') for k, p in st.get('plans', {}).items()}
    return {('qkv_gate', 8): st.get('fmt')}


def _nfr_prepare(weights, state):
    """bf16-C c27: each family's own prepare on the weights as given; a family that raises, or a route whose plan isn't the 12-bit
    per-row pack, keeps that row on c25's path."""
    w = {k: v.contiguous() for k, v in weights.items()}
    out, live = {}, {}
    if 'bundleqkv' in _NFR_USED:
        try:
            out['bundleqkv'] = _nfr_bundle_qkv_prepare(w)
        except Exception as e:   # noqa: BLE001
            print('bf16-C c27: NFR family bundleqkv off:', type(e).__name__, str(e)[:120], flush=True)
    if 'decodediet' in _NFR_USED:
        try:
            out['decodediet'] = _nfr.dd_prepare_decodediet(w)
        except Exception as e:   # noqa: BLE001
            print('bf16-C c27: NFR family decodediet off:', type(e).__name__, str(e)[:120], flush=True)
    if 'm16trace' in _NFR_USED:
        try:
            out['m16trace'] = _nfr.mt_prepare_m16trace(w)
        except Exception as e:   # noqa: BLE001
            print('bf16-C c27: NFR family m16trace off:', type(e).__name__, str(e)[:120], flush=True)
    if 'smallm2' in _NFR_USED:
        try:
            out['smallm2'] = _nfr.tt_v10_sm2_prepare_smallm2(w)
        except Exception as e:   # noqa: BLE001
            print('bf16-C c27: NFR family smallm2 off:', type(e).__name__, str(e)[:120], flush=True)
    for fam, st in out.items():
        if st is None:
            continue
        for key, fmt in _nfr_fmt(fam, st).items():
            if NFR_ROUTES.get(key) == fam and fmt == 1:
                live[key] = fam
            elif NFR_ROUTES.get(key) == fam:
                print('bf16-C c27: NFR route', key, 'not on the 12-bit pack (fmt', fmt, '); kept on c25 path', flush=True)
    state["nfr"] = out
    state["nfr_live"] = live


def _nfr_run(x, layer, m, n, state):
    fam = state.get("nfr_live", {}).get((layer, m))
    st = state.get("nfr", {}).get(fam) if fam else None
    if st is None:
        return None
    if fam == 'bundleqkv':
        return _nfr_bundle_qkv_run(x, layer, n, st)
    if fam == 'decodediet':
        return _nfr.dd_run_decodediet(x, layer, n, st)
    if fam == 'm16trace':
        return _nfr.mt_run_m16trace(x, layer, n, st)
    if fam == 'smallm2':
        return _nfr.tt_v10_sm2_run_smallm2(x, layer, n, st)
    return None


# ======================================================================================================================
# Component VJXR (bf16-C c23 / c24, gen_c23.py / gen_c24.py). PUBLIC CODE: https://github.com/vjeux/okc-2026, commit f35a41e, file muse_bf16_proj.py
# (sha256 c1dd241c0c08...), Copyright its authors, Licensed under the Apache License, Version 2.0,
# http://www.apache.org/licenses/LICENSE-2.0 (its text: _LICENSE_VJEUX below). The source carries no NOTICE file; its own comments,
# including the CUTLASS license notice in its (unused) CUTLASS route, are kept verbatim.
# Changes made by bf16-C (Concept, T-1209), Oct 28 2026:
#   1. embedded as the string _VJX_SRC and executed as the separate module _vjx; its prepare(), selftest and autotune are not called;
#   2. extension name f"okc_bf16proj_v141_{arch}" -> f"bfc_c24_vjxr_f35a41e_{arch}";
#   3. per-row exponent windows: sk2_kernel and cgemv_kernel take an optional rbase pointer (one base byte per weight row); each
#      consumer thread forms its rows' bases once (b4r) and decodes with them instead of base4; when rbase is given the escape
#      warps read the exact FP32 correction from the table (__int_as_float) instead of forming it from the weight bits and base4;
#      launch_sk2, sk2, cgemv, the sk2 dispatch string in _sk2_src, the sk2 / cgemv C++ prototypes, _run_sk2 and _run's cgemv call
#      pass the pointer (0 keeps the original per-matrix path);
#   4. module settings before its extension is built: SK2_CONFIGS / SK2_PICK restricted to the configs routed here, CUTLASS_LAYERS =
#      set(), AUTOTUNE = False;
#   5. used from this file: _vjx._get_ext() at import (on a background thread since E2's gen_bgb, joined before the import ends); Concept's sk2_compress_rw / cg_compress_rw build the per-row packs in
#      prepare(); _vjx._run for the (layer, m) in VJXR_ROUTES; (bf16-C c28c, Oct 29) _vjx._get_ext().rk with _vjx._rk_splits for
#      the router at 17 <= m <= 256, on this file's own [hi | lo] router tensor and its own grid-counter tensor (rkv_zc);
#   6. its unused CUTLASS background build removed: two imports, _build_cutlass's body (now a stub that records the route
#      as off) and the background build start in its prepare().
#   7. by E2 (Concept, T-1209), Oct 30 2026 (ops/clean-max/E2/rk/gen_e2qp2.py): RK_SRC is also compiled as a second extension
#      (_e2rk_build) with rk_kernel taking a pack pointer and a mode, the host function renamed e2rk; mode 2 loads each hi | lo
#      stage from a pre-swizzled round-robin pack (_e2_rk_late, built last in prepare()) by one 16 KB cp.async.bulk instead of
#      its two TMA boxes; kernel_fn's router at 17 <= m <= 256 calls it when the extension and the pack exist.
#   8. by E2 (Concept, T-1209), Oct 30 2026 (ops/clean-max/E2/rk/gen_e2qp3.py): _E2TP_SRC (kernel e2tp_k, host e2tp_run), written
#      from rk_kernel / rk: the same ring, wgmma, clear-behind-counter and red.add tail, with the token tile split in two halves of
#      TH tokens whose CTAs are blocks 2k / 2k+1 (one TPC) reading the same packed W stage; compiled into _e2rk; kernel_fn's router
#      at 17 <= m <= 128 calls it (its own counters, state['e2tpzc']) when the extension, the pack and 128 SMs exist.
#   9. by bf16-C (Concept, T-1209), Oct 30 2026 (ops/clean-max/bf16-C/q1mb/gen_q1mb.py): cgemv_kernel_mb4, a copy of cgemv_kernel
#      with a min-blocks launch bound of 4, runs the K = 8192 / 256-thread instantiation (qkv_gate m = 1) in cgemv's launcher; the
#      extension name follows (bfc_q1mb2_vjxr_f35a41e).
#  10. by E2 (Concept, T-1209), Oct 30 2026 (ops/clean-max/E2/rk/gen_e2qp8.py): _e2rk_build's copy of RK_SRC also sets RK_QS 8 (an
#      8-stage ring, 192 KB of shared memory) instead of 6; the _E2TP_SRC namespace in the same extension is renamed e2tp8.
# ======================================================================================================================
# License of the public code used in this file, as shipped by https://github.com/vjeux/okc-2026 (Apache-2.0); license file sha256 c71d239df91726fc...
_LICENSE_VJEUX = r"""
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""
import types as _bfc_types
_VJX_SRC = r'''# okc: problem=muse_bf16_proj
# bf16-C SYMB (sym/gen_symb.py on 5f8118d28e67; prefill-C's SYMX mechanism): this load_inline links every extension with a version
# script exporting only PyInit_* (no cross-library binding or unification of same-named C++ symbols); objects unchanged, names + '_sv1'.
def _pfc_symx_wrap(fn):
    import os, tempfile
    m = os.path.join(tempfile.gettempdir(), "pfc_sym_v1.map")
    if not os.path.exists(m):
        part = "%s.%d" % (m, os.getpid())
        with open(part, "w") as f:
            f.write("{ global: PyInit_*; local: *; };" + chr(10))
        os.replace(part, m)

    def load_inline(*args, **kw):
        if len(args) > 6:   # extra_ldflags itself passed positionally: not handled
            raise TypeError("bf16-C SYMB: pass extra_ldflags by keyword")
        if args:
            args = (args[0] + "_sv1",) + tuple(args[1:])
        else:
            kw["name"] = kw["name"] + "_sv1"
        kw["extra_ldflags"] = list(kw.get("extra_ldflags") or []) + ["-Wl,--version-script=" + m]
        return fn(*args, **kw)
    return load_inline
"""Dense projections for Muse Spark Open: skinny swap-AB tensor-core GEMV/GEMM with
losslessly compressed BF16 weights.

Math
----
``out[m, n] = x[m, k] @ W[n, k]^T`` for the five projection matrices of one
model (``qkv_gate``, ``o``, ``pooler``, ``unpooler``, ``router``). The router's
FP32 weights run as a BF16 hi + lo pair concatenated along K with FP32
accumulation, as SGLang does above 8 tokens.

Lossless 12-bit weights (BF16 projections)
-------------------------------------------
Each BF16 weight is stored as its low byte (exponent bit 0 + 7 mantissa bits,
raw) and a 4-bit code for its high byte (sign + exponent bits 7..1, as an
offset into an 8-value window chosen per matrix, the window covering the most
weights). The kernel rebuilds the exact BF16 bits in registers (a few integer
ops per weight). The rare weights whose exponent falls outside the window
(tiny magnitudes) are exact-corrected: the kernel adds ``x[:, k] * (w -
w_decoded)`` for each of them (both factors exact in FP32), so every output
equals the product with the original weights up to FP32 accumulation order.
``prepare()`` rejects a packing whose escape share exceeds
``1 / MAX_ESCAPE_DENOMINATOR`` or whose correction is not exact in FP32, and
falls back to uncompressed fragments.

Why the kernels look the way they do
------------------------------------
Weights dominate: for m <= 64 every weight byte is streamed once from HBM
straight into registers, in mma.m16n8k16 fragment order (prepared once), and
multiplied against x (staged in shared memory) on BF16 tensor cores with FP32
accumulation. Split-K across warps (shared-memory reduction) and across CTAs
(FP32 partials + a self-resetting semaphore; the last CTA of a row block
reduces) keeps ~128 CTAs streaming on every shape.

Routes (chosen per layer and token count m by ``_static_choice`` / ``_autotune``)
---------------------------------------------------------------------------------
* ``sk2`` -- m <= 32, swapped operands, no cross-CTA reduction (the production
  skinny path on sm_90). ``skinny`` (TMA-streamed tensor-core GEMV) is the
  fallback / pre-sk2 path, kept for non-sm_90 and as the autotuner's
  alternative.
* ``cgemv`` / ``sgemv`` / ``rgemv`` -- m == 1 scalar GEMV specialists.
* ``wide`` / ``gemm`` / ``gq`` / ``gqx`` -- m 33..256 TMA + wgmma GEMMs
  (``wide`` is the BF16 route; the router uses ``wide``/``gemm``/``rk``).
* ``rk`` -- router-only split-K GEMM (order-dependent FP32 adds, inside the
  router tolerance).
* ``cutlass`` -- CUTLASS pingpong GEMM, pooler m == 256 only, built in the
  background during ``prepare()``; a failed build just drops the route.
* ``torch`` / ``torchT`` -- cuBLAS fallbacks (``F.linear`` / ``mm`` on a
  K-major copy). Any custom path that fails ``_selftest`` is disabled in
  favour of cuBLAS.

Design of this file
--------------------
* One Python file; native CUDA only, compiled once by
  ``torch.utils.cpp_extension.load_inline`` (``_get_ext`` / ``_build_cutlass``).
* The CUDA sources are string constants, kept verbatim: the kernels, tile
  sizes, and launch configs in them are the tuned behaviour and are not
  touched by this refactor. Python only assembles dispatch tables into them
  (``@@PLACEHOLDER@@``) and prepares their inputs.
* ``prepare(weights)`` builds every weight layout once (compressed streams,
  escape tables, workspaces) into ``state``; ``kernel_fn(data, state)`` runs
  one projection. Fresh outputs are allocated on every call; nothing is
  cached across calls except the compiled extensions and the per-shape
  autotune choice in ``state``.
* CUDA-graph capturable: the timed paths perform no host synchronisation
  (``_selftest`` / ``_autotune`` synchronise only during ``prepare()``).
* Config tables live next to the kernel they configure. Constants that more
  than one helper needs live in the "Shared constants" section below.
"""

import os
import sys
from typing import TypedDict

import torch
import torch.nn.functional as F

from torch.utils.cpp_extension import load_inline
load_inline = _pfc_symx_wrap(load_inline)   # bf16-C SYMB

# Debug only, from the environment: one random escape warp per CTA stalls this
# many ns at a random stage; ring waits trap after 2 s.
_SK2_DELAY = int(os.environ.get("SK2_DELAY_ESC", "0"))


# ---------------------------------------------------------------------------
# Shared constants (tuning numbers used by more than one helper)
# ---------------------------------------------------------------------------
# Lossless 12-bit packing: an exponent window of EXPONENT_WINDOW consecutive
# exponent values, picked per matrix to cover the most weights.
EXPONENT_WINDOW = 8
EXPONENT_VALUES = 128  # distinct values of BF16 exponent bits 7..1
# Packing is rejected when more than this share of weights escapes the window.
MAX_ESCAPE_DENOMINATOR = 200
# base4 packs one window base byte into each byte of a uint32 (see decode8).
BASE4_REPLICATE = 0x01010101
# Stage-count clamps for the TMA skinny kernel's pipeline.
TMA_MIN_STAGES = 2
TMA_MAX_STAGES = 8
# sm_90 / sm_80 shared-memory budgets (bytes) for that pipeline.
SM90_SMEM_BUDGET_BYTES = 112 * 1024
SM80_SMEM_BUDGET_BYTES = 40 * 1024
# Stage-count clamps for the sk2 kernel's ring.
SK2_MIN_STAGES = 2
SK2_MAX_STAGES = 16
# Failure seeds keep selftest / autotune reproducible across runs.
SELFTEST_SEED = 1234
AUTOTUNE_SEED = 4321
AUTOTUNE_REPS = 24
# Autotune replays from a cold L2: this read sweep is larger than L2.
L2_FLUSH_ROWS = 65_536  # 65_536 x 1024 float32 = 256 MiB
# sk2 ring sizing: a config name ending in _rNNN caps the ring at NNN KiB,
# otherwise the default applies; the ring also never exceeds the smem budget
# left after the rest of the kernel's shared-memory layout.
SK2_DEFAULT_RING_CAP_KB = 200
SK2_RING_SMEM_BUDGET_BYTES = 232_448



class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


# ---------------------------------------------------------------------------
# CUDA sources. These string constants are the kernels, verbatim: tile sizes,
# launch configs, and numerics in them are the tuned behaviour. Each kernel's
# config table and dispatch builder live next to its source below; @@...@@
# placeholders are filled by the builder for that route.
# ---------------------------------------------------------------------------
CUDA_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>


__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  // c ? b : a, bitwise
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}

template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.
// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low
//   bytes of the lane's 32 weights of 4 k-steps, part 2 = their 32 codes.
// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).
// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).
// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).
// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).
@@MBAR@@
@@BODY@@
"""

MBAR_HELPERS = r"""
// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the
// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
// L2 policies (v132: used by the 2-D TMA boxes of the m >= 33 routes only - gq/gqx/gemm90/wide): weights evict_first,
// x evict_last
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

"""

WG_HELPERS = r"""
// ---------------------------------------------------------------- wgmma helpers (sm_90a)
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }


// smem matrix descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                 // LBO (ignored for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;       // SBO
  d |= (uint64_t)1 << 62;                 // 128B swizzle
  return d;
}


"""


def wgmma_rs_defs(bns):
    """Generate wgmma_bn (register-sourced A) overloads for m64nBNk16 bf16."""
    out = []
    for bn in bns:
        nacc = bn // 2
        regs = ", ".join(f"%{i}" for i in range(nacc))
        a0 = nacc
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
        pi = a0 + 5
        out.append(f"""
template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type
wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{
  asm volatile("{{\\n"
      ".reg .pred p;\\n"
      "setp.ne.b32 p, %{pi}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "
      "{{{regs}}}, {{%{a0}, %{a0+1}, %{a0+2}, %{a0+3}}}, %{a0+4}, p, 1, 1, 0;\\n"
      "}}\\n"
      : {cons}
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}}""")
    return "\n".join(out)


TMA_SRC = r"""
// Weights: per-warp contiguous layout, uncompressed [nrg][S][32][16B], compressed [nrg][S/4][3][32][16B].
// One stage = KS k-steps (uncompressed) or KS/4 units (compressed) for every consumer warp.
// Warps 0..NW-1 consume, warp NW produces (one elected lane issues bulk copies on sm_90;
template <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>
__global__ void __launch_bounds__((RG * WS + 1) * 32, 1)
skinny_tma_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,
                  OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
                  const int2* __restrict__ ptab, int pmax, uint32_t base4,
                  int M, int N, int Kp, int Kx, int splits, int nrg, int dist, int dg) {
  constexpr int NW = RG * WS;
  constexpr int NC = NW * 32;                       // consumer threads
  constexpr int TOK = MT * 8;
  constexpr int TOKP = TOK + 1;  // padded red row (bank-conflict-free epilogue reads)
  // bytes per warp per stage (HL: router hi and lo tiles of the same k-step back to back)
  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);
  constexpr int SLOT = NW * CHUNK;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  // layout: [bars: full NSTAGE, empty NSTAGE, xbar XP (pad 256)] [ring NSTAGE*SLOT] [x rows M*XS*2 + zero row] [red]
  constexpr int XP = 4;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t full0 = sb, empty0 = sb + NSTAGE * 8, xbar0 = sb + 2 * NSTAGE * 8;
  const uint32_t ring = sb + 256;
  const int Kc = Kp / splits;
  const int XS = Kc + 8;
  // WGM: x as 128B-swizzled K-major tiles [Kc/64][TOK rows][128 B] (wgmma B operand), 1024-aligned
  const size_t x_off = WGM ? (size_t)((((sb + 256u + (uint32_t)(NSTAGE * SLOT)) + 1023u) & ~1023u) - sb)
                           : (size_t)256 + NSTAGE * SLOT;   // WGM: absolute shared address 1024-aligned
  const size_t x_bytes = WGM ? (size_t)Kc * TOK * 2 : (((size_t)M * XS * 2 + 16 + 15) & ~(size_t)15);
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw + x_off);
  float* red = reinterpret_cast<float*>(smem_raw + x_off + x_bytes);
  int2* ptab_s = reinterpret_cast<int2*>(red + NW * 16 * TOKP + ((NW * 16 * TOKP) & 1));

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rb = blockIdx.x;
  const int sp = blockIdx.y;
  const int k0 = sp * Kc;
  const int S = Kp >> 4;
  const int NS = Kc / (16 * WS);       // k-steps per consumer warp
  const int nst = NS / KS;              // stages
  // WS == 1: stream is [rb][stage over all K][warp][chunk] (shared with the wide kernel); else [cta][stage][warp][chunk]
  const char* wsrc = reinterpret_cast<const char*>(Wp) +
      (WS == 1 ? ((size_t)blockIdx.x * (S / KS) + (size_t)blockIdx.y * nst) : (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * nst) * SLOT;

  if (threadIdx.x == 0) {
    for (int i = 0; i < NSTAGE; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW);
    }
    for (int i = 0; i < XP; ++i) mbar_init(xbar0 + 8 * i, NC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // first stages go out right away (no wait for the CTA barrier)
    for (int st = 0; st < NSTAGE && st < nst; ++st) {
      mbar_expect_tx(full0 + 8 * st, SLOT);
      bulk_g2s(ring + st * SLOT, wsrc + (size_t)st * SLOT, SLOT, full0 + 8 * st);
    }
  }
  if (!WGM && threadIdx.x < 4) reinterpret_cast<uint32_t*>(xs + M * XS)[threadIdx.x] = 0u;  // zero row
  __syncthreads();

  if (warp == NW) {
    // ---------------- producer: this CTA's weight stream is contiguous
    const int st0 = NSTAGE < nst ? NSTAGE : nst;   // already issued by thread 0
    for (int st = st0; st < nst; ++st) {
      const int slot = st % NSTAGE;
      if (st >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
      const uint32_t dst = ring + slot * SLOT;
      const char* src = wsrc + (size_t)st * SLOT;
      if (lane == 0) {
        mbar_expect_tx(full0 + 8 * slot, SLOT);
        bulk_g2s(dst, src, SLOT, full0 + 8 * slot);
      }
    }
    return;
  }

  // ---------------- consumers
  const int rg = rb * RG + warp % RG;   // warps of a warpgroup: 4 consecutive row groups, same k range
  const int wsub = warp / RG;
  if (threadIdx.x == 0 && splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  if (COMP && dg < 2) {
    // this CTA's exact-correction entries -> smem (tracked by x part 0's mbarrier below)
    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    const char* src = reinterpret_cast<const char*>(ptab + (size_t)cta * pmax);
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(ptab_s);
    for (int i = threadIdx.x; i < pmax / 2; i += NC)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + i * 16), "l"(src + i * 16) : "memory");
  }
  // x chunk in XP parts, each completion tracked by its own mbarrier (no CTA-wide wait)
  if (dg < 2) {
    const int kx0 = k0 % Kx;
    const int pch = Kc / 8 / XP;  // 16-byte chunks per token row per part
    const uint32_t xs_s = (uint32_t)__cvta_generic_to_shared(xs);
    for (int p = 0; p < XP; ++p) {
      if constexpr (WGM) {
        for (int idx = threadIdx.x; idx < TOK * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);   // c: 16-byte chunk index along k
          const uint32_t dst = xs_s + (uint32_t)((((c >> 3) * TOK + t) << 7) + ((((c & 7) ^ (t & 7))) << 4));
          const __nv_bfloat16* src = x + (size_t)(t < M ? t : 0) * Kx + kx0 + c * 8;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(t < M ? 16 : 0) : "memory");
        }
      } else {
        for (int idx = threadIdx.x; idx < M * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                       "r"(xs_s + (uint32_t)((t * XS + c * 8) * 2)), "l"(x + (size_t)t * Kx + kx0 + c * 8) : "memory");
        }
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(xbar0 + 8 * p) : "memory");
    }
  }
  int xp_ready = -1;
  const int kpart = Kc / XP;  // k per part

  float acc[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float wacc[WGM ? TOK / 2 : 1];
#pragma unroll
  for (int q = 0; q < (WGM ? TOK / 2 : 1); ++q) wacc[q] = 0.f;
  uint32_t afrag[2][4];

  const uint32_t xs_base = (uint32_t)__cvta_generic_to_shared(xs);
  const int lrow = lane & 7, lmat = lane >> 3;
  const int kw0 = wsub * NS * 16;
  const uint32_t zero_row = xs_base + (uint32_t)(M * XS * 2);
  uint32_t xs_row[MT];
  uint32_t xs_adv[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    const int t = j * 8 + lrow;
    xs_row[j] = t < M ? xs_base + (uint32_t)((t * XS + kw0 + lmat * 8) * 2) : zero_row;
    xs_adv[j] = t < M ? 32u : 0u;   // bytes per k-step pair... per k-step: 32 B
  }

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    {
      const int need = (kw0 + (st + 1) * KS * 16 - 1) / kpart;  // x part holding this stage's last k
      if (need > xp_ready && dg < 2) {
        mbar_wait(xbar0 + 8 * need, 0);
        xp_ready = need;
        if constexpr (WGM) fence_async_smem();   // cp.async (generic proxy) writes -> wgmma (async proxy) reads
      }
    }
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    // pull this warp's stage data into registers, then hand the slot back to the producer at once
    constexpr int NL = CHUNK / 512;  // 16-byte loads per lane per stage
    uint4 wr[NL];
    {
      const uint32_t src = ring + slot * SLOT + warp * CHUNK + lane * 16;
#pragma unroll
      for (int q = 0; q < NL; ++q)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wr[q].x), "=r"(wr[q].y), "=r"(wr[q].z), "=r"(wr[q].w) : "r"(src + q * 512));
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    if constexpr (!COMP && HL) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 h0 = wr[2 * j2], l0 = wr[2 * j2 + 1], h1 = wr[2 * j2 + 2], l1 = wr[2 * j2 + 3];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], h0.x, h0.y, h0.z, h0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], l0.x, l0.y, l0.z, l0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], h1.x, h1.y, h1.z, h1.w, b[j][2], b[j][3]);
          mma_bf16(acc[j], l1.x, l1.y, l1.z, l1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (!COMP) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 a0 = wr[j2], a1 = wr[j2 + 1];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], a0.x, a0.y, a0.z, a0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], a1.x, a1.y, a1.z, a1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (WGM) {
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        const int kl = kw0 + (st * KS + u * 4) * 16;   // local k of this unit's first k-step (multiple of 64)
        const uint32_t xt = xs_base + (uint32_t)((kl >> 6) * TOK * 128);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t* af = afrag[j & 1];
          decode8(j < 2 ? (j == 0 ? L0.x : L0.z) : (j == 2 ? L1.x : L1.z),
                  j < 2 ? (j == 0 ? L0.y : L0.w) : (j == 2 ? L1.y : L1.w),
                  j == 0 ? C.x : j == 1 ? C.y : j == 2 ? C.z : C.w, base4, af);
#pragma unroll
          for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
          wg_fence();
          wgmma_bn<TOK>(wacc, af[0], af[1], af[2], af[3], make_desc_sw128(xt + j * 32));
          wg_commit();
          wg_wait<1>();   // the wgmma that used afrag[(j+1)&1] is done -> it can be overwritten next step
#pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
        }
      }
    } else {
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        uint32_t a[16];
        decode8(L0.x, L0.y, C.x, base4, a + 0);
        decode8(L0.z, L0.w, C.y, base4, a + 4);
        decode8(L1.x, L1.y, C.z, base4, a + 8);
        decode8(L1.z, L1.w, C.w, base4, a + 12);
        const int s = st * KS + u * 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t b[MT][4];
#pragma unroll
          for (int j = 0; j < MT; ++j)
            ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)(s + 2 * h), b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            const uint32_t* a0 = a + 8 * h;
            mma_bf16(acc[j], a0[0], a0[1], a0[2], a0[3], b[j][0], b[j][1]);
            mma_bf16(acc[j], a0[4], a0[5], a0[6], a0[7], b[j][2], b[j][3]);
          }
        }
      }
    }
  }
  if constexpr (WGM) {
    wg_wait<0>();
#pragma unroll
    for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
  }

  if constexpr (WGM) {
#pragma unroll
    for (int j = 0; j < MT; ++j) { acc[j][0] = wacc[4 * j]; acc[j][1] = wacc[4 * j + 1]; acc[j][2] = wacc[4 * j + 2]; acc[j][3] = wacc[4 * j + 3]; }
  }
  // per-warp partials -> shared memory: red[w][row16][TOK]
  {
    const int g = lane >> 2, t = lane & 3;
    float* r = red + warp * 16 * TOKP;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      r[g * TOKP + j * 8 + 2 * t] = acc[j][0];
      r[g * TOKP + j * 8 + 2 * t + 1] = acc[j][1];
      r[(g + 8) * TOKP + j * 8 + 2 * t] = acc[j][2];
      r[(g + 8) * TOKP + j * 8 + 2 * t + 1] = acc[j][3];
    }
  }
  if constexpr (COMP) {
    // all x parts and the patch table are in smem; apply exact corrections in parallel (smem atomics)
    mbar_wait(xbar0 + 8 * (XP - 1), 0);
    named_bar(1, NC);
    const int cnt = ptab_s[0].x;
    for (int p = 1 + warp; p <= cnt; p += NW) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16, kl = e.x & 0xFFFF;
      const float d = __int_as_float(e.y);
      float* r = red + ((rl >> 4) * 16 + (rl & 15)) * TOKP;   // warp (wsub 0, row group rl/16)
      for (int t = lane; t < M; t += 32) {
        float xv;
        if constexpr (WGM) {   // swizzled K-major tiles [Kc/64][TOK][128 B]
          const int c = kl >> 3;
          xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
              reinterpret_cast<const unsigned char*>(xs) + (((c >> 3) * TOK + t) << 7) + (((c & 7) ^ (t & 7)) << 4) + (kl & 7) * 2));
        } else {
          xv = __bfloat162float(xs[t * XS + kl]);
        }
        atomicAdd(r + t, xv * d);
      }
    }
  }
  named_bar(1, NC);
  const int rows = RG * 16;
  const int row0 = rb * rows;
  if (splits == 1) {
    for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
      int t = idx / rows, rr = idx - t * rows;
      int grp = rr >> 4, r16 = rr & 15;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
      out[(size_t)t * N + row0 + rr] = cvt_out<OutT>(v);
    }
    return;
  }
  for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
    int t = idx / rows, rr = idx - t * rows;
    int grp = rr >> 4, r16 = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
    __stcg(ws + ((size_t)sp * M + t) * N + row0 + rr, v);
  }
  __threadfence();
  named_bar(1, NC);
  // dist: all `splits` CTAs of this row block are co-resident (grid fits the GPU at once): monotonic-counter
  // barrier, then each reduces its own slice of the row block.  Otherwise the last-arriving CTA reduces all.
  // Counters only ever increase (both modes), so the modes can share them.
  __shared__ int s_last;
  if (threadIdx.x == 0) {
    const int old = atomicAdd(counters + rb, 1);
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      while (*((volatile int*)(counters + rb)) - target < 0) __nanosleep(20);
    }
  }
  named_bar(1, NC);
  if (dist || s_last) {
  __threadfence();
  {
    const int r4n = rows / 4;
    const int nch = M * r4n;
    const int c_lo = dist ? (int)(((long long)sp * nch) / splits) : 0;
    const int c_hi = dist ? (int)(((long long)(sp + 1) * nch) / splits) : nch;
    for (int c0 = c_lo + threadIdx.x; c0 < c_hi; c0 += 2 * NC) {
      float4 acc4[2];
      int tt[2], rr[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = c0 + u * NC;
        tt[u] = c / r4n; rr[u] = (c - tt[u] * r4n) * 4;
        acc4[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      for (int q = 0; q < splits; q += 4) {
        float4 v[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            v[u][qq] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (c0 + u * NC < c_hi && q + qq < splits)
              v[u][qq] = __ldcg(reinterpret_cast<const float4*>(ws + ((size_t)(q + qq) * M + tt[u]) * N + row0 + rr[u]));
          }
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            acc4[u].x += v[u][qq].x; acc4[u].y += v[u][qq].y; acc4[u].z += v[u][qq].z; acc4[u].w += v[u][qq].w;
          }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (c0 + u * NC < c_hi) {
          OutT* o = out + (size_t)tt[u] * N + row0 + rr[u];
          o[0] = cvt_out<OutT>(acc4[u].x); o[1] = cvt_out<OutT>(acc4[u].y);
          o[2] = cvt_out<OutT>(acc4[u].z); o[3] = cvt_out<OutT>(acc4[u].w);
        }
      }
    }
  }
  }  // dist || s_last
}

template <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>
static void launch_tma(const at::Tensor& Wp, const at::Tensor& x, at::Tensor& out,
                       at::Tensor& ws, at::Tensor& counters, const at::Tensor& ptab, int64_t pmax,
                       int64_t base4, int M, int N, int Kp, int Kx, int splits, int nrg, int dg) {
  constexpr int NW = RG * WS;
  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);
  int Kc = Kp / splits;
  size_t x_bytes = WGM ? (size_t)Kc * MT * 8 * 2 + 1024 : (((size_t)M * (Kc + 8) * 2 + 16 + 15) & ~(size_t)15);
  size_t smem = 256 + (size_t)NSTAGE * NW * CHUNK + x_bytes + (size_t)NW * 16 * (MT * 8 + 1) * 4 + 8 + (size_t)pmax * 8;
  auto kern = skinny_tma_kernel<MT, RG, WS, KS, NSTAGE, COMP, HL, WGM, OutT>;
  static bool attr_done = false;
  if (!attr_done) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
    attr_done = true;
  }
  dim3 grid(N / (RG * 16), splits);
  int dev = 0, nsm = 0, per_sm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NW + 1) * 32, smem);
  const int dist = (int)(grid.x * grid.y) <= per_sm * nsm ? 1 : 0;
  kern<<<grid, (NW + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(Wp.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4,
      M, N, Kp, Kx, splits, nrg, dist, dg);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void @@TMA_NAME@@(at::Tensor Wp, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,
                at::Tensor ptab, int64_t pmax, int64_t base4,
                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,
                int64_t comp, int64_t nrg, int64_t ks, int64_t dg) {
  bool out_f32 = out.scalar_type() == at::kFloat;
  @@TMA_DISPATCH@@
  TORCH_CHECK(false, "skinny_tma: no config");
}
"""

MAP_SRC = r"""
#include <cudaTypedefs.h>
#include <cstring>
__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());
}
__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
  CUtensorMap mp;
  cuuint64_t dims[3] = {64, m, k / 64};
  cuuint64_t strides[2] = {k * 2, 128};
  cuuint32_t box[3] = {64, box_rows, units};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
  return mp;
}

static CUtensorMap make_map_2d(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

"""

GEMM_SRC = r"""

@@WGMMA_SS_DEFS@@

template <int NWG, int BN, int STAGES, bool AS, typename OutT>
__global__ void __launch_bounds__(NWG * 128 + 128, 1)
gemm90_kernel(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,
              const uint8_t* __restrict__ Wst,
              OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
              int M, int N, int Kp, int Kx, int splits) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;       // BM rows x 64 bf16
  constexpr int B_BYTES = BN * 128;       // BN rows x 64 bf16
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  constexpr int NT = NWG * 128;           // consumer threads
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t bars = sbase + STAGES * ST_BYTES;          // full[STAGES], empty[STAGES]
  const uint32_t full0 = bars, empty0 = bars + 8 * STAGES;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y;
  const int nkb_all = Kp >> 6;
  const int kb0 = (int)(((long long)sp * nkb_all) / splits);
  const int kb1 = (int)(((long long)(sp + 1) * nkb_all) / splits);
  const int nkb = kb1 - kb0;

  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  }
  __syncthreads();

  if (warp >= NWG * 4) {
    // ---------------- producer warp (one lane)
    if (warp == NWG * 4 && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
      for (int i = 0; i < nkb; ++i) {
        const int slot = i % STAGES;
        if (i >= STAGES) mbar_wait(empty0 + 8 * slot, ((i / STAGES) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
        const int kg = (kb0 + i) * 64;
          tma_load_2d_ef(sbase + slot * ST_BYTES, &mapA, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST_BYTES + A_BYTES, &mapB, full0 + 8 * slot, kg % Kx, 0);
      }
    }
    return;
  }

  // ---------------- consumers
  const int wg = warp >> 2;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;

  for (int i = 0; i < nkb; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t a_st = sbase + slot * ST_BYTES + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST_BYTES + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j)
      wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    // release the previous stage once its wgmmas are done (keep one group in flight)
    wg_wait<1>();
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  const int g = lane >> 2, t4 = lane & 3;
  const int row_w = rb * BM + (warp & 3) * 16 + wg * 64;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < M) {
        out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < M) {
        out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + (size_t)(rb * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  __threadfence();
  named_bar(1, NT);
  if (tid == 0) {
    int old = atomicAdd(counters + rb, 1);
    int target = (old / splits + 1) * splits;
    while (true) {
      int v = *((volatile int*)(counters + rb));
      if (v - target >= 0) break;
      __nanosleep(32);
    }
  }
  named_bar(1, NT);
  __threadfence();
  const int j0 = (int)(((long long)sp * (NACC / 4)) / splits);
  const int j1 = (int)(((long long)(sp + 1) * (NACC / 4)) / splits);
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)rb * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s.x += v0.x + v1.x + v2.x + v3.x; s.y += v0.y + v1.y + v2.y + v3.y;
      s.z += v0.z + v1.z + v2.z + v3.z; s.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < M) {
      out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(s.x);
      out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(s.z);
    }
    if (t0 + 1 < M) {
      out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(s.y);
      out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s.w);
    }
  }
}

template <int NWG, int BN, int STAGES, bool AS, typename OutT>
static void launch_gemm90(const at::Tensor& W, const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,
                          at::Tensor& counters, int M, int N, int Kp, int Kx, int splits) {
  constexpr int BM = NWG * 64;
  size_t smem = 1024 + (size_t)STAGES * (BM * 128 + BN * 128) + 16 * STAGES + 64;
  auto kern = gemm90_kernel<NWG, BN, STAGES, AS, OutT>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr_done = true;
  }
  CUtensorMap mA = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)Kx, BN);
  dim3 grid(N / BM, splits);
  kern<<<grid, NWG * 128 + 128, smem, at::cuda::getCurrentCUDAStream()>>>(
      mA, mB, reinterpret_cast<const uint8_t*>(Wst.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      M, N, Kp, Kx, splits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemm90(at::Tensor W, at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,
            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as) {
  bool out_f32 = out.scalar_type() == at::kFloat;
  @@GEMM_DISPATCH@@
  TORCH_CHECK(false, "gemm90: no config");
}
"""


SK2_SRC = r"""

#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
#define SK2_DIAG 0
// ============================================================================ sk2 (m <= 32): swapped operands
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole
// K: no cross-CTA reduction.  Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA's weights.
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg, const uint8_t* __restrict__ rbase) {
  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores
  constexpr int CP = R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)
  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)
  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M
  // read zrow); else the full TOKR-row tile with compile-time addressing
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);                      // stages over all of K
  const int gs0 = (crank * tst) / CL;                  // this CTA's first stage (uneven split for CL = 3)
  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count
  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    // stage 0 first of all (the first bytes' latency is the ramp of the whole kernel): the weight copy needs only
    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind. In a real cluster
    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier
    // is initialized and fenced before the first copy.
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, ((dgv & 4) ? 0 : XBYr) + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {   // this CTA's escape table
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0's qbar initialized before
  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the
    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,
    // so corr[t][row] accumulates with no atomics; each warp has its own copy
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands EVERY
        // stage back (the empty barriers count NW + NESC arrivals). The producer therefore never refills a slot
        // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a
        // parity wait that aliases and wedges the ring: astra review 2B, reproduced with a delayed escape warp).
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const unsigned char* xs = gbase + slot * SST;
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += (rbase ? __int_as_float(e.y) : esc_delta((uint32_t)e.y, bq)) * __bfloat162float(v);
          }
          ++pe;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
    }
    mbar_arrive(cbar);
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  // ---------------- consumers
  const int wr = warp / WSK, wk = warp % WSK;
  const int g = lane >> 2, t4 = lane & 3;
  uint32_t b4r[NT];   // bf16-C c23: per-row exponent bases (rbase, one byte per weight row), else the matrix's base4
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
    b4r[nt] = rbase ? (uint32_t)__ldg(rbase + (size_t)cta * R + (wr * NT + nt) * 8 + g) * 0x01010101u : base4;
  const int q = lane >> 3;
  const int chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
  float acc[NACC][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NACC; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP) {
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
        } else {
          const uint32_t a0 = wb + nt * TU + lane * 32;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));
          if constexpr (HL) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));
          }
        }
      }
      uint32_t a[4][MT][4];
      if (dgv & 16) {
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      // the stage's shared memory is in registers now: hand the slot back before decoding and multiplying
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      // 2) decode
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, b4r[nt], &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, b4r[nt], &b[nt][4]);
        }
      }
      // 3) tensor-core work: independent accumulators per k-step
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            constexpr int HM = HL ? 2 : 1;
            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
            if constexpr (HL)
              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);
          }
    }
    if (UPW > 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
  }

  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)
  if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warp reads the ring's x tiles until it is done
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
    // ranks > 0: every accumulator goes straight into rank 0's peer buffer (slot crank - 1) by st.async
    // (completes rank 0's qbar transaction count; no fence, no wait), escape corrections folded into k-warp 0's
    const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);
    uint32_t peer_r, qbar_r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int row = (wr * NT + nt) * 8 + 2 * t4;
        const int tok = mt * 16 + g;
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          v[e] = acc[0][mt][nt][e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
        }
        if (COMP && wk == 0) {
          v[0] += corr[tok * CP + row];
          v[1] += corr[tok * CP + row + 1];
          if (tok + 8 < 32) {
            v[2] += corr[(tok + 8) * CP + row];
            v[3] += corr[(tok + 8) * CP + row + 1];
          }
        }
        const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");
      }
    return;
  }
  named_bar(1, NC);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      const int tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = acc[0][mt][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
      }
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  named_bar(1, NC);
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (COMP) {
#pragma unroll
      for (int c = 0; c < NESC; ++c) {
        v.x += corr[c * CSZ + tt * CP + row];
        v.y += corr[c * CSZ + tt * CP + row + 1];
        v.z += corr[c * CSZ + tt * CP + row + 2];
        v.w += corr[c * CSZ + tt * CP + row + 3];
      }
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
#pragma unroll
      for (int c = 0; c < CL - 1; ++c) {
        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
      }
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
    if (COMP && ptab_s[0].y != 0)   // escape-balanced row order (v135): 4-row groups moved whole, so they stay contiguous
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
    if constexpr (sizeof(OutT) == 4) {
      *reinterpret_cast<float4*>(o) = v;
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(o) = pk;
    }
  }
}

template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg,
                       const uint8_t* rbase = nullptr) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +
                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK>;
    static bool attr_done = false;
    if (!attr_done) {
      int dev = 0, optin = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      cudaFuncAttributes fa;
      cudaFuncGetAttributes(&fa, kern);
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
      attr_done = true;
    }
    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);
    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());
    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());
    if constexpr (CL > 1) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R * CL);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute at_[1];
      at_[0].id = cudaLaunchAttributeClusterDimension;
      at_[0].val.clusterDim.x = CL;
      at_[0].val.clusterDim.y = 1;
      at_[0].val.clusterDim.z = 1;
      lc.attrs = at_;
      lc.numAttrs = 1;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg, rbase));
    } else {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg, rbase);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}

void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt, int64_t rbase_ptr) {
  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
  @@SK2_DISPATCH@@
  TORCH_CHECK(false, "sk2: no config");
}
"""


WIDE_SRC = r"""
// ============================================================================ wide kernel (m 33..128)
// Weights: the per-row-block compressed stream [rb][unit][warp][1536 B] (unit = 16 rows x 64 k per warp),
// one bulk copy per stage; x: one TMA tile [TOK x 64] (128B swizzle) per stage.  Consumers decode the
// weights into registers and run RS-wgmma m64nTOKk16 (sm_90) / mma.sync on the swizzled tile (sm_80 check
// path).  Split-K over units (uneven splits allowed); escapes corrected from a per-CTA table.
template <int NWG, int TOK, int STAGES, bool HLW, typename OutT>
__global__ void __launch_bounds__(NWG * 128, 1)
wide_kernel(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapA, const uint8_t* __restrict__ Wst,
            const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out, float* __restrict__ ws,
            int* __restrict__ counters, const int2* __restrict__ ptab, int pmax, uint32_t base4,
            int M, int N, int K, int splits, int dist) {
  // No separate producer warp (17 warps would cap registers at 96 per thread: 5 warps on one SM sub-partition):
  // thread 0 issues the stage copies.
  constexpr int NWARP = NWG * 4;
  constexpr int NT = NWG * 128;
  // per warp per 64-k unit: compressed 1536 B, or (HLW, router) BF16 hi tile 2 KB + lo tile 2 KB in fragment order
  constexpr int WB = HLW ? 4096 : 1536;
  constexpr int A_BYTES = NWARP * WB;
  constexpr int B_BYTES = TOK * 128;
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = TOK / 2;
  static_assert(ST_BYTES % 1024 == 0, "stage alignment");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ int s_last;
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t full0 = sbase + STAGES * ST_BYTES, empty0 = full0 + 8 * STAGES;
  int2* ptab_s = reinterpret_cast<int2*>(gbase + STAGES * ST_BYTES + 16 * STAGES);
  __nv_bfloat16* xpatch = reinterpret_cast<__nv_bfloat16*>(ptab_s + pmax);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y, nrb = gridDim.x;
  const int zh = blockIdx.z;                    // token block: rows [zh*TOK, zh*TOK + Mz) of x / out
  const int t0z = zh * TOK;
  const int Mz = min(TOK, M - t0z);
  const int U = K >> 6;
  const int u0 = (int)(((long long)sp * U) / splits);
  const int u1 = (int)(((long long)(sp + 1) * U) / splits);
  const int nst = u1 - u0;
  const int cta = sp * nrb + rb;
  const uint8_t* wsrc = Wst + ((size_t)rb * U + u0) * A_BYTES;

  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + zh * nrb + rb));
  }

  // stage issue (sm_90: thread 0, TMA + one bulk copy; sm_80 check path: warp 0, cp.async)
  auto issue = [&](int i) {
    const int slot = i % STAGES;
    const uint32_t st = sbase + slot * ST_BYTES;
    mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
    tma_load_2d_el(st, &mapB, full0 + 8 * slot, (u0 + i) * 64, t0z);
    if constexpr (HLW) {   // router: BF16 hi and lo tiles [64 rows x 64 k] by TMA (128B swizzle) from [hi | lo]
      tma_load_2d_ef(st + B_BYTES, &mapA, full0 + 8 * slot, (u0 + i) * 64, rb * 64);
      tma_load_2d_ef(st + B_BYTES + 8192, &mapA, full0 + 8 * slot, K + (u0 + i) * 64, rb * 64);
    } else {
      bulk_g2s(st + B_BYTES, wsrc + (size_t)i * A_BYTES, A_BYTES, full0 + 8 * slot);
    }
  };
  const bool producer = tid == 0;
  if (producer) {   // thread 0: barriers are initialized (program order) -> issue before the CTA barrier
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
    if constexpr (HLW) asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");
    for (int i = 0; i < STAGES && i < nst; ++i) issue(i);
  }
  __syncthreads();
  // escape table + the x values it needs -> shared memory (used after the main loop)
  {
    const int2* tab = ptab + (size_t)cta * pmax;
    const int cnt = pmax ? tab[0].x : 0;
    if (pmax) for (int p = tid; p <= cnt; p += NT) ptab_s[p] = tab[p];
    for (int idx = tid; idx < cnt * TOK; idx += NT) {
      const int p = idx / TOK + 1, t = idx - (p - 1) * TOK;
      const int kl = tab[p].x & 0xFFFF;
      xpatch[p * TOK + t] = t < Mz ? x[(size_t)(t0z + t) * K + u0 * 64 + kl] : __float2bfloat16(0.f);
    }
  }

  // ---------------- consumers
  const int g = lane >> 2, t4 = lane & 3;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  uint32_t afrag[2][4];
  for (int i = 0; i < nst; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t st = sbase + slot * ST_BYTES;
    const uint32_t wa = st + B_BYTES + warp * WB + lane * 16;
    if constexpr (HLW) {
      // router: SS-wgmma on the TMA'd hi and lo tiles (no register-sourced operands: the wgmma pipeline stays full)
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgmma_ss<TOK>(acc, make_desc_sw128(st + B_BYTES + j * 32), make_desc_sw128(st + j * 32));
#pragma unroll
      for (int j = 0; j < 4; ++j)
        wgmma_ss<TOK>(acc, make_desc_sw128(st + B_BYTES + 8192 + j * 32), make_desc_sw128(st + j * 32));
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // k-step j: low bytes = 8 B at (j/2)*512 + (j%2)*8, codes = 4 B at 1024 + 4j (per-k-step loads: low pressure)
      uint32_t lw0, lw1, cw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lw0), "=r"(lw1) : "r"(wa + (j >> 1) * 512 + (j & 1) * 8));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cw) : "r"(wa + 1024 + 4 * j));
      uint32_t* af = afrag[j & 1];
      decode8(lw0, lw1, cw, base4, af);
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      wg_fence();
      wgmma_bn<TOK>(acc, af[0], af[1], af[2], af[3], make_desc_sw128(st + j * 32));
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
    }
    }  // !HLW
    // stage i-1's wgmmas are complete (one group in flight) -> its slot can be refilled
    if (i > 0) {
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
      if (producer && i - 1 + STAGES < nst) {
        mbar_wait(empty0 + 8 * ((i - 1) % STAGES), ((i - 1) / STAGES) & 1);
        issue(i - 1 + STAGES);
      }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  // ---------------- exact corrections for escapes (table + x values staged at kernel start)
  named_bar(1, NT);
  {
    const int cnt = pmax ? ptab_s[0].x : 0;
    for (int p = 1; p <= cnt; ++p) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16;
      if ((rl >> 4) != warp) continue;
      const int r16 = rl & 15;
      if (g != (r16 & 7)) continue;
      const float d = __int_as_float(e.y);
      const __nv_bfloat16* xv = xpatch + p * TOK;
      const bool hi = r16 >= 8;
#pragma unroll
      for (int jj = 0; jj < TOK / 8; ++jj) {
        const float v0 = d * __bfloat162float(xv[8 * jj + 2 * t4]);
        const float v1 = d * __bfloat162float(xv[8 * jj + 2 * t4 + 1]);
        if (hi) { acc[4 * jj + 2] += v0; acc[4 * jj + 3] += v1; }
        else { acc[4 * jj] += v0; acc[4 * jj + 1] += v1; }
      }
    }
  }

  const int row_w = rb * (NWARP * 16) + warp * 16;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < TOK / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < Mz) {
        out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < Mz) {
        out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + ((size_t)(zh * nrb + rb) * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  named_bar(1, NT);
  if (tid == 0) {
    // release: every thread's partial (ordered before the CTA barrier) is visible before the count; acquire on the
    // spin makes the other CTAs' partials visible to this CTA after the barrier below
    int old;
    asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(counters + zh * nrb + rb) : "memory");
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      int v;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(counters + zh * nrb + rb) : "memory");
      } while (v - target < 0);
    } else if (s_last) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
  }
  named_bar(1, NT);
  if (!dist && !s_last) return;
  const int j0 = dist ? (int)(((long long)sp * (NACC / 4)) / splits) : 0;
  const int j1 = dist ? (int)(((long long)(sp + 1) * (NACC / 4)) / splits) : NACC / 4;
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)(zh * nrb + rb) * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      const float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      const float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      const float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      const float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s4.x += v0.x + v1.x + v2.x + v3.x; s4.y += v0.y + v1.y + v2.y + v3.y;
      s4.z += v0.z + v1.z + v2.z + v3.z; s4.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      const float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < Mz) {
      out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(s4.x);
      out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(s4.z);
    }
    if (t0 + 1 < Mz) {
      out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(s4.y);
      out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s4.w);
    }
  }
}

template <int NWG, int TOK, int STAGES, bool HLW, typename OutT>
static void launch_wide(const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,
                        at::Tensor& counters, const at::Tensor& ptab, int64_t pmax, int64_t base4,
                        int M, int N, int K, int splits) {
  constexpr int ST_BYTES = NWG * 4 * (HLW ? 4096 : 1536) + TOK * 128;
  const int nz = (M + TOK - 1) / TOK;   // token blocks (same weight stream: concurrent CTAs share it in L2)
  const size_t smem = 1024 + (size_t)STAGES * ST_BYTES + 16 * STAGES + (size_t)pmax * 8 + (size_t)pmax * TOK * 2 + 64;
  auto kern = wide_kernel<NWG, TOK, STAGES, HLW, OutT>;
  int dev = 0;
  cudaGetDevice(&dev);
  static bool attr_done = false;
  if (!attr_done) {
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
    attr_done = true;
  }
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  CUtensorMap mB, mA;
  memset(&mB, 0, sizeof(mB));
  if (major >= 9) mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, TOK);
  mA = mB;
  if (HLW && major >= 9) mA = make_map_2d(Wst.data_ptr(), (uint64_t)Wst.size(0), (uint64_t)Wst.size(1), 64);   // [hi | lo]
  dim3 grid(N / (NWG * 64), splits, nz);
  int nsm = 0, per_sm = 0;
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NWG * 128, smem);
  const int dist = (int)(grid.x * grid.y * grid.z) <= per_sm * nsm ? 1 : 0;
  kern<<<grid, NWG * 128, smem, at::cuda::getCurrentCUDAStream()>>>(
      mB, mA, reinterpret_cast<const uint8_t*>(Wst.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4, M, N, K, splits, dist);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void wide(at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters, at::Tensor ptab,
          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok) {
  const int hl = out.scalar_type() == at::kFloat ? 1 : 0;
  @@WIDE_DISPATCH@@
  TORCH_CHECK(false, "wide: no config");
}
"""


def wgmma_ss_defs(bns):
    out = []
    for bn in bns:
        nacc = bn // 2
        regs = ", ".join(f"%{i}" for i in range(nacc))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
        a, b, p = nacc, nacc + 1, nacc + 2
        out.append(f"""
template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type
wgmma_ss(float* d, uint64_t da, uint64_t db) {{
  asm volatile("{{\\n"
      ".reg .pred p;\\n"
      "setp.ne.b32 p, %{p}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "
      "{{{regs}}}, %{a}, %{b}, p, 1, 1, 0, 0;\\n"
      "}}\\n"
      : {cons}
      : "l"(da), "l"(db), "r"(1));
}}""")
    return "\n".join(out)


CPP_SRC = """
void skinny_tma_a(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
                torch::Tensor ptab, int64_t pmax, int64_t base4,
                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,
                int64_t comp, int64_t nrg, int64_t ks, int64_t dg);
void gemm90(torch::Tensor W, torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as);
void wide(torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, torch::Tensor ptab,
          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok);
void gq(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
        int64_t cl, int64_t nstage);
void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt, int64_t rbase_ptr);
void rgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M);
void sgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t N);
void cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4, int64_t rows, int64_t nth, int64_t rbase_ptr);
void gqx(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
         int64_t cl, int64_t nstage);
void rk(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);
"""

# Weight rows per layer (the full matrices; some routes run on a prefix, e.g.
# the unpooler slice at m <= 8).
WEIGHT_ROWS = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
COMPRESSED_LAYERS = {"qkv_gate", "o", "pooler", "unpooler"}
# At small m the unpooler runs on its first rows only (the slice SGLang scores).
UNPOOLER_SLICE_ROWS = 1024

_ext = None


# ---------------------------------------------------------------------------
# Skinny (TMA) route config
# ---------------------------------------------------------------------------
TMA_CONFIGS = {  # (layer, mt) -> (splits, RG, WS, KS); x chunk M*Kc*2 small, ~128 CTAs; mt 0 = m == 1
    ("pooler", 0): (1, 2, 8, 4), ("pooler", 1): (2, 4, 4, 4), ("pooler", 2): (4, 8, 2, 4), ("pooler", 4): (8, 16, 1, 4),
    ("unpooler", 0): (2, 1, 8, 4), ("unpooler", 1): (2, 1, 8, 4), ("unpooler", 2): (2, 8, 2, 4), ("unpooler", 4): (4, 16, 1, 4),
    ("qkv_gate", 0): (8, 9, 2, 4), ("qkv_gate", 1): (8, 9, 2, 4), ("qkv_gate", 2): (8, 9, 2, 4), ("qkv_gate", 4): (8, 9, 1, 8),
    ("o", 0): (1, 4, 4, 4), ("o", 1): (1, 4, 4, 4), ("o", 2): (1, 4, 4, 4), ("o", 4): (1, 4, 4, 4),
    ("router", 0): (8, 1, 8, 4), ("router", 1): (8, 1, 8, 4), ("router", 2): (8, 1, 8, 4), ("router", 4): (8, 1, 8, 4),
}
USE_WGM = True   # m >= 9 compressed configs with RG % 4 == 0 use RS-wgmma (sm_90)
WGM_SM80_TEST = False  # local check of the wgmma path's data layout (mma.sync emulation on sm_80)


def _tma_nstage(nw, comp, sm90, ks, hl=False):
    """Pipeline stages for a skinny config: as many as fit the smem budget."""
    chunk = (ks // 4) * 1536 if comp else ks * 512 * (2 if hl else 1)
    budget = SM90_SMEM_BUDGET_BYTES if sm90 else SM80_SMEM_BUDGET_BYTES
    return max(TMA_MIN_STAGES, min(TMA_MAX_STAGES, budget // (nw * chunk)))


# alternative skinny configs (more splits -> fewer x bytes per CTA); the prepare()-time autotuner times them
# against the default config and cuBLAS on every scored shape
TMA_ALT = {("pooler", 8): (8, 16, 1, 4), ("pooler", 16): (8, 16, 1, 4), ("unpooler", 1): (8, 4, 1, 4),
           ("unpooler", 8): (8, 4, 1, 4), ("unpooler", 16): (4, 16, 1, 4), ("o", 16): (4, 16, 1, 4),
           ("o", 32): (4, 16, 1, 4)}


def _tma_cfg_items():
    items = [((layer, mtk), cfg) for (layer, mtk), cfg in sorted(TMA_CONFIGS.items())]
    items += [(("alt", layer, m), cfg) for (layer, m), cfg in sorted(TMA_ALT.items())]
    return items


def _tma_srcs(sm90):
    lines = {}
    for key, (splits, rg, wsn, ks) in _tma_cfg_items():
        if key[0] == "alt":
            layer, mtk = key[1], _mt_key(key[2])
        else:
            layer, mtk = key
        mt = max(mtk, 1)
        f32 = layer == "router"
        ot = "float" if f32 else "__nv_bfloat16"
        comp = 0 if f32 else 1
        hl = f32
        ns = _tma_nstage(rg * wsn, comp, sm90, ks, hl)
        if f32 and mt >= 4:
            ns = min(ns, 3)  # x chunk (32 x 1024) + ring must fit in shared memory
        n_cfg = UNPOOLER_SLICE_ROWS if (layer == "unpooler" and mtk <= 1) else WEIGHT_ROWS[layer]
        wgm = bool((sm90 or WGM_SM80_TEST) and comp and USE_WGM and rg % 4 == 0 and mtk >= 2)
        line = (f"if (mt == {mt} && rg == {rg} && wsn == {wsn} && ks == {ks} && comp == {comp} && out_f32 == {str(f32).lower()}) "
                f"{{ launch_tma<{mt}, {rg}, {wsn}, {ks}, {ns}, {str(bool(comp)).lower()}, {str(hl).lower()}, {str(wgm).lower()}, {ot}>(Wp, x, out, ws, "
                f"counters, ptab, pmax, base4, M, N, Kp, Kx, splits, nrg, (int)dg); return; }}")
        lines.setdefault(line, []).append(key)
    return TMA_SRC.replace("@@TMA_DISPATCH@@", "\n  ".join(lines)).replace("@@TMA_NAME@@", "skinny_tma_a")


GEMM_CONFIGS = {  # (layer, bn) -> (nwg, splits, stages); grid = (N / (64 nwg), splits) <= 132 (co-resident)
    ("pooler", 64): (2, 4, 8), ("unpooler", 64): (2, 2, 8), ("qkv_gate", 64): (2, 7, 8), ("o", 64): (2, 2, 8),
    ("router", 64): (2, 32, 8),
    ("pooler", 128): (2, 4, 6), ("unpooler", 128): (2, 2, 6), ("qkv_gate", 128): (2, 7, 6), ("o", 128): (2, 2, 6),
    ("router", 128): (2, 32, 6),
    ("pooler", 256): (2, 4, 4), ("unpooler", 256): (2, 2, 4), ("qkv_gate", 256): (2, 7, 4), ("o", 256): (2, 2, 4),
    ("router", 256): (2, 32, 4),
}


GEMM_DIAG = False   # diagnostic: also time gemm90 variants (TMA-2D A vs contiguous pre-swizzled A) on m 65..256




def _gemm_src(sm90):
    lines = []
    for (layer, bn), (nwg, splits, stages) in sorted(GEMM_CONFIGS.items()):
        f32 = layer == "router"
        ot = "float" if f32 else "__nv_bfloat16"
        for a_s in ((0, 1) if (not f32 and GEMM_DIAG) else (0,)):
            lines.append(f"if (nwg == {nwg} && bn == {bn} && out_f32 == {str(f32).lower()} && as == {a_s}) "
                         f"{{ launch_gemm90<{nwg}, {bn}, {stages}, {str(bool(a_s)).lower()}, {ot}>(W, Wst, x, out, ws, counters, M, N, Kp, Kx, splits); return; }}")
    bns = sorted({bn for (_, bn) in GEMM_CONFIGS})
    return (GEMM_SRC.replace("@@WGMMA_SS_DEFS@@", wgmma_ss_defs(bns))
            .replace("@@GEMM_DISPATCH@@", "\n  ".join(dict.fromkeys(lines))))


GQ_SRC = r"""
// ============================================================================ gq (m 33..256): BF16 weights, SS-wgmma
// One CTA = BM = NWG*64 weight rows x BN tokens: W tile [BM x 64 k] and x tile [BN x 64 k] arrive by TMA (128B
// swizzle) into a ring fed by a producer warp; warpgroup w multiplies rows [64w, 64w+64) of every stage (all share
// the x tile, so x is read from L2 once per BM rows).  CL > 1: a cluster of CL CTAs splits K; ranks > 0 hand their
// accumulators to rank 0 by st.async (completing rank 0's barrier transaction count); rank 0 adds and stores BF16.
template <int BN, int NWG, int NSTAGE, int CL>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
gq_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
          __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int ST = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * ST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, qbar = bars + 16 * NSTAGE;
  float* peer = reinterpret_cast<float*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);   // [CL-1][NWG][NACC][128]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int U = K >> 6;
  const int u0 = (crank * U) / CL, u1 = ((crank + 1) * U) / CL;
  const int nkb = u1 - u0;
  const int xrows = min(M, BN);   // x rows actually loaded (rows >= M of the tile only feed outputs that are dropped)

  if (tid == 0) {
    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    mbar_init(qbar, 1);
    if (CL == 2) mbar_expect_tx(qbar, NWG * 64 * NACC * 4);   // split epilogue: the peer's half of our rows
    else if (CL > 1 && crank == 0) mbar_expect_tx(qbar, (CL - 1) * NWG * NACC * 128 * 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // the first ring of stages goes out right away (no cluster barrier in front of it: a cluster-scope release
    // issued after a copy is in flight waits for it, and the stages only need this CTA's barriers)
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < NSTAGE && i < nkb; ++i) {
      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);
      const int kg = (u0 + i) * 64;
      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);
      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);
    }
  }
  __syncthreads();
  // cluster barrier: arrived here (relaxed: the barrier inits are fenced above), waited on only before remote stores
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  if (warp == NWG * 4) {
    if (lane == 0) {
      for (int i = NSTAGE; i < nkb; ++i) {
        const int slot = i % NSTAGE;
        if (i >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);   // busy wait
        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);
        const int kg = (u0 + i) * 64;
        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  const int wg = warp >> 2, t = tid & 127;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  for (int i = 0; i < nkb; ++i) {
    const int slot = i % NSTAGE;
    mbar_wait_sleep(full0 + 8 * slot, (i / NSTAGE) & 1);
    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    wg_wait<1>();   // the previous stage's group is done: hand its slot back
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  if constexpr (CL <= 2) {
    // CL = 2: rank r finishes rows half r of every warpgroup (warps 2r, 2r+1); the other two warps hand their sums
    // to the peer by st.async (into [wg][warp][lane][NACC + 4]). The kept rows go out through a shared-memory
    // staging tile [wg][token][rows] so that each token's rows are written as contiguous 16-byte chunks.
    constexpr int RS = NACC + 4;
    constexpr int KR = CL == 2 ? 32 : 64;          // kept rows per warpgroup
    const int q = warp & 3;
    const int keep_lo = CL == 2 ? 2 * crank : 0;   // first kept warp of the warpgroup
    const bool keep = CL == 1 || (q >> 1) == crank;
    if (CL == 2 && !keep) {
      const int ql = q & 1;
      const uint32_t rl = (uint32_t)__cvta_generic_to_shared(peer + ((wg * 2 + ql) * 32 + lane) * RS);
      uint32_t rr, qb;
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // the peer's qbar is initialized
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rl), "r"(crank ^ 1));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(qb) : "r"(qbar), "r"(crank ^ 1));
#pragma unroll
      for (int i = 0; i < NACC; i += 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(rr + i * 4), "r"(__float_as_uint(acc[i])), "r"(__float_as_uint(acc[i + 1])),
                        "r"(__float_as_uint(acc[i + 2])), "r"(__float_as_uint(acc[i + 3])), "r"(qb) : "memory");
      return;
    }
    if constexpr (CL == 2) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      mbar_wait_cluster(qbar, 0);
      const float* rv = peer + ((wg * 2 + (q & 1)) * 32 + lane) * RS;
#pragma unroll
      for (int i = 0; i < NACC; i += 4) {
        const float4 p4 = *reinterpret_cast<const float4*>(rv + i);
        acc[i] += p4.x; acc[i + 1] += p4.y; acc[i + 2] += p4.z; acc[i + 3] += p4.w;
      }
    }
    // stage BF16 [wg][token][KR rows] in the idle ring (every warpgroup's ring reads are over: wg_wait<0> above;
    // the TMA writes all landed before the last full-barrier wait)
    if constexpr (NWG > 1) named_bar(1, NWG * (CL == 2 ? 64 : 128));
    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);
    {
      const int g = lane >> 2, t4 = lane & 3;
      const int rk = (q - keep_lo) * 16;   // this warp's first kept row
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const int t0 = 8 * j + 2 * t4;
        __nv_bfloat16* s0 = stg + ((size_t)wg * BN + t0) * KR + rk + g;
        s0[0] = __float2bfloat16_rn(acc[4 * j]);
        s0[8] = __float2bfloat16_rn(acc[4 * j + 2]);
        s0[KR] = __float2bfloat16_rn(acc[4 * j + 1]);
        s0[KR + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
      }
    }
    named_bar(2, NWG * (CL == 2 ? 64 : 128));
    {
      constexpr int CH = KR / 8;               // 16-byte chunks per token row
      const int nkt = NWG * (CL == 2 ? 64 : 128);
      const int kt = (q - keep_lo) * 32 + lane + wg * (CL == 2 ? 64 : 128);
      for (int idx = kt; idx < NWG * BN * CH; idx += nkt) {
        const int c = idx % CH, tt = (idx / CH) % BN, w2 = idx / (CH * BN);
        if (tt < M) {
          const uint4 v = *reinterpret_cast<const uint4*>(stg + ((size_t)w2 * BN + tt) * KR + c * 8);
          *reinterpret_cast<uint4*>(out + (size_t)tt * N + rb * BM + w2 * 64 + (CL == 2 ? crank * 32 : 0) + c * 8) = v;
        }
      }
    }
    return;
  }
}

template <int BN, int NWG, int NSTAGE, int CL>
static void launch_gq(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int ST = BM * 128 + BN * 128;
  const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 +
                      (CL == 2 ? (size_t)NWG * 64 * (BN / 2 + 4) * 4 : (size_t)(CL - 1) * NWG * (BN / 2) * 128 * 4);
  auto kern = gq_kernel<BN, NWG, NSTAGE, CL>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr_done = true;
  }
  CUtensorMap mW = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mX = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)(M < BN ? M : BN));
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if constexpr (CL > 1) {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(N / BM * CL);
    lc.blockDim = dim3(NWG * 128 + 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at_[1];
    at_[0].id = cudaLaunchAttributeClusterDimension;
    at_[0].val.clusterDim.x = CL;
    at_[0].val.clusterDim.y = 1;
    at_[0].val.clusterDim.z = 1;
    lc.attrs = at_;
    lc.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));
  } else {
  }
}

void gq(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
        int64_t cl, int64_t nstage) {
  @@GQ_DISPATCH@@
  TORCH_CHECK(false, "gq: no config");
}
"""

GQ_CONFIGS = {  # (layer, bn) -> (nwg, cl, nstage): BM = 64*nwg rows per CTA, grid = N/BM * cl CTAs (cl-CTA clusters split K)
    # measured on H200 against cuBLAS (graph replay, cold L2): only the pooler shape wins (64 row blocks x 2 K halves)
    ("pooler", 64): (1, 2, 10), ("pooler", 128): (1, 2, 8),
}
USE_GQ = True

GQX_SRC = r"""
// ============================================================================ gqx (m 33..256): BF16 weights, big tiles
// CTA = BM = 64 NWG weight rows x BN tokens over 1/CL of K; a cluster of CL CTAs covers all of K for one row block.
// Ring of TMA'd W [BM x 64] and x [BN x 64] tiles (128B swizzle) fed by a producer warp; warpgroup w runs SS-wgmma
// m64nBN on rows [64w, 64w + 64). Reduction: after every rank's main loop (cluster barrier: every ring is free), each
// rank owns BN/CL tokens; every thread st.async's the other ranks' token blocks of its accumulator fragment into the
// owner's ring space ([src rank][thread][4 JR floats]) and sums the CL-1 incoming copies of its own block.
template <int BN, int NWG, int NSTAGE, int CL>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
gqx_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
           __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int ST = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  constexpr int NTH = NWG * 128;
  constexpr int NB = BN / 8;                 // 8-token blocks of the tile; rank r owns blocks [r NB / CL, (r+1) NB / CL)
  constexpr int JM = (NB + CL - 1) / CL;     // most blocks a rank owns
  static_assert(CL <= NB, "gqx: every rank owns at least one token block");
  static_assert(((NB + CL - 1) / CL) * 8 * BM * 2 <= NSTAGE * ST, "gqx: the BF16 staging tile must fit in the ring");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * ST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, rbar = bars + 16 * NSTAGE;
  // CL > 1: this rank's accumulator fragments [NB][NTH] float4, outside the ring (written right after the main loop)
  float4* frag = reinterpret_cast<float4*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);
  float* recv = reinterpret_cast<float*>(gbase);   // [CL][NTH][4 JM] (the ring, once every rank is done with it)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t crank = 0;
  if constexpr (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const int rb = blockIdx.x / CL;
  const int U = K >> 6;
  const int u0 = ((int)crank * U) / CL, u1 = (((int)crank + 1) * U) / CL;
  const int nkb = u1 - u0;
  const int xrows = min(M, BN);

  if (tid == 0) {
    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    mbar_init(rbar, 1);

    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < NSTAGE && i < nkb; ++i) {
      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);
      const int kg = (u0 + i) * 64;
      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);
      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);
    }
  }
  __syncthreads();

  if (warp == NWG * 4) {   // producer: refills; then joins the cluster barrier
    if (lane == 0) {
      for (int i = NSTAGE; i < nkb; ++i) {
        const int slot = i % NSTAGE;
        mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);   // busy wait: a sleeping producer refills late
        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);
        const int kg = (u0 + i) * 64;
        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) {   // the consumers' two cluster barriers (fragments written, reads done)
      asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
    return;
  }

  const int wg = warp >> 2, t = tid & 127;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  for (int i = 0; i < nkb; ++i) {
    const int slot = i % NSTAGE;
    mbar_wait(full0 + 8 * slot, (i / NSTAGE) & 1);
    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  const int g = lane >> 2, t4 = lane & 3;
  if constexpr (CL > 1) {
    // 1) fragments out right away (own area: no need to wait for the other ranks' main loops), 2) one cluster
    // barrier, 3) the owner of each token block sums the other ranks' copies over DSMEM, stages BF16 [token][64 rows]
    // in its own (free) ring and 4) writes each token's 64 rows as 128 contiguous bytes; 5) exit barrier
#pragma unroll
    for (int j = 0; j < NB; ++j) frag[j * NTH + tid] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    const uint32_t fl = (uint32_t)__cvta_generic_to_shared(frag);
    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);   // [owned tokens][BM rows]
    const int jlo = ((int)crank * NB) / CL, jhi = (((int)crank + 1) * NB) / CL;
    const int rl = wg * 64 + (warp & 3) * 16 + g;   // this thread's first row within the tile
#pragma unroll
    for (int r = 0; r < CL; ++r) {
      if (r != (int)crank) continue;
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        if (j < (r * NB) / CL || j >= ((r + 1) * NB) / CL) continue;
        float4 pv[CL];
#pragma unroll
        for (int r2 = 0; r2 < CL; ++r2) {
          if (r2 == r) continue;
          uint32_t ra;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(fl + (uint32_t)((j * NTH + tid) * 16)), "r"(r2));
          asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                       : "=f"(pv[r2].x), "=f"(pv[r2].y), "=f"(pv[r2].z), "=f"(pv[r2].w) : "r"(ra) : "memory");
        }
        float v0 = acc[4 * j], v1 = acc[4 * j + 1], v2 = acc[4 * j + 2], v3 = acc[4 * j + 3];
#pragma unroll
        for (int r2 = 0; r2 < CL; ++r2) {
          if (r2 == r) continue;
          v0 += pv[r2].x; v1 += pv[r2].y; v2 += pv[r2].z; v3 += pv[r2].w;
        }
        const int tl = 8 * (j - (r * NB) / CL) + 2 * t4;   // token within the owned slice
        stg[tl * BM + rl] = __float2bfloat16_rn(v0);
        stg[tl * BM + rl + 8] = __float2bfloat16_rn(v2);
        stg[(tl + 1) * BM + rl] = __float2bfloat16_rn(v1);
        stg[(tl + 1) * BM + rl + 8] = __float2bfloat16_rn(v3);
      }
    }
    named_bar(1, NTH);
    {
      constexpr int CH = BM / 8;                 // 16-byte chunks per token row
      const int nt = 8 * (jhi - jlo);
      for (int idx = tid; idx < nt * CH; idx += NTH) {
        const int tt = idx / CH, c = idx - tt * CH;
        const int tok = 8 * jlo + tt;
        if (tok < M)
          *reinterpret_cast<uint4*>(out + (size_t)tok * N + rb * BM + c * 8) =
              *reinterpret_cast<const uint4*>(stg + tt * BM + c * 8);
      }
    }
    // nobody leaves while another rank may still read its fragments
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
  }
}

template <int BN, int NWG, int NSTAGE, int CL>
static void launch_gqx(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int ST = BM * 128 + BN * 128;
  const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 + (CL > 1 ? (size_t)(BN / 8) * NWG * 128 * 16 : 0);
  auto kern = gqx_kernel<BN, NWG, NSTAGE, CL>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr_done = true;
  }
  CUtensorMap mW = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mX = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)(M < BN ? M : BN));
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(N / BM * CL);
  lc.blockDim = dim3(NWG * 128 + 32);
  lc.dynamicSmemBytes = smem;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeClusterDimension;
  at_[0].val.clusterDim.x = CL;
  at_[0].val.clusterDim.y = 1;
  at_[0].val.clusterDim.z = 1;
  lc.attrs = at_;
  lc.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));
}

void gqx(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
         int64_t cl, int64_t nstage) {
  @@GQX_DISPATCH@@
  TORCH_CHECK(false, "gqx: no config");
}
"""

GQX_CONFIGS = {  # (layer, bn) -> (nwg, cl, nstage): grid = N / (64 nwg) * cl CTAs
    ("qkv_gate", 128): (1, 3, 8),   # m 33..128: 36 row blocks x 3 K-thirds = 108 CTAs (cuBLAS 16.4 -> 14.0 us at m=128)
}
USE_GQX = True
TORCHT_LAYERS = ("unpooler", "o")   # layers that also get a K-major BF16 copy for the "torchT" (mm(x, W^T)) route


def _gqx_src(sm90):
    lines = []
    for (layer, bn), (nwg, cl, ns) in sorted(GQX_CONFIGS.items()):
        lines.append(f"if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) "
                     f"{{ launch_gqx<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}")
    return GQX_SRC.replace("@@GQX_DISPATCH@@", "\n  ".join(dict.fromkeys(lines)))


def _gqx_bn(m):
    return 128 if m <= 128 else 256


def _run_gq_family(x, layer, m, n, k, state, configs, bn_of_m, method):
    """Run a gq/gqx cluster GEMM: same call shape, different config table and
    entry point (gq = plain BF16 weights, gqx = big tiles)."""
    bn = bn_of_m(m)
    nwg, cl, ns = configs[(layer, bn)]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    getattr(_get_ext(), method)(state["raw"][layer], x, out, m, n, k, bn, nwg, cl, ns)
    return out


def _run_gqx(x, layer, m, n, k, state):
    return _run_gq_family(x, layer, m, n, k, state, GQX_CONFIGS, _gqx_bn, "gqx")



RGEMV_SRC = r"""
// ============================================================================ router GEMV (m = 1): FP32 weights
// read directly (8.4 MB, no hi/lo split), ROWS rows per CTA, 256 threads; thread i owns k = 8i + 2048j (j < 4): every
// weight and x load is issued before the first FMA; warp butterfly then a fixed-order cross-warp sum (deterministic).
template <int ROWS, int MMAX>
__global__ void __launch_bounds__(256) rgemv_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int M, int N) {
  constexpr int K = 8192;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  float4 w[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + j * 2048 + tid * 8);
      w[r][2 * j] = __ldg(p); w[r][2 * j + 1] = __ldg(p + 1);
    }
  float acc[ROWS][MMAX];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int t = 0; t < MMAX; ++t) {
    if (t >= M) break;
    uint4 xv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * K + j * 2048 + tid * 8));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
      float xf[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const float4 a = w[r][2 * j], b = w[r][2 * j + 1];
        float v = acc[r][t];
        v = fmaf(a.x, xf[0], v); v = fmaf(a.y, xf[1], v); v = fmaf(a.z, xf[2], v); v = fmaf(a.w, xf[3], v);
        v = fmaf(b.x, xf[4], v); v = fmaf(b.y, xf[5], v); v = fmaf(b.z, xf[6], v); v = fmaf(b.w, xf[7], v);
        acc[r][t] = v;
      }
    }
  }
  __shared__ float red[ROWS][MMAX][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][t][warp] = v;
    }
  __syncthreads();
  if (tid < ROWS * MMAX) {
    const int r = tid / MMAX, t = tid % MMAX;
    if (t < M) {
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[r][t][q];
      out[(size_t)t * N + r0 + r] = v;
    }
  }
}


// ============================================================================ cgemv (m = 1): 12-bit compressed GEMV
// Lossless planes, row-major: L [N][K] low bytes, C [N][K/2] 4-bit codes (sign | exponent offset from base), byte j of
// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are
// corrected exactly by a dedicated escape warp from a per-CTA table (entry 0 = count; ((row << 16) | k, delta bits)).
// Every weight and x load is issued before the first FMA; fixed-order reductions (deterministic).
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4, const uint8_t* __restrict__ rbase) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * (rbase ? __int_as_float(en.y) : esc_delta((uint32_t)en.y, base4 & 0xFFu));
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
  uint32_t b4r[ROWS];   // bf16-C c23: per-row exponent bases (rbase), else the matrix's base4
#pragma unroll
  for (int r = 0; r < ROWS; ++r) b4r[r] = rbase ? (uint32_t)__ldg(rbase + r0 + r) * 0x01010101u : base4;
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, b4r[r]);         // hi bytes of elements 0..3
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, b4r[r]);  // hi bytes of elements 4..7
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

// bf16-C (Oct 30): the same kernel for qkv_gate's m = 1 instantiation, with a min-blocks launch bound of 4
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32, 4) cgemv_kernel_mb4(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4, const uint8_t* __restrict__ rbase) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * (rbase ? __int_as_float(en.y) : esc_delta((uint32_t)en.y, base4 & 0xFFu));
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
  uint32_t b4r[ROWS];   // bf16-C c23: per-row exponent bases (rbase), else the matrix's base4
#pragma unroll
  for (int r = 0; r < ROWS; ++r) b4r[r] = rbase ? (uint32_t)__ldg(rbase + r0 + r) * 0x01010101u : base4;
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, b4r[r]);         // hi bytes of elements 0..3
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, b4r[r]);  // hi bytes of elements 4..7
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

void cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4,
           int64_t rows, int64_t nth, int64_t rbase_ptr) {
  const int N = out.size(1), K = L.size(1);
  TORCH_CHECK(x.size(0) == 1 && N % rows == 0 && N <= L.size(0), "cgemv: m = 1");
  auto st = at::cuda::getCurrentCUDAStream();
  auto a0 = L.data_ptr<uint8_t>(); auto a1 = C.data_ptr<uint8_t>();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto tp = reinterpret_cast<const int2*>(etab.data_ptr<int>());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const uint32_t b4 = (uint32_t)base4;
  const int pm = (int)pmax;
  const uint8_t* rbp = reinterpret_cast<const uint8_t*>(rbase_ptr);
  if (K == 8192 && rows == 2 && nth == 256) cgemv_kernel_mb4<2, 256, 8192><<<N / 2, 256 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4, rbp);
  else if (K == 1024 && rows == 2 && nth == 64) cgemv_kernel<2, 64, 1024><<<N / 2, 64 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4, rbp);
  else if (K == 4096 && rows == 2 && nth == 128) cgemv_kernel<2, 128, 4096><<<N / 2, 128 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4, rbp);
  else if (K == 8192 && rows == 2 && nth == 512) cgemv_kernel<2, 512, 8192><<<N / 2, 512 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4, rbp);
  else TORCH_CHECK(false, "cgemv: no instantiation for K=", K, " rows=", rows, " nth=", nth);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// BF16 GEMV (the unpooler slice at m = 1: W[:1024] bf16 [1024, 4096]): 4 rows per CTA, 512 threads, thread i owns
// k = 8i (one 16 B load per row and one of x), fixed-order reductions.
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH) sgemv_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    __nv_bfloat16* __restrict__ out) {
  constexpr int PER = K / NTH / 8;
  constexpr int NWARP = NTH / 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  uint4 w[ROWS][PER], xv[PER];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) w[r][j] = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(r0 + r) * K + j * (NTH * 8) + tid * 8));
#pragma unroll
  for (int j = 0; j < PER; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + j * (NTH * 8) + tid * 8));
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat162* hx = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
    float xf[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(hx[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const __nv_bfloat162* hw = reinterpret_cast<const __nv_bfloat162*>(&w[r][j]);
      float v = acc[r];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 a = __bfloat1622float2(hw[e]); v = fmaf(a.x, xf[2 * e], v); v = fmaf(a.y, xf[2 * e + 1], v); }
      acc[r] = v;
    }
  }
  __shared__ float red[ROWS][NWARP];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

void sgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N) {
  TORCH_CHECK(W.size(1) == 4096 && x.size(0) == 1 && N % 4 == 0 && N <= W.size(0), "sgemv: m = 1, K = 4096");
  sgemv_kernel<4, 512, 4096><<<(int)(N / 4), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M) {
  TORCH_CHECK(W.size(1) == 8192 && M == 1, "rgemv: K = 8192, m = 1");
  rgemv_kernel<1, 1><<<(int)W.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      W.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), (int)M,
      (int)W.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def _gq_src(sm90):
    lines = []
    for (layer, bn), (nwg, cl, ns) in sorted(GQ_CONFIGS.items()):
        lines.append(f"if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) "
                     f"{{ launch_gq<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}")
    return GQ_SRC.replace("@@GQ_DISPATCH@@", "\n  ".join(dict.fromkeys(lines)))


def _gq_bn(m):
    return 64 if m <= 64 else 128 if m <= 128 else 256


def _run_gq(x, layer, m, n, k, state):
    return _run_gq_family(x, layer, m, n, k, state, GQ_CONFIGS, _gq_bn, "gq")



WIDE_CONFIGS = {  # (layer, tok, nz) -> (nwg, splits, stages); grid = (N / (64 nwg), splits, nz) <= 132 (co-resident)
    ("pooler", 64, 1): (1, 2, 8), ("unpooler", 64, 1): (1, 1, 8), ("qkv_gate", 64, 1): (1, 3, 8), ("o", 64, 1): (1, 1, 8),
    ("pooler", 128, 1): (1, 2, 7), ("unpooler", 128, 1): (1, 1, 7), ("qkv_gate", 128, 1): (1, 3, 7), ("o", 128, 1): (1, 1, 7),
    ("pooler", 128, 2): (2, 1, 5), ("unpooler", 128, 2): (4, 1, 4), ("qkv_gate", 128, 2): (1, 1, 7), ("o", 128, 2): (4, 1, 4),
    # router: BF16 hi|lo tiles (plain), 64-row blocks
    ("router", 64, 1): (1, 32, 4), ("router", 128, 1): (1, 32, 4), ("router", 128, 2): (1, 16, 4),
}


def _wide_key(m):
    return (64, 1) if m <= 64 else (128, 1) if m <= 128 else (128, 2)


def _wide_src(sm90):
    lines = []
    for (layer, tok, nz), (nwg, splits, stages) in sorted(WIDE_CONFIGS.items()):
        hl = layer == "router"
        ot = "float" if hl else "__nv_bfloat16"
        lines.append(f"if (nwg == {nwg} && tok == {tok} && hl == {int(hl)}) "
                     f"{{ launch_wide<{nwg}, {tok}, {stages}, {str(hl).lower()}, {ot}>(Wst, x, out, ws, counters, ptab, pmax, base4, "
                     f"M, N, K, splits); return; }}")
    return WIDE_SRC.replace("@@WIDE_DISPATCH@@", "\n  ".join(dict.fromkeys(lines)))


RK_SRC = r"""
// ============================================================================ rk: router GEMM, m 33..256 (sm_90)
// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).
// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)
// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.
// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).
// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is
// ORDER-DEPENDENT (run-to-run differences ~1e-7 relative, inside the router tolerance; POD item 6). The output is
// cleared inside the kernel: every CTA's helper warp reads the grid counter of this grid size (generation =
// value / grid: earlier launches' counts are complete and this CTA has not counted yet), clears its slice of out,
// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers'
// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.
#define RK_QS 6
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRKW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RKW_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
               : "l"(da), "l"(db));
}

__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {
  constexpr int BM = 64, BN = 64, NJ = 4, QS = RK_QS;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char rk_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    int target = 0;
    if (lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;
    }
    const int n4 = M * 64;   // float4s in out
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node
        __nanosleep(128);
      }
      rk_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        rk_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);
        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  // consumer warpgroup
  float d[NJ][8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));
      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1's wgmmas are done
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");
  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  rk_mbar_wait(zbar, 0);   // every CTA's slice of out is clear (acquired by the helper warp)
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 rk_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "rk: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};
  CUresult r = rk_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "rk: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
void rk(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {
  const int M = x.size(0);
  TORCH_CHECK(Wc.size(0) == 256 && Wc.size(1) == 16384 && x.size(1) == 8192 && M >= 1 && M <= 256, "rk: shape");
  const int ntt = (M + 63) / 64;
  const int grid = 4 * ntt * (int)S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");
  const CUtensorMap mw = rk_map(Wc.data_ptr(), 256, 16384), mx = rk_map(x.data_ptr(), M, 8192);
  const int smem = 1024 + RK_QS * 24576 + 8 * (2 * RK_QS + 1) + 64;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  rk_kernel<<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mw, mx, out.data_ptr<float>(), M, (int)S, ntt, zc.data_ptr<int>() + ntt);
  C10_CUDA_CHECK(cudaGetLastError());
}
"""


def _rk_src(sm90):
    if sm90:
        return RK_SRC


# ---------------------------------------------------------------------------
# Extension build: everything above is assembled into one CUDA translation
# ---------------------------------------------------------------------------
def _get_ext():
    """Compile everything as one CUDA translation unit with load_inline.

    no_implicit_headers: the CUDA file includes only the ATen headers it needs
    (torch/types.h alone costs ~45 s of nvcc time).
    """
    global _ext
    if _ext is None:
        major, minor = torch.cuda.get_device_capability()
        sm90 = major >= 9
        arch = f"{major}{minor}a" if sm90 else f"{major}{minor}"
        skinny = CUDA_SRC.replace("@@MBAR@@", MBAR_HELPERS).replace("@@BODY@@", WG_HELPERS if sm90 else "")
        rs_defs = wgmma_rs_defs([8, 16, 32, 64, 128]) if sm90 else ""
        # Order matters only in that each route's helpers precede its kernel;
        # every route is self-contained apart from the shared helpers above.
        cuda_src = (skinny + rs_defs + _tma_srcs(sm90) + MAP_SRC + _gemm_src(sm90)
                    + _wide_src(sm90) + _sk2_src(sm90) + _gq_src(sm90) + _gqx_src(sm90)
                    + RGEMV_SRC + _rk_src(sm90))
        _ext = load_inline(
            name=f"bfc_q1mb2_vjxr_f35a41e_{arch}" + (f"_dly{_SK2_DELAY}" if _SK2_DELAY else ""),
            cpp_sources="#include <torch/extension.h>\n" + CPP_SRC,
            cuda_sources=cuda_src,
            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "gqx", "rgemv", "sgemv", "cgemv", "rk"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([f"-DSK2_DELAY_ESC={_SK2_DELAY}"] if _SK2_DELAY else []),
            no_implicit_headers=True,
            verbose=False,
        )
    return _ext


# ---------------------------------------------------------------------------------------------- CUTLASS route (m 129..256)
# CUTLASS 3.x sm90 TMA warp-specialized PINGPONG GEMM, persistent tile scheduler, swap-AB (D^T = W x^T: A = W [N, K]
# row-major, B = x [M, K] as a K x M column-major matrix, D column-major [N, M] = out [M, N] row-major), BF16 in/out,
# FP32 accumulate, tile 128 (W rows) x 64 (tokens) x 64, cluster 1x1. Headers: CUTLASS bundled with flashinfer (in the
# SGLang image). Sweep (pod/cutsweep.py, 54 configs x 8 shapes): it beats cuBLAS only for pooler m=256 (31.3 vs 34.5 us
# raw); a missing header or a failed build just leaves the route out.
CUTLASS_LAYERS = {"pooler"}   # layers that get the CUTLASS candidate (scored m=256 only)
CUTLASS_BUILD_TIMEOUT = 170   # seconds prepare waits for the CUTLASS build (main build ~25 s; prepare's limit is 300 s)
CUTLASS_SRC = r"""
/***************************************************************************************************
 * The GEMM below instantiates NVIDIA CUTLASS 3.x/4.x templates (header-only, compiled from the CUTLASS headers that
 * ship in this image's FlashInfer package; nothing prebuilt is linked). Its type composition follows CUTLASS's Hopper
 * GEMM examples (examples/48_hopper_warp_specialized_gemm, 49_hopper_gemm_with_collective_builder), so it carries
 * CUTLASS's license notice:
 *
 * Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************************************/
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cutlass/cutlass.h>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
using namespace cute;
using EA = cutlass::bfloat16_t; using LA = cutlass::layout::RowMajor;
using EB = cutlass::bfloat16_t; using LB = cutlass::layout::ColumnMajor;
using EC = cutlass::bfloat16_t; using LC = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _64, _64>;
using ClusterShape = Shape<_1, _1, _1>;
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, EC, LC, 8, EC, LC, 8,
    cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using Main = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, 8, EB, LB, 8, float, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, cutlass::gemm::PersistentScheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
int64_t cut_ws(at::Tensor W, at::Tensor x, at::Tensor out) {
  const int M = W.size(0), K = W.size(1), N = x.size(0);
  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(N, K, 1));
  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(M, N, 1));
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
      {reinterpret_cast<EA*>(W.data_ptr()), sA, reinterpret_cast<EB*>(x.data_ptr()), sB},
      {{1.f, 0.f}, reinterpret_cast<EC*>(out.data_ptr()), sC, reinterpret_cast<EC*>(out.data_ptr()), sC}};
  return (int64_t)Gemm::get_workspace_size(args);
}
void cut_gemm(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws) {
  const int M = W.size(0), K = W.size(1), N = x.size(0);
  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(N, K, 1));
  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(M, N, 1));
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
      {reinterpret_cast<EA*>(W.data_ptr()), sA, reinterpret_cast<EB*>(x.data_ptr()), sB},
      {{1.f, 0.f}, reinterpret_cast<EC*>(out.data_ptr()), sC, reinterpret_cast<EC*>(out.data_ptr()), sC}};
  Gemm gemm;
  TORCH_CHECK((size_t)ws.numel() >= Gemm::get_workspace_size(args), "cut_gemm: workspace");
  auto st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess, "cut_gemm: cannot implement");
  TORCH_CHECK(gemm.initialize(args, ws.data_ptr(), st) == cutlass::Status::kSuccess, "cut_gemm: init");
  TORCH_CHECK(gemm.run(st) == cutlass::Status::kSuccess, "cut_gemm: run");
}
"""
_cut_ext = None
_cut_err = None


def _build_cutlass():
    """bf16-C: the public CUTLASS build is removed from this file (its route is never used here)."""
    global _cut_ext, _cut_err
    _cut_ext, _cut_err = None, "removed"


# ---------------------------------------------------------------------------
# Weight preparation (host side, runs in prepare()): fragment orders and the
# lossless 12-bit packing. The packing helpers share _exponent_window /
# _escapes; the per-kernel stream/table builders stay separate because their
# layouts and orderings differ (per-CTA streams vs k-ordered escape tables).
# ---------------------------------------------------------------------------
def _exponent_window(e71):
    """Best EXPONENT_WINDOW-wide window of BF16 exponent bits 7..1 for a matrix.

    Returns (base, offset): ``base`` is the window's lowest exponent, and
    ``offset`` is each weight's exponent clamped into [0, EXPONENT_WINDOW).
    The window is chosen to cover the most weights, so the fewest weights
    need exact correction as escapes.
    """
    hist = torch.bincount(e71.flatten(), minlength=EXPONENT_VALUES)
    win = torch.stack(
        [hist[b:b + EXPONENT_WINDOW].sum() for b in range(EXPONENT_VALUES - EXPONENT_WINDOW + 1)]
    )
    base = int(win.argmax())
    return base, (e71 - base).clamp(0, EXPONENT_WINDOW - 1)


def _escapes(e71, base):
    """Weights whose exponent falls outside [base, base + EXPONENT_WINDOW)."""
    return (e71 < base) | (e71 > base + EXPONENT_WINDOW - 1)


def pack_fragments(w: torch.Tensor) -> torch.Tensor:
    """W [N, K] bf16 -> [N/16, K/16, 32 lanes, 8] in mma.m16n8k16 A-fragment order."""
    n, k = w.shape
    t = w.view(n // 16, 2, 8, k // 16, 2, 4, 2)  # [rg, hr, g, s, hk, t, e]: row = hr*8+g, col = hk*8+2t+e
    t = t.permute(0, 3, 2, 5, 4, 1, 6)  # [rg, s, g, t, hk, hr, e]
    return t.contiguous().view(n // 16, k // 16, 32, 8)


def pack_compressed(w: torch.Tensor):
    """Lossless 12-bit packing of BF16 W [N, K].  Returns None if the matrix doesn't suit it."""
    n, k = w.shape
    if n % 16 or k % 64:
        return None
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8                  # sign | exponent bits 7..1
    e71 = hi & 0x7F
    base, o = _exponent_window(e71)
    code = ((hi >> 7) << 3) | o
    dec_hi = ((hi >> 7) << 7) | (base + o)
    dec = ((dec_hi << 8) | (bits & 0xFF)).to(torch.int16).view(torch.bfloat16)
    esc = _escapes(e71, base)
    n_esc = int(esc.sum())
    if n_esc > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    rows, cols = esc.nonzero(as_tuple=True)
    wtrue = w[rows, cols].float()
    wdec = dec[rows, cols].float()
    delta = wtrue - wdec
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    # fragment order for low bytes and codes: [rg, s, lane, 8]
    lo_f = pack_fragments((bits & 0xFF).to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xFF
    cd_f = pack_fragments(code.to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xF
    nrg, S = n // 16, k // 16
    lo_f = lo_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)   # [rg, u, ks, lane, 8]
    cd_f = cd_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
    # parts 0,1: lane's low bytes for k-steps (0,1) and (2,3) -> [rg, u, 2, lane, 16]
    lo_p = lo_f.view(nrg, S // 4, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrg, S // 4, 2, 32, 16)
    # part 2: word i (k-step i): byte b = code[8i + b] | code[8i + 4 + b] << 4
    cw = (cd_f[..., 0:4] | (cd_f[..., 4:8] << 4))           # [rg, u, ks, lane, 4]
    cw = cw.permute(0, 1, 3, 2, 4).reshape(nrg, S // 4, 1, 32, 16)
    packed = torch.cat([lo_p, cw], dim=2).transpose(0, 1).contiguous()  # [u, rg, 3, lane, 16]
    order = torch.argsort(rows * k + cols)
    rows, cols, delta = rows[order], cols[order], delta[order]
    rg_idx = rows // 16
    poff = torch.zeros(nrg + 1, dtype=torch.int32, device=w.device)
    poff[1:] = torch.cumsum(torch.bincount(rg_idx, minlength=nrg), 0).to(torch.int32)
    return {
        "packed": packed,
        "base4": base * BASE4_REPLICATE,
        "poff": poff,
        "pk": cols.to(torch.int32).contiguous(),
        "pr": (rows % 16).to(torch.int32).contiguous(),
        "pd": delta.to(torch.float32).contiguous(),
        "n_esc": n_esc,
    }


def build_patch_table(c, n_cfg, k, splits, rg):
    """Per-CTA exact-correction table for a (splits, RG) decomposition over the first n_cfg rows:
    int2 [num_ctas][pmax]; entry 0 = (count, 0); entries = ((row_local << 16) | k_local, delta bits)."""
    dev = c["pk"].device
    rows_cta = rg * 16
    nrb = n_cfg // rows_cta
    nunits = k // 64
    poff = c["poff"].long()
    nrg_all = poff.numel() - 1
    rgi = torch.repeat_interleave(torch.arange(nrg_all, device=dev), poff[1:] - poff[:-1])
    rows = rgi * 16 + c["pr"].long()
    cols = c["pk"].long()
    keep = rows < n_cfg
    rows, cols, delta = rows[keep], cols[keep], c["pd"][keep]
    unit = cols // 64
    spl = ((unit + 1) * splits + nunits - 1) // nunits - 1          # split owning this 64-k unit
    k_start = (spl * nunits // splits) * 64
    cta = spl * nrb + rows // rows_cta
    ncta = nrb * splits
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta, stable=True)
    cta, rows, cols, delta, k_start = cta[order], rows[order], cols[order], delta[order], k_start[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % rows_cta) << 16) | (cols - k_start)).to(torch.int32)
    tab[cta, slot, 1] = delta.contiguous().view(torch.int32)
    return tab.contiguous(), pmax


def build_stream(src, comp, n_cfg, k, splits, rg, wsn, ks):
    """Per-CTA contiguous weight stream for a (splits, RG, WS, KS) decomposition of the first n_cfg rows.
    WS > 1: [cta = sp * nrb + rb][stage][warp][chunk].  WS == 1: [rb][stage over all K][warp][chunk] (independent of
    splits; a CTA reads its contiguous stage range).  src: compressed [nrg, K/64, 3, 32, 16] uint8 or uncompressed
    fragments [nrg, K/16, 32, 8] bf16."""
    dev = src.device
    nw = rg * wsn
    nrb = (n_cfg // 16) // rg
    ar = lambda n: torch.arange(n, device=dev)
    if wsn == 1:
        s_all = (k // 16) // ks
        rb = ar(nrb).view(-1, 1, 1, 1)
        st = ar(s_all).view(1, -1, 1, 1)
        w = ar(nw).view(1, 1, -1, 1)
        rg_idx = rb * rg + w
        if comp:
            u_idx = st * (ks // 4) + ar(ks // 4).view(1, 1, 1, -1)
            return src[rg_idx, u_idx].contiguous()
        s_idx = st * ks + ar(ks).view(1, 1, 1, -1)
        return src[rg_idx, s_idx].contiguous()
    kc = k // splits
    ns = kc // (16 * wsn)
    nst = ns // ks
    sp = ar(splits).view(-1, 1, 1, 1, 1)
    rb = ar(nrb).view(1, -1, 1, 1, 1)
    st = ar(nst).view(1, 1, -1, 1, 1)
    w = ar(nw).view(1, 1, 1, -1, 1)
    rg_idx = rb * rg + w % rg
    if comp:
        ku = ar(ks // 4).view(1, 1, 1, 1, -1)
        u_idx = sp * (kc // 64) + (w // rg) * (ns // 4) + st * (ks // 4) + ku
        out = src[rg_idx, u_idx]
    else:
        j = ar(ks).view(1, 1, 1, 1, -1)
        s_idx = sp * (kc // 16) + (w // rg) * ns + st * ks + j
        out = src[rg_idx, s_idx]
    return out.contiguous()


# ---------------------------------------------------------------- sk2: m <= 32, swapped operands, no cross-CTA reduction
SK2_CONFIGS = [  # (name, layer, n_rows, R rows/CTA, NT, NWR, WSK, UPW, NACC, CL); a name ending in _rNNN caps the ring at NNN KB
    ('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1),
    ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1),
    ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1),
    ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1),
    ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
    ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3),
    ('slice8_r192', 'unpooler', UNPOOLER_SLICE_ROWS, 8, 1, 1, 8, 2, 2, 1),
    ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
    # okc_tune (14173ac4) retimed winners, Oct 25 12:30 (search-harness ratios vs production in brackets); pair.py both
    # orders: pooler16 -0.43, unpooler16 -0.60, o16 -0.15, qkv8 -0.12, qkv16 -0.08 us (pooler32 r160 / o32 r88: no gain)
    ('pooler16t_r192', 'pooler', 4096, 32, 2, 2, 2, 4, 1, 1),      # tokr16 [0.973 vs 1.0]
    ('unpooler16t_r72', 'unpooler', 8192, 32, 2, 2, 2, 2, 1, 1),   # tokr16 [0.961 vs 0.969]
    ('qkv8t_r144', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),         # tokr8 [0.969 vs 0.979]
    ('qkv16t_r200', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),        # tokr16 [0.985 vs 0.994]
    ('o16t_r68', 'o', 8192, 32, 2, 2, 1, 4, 2, 1),                  # tokr16 [0.937 vs 0.957]
]
SK2_PICK = {  # (layer, tokr) -> config name
    ('o', 8): 'o8h_r88',
    ('o', 16): 'o16t_r68',
    ('o', 32): 'o32h_r100',
    ('pooler', 8): 'pooler8h_r72',
    ('pooler', 16): 'pooler16t_r192',
    ('pooler', 32): 'pooler32_r144',
    ('qkv_gate', 8): 'qkv8t_r144',
    ('qkv_gate', 16): 'qkv16t_r200',
    ('qkv_gate', 32): 'qkv32_r208',
    ('router', 8): 'router',
    ('router', 16): 'router',
    ('router', 32): 'router',
    ('unpooler', 8): 'slice8_r192',
    ('unpooler', 16): 'unpooler16t_r72',
    ('unpooler', 32): 'unpooler32_r144',
}
SK2_K = {"pooler": 8192, "unpooler": 4096, "o": 1024, "qkv_gate": 8192, "router": 8192}
USE_SK2 = True
WIDE_BF16 = False  # the wide (RS-wgmma) kernel never beats cuBLAS for BF16 m 33..256


def _sk2_name(layer, m):
    return SK2_PICK[(layer, _sk2_tokr(m))]


def _sk2_tokr(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32


def _sk2_geom(cfg, tokr):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    hl = layer == "router"
    tu = 2048 if hl else 768
    ups = WSK * UPW
    wby = NWR * WSK * UPW * NT * tu
    xby = ups * tokr * 128
    sst = (xby + wby + 1023) // 1024 * 1024
    nst = -(-(SK2_K[layer] // (ups * 64)) // CL)   # (the largest rank's stages)
    mt = 2 if tokr == 32 else 1
    toks = 16 * mt
    cp = R + 1
    nesc = 4 if not hl else 1   # (3 when the ring has 3 stages; sized for 4 here)
    rp = R + ((40 - (R % 32)) % 32)
    # everything but the ring: alignment pad, barriers, corrections, peer sums, escape table (<= 64 entries), zero row
    extra = (1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0)
             + 64 * 8 + 128)
    cap_kb = SK2_DEFAULT_RING_CAP_KB
    tail = name.rsplit("_r", 1)
    if len(tail) == 2 and tail[1].isdigit():
        cap_kb = int(tail[1])
    ring = min(cap_kb * 1024, SK2_RING_SMEM_BUDGET_BYTES - extra)
    nstage = max(SK2_MIN_STAGES, min(SK2_MAX_STAGES, nst, ring // sst))
    return hl, nstage


def _sk2_src(sm90):
    lines = []
    for ci, cfg in enumerate(SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        for tokr in (8, 16, 32):
            if SK2_PICK.get((layer, tokr)) != name:
                continue
            hl, nstage = _sk2_geom(cfg, tokr)
            mt = 2 if tokr == 32 else 1
            ot = "float" if hl else "__nv_bfloat16"
            lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
                         f"{str(not hl).lower()}, {str(hl).lower()}, {1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg, reinterpret_cast<const uint8_t*>(rbase_ptr)); return; }}")
    return SK2_SRC.replace("@@SK2_DISPATCH@@", "\n  ".join(lines))


def sk2_tileunits(w):
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)          # [tile, g, unit, j, h, t, p]: k = 64u + 16j + 8h + 2t + p
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def sk2_compress(w):
    """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes, lane-major,
    then 256 B of 4-bit codes) + escapes (row, k, delta) that the kernel corrects exactly.  Returns None if unsuitable."""
    n, k = w.shape
    tu = sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    low = bits & 0xFF
    e71 = hi & 0x7F
    sign = hi >> 7
    base, o = _exponent_window(e71)
    code = (sign << 3) | o
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = n // 8, k // 64
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | (c8[..., 4:8] << 4)
    w1 = c8[..., 8:12] | (c8[..., 12:16] << 4)
    codes = torch.cat([w0, w1], dim=-1)                  # [T, U, 32, 8]
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()                                   # [E, 4]: tile, unit, lane, v
    dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).contiguous()   # the original BF16 weights
    return {"packed": packed, "base4": base * BASE4_REPLICATE, "rows": rows, "cols": cols, "wbits": wbits}


CG_CONFIGS = {"qkv_gate": (2, 256), "o": (2, 64), "unpooler": (2, 128), "pooler": (2, 512)}   # layer -> (rows per CTA, threads); m = 1
# (v137: pooler m=1 cgemv 2x512 measured -0.34 us vs sk2; 2x256 ties sk2, 4/8 rows or 1 row lose)


def cg_compress(w, rows_per_cta):
    """Row-major 12-bit planes for cgemv (lossless; escapes corrected exactly from a per-CTA table)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base, o = _exponent_window(e71)
    code = ((sign << 3) | o).to(torch.uint8)
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    rows, cols = esc.nonzero(as_tuple=True)          # row-major order
    dec = ((((sign[rows, cols] << 7) | (base + o[rows, cols])) << 8) | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not bool(((dec + delta) == wtrue).all()):
        return None
    ncta = n // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
    tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)   # the original BF16 weights; the kernel forms the correction
    return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": base * BASE4_REPLICATE}


def sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
    """Stage-major stream [stage][cta][warp][unit][tile][bytes] for the first n_cfg rows."""
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + (w // WSK) * NT + nt
    unit = s * ups + (w % WSK) * UPW + uu
    return tub[tile, unit].contiguous()


SK2_BALANCE = True   # v135: deal 4-row groups to sk2 row blocks so every block carries ~the same number of escapes
SK2_BALANCE_LAYERS = {"qkv_gate"}   # v136: only where it measured a gain (qkv m=8/16 -0.5 us; o/unpooler m=32 lost)


def sk2_balance_perm(w, n_rows, R):
    """Row order for R-row sk2 blocks over the first n_rows rows of w: rows sorted by escape count and snake-dealt, so
    every block holds ~the same number of escapes (the escape warps' work sets the CTA tail). perm[p] = original row."""
    wl = w[:n_rows]
    bits = wl.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e71 = (bits >> 8) & 0x7F
    base, _ = _exponent_window(e71)
    cnt = _escapes(e71, base).sum(1)
    # 4-row groups are dealt (keeps 4-column output groups contiguous: vector stores in the epilogue)
    G4 = 4
    tcnt = cnt.view(n_rows // G4, G4).sum(1)
    order = torch.argsort(tcnt, descending=True, stable=True)
    TB = R // G4                                   # groups per block
    nb = n_rows // R
    i = torch.arange(n_rows // G4, device=w.device)
    rnd, pos = i // nb, i % nb
    blk = torch.where(rnd % 2 == 0, pos, nb - 1 - pos)
    tperm = torch.empty(n_rows // G4, dtype=torch.long, device=w.device)
    tperm[blk * TB + rnd] = order
    return (tperm.view(-1, 1) * G4 + torch.arange(G4, device=w.device).view(1, G4)).reshape(-1)


def sk2_table_add_perm(tab, pmax, perm, R):
    """Append each CTA's row map (R int32 output columns) after its escapes; entry 0 .y = the map's int2 offset."""
    ncta = tab.shape[0]
    pm2 = pmax + R // 2
    pm2 += pm2 % 2
    out = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
    out[:, :pmax] = tab
    out[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
    out[:, 0, 1] = pmax
    return out.contiguous(), pm2


def sk2_table(comp, n_cfg, R):
    """Per-CTA escape table int2 [ncta][pmax]: entry 0 = (count, 0); entries ((row_local << 16) | k, the escaped weight's
    original BF16 bits); the kernel forms the exact correction (w - decode(w)) itself."""
    dev = comp["rows"].device
    rows, cols, delta = comp["rows"], comp["cols"], comp["wbits"]
    keep = rows < n_cfg
    rows, cols, delta = rows[keep], cols[keep], delta[keep]
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())   # per CTA in k order (the kernel walks K once)
    cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return tab.contiguous(), pmax


def sk2_prepare(weights, state):
    state["sk2"] = {}
    dev = weights["o"].device
    shared = {}
    for ci, cfg in enumerate(SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        w = weights[layer]
        if layer == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            T, U = w.shape[0] // 8, w.shape[1] // 64
            tub = torch.cat([sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024),
                             sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
            stream = sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
            tab, pmax, b4 = state["dummy"], 0, 0
        else:
            perm = None
            if SK2_BALANCE and CL == 1 and layer in SK2_BALANCE_LAYERS:
                pkey = (layer, n_rows, R)
                bal = state.setdefault("sk2_bal", {})
                if pkey not in bal:
                    pr = sk2_balance_perm(w, n_rows, R)
                    bal[pkey] = (pr, sk2_compress(w[:n_rows][pr].contiguous()))
                perm, comp = bal[pkey]
                if comp is None:
                    perm = None
            if perm is None:
                comp = state.setdefault("sk2_comp", {}).get(layer)
                if comp is None:
                    comp = sk2_compress(w.contiguous())
                    state["sk2_comp"][layer] = comp
            if comp is None:
                continue
            lkey = (layer, n_rows, R, NT, NWR, WSK, UPW, perm is not None)   # configs differing only in NACC / ring depth share a stream
            if lkey not in shared:
                tab, pmax = sk2_table(comp, n_rows, R)
                if perm is not None:
                    tab, pmax = sk2_table_add_perm(tab, pmax, perm, R)
                shared[lkey] = (sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW), tab, pmax)
            stream, tab, pmax = shared[lkey]
            b4 = comp["base4"]
        state["sk2"][name] = (ci, stream, tab, pmax, b4, n_rows)
    state.pop("sk2_comp", None)
    state.pop("sk2_bal", None)


def _run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
    name = _sk2_name(layer, m)
    ci, stream, tab, pmax, b4, n_rows, *rb = state["sk2"][name]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    _get_ext().sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _sk2_tokr(m), dg, state["dummy"] if dbg is None else dbg,
                   rb[0].data_ptr() if rb and rb[0] is not None else 0)
    return out


def _mt_key(m):
    return 0 if m == 1 else 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 8


# ---------------------------------------------------------------------------
# prepare(): build every weight layout once into `state`. The CUTLASS
# extension builds on a background thread while the weights are compressed.
# ---------------------------------------------------------------------------
def _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg):
    """Ensure one skinny decomposition's prepared inputs exist in ``state``:
    the per-CTA weight stream, its split-K counter, and (compressed only) its
    per-CTA escape table. Idempotent: shared decompositions are built once."""
    key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
    if key not in state["streams"]:
        state["streams"][key] = build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
    ckey = (name, splits, rgc, wsn, ks, n_cfg)
    if ckey not in state["cnt"]:
        state["cnt"][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)  # per-config counters
    if comp and (name, splits, rgc, n_cfg) not in state["tabs"]:
        state["tabs"][(name, splits, rgc, n_cfg)] = build_patch_table(c, n_cfg, kk, splits, rgc)


def prepare(weights):
    _get_ext()  # compile now, so a build failure surfaces in prepare(), not mid-run
    cut_thread = None   # bf16-C: the public CUTLASS background build is removed from this file
    dev = weights["qkv_gate"].device
    sm90_ = torch.cuda.get_device_capability()[0] >= 9
    # on sm_90 the sk2 kernels replace the older skinny kernels and the BF16 wide kernel (never faster than cuBLAS)
    old_paths = not (sm90_ and USE_SK2)
    state = {"raw": {}, "cnt": {}, "comp": {}, "mid_cnt": {}, "streams": {}, "tabs": {}, "base4": {}}
    state["dummy"] = torch.zeros(2, dtype=torch.int32, device=dev)
    # split-K partials: kernels run one at a time, so every layer shares one workspace
    ws_floats = 0
    for (lname, mtk), (splits, rgc, wsn, ks) in TMA_CONFIGS.items():
        mmax = {0: 1, 1: 8, 2: 16, 4: 32, 8: 64}[mtk]
        ws_floats = max(ws_floats, splits * mmax * WEIGHT_ROWS[lname])
    for (lname, mm), (splits, rgc, wsn, ks) in TMA_ALT.items():
        ws_floats = max(ws_floats, splits * mm * WEIGHT_ROWS[lname])
    state["ws_shared"] = torch.empty(ws_floats, dtype=torch.float32, device=dev)
    gemm_floats = 0
    for (lname, bn), (nwg, splits, stages) in GEMM_CONFIGS.items():
        gemm_floats = max(gemm_floats, (WEIGHT_ROWS[lname] // (64 * nwg)) * splits * (nwg * 128) * (bn // 2))
    for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
        gemm_floats = max(gemm_floats, nz * (WEIGHT_ROWS[lname] // (64 * nwg)) * splits * (nwg * 64) * tok)
    state["mid_ws_shared"] = torch.empty(gemm_floats, dtype=torch.float32, device=dev)
    for name, w in weights.items():
        if name == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["router_hi_t"] = hi.t().contiguous()
            state["router_f32"] = w.float().contiguous()   # the router GEMV (m = 1) reads the FP32 weights as given
            state["router_lo_t"] = lo.t().contiguous()
            state["router_cat"] = torch.cat([hi, lo], dim=1).contiguous()   # gemm90 fallback (m 33..256), rk
            state["rk_zc"] = torch.zeros(8, dtype=torch.int32, device=w.device)   # rk: grid counters, one per token-tile count
            # hi and lo tiles of the same k-step back to back: [rg, s, 2, 32, 8]
            src = torch.stack([pack_fragments(hi), pack_fragments(lo)], dim=2).contiguous()
            comp, kk = False, w.shape[1]
            c = None
            # wide kernel stream: [rb][unit][warp][hi 4 k-steps x 512 B | lo 4 k-steps x 512 B], 64-row blocks
            nrg_r = w.shape[0] // 16
            u_all = w.shape[1] // 64
            t = src.view(nrg_r, u_all, 4, 2, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous()   # [rg, u, hl, 4, 32, 8]
            nwg_r = WIDE_CONFIGS[("router", 128, 1)][0]
            t = t.view(nrg_r // (4 * nwg_r), 4 * nwg_r, u_all, 2 * 4 * 32 * 8).permute(0, 2, 1, 3).contiguous()
            del t
            for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
                if lname == "router":
                    state["cnt"][("router", "wide", tok, nz)] = torch.zeros(w.shape[0] // 16, dtype=torch.int32, device=dev)
        else:
            w = w.contiguous()
            state["raw"][name] = w
            if name in CG_CONFIGS:
                wc = w[:UNPOOLER_SLICE_ROWS] if name == "unpooler" else w   # the unpooler at m = 1 is the slice
                cg = cg_compress(wc.contiguous(), CG_CONFIGS[name][0])
                if cg is not None:
                    state.setdefault("cg", {})[name] = cg
            if name in TORCHT_LAYERS and sm90_:
                state.setdefault("rawT", {})[name] = w.t().contiguous()
            c = pack_compressed(w) if name in COMPRESSED_LAYERS else None
            if c is not None:
                src, comp = c["packed"].transpose(0, 1).contiguous(), True  # [rg, u, 3, 32, 16]
                state["base4"][name] = c["base4"]
                del c["packed"]
            else:
                src, comp = pack_fragments(w), False
            kk = w.shape[1]
        n = w.shape[0]
        state["comp"][name] = comp
        for (lname, mtk), (splits, rgc, wsn, ks) in TMA_CONFIGS.items():
            if lname != name or not old_paths:
                continue
            n_cfg = UNPOOLER_SLICE_ROWS if (name == "unpooler" and mtk <= 1) else n
            _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg)
        if comp and old_paths:
            for (lname, mm), (splits, rgc, wsn, ks) in TMA_ALT.items():
                if lname != name:
                    continue
                n_cfg = UNPOOLER_SLICE_ROWS if (name == "unpooler" and mm <= 8) else n
                _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg)
        for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
            if lname != name or not comp or not (old_paths or WIDE_BF16):   # unused on sm_90 (cuBLAS / gq / gqx)
                continue
            rgc = 4 * nwg
            key = (name, 0, rgc, 1, 4, n)
            if key not in state["streams"]:
                state["streams"][key] = build_stream(src, comp, n, kk, splits, rgc, 1, 4)
            if (name, splits, rgc, n) not in state["tabs"]:
                state["tabs"][(name, splits, rgc, n)] = build_patch_table(c, n, kk, splits, rgc)
            state["cnt"][(name, "wide", tok, nz)] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
        del src
        state["mid_cnt"][name] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
    state["sm90"] = sm90_
    state["nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count   # rk: one resident CTA per SM
    state["old_paths"] = old_paths
    sk2_prepare(weights, state)
    if cut_thread is not None:
        cut_thread.join(timeout=CUTLASS_BUILD_TIMEOUT)   # ~70-80 s on an H200 pod; never let it threaten prepare's limit
        if cut_thread.is_alive():
            print(f"[okc] CUTLASS route off: build still running after {CUTLASS_BUILD_TIMEOUT} s", file=sys.stderr)
    if _cut_ext is not None and (cut_thread is None or not cut_thread.is_alive()):
        # Persistent scheduler workspace: a few KB at most, sized with headroom.
        state["cut_ws"] = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)
        state["cut_layers"] = set(CUTLASS_LAYERS) & set(state["raw"])
    elif _cut_err is not None:
        print(f"[okc] CUTLASS route off: {_cut_err}", file=sys.stderr)
    _selftest(weights, state)
    _autotune(weights, state)
    torch.cuda.empty_cache()
    return state


# ---------------------------------------------------------------------------
# Routing, selftest, autotune. The static route maps (layer, m) to a family;
# _candidates adds the autotuner alternatives; _autotune times them as CUDA
# graph replays from a cold L2 and keeps the fastest per (layer, m) in
# state["choice"]. An untuned m in _nearby_choice takes its bucket's choice.
# ---------------------------------------------------------------------------
# Which implementation runs a (layer, m): "skinny" (TMA-streamed tensor-core GEMV, m <= 32),
# "gemm" (TMA + wgmma split-K GEMM, sm_90, m <= 256) or "torch" (cuBLAS, as SGLang).
ROUTE_BF16 = [(32, "skinny"), (256, "wide")]
WIDE_SM80_TEST = False  # local check of the wide kernel's sm_80 path
ROUTE_ROUTER = [(32, "skinny"), (256, "wide")]


def _route(layer, m, sm90):
    for mmax, r in (ROUTE_ROUTER if layer == "router" else ROUTE_BF16):
        if m <= mmax:
            return r
    return "torch"


USE_RK = True   # v141: router m 33..256 candidate 'rk' (order-dependent FP32 adds; stress compares it by tolerance)


def _route_key(layer, m, route):
    if route == "sk2":
        return (layer, route, _sk2_name(layer, m), _sk2_tokr(m))
    if route == "skinny":
        return (layer, route, _mt_key(m))
    if route == "wide":
        return (layer, route) + _wide_key(m)
    if route == "rk":
        return (layer, route, (m + 63) // 64)
    return (layer, route, 64 if m <= 64 else 128 if m <= 128 else 256)


SELFTEST_M = (1, 8, 16, 32, 33, 128, 200, 256)


def _selftest(weights, state):
    """Run every custom path once on a random input against an FP64 reference; disable (-> cuBLAS) any path that
    does not match.  Guards against a kernel that misbehaves on a GPU this file was not tested on."""
    state["disabled"] = set()
    g = torch.Generator(device=weights["o"].device)
    g.manual_seed(SELFTEST_SEED)
    for layer, w in weights.items():
        n, k = w.shape
        for m in SELFTEST_M:
            nn = UNPOOLER_SLICE_ROWS if (layer == "unpooler" and m <= 8) else n
            x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
            ref = x.double() @ w[:nn].double().T
            if layer != "router":
                ref = ref.to(torch.bfloat16).double()
            tol = 2e-5 if layer == "router" else 5e-3
            for ch in _candidates(layer, m, state):
                if ch[0] == "torch":
                    continue
                key = (("skinny_alt", layer, m) if (ch[0] == "skinny" and ch[2][0] == "alt")
                       else _route_key(layer, m, ch[0]))
                try:
                    out = _run(ch, x, layer, m, nn, k, state).double()
                    torch.cuda.synchronize()
                    err = ((out - ref).norm() / ref.norm()).item()
                except RuntimeError as e:  # launch failure -> fall back
                    err = float("inf")
                    print(f"[okc] selftest {layer} m={m} {ch[0]}: {e}", file=sys.stderr)
                if not err < tol:
                    state["disabled"].add(key)
                    print(f"[okc] selftest {layer} m={m} {ch[0]}: rel err {err:.3e} -> disabled", file=sys.stderr)


# ---------------------------------------------------------------------------
# Running one projection: each _run_* allocates a fresh output and launches
# one route. Nothing is cached across calls.
# ---------------------------------------------------------------------------
def _run_skinny(x, layer, m, n, k, state, cfg, tu_key, dg=0):
    splits, rg, wsn, ks = cfg
    mtk = _mt_key(m)
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    stream = state["streams"][(layer, 0 if wsn == 1 else splits, rg, wsn, ks, n)]
    cnt = state["cnt"][(layer, splits, rg, wsn, ks, n)]
    fn = _get_ext().skinny_tma_a
    if state["comp"][layer]:
        tab, pmax = state["tabs"][(layer, splits, rg, n)]
        fn(stream, x, out, state["ws_shared"], cnt, tab, pmax, state["base4"][layer], m, n, k, k, splits,
           max(mtk, 1), rg, wsn, 1, WEIGHT_ROWS[layer] // 16, ks, dg)
    else:
        # Uncompressed: no escapes, so the patch table is the dummy and
        # pmax/base4 are 0 (the kernel skips exact correction).
        fn(stream, x, out, state["ws_shared"], cnt, state["dummy"], 2, 0, m, n, k, k, splits,
           max(mtk, 1), rg, wsn, 0, WEIGHT_ROWS[layer] // 16, ks, dg)
    return out


def _run_wide(x, layer, m, n, k, state):
    tok, nz = _wide_key(m)
    nwg, splits, _ = WIDE_CONFIGS[(layer, tok, nz)]
    rgc = 4 * nwg
    if layer == "router":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        tab, pmax, b4 = state["dummy"], 0, 0
    else:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        (tab, pmax), b4 = state["tabs"][(layer, splits, rgc, n)], state["base4"][layer]
    wst = state["router_cat"] if layer == "router" else state["streams"][(layer, 0, rgc, 1, 4, n)]
    _get_ext().wide(wst, x, out, state["mid_ws_shared"],
                    state["cnt"][(layer, "wide", tok, nz)], tab, pmax, b4, m, n, k, splits, nwg, tok)
    return out


def _run_gemm(x, layer, m, n, k, state):
    bn = 64 if m <= 64 else 128 if m <= 128 else 256
    nwg, splits, _ = GEMM_CONFIGS[(layer, bn)]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    w = state["router_cat"] if layer == "router" else state["raw"][layer]
    _get_ext().gemm90(w, state["dummy"], x, out, state["mid_ws_shared"], state["mid_cnt"][layer], m, n, w.shape[1], k,
                      splits, nwg, bn, 0)
    return out


def _run_torch(x, layer, m, n, k, state):
    if layer == "router":
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    return F.linear(x, state["raw"][layer][:n])   # what SGLang's bf16 dispatch runs on H200


def _run(choice, x, layer, m, n, k, state):
    kind = choice[0]
    if kind == "skinny":
        return _run_skinny(x, layer, m, n, k, state, choice[1], choice[2])
    if kind == "wide":
        return _run_wide(x, layer, m, n, k, state)
    if kind == "sk2":
        return _run_sk2(x, layer, m, n, k, state)
    if kind == "gemm":
        return _run_gemm(x, layer, m, n, k, state)
    if kind == "gq":
        return _run_gq(x, layer, m, n, k, state)
    if kind == "gqx":
        return _run_gqx(x, layer, m, n, k, state)
    if kind == "cgemv":   # m = 1: 12-bit compressed GEMV (qkv, o, unpooler slice, pooler)
        cg = state["cg"][layer]
        rows, nth = CG_CONFIGS[layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().cgemv(cg["L"], cg["C"], x, cg["tab"], cg["pmax"], out, cg["base4"], rows, nth, cg.get("rbase_ptr", 0))
        return out
    if kind == "sgemv":   # unpooler slice, m = 1: BF16 weights straight from memory (4 rows per CTA)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().sgemv(state["raw"][layer], x, out, n)
        return out
    if kind == "rgemv":   # router, m = 1: FP32 weights straight from memory (one row per CTA)
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().rgemv(state["router_f32"], x, out, m)
        return out
    if kind == "cutlass":   # m 129..256: CUTLASS pingpong 128x64 (see CUTLASS_SRC)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _cut_ext.cut_gemm(state["raw"][layer], x, out, state["cut_ws"])
        return out
    if kind == "rk":   # router m 33..256: dedicated split-K GEMM with order-dependent FP32 adds (see RK_SRC)
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().rk(state["router_cat"], x, out, _rk_splits(m, state["nsm"]), state["rk_zc"])
        return out
    if kind == "torchT":   # cuBLAS on a K-major copy of W: a different (faster) kernel choice for unpooler m=128
        return torch.mm(x, state["rawT"][layer])
    return _run_torch(x, layer, m, n, k, state)


RK_SPLITS = {1: 16, 2: 12, 3: 10, 4: 8}   # token tiles of 64 -> K splits (grid 4 x ntt x S <= 128; pod/rk.py sweep)


def _rk_splits(m, nsm=132):
    """K splits for m tokens: the measured table, capped so the grid (4 x ntt x S, one CTA per SM, all resident: the
    in-kernel clear waits for every CTA) fits the GPU's SMs."""
    ntt = (m + 63) // 64
    return max(1, min(RK_SPLITS[ntt], nsm // (4 * ntt)))


def _static_choice(layer, m, state):
    route = _route(layer, m, state["sm90"])
    if not state.get("old_paths", True):
        if route == "skinny":
            route = "sk2" if (_sk2_name(layer, m) in state.get("sk2", {})
                              and _route_key(layer, m, "sk2") not in state.get("disabled", ())) else "torch"
        elif route == "wide" and layer != "router" and not WIDE_BF16:
            route = "torch"
    if route != "torch" and _route_key(layer, m, route) in state.get("disabled", ()):
        # fall back: router -> the wgmma GEMM (validated earlier) when possible, else cuBLAS
        route = "gemm" if (layer == "router" and route == "wide" and state["sm90"]
                           and _route_key(layer, m, "gemm") not in state["disabled"]) else "torch"
    if route == "skinny":
        mtk = _mt_key(m)
        return ("skinny", TMA_CONFIGS[(layer, mtk)], (layer, mtk))
    return (route,)


def _candidates(layer, m, state):
    """Implementations worth timing for (layer, m): the static choice, alternative skinny configs, cuBLAS."""
    c = [_static_choice(layer, m, state)]
    if c[0][0] == "skinny" and (layer, m) in TMA_ALT and ("skinny_alt", layer, m) not in state["disabled"]:
        c.append(("skinny", TMA_ALT[(layer, m)], ("alt", layer, m)))
    if (c[0][0] == "wide" and layer == "router" and state["sm90"]
            and _route_key(layer, m, "gemm") not in state["disabled"]):
        c.append(("gemm",))
    if (m <= 32 and c[0][0] != "sk2" and _sk2_name(layer, m) in state.get("sk2", {})
            and _route_key(layer, m, "sk2") not in state["disabled"]):
        c.insert(0, ("sk2",))
    if (USE_GQ and state["sm90"] and 32 < m <= 256 and layer != "router" and (layer, _gq_bn(m)) in GQ_CONFIGS
            and _route_key(layer, m, "gq") not in state["disabled"]):
        c.insert(0, ("gq",))
    if (USE_GQX and state["sm90"] and 32 < m <= 256 and layer != "router" and (layer, _gqx_bn(m)) in GQX_CONFIGS
            and _route_key(layer, m, "gqx") not in state["disabled"]):
        c.insert(0, ("gqx",))
    if layer == "router" and m == 1 and "router_f32" in state:
        c.insert(0, ("rgemv",))
    if (USE_RK and layer == "router" and 32 < m <= 256 and state["sm90"] and "rk_zc" in state and state.get("nsm", 0) >= 16
            and _route_key(layer, m, "rk") not in state["disabled"]):
        c.insert(0, ("rk",))
    if layer == "unpooler" and m == 1:
        c.insert(0, ("sgemv",))
    if m == 1 and layer in state.get("cg", {}) and _route_key(layer, m, "cgemv") not in state["disabled"]:
        c.insert(0, ("cgemv",))
    if layer in TORCHT_LAYERS and 32 < m <= 256 and layer in state.get("rawT", {}):
        c.append(("torchT",))
    if (128 < m <= 256 and layer in state.get("cut_layers", ()) and _cut_ext is not None
            and _route_key(layer, m, "cutlass") not in state["disabled"]):
        c.append(("cutlass",))
    if c[-1][0] != "torch" and all(ch[0] != "torch" for ch in c):
        c.append(("torch",))
    return c


AUTOTUNE = True
TUNE_M = (1, 16, 32, 8, 128, 256)   # the scored token counts


def _autotune(weights, state):
    """Time each candidate as a CUDA graph replay from a cold L2 (a read sweep larger than L2 before every replay,
    per-replay events, candidates interleaved), on synthetic activations (reads only the weights), and keep the
    fastest per (layer, m)."""
    state["choice"] = {}
    if not AUTOTUNE:
        return
    dev = weights["o"].device
    flush = torch.ones(L2_FLUSH_ROWS, 1024, dtype=torch.float32, device=dev)  # read-only sweep
    sink = torch.empty(flush.shape[1], dtype=torch.float32, device=dev)
    g = torch.Generator(device=dev)
    g.manual_seed(AUTOTUNE_SEED)
    reps = AUTOTUNE_REPS
    for m in TUNE_M:
        for layer, w in weights.items():
            n = UNPOOLER_SLICE_ROWS if (layer == "unpooler" and m <= 8) else w.shape[0]
            k = w.shape[1]
            cands = _candidates(layer, m, state)
            if len(cands) < 2:
                continue
            x = torch.randn(m, k, device=dev, generator=g).to(torch.bfloat16)
            graphs = []
            for ch in cands:
                _run(ch, x, layer, m, n, k, state)
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    _run(ch, x, layer, m, n, k, state)
                graphs.append(gr)
            evs = []
            for r in range(reps):
                order = range(len(cands)) if r % 2 == 0 else reversed(range(len(cands)))
                for i in order:
                    torch.sum(flush, dim=0, out=sink)
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    graphs[i].replay()
                    e1.record()
                    evs.append((i, e0, e1))
            torch.cuda.synchronize()
            per = [[] for _ in cands]
            for i, e0, e1 in evs:
                per[i].append(e0.elapsed_time(e1))
            med = [sorted(v)[len(v) // 2] for v in per]
            best = min(range(len(cands)), key=lambda i: med[i])
            state["choice"][(layer, m)] = cands[best]
            # CUTLASS is tuned for the scored m only (its partial token tiles are slow: m=129 +14 us, m=200 +4 us vs
            # cuBLAS): other m of the bucket take the best other candidate
            alt = [i for i in range(len(cands)) if cands[i][0] != "cutlass"]
            if alt:
                state.setdefault("choice_alt", {})[(layer, m)] = cands[min(alt, key=lambda i: med[i])]
            state.setdefault("tune_log", []).append((layer, m, [(c[0], round(1000 * v, 2)) for c, v in zip(cands, med)]))
            del graphs
    del flush
    torch.cuda.synchronize()
    # one line per shape in the run's log: candidate times (us, raw graph replay incl. ~4 us replay cost) and the pick
    for layer, m, tl in state.get("tune_log", []):
        ch = state["choice"][(layer, m)]
        desc = " ".join(f"{name}{'/' + 'x'.join(map(str, c[1])) if c[0] == 'skinny' else ''}={t}"
                        for (name, t), c in zip(tl, _candidates(layer, m, state)))
        pick = ch[0] + ("/" + "x".join(map(str, ch[1])) if ch[0] == "skinny" else "")
        print(f"[okc] tune {layer} m={m}: {desc} -> {pick}", file=sys.stderr)
    print(f"[okc] disabled: {sorted(state['disabled'])}", file=sys.stderr)


def _nearby_choice(layer, m, state):
    """An untuned m takes the choice tuned for the scored m of its bucket (1 | 2-8 | 9-16 | 17-32 | 33-128 |
    129-256): every implementation handles any m of its bucket."""
    tm = 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256 if m <= 256 else 0
    if not tm:
        return None
    if tm == 256 and m != 256 and layer != "router":
        # an untuned m in 129..255 runs SGLang's own call (F.linear): the m=256 picks (CUTLASS, gqx, torchT) were
        # only timed at m=256 and some lose to cuBLAS at partial tiles (pooler CUTLASS m=129 +14 us, unpooler
        # torchT m=240 +11%)
        return ("torch",)
    ch = state.get("choice", {}).get((layer, tm))
    if ch is None:
        return None
    if ch[0] == "cutlass" and m != tm:
        ch = state.get("choice_alt", {}).get((layer, tm))
        if ch is None:
            return None
    if ch[0] == "gq" and (layer, _gq_bn(m)) not in GQ_CONFIGS:
        return None
    return ch


# ---------------------------------------------------------------------------
# Entry point: the harness calls prepare(weights) once, then kernel_fn per call.
# ---------------------------------------------------------------------------
def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    choice = state.get("choice", {}).get((layer, m)) or _nearby_choice(layer, m, state) or _static_choice(layer, m, state)
    out = _run(choice, x, layer, m, n, k, state)
    return out


'''
_vjx = _bfc_types.ModuleType("bfc_vjxr_f35a41e")
_vjx.__file__ = "vjeux_okc-2026_f35a41e_muse_bf16_proj.py"
exec(compile(_VJX_SRC, _vjx.__file__, "exec"), _vjx.__dict__)
VJXR_ROUTES = {('pooler', 1): 'cgemv', ('pooler', 16): 'sk2', ('pooler', 32): 'sk2', ('qkv_gate', 1): 'cgemv', ('router', 1): 'rgemv', ('unpooler', 1): 'cgemv', ('unpooler', 16): 'sk2', ('o', 16): 'sk2'}   # (layer, scored m) -> public path
_VJXR_SK2 = [('pooler', 16), ('pooler', 32), ('unpooler', 16), ('o', 16)]   # (layer, token bucket) routed to sk2
_vjx.CUTLASS_LAYERS = set()
_vjx.AUTOTUNE = False
_vjx.SK2_PICK = {k: n for k, n in _vjx.SK2_PICK.items() if k in _VJXR_SK2}
_vjx.SK2_CONFIGS = [c for c in _vjx.SK2_CONFIGS if c[0] in set(_vjx.SK2_PICK.values())]
_bgb_vjx = _BgbLazy(_vjx._get_ext, (), {})   # E2 gen_bgb: vjeux's extension builds in the background (joined at the end)


_E2TP_SRC = r'''
// ===== E2 (Concept, T-1209), Oct 30 2026 (ops/clean-max/E2/rk/gen_e2qp3.py): e2tp_k, written from rk_kernel above (vjeux, Apache-2.0).
// Router 17 <= m <= 128: rk's tile of 64 W rows (hi + lo) x TH tokens; the two token halves of one (row tile, K-split) are blocks
// 2k / 2k+1 of a plain launch (one TPC), so both read the same W stage at the same time. W stages come from the round-robin pack
// ([kb][row tile][hi|lo][64][64], 128B swizzle) by one 16 KB bulk copy; x by a TMA box of TH rows. Order-dependent FP32 adds, as rk.
namespace e2tp8 {
constexpr int QS = 6;
__device__ __forceinline__ uint64_t desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void mb_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nE2W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra E2W_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
template <int N> __device__ __forceinline__ void wg(float* d, uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wg<16>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wg<32>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wg<64>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db));
}

template <int TH>
__global__ void __launch_bounds__(192, 1) e2tp_k(const __grid_constant__ CUtensorMap mapX, const unsigned char* __restrict__ wpk,
                                                 float* __restrict__ out, int M, int S, int nth, int* __restrict__ zcnt) {
  constexpr int BM = 64, W_BYTES = 2 * BM * 128, XB = TH * 128, ST = ((W_BYTES + XB + 1023) / 1024) * 1024, NA = TH / 2;
  extern __shared__ __align__(1024) unsigned char smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int q = blockIdx.x, G = gridDim.x;
  const int np = nth >> 1, r = q >> 3;
  const int rt = (q >> 1) & 3, tt = (r % np) * 2 + (q & 1), sp = r / np;   // blocks 2k / 2k+1: the two token halves (one TPC)
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { mb_init(fullb + 8 * i, 1); mb_init(emptyb + 8 * i, 1); }
    mb_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {   // helper: rk's in-kernel clear of out behind a monotonic grid counter, then release the adds
    int target = 0;
    if (lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / G + 1) * G;
    }
    const int n4 = M * 64, per = (n4 + G - 1) / G;
    const int z0 = q * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node
        __nanosleep(128);
      }
      mb_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) mb_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, stg = sbase + s * ST;
        mb_expect(fb, W_BYTES + XB);
        const int kb = kb0 + i;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(stg), "l"(wpk + ((size_t)kb * 4 + rt) * 16384), "r"(16384), "r"(fb) : "memory");
        tma2d(stg + W_BYTES, &mapX, fb, kb * 64, tt * TH);
      }
    }
    return;
  }
  float d[NA];   // consumer warpgroup
#pragma unroll
  for (int e = 0; e < NA; ++e) d[e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    mb_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      wg<TH>(d, desc(a + 32 * k16), desc(b + 32 * k16));
      wg<TH>(d, desc(a + BM * 128 + 32 * k16), desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && (i - 1) + QS < nk && tid == 0) mb_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1 done, and refilled
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int e = 0; e < NA; ++e) asm volatile("" : "+f"(d[e]) :: "memory");
  constexpr int TP = 68;   // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
  float* T = reinterpret_cast<float*>(smem + (sbase - sraw));
  const int rl = warp * 16 + (lane >> 2);
#pragma unroll
  for (int c = 0; c < TH / 8; ++c) {
    const int cl = c * 8 + (lane & 3) * 2;
    T[cl * TP + rl] = d[4 * c]; T[(cl + 1) * TP + rl] = d[4 * c + 1];
    T[cl * TP + rl + 8] = d[4 * c + 2]; T[(cl + 1) * TP + rl + 8] = d[4 * c + 3];
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  mb_wait(zbar, 0);   // every CTA's slice of out is clear (acquired by the helper warp)
  for (int idx = tid; idx < TH * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * TH + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
static CUtensorMap xmap(const void* ptr, uint64_t rows, uint32_t box_rows) {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "e2tp: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {8192, rows}; cuuint64_t strides[1] = {8192 * 2};
  cuuint32_t box[2] = {64, box_rows}; cuuint32_t estr[2] = {1, 1};
  CUresult r = fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "e2tp: encode failed ", (int)r);
  return m;
}
template <int TH>
void launch_t(at::Tensor Wpk, at::Tensor x, at::Tensor out, int S, at::Tensor zc) {
  const int M = x.size(0), nth = (M + TH - 1) / TH;
  TORCH_CHECK(nth % 2 == 0 && x.size(1) == 8192 && x.is_contiguous() && Wpk.numel() == 256 * 16384, "e2tp: shape");
  const int grid = 4 * nth * S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm && grid < 256, "e2tp: grid ", grid, " (every CTA must be resident: one per SM)");
  const CUtensorMap mx = xmap(x.data_ptr(), M, TH);
  constexpr int ST = ((2 * 64 * 128 + TH * 128 + 1023) / 1024) * 1024;
  const int smem = 1024 + QS * ST + 8 * (2 * QS + 1) + 64;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(e2tp_k<TH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  e2tp_k<TH><<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mx, (const unsigned char*)Wpk.data_ptr(), out.data_ptr<float>(), M, S,
                                                                     nth, zc.data_ptr<int>() + grid);
  C10_CUDA_CHECK(cudaGetLastError());
}
}  // namespace e2tp8
void e2tp_run(at::Tensor Wpk, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc, int64_t th) {
  if (th == 16) { e2tp8::launch_t<16>(Wpk, x, out, (int)S, zc); return; }
  if (th == 32) { e2tp8::launch_t<32>(Wpk, x, out, (int)S, zc); return; }
  if (th == 64) { e2tp8::launch_t<64>(Wpk, x, out, (int)S, zc); return; }
  TORCH_CHECK(false, "e2tp: no instance for TH ", th);
}
'''   # E2 Oct 30 (gen_e2qp3.py)


def _e2rk_build():
    """E2 (Oct 30): vjeux's rk (RK_SRC, verbatim but for the edits below) as its own extension: the kernel takes a pack pointer and a
    mode; mode 2 loads each hi | lo stage from the round-robin pack ([kb][row tile][hi|lo][64 rows][64], 128B XOR swizzle) by one 16 KB
    cp.async.bulk instead of its two TMA boxes. Returns None if anything fails (the router then keeps rk)."""
    try:
        import hashlib as _e2h
        s = _vjx.RK_SRC
        edits = [("#define RK_QS 6\n", "#define RK_QS 8\n"),   # E2 gen_e2qp8: 8-stage ring (e2-tpq / e2-tpq2)
                 ("const __grid_constant__ CUtensorMap mapX,\n",
                  "const __grid_constant__ CUtensorMap mapX, const unsigned char* __restrict__ wpk, int pmode,\n"),
                 ("        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);\n        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);\n",
                  "        if (pmode) {   // E2 Oct 30: hi | lo stage from the pre-swizzled pack, one 16 KB bulk copy\n"
                  "          const size_t ch = pmode == 2 ? (size_t)kb * 4 + rt : (size_t)rt * 128 + kb;\n"
                  "          asm volatile(\"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\"\n"
                  "                       :: \"r\"(st), \"l\"(wpk + ch * 16384), \"r\"(16384), \"r\"(fb) : \"memory\");\n"
                  "        } else {\n"
                  "          rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);\n          rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);\n"
                  "        }\n"),
                 ("void rk(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {",
                  "void e2rk(at::Tensor Wpk, at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc, int64_t pmode) {"),
                 ("(mw, mx, out.data_ptr<float>(), M, (int)S, ntt, zc.data_ptr<int>() + ntt);",
                  "(mw, mx, (const unsigned char*)Wpk.data_ptr(), (int)pmode, out.data_ptr<float>(), M, (int)S, ntt, zc.data_ptr<int>() + ntt);")]
        for old, new in edits:
            assert s.count(old) == 1, old[:60]
            s = s.replace(old, new)
        head = ("#include <cuda.h>\n#include <cudaTypedefs.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <torch/extension.h>\n"
                "#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n")
        return load_inline("e2_rkpk_" + _e2h.sha256((head + s + _E2TP_SRC).encode()).hexdigest()[:12],
                           cpp_sources="#include <torch/extension.h>\nvoid e2rk(at::Tensor Wpk, at::Tensor Wc, at::Tensor x, at::Tensor out, "
                                       "int64_t S, at::Tensor zc, int64_t pmode);\nvoid e2tp_run(at::Tensor Wpk, at::Tensor x, at::Tensor out, "
                                       "int64_t S, at::Tensor zc, int64_t th);",
                           cuda_sources=head + s + _E2TP_SRC, functions=["e2rk", "e2tp_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                           verbose=False)
    except Exception as e:   # noqa: BLE001
        print("E2 rk pack extension off:", type(e).__name__, str(e)[:120], flush=True)
        return None


_e2rk = _BgbLazy(_e2rk_build, (), {})   # E2 gen_bgb: joined at the end of this module (then the module or None, as before)


def _e2_rk_late(state):
    """E2 (Oct 30): the router's hi | lo pack for _e2rk, [128 kb][4 row tiles][hi|lo][64 rows][64] with the 128B XOR swizzle the TMA box
    applied, built last in prepare()."""
    if _e2rk is None or "router" not in state:
        return
    try:
        wc = state["router"]
        col = torch.arange(64, device=wc.device)[None, :] ^ (torch.arange(64, device=wc.device)[:, None] & 7) * 8
        state["e2rkpk"] = wc.view(4, 64, 2, 128, 64).permute(3, 0, 2, 1, 4).gather(-1, col.expand(128, 4, 2, 64, 64))
        state["e2tpzc"] = torch.zeros(256, dtype=torch.int32, device=wc.device)   # E2 Oct 30 (gen_e2qp3): e2tp grid counters
    except Exception as e:   # noqa: BLE001
        state.pop("e2rkpk", None)
        print("E2 rk pack off:", type(e).__name__, str(e)[:120], flush=True)


def _rw_windows(e71, rows, n):
    """bf16-C c23: per weight row, the 8-value window of exponent bits 7..1 holding the most weights (first on ties)."""
    hist = torch.bincount(rows.reshape(-1).long() * 128 + e71.reshape(-1).long(), minlength=n * 128).view(n, 128)
    cs = torch.nn.functional.pad(hist.cumsum(1), (1, 0))
    return (cs[:, 8:129] - cs[:, 0:121]).argmax(1).to(torch.int32)


def sk2_compress_rw(w):
    """bf16-C c23: the public sk2_compress with one exponent window per weight ROW: the same 12.0-bit tile-unit records; "wbits"
    holds each escape's exact FP32 correction (w - decoded w, as int32 bits) for the rbase path of the kernel. None above 1 / 200
    escapes or if a correction isn't exact."""
    n, k = w.shape
    tu = _vjx.sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    T, U = n // 8, k // 64
    row = (torch.arange(T, device=w.device, dtype=torch.int32).view(T, 1, 1, 1) * 8
           + (torch.arange(32, device=w.device, dtype=torch.int32) >> 2).view(1, 1, 32, 1)).expand(T, U, 32, 16)
    rb = _rw_windows(e71, row, n)
    base = rb[row.long()]
    o = (e71 - base).clamp(0, 7)
    code = (sign << 3) | o
    esc = (e71 < base) | (e71 > base + 7)
    if int(esc.sum()) > n * k // _vjx.MAX_ESCAPE_DENOMINATOR:
        return None
    c8 = code.to(torch.uint8)
    codes = torch.cat([c8[..., 0:4] | (c8[..., 4:8] << 4), c8[..., 8:12] | (c8[..., 12:16] << 4)], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()
    dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = (wtrue - wdec).contiguous()
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    lane, vv = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (vv >> 2) + 8 * ((vv >> 1) & 1) + 2 * (lane & 3) + (vv & 1)
    return {"packed": packed, "base4": 0, "rows": rows, "cols": cols, "wbits": delta.view(torch.int32).contiguous(),
            "rbase": rb.to(torch.uint8).contiguous()}


def cg_compress_rw(w, rows_per_cta):
    """bf16-C c23: the public cg_compress with one exponent window per weight ROW (row-major 12-bit planes); the table holds each
    escape's exact FP32 correction as int32 bits for the rbase path. None above 1 / 200 escapes or if a correction isn't exact."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    row = torch.arange(n, device=w.device, dtype=torch.int32).view(n, 1).expand(n, k)
    rb = _rw_windows(e71, row, n)
    base = rb.view(n, 1)
    o = (e71 - base).clamp(0, 7)
    code = ((sign << 3) | o).to(torch.uint8)
    esc = (e71 < base) | (e71 > base + 7)
    if int(esc.sum()) > n * k // _vjx.MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    rows, cols = esc.nonzero(as_tuple=True)
    dec = ((((sign[rows, cols] << 7) | (base[rows, 0] + o[rows, cols])) << 8) | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not bool(((dec + delta) == wtrue).all()):
        return None
    ncta = n // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
    tab[cta, pos, 1] = delta.view(torch.int32)
    rbt = rb.to(torch.uint8).contiguous()
    return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": 0, "rbase": rbt, "rbase_ptr": rbt.data_ptr()}


def _vjxr_prepare(weights, state):
    """bf16-C c23: the per-row public packs for the routed rows, in state["vjxr"]; a refused pack leaves that row on our path."""
    dev = weights["o"].device
    vs = {"dummy": torch.zeros(2, dtype=torch.int32, device=dev), "raw": {}, "sk2": {}}
    for (layer, m), kind in VJXR_ROUTES.items():
        if m == 1 and kind == "rgemv":
            vs["router_f32"] = weights["router"].float().contiguous()
        elif m == 1 and kind == "cgemv":
            w = weights[layer].contiguous()
            wc = w[:_vjx.UNPOOLER_SLICE_ROWS] if layer == "unpooler" else w
            cg = cg_compress_rw(wc.contiguous(), _vjx.CG_CONFIGS[layer][0])
            if cg is not None:
                vs.setdefault("cg", {})[layer] = cg
    comps = {}
    for ci, cfg in enumerate(_vjx.SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        if layer not in comps:
            comps[layer] = sk2_compress_rw(weights[layer].contiguous())
        comp = comps[layer]
        if comp is None:
            continue
        tab, pmax = _vjx.sk2_table(comp, n_rows, R)
        stream = _vjx.sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW)
        vs["sk2"][name] = (ci, stream, tab, pmax, 0, n_rows, comp["rbase"])
    state["vjxr"] = vs


def _vjxr_kind(layer, m, state):
    """the public path for this call, or None: m == 1 takes its m = 1 route; m 2..32 take the sk2 route of their token bucket."""
    vs = state.get("vjxr")
    if vs is None or m < 1 or m > 32:
        return None
    tb = 8 if m <= 8 else 16 if m <= 16 else 32
    kind = VJXR_ROUTES.get((layer, 1)) if m == 1 else VJXR_ROUTES.get((layer, tb))
    if kind == "sk2":
        return "sk2" if (layer, tb) in _VJXR_SK2 and _vjx._sk2_name(layer, m) in vs["sk2"] else None
    if m != 1:
        return None
    if kind == "cgemv":
        return kind if layer in vs.get("cg", {}) else None
    if kind == "rgemv":
        return kind if "router_f32" in vs else None
    return None


# ======================================================================================================================
# Component NFLT (bf16-C c22, gen_c22.py). PUBLIC CODE: https://github.com/NathenFernandes/muse-bf16-proj, branch 'solution',
# submission.py (sha256 111630ff363e...), Copyright (c) 2026 Nathen Fernandes, MIT License (its text: _LICENSE_NATHEN below).
# Changes made by bf16-C (Concept, T-1209), Oct 28 2026:
#   1. its cuBLASLt plan extension source (tt_lt__LT_CPP, stored zlib + base64 there) is embedded decompressed, byte for byte, as
#      _NFLT_CPP; extension name 'muse_cublaslt_v1' -> 'bfc_c22_nflt'; built at import instead of in prepare();
#   2. its helpers tt_lt__lt_state / tt_lt__lt_plan / tt_lt_prepare_cublaslt / tt_lt_run_cublaslt are copied as _nflt_state /
#      _nflt_plan / _nflt_prepare / _nflt_run (identifiers renamed; logic unchanged);
#   3. its pin table tt_lt__LT_H200_FIXED restricted to the four m = 256 entries routed here (values verbatim); version pin 130101 and
#      the 128 MiB workspace kept;
#   4. called from prepare() (once) and kernel_fn (m = 256 at those four layers only; any miss takes this file's own path).
# ======================================================================================================================
# License of the public code used in this file, as shipped by https://github.com/NathenFernandes/muse-bf16-proj, branch solution (MIT); license file sha256 772e14af85b6f68e...
_LICENSE_NATHEN = r"""
MIT License

Copyright (c) 2026 Nathen Fernandes

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
_NFLT_CPP = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <vector>

#define LT_OK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure: ", #call)

using Config = std::array<int64_t, 9>;

Config config_of(const cublasLtMatmulAlgo_t& a) {
  Config c{};
  for (int i = 0; i < 9; ++i) {
    size_t written = 0;
    if (i >= 7) {
      uint16_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
                                          &value, sizeof(value), &written);
      c[i] = value;
    } else {
      uint32_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
                                          &value, sizeof(value), &written);
      c[i] = value;
    }
  }
  return c;
}

bool set_config(cublasLtMatmulAlgo_t& a, int attr, int value) {
  if (attr >= 7) {
    uint16_t v = value;
    return cublasLtMatmulAlgoConfigSetAttribute(&a,
      (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
  }
  uint32_t v = value;
  return cublasLtMatmulAlgoConfigSetAttribute(&a,
    (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
}

std::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  size_t bytes = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);
  if (!bytes) return {0};
  std::vector<uint32_t> values(bytes / sizeof(uint32_t));
  if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, values.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS)
    return {0};
  return values;
}

uint32_t cap_int(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  uint32_t v = 0;
  size_t written = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &written);
  return v;
}

struct LtContext {
  cublasLtHandle_t handle = nullptr;
  torch::Tensor workspace;
  explicit LtContext(torch::Tensor ws) : workspace(ws) {
    c10::cuda::CUDAGuard guard(ws.device());
    LT_OK(cublasLtCreate(&handle));
  }
  ~LtContext() { if (handle) cublasLtDestroy(handle); }
};

struct LtPlan {
  std::shared_ptr<LtContext> context;
  cublasLtMatmulDesc_t operation = nullptr;
  cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr, d_layout = nullptr;
  torch::Tensor weight, bias;
  int m, n, k, layout, epilogue;
  std::vector<cublasLtMatmulAlgo_t> algorithms;
  std::vector<size_t> workspaces;
  std::set<Config> seen;
  std::vector<std::vector<int64_t>> diagnostics;
  int checked = 0, heuristic_count = 0, id_count = 0;

  LtPlan(std::shared_ptr<LtContext> ctx, torch::Tensor w, int rows, int cols,
         int inner, int variant, int epi)
      : context(ctx), weight(w), m(rows), n(cols), k(inner), layout(variant), epilogue(epi) {
    c10::cuda::CUDAGuard guard(w.device());
    LT_OK(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    int8_t fast = 0;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
    bool is_row = layout % 2;
    bool is_packed = layout >= 2;
    cublasOperation_t trans_a = !is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t trans_b = is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    if (is_row) {
      LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, m, k, k));
      LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, is_packed ? k : n,
                                      is_packed ? n : k, is_packed ? n : k));
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, m, n, n));
      cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
      for (auto d : {a_layout, b_layout, d_layout})
        LT_OK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    } else {
      LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, is_packed ? n : k,
                                      is_packed ? k : n, is_packed ? n : k));
      LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k));
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, n, m, n));
    }
    cublasLtEpilogue_t e = epi ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
    if (epi) {
      bias = torch::zeros({std::max(m, n)}, w.options());
      void* ptr = bias.data_ptr();
      LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &ptr, sizeof(ptr)));
    }
  }

  ~LtPlan() {
    if (operation) cublasLtMatmulDescDestroy(operation);
    if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
    if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
    if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
  }

  bool add(const cublasLtMatmulAlgo_t& algo) {
    Config c = config_of(algo);
    if (seen.count(c)) return false;
    seen.insert(c);
    ++checked;
    if (diagnostics.size() < 32) {
      uint64_t flags = 0;
      size_t written = 0;
      int status = cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
        &flags, sizeof(flags), &written);
      std::vector<int64_t> row(c.begin(), c.end());
      row.push_back(flags);
      row.push_back(status);
      diagnostics.push_back(row);
    }
    if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)
      return false;
    if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
    uint64_t flags = 0;
    size_t written = 0;
    if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                         &flags, sizeof(flags), &written) != CUBLAS_STATUS_SUCCESS) return false;
    if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)
      return false;
    // Algo 66 reports INPUT_16F even for CUDA_R_16BF descriptors in cuBLASLt 13.
    // The descriptors fix BF16 storage; reject TF32 and require FP32 accumulators.
    if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)
      return false;
    cublasLtMatmulHeuristicResult_t result{};
    if (cublasLtMatmulAlgoCheck(context->handle, operation, a_layout, b_layout,
                               d_layout, d_layout, &algo, &result) != CUBLAS_STATUS_SUCCESS) return false;
    if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > size_t(context->workspace.numel())) return false;
    algorithms.push_back(algo);
    workspaces.push_back(result.workspaceSize);
    return true;
  }

  int restore(std::vector<int64_t> values) {
    TORCH_CHECK(values.size() == 9, "expected nine cuBLASLt configuration fields");
    cublasLtMatmulAlgo_t algo{};
    if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
        CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, values[0], &algo) != CUBLAS_STATUS_SUCCESS) return -1;
    for (int i = 1; i < 9; ++i) {
      if (!set_config(algo, i, values[i]) && values[i] != 0) return -1;
    }
    if (!add(algo)) return -1;
    return algorithms.size() - 1;
  }

  void enumerate(bool exhaustive) {
    c10::cuda::CUDAGuard guard(weight.device());
    cublasLtMatmulPreference_t pref;
    LT_OK(cublasLtMatmulPreferenceCreate(&pref));
    uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                             &reduction, sizeof(reduction)));
    for (size_t ws : {size_t(0), size_t(4 << 20), size_t(32 << 20), size_t(128 << 20)}) {
      ws = std::min(ws, size_t(context->workspace.numel()));
      LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      std::vector<cublasLtMatmulHeuristicResult_t> result(256);
      int count = 0;
      auto rc = cublasLtMatmulAlgoGetHeuristic(context->handle, operation, a_layout, b_layout,
                                               d_layout, d_layout, pref, 256, result.data(), &count);
      if (rc != CUBLAS_STATUS_SUCCESS) continue;
      heuristic_count += count;
      for (int i = 0; i < count; ++i) if (result[i].state == CUBLAS_STATUS_SUCCESS) add(result[i].algo);
    }
    cublasLtMatmulPreferenceDestroy(pref);
    if (!exhaustive) return;
    std::array<int, 256> ids{};
    LT_OK(cublasLtMatmulAlgoGetIds(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
      CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids.size(), ids.data(), &id_count));
    for (int i = 0; i < id_count; ++i) {
      cublasLtMatmulAlgo_t a{};
      if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
          CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
      auto tiles = cap_list(a, CUBLASLT_ALGO_CAP_TILE_IDS);
      auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
      for (auto tile : tiles) for (auto stage : stages) {
        auto b = a;
        if (!set_config(b, 1, tile) || !set_config(b, 6, stage)) continue;
        add(b);
        if (tiles.size() > 100) {
          for (int cluster : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
            auto s = b;
            if (set_config(s, 8, cluster)) add(s);
          }
        }
      }
    }
  }

  void expand(std::vector<int> indices) {
    for (int index : indices) {
      auto a = algorithms.at(index);
      if (cap_int(a, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) &&
          (cap_int(a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {
        for (int split : {2, 3, 4, 6, 8, 12, 16}) {
          auto b = a;
          if (set_config(b, 2, split) && set_config(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) add(b);
        }
      }
      auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
      for (auto stage : stages) {
        auto b = a;
        if (set_config(b, 6, stage)) add(b);
      }
      for (int swizzle = 0; swizzle <= int(cap_int(a, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT)); ++swizzle) {
        for (int custom = 0; custom <= int(cap_int(a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX)); ++custom) {
          for (int cluster : {0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
            auto b = a;
            if (set_config(b, 4, swizzle) && set_config(b, 5, custom) && set_config(b, 8, cluster)) add(b);
          }
        }
      }
    }
  }

  std::vector<std::vector<int64_t>> metadata() const {
    std::vector<std::vector<int64_t>> result;
    for (size_t i = 0; i < algorithms.size(); ++i) {
      Config c = config_of(algorithms[i]);
      std::vector<int64_t> row(c.begin(), c.end());
      row.push_back(workspaces[i]);
      result.push_back(row);
    }
    return result;
  }

  int run(torch::Tensor x, torch::Tensor out, int index) {
    const float alpha = 1.0f, beta = 0.0f;
    const void* a = layout % 2 ? x.data_ptr() : weight.data_ptr();
    const void* b = layout % 2 ? weight.data_ptr() : x.data_ptr();
    return int(cublasLtMatmul(context->handle, operation, &alpha, a, a_layout, b, b_layout,
      &beta, out.data_ptr(), d_layout, out.data_ptr(), d_layout, &algorithms.at(index),
      context->workspace.data_ptr(), workspaces.at(index), at::cuda::getCurrentCUDAStream(x.get_device())));
  }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("version", []() { return cublasLtGetVersion(); });
  pybind11::class_<LtContext, std::shared_ptr<LtContext>>(m, "Context", pybind11::module_local())
    .def(pybind11::init<torch::Tensor>());
  pybind11::class_<LtPlan, std::shared_ptr<LtPlan>>(m, "Plan", pybind11::module_local())
    .def(pybind11::init<std::shared_ptr<LtContext>, torch::Tensor, int, int, int, int, int>())
    .def("enumerate", &LtPlan::enumerate).def("expand", &LtPlan::expand)
    .def("metadata", &LtPlan::metadata).def("restore", &LtPlan::restore).def("run", &LtPlan::run)
    .def_readonly("checked", &LtPlan::checked).def_readonly("heuristic_count", &LtPlan::heuristic_count)
    .def_readonly("diagnostics", &LtPlan::diagnostics)
    .def_readonly("id_count", &LtPlan::id_count);
}
'''
_nflt_ext = _bgb_inline(name='bfc_c22_nflt', cpp_sources=_NFLT_CPP, with_cuda=True, extra_cflags=['-O3', '-std=c++20'],
                        extra_ldflags=['-l:libcublasLt.so.13'], verbose=False)
_NFLT_WORKSPACE_BYTES = 128 << 20
_NFLT_LAYERS = ('qkv_gate', 'o', 'pooler', 'unpooler')
_NFLT_PINS = {(256, 'pooler'): (3, 0, [66, 18, 1, 0, 0, 0, 35, 0, 2]), (256, 'unpooler'): (3, 0, [66, 20, 1, 0, 0, 4, 35, 0, 2]), (256, 'qkv_gate'): (0, 0, [66, 124, 1, 0, 0, 0, 35, 0, 2]), (256, 'o'): (2, 0, [66, 17, 1, 0, 0, 0, 35, 0, 2])}   # (m, layer) -> (layout, epilogue, cuBLASLt config fields), from its tt_lt__LT_H200_FIXED
_NFLT_VERSION = 130101


def _nflt_state(weights: dict) -> dict:
    ext = _nflt_ext
    device = weights['qkv_gate'].device
    workspace = torch.empty(_NFLT_WORKSPACE_BYTES, device=device, dtype=torch.uint8)
    return {'ext': ext, 'version': ext.version(), 'context': ext.Context(workspace), 'configs': {}, 'weights': {name: weights[name].contiguous() for name in _NFLT_LAYERS}, 'packed': {}, 'workspace': workspace}


def _nflt_plan(st: dict, layer: str, m: int, layout: int, epilogue: int):
    w = st['weights'][layer]
    n, k = w.shape
    if layout >= 2:
        if layer not in st['packed']:
            st['packed'][layer] = w.t().contiguous()
        w = st['packed'][layer]
    return st['ext'].Plan(st['context'], w, m, n, k, layout, epilogue)


def _nflt_prepare(weights: dict) -> dict:
    device = weights['qkv_gate'].device
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (9, 0) or not _NFLT_PINS:
        return {'configs': {}}
    st = _nflt_state(weights)
    if _NFLT_VERSION is not None and st['version'] != _NFLT_VERSION:
        return {'configs': {}}
    for key, descriptor in _NFLT_PINS.items():
        m, layer = key
        layout, epilogue, config = descriptor
        plan = _nflt_plan(st, layer, m, layout, epilogue)
        index = plan.restore(list(config))
        if index < 0 or plan.metadata()[index][:9] != list(config):
            continue
        x = torch.zeros((m, st['weights'][layer].shape[1]), device=device, dtype=torch.bfloat16)
        out = torch.empty((m, st['weights'][layer].shape[0]), device=device, dtype=torch.bfloat16)
        if plan.run(x, out, index) == 0:
            st['configs'][key] = (plan, index)
    torch.cuda.synchronize(device)
    return st


def _nflt_run(x: torch.Tensor, layer: str, n: int, st: dict):
    entry = st['configs'].get((x.shape[0], layer))
    if entry is None or not x.is_cuda or x.dtype != torch.bfloat16 or (not x.is_contiguous()):
        return None
    w = st['weights'][layer]
    if x.device != w.device or w.dtype != torch.bfloat16 or tuple(w.shape) != (n, x.shape[1]) or x.data_ptr() % 256:
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = entry[0].run(x, out, entry[1])
    if rc:
        raise RuntimeError(f'cuBLASLt launch failed: status {rc}')
    return out


# ===== component RKC (bf16-C, Oct 28; gen_c19.py, ops/clean-max/bf16-C/rkc.py): router 17 <= m <= 256, see the file header
_RKC_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
namespace rkc {
constexpr int QS = 6, TB = 64 * 128, STB = 3 * TB, TP = 68;
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, int par) {
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }" :: "r"(su32(b)), "r"(par) : "memory"); }
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(su32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(su32(bar)) : "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t a) {  // K-major SW128 operand, 8-row groups 1024 B apart
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgss64(float* d, uint64_t da, uint64_t db) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db));
}

__device__ __forceinline__ void fence_d(float* d) {
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}

__global__ void __launch_bounds__(192, 1) rkc_kernel(const __grid_constant__ CUtensorMap mw, const __grid_constant__ CUtensorMap mx,
                                                      float* __restrict__ out, int M, int S, int ntt, unsigned long long* __restrict__ zc) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);   // stays a __shared__ address
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + QS * STB);
  uint64_t* empty = full + QS;
  uint64_t* zbar = empty + QS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = (int)gridDim.x, bid = (int)blockIdx.x;
  const int rt = bid & 3, tt = (bid >> 2) % ntt, sp = (bid >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  if (tid == 0) {
    for (int i = 0; i < QS; i++) { mbar_init(full + i, 1); mbar_init(empty + i, 1); }
    mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {   // helper: zero this CTA's slice of out, then the grid-wide counter barrier, then release the adds
    unsigned long long target = 0;
    if (lane == 0) {
      unsigned long long v;
      asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zc) : "memory");
      target = (v / (unsigned)G + 1) * (unsigned)G;   // this launch's generation: earlier launches of this grid size are complete, this CTA hasn't counted
    }
    const int n4 = M * 64, per = (n4 + G - 1) / G, z0 = bid * per, z1 = min(n4, z0 + per);
    float4* o4 = reinterpret_cast<float4*>(out);
    for (int i = z0 + lane; i < z1; i += 32) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __threadfence();   // each lane's zeros before lane 0's release
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.u64 [%0], 1;" :: "l"(zc) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        unsigned long long v;
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zc) : "memory");
        if (v >= target) break;   // 64-bit: no wrap in practice
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) asm volatile("trap;");   // every CTA is resident (grid <= SMs, 1 per SM): a 2 s wait is a bug
        __nanosleep(64);
      }
      mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; i++) {
        const int s = i % QS;
        if (i >= QS) mbar_wait(empty + s, ((i / QS) - 1) & 1);
        uint8_t* st = smem + s * STB;
        mbar_expect(full + s, STB);
        const int kk = (kb0 + i) * 64;
        tma2d(st, &mw, kk, rt * 64, full + s);
        tma2d(st + TB, &mw, 8192 + kk, rt * 64, full + s);
        tma2d(st + 2 * TB, &mx, kk, tt * 64, full + s);
      }
    }
    return;
  }
  float d[32];
#pragma unroll
  for (int i = 0; i < 32; i++) d[i] = 0.f;
  for (int i = 0; i < nk; i++) {
    const int s = i % QS;
    mbar_wait(full + s, (i / QS) & 1);
    const uint32_t base = su32(smem + s * STB);
    const uint64_t dh = make_desc(base), dl = make_desc(base + TB), dx = make_desc(base + 2 * TB);
    fence_d(d);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; k++) {
      wgss64(d, dh + 2 * k, dx + 2 * k);
      wgss64(d, dl + 2 * k, dx + 2 * k);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    fence_d(d);
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    fence_d(d);
    if (i > 0 && tid == 0) mbar_arrive(empty + (i - 1) % QS);   // stage i - 1's wgmmas are complete
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  fence_d(d);
  float* T = reinterpret_cast<float*>(smem);   // the ring is idle: every stage was waited for and consumed
  const int r0 = (warp << 4) + (lane >> 2), cq = (lane & 3) * 2;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int c = 8 * j + cq;
    T[c * TP + r0] = d[4 * j];
    T[(c + 1) * TP + r0] = d[4 * j + 1];
    T[c * TP + r0 + 8] = d[4 * j + 2];
    T[(c + 1) * TP + r0 + 8] = d[4 * j + 3];
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  mbar_wait(zbar, 0);   // every CTA's slice of out is zero (acquired by the helper warp)
  for (int idx = tid; idx < 64 * 16; idx += 128) {
    const int tk = idx >> 4, q = idx & 15, c = tt * 64 + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + 4 * q);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * 64 + 4 * q), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode, "rkc: no cuTensorMapEncodeTiled");
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, 64};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "rkc: tensor map encode failed ", (int)r);
  return mp;
}
}  // namespace rkc

void rkc_run(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor zc, int64_t S) {
  const int M = (int)x.size(0);
  TORCH_CHECK(W.dim() == 2 && W.size(0) == 256 && W.size(1) == 16384 && W.scalar_type() == at::kBFloat16 && W.is_contiguous(), "rkc W");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 8192 && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && M >= 1 && M <= 256, "rkc x");
  TORCH_CHECK(out.scalar_type() == at::kFloat && out.is_contiguous() && out.size(0) == M && out.size(1) == 256, "rkc out");
  TORCH_CHECK(((uintptr_t)x.data_ptr() % 16) == 0 && ((uintptr_t)out.data_ptr() % 16) == 0, "rkc alignment");
  const int ntt = (M + 63) / 64, G = 4 * ntt * (int)S;
  static int nsm = 0;
  if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, x.get_device());
  TORCH_CHECK(S >= 1 && S <= 128 && G <= nsm && zc.numel() > G && zc.scalar_type() == at::kLong, "rkc grid ", G, " / counters");
  const int smem = 1024 + rkc::QS * rkc::STB + 8 * (2 * rkc::QS + 1) + 64;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(rkc::rkc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  const CUtensorMap mw = rkc::make_map(W.data_ptr(), 256, 16384), mx = rkc::make_map(x.data_ptr(), M, 8192);
  rkc::rkc_kernel<<<G, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mw, mx, out.data_ptr<float>(), M, (int)S, ntt, reinterpret_cast<unsigned long long*>(zc.data_ptr<int64_t>()) + G);
}
"""
_rkc = _bgb_inline(name="bfc_bf16_rkc_c19", cpp_sources="void rkc_run(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor zc, int64_t S);",
                   cuda_sources=_RKC_SRC, functions=["rkc_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                   extra_ldflags=["-lcuda"], verbose=False)
RKC_S = {1: 16, 2: 16, 3: 11, 4: 8}   # token tiles (ceil(m / 64)) -> K splits S; grid 4 x tiles x S <= the SM count (bfC-rkct1)
RKC_MIN = 17
RKV = True   # bf16-C c28c: router 17 <= m <= 256 on vjeux's public rk (False = c28b's rkc)


def _bfdzr_pack(W):
    """router W [256, 8192] FP32 -> BF16 hi + lo in mma A-fragment order [rt 16][s 512][hl 2][lane 32][4 regs][2 bf16]."""
    assert W.dtype == torch.float32 and tuple(W.shape) == (256, 8192)
    hi = W.to(torch.bfloat16)
    lo = (W - hi.float()).to(torch.bfloat16)
    def frag(A):   # [rt, hh, g, s, kh, t, pair] -> [rt, s, g, t, kh, hh, pair]
        return A.contiguous().view(16, 2, 8, 512, 2, 4, 2).permute(0, 3, 2, 5, 4, 1, 6).contiguous().view(16, 512, 256)
    return torch.stack([frag(hi), frag(lo)], 2).contiguous().view(-1)


def _bfcq_setup(state):
    """bf16-C BFCQ plan for this GPU: grid A takes as many pooler tiles as 4-CTA clusters co-reside; grid B splits the rest over the
    SMs A leaves free. Leaves state unchanged (pooler m = 128 keeps its old path) if the plan doesn't fit."""
    w = state["pooler"]
    dev = w.device
    try:   # bf16-C c13: > 8 escapes in a 128-row tile -> pooler m 128 keeps its old path
        P = _bfcz_pack(w)
    except AssertionError:
        return
    if int((P["fptr"][1:] - P["fptr"][:-1]).max()) > 4:   # the kernel holds <= 4 escape corrections per 128-row tile
        return
    nA, sb = min(32, int(_bfcq.bfcq_cap())), 0
    if nA < 32:
        free = torch.cuda.get_device_properties(dev).multi_processor_count - 4 * nA
        qq = free // (32 - nA)
        sb = 8 if qq >= 8 else 6 if qq >= 6 else 5 if qq >= 5 else 0
        if nA < 28 or sb == 0:
            return
    nuo = {0: 1, 5: 4, 6: 3, 8: 2}[sb]
    P["nA"], P["SB"] = nA, sb
    state["bfcq"] = P
    state["bfcq_ws"] = torch.zeros(max(1, (32 - nA) * sb * sb * nuo * 1024), dtype=torch.float32, device=dev)
    state["bfcq_cnt"] = torch.zeros(32 * max(1, (32 - nA) * sb), dtype=torch.int32, device=dev)
    state["bfcq_st"] = torch.zeros(8 * 256, dtype=torch.int64, device=dev)


def _bfzs_zk_pack(W):
    N, K = W.shape
    assert W.dtype == torch.bfloat16 and N % 16 == 0 and K % 128 == 0
    dev = W.device
    u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo, e1, s = u & 0xFF, (u >> 8) & 0x7F, u >> 15
    KB, T = K // 128, N // 16
    e1b = e1.view(N, KB, 128).long()
    cnt = torch.zeros(N, KB, 128, dtype=torch.int32, device=dev)
    cnt.scatter_add_(2, e1b, torch.ones_like(e1b, dtype=torch.int32))
    tab = cnt.topk(8, dim=2).indices
    idx = torch.empty_like(e1b)
    esc = torch.empty(N, KB, 128, dtype=torch.bool, device=dev)
    for r0 in range(0, N, 1024):
        eb, tb = e1b[r0:r0 + 1024].unsqueeze(-1), tab[r0:r0 + 1024].unsqueeze(-2)
        eq = eb == tb
        found = eq.any(-1)
        near = (eb - tb).abs().argmin(-1)
        idx[r0:r0 + 1024] = torch.where(found, eq.int().argmax(-1), near)
        esc[r0:r0 + 1024] = ~found
    e1d = tab.gather(2, idx).view(N, K)
    ud = (s << 15) | (e1d.int() << 8) | lo
    vd = (ud - (ud >= 32768).int() * 65536).to(torch.int16).view(torch.bfloat16)
    escv = esc.view(N, K)
    assert torch.equal(vd[~escv], W[~escv]), "table decode not exact"
    rows, ks = escv.nonzero(as_tuple=True)
    code = (s << 3) | idx.view(N, K).int()
    lo8 = lo.view(T, 2, 8, KB, 4, 2, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).reshape(T, KB, 2048)
    c = code.view(T, 2, 8, KB, 2, 2, 2, 2, 4, 2).permute(0, 3, 4, 2, 8, 5, 6, 1, 7, 9).reshape(T, KB, 1024, 2)
    cb = c[..., 0] | (c[..., 1] << 4)
    tabb = tab.view(T, 2, 8, KB, 8).permute(0, 3, 1, 2, 4).reshape(T, KB, 128).int()
    wc = torch.cat([lo8, cb, tabb], -1).to(torch.uint8).contiguous()
    fd = torch.stack([W[rows, ks].float(), vd[rows, ks].float()], 1).contiguous()
    return wc, rows, ks, fd


def _bfzs_pack(W, G=4):
    """W [N, K] bf16 -> wc [N/(16G)][K/128][G x 3200] (per block: half 0 of the G tiles (1664 B each), then half 1 (1536 B each)) +
    escape CSR per 16G-row tile (pos = row in tile << 13 | k; val = true, coded)."""
    N, K = W.shape
    wc, rows, ks, fd = _bfzs_zk_pack(W)
    T, KB, RT = N // 16, K // 128, 16 * G
    blk = wc.view(T // G, G, KB, 3200).permute(0, 2, 1, 3)
    h0 = torch.cat([blk[..., 0:1024], blk[..., 2048:2560], blk[..., 3072:3200]], -1).reshape(T // G, KB, G * 1664)
    h1 = torch.cat([blk[..., 1024:2048], blk[..., 2560:3072]], -1).reshape(T // G, KB, G * 1536)
    wcp = torch.cat([h0, h1], -1).contiguous()
    dev = W.device
    NTL = N // RT
    fptr = torch.zeros(NTL + 1, dtype=torch.int32, device=dev)
    if rows.numel():
        order = torch.argsort(rows // RT, stable=True)
        rows, ks, fd = rows[order], ks[order], fd[order]
        fptr[1:] = torch.cumsum(torch.bincount(rows // RT, minlength=NTL), 0).int()
        fpos = (((rows % RT) << 13) | ks).int().contiguous()
        fval = fd.contiguous()
        assert int(torch.bincount(rows // RT).max()) <= 8, "more escapes in one tile than the kernel's MAXF"
    else:
        fpos = torch.zeros(1, dtype=torch.int32, device=dev); fval = torch.zeros(2, dtype=torch.float32, device=dev)
    return {"wc": wcp, "fptr": fptr, "fpos": fpos, "fval": fval, "nfix": int(rows.numel()), "N": N, "K": K}




def prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items() if name != "router"}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    state["router"] = torch.cat([hi, lo], dim=1).contiguous()  # [256, 16384]
    state["rkc_zc"] = torch.zeros(256, dtype=torch.int64, device=r.device)   # bf16-C c19: rkc 64-bit grid counters (indexed by grid size)
    state["rkc_nsm"] = torch.cuda.get_device_properties(r.device).multi_processor_count
    state["rkv_zc"] = torch.zeros(8, dtype=torch.int32, device=r.device)   # bf16-C c28c: rk grid counters (indexed by token tiles)
    if tuple(r.shape) == (256, 8192) and r.dtype == torch.float32:
        state["dzr_w"] = _bfdzr_pack(r)   # bf16-C DZR: router at 2 <= m <= 16
    # rq router (m 2..16): hi/lo as rows 0-7 / 8-15 of one mma tile, pre-permuted [RG][S][warp][step][tile][half][lane] (AT2, S8)
    _H = torch.stack([hi, lo], 0).contiguous().view(2, 16, 2, 8, 8, 8, 4, 4, 8)  # h, rg, a, g, s, w, i, t, e
    state["rq_w"] = _H.permute(1, 4, 5, 6, 2, 0, 3, 7, 8).contiguous().view(-1)
    # m <= 8: one 16-row tile per CTA (AT1, S8, 256 CTAs): [RG 32][S 8][warp][step][tile][half][lane]
    _H1 = torch.stack([hi, lo], 0).contiguous().view(2, 32, 1, 8, 8, 8, 4, 4, 8)
    state["rq_w1"] = _H1.permute(1, 4, 5, 6, 2, 0, 3, 7, 8).contiguous().view(-1)
    # pooler m65..128 (bf16-A pg): W repacked [N/64][K/64][64 rows x 128 B], each 64-k stage in SW128 K-major smem layout
    _pw = weights["pooler"].contiguous().view(64, 64, 128, 64).permute(0, 2, 1, 3).contiguous().view(64, 128, 64, 8, 8)
    _sel = torch.arange(8, device=r.device)[None, :] ^ (torch.arange(64, device=r.device)[:, None] % 8)
    state["pg_pooler"] = torch.gather(_pw, 3, _sel.view(1, 1, 64, 8, 1).expand(64, 128, 64, 8, 8)).contiguous().view(torch.uint8).view(-1)
    state["pg_nodbg"] = torch.empty(0, dtype=torch.int64, device=r.device)
    dev = r.device
    state["ws"] = torch.zeros(32 * 8192 * 32, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(1024, dtype=torch.int32, device=dev)
    state["rws"] = torch.zeros(256 * 256, dtype=torch.float32, device=dev)  # router split-K partials, kept zeroed
    state["rcnt"] = torch.zeros(64, dtype=torch.int32, device=dev)
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        z = _zpack(weights[name].contiguous())
        if z["nfix"] <= weights[name].numel() // 10000:
            state["z_" + name] = z
    _lt_prepare(state, weights)
    _lw0_prepare(state, weights)   # LW0 (prefill-B): zero-workspace cuBLASLt picks, verify-16 / verify-32
    state["zr7"] = {layer: _zrow_pack(weights[layer].contiguous()) for layer in sorted({l for l, _ in ZR7_CFG})}
    if ("unpooler", 8) in ZR7_CFG:  # bf16-B b7: the m <= 8 unpooler computes only the first 1024 rows (64 tiles): slice of the full pack
        Pu = state["zr7"]["unpooler"]
        state["zr7s"] = {"unpooler": dict(Pu, wc=Pu["wc"][:64].contiguous(), tptr=Pu["tptr"][:65].contiguous(), N=1024)}
    state["zr7sb"] = {key: _zrow_pack_sb(weights[key[0]].contiguous(), key[1]) for key in sorted({(l, c[8]) for (l, _m), c in ZR7_CFG.items() if c[8] > 1})}
    state["zr7pk"] = {}
    for (layer, _m), c in ZR7_CFG.items():  # bf16-B: one-bulk-per-stage layout [row group][k block / SBK][tile][block bytes]
        if c[5] and (layer, c[0], c[8]) not in state["zr7pk"]:
            P = state["zr7"][layer] if c[8] == 1 else state["zr7sb"][(layer, c[8])]
            T = P["N"] // 16
            state["zr7pk"][(layer, c[0], c[8])] = P["wc"].view(T // c[0], c[0], P["wc"].shape[1], -1).permute(0, 2, 1, 3).contiguous()
    if tuple(state["o"].shape) == (8192, 1024) and state["o"].dtype == torch.bfloat16:
        state["or16"] = _or_pack(state["o"])   # prefill-A OR: o at m = 16
    if tuple(state["unpooler"].shape) == (8192, 4096) and state["unpooler"].dtype == torch.bfloat16:
        state["ufe"] = _ufe_pack(state["unpooler"][:1024])   # prefill-A UFE: unpooler slice at m = 1 and 8
    if tuple(state["unpooler"].shape) == (8192, 4096) and state["unpooler"].dtype == torch.bfloat16:   # bf16-C BFCZ: unpooler m = 128
        dev = state["unpooler"].device
        try:   # bf16-C c13: > 8 escapes in a 128-row tile -> no BFCZ pack; unpooler m 128 keeps its cuBLAS path
            state["bfcz_up"] = _bfcz_pack(state["unpooler"])
        except AssertionError:
            pass
        state["bfcz_ws"] = torch.zeros(64 * 2 * 64 * 128, dtype=torch.float32, device=dev)
        state["bfcz_sy"] = torch.zeros(8192, dtype=torch.int32, device=dev)
        state["bfcz_st"] = torch.zeros(8 * 264, dtype=torch.int64, device=dev)
    if tuple(state["pooler"].shape) == (4096, 8192) and state["pooler"].dtype == torch.bfloat16:   # bf16-C BFCQ: pooler m = 128
        _bfcq_setup(state)
    if tuple(state["o"].shape) == (8192, 1024) and state["o"].dtype == torch.bfloat16:   # bf16-C DZOF: o at m = 1 / 8 (gen_c14.py)
        try:
            state["dzof_o"] = _bfdzof_pack(state["o"])
        except AssertionError:   # > 128 escapes in a 64-row CTA: o keeps zrg (m1) / BFZS lean (m8)
            pass
    for layer in sorted({l for l, _m in ZS_CFG}):   # bf16-C BFZS: 64-row-tile z12 packs for the small-m shapes
        w = state[layer]
        if w.dtype == torch.bfloat16 and w.dim() == 2 and w.shape[0] % 64 == 0 and w.shape[1] % 128 == 0:
            try:   # bf16-C c13: > 8 escapes in a 64-row tile -> no BFZS / BFZQ pack for this layer; its zrow / generic path stays
                state["zs_" + layer] = _bfzs_pack(w)
            except AssertionError:
                pass
    state["zs_st"] = torch.zeros(8 * 264, dtype=torch.int64, device=weights["pooler"].device)
    state['nflt'] = _nflt_prepare(weights)   # bf16-C c22: NFLT pinned cuBLASLt plans (m = 256)
    _vjxr_prepare(weights, state)   # bf16-C c23 / c24: VJXR per-row public packs
    _nfx_prepare(weights, state)   # bf16-C c25: NFX
    _nfr_prepare(weights, state)   # bf16-C c27: NFR
    _e2_qbig_late(state)   # E2 Oct 30: qkvbig W pack, built last
    _e2_rk_late(state)   # E2 Oct 30: router hi | lo pack, built last
    _gvq_prepare(weights, state)   # bf16-C gvqr: per-row 12-bit qkv_gate pack for m 2..8 (none if a warp's escape list holds > 8)
    return state


# router (hi|lo shared-x TMA + wgmma kernel): m bound -> (splits S, token tile, stages, global tail)
ROUTER_CFG = [(1, (64, 16, 4, 1)), (16, (16, 16, 8, 1)), (32, (16, 32, 8, 1)), (64, (16, 64, 6, 0)),
              (128, (16, 128, 6, 0)), (256, (8, 128, 6, 0))]


# router m17..256 (bf16-A rtp): rt_kernel mainloop + push split-K tail; (token tile, stages, splits) per m bucket
RTP_CFG = [(32, 4, 16), (64, 6, 16), (128, 5, 16), (128, 6, 8)]  # m<=32 ring 4 deep (bf16-A F15)


def _bfc_rng(layer, m):
    """bf16-C c16: the scored m whose kernel config covers this m (configs size their tiles by these bounds)."""
    return (layer, 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else m)


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.clone(memory_format=torch.contiguous_format)  # every kernel here uses 16 B vector loads of x
    if layer == "qkv_gate" and 2 <= m <= 8 and "gvq" in state and tuple(x.shape) == (m, k) and x.dtype == torch.bfloat16 and n == state["gvq"]["N"] and k == state["gvq"]["K"]:
        _o = _gvq_run(x, n, state["gvq"])   # bf16-C gvqr: chenwainuo's public gv with per-row windows (gen_gvqr.py)
        if _o is not None:
            return _o
    if (layer, m) in NFX_ROUTES and tuple(x.shape) == (m, k) and x.dtype == torch.bfloat16:   # bf16-C c25: NFX (NathenFernandes families)
        _o = _nfx_run(x, layer, m, n, state)
        if _o is not None:
            return _o
    if (layer, m) in NFR_ROUTES and tuple(x.shape) == (m, k) and x.dtype == torch.bfloat16:   # bf16-C c27: NFR (per-row bases)
        _o = _nfr_run(x, layer, m, n, state)
        if _o is not None:
            return _o
    _vk = _vjxr_kind(layer, m, state)   # bf16-C c23: VJXR (public vjeux kernels, per-row windows) on the routed rows
    if _vk is not None and tuple(x.shape) == (m, k) and x.dtype == torch.bfloat16:
        return _vjx._run((_vk,), x, layer, m, n, k, state["vjxr"])
    if m == 256 and (256, layer) in state.get('nflt', {}).get('configs', {}):   # bf16-C c22: NFLT (NathenFernandes pinned plans)
        _o = _nflt_run(x, layer, n, state['nflt'])
        if _o is not None:
            return _o
    if layer == "o" and m <= 8 and n == 8192 and "dzof_o" in state and tuple(x.shape) == (m, 1024) and x.dtype == torch.bfloat16:
        P = state["dzof_o"]   # bf16-C DZOF (gen_c14.py)
        out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
        _bfdzof.bfdzof_run(P["wc"], x, out, P["fptr"], P["fpos"], P["fval"], P["rofs"], 8, 4, 2)
        return out
    if layer == "qkv_gate" and 33 <= m <= 128 and "zs_qkv_gate" in state and tuple(x.shape) == (m, k) and x.dtype == torch.bfloat16 and n == state["zs_qkv_gate"]["N"]:
        P = state["zs_qkv_gate"]   # bf16-C BFZQ (gen_c8.py; any 33 <= m <= 128 since gen_c16.py)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _bfzq.bfzq_run(P["wc"], x, out, P["fptr"], P["fpos"], P["fval"], n, k, 128, 8, 3, state["zs_st"])
        return out
    zsc = ZS_CFG.get((layer, m)) or ZS_CFG.get(_bfc_rng(layer, m))   # bf16-C c16: nearby m take the scored neighbour's config
    if zsc is not None and ("zs_" + layer) in state and tuple(x.shape) == (m, k) and x.dtype == torch.bfloat16 and n == state["zs_" + layer]["N"]:
        P = state["zs_" + layer]   # bf16-C BFZS (gen_c1.py)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _bfzs.bfzs_run(P["wc"], x, out, P["fptr"], P["fpos"], P["fval"], n, k, zsc[0], zsc[1], zsc[2], 0, state["zs_st"])
        return out
    if layer == "pooler" and 33 <= m <= 128 and n == 4096 and "bfcq" in state and tuple(x.shape) == (m, 8192) and x.dtype == torch.bfloat16:
        out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)   # bf16-C BFCQ (gen_c3.py; any 33 <= m <= 128 since gen_c16.py)
        P = state["bfcq"]
        _bfcq.bfcq_run(P["wc"], x, out, state["bfcq_ws"], state["bfcq_cnt"], P["fptr"], P["fpos"], P["fval"], 4096, 8192, P["nA"], P["SB"], 5,
                       state["bfcq_st"], state["bfcq_st"])
        return out
    if layer == "unpooler" and 33 <= m <= 128 and n == 8192 and "bfcz_up" in state and tuple(x.shape) == (m, 4096) and x.dtype == torch.bfloat16:
        out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)   # bf16-C BFCZ (gen_uz1.py; any 33 <= m <= 128 since gen_c16.py)
        P = state["bfcz_up"]
        _bfcz.bfcz_run(P["wc"], x, out, state["bfcz_ws"], state["bfcz_sy"], P["fptr"], P["fpos"], P["fval"], 8192, 4096, 128, 6, 2, 0, 0,
                       state["bfcz_st"], 1)
        return out
    if layer == "o" and m == 16 and "or16" in state and tuple(x.shape) == (16, 1024) and x.dtype == torch.bfloat16 and n == 8192:
        out = torch.empty((16, 8192), dtype=torch.bfloat16, device=x.device)   # prefill-A OR (bf16/gen_or.py)
        _or.or_run(state["or16"], x, out)
        return out
    if layer == "unpooler" and m <= 8 and "ufe" in state and tuple(x.shape) == (m, 4096) and x.dtype == torch.bfloat16 and n == 1024:
        out = torch.empty((m, 1024), dtype=torch.bfloat16, device=x.device)   # prefill-A UFE (bf16/gen_ufe.py)
        _or.ufe_run(state["ufe"], x, out, m)
        return out
    w = state[layer]
    zc7 = (ZR7_CFG.get((layer, m)) or ZR7_CFG.get(_bfc_rng(layer, m))) if ZR7_DISPATCH else None   # bf16-C c16: range fallback
    if zc7 is not None:
        P = state["zr7"][layer] if zc7[8] == 1 else state["zr7sb"][(layer, zc7[8])]
        if n != P["N"] and zc7[8] == 1 and layer in state.get("zr7s", {}):  # bf16-B b7: unpooler N=1024 slice at m <= 8
            P = state["zr7s"][layer]
        if n == P["N"] and k == P["K"] and tuple(x.shape) == (m, k):
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            wc = state["zr7pk"][(layer, zc7[0], zc7[8])] if zc7[5] else P["wc"]
            _zrow.zrow4(wc, x, out, P["tptr"], P["tpos"], P["tval"], P["N"], P["K"], m, *zc7[:4], 7, *zc7[4:])
            return out
    lw = state["lw0_pins"].get((layer, m))   # LW0 (prefill-B): zero-workspace cuBLASLt pick for this exact shape
    if lw is not None and n == lw[2] and k == lw[3] and tuple(x.shape) == (m, k):
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _lw0.lw0_run(lw[0], lw[1], x, w, out)
        return out
    if LT_DISPATCH:
        pin = state["lt_pins"].get((layer, m))
        if pin is not None and n == pin[2] and k == pin[3] and tuple(x.shape) == (m, k):
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _lt.run(pin[0], pin[1], 0, x, w, out, state["lt_ws"])
            return out
    zc = ZCFG.get((layer, bucket(m)))
    if zc is not None and ("z_" + layer) in state and x.shape[1] == k:
        z = state["z_" + layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _ext.zrg(z["wc"], x, out, z["fptr"], z["fpos"], z["fval"], n, z["K"], m, zc)
        return out
    z2 = ZR2_CFG.get((layer, m))
    if z2 is not None and ("z_" + layer) in state and x.shape[1] == k and n == state["z_" + layer]["N"]:
        z = state["z_" + layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _zrow.zr2run(z["wc"], x, out, z["fptr"], z["fpos"], z["fval"], n, z["K"], m, *z2)
        return out
    if layer == "router" and m == 1 and tuple(x.shape) == (1, 8192):  # bf16-A r1: all loads at entry, 256 CTAs x 1 expert
        out = torch.empty((1, 256), dtype=torch.float32, device=x.device)
        _ext.r1gemv(state["router"], x, out, 1)
        return out
    # rp1 reads x and W rows with 16 B vector loads and needs whole 1024-k slices and whole R-row tiles:
    # anything else (views with odd offsets/strides, other shapes) takes the general path
    if (m == 1 and x.is_contiguous() and w.is_contiguous() and x.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0
            and w.shape[1] % 1024 == 0 and n % RP1_CFG[layer][0] == 0 and x.shape[1] == k):
        R, U = RP1_CFG[layer]
        out = torch.empty((1, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        K = w.shape[1]
        _rp.rp1(w, x, out, n, K, 8192 if layer == "router" else K, R, U)
        return out
    if layer == "router" and 2 <= m <= 256 and tuple(x.shape) == (m, 8192):
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        if m <= 16 and "dzr_w" in state:
            _bfdzr.bfdzr_run(state["dzr_w"], x, out, 8 if m <= 8 else 16)   # bf16-C DZR (gen_c5.py)
        elif m <= 8:
            _ext.rqgemm(state["rq_w1"], x, out, m, 8, 1, 1, 1)
        elif m <= 16:
            _ext.rqgemm(state["rq_w"], x, out, m, 8, 2, 2, 1)
        elif RKV and m >= RKC_MIN and "rkv_zc" in state and 4 * ((m + 63) // 64) * _vjx._rk_splits(m, state["rkc_nsm"]) <= state["rkc_nsm"]:
            if _e2rk is not None and "e2rkpk" in state and "e2tpzc" in state and m <= 128 and state["rkc_nsm"] >= 128:
                _e2rk.e2tp_run(state["e2rkpk"], x, out, 16, state["e2tpzc"], 16 if m <= 32 else 32 if m <= 64 else 64)   # E2 gen_e2qp3: TPC pairs
            elif _e2rk is not None and "e2rkpk" in state:   # E2 Oct 30: rk with the round-robin hi | lo pack
                _e2rk.e2rk(state["e2rkpk"], state["router"], x, out, _vjx._rk_splits(m, state["rkc_nsm"]), state["rkv_zc"], 2)
            else:
                _vjx._get_ext().rk(state["router"], x, out, _vjx._rk_splits(m, state["rkc_nsm"]), state["rkv_zc"])   # bf16-C c28c: RKV (vjeux rk)
        elif m >= RKC_MIN and "rkc_zc" in state and 4 * ((m + 63) // 64) * RKC_S[(m + 63) // 64] <= state["rkc_nsm"]:
            _rkc.rkc_run(state["router"], x, out, state["rkc_zc"], RKC_S[(m + 63) // 64])   # bf16-C c19: RKC (gen_c19.py)
        else:
            nt, st, s = RTP_CFG[0 if m <= 32 else 1 if m <= 64 else 2 if m <= 128 else 3]
            _ext.rtpgemm(state["router"], x, out, m, nt, st, s)
        return out
    if layer == "router" and m <= 256:
        S, nt, stages, gl = next(c for mb, c in ROUTER_CFG if m <= mb)
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        _t.router(w, x, out, m, S, nt, stages, state["rws"], state["rcnt"], gl)
        return out
    if layer == "pooler" and 65 <= m <= 128 and tuple(x.shape) == (m, 8192) and n == 4096:
        out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
        _ext.pg4gemm(state["pg_pooler"], x, out, 4096, 8192, m, 2, 1, 128, 10, 6, 1, 0, 1, state["pg_nodbg"])
        return out
    c = CFG.get((layer, bucket(m)))
    if c is None:
        if layer == "router":
            return torch.mm(torch.cat([x, x], dim=1), w.t(), out_dtype=torch.float32)
        return torch.mm(x, w[:n].t())
    if c[0] == "t":  # TMA + wgmma kernel, tokens padded to 32 (TMA zero-fills rows past m)
        _, S, nt, wgs, stages, cc = c
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        _t.wgemm(w, x, out, n, w.shape[1], k, m, S, nt, wgs, stages, cc, 1)
        return out
    kind, S, rt, warps, stages, kq = c
    nj = 1 if m <= 8 else (2 if m <= 16 else 4)
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    fn = _g.skinny_g if kind == "g" else _c.skinny_c
    fn(w, x, out, state["ws"], state["cnt"], n, w.shape[1], k, m, S, rt, nj, warps, stages, kq)
    return out


# ======================================================================================================================
# Component GVQ (bf16-C gvqr, T-1209, Oct 30; ops/clean-max/bf16-C/gvq/gen_gvqr.py). PUBLIC CODE: https://github.com/chenwainuo/okc,
# commit 3d418e1625f6 (2026-10-29), file muse_bf16_proj/submission.py (sha256 bb50079be2ed...), Licensed under the Apache License,
# Version 2.0, http://www.apache.org/licenses/LICENSE-2.0 (its text: _LICENSE_CHENWAINUO below). Used: its gv kernel (12-bit format 1,
# W words straight to registers, the 9-op add decode dec1, mma.sync m16n8k16, x at use, in-CTA FP32 sum over the k-warps, emit), its
# fragment pack _pack, its 12-bit pack _c12 (dv 1) with the independent decoder _unc12, and its per-warp escape lists _gvesc.
# Changes made by bf16-C (Concept, T-1209), Oct 30 2026:
#   1. only the FMT 1 / V bit 0 (dec1) / S 1 / RT 1 / one-matrix path is kept: codec E, the bulk-copy ring, the x slab, ladder probes,
#      zeroer CTAs, split-K and cluster reductions and the router paths are removed; the kernel is templated on (MT, ST, WR, WK, KU,
#      XS, TBM, NCF, MB), launched with <<<>>>, and one instance is built: their qkv m1 / m8 geometry (WR 2, WK 16, KU 8, ST 1, x at
#      use) with TBM 1 and NCF 1;
#   2. per-row exponent windows (TBM 1): the pack picks one 8-wide window base per weight row (their _c12 picks one per matrix); each
#      lane loads one word holding the bases of its rows g, g, g + 8, g + 8 once, and dec1 adds it in place of the matrix base word;
#      escapes XOR against the row's base;
#   3. one accumulator chain (NCF 1) instead of two, which keeps the kernel at 62 registers with no local memory at 1024 threads;
#   4. Python: _gvq_frag = _pack; _gvq_c12 = _c12 (dv 1) with the per-row option and the decoder check (_gvq_unc12) adapted to it;
#      _gvq_esc = _gvesc for S 1, RT 1, one matrix; _gvq_prepare builds the pack only when every warp's escape list holds at most
#      GVQ_MAXFILL entries; kernel_fn routes qkv_gate at m 2..8 here when the pack exists.
# ======================================================================================================================
_GVQ_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace bfcgvq {
struct G { const uint4* W; const __nv_bfloat16* x; __nv_bfloat16* out; const uint32_t* esc; const uint32_t* tb; int m, N, K, KC; uint32_t T0; };

__device__ __forceinline__ uint4 gnc(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 gx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void hmma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// C byte i: bits 0-2 offset of value i, bit 7 its sign, bits 4-6 offset of value 4 + i, bit 3 the sign of value 4 + (i + 3) % 4,
// so (C & 0x87878787) + base and the same on C rotated by 4 are the high bytes of values 0-3 and 4-7 (window base <= 120).
// bf16-C: Tb is the lane's base word (bytes: base of row g, row g, row g + 8, row g + 8) under PR 1, else the matrix base x 0x01010101.
__device__ __forceinline__ void dec1(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = prmt(L0, hl, 0x5140); a[1] = prmt(L0, hl, 0x7362); a[2] = prmt(L1, hh, 0x5140); a[3] = prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void emit(const G& p, int idx, int row0, float4 v, int MT) {
  const int l = idx & 31, r = idx >> 5, n = r % MT, row = row0 + (r / MT) * 16 + (l >> 2), tok = n * 8 + 2 * (l & 3);
  __nv_bfloat16* o = p.out + (size_t)tok * p.N + row;
  o[0] = __float2bfloat16(v.x); o[8] = __float2bfloat16(v.z);
  if (tok + 1 < p.m) { o[p.N] = __float2bfloat16(v.y); o[p.N + 8] = __float2bfloat16(v.w); }
}
__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
__device__ __forceinline__ bool live(int idx, int MT, int m) { return ((idx >> 5) % MT) * 8 + 2 * (idx & 3) < m; }

template <int MT, int ST, int WR, int WK, int KU, int XS, int TBM, int NCF, int MB>
__global__ void __launch_bounds__(WR * WK * 32, MB) gvq(G p) {
  constexpr int NL = 3, NW = WR * WK, NT = NW * 32, NI = WR * MT * 32, NC = (MT >= 2 || NCF) ? 1 : 2, XB = XS ? 1 : ST;
  extern __shared__ __align__(16) uint8_t smem[];
  float4* red = (float4*)smem;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = w % WR, wk = w / WR, g = lane >> 2, t = lane & 3;
  const int bz = blockIdx.x, bx = blockIdx.y;
  p.x += (size_t)bz * MT * 8 * p.K; p.out += (size_t)bz * MT * 8 * p.N; p.m = min(MT * 8, p.m - bz * MT * 8);
  const int c0 = wk * KU, row0 = bx * WR * 16;
  const size_t wo = ((size_t)(bx * WR + wr) * p.KC + c0) * (NL * 32) + lane;
  const __nv_bfloat16* xp[MT];
#pragma unroll
  for (int n = 0; n < MT; n++) xp[n] = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + c0 * 64 + t * 16;
  uint4 wb[ST][NL], xb[XB][MT][2];
  auto ld = [&](int s, int u) {
#pragma unroll
    for (int i = 0; i < NL; i++) wb[s][i] = gnc(p.W + wo + (u * NL + i) * 32);
    if (!XS) {
#pragma unroll
      for (int n = 0; n < MT; n++) { xb[s % XB][n][0] = gx(xp[n] + u * 64); xb[s % XB][n][1] = gx(xp[n] + u * 64 + 8); }
    }
  };
#pragma unroll
  for (int s = 0; s < ST; s++) if (s < KU) ld(s, s);
  // bf16-C: TBM 0 = the matrix base word from the parameter bank (theirs); 1 = the lane's per-row base word in a register;
  // 2 = per-row, parked in shared memory after the reduction area and reloaded at each unit (no register held across the loop)
  const uint32_t Tb = TBM ? __ldg(p.tb + (size_t)(bx * WR + wr) * 8 + g) : p.T0;
  uint32_t tbs = 0;
  if constexpr (TBM == 2) {
    tbs = (uint32_t)__cvta_generic_to_shared(smem + (WK > 1 ? WK * NI * 16 : 0)) + threadIdx.x * 4;
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(tbs), "r"(Tb) : "memory");
  }
  uint32_t e = p.esc[((size_t)bx * NW + w) * 32 + lane], nx = __shfl_sync(~0u, e, 0);
  int ep = 0;
  float acc[MT][NC][4];
#pragma unroll
  for (int n = 0; n < MT; n++)
#pragma unroll
    for (int c = 0; c < NC; c++) acc[n][c][0] = acc[n][c][1] = acc[n][c][2] = acc[n][c][3] = 0.f;
  auto step = [&](const int u, const int s) {
    uint32_t A[16], B[MT][8];
    uint4 xd[XS == 2 ? MT : 1][2];
    if (XS == 2) {
#pragma unroll
      for (int n = 0; n < MT; n++) { xd[n][0] = gx(xp[n] + u * 64); xd[n][1] = gx(xp[n] + u * 64 + 8); }
    }
    const uint4* q = wb[s];
    uint32_t tb_ = Tb;
    if constexpr (TBM == 2) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(tb_) : "r"(tbs));
    dec1(q[0].x, q[0].y, q[2].x, tb_, A); dec1(q[0].z, q[0].w, q[2].y, tb_, A + 4);
    dec1(q[1].x, q[1].y, q[2].z, tb_, A + 8); dec1(q[1].z, q[1].w, q[2].w, tb_, A + 12);
#pragma unroll
    for (int n = 0; n < MT; n++) {
      uint4 b0, b1;
      if (XS == 2) { b0 = xd[n % (XS == 2 ? MT : 1)][0]; b1 = xd[n % (XS == 2 ? MT : 1)][1]; }
      else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }
      B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;
    }
    if (u + ST < KU) ld(s, u + ST);
    while ((nx >> 20) == (uint32_t)u) {
      if (lane == (int)((nx >> 15) & 31)) {
        const uint32_t r = (nx >> 11) & 15, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);
#pragma unroll
        for (int i = 0; i < 16; i++) if (i == (int)r) A[i] ^= xr;
      }
      nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;
    }
#pragma unroll
    for (int qq = 0; qq < 4; qq++)
#pragma unroll
      for (int n = 0; n < MT; n++) hmma(acc[n][qq % NC], A + 4 * qq, B[n][2 * qq], B[n][2 * qq + 1]);
  };
#pragma unroll
  for (int u = 0; u < KU; u++) step(u, u % ST);
  float4 f[MT];
#pragma unroll
  for (int n = 0; n < MT; n++) {
    f[n] = make_float4(acc[n][0][0], acc[n][0][1], acc[n][0][2], acc[n][0][3]);
#pragma unroll
    for (int c = 1; c < NC; c++) add4(f[n], make_float4(acc[n][c][0], acc[n][c][1], acc[n][c][2], acc[n][c][3]));
  }
  if (WK == 1) {
#pragma unroll
    for (int n = 0; n < MT; n++) if (n * 8 + 2 * t < p.m) emit(p, (wr * MT + n) * 32 + lane, row0, f[n], MT);
    return;
  }
#pragma unroll
  for (int n = 0; n < MT; n++) red[wk * NI + (wr * MT + n) * 32 + lane] = f[n];
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v = red[idx];
#pragma unroll
    for (int qq = 1; qq < WK; qq++) add4(v, red[qq * NI + idx]);
    emit(p, idx, row0, v, MT);
  }
}

template <int MT, int ST, int WR, int WK, int KU, int XS, int TBM, int NCF, int MB>
static int64_t gvql(const G& p, cudaStream_t st) {
  constexpr int NI = WR * MT * 32;
  if (p.N % (16 * WR) || p.K != WK * KU * 64 || p.m < 1 || p.m > 8 * MT) return -1;
  const int sm = (WK > 1 ? WK * NI * 16 : 0) + (TBM == 2 ? WR * WK * 32 * 4 : 0);
  dim3 grid(1, p.N / (16 * WR), 1);
  gvq<MT, ST, WR, WK, KU, XS, TBM, NCF, MB><<<grid, WR * WK * 32, sm, st>>>(p);
  return (int64_t)cudaGetLastError();
}
template <int MT, int ST, int WR, int WK, int KU, int XS, int TBM, int NCF, int MB>
static int64_t gvqa() {   // bf16-C DIAG: registers x 1e6 + local (spill) bytes
  cudaFuncAttributes fa;
  if (cudaFuncGetAttributes(&fa, gvq<MT, ST, WR, WK, KU, XS, TBM, NCF, MB>) != cudaSuccess) { cudaGetLastError(); return -1; }
  return (int64_t)fa.numRegs * 1000000 + (int64_t)fa.localSizeBytes;
}
}  // namespace bfcgvq

int64_t gvq_attr(int64_t inst) {
  using namespace bfcgvq;
  switch (inst) {
    case 0: return gvqa<1, 1, 2, 16, 8, 2, 1, 1, 1>();
  }
  return -2;
}

int64_t gvq_run(int64_t inst, at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor esc, at::Tensor tb, int64_t T0) {
  using namespace bfcgvq;
  G p;
  p.W = (const uint4*)W.data_ptr(); p.x = (const __nv_bfloat16*)x.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr(); p.tb = (const uint32_t*)tb.data_ptr();
  p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = p.K / 64; p.T0 = (uint32_t)T0;
  auto st = at::cuda::getCurrentCUDAStream();
  switch (inst) {
    case 0: return gvql<1, 1, 2, 16, 8, 2, 1, 1, 1>(p, st);
  }
  return -2;
}
"""
_gvq = load_inline(name="bfc_bf16_gvq_v1", cpp_sources="int64_t gvq_run(int64_t inst, at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor esc, at::Tensor tb, int64_t T0); int64_t gvq_attr(int64_t inst);",
                   cuda_sources=_GVQ_SRC, functions=["gvq_run", "gvq_attr"], with_cuda=True,
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])

_GVQ_OS = (0, 8, 16, 24, 4, 12, 20, 28)   # code bit offset of value v's 3-bit window offset (their _OS[1])
_GVQ_SS = (7, 15, 23, 31, 11, 19, 27, 3)   # code bit of value v's sign (their _SS[1])
GVQ_MAXFILL = 8   # escape entries per warp above which the route is not used (bfC-realproj13: fill <= 8 gained on every real slice, 13 lost)


def _gvq_frag(w):
    """bf16 [N, K] -> A fragments [N/16, K/64, 4 steps, 32 lanes, 8] (K permuted so each lane's 16 k are contiguous)."""
    N, K = w.shape
    W = w.view(N // 16, 16, K // 64, 4, 4, 4)  # mt, i, ch, t, j, e
    lo, hi = W[:, :8], W[:, 8:]
    fr = torch.stack((lo[..., 0], lo[..., 1], hi[..., 0], hi[..., 1], lo[..., 2], lo[..., 3], hi[..., 2], hi[..., 3]), -1)
    return fr.permute(0, 2, 4, 1, 3, 5).contiguous().view(N // 16, K // 64, 4, 32, 8)


def _gvq_rows(dev):
    """[32, 8]: the tile row (0..15) of value v in lane l's 8 values (rows g = l // 4 for v in 0, 1, 4, 5 and g + 8 otherwise)."""
    return (torch.arange(32, device=dev) // 4)[:, None] + torch.tensor([0, 0, 8, 8, 0, 0, 8, 8], device=dev)[None, :]


def _gvq_unc12(data, B, esc):
    """independent decoder (mirrors the kernel's byte permutes; B = per-row window bases [T, 16])"""
    T, KC = data.shape[:2]
    dev = data.device
    w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 0xffffffff
    L = torch.stack([w[:, :, 0, :, i] for i in range(4)] + [w[:, :, 1, :, i] for i in range(4)], 2).view(T, KC, 4, 2, 32)
    C = w[:, :, 2].permute(0, 1, 3, 2)
    off = (C[..., None] >> torch.tensor(_GVQ_OS, device=dev)) & 7
    sgn = (C[..., None] >> torch.tensor(_GVQ_SS, device=dev)) & 1
    Bv = B.long().gather(1, _gvq_rows(dev).view(1, 256).expand(T, 256)).view(T, 1, 1, 32, 8)
    hi = (Bv + off) | (sgn << 7)
    lob = (L.permute(0, 1, 2, 4, 3)[..., None] >> (8 * torch.arange(4, device=dev))) & 255
    val = (hi << 8) | lob.reshape(T, KC, 4, 32, 8)
    if len(esc):
        t, c, j, l, v, x = esc.t()
        val[t, c, j, l, v] ^= x << 8
    return val.int()


def _gvq_c12(fr, per_row):
    """fragments [T, KC, 4, 32, 8] -> (data uint8 [T, KC, 3, 32, 16], tb int32 [T, 8], T0, escapes [E, 6] (tile, ch, j, lane, v, xor))
    or None; the window base per weight row if per_row, else one per matrix (their _c12, dv 1)."""
    T, KC = fr.shape[:2]
    dev = fr.device
    b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 0xffff
    h7, sg = (b >> 8) & 127, b >> 15
    rows = _gvq_rows(dev)
    if per_row:
        key = (torch.arange(T, device=dev).view(T, 1, 1, 1, 1) * 16 + rows.view(1, 1, 1, 32, 8)) * 128 + h7
        cnt = torch.bincount(key.flatten(), minlength=T * 16 * 128).view(T, 16, 128)
        B = cnt.unfold(2, 8, 1).sum(-1).argmax(-1)   # [T, 16]: window start 0..120
        del key, cnt
    else:
        B = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax().view(1, 1).expand(T, 16).contiguous()
    Bv = B.gather(1, rows.view(1, 256).expand(T, 256)).view(T, 1, 1, 32, 8).int()
    d = h7 - Bv
    inw = (d >= 0) & (d < 8)
    d = torch.where(inw, d, torch.zeros_like(d)).long()
    C = ((d << torch.tensor(_GVQ_OS, device=dev)) | (sg.long() << torch.tensor(_GVQ_SS, device=dev))).sum(-1)
    C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
    lo = (b & 255).to(torch.uint8)
    p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
    data = torch.stack((p0, p1, p2), 2).contiguous()
    ei = (~inw).nonzero()
    ix = tuple(ei.t())
    esc = torch.cat((ei, (h7[ix] ^ Bv.expand_as(h7)[ix])[:, None].long()), 1)
    if not torch.equal(_gvq_unc12(data, B, esc), b):
        return None
    tb = (B[:, :8] | (B[:, :8] << 8) | (B[:, 8:] << 16) | (B[:, 8:] << 24)).int().contiguous()
    T0 = 0 if per_row else int(B[0, 0]) * 0x01010101
    return data, tb, T0, esc


def _gvq_esc(esc, T, wr, wk, ku):
    """per-warp escape lists for one launch geometry (32 entries per warp, sorted by unit); None if a list overflows (their _gvesc, S 1)."""
    gx_, nw = T // wr, wr * wk
    out = torch.full((gx_ * nw * 32,), -1, dtype=torch.int64, device=esc.device)
    if len(esc):
        t, c, j, l, v, x = esc.t()
        gw = (t // wr) * nw + ((c // ku) % wk) * wr + t % wr
        seq = c % ku
        o = torch.argsort(gw * 4096 + seq)
        gw, ent = gw[o], ((seq << 20) | (l << 15) | ((j * 4 + v // 2) << 11) | ((v % 2) << 10) | x)[o]
        rank = torch.arange(len(gw), device=gw.device) - torch.searchsorted(gw, gw)
        if int(rank.max()) >= 32:
            return None
        out[gw * 32 + rank] = ent
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).int()


def _gvq_prepare(weights, state):
    """bf16-C gvqr: the per-row 12-bit pack of qkv_gate for the m 2..8 route; no pack (today's route) if the pack check fails or any
    warp's escape list would hold more than GVQ_MAXFILL entries."""
    w = weights["qkv_gate"].contiguous()
    if w.dtype != torch.bfloat16 or w.dim() != 2 or w.shape[0] % 32 or w.shape[1] != 8192:
        return
    T = w.shape[0] // 16
    r = _gvq_c12(_gvq_frag(w), True)
    if r is None:
        return
    data, tb, _t0, esc = r
    L = _gvq_esc(esc, T, 2, 16, 8)
    if L is None or int((L.view(-1, 32) != -1).sum(1).max()) > GVQ_MAXFILL:
        return
    state["gvq"] = {"W": data, "tb": tb, "esc": L, "N": w.shape[0], "K": w.shape[1]}


def _gvq_run(x, n, G):
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    return out if _gvq.gvq_run(0, G["W"], x, out, G["esc"], G["tb"], 0) == 0 else None

# License of the public code used in this file, as shipped by https://github.com/chenwainuo/okc (Apache-2.0); license file sha256 1495e1e757ef4d09...
_LICENSE_CHENWAINUO = r"""
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright 2023-2024 SGLang Team

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""


# E2 gen_bgb: every import-time build is joined here, before the import finishes (a build error raises now, as it did at its
# call site); _e2rk becomes the module or None again, as _e2rk_build() returned it
for _bgb_j in _BGB_JOBS:
    _bgb_j._bgb_get()
_e2rk = _e2rk._bgb_get()
del _bgb_j
