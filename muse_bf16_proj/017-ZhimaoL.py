# okc: problem=muse_bf16_proj
# SPDX-License-Identifier: Apache-2.0
# Baseline attribution: vjeux/okc-2026 problems/muse_bf16_proj (Apache-2.0)
# [ag-special] Wave-18 Top-3: qkv256=0, p256=0, u256=0, p128=1, q128=0, u128=1, q16=0, rt8=0, rt16=0, rt32=0, rt128=2, rt256=3 (pb/ag_top3_w18_mk.py)
# [ag-special] Wave-17 Top-3: m32_pq_xb8=1, m128_xb7_stagger=0, unpooler128_xb7=0, decoupled_wx=0, rs256_streamk=0 (pb/ag_top3_w17_mk.py)
# [ag-special] Wave-16 Top-3: bf256_o256_nosync=1, bf256_postwait_fence=1, rs256_proxy_global_fence=1, full_nondet_disclosure=1 (pb/ag_top3_w16_mk.py)
# [ag-special] Wave-15 Top-3: pooler128_xb7=1, qkv32_kps2=1, unpooler32_kps2=1, o128_tiled_st9=1 (pb/ag_top3_w15_mk.py)
# [ag-special] Wave-14 Top-3 (w14p): router=w10, no_defer_zero=1, clean_parity=1, HAS_SUB=1, gc_postloop=1, p32_kps2=1, bf256_o=1, bf256_qkv=1 (pb/ag_top3_w14_mk.py)
# [ag-special] v17_ag_pde3c.py = v17_pd_e2.py + pj_gemm ALT epilogue DL/P4 overlap + m128w SK<7 stage-0-deferred slice zeroing (pb/ag_mk_proj.py)
# [proj-def] v17_pd_e2 = v17_pd_e with the qkv cuBLAS window 232..238 (m 239..241 keep the pinned lt; pb/pd_mk_e.py --e2)
# [proj-def] v17_pd_e = v17_pd_d + nearby-shape dispatch (baseline GEMM in the losing m windows, router m 257..512 chunked, pooler m 161..192 on the pinned cuBLASLt config; pb/pd_mk_e.py)
# [proj-def] v17_pd_d = v17_pd_a + o m 1 on gxt MT 8 (pb/pd_mk_c.py)
# [proj-def] v17_pd_a = v17_pbl_b3 + m128 routes on 12-bit W (WF 1) with EM 9 and a cheaper escape capture (pb/pd_mk_a.py).
# [proj-b] v17_pbl_b3.py = v17_pbl_a.py + o m 65..128 on ok_k (pb/pb_mk_ra.py)
# [proj-b] v17_pbl_a.py = v17_gx_dlt.py + m128w XB 2 epilogue for ['qkv_gate', 'pooler', 'unpooler'] + qkv m 2..8 on g1k (pb/pb_mk_ra.py)
# [proj-b / w18] numerics & determinism disclosure: on active split-K L2-reduce BF16 routes — m128w (pooler / qkv_gate /
# unpooler at m 17..32 [cids 28, 29, 20] and m 65..128 [cids 31, 7, 33], excluding _PE_MM _mm windows; plus qkv_gate
# m 9..16 / m256w verify-32 only if enabled via CLI) and bf256 rs256_k (qkv_gate at m 145..256, SK 7) — each CTA's fp32 partial
# is rounded to bf16 and summed in L2 via hardware noftz bf16 atomic add (cp.reduce.async.bulk.tensor.2d...add on XB=2 cids 7,
# 20 & rs256_k, and red.global.add.noftz.v4.bf16x2 on XB=8 all-LSU staggered cids 28, 29, 31, 33); outputs on SK>2 BF16 routes
# (and router m 2..512 FP32 split-K red.global.add.v4.f32: rwg_k at m 2..32 [SK 32/16] and rwg2_k at m 33..128 [SK 16] and
# m 129..512 [SK 8, chunked <=256 above 256]) are therefore not bitwise deterministic run to run (atomic reduce order).
# Accumulation is pure fp32 everywhere else — including SK<=2 BF16 routes (unpooler m 17..32 cid 20 & m 97..128 cid 33),
# bf256 SK=1 zero-split-K routes ok128_k (o m 103..128) and ok256_k (o m 240..256), and pinned cuBLASLt routes (_PE_LT pooler
# m 161..192, pooler m 208..256, unpooler m 240..256), which are bitwise deterministic run to run.
# Measured receipt (Box C H200, lv_lt_check.py --stress 50 [1,864 checks] + 50-seed x {normal, outliers} [3,000 checks] +
# 20-repeat stability sweep across all 30 layer x m benchmark shapes & nearby m): worst error 42.5% of official tolerance
# (qkv_gate 42.5%, pooler 35.6%, unpooler 28.7%, router 3.6%, o 1.2%; pb_acc50 m {65, 96, 127, 128}: 42% vs bank XB 1 25%),
# 0 check failures.
# [layer-verify] lt layer (lv_mk_lt.py; at the end of this file): qkv_gate / o / pooler / unpooler at m around 256 by
# cuBLASLt with pinned configs from our own exhaustive search (muse_bf16_proj/lv_lt_search.py). Credit: the search was seeded
# with the judged configs of NathenFernandes' public muse-bf16-proj v18 entry (MIT License); the shipped unpooler config is
# identical to that entry's, pooler and qkv_gate share its algorithm configs with a different operand layout. The search
# harness and all code here are ours.
# [proj-tails] ESCD (pj_esc.py) grafted onto v15_m128g.py (md5 890e7fd2)
# [proj-tails] g12 TAIL2 epilogue (g12_tail.py) on v14_pk_b.py; unpooler m8 route: k
"""v5: v4_best structure + CUDA load_inline streaming kernels.

Stage 1 (this file): hand CUDA FFMA streaming GEMV/GEMM for the memory-bound
m <= 8 buckets of all four BF16 layers (qkv_gate/o/pooler/unpooler-slice) plus a
fused hi/lo router GEMV (fp32 atomics over split-K). Design notes:

  - W stays natural [N, K] bf16 row-major; each warp owns R consecutive rows and
    streams them with 128-bit __ldcs loads (evict-first: no reuse, keep L2 for x),
    k advancing 256 elems/warp-step (32 lanes x 8 bf16).
  - x is read through __ldg (L1-cached; every warp reads the same m*K*2 <= 128KB,
    so after first touch it is L1/L2-hot). R rows per warp amortize the x converts
    and the L1 traffic (x bytes per W byte = MT/R).
  - fp32 accumulators, 5-level shfl butterfly reduce, direct bf16 stores (no
    split-K for the big four: warps = N/R chosen so CTAs/SM lands near an integer).
  - router: hi/lo BF16 pair rows interleaved [512, K]; one warp owns a (hi,lo)
    pair over a K/SK slice; fp32 atomicAdd into a pre-zeroed [m, 256] fp32 out.
    Probe rows stay exact: non-hit slices add exact 0.0 in fp32.
  - m is masked everywhere (MT=1 bucket for m==1, MT=8 for 2..8): shape-generic;
    guards fall through to v4's Triton winners, then cuBLAS.

Everything else (m 9..32 Triton streaming dot winners, router Triton fused
m 9..128, cuBLAS/baseline fallbacks) is v4_best verbatim. CUDA-graph capturable:
plain kernel launches on the current stream, allocations via the capture pool.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
import concurrent.futures as _lv_cf

_LV_WORKERS = 4  # [layer-verify] lv_mk_lt --parbuild: concurrent extension builds (host memory: ~3.5 GB each at peak)


class _LvExt:
    """[layer-verify] a load_inline extension built on a worker thread; attribute access waits for the build."""
    _pool = _lv_cf.ThreadPoolExecutor(max_workers=_LV_WORKERS)

    def __init__(self, **kw):
        self._f = _LvExt._pool.submit(load_inline, **kw)
        _LV_FUTS.append(self._f)

    def __getattr__(self, name):
        return getattr(self._f.result(), name)


_LV_FUTS = []

try:  # the baseline's own GEMM dispatch -- used for every fallback shape
    from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

    def _mm(x, w):
        return _bf16_gemm_dispatch_impl(x, w, None)
except Exception:  # pragma: no cover - judge image always has sglang
    def _mm(x, w):
        return torch.mm(x, w.t())

# ------------------------------------------------------------------ CUDA kernels
_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

// bf16 pair (packed in a u32) -> two fp32, 1 int op each.
__device__ __forceinline__ float blo(unsigned u) { return __int_as_float(u << 16); }
__device__ __forceinline__ float bhi(unsigned u) { return __int_as_float(u & 0xffff0000u); }

__device__ __forceinline__ float dot8(uint4 w, uint4 x, float acc) {
  acc = fmaf(blo(w.x), blo(x.x), acc);
  acc = fmaf(bhi(w.x), bhi(x.x), acc);
  acc = fmaf(blo(w.y), blo(x.y), acc);
  acc = fmaf(bhi(w.y), bhi(x.y), acc);
  acc = fmaf(blo(w.z), blo(x.z), acc);
  acc = fmaf(bhi(w.z), bhi(x.z), acc);
  acc = fmaf(blo(w.w), blo(x.w), acc);
  acc = fmaf(bhi(w.w), bhi(x.w), acc);
  return acc;
}

// out[i, n] = sum_k x[i, k] * W[n, k];  warp owns rows [wid*R, wid*R+R), full K.
// U = k-steps per load group (all U*R W loads + U*MT x loads issued back-to-back
// for latency hiding); requires kvec % (32*U) == 0 (python-guarded).
template <int MT, int R, int U>
__global__ void gemv_ffma_k(const uint4* __restrict__ W, const uint4* __restrict__ X,
                            __nv_bfloat16* __restrict__ out, int m, int N, int kvec) {
  int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  size_t row0 = (size_t)wid * R;
  if (row0 >= (size_t)N) return;
  const uint4* wp = W + row0 * kvec;
  float acc[2][R][MT];
#pragma unroll
  for (int p = 0; p < 2; p++)
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
      for (int i = 0; i < MT; i++) acc[p][r][i] = 0.f;

  for (int kv = lane; kv < kvec; kv += 32 * U) {
    uint4 wv[U][R], xf[U][MT];
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int r = 0; r < R; r++) wv[u][r] = __ldcs(wp + (size_t)r * kvec + kv + 32 * u);
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int i = 0; i < MT; i++)
        xf[u][i] = (MT == 1 || i < m) ? __ldg(X + (size_t)i * kvec + kv + 32 * u)
                                      : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int i = 0; i < MT; i++)
          acc[u & 1][r][i] = dot8(wv[u][r], xf[u][i], acc[u & 1][r][i]);
  }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      float v = acc[0][r][i] + acc[1][r][i];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == i && (MT == 1 || i < m))
        out[(size_t)i * N + row0 + r] = __float2bfloat16(v);
    }
}

// Router: Wp = [2*NR, K] bf16, rows 2j / 2j+1 = hi_j / lo_j. Warp (j, sk) owns the
// pair over K-slice sk; fp32 atomicAdd into pre-zeroed out[m, NR].
template <int MT, int U>
__global__ void gemv_router_k(const uint4* __restrict__ Wp, const uint4* __restrict__ X,
                              float* __restrict__ out, int m, int NR, int kvec, int SK) {
  int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  int j = wid / SK, sk = wid - j * SK;
  if (j >= NR) return;
  int kchunk = kvec / SK;
  int k0 = sk * kchunk;
  const uint4* hp = Wp + (size_t)(2 * j) * kvec + k0;
  const uint4* lp = hp + kvec;
  float acc[2][MT];
#pragma unroll
  for (int p = 0; p < 2; p++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[p][i] = 0.f;

  for (int kv = lane; kv < kchunk; kv += 32 * U) {
    uint4 hv[U], lv[U], xf[U][MT];
#pragma unroll
    for (int u = 0; u < U; u++) {
      hv[u] = __ldcs(hp + kv + 32 * u);
      lv[u] = __ldcs(lp + kv + 32 * u);
    }
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int i = 0; i < MT; i++)
        xf[u][i] = (MT == 1 || i < m) ? __ldg(X + (size_t)i * kvec + k0 + kv + 32 * u)
                                      : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int i = 0; i < MT; i++)
        acc[u & 1][i] = dot8(lv[u], xf[u][i], dot8(hv[u], xf[u][i], acc[u & 1][i]));
  }
#pragma unroll
  for (int i = 0; i < MT; i++) {
    float v = acc[0][i] + acc[1][i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == i && (MT == 1 || i < m)) atomicAdd(out + (size_t)i * NR + j, v);
  }
}

// ------------------------------------------------------------------ mma stream
// One warp owns an 8-column strip of out (n0 = ncol*8) over K/SK. W is PREPACKED
// (prepare-time) so each 64-k group of a strip is one contiguous 1KB block holding
// the exact mma B-fragments: lane t reads 2 uint4 = b-pairs for 4 mmas. x is staged
// per-CTA in shared (bf16, zero-padded rows >= m) and read via ldmatrix.
__device__ __forceinline__ void mma16816(float* c, unsigned a0, unsigned a1, unsigned a2,
                                         unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldm_x4(unsigned& a0, unsigned& a1, unsigned& a2,
                                       unsigned& a3, unsigned saddr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
               : "r"(saddr));
}
__device__ __forceinline__ void ldm_x2(unsigned& a0, unsigned& a2, unsigned saddr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(a0), "=r"(a2)
               : "r"(saddr));
}
__device__ __forceinline__ void cp16(__nv_bfloat16* smem, const __nv_bfloat16* gmem) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}

// MR: padded A rows (8 / 16 / 32). SPLIT: 0 -> bf16 direct store; 1 -> fp32 partials
// P[sk][m][NOUT]. G: 64k-groups in flight. A-fragments come straight from x via
// predicated __ldg u32 loads: x is tiny (<= 512KB) and the same addresses are read
// by every n-strip warp, so after first touch they are L1/L2-hot; W (__ldcs,
// evict-first) never displaces them.
template <int MR, int SPLIT, int G>
__global__ void __launch_bounds__(256, 1)
mma_stream_k(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ X,
             void* __restrict__ out, int m, int NOUT, int K, int SK) {
  extern __shared__ __nv_bfloat16 xs[];  // [MR][kslice + 8] (pad -> 16B ldmatrix skew)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int WPC = blockDim.x >> 5;
  const int nb = blockIdx.x / SK, sk = blockIdx.x - nb * SK;
  const int ncol = nb * WPC + warp;
  const int kslice = K / SK, kstart = sk * kslice;
  const int g = lane >> 2, cc = lane & 3;
  const int SP = kslice + 8;

  float c0[4] = {0.f, 0.f, 0.f, 0.f};
  float c1[4] = {0.f, 0.f, 0.f, 0.f};  // MR==32 second m-tile

  {  // stage x[0..MR)[kstart..kstart+kslice) once: cp.async (deep HW queue, no
     // per-thread load->store register chains); zero-pad rows >= m with plain stores
    const int nu4 = kslice >> 3;
    for (int idx = threadIdx.x; idx < MR * nu4; idx += blockDim.x) {
      int r = idx / nu4, kq = idx - r * nu4;
      if (r < m)
        cp16(xs + (size_t)r * SP + (kq << 3), X + (size_t)r * K + kstart + (kq << 3));
      else
        *reinterpret_cast<uint4*>(xs + (size_t)r * SP + (kq << 3)) =
            make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
  }
  unsigned sa_lo, sa_hi = 0;
  if (MR == 8)
    sa_lo = (unsigned)__cvta_generic_to_shared(xs + (lane & 7) * SP + ((lane >> 3) & 1) * 8);
  else {
    sa_lo = (unsigned)__cvta_generic_to_shared(xs + (lane & 15) * SP + (lane >> 4) * 8);
    if (MR == 32)
      sa_hi = (unsigned)__cvta_generic_to_shared(xs + ((lane & 15) + 16) * SP + (lane >> 4) * 8);
  }

  const uint4* wb = Wp + (((size_t)ncol * (K >> 6) + (kstart >> 6)) << 6) + (lane << 1);
  for (int kk = 0; kk < kslice; kk += 64 * G) {
    uint4 u[G][2];
#pragma unroll
    for (int gg = 0; gg < G; gg++) {
      const uint4* p = wb + (((kk >> 6) + gg) << 6);
      u[gg][0] = __ldcs(p);
      u[gg][1] = __ldcs(p + 1);
    }
#pragma unroll
    for (int gg = 0; gg < G; gg++)
#pragma unroll
      for (int q = 0; q < 4; q++) {
        unsigned b0, b1;
        if (q == 0) { b0 = u[gg][0].x; b1 = u[gg][0].y; }
        else if (q == 1) { b0 = u[gg][0].z; b1 = u[gg][0].w; }
        else if (q == 2) { b0 = u[gg][1].x; b1 = u[gg][1].y; }
        else { b0 = u[gg][1].z; b1 = u[gg][1].w; }
        const unsigned koff = (unsigned)((kk + gg * 64 + q * 16) * 2);
        unsigned a0, a1 = 0u, a2, a3 = 0u;
        if (MR == 8) ldm_x2(a0, a2, sa_lo + koff);
        else ldm_x4(a0, a1, a2, a3, sa_lo + koff);
        mma16816(c0, a0, a1, a2, a3, b0, b1);
        if (MR == 32) {
          unsigned e0, e1, e2, e3;
          ldm_x4(e0, e1, e2, e3, sa_hi + koff);
          mma16816(c1, e0, e1, e2, e3, b0, b1);
        }
      }
  }
  // epilogue: D rows (g, g+8[, g+16, g+24]), cols n0 + 2*cc + {0,1}
  const int col = ncol * 8 + 2 * cc;
  if (SPLIT == 0) {
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
    if (g < m)
      *reinterpret_cast<__nv_bfloat162*>(o + (size_t)g * NOUT + col) =
          __float22bfloat162_rn(make_float2(c0[0], c0[1]));
    if (g + 8 < m)
      *reinterpret_cast<__nv_bfloat162*>(o + (size_t)(g + 8) * NOUT + col) =
          __float22bfloat162_rn(make_float2(c0[2], c0[3]));
    if (MR == 32) {
      if (g + 16 < m)
        *reinterpret_cast<__nv_bfloat162*>(o + (size_t)(g + 16) * NOUT + col) =
            __float22bfloat162_rn(make_float2(c1[0], c1[1]));
      if (g + 24 < m)
        *reinterpret_cast<__nv_bfloat162*>(o + (size_t)(g + 24) * NOUT + col) =
            __float22bfloat162_rn(make_float2(c1[2], c1[3]));
    }
  } else {
    float* P = reinterpret_cast<float*>(out) + (size_t)sk * m * NOUT;
    if (g < m) *reinterpret_cast<float2*>(P + (size_t)g * NOUT + col) = make_float2(c0[0], c0[1]);
    if (g + 8 < m)
      *reinterpret_cast<float2*>(P + (size_t)(g + 8) * NOUT + col) = make_float2(c0[2], c0[3]);
    if (MR == 32) {
      if (g + 16 < m)
        *reinterpret_cast<float2*>(P + (size_t)(g + 16) * NOUT + col) = make_float2(c1[0], c1[1]);
      if (g + 24 < m)
        *reinterpret_cast<float2*>(P + (size_t)(g + 24) * NOUT + col) = make_float2(c1[2], c1[3]);
    }
  }
}

// 13-bit compressed variant: mant plane Wm = per-(8-row strip, 64k) 512B blocks
// (lane-major 16B, byte j = sign<<7|mant7 of weight j in B-fragment order); exp
// plane We = per-(strip, 512k) blocks of 32 lanes x 80B: 128 5-bit codes as an LE
// bitstream in consumption order. bf16 bits = (mb&0x80)<<8 | e8<<7 | (mb&0x7f),
// e8 = v ? v + EB : 0 (v==0 encodes e==0: exact zeros / denormals).
template <int MR, int SPLIT>
__global__ void __launch_bounds__(256, 1)
mma_cstream_k(const uint4* __restrict__ Wm, const uint4* __restrict__ We,
              const __nv_bfloat16* __restrict__ X, void* __restrict__ out, int m,
              int NOUT, int K, int SK, int EB) {
  extern __shared__ char smem[];
  unsigned* lutE = reinterpret_cast<unsigned*>(smem);  // 1024 x u32: (e0<<7 | e1<<23)
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + 4096);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int WPC = blockDim.x >> 5;
  const int nb = blockIdx.x / SK, sk = blockIdx.x - nb * SK;
  const int ncol = nb * WPC + warp;
  const int kslice = K / SK, kstart = sk * kslice;
  const int g = lane >> 2, cc = lane & 3;
  const int SP = kslice + 8;

  float c0[4] = {0.f, 0.f, 0.f, 0.f};
  float c1[4] = {0.f, 0.f, 0.f, 0.f};

  {
    const int nu4 = kslice >> 3;
    for (int idx = threadIdx.x; idx < MR * nu4; idx += blockDim.x) {
      int r = idx / nu4, kq = idx - r * nu4;
      if (r < m)
        cp16(xs + (size_t)r * SP + (kq << 3), X + (size_t)r * K + kstart + (kq << 3));
      else
        *reinterpret_cast<uint4*>(xs + (size_t)r * SP + (kq << 3)) =
            make_uint4(0u, 0u, 0u, 0u);
    }
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
      unsigned v0 = i & 31u, v1 = (unsigned)i >> 5;
      lutE[i] = ((v0 ? v0 + (unsigned)EB : 0u) << 7) | ((v1 ? v1 + (unsigned)EB : 0u) << 23);
    }
    asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
  }
  unsigned sa_lo, sa_hi = 0;
  if (MR == 8)
    sa_lo = (unsigned)__cvta_generic_to_shared(xs + (lane & 7) * SP + ((lane >> 3) & 1) * 8);
  else {
    sa_lo = (unsigned)__cvta_generic_to_shared(xs + (lane & 15) * SP + (lane >> 4) * 8);
    if (MR == 32)
      sa_hi = (unsigned)__cvta_generic_to_shared(xs + ((lane & 15) + 16) * SP + (lane >> 4) * 8);
  }

  for (int kk = 0; kk < kslice; kk += 512) {
    const size_t g64b = (size_t)ncol * (K >> 6) + ((kstart + kk) >> 6);
    const size_t g512 = (size_t)ncol * (K >> 9) + ((kstart + kk) >> 9);
    uint4 um[8], ue4[5];
#pragma unroll
    for (int gg = 0; gg < 8; gg++) um[gg] = __ldcs(Wm + (g64b + gg) * 32 + lane);
#pragma unroll
    for (int j = 0; j < 5; j++) ue4[j] = __ldcs(We + g512 * 160 + j * 32 + lane);
    unsigned ew[20];
#pragma unroll
    for (int j = 0; j < 5; j++) {
      ew[4 * j] = ue4[j].x;
      ew[4 * j + 1] = ue4[j].y;
      ew[4 * j + 2] = ue4[j].z;
      ew[4 * j + 3] = ue4[j].w;
    }
#pragma unroll
    for (int gg = 0; gg < 8; gg++)
#pragma unroll
      for (int q = 0; q < 4; q++) {
        unsigned b[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
          const int p = q * 2 + i;
          const int off = (gg * 8 + p) * 10, wd = off >> 5, sh = off & 31;
          unsigned v10;
          if (sh <= 22)
            v10 = (ew[wd] >> sh) & 0x3FFu;
          else
            v10 = __funnelshift_r(ew[wd], ew[wd + 1], sh) & 0x3FFu;
          const unsigned mw = (p < 2) ? um[gg].x : (p < 4) ? um[gg].y
                              : (p < 6) ? um[gg].z : um[gg].w;
          const unsigned M = __byte_perm(mw, 0u, (p & 1) ? 0x7372u : 0x7170u);
          b[i] = ((M & 0x00800080u) << 8) | lutE[v10] | (M & 0x007F007Fu);
        }
        const unsigned koff = (unsigned)((kk + gg * 64 + q * 16) * 2);
        unsigned a0, a1 = 0u, a2, a3 = 0u;
        if (MR == 8) ldm_x2(a0, a2, sa_lo + koff);
        else ldm_x4(a0, a1, a2, a3, sa_lo + koff);
        mma16816(c0, a0, a1, a2, a3, b[0], b[1]);
        if (MR == 32) {
          unsigned e0_, e1_, e2_, e3_;
          ldm_x4(e0_, e1_, e2_, e3_, sa_hi + koff);
          mma16816(c1, e0_, e1_, e2_, e3_, b[0], b[1]);
        }
      }
  }
  const int col = ncol * 8 + 2 * cc;
  if (SPLIT == 0) {
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
    if (g < m)
      *reinterpret_cast<__nv_bfloat162*>(o + (size_t)g * NOUT + col) =
          __float22bfloat162_rn(make_float2(c0[0], c0[1]));
    if (g + 8 < m)
      *reinterpret_cast<__nv_bfloat162*>(o + (size_t)(g + 8) * NOUT + col) =
          __float22bfloat162_rn(make_float2(c0[2], c0[3]));
    if (MR == 32) {
      if (g + 16 < m)
        *reinterpret_cast<__nv_bfloat162*>(o + (size_t)(g + 16) * NOUT + col) =
            __float22bfloat162_rn(make_float2(c1[0], c1[1]));
      if (g + 24 < m)
        *reinterpret_cast<__nv_bfloat162*>(o + (size_t)(g + 24) * NOUT + col) =
            __float22bfloat162_rn(make_float2(c1[2], c1[3]));
    }
  } else {
    float* P = reinterpret_cast<float*>(out) + (size_t)sk * m * NOUT;
    if (g < m) *reinterpret_cast<float2*>(P + (size_t)g * NOUT + col) = make_float2(c0[0], c0[1]);
    if (g + 8 < m)
      *reinterpret_cast<float2*>(P + (size_t)(g + 8) * NOUT + col) = make_float2(c0[2], c0[3]);
    if (MR == 32) {
      if (g + 16 < m)
        *reinterpret_cast<float2*>(P + (size_t)(g + 16) * NOUT + col) = make_float2(c1[0], c1[1]);
      if (g + 24 < m)
        *reinterpret_cast<float2*>(P + (size_t)(g + 24) * NOUT + col) = make_float2(c1[2], c1[3]);
    }
  }
}

// FOLD=0: out bf16 [m,NOUT] = sum_sk P. FOLD=1 (router): out fp32 [m,NOUT/2],
// out[i][j] = sum_sk P[sk][i][j] + P[sk][i][j+NOUT/2].
template <int FOLD>
__global__ void reduce_k(const float* __restrict__ P, void* __restrict__ out, int m, int NOUT,
                         int SK) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t plane = (size_t)m * NOUT;
  if (FOLD == 0) {
    int total = (int)(plane >> 1);
    if (tid >= total) return;
    const float2* p2 = reinterpret_cast<const float2*>(P);
    float2 s = make_float2(0.f, 0.f);
    for (int si = 0; si < SK; si++) {
      float2 v = p2[(plane >> 1) * si + tid];
      s.x += v.x;
      s.y += v.y;
    }
    reinterpret_cast<__nv_bfloat162*>(out)[tid] = __float22bfloat162_rn(s);
  } else {
    int half = NOUT >> 1;
    int total = m * half;
    if (tid >= total) return;
    int i = tid / half, j = tid - i * half;
    float s = 0.f;
    for (int si = 0; si < SK; si++) {
      const float* p = P + plane * si + (size_t)i * NOUT;
      s += p[j] + p[j + half];
    }
    reinterpret_cast<float*>(out)[(size_t)i * half + j] = s;
  }
}

void gemv_bf16_launch(at::Tensor W, at::Tensor X, at::Tensor out, int64_t m, int64_t n,
                      int64_t k, int64_t MT, int64_t R, int64_t U, int64_t WPC) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int kvec = (int)(k >> 3);
  dim3 grid((unsigned)(n / R / WPC)), block((unsigned)(WPC * 32));
  const uint4* w = reinterpret_cast<const uint4*>(W.data_ptr());
  const uint4* x = reinterpret_cast<const uint4*>(X.data_ptr());
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
#define GCASE(mt, r, u)                                                               \
  if (MT == mt && R == r && U == u) {                                                 \
    gemv_ffma_k<mt, r, u><<<grid, block, 0, stream>>>(w, x, o, (int)m, (int)n, kvec); \
    return;                                                                           \
  }
  GCASE(1, 1, 2) GCASE(1, 1, 4) GCASE(1, 1, 8)
  TORCH_CHECK(false, "no gemv instantiation");
}

void mma_launch(at::Tensor Wp, at::Tensor X, at::Tensor out, int64_t m, int64_t nout,
                int64_t k, int64_t MR, int64_t SPLIT, int64_t SK, int64_t WPC, int64_t G) {
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)((nout / 8 / WPC) * SK)), block((unsigned)(WPC * 32));
  const uint4* w = reinterpret_cast<const uint4*>(Wp.data_ptr());
  const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr());
  void* o = out.data_ptr();
  int sh = (int)(MR * (k / SK + 8) * 2);
#define MCASE(mr, sp, g)                                                                   \
  if (MR == mr && SPLIT == sp && G == g) {                                                 \
    cudaFuncSetAttribute(mma_stream_k<mr, sp, g>,                                          \
                         cudaFuncAttributeMaxDynamicSharedMemorySize, 135168);             \
    mma_stream_k<mr, sp, g><<<grid, block, sh, stream>>>(w, x, o, (int)m, (int)nout,       \
                                                         (int)k, (int)SK);                 \
    return;                                                                                \
  }
  MCASE(8, 0, 2) MCASE(8, 0, 4) MCASE(8, 0, 8) MCASE(8, 1, 2) MCASE(8, 1, 4) MCASE(8, 1, 8)
  MCASE(16, 0, 2) MCASE(16, 0, 4) MCASE(16, 1, 2) MCASE(16, 1, 4)
  MCASE(32, 0, 2) MCASE(32, 0, 4) MCASE(32, 1, 2) MCASE(32, 1, 4)
  TORCH_CHECK(false, "no mma instantiation");
}

void cmma_launch(at::Tensor Wm, at::Tensor We, at::Tensor X, at::Tensor out, int64_t m,
                 int64_t nout, int64_t k, int64_t MR, int64_t SPLIT, int64_t SK,
                 int64_t WPC, int64_t EB) {
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)((nout / 8 / WPC) * SK)), block((unsigned)(WPC * 32));
  const uint4* wm = reinterpret_cast<const uint4*>(Wm.data_ptr());
  const uint4* we = reinterpret_cast<const uint4*>(We.data_ptr());
  const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr());
  void* o = out.data_ptr();
  int sh = (int)(MR * (k / SK + 8) * 2) + 4096;
#define CCASE(mr, sp)                                                                      \
  if (MR == mr && SPLIT == sp) {                                                           \
    cudaFuncSetAttribute(mma_cstream_k<mr, sp>,                                            \
                         cudaFuncAttributeMaxDynamicSharedMemorySize, 139264);             \
    mma_cstream_k<mr, sp><<<grid, block, sh, stream>>>(wm, we, x, o, (int)m, (int)nout,    \
                                                       (int)k, (int)SK, (int)EB);          \
    return;                                                                                \
  }
  CCASE(8, 0) CCASE(8, 1) CCASE(16, 0) CCASE(16, 1) CCASE(32, 0) CCASE(32, 1)
  TORCH_CHECK(false, "no cmma instantiation");
}

void reduce_launch(at::Tensor P, at::Tensor out, int64_t m, int64_t nout, int64_t SK,
                   int64_t FOLD) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int total = (int)(FOLD ? m * (nout >> 1) : (m * nout) >> 1);
  dim3 grid((unsigned)((total + 255) / 256)), block(256u);
  const float* p = reinterpret_cast<const float*>(P.data_ptr());
  if (FOLD)
    reduce_k<1><<<grid, block, 0, stream>>>(p, out.data_ptr(), (int)m, (int)nout, (int)SK);
  else
    reduce_k<0><<<grid, block, 0, stream>>>(p, out.data_ptr(), (int)m, (int)nout, (int)SK);
}

void gemv_router_launch(at::Tensor Wp, at::Tensor X, at::Tensor out, int64_t m, int64_t k,
                        int64_t MT, int64_t SK, int64_t U, int64_t WPC) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int kvec = (int)(k >> 3);
  int NR = (int)(Wp.size(0) / 2);
  dim3 grid((unsigned)((int64_t)NR * SK / WPC)), block((unsigned)(WPC * 32));
  const uint4* w = reinterpret_cast<const uint4*>(Wp.data_ptr());
  const uint4* x = reinterpret_cast<const uint4*>(X.data_ptr());
  auto* o = reinterpret_cast<float*>(out.data_ptr());
#define RCASE(mt, u)                                                                        \
  if (MT == mt && U == u) {                                                                 \
    gemv_router_k<mt, u><<<grid, block, 0, stream>>>(w, x, o, (int)m, NR, kvec, (int)SK);   \
    return;                                                                                 \
  }
  RCASE(1, 1) RCASE(1, 2) RCASE(1, 4)
  TORCH_CHECK(false, "no router instantiation");
}
"""

_CPP_SRC = """
void gemv_bf16_launch(at::Tensor W, at::Tensor X, at::Tensor out, int64_t m, int64_t n,
                      int64_t k, int64_t MT, int64_t R, int64_t U, int64_t WPC);
void gemv_router_launch(at::Tensor Wp, at::Tensor X, at::Tensor out, int64_t m, int64_t k,
                        int64_t MT, int64_t SK, int64_t U, int64_t WPC);
void mma_launch(at::Tensor Wp, at::Tensor X, at::Tensor out, int64_t m, int64_t nout,
                int64_t k, int64_t MR, int64_t SPLIT, int64_t SK, int64_t WPC, int64_t G);
void cmma_launch(at::Tensor Wm, at::Tensor We, at::Tensor X, at::Tensor out, int64_t m,
                 int64_t nout, int64_t k, int64_t MR, int64_t SPLIT, int64_t SK,
                 int64_t WPC, int64_t EB);
void reduce_launch(at::Tensor P, at::Tensor out, int64_t m, int64_t nout, int64_t SK,
                   int64_t FOLD);
"""

_ext = load_inline(
    name="okc_v5_stream",
    cpp_sources=[_CPP_SRC],
    cuda_sources=[_CUDA_SRC],
    functions=["gemv_bf16_launch", "gemv_router_launch", "mma_launch", "cmma_launch",
               "reduce_launch"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def _repack_mma(w):
    """[N, K] bf16 row-major -> per-(8-row strip, 64-k group) 1KB blocks laid out so
    lane t's two uint4 hold the exact m16n8k16 B-fragments of 4 consecutive mmas."""
    N, K = w.shape
    v = w.view(N // 8, 8, K // 64, 2, 2, 2, 4, 2)       # nb, g, g64, q2, q1, i, c, e
    return v.permute(0, 2, 1, 6, 3, 4, 5, 7).contiguous().view(-1)  # nb,g64,g,c,q2,q1,i,e


def _pack13_mma(w):
    """13-bit lossless pack of [N, K] bf16 in mma B-fragment order (scheme proven
    bit-exact in the v3 lane: 5-bit exponent window, code 0 <=> e == 0 so exact zeros
    and denormals roundtrip). Returns (mant u8 flat, exp-bitstream u8 flat, ebias) or
    None when the tensor does not fit the window (prepare() then skips compression).
    Layout: mant = per-(strip, 64k) 512B blocks, lane-major 16B, byte j = weight j of
    the lane's B-fragments; exp = per-(strip, 512k) 32 lanes x 80B LE bitstreams of
    128 5-bit codes in consumption order."""
    N, K = w.shape
    if N % 8 or K % 512:
        return None
    dev = w.device
    bits = w.view(torch.uint16).to(torch.int32)
    e = (bits >> 7) & 0xFF
    mb = ((bits >> 8) & 0x80) | (bits & 0x7F)
    nz = e != 0
    if not bool(nz.any()):
        return None
    emin, emax = int(e[nz].min()), int(e[nz].max())
    if emax - emin >= 31:
        return None
    ebias = emin - 1
    v = torch.where(nz, e - ebias, torch.zeros_like(e))
    rec = ((mb & 0x80) << 8) | (torch.where(v > 0, v + ebias, torch.zeros_like(v)) << 7) \
        | (mb & 0x7F)
    if not torch.equal(rec, bits):  # hard exactness gate
        return None

    def order(t):
        return (t.view(N // 8, 8, K // 64, 2, 2, 2, 4, 2)
                 .permute(0, 2, 1, 6, 3, 4, 5, 7).reshape(-1))

    mant = order(mb.to(torch.uint8)).contiguous()
    codes = (order(v).view(N // 8, K // 64, 32, 16)
                     .view(N // 8, K // 512, 8, 32, 16)
                     .permute(0, 1, 3, 2, 4).reshape(-1, 128))        # (..., lane) x 128
    ar5 = torch.arange(5, device=dev, dtype=torch.int32)
    b640 = ((codes.unsqueeze(-1) >> ar5) & 1).reshape(-1, 20, 32).to(torch.int64)
    pw = torch.ones(32, dtype=torch.int64, device=dev) << torch.arange(
        32, dtype=torch.int64, device=dev)
    words = (b640 * pw).sum(-1)                                        # int64 < 2^32
    byts = [((words >> (8 * b)) & 0xFF).to(torch.uint8) for b in range(4)]
    # [.., lane, 20 words, 4B] -> warp-coalesced [.., uint4-slot j(5), lane, 16B]
    expp = (torch.stack(byts, dim=-1).view(-1, 32, 5, 16).permute(0, 2, 1, 3)
            .reshape(-1).contiguous())
    return mant, expp, ebias

_ROUTER_FP32_MAX_TOKENS = 8
_STREAM = ("qkv_gate", "o", "pooler", "unpooler")


def prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    router = state["router"].float()
    hi = router.to(torch.bfloat16).contiguous()
    lo = (router - hi.float()).to(torch.bfloat16).contiguous()
    state["router_hi"] = hi
    state["router_lo"] = lo
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    pairs = torch.empty((hi.shape[0] * 2, hi.shape[1]), dtype=torch.bfloat16,
                        device=hi.device)
    pairs[0::2] = hi
    pairs[1::2] = lo
    state["router_pairs"] = pairs.contiguous()
    for name in _STREAM:  # mma B-fragment packs (slice of first rows = prefix blocks)
        state["mma_" + name] = _repack_mma(state[name])
        if _CU_CMMA:  # 13-bit lossless packs only when a compressed config is live
            pk = _pack13_mma(state[name])
            if pk is not None:
                state["cm_" + name], state["ce_" + name], state["ceb_" + name] = pk
    state["mma_router"] = _repack_mma(torch.cat([hi, lo], 0).contiguous())
    return state


# ------------------------------------------------------------- v4 Triton kernels
@triton.jit
def _dot(x_ptr, w_ptr, out_ptr, M, N,
         K: tl.constexpr, BLOCK_M: tl.constexpr,
         BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_t = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                      mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(x_t, tl.trans(w), out_dtype=tl.float32)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.bfloat16),
             mask=m_mask[:, None])


@triton.jit
def _router_fused(x_ptr, hi_ptr, lo_ptr, out_ptr, M,
                  N: tl.constexpr, K: tl.constexpr,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                  SPLIT_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    k_per = K // SPLIT_K
    k_start = pid_k * k_per
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_start + k_per, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_t = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                      mask=m_mask[:, None], other=0.0)
        wh = tl.load(hi_ptr + offs_n[:, None] * K + offs_k[None, :])
        wl = tl.load(lo_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(x_t, tl.trans(wh), out_dtype=tl.float32)
        acc += tl.dot(x_t, tl.trans(wl), out_dtype=tl.float32)
    tl.atomic_add(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
                  mask=m_mask[:, None])


# ---------------------------------------------------------------- config tables
# CUDA FFMA m=1: layer -> (MT, R, U, WPC); graph-replay cold-L2 winners (LOG.md).
_CU = {
    ("qkv_gate", 1): (1, 1, 2, 4),   # 17.06 vs cublas 19.42
    ("o", 1):        (1, 1, 2, 4),   #  9.47 vs 10.66
    ("pooler", 1):   (1, 1, 2, 4),   # 22.69 vs 28.03
    ("unpooler", 1): (1, 1, 2, 4),   #  9.44 vs 10.11 (sliced n=1024)
}
# CUDA FFMA router m=1: (MT, SK, U, WPC)
_RCU = {1: (1, 16, 2, 2)}            # 8.32 vs F.linear 13.54 / v4 triton ~9.7
# CUDA mma buckets: (layer, bucket) -> (MR, SK, WPC, G); graph-replay winners ONLY
# (m16/32 + router mma measured SLOWER than v4 triton/cuBLAS -> absent, see LOG.md).
_CU_MMA = {
    ("qkv_gate", 8):  (8, 8, 8, 4),    # 18.21 vs cublas 19.01 (v4: cuBLAS ~19.5)
    ("pooler", 8):    (8, 4, 8, 8),    # 25.92 vs 28.10 (v4 triton 27.6)
    ("unpooler", 8):  (8, 16, 8, 4),   # sliced n=1024: 9.63 vs 10.08
}
# 13-bit compressed mma: EMPTY by verdict. The pack is bit-exact (court-checked) but
# three decode designs (scalar sel, coalesced exp plane, shared-LUT) all plateau at
# ~0.55-0.6 effective BW: the ~8-16 decode ops/pair saturate issue and eat the 13/16
# byte cut. Kernel + pack kept below for the record / future wgmma revisit.
_CU_CMMA = {}
# CUDA mma router: all buckets measured slower than v4's fused triton -> unused.
_R_MMA = {}

# v4 Triton winners (graph-replay cold-L2 medians vs cuBLAS); CUDA entries above
# take precedence where present.
_CFG = {
    ("qkv_gate", 16): (32, 512, 4, 5),
    ("o", 8):         (32, 128, 4, 4),
    ("o", 16):        (64, 128, 4, 5),
    ("o", 32):        (64, 128, 4, 5),
    ("pooler", 16):   (32, 512, 4, 4),
    ("pooler", 32):   (32, 256, 4, 5),
}
# v4 Triton fused router m 2..128: bucket -> (BLOCK_N, BLOCK_K, SPLIT_K, warps, stages)
_RCFG = {
    8:   (32, 256, 16, 4, 3),
    16:  (32, 256, 16, 4, 3),
    32:  (32, 256, 16, 4, 3),
    128: (16, 128, 8, 8, 3),
}


def _bucket(m):
    if m == 1:
        return 1
    for b in (8, 16, 32):
        if m <= b:
            return b
    return None


def _mma_ok(n, k, m, MR, SK, WPC, G):
    """shape-generic guards for the mma stream kernel (incl. shared x fits)."""
    return (m <= MR and n % (8 * WPC) == 0 and k % (SK * 64 * G) == 0
            and MR * (k // SK + 8) * 2 <= 135168)


def _cmma_ok(n, k, m, MR, SK, WPC):
    """guards for the 13-bit compressed mma kernel (512-k window per step)."""
    return (m <= MR and n % (8 * WPC) == 0 and k % (SK * 512) == 0
            and MR * (k // SK + 8) * 2 + 4096 <= 139264)


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    b = _bucket(m)

    if layer == "router":
        pairs = state["router_pairs"]
        if b in _RCU and pairs.shape[0] == 2 * n and pairs.shape[1] == k:
            MT, SK, U, WPC = _RCU[b]
            if k % (SK * 256 * U) == 0 and (n * SK) % WPC == 0:
                out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
                _ext.gemv_router_launch(pairs, x, out, m, k, MT, SK, U, WPC)
                return out
        if b in _R_MMA and pairs.shape[0] == 2 * n and pairs.shape[1] == k:
            MR, SK, WPC, G = _R_MMA[b]
            n2 = 2 * n
            if _mma_ok(n2, k, m, MR, SK, WPC, G):
                P = torch.empty((SK, m, n2), dtype=torch.float32, device=x.device)
                _ext.mma_launch(state["mma_router"], x, P, m, n2, k, MR, 1, SK, WPC, G)
                out = torch.empty((m, n), dtype=torch.float32, device=x.device)
                _ext.reduce_launch(P, out, m, n2, SK, 1)
                return out
        if b is None and m <= 128:
            b = 128
        if b is not None and b in _RCFG:
            BN, BK, SK, warps, stages = _RCFG[b]
            if n % BN == 0 and k % (SK * BK) == 0 and state["router_hi"].shape == (n, k):
                out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
                _router_fused[(n // BN, SK)](x, state["router_hi"], state["router_lo"],
                                             out, m, N=n, K=k,
                                             BLOCK_M=max(16, triton.next_power_of_2(m)),
                                             BLOCK_N=BN, BLOCK_K=BK, SPLIT_K=SK,
                                             num_warps=warps, num_stages=stages)
                return out
        if m <= _ROUTER_FP32_MAX_TOKENS:
            return F.linear(x.float(), state["router"])
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc

    if layer in _STREAM:
        w = state[layer]
        ent = _CU_CMMA.get((layer, b)) if ("cm_" + layer) in state else None
        if ent is not None and w.shape[1] == k and n <= w.shape[0]:
            MR, SK, WPC = ent
            if _cmma_ok(n, k, m, MR, SK, WPC):
                cm, ce, eb = state["cm_" + layer], state["ce_" + layer], state["ceb_" + layer]
                if SK == 1:
                    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                    _ext.cmma_launch(cm, ce, x, out, m, n, k, MR, 0, SK, WPC, eb)
                    return out
                P = torch.empty((SK, m, n), dtype=torch.float32, device=x.device)
                _ext.cmma_launch(cm, ce, x, P, m, n, k, MR, 1, SK, WPC, eb)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                _ext.reduce_launch(P, out, m, n, SK, 0)
                return out
        ent = _CU.get((layer, b)) if b == 1 else None
        if ent is not None and w.shape[1] == k and n <= w.shape[0]:
            MT, R, U, WPC = ent
            if n % (R * WPC) == 0 and k % (256 * U) == 0:
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                _ext.gemv_bf16_launch(w[:n], x, out, m, n, k, MT, R, U, WPC)
                return out
        ent = _CU_MMA.get((layer, b)) if b in (8, 16, 32) else None
        if ent is not None and w.shape[1] == k and n <= w.shape[0]:
            MR, SK, WPC, G = ent
            if _mma_ok(n, k, m, MR, SK, WPC, G):
                wp = state["mma_" + layer]
                if SK == 1:
                    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                    _ext.mma_launch(wp, x, out, m, n, k, MR, 0, SK, WPC, G)
                    return out
                P = torch.empty((SK, m, n), dtype=torch.float32, device=x.device)
                _ext.mma_launch(wp, x, P, m, n, k, MR, 1, SK, WPC, G)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                _ext.reduce_launch(P, out, m, n, SK, 0)
                return out
        ent = _CFG.get((layer, b)) if b is not None else None
        if ent is not None:
            BN, BK, warps, stages = ent
            if w.shape[1] == k and n % BN == 0 and k % BK == 0 and n <= w.shape[0]:
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                _dot[(n // BN,)](x, w, out, m, n, K=k,
                                 BLOCK_M=max(16, triton.next_power_of_2(m)),
                                 BLOCK_N=BN, BLOCK_K=BK,
                                 num_warps=warps, num_stages=stages)
                return out

    return _mm(x, state[layer][:n])


# ===================== inlined wgs_kernel.py =====================
# okc: shared module for muse_bf16_proj v6
"""wgmma streaming GEMM for the m>=16 buckets: out[m,n] = x @ W^T, bf16->bf16.

Design (from the box-1 probes, 10-23):
  - W is the stream (16.8-67MB). All smem-staging paths (TMA bulk, cp.async)
    cap at ~2.75 TB/s on this box, while ldcs-to-REGISTER streams reach
    3.1-3.66 TB/s (4096-warp rows pattern = 3.66). So W is PREPACKED offline
    into wgmma A-fragment order, laid out so each WARP owns a fully contiguous
    stream (2KB per 64-k step), and the kernel __ldcs-loads it straight into
    the A registers of wgmma.mma_async m64nNk16.f32.bf16.bf16 - no smem hop,
    no decode, ~2 instructions per 16 weights of issue pressure.
  - x is tiny (<=512KB): staged ONCE into smem in the canonical B layout
    ([kc 8-elem k-group][token][8e] 16B chunks; LBO = NTOK*16B, SBO = 128B,
    trans-b = 0 - exactly the descriptor geometry wg_kernel locked by sweep),
    zero-padded to NTOK rows. wgmma reads it via descriptor from smem.
  - Split-K over blocks for grid fill; fp32 partials P[SK][m][N] + v5's
    reduce kernel (adds <=6% traffic at the chosen SKs).
  - 2 warpgroups per CTA own 64 W-rows each -> CTA = 128 rows x NTOK tokens
    x K/SK. A-register double... G-deep prefetch: G k-steps of W (4 uint4 per
    thread each) kept in flight; wgmma groups waited to 0 before their bank
    is re-filled (the wgmma n16/n32 group is ~100cy, ~10x under the per-step
    stream budget, so the wait is free; the gmem latency is hidden by the
    OTHER banks' loads, which never stop).

Weights-rule: the pack is a pure bf16 permutation (same class as v5's
_repack_mma, court-checked under probe rows).
"""

import os
import torch

_EXT = None

_WGS_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

#define DINL __device__ __forceinline__

DINL float blo_(unsigned u) { return __int_as_float(u << 16); }
DINL float bhi_(unsigned u) { return __int_as_float(u & 0xffff0000u); }
DINL float dot8(uint4 w, uint4 x, float acc) {
    acc = fmaf(blo_(w.x), blo_(x.x), acc); acc = fmaf(bhi_(w.x), bhi_(x.x), acc);
    acc = fmaf(blo_(w.y), blo_(x.y), acc); acc = fmaf(bhi_(w.y), bhi_(x.y), acc);
    acc = fmaf(blo_(w.z), blo_(x.z), acc); acc = fmaf(bhi_(w.z), bhi_(x.z), acc);
    acc = fmaf(blo_(w.w), blo_(x.w), acc); acc = fmaf(bhi_(w.w), bhi_(x.w), acc);
    return acc;
}

DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DINL void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

DINL void cp16(void* smem, const void* gmem) {
    unsigned sm = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(gmem));
}

// ------------------------------------------------------------------ mbarriers
DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
}
DINL void bulk_g2s(void* smem_dst, const void* gsrc, unsigned bytes, unsigned bar) {
    unsigned sd = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sd), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
// wgmma wait WITHOUT the compiler barrier (wg_kernel: the clobber serializes
// the next iteration's work behind the group's completion)
template <int N> DINL void wgmma_waitnc() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N));
}


// wgmma.mma_async m64nNk16 f32 += bf16(A regs) x bf16(B desc). trans-b = 0.
// A-fragment regs are "+r": the hardware reads them ASYNCHRONOUSLY until the
// group completes; a plain "r" lets ptxas reuse them inside the async window.
DINL void wgmma16(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7},"
        "{%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "r"(accum));
}

DINL void wgmma32(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
        "{%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "r"(accum));
}

DINL void wgmma64(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
          "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
          "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "r"(accum));
}

DINL void wgmma128(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        "{%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "r"(accum));
}

// register-lifetime fences (CUTLASS warpgroup_fence_operand)
DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_acc(float* d, int n) {
    for (int i = 0; i < n; i++) asm volatile("" : "+f"(d[i]));
}

// ------------------------------------------------------------------ main kernel
// NTOK: wgmma n (padded tokens). TILES: token tiles per CTA (m = NTOK*TILES).
// G: W k-steps in flight. SPLIT (runtime): 1 -> fp32 partials P[sk];
// 2 -> bf16 partials; 0 -> direct bf16 store.
// MODE: 0 = wait<0> serial groups; 1 = NO-WGMMA stream probe (loads only);
//       2 = wait<1>, PF=G-1; 3 = stream probe WITHOUT the x stage.
// FLAT=0 pack: [nb][wg][lw][ktg][q][lane][4 u32] -> warp streams contiguous 2KB/step.
// FLAT=1 pack: [ktl][q][nb][sk][wg][lw][lane][4 u32] -> at each time step the WHOLE
//   GRID reads one contiguous NW*512B window (bw_flat pattern, 4.8TB/s band).
// x smem: [kslice/8 kc][NTOK*TILES][8e] bf16 (16B chunks), staged once.
// C13 = 1: W arrives as the 13-bit lossless pack (mant u8 plane + 5-bit exp
// bitstream, v5's court-proven scheme) in wgs fragment order; decode rebuilds
// the bf16 A-fragments in registers under the stream's idle issue slots.
// Wp then holds the mant plane ([nb][wg][lw][ktg][lane][32B] = 2 uint4/thread/kt)
// and We the exp plane ([nb][wg][lw][ktg][lane][20B] as 16B + 4B sections);
// EB = per-tensor exponent bias, LUT (e0<<7|e1<<23) built in smem.
template <int NTOK, int TILES, int G, int MODE, int OCC, int FLAT, int C13 = 0>
__global__ void __launch_bounds__(256, OCC) wgs_k(
    const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ X,
    void* __restrict__ out, int m, int N, int K, int SK, int SPLIT,
    const uint4* __restrict__ We = nullptr, const unsigned* __restrict__ We4 = nullptr,
    int EB = 0) {
    extern __shared__ __align__(1024) __nv_bfloat16 xs[];
    const int tid = threadIdx.x;
    const int wg = tid >> 7, lw = (tid >> 5) & 3, lane = tid & 31;
    const int nb = blockIdx.x / SK, sk = blockIdx.x - nb * SK;
    const int kslice = K / SK, kstart = sk * kslice;
    const int KT = kslice >> 6;
    constexpr int MR = NTOK * TILES;

    // ---- W warp stream base
    const long KTtot = K >> 6;
    const long wqs = (FLAT == 1) ? (long)gridDim.x * 8 * 32 : 32;  // (kt,q) stride
    const long wtid = (((long)nb * 2 + wg) * 4 + lw) * KTtot + (kstart >> 6);
    const uint4* wbase = (FLAT == 1)
        ? Wp + ((long)blockIdx.x * 8 + (tid >> 5)) * 32 + lane
        : Wp + wtid * (C13 ? 64 : 128) + lane * (C13 ? 2 : 1);
    const uint4* ebase = C13 ? We + wtid * 32 + lane : nullptr;     // 16B/thread/kt
    const unsigned* e4base = C13 ? We4 + wtid * 32 + lane : nullptr;  // 4B/thread/kt
    unsigned* lutE = C13 ? reinterpret_cast<unsigned*>(
        reinterpret_cast<char*>(xs) + (long)kslice * MR * 2 + 64) : nullptr;
    if (C13) {
        for (int i = tid; i < 1024; i += 256) {
            unsigned v0 = i & 31u, v1 = (unsigned)i >> 5;
            lutE[i] = ((v0 ? v0 + (unsigned)EB : 0u) << 7)
                    | ((v1 ? v1 + (unsigned)EB : 0u) << 23);
        }
    }
#define WADDR(kt, q) ((FLAT == 1) ? wbase + ((long)((kt) * 4 + (q))) * wqs \
                                  : wbase + (long)(kt) * 128 + (q) * 32)
    // ---- stage x once. FLAT==2 (XT): x arrives PRE-TILED (xtile_k) and one TMA
    // bulk fetches the whole slice (async proxy, no LSU pressure, no fence).
    // Else: 16B cp.async chunks from the raw x rows, zero-padding rows >= m.
    const unsigned mbx = (unsigned)__cvta_generic_to_shared(xs) +
                         (unsigned)(kslice * MR * 2);
    if (FLAT == 2) {
        if (tid == 0) mbar_init(mbx, 1);
        __syncthreads();
        if (tid == 0) {
            mbar_expect_tx(mbx, (unsigned)(kslice * MR * 2));
            bulk_g2s(reinterpret_cast<char*>(xs),
                     reinterpret_cast<const char*>(X) + (long)(kstart >> 6) * (MR * 128),
                     (unsigned)(kslice * MR * 2), mbx);
        }
    } else if (MODE != 3) {
        const int nchunk = (kslice >> 3) * MR;
        for (int c = tid; c < nchunk; c += 256) {
            const int kc = c / MR, r = c - kc * MR;
            if (r < m)
                cp16(xs + ((long)kc * MR + r) * 8, X + (long)r * K + kstart + kc * 8);
            else
                *reinterpret_cast<uint4*>(xs + ((long)kc * MR + r) * 8) =
                    make_uint4(0u, 0u, 0u, 0u);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    // ---- W register FIFO: issue the first banks NOW (covers the x-stage wait).
    // MODE 2 prologue fills banks 0..G-2 (PF = G-1); others fill 0..G-1.
    constexpr int NPRO = (MODE == 2) ? (G - 1) : G;
    unsigned wv[G][16];
#define LDBANK(gg, kt)                                                          \
    if (C13) {                                                                  \
        uint4 va = __ldcs(wbase + (long)(kt) * 64);                             \
        uint4 vb = __ldcs(wbase + (long)(kt) * 64 + 1);                         \
        uint4 ve = __ldcs(ebase + (long)(kt) * 32);                             \
        unsigned v4 = __ldcs(e4base + (long)(kt) * 32);                         \
        wv[gg][0] = va.x; wv[gg][1] = va.y; wv[gg][2] = va.z; wv[gg][3] = va.w; \
        wv[gg][4] = vb.x; wv[gg][5] = vb.y; wv[gg][6] = vb.z; wv[gg][7] = vb.w; \
        wv[gg][8] = ve.x; wv[gg][9] = ve.y; wv[gg][10] = ve.z;                  \
        wv[gg][11] = ve.w; wv[gg][12] = v4;                                     \
    } else {                                                                    \
        _Pragma("unroll")                                                       \
        for (int q = 0; q < 4; q++) {                                           \
            uint4 v = __ldcs(WADDR(kt, q));                                     \
            wv[gg][4 * q] = v.x; wv[gg][4 * q + 1] = v.y;                       \
            wv[gg][4 * q + 2] = v.z; wv[gg][4 * q + 3] = v.w;                   \
        }                                                                       \
    }
#pragma unroll
    for (int g = 0; g < G; g++)
        if (g < NPRO && g < KT) {
            LDBANK(g, g)
        }
    if (FLAT == 2) {
        mbar_wait(mbx, 0);
    } else {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        fence_proxy_async();
    }

    // ---- B descriptor (k-major, no swizzle): LBO = MR*16B, SBO = 128B
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(xs);
    const unsigned long long dhi =
        ((unsigned long long)(((MR * 16) >> 4) & 0x3FFF) << 16) |
        ((unsigned long long)((128 >> 4) & 0x3FFF) << 32);

    float acc[TILES][NTOK / 2];
#pragma unroll
    for (int t = 0; t < TILES; t++)
#pragma unroll
        for (int i = 0; i < NTOK / 2; i++) acc[t][i] = 0.f;
    unsigned snk = 0;

    // C13: decode bank -> bf16 A-frags, one full kt (16 u32) at a time
    unsigned afA[C13 ? 16 : 1], afB[C13 ? 16 : 1];
#define DECODE13(gg, dst)                                                       \
    if (C13) {                                                                  \
        _Pragma("unroll")                                                       \
        for (int qq = 0; qq < 4; qq++)                                          \
            _Pragma("unroll")                                                   \
            for (int ii = 0; ii < 4; ii++) {                                    \
                const unsigned mw = wv[gg][qq * 2 + (ii >> 1)];                 \
                const unsigned M =                                              \
                    __byte_perm(mw, 0u, (ii & 1) ? 0x7372u : 0x7170u);          \
                const int off = 40 * qq + 10 * ii, wd = off >> 5, sh = off & 31;\
                unsigned v10;                                                   \
                if (sh <= 22)                                                   \
                    v10 = (wv[gg][8 + wd] >> sh) & 0x3FFu;                      \
                else                                                            \
                    v10 = __funnelshift_r(wv[gg][8 + wd], wv[gg][8 + wd + 1],   \
                                          sh) & 0x3FFu;                         \
                dst[4 * qq + ii] = ((M & 0x00800080u) << 8) | lutE[v10]         \
                                   | (M & 0x007F007Fu);                         \
            }                                                                   \
    }
    if (C13 && KT > 0) { DECODE13(0, afA) }

    // KT % G == 0 (python-guarded) -> bank index g is COMPILE-TIME (a runtime
    // wv[kt % G] would demote the FIFO to local memory - wg_kernel's lesson).
    for (int kt0 = 0; kt0 < KT; kt0 += G) {
#pragma unroll
        for (int g = 0; g < G; g++) {
            const int kt = kt0 + g;
            if (MODE == 1 || MODE == 3) {   // stream probe: consume bank, reload it
#pragma unroll
                for (int i = 0; i < 16; i++) snk ^= wv[g][i];
                if (kt + G < KT) {
                    LDBANK(g, kt + G)
                }
                continue;
            }
            unsigned* abank = (C13 && (kt & 1)) ? afB : afA;
            wgmma_fence();
#pragma unroll
            for (int q = 0; q < 4; q++) {
                // kc slab of this k16 tile: (kt*64 + q*16)/8 ; slab stride MR*16B
                const unsigned saddr = sbase + (unsigned)((kt * 8 + q * 2) * (MR * 16));
                unsigned* ap = C13 ? abank + 4 * q : wv[g] + 4 * q;
#pragma unroll
                for (int t = 0; t < TILES; t++) {
                    const unsigned long long db =
                        dhi | (((saddr + t * (NTOK * 16)) >> 4) & 0x3FFF);
                    if (NTOK == 16) wgmma16(acc[t], ap, db, (kt > 0 || q > 0) ? 1 : 0);
                    else if (NTOK == 32) wgmma32(acc[t], ap, db, (kt > 0 || q > 0) ? 1 : 0);
                    else wgmma64(acc[t], ap, db, (kt > 0 || q > 0) ? 1 : 0);
                }
            }
            wgmma_commit();
            // decode kt+1 into the OTHER af bank while group kt is in flight
            if (C13 && kt + 1 < KT) {
                const int gn = (g + 1 == G) ? 0 : g + 1;
                unsigned* nb_ = (kt & 1) ? afA : afB;
#pragma unroll
                for (int b = 0; b < G; b++)
                    if (b == gn) { DECODE13(b, nb_) }
            }
            if (MODE == 0) {
                wgmma_wait<0>();   // group is ~100cy; stream budget per step is ~1000cy
                if (kt + G < KT) {
                    LDBANK(g, kt + G)
                }
            } else {   // MODE 2: one group in flight; reload the bank it freed
                wgmma_wait<1>();
                if (kt + G - 1 < KT) {
                    const int bank = (g + G - 1) % G;   // compile-time under unroll
#pragma unroll
                    for (int b = 0; b < G; b++)
                        if (b == bank) {
#pragma unroll
                            for (int q = 0; q < 4; q++) {
                                uint4 v = __ldcs(WADDR(kt + G - 1, q));
                                wv[b][4 * q] = v.x; wv[b][4 * q + 1] = v.y;
                                wv[b][4 * q + 2] = v.z; wv[b][4 * q + 3] = v.w;
                            }
                        }
                }
            }
        }
    }
    if (MODE == 1 || MODE == 3) {   // keep the loads alive; nothing else ran
        if (snk == 0xDEADBEEFu) reinterpret_cast<unsigned*>(out)[0] = snk;
        return;
    }
    if (MODE == 2) wgmma_wait<0>();
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < 16; i++) fence_u(wv[g][i]);
#pragma unroll
    for (int t = 0; t < TILES; t++) fence_acc(acc[t], NTOK / 2);

    // ---- epilogue. D rows = W rows (output col), D cols = tokens (output row).
    // thread: wrow r0 = nb*128 + wg*64 + lw*16 + (lane>>2), r1 = r0 + 8;
    // token block j: toks 8j + 2*(lane&3) + {0,1}; acc[4j..4j+3] = (r0,t),(r0,t+1),(r1,t),(r1,t+1)
    const int r0 = nb * 128 + wg * 64 + lw * 16 + (lane >> 2);
    const int t4 = 2 * (lane & 3);
    if (SPLIT == 1) {
        float* P = reinterpret_cast<float*>(out) + (long)sk * m * N;
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    P[(long)tok * N + r0] = acc[t][4 * j];
                    P[(long)tok * N + r0 + 8] = acc[t][4 * j + 2];
                }
                if (tok + 1 < m) {
                    P[(long)(tok + 1) * N + r0] = acc[t][4 * j + 1];
                    P[(long)(tok + 1) * N + r0 + 8] = acc[t][4 * j + 3];
                }
            }
    } else if (SPLIT == 2) {
        __nv_bfloat16* P = reinterpret_cast<__nv_bfloat16*>(out) + (long)sk * m * N;
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    P[(long)tok * N + r0] = __float2bfloat16(acc[t][4 * j]);
                    P[(long)tok * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 2]);
                }
                if (tok + 1 < m) {
                    P[(long)(tok + 1) * N + r0] = __float2bfloat16(acc[t][4 * j + 1]);
                    P[(long)(tok + 1) * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 3]);
                }
            }
    } else {
        __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    O[(long)tok * N + r0] = __float2bfloat16(acc[t][4 * j]);
                    O[(long)tok * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 2]);
                }
                if (tok + 1 < m) {
                    O[(long)(tok + 1) * N + r0] = __float2bfloat16(acc[t][4 * j + 1]);
                    O[(long)(tok + 1) * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 3]);
                }
            }
    }
}

// ------------------------------------------------------------------ gv2: flat m1 GEMV
// bw_flat access pattern (the only one that reaches ~4.8TB/s on this box): one
// warp per 2KB chunk of W in NATURAL row-major order, whole grid = one dense
// frontier. U uint4 per lane, butterfly reduce, ONE red.global.add per
// (warp, chunk). OUT=0: fp32 out (router pairs: hi+lo fused). OUT=1: bf16 out.
// Probe rows stay exact: non-hit chunks add an exact +-0.0.
template <int U, int OUT, int PAIRS>
__global__ void __launch_bounds__(256, 1) gv2_k(
    const uint4* __restrict__ W, const uint4* __restrict__ X,
    void* __restrict__ out, int N, int kvec, long nchunk) {
    const long w = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= nchunk) return;
    const int cpr = kvec / (32 * U);          // chunks per row
    const int row = (int)(w / cpr), kc = (int)(w % cpr);
    const uint4* p = W + ((long)(PAIRS ? 2 * row : row) * kvec)
                     + (long)kc * (32 * U) + lane;
    const uint4* xp = X + (long)kc * (32 * U) + lane;
    float acc = 0.f;
    if (PAIRS) {   // W rows = interleaved hi/lo pairs: row 2j / 2j+1 over SAME x
        const uint4* p2 = p + kvec;
#pragma unroll
        for (int u = 0; u < U; u++) {
            uint4 xv = __ldg(xp + 32 * u);
            acc = dot8(__ldcs(p + 32 * u), xv, acc);
            acc = dot8(__ldcs(p2 + 32 * u), xv, acc);
        }
    } else {
#pragma unroll
        for (int u = 0; u < U; u++)
            acc = dot8(__ldcs(p + 32 * u), __ldg(xp + 32 * u), acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        if (OUT == 0) {
            atomicAdd(reinterpret_cast<float*>(out) + row, acc);
        } else {
            unsigned short b = __bfloat16_as_ushort(__float2bfloat16(acc));
            asm volatile("red.global.add.noftz.bf16 [%0], %1;"
                         :: "l"(reinterpret_cast<char*>(out) + 2 * row), "h"(b)
                         : "memory");
        }
    }
}


void gv2_launch(at::Tensor W, at::Tensor X, at::Tensor out, int64_t N, int64_t K,
                int64_t U, int64_t OUT, int64_t PAIRS) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const long kvec = K >> 3;
    const long rows = PAIRS ? N / 2 : N;       // PAIRS: W holds 2N rows, N outputs
    const long nchunk = rows * (kvec / (32 * U));
    dim3 grid((unsigned)((nchunk * 32 + 255) / 256)), block(256u);
    const uint4* w = reinterpret_cast<const uint4*>(W.data_ptr());
    const uint4* x = reinterpret_cast<const uint4*>(X.data_ptr());
    void* o = out.data_ptr();
#define GV2(u, ot, pr)                                                                        if (U == u && OUT == ot && PAIRS == pr) {                                                     gv2_k<u, ot, pr><<<grid, block, 0, stream>>>(w, x, o, (int)N, (int)kvec, nchunk);         return;                                                                               }
    GV2(2, 1, 0) GV2(4, 1, 0) GV2(8, 1, 0)
    GV2(2, 0, 1) GV2(4, 0, 1)
    TORCH_CHECK(false, "no gv2 instantiation");
}

// ------------------------------------------------------------------ gv13: 13-bit m1
// v5's rows-GEMV (warp per row, full K, U groups in flight) reading the 13-bit
// pack: mant u8 [N][K] natural + exp 40-bit streams (u32 + u8 per 8 weights).
// Decode = C13's bit logic; the m1 kernel has ~90% idle issue slots to hide it.
template <int U>
__global__ void __launch_bounds__(256, 1) gv13_k(
    const uint2* __restrict__ Wm, const unsigned* __restrict__ We4,
    const unsigned char* __restrict__ We1, const uint4* __restrict__ X,
    __nv_bfloat16* __restrict__ out, int N, int kvec8, int EB) {
    extern __shared__ unsigned lutE[];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        unsigned v0 = i & 31u, v1 = (unsigned)i >> 5;
        lutE[i] = ((v0 ? v0 + (unsigned)EB : 0u) << 7)
                | ((v1 ? v1 + (unsigned)EB : 0u) << 23);
    }
    __syncthreads();
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (wid >= N) return;
    const uint2* mp = Wm + (size_t)wid * kvec8;
    const unsigned* e4p = We4 + (size_t)wid * kvec8;
    const unsigned char* e1p = We1 + (size_t)wid * kvec8;
    float acc = 0.f;
    for (int kv = lane; kv < kvec8; kv += 32 * U) {
        uint2 mv[U]; unsigned e4[U], e1[U]; uint4 xv[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            mv[u] = __ldcs(mp + kv + 32 * u);
            e4[u] = __ldcs(e4p + kv + 32 * u);
            e1[u] = (unsigned)__ldcs(e1p + kv + 32 * u);
        }
#pragma unroll
        for (int u = 0; u < U; u++) xv[u] = __ldg(X + kv + 32 * u);
#pragma unroll
        for (int u = 0; u < U; u++) {
            unsigned b[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const unsigned mw = (j < 2) ? mv[u].x : mv[u].y;
                const unsigned M = __byte_perm(mw, 0u, (j & 1) ? 0x7372u : 0x7170u);
                unsigned v10;
                if (j < 3) v10 = (e4[u] >> (10 * j)) & 0x3FFu;
                else v10 = __funnelshift_r(e4[u], e1[u], 30) & 0x3FFu;
                b[j] = ((M & 0x00800080u) << 8) | lutE[v10] | (M & 0x007F007Fu);
            }
            acc = dot8(make_uint4(b[0], b[1], b[2], b[3]), xv[u], acc);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) out[wid] = __float2bfloat16(acc);
}

void gv13_launch(at::Tensor Wm, at::Tensor We4, at::Tensor We1, at::Tensor X,
                 at::Tensor out, int64_t N, int64_t K, int64_t U, int64_t WPC,
                 int64_t EB) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int kvec8 = (int)(K >> 3);
    dim3 grid((unsigned)((N + WPC - 1) / WPC)), block((unsigned)(WPC * 32));
    const uint2* w = reinterpret_cast<const uint2*>(Wm.data_ptr());
    const unsigned* e4 = reinterpret_cast<const unsigned*>(We4.data_ptr());
    const unsigned char* e1 = reinterpret_cast<const unsigned char*>(We1.data_ptr());
    const uint4* x = reinterpret_cast<const uint4*>(X.data_ptr());
    auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
#define G13(u)                                                                            \
    if (U == u) {                                                                         \
        gv13_k<u><<<grid, block, 4096, stream>>>(w, e4, e1, x, o, (int)N, kvec8, (int)EB);\
        return;                                                                           \
    }
    G13(2) G13(4) G13(8)
    TORCH_CHECK(false, "no gv13 instantiation");
}

// ------------------------------------------------------------------ x pre-tiler
// x [m, K] bf16 -> xt tile images [K/64 kt][8 kc][MR][8e] (zero-padded rows>=m):
// one 16B chunk per thread-iter; strided loads, linear stores.
__global__ void xtile_k(const uint4* __restrict__ X, uint4* __restrict__ xt,
                        int m, int MR, int K, long total) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    // i = ((kt*8 + kc)*MR + r)   -> src x[r][kt*64 + kc*8 .. +8]
    const long r = i % MR, kcg = i / MR;
    xt[i] = (r < m) ? X[r * (K >> 3) + kcg] : make_uint4(0u, 0u, 0u, 0u);
}

void xtile_launch(at::Tensor X, at::Tensor xt, int64_t m, int64_t MR, int64_t K) {
    auto stream = at::cuda::getCurrentCUDAStream();
    long total = (K >> 6) * 8 * MR;
    dim3 grid((unsigned)((total + 255) / 256)), block(256u);
    xtile_k<<<grid, block, 0, stream>>>(reinterpret_cast<const uint4*>(X.data_ptr()),
                                        reinterpret_cast<uint4*>(xt.data_ptr()),
                                        (int)m, (int)MR, (int)K, total);
}

// ------------------------------------------------------------------ wgs3: rolling pipe
// m>=33 buckets: x stages flow through an NST-slot ring fed by ONE TMA bulk copy
// per stage from the pre-tiled xt image (full/empty mbarriers, NO block syncs in
// the mainloop - wg_kernel's rolling pipeline). W = register FIFO as in wgs_k.
// PM: 0 direct bf16, 1 fp32 partials, 2 bf16 partials.
template <int NTOK, int TILES, int G, int PM, int NST, int WD = 1>
__global__ void __launch_bounds__(256, 1) wgs3_k(
    const uint4* __restrict__ Wp, const char* __restrict__ xt,
    void* __restrict__ out, int m, int N, int K, int SK) {
    extern __shared__ __align__(1024) __nv_bfloat16 xs[];
    const int tid = threadIdx.x;
    const int wg = tid >> 7, lw = (tid >> 5) & 3, lane = tid & 31;
    const int nb = blockIdx.x / SK, sk = blockIdx.x - nb * SK;
    const int kslice = K / SK, kstart = sk * kslice;
    const int KT = kslice >> 6;
    constexpr int MR = NTOK * TILES;
    constexpr int SLOTB = MR * 128;          // stage bytes
    constexpr int PF = NST - 1 - WD;

    const long KTtot = K >> 6;
    const uint4* wbase = Wp + ((((long)nb * 2 + wg) * 4 + lw) * KTtot + (kstart >> 6)) * 128
                         + lane;
    const char* xsrc = xt + (long)(kstart >> 6) * SLOTB;

    const unsigned sbase = (unsigned)__cvta_generic_to_shared(xs);
    const unsigned mb = sbase + NST * SLOTB;             // full[s]; empty at +NST*8
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);
        mbar_init(mb + NST * 8 + tid * 8, 256);
    }
    __syncthreads();

    auto stage = [&](int sl, int kt) {
        if (tid == 0) {
            mbar_expect_tx(mb + sl * 8, SLOTB);
            bulk_g2s(reinterpret_cast<char*>(xs) + sl * SLOTB,
                     xsrc + (long)kt * SLOTB, SLOTB, mb + sl * 8);
        }
    };
    for (int kt = 0; kt < PF && kt < KT; kt++) stage(kt, kt);

    unsigned wv[G][16];
#pragma unroll
    for (int g = 0; g < G; g++)
        if (g < KT) {
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint4 v = __ldcs(wbase + (long)g * 128 + q * 32);
                wv[g][4 * q] = v.x; wv[g][4 * q + 1] = v.y;
                wv[g][4 * q + 2] = v.z; wv[g][4 * q + 3] = v.w;
            }
        }

    const unsigned long long dhi =
        ((unsigned long long)(((MR * 16) >> 4) & 0x3FFF) << 16) |
        ((unsigned long long)((128 >> 4) & 0x3FFF) << 32);

    float acc[TILES][NTOK / 2];
#pragma unroll
    for (int t = 0; t < TILES; t++)
#pragma unroll
        for (int i = 0; i < NTOK / 2; i++) acc[t][i] = 0.f;

    int sl = 0, cph = 0, psl = PF % NST, pround = PF / NST, rsl = NST - WD;
    if (rsl == NST) rsl = 0;
    for (int kt0 = 0; kt0 < KT; kt0 += G) {
#pragma unroll
        for (int g = 0; g < G; g++) {
            const int kt = kt0 + g;
            const int P = kt + PF;
            if (P < KT) {
                if (pround > 0) mbar_wait(mb + NST * 8 + psl * 8, (pround - 1) & 1);
                stage(psl, P);
            }
            mbar_wait(mb + sl * 8, cph);
            const unsigned slotb = sbase + (unsigned)(sl * SLOTB);
            wgmma_fence();
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const unsigned saddr = slotb + (unsigned)(q * 2 * (MR * 16));
#pragma unroll
                for (int t = 0; t < TILES; t++) {
                    const unsigned long long db =
                        dhi | (((saddr + t * (NTOK * 16)) >> 4) & 0x3FFF);
                    if (NTOK == 128) wgmma128(acc[t], wv[g] + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
                    else if (NTOK == 64) wgmma64(acc[t], wv[g] + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
                    else if (NTOK == 32) wgmma32(acc[t], wv[g] + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
                    else wgmma16(acc[t], wv[g] + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
                }
            }
            wgmma_commit();
            wgmma_waitnc<WD>();      // groups <= kt-WD are DONE
            if (kt >= WD) {
                mbar_arrive(mb + NST * 8 + rsl * 8);   // x slot of kt-WD is free
                // bank of group kt-WD is free too: refill it with step kt-WD+G
                if (kt - WD + G < KT) {
                    const int bank = (g - WD + G) % G;   // compile-time under unroll
#pragma unroll
                    for (int b = 0; b < G; b++)
                        if (b == bank) {
#pragma unroll
                            for (int q = 0; q < 4; q++) {
                                uint4 v = __ldcs(wbase + (long)(kt - WD + G) * 128 + q * 32);
                                wv[b][4 * q] = v.x; wv[b][4 * q + 1] = v.y;
                                wv[b][4 * q + 2] = v.z; wv[b][4 * q + 3] = v.w;
                            }
                        }
                }
            }
            sl++; if (sl == NST) { sl = 0; cph ^= 1; }
            psl++; if (psl == NST) { psl = 0; pround++; }
            rsl++; if (rsl == NST) rsl = 0;
        }
    }
    wgmma_waitnc<0>();
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < 16; i++) fence_u(wv[g][i]);
#pragma unroll
    for (int t = 0; t < TILES; t++) fence_acc(acc[t], NTOK / 2);

    const int r0 = nb * 128 + wg * 64 + lw * 16 + (lane >> 2);
    const int t4 = 2 * (lane & 3);
    if (PM == 1) {
        float* Pp = reinterpret_cast<float*>(out) + (long)sk * m * N;
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    Pp[(long)tok * N + r0] = acc[t][4 * j];
                    Pp[(long)tok * N + r0 + 8] = acc[t][4 * j + 2];
                }
                if (tok + 1 < m) {
                    Pp[(long)(tok + 1) * N + r0] = acc[t][4 * j + 1];
                    Pp[(long)(tok + 1) * N + r0 + 8] = acc[t][4 * j + 3];
                }
            }
    } else if (PM == 2) {
        __nv_bfloat16* Pp = reinterpret_cast<__nv_bfloat16*>(out) + (long)sk * m * N;
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    Pp[(long)tok * N + r0] = __float2bfloat16(acc[t][4 * j]);
                    Pp[(long)tok * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 2]);
                }
                if (tok + 1 < m) {
                    Pp[(long)(tok + 1) * N + r0] = __float2bfloat16(acc[t][4 * j + 1]);
                    Pp[(long)(tok + 1) * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 3]);
                }
            }
    } else {
        __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    O[(long)tok * N + r0] = __float2bfloat16(acc[t][4 * j]);
                    O[(long)tok * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 2]);
                }
                if (tok + 1 < m) {
                    O[(long)(tok + 1) * N + r0] = __float2bfloat16(acc[t][4 * j + 1]);
                    O[(long)(tok + 1) * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 3]);
                }
            }
    }
}

void wgs3_launch(at::Tensor Wp, at::Tensor xt, at::Tensor out, int64_t m, int64_t N,
                 int64_t K, int64_t NTOK, int64_t TILES, int64_t G, int64_t PM,
                 int64_t SK, int64_t NST, int64_t WD) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const long MR = NTOK * TILES;
    const int sh = (int)(NST * MR * 128 + NST * 16 + 64);
    dim3 grid((unsigned)((N / 128) * SK)), block(256u);
    const uint4* w = reinterpret_cast<const uint4*>(Wp.data_ptr());
    const char* x = reinterpret_cast<const char*>(xt.data_ptr());
    void* o = out.data_ptr();
#define W3CASE(nt, tl, g, pm, nst, wd)                                                    \
    if (NTOK == nt && TILES == tl && G == g && PM == pm && NST == nst && WD == wd) {      \
        cudaFuncSetAttribute(wgs3_k<nt, tl, g, pm, nst, wd>,                              \
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);    \
        wgs3_k<nt, tl, g, pm, nst, wd><<<grid, block, sh, stream>>>(w, x, o, (int)m,      \
                                                           (int)N, (int)K, (int)SK);      \
        return;                                                                           \
    }
    W3CASE(64, 2, 4, 1, 4, 1) W3CASE(64, 2, 4, 2, 4, 1) W3CASE(64, 2, 4, 0, 4, 1)
    W3CASE(64, 4, 2, 1, 4, 1) W3CASE(64, 4, 2, 2, 4, 1) W3CASE(64, 4, 2, 0, 4, 1)
    W3CASE(64, 4, 4, 2, 4, 1) W3CASE(64, 2, 2, 2, 4, 1)
    W3CASE(64, 1, 4, 1, 4, 1) W3CASE(64, 1, 4, 2, 4, 1) W3CASE(64, 1, 4, 0, 4, 1)
    W3CASE(64, 2, 8, 2, 4, 2) W3CASE(64, 2, 4, 2, 4, 2) W3CASE(64, 4, 4, 2, 4, 2)
    W3CASE(64, 1, 8, 2, 4, 2) W3CASE(64, 1, 4, 2, 4, 2) W3CASE(64, 1, 4, 1, 4, 2)
    W3CASE(128, 1, 4, 2, 4, 2) W3CASE(128, 1, 8, 2, 4, 2) W3CASE(128, 1, 4, 2, 4, 1)
    W3CASE(128, 2, 4, 2, 4, 2) W3CASE(128, 2, 2, 2, 4, 2) W3CASE(128, 2, 4, 2, 4, 1)
    W3CASE(128, 1, 4, 1, 4, 2) W3CASE(128, 2, 4, 1, 4, 2) W3CASE(64, 2, 4, 1, 4, 2)
    W3CASE(64, 4, 2, 2, 4, 2)
    W3CASE(128, 2, 4, 2, 6, 2) W3CASE(128, 1, 4, 2, 6, 2) W3CASE(64, 4, 4, 2, 6, 2)
    W3CASE(64, 2, 4, 2, 6, 2)
    TORCH_CHECK(false, "no wgs3 instantiation");
}

// ------------------------------------------------------------------ wgs4: all-TMA
// m128/256 compute-heavy shapes: BOTH operands staged by TMA into smem and fed
// to wgmma via descriptors (A = 128 W-rows, B = NTOK*TILES tokens), full
// wg_kernel rolling pipeline (full/empty mbarriers, WD groups in flight, no
// block syncs, no register FIFO coupling). W pre-tiled offline (pack_wgs4);
// x pre-tiled by xtile_k. Needs only ~2.2-2.8TB/s of W stream, which the TMA
// path sustains; the win is tensor duty cycle.
DINL void wgmma64dd(float* d, unsigned long long da, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "%32, %33, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
          "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
          "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(accum));
}

DINL void wgmma128dd(float* d, unsigned long long da, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        "%64, %65, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db), "r"(accum));
}

template <int NTOK, int TILES, int PM, int NST, int WD>
__global__ void __launch_bounds__(256, 1) wgs4_k(
    const char* __restrict__ Wt, const char* __restrict__ xt,
    void* __restrict__ out, int m, int N, int K, int SK) {
    extern __shared__ __align__(1024) char smem[];
    const int tid = threadIdx.x;
    const int wg = tid >> 7, lw = (tid >> 5) & 3, lane = tid & 31;
    const int nb = blockIdx.x / SK, sk = blockIdx.x - nb * SK;
    const int kslice = K / SK;
    const int KT = kslice >> 6;
    constexpr int MR = NTOK * TILES;
    constexpr int WSLOT = 16384;             // [8kc][128 rows][8e]
    constexpr int XSLOT = MR * 128;          // [8kc][MR toks][8e]
    constexpr int SLOT = WSLOT + XSLOT;
    constexpr int PF = NST - 1 - WD;

    const long KTtot = K >> 6;
    const char* wsrc = Wt + ((long)nb * KTtot + (long)sk * KT) * WSLOT;
    const char* xsrc = xt + (long)sk * KT * (long)XSLOT;

    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned mb = sbase + NST * SLOT;
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);
        mbar_init(mb + NST * 8 + tid * 8, 256);
    }
    __syncthreads();

    auto stage = [&](int sl, int kt) {
        if (tid == 0) {
            mbar_expect_tx(mb + sl * 8, SLOT);
            bulk_g2s(smem + sl * SLOT, wsrc + (long)kt * WSLOT, WSLOT, mb + sl * 8);
            bulk_g2s(smem + sl * SLOT + WSLOT, xsrc + (long)kt * XSLOT, XSLOT,
                     mb + sl * 8);
        }
    };
    for (int kt = 0; kt < PF && kt < KT; kt++) stage(kt, kt);

    // desc strides: A rows within kc slab at 16B, 8-row core 128B, kc slab 2048B;
    // B tokens within kc slab at 16B, 8-token core 128B, kc slab MR*16B.
    const unsigned long long dha =
        ((unsigned long long)((2048 >> 4) & 0x3FFF) << 16) |
        ((unsigned long long)((128 >> 4) & 0x3FFF) << 32);
    const unsigned long long dhb =
        ((unsigned long long)(((MR * 16) >> 4) & 0x3FFF) << 16) |
        ((unsigned long long)((128 >> 4) & 0x3FFF) << 32);

    float acc[TILES][NTOK / 2];
#pragma unroll
    for (int t = 0; t < TILES; t++)
#pragma unroll
        for (int i = 0; i < NTOK / 2; i++) acc[t][i] = 0.f;

    int sl = 0, cph = 0, psl = PF % NST, pround = PF / NST, rsl = NST - WD;
    if (rsl >= NST) rsl -= NST;
    for (int kt = 0; kt < KT; kt++) {
        const int P = kt + PF;
        if (P < KT) {
            if (pround > 0) mbar_wait(mb + NST * 8 + psl * 8, (pround - 1) & 1);
            stage(psl, P);
        }
        mbar_wait(mb + sl * 8, cph);
        const unsigned wslot = sbase + (unsigned)(sl * SLOT);
        const unsigned xslot = wslot + WSLOT;
        wgmma_fence();
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const unsigned long long da =
                dha | (((wslot + q * 2 * 2048 + wg * 1024) >> 4) & 0x3FFF);
#pragma unroll
            for (int t = 0; t < TILES; t++) {
                const unsigned long long db =
                    dhb | (((xslot + q * 2 * (MR * 16) + t * (NTOK * 16)) >> 4) & 0x3FFF);
                if (NTOK == 128) wgmma128dd(acc[t], da, db, (kt > 0 || q > 0) ? 1 : 0);
                else wgmma64dd(acc[t], da, db, (kt > 0 || q > 0) ? 1 : 0);
            }
        }
        wgmma_commit();
        wgmma_waitnc<WD>();
        if (kt >= WD) mbar_arrive(mb + NST * 8 + rsl * 8);
        sl++; if (sl == NST) { sl = 0; cph ^= 1; }
        psl++; if (psl == NST) { psl = 0; pround++; }
        rsl++; if (rsl == NST) rsl = 0;
    }
    wgmma_waitnc<0>();
#pragma unroll
    for (int t = 0; t < TILES; t++) fence_acc(acc[t], NTOK / 2);

    const int r0 = nb * 128 + wg * 64 + lw * 16 + (lane >> 2);
    const int t4 = 2 * (lane & 3);
    if (PM == 1) {
        float* Pp = reinterpret_cast<float*>(out) + (long)sk * m * N;
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    Pp[(long)tok * N + r0] = acc[t][4 * j];
                    Pp[(long)tok * N + r0 + 8] = acc[t][4 * j + 2];
                }
                if (tok + 1 < m) {
                    Pp[(long)(tok + 1) * N + r0] = acc[t][4 * j + 1];
                    Pp[(long)(tok + 1) * N + r0 + 8] = acc[t][4 * j + 3];
                }
            }
    } else if (PM == 2) {
        __nv_bfloat16* Pp = reinterpret_cast<__nv_bfloat16*>(out) + (long)sk * m * N;
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    Pp[(long)tok * N + r0] = __float2bfloat16(acc[t][4 * j]);
                    Pp[(long)tok * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 2]);
                }
                if (tok + 1 < m) {
                    Pp[(long)(tok + 1) * N + r0] = __float2bfloat16(acc[t][4 * j + 1]);
                    Pp[(long)(tok + 1) * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 3]);
                }
            }
    } else {
        __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    O[(long)tok * N + r0] = __float2bfloat16(acc[t][4 * j]);
                    O[(long)tok * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 2]);
                }
                if (tok + 1 < m) {
                    O[(long)(tok + 1) * N + r0] = __float2bfloat16(acc[t][4 * j + 1]);
                    O[(long)(tok + 1) * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 3]);
                }
            }
    }
}

void wgs4_launch(at::Tensor Wt, at::Tensor xt, at::Tensor out, int64_t m, int64_t N,
                 int64_t K, int64_t NTOK, int64_t TILES, int64_t PM, int64_t SK,
                 int64_t NST, int64_t WD) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const long MR = NTOK * TILES;
    const int sh = (int)(NST * (16384 + MR * 128) + NST * 16 + 64);
    dim3 grid((unsigned)((N / 128) * SK)), block(256u);
    const char* w = reinterpret_cast<const char*>(Wt.data_ptr());
    const char* x = reinterpret_cast<const char*>(xt.data_ptr());
    void* o = out.data_ptr();
#define W4CASE(nt, tl, pm, nst, wd)                                                       \
    if (NTOK == nt && TILES == tl && PM == pm && NST == nst && WD == wd) {                \
        cudaFuncSetAttribute(wgs4_k<nt, tl, pm, nst, wd>,                                 \
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);    \
        wgs4_k<nt, tl, pm, nst, wd><<<grid, block, sh, stream>>>(w, x, o, (int)m,         \
                                                         (int)N, (int)K, (int)SK);        \
        return;                                                                           \
    }
    W4CASE(128, 2, 2, 4, 2) W4CASE(128, 2, 2, 4, 1) W4CASE(128, 2, 1, 4, 2)
    W4CASE(128, 2, 2, 3, 1) W4CASE(128, 2, 2, 5, 2)
    W4CASE(128, 1, 2, 4, 2) W4CASE(128, 1, 2, 4, 1) W4CASE(128, 1, 1, 4, 2)
    W4CASE(128, 1, 2, 5, 2) W4CASE(128, 1, 2, 6, 2)
    W4CASE(64, 2, 2, 4, 2) W4CASE(64, 2, 2, 5, 2) W4CASE(64, 1, 2, 5, 2)
    W4CASE(64, 4, 2, 4, 2) W4CASE(64, 4, 1, 4, 2)
    TORCH_CHECK(false, "no wgs4 instantiation");
}

// ------------------------------------------------------------------ wgs2: x-ring
// m128/256: x does not fit smem once; stage [8 kc][MR][8e] per 64-k step through
// an NST-slot cp.async ring (PF = NST-1 ahead). W stream identical to wgs_k.
// PM: 1 = fp32 partials, 2 = bf16 partials, 0 = direct bf16 (SK==1).
template <int NTOK, int TILES, int G, int PM, int NST>
__global__ void __launch_bounds__(256, 1) wgs2_k(
    const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ X,
    void* __restrict__ out, int m, int N, int K, int SK) {
    extern __shared__ __align__(1024) __nv_bfloat16 xs[];
    const int tid = threadIdx.x;
    const int wg = tid >> 7, lw = (tid >> 5) & 3, lane = tid & 31;
    const int nb = blockIdx.x / SK, sk = blockIdx.x - nb * SK;
    const int kslice = K / SK, kstart = sk * kslice;
    const int KT = kslice >> 6;
    constexpr int MR = NTOK * TILES;
    constexpr int SLOT = MR * 64;            // bf16 elems per stage
    constexpr int PF = NST - 1;

    const long KTtot = K >> 6;
    const uint4* wbase = Wp + ((((long)nb * 2 + wg) * 4 + lw) * KTtot + (kstart >> 6)) * 128
                         + lane;

    // stage k-step kt into slot kt%NST: 16B chunks [kc][r]
    auto stage = [&](int kt) {
        __nv_bfloat16* st = xs + (long)(kt % NST) * SLOT;
        const int base_k = kstart + kt * 64;
#pragma unroll
        for (int i = 0; i < MR / 32; i++) {       // 8*MR/256 chunks per thread
            const int c = i * 256 + tid;
            const int kc = c / MR, r = c - kc * MR;
            if (r < m)
                cp16(st + ((long)kc * MR + r) * 8, X + (long)r * K + base_k + kc * 8);
            else
                *reinterpret_cast<uint4*>(st + ((long)kc * MR + r) * 8) =
                    make_uint4(0u, 0u, 0u, 0u);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    for (int kt = 0; kt < PF && kt < KT; kt++) stage(kt);

    unsigned wv[G][16];
#pragma unroll
    for (int g = 0; g < G; g++)
        if (g < KT) {
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint4 v = __ldcs(wbase + (long)g * 128 + q * 32);
                wv[g][4 * q] = v.x; wv[g][4 * q + 1] = v.y;
                wv[g][4 * q + 2] = v.z; wv[g][4 * q + 3] = v.w;
            }
        }

    const unsigned sbase = (unsigned)__cvta_generic_to_shared(xs);
    const unsigned long long dhi =
        ((unsigned long long)(((MR * 16) >> 4) & 0x3FFF) << 16) |
        ((unsigned long long)((128 >> 4) & 0x3FFF) << 32);

    float acc[TILES][NTOK / 2];
#pragma unroll
    for (int t = 0; t < TILES; t++)
#pragma unroll
        for (int i = 0; i < NTOK / 2; i++) acc[t][i] = 0.f;

    for (int kt0 = 0; kt0 < KT; kt0 += G) {
#pragma unroll
        for (int g = 0; g < G; g++) {
            const int kt = kt0 + g;
            if (kt + PF < KT) stage(kt + PF);
            asm volatile("cp.async.wait_group %0;" :: "n"(PF) : "memory");
            __syncthreads();
            fence_proxy_async();
            const unsigned slotb = sbase + (unsigned)((kt % NST) * (SLOT * 2));
            wgmma_fence();
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const unsigned saddr = slotb + (unsigned)(q * 2 * (MR * 16));
#pragma unroll
                for (int t = 0; t < TILES; t++) {
                    const unsigned long long db =
                        dhi | (((saddr + t * (NTOK * 16)) >> 4) & 0x3FFF);
                    if (NTOK == 64) wgmma64(acc[t], wv[g] + 4 * q, db, kt > 0 ? 1 : (q > 0 ? 1 : 0));
                    else if (NTOK == 32) wgmma32(acc[t], wv[g] + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
                    else wgmma16(acc[t], wv[g] + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
                }
            }
            wgmma_commit();
            wgmma_wait<0>();
            __syncthreads();   // all consumers done with slot kt before its reuse
            if (kt + G < KT) {
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint4 v = __ldcs(wbase + (long)(kt + G) * 128 + q * 32);
                    wv[g][4 * q] = v.x; wv[g][4 * q + 1] = v.y;
                    wv[g][4 * q + 2] = v.z; wv[g][4 * q + 3] = v.w;
                }
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < 16; i++) fence_u(wv[g][i]);
#pragma unroll
    for (int t = 0; t < TILES; t++) fence_acc(acc[t], NTOK / 2);

    const int r0 = nb * 128 + wg * 64 + lw * 16 + (lane >> 2);
    const int t4 = 2 * (lane & 3);
    if (PM == 1) {
        float* P = reinterpret_cast<float*>(out) + (long)sk * m * N;
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    P[(long)tok * N + r0] = acc[t][4 * j];
                    P[(long)tok * N + r0 + 8] = acc[t][4 * j + 2];
                }
                if (tok + 1 < m) {
                    P[(long)(tok + 1) * N + r0] = acc[t][4 * j + 1];
                    P[(long)(tok + 1) * N + r0 + 8] = acc[t][4 * j + 3];
                }
            }
    } else if (PM == 2) {
        __nv_bfloat16* P = reinterpret_cast<__nv_bfloat16*>(out) + (long)sk * m * N;
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    P[(long)tok * N + r0] = __float2bfloat16(acc[t][4 * j]);
                    P[(long)tok * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 2]);
                }
                if (tok + 1 < m) {
                    P[(long)(tok + 1) * N + r0] = __float2bfloat16(acc[t][4 * j + 1]);
                    P[(long)(tok + 1) * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 3]);
                }
            }
    } else {
        __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
        for (int t = 0; t < TILES; t++)
#pragma unroll
            for (int j = 0; j < NTOK / 8; j++) {
                const int tok = t * NTOK + 8 * j + t4;
                if (tok < m) {
                    O[(long)tok * N + r0] = __float2bfloat16(acc[t][4 * j]);
                    O[(long)tok * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 2]);
                }
                if (tok + 1 < m) {
                    O[(long)(tok + 1) * N + r0] = __float2bfloat16(acc[t][4 * j + 1]);
                    O[(long)(tok + 1) * N + r0 + 8] = __float2bfloat16(acc[t][4 * j + 3]);
                }
            }
    }
}

// bf16 partial reduce: out[i] = bf16(sum_sk fp32(P[sk][i])), 8 elems per thread
__global__ void reduce_kb(const __nv_bfloat16* __restrict__ P,
                          __nv_bfloat16* __restrict__ out, long plane, int SK) {
    const long t = ((long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (t >= plane) return;
    float s[8] = {0.f};
    for (int si = 0; si < SK; si++) {
        uint4 v = *reinterpret_cast<const uint4*>(P + plane * si + t);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 f = __bfloat1622float2(b[j]);
            s[2 * j] += f.x; s[2 * j + 1] += f.y;
        }
    }
    __nv_bfloat162 o[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
        o[j] = __float22bfloat162_rn(make_float2(s[2 * j], s[2 * j + 1]));
    *reinterpret_cast<uint4*>(out + t) = *reinterpret_cast<const uint4*>(o);
}

void reduce_b_launch(at::Tensor P, at::Tensor out, int64_t SK) {
    auto stream = at::cuda::getCurrentCUDAStream();
    long plane = out.numel();
    long thr = (plane / 8 + 255) / 256;
    reduce_kb<<<(unsigned)thr, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(P.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), plane, (int)SK);
}

void wgs2_launch(at::Tensor Wp, at::Tensor X, at::Tensor out, int64_t m, int64_t N,
                 int64_t K, int64_t NTOK, int64_t TILES, int64_t G, int64_t PM,
                 int64_t SK, int64_t NST) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const long MR = NTOK * TILES;
    const int sh = (int)(NST * MR * 64 * 2);
    dim3 grid((unsigned)((N / 128) * SK)), block(256u);
    const uint4* w = reinterpret_cast<const uint4*>(Wp.data_ptr());
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr());
    void* o = out.data_ptr();
#define W2CASE(nt, tl, g, pm, nst)                                                        \
    if (NTOK == nt && TILES == tl && G == g && PM == pm && NST == nst) {                  \
        cudaFuncSetAttribute(wgs2_k<nt, tl, g, pm, nst>,                                  \
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);    \
        wgs2_k<nt, tl, g, pm, nst><<<grid, block, sh, stream>>>(w, x, o, (int)m, (int)N,  \
                                                                (int)K, (int)SK);         \
        return;                                                                           \
    }
    W2CASE(64, 2, 4, 1, 4) W2CASE(64, 2, 4, 2, 4) W2CASE(64, 2, 4, 0, 4)
    W2CASE(64, 4, 2, 1, 4) W2CASE(64, 4, 2, 2, 4) W2CASE(64, 4, 2, 0, 4)
    W2CASE(64, 2, 2, 2, 4) W2CASE(64, 4, 4, 2, 4)
    W2CASE(64, 1, 4, 1, 4) W2CASE(64, 1, 4, 2, 4) W2CASE(64, 1, 4, 0, 4)
    TORCH_CHECK(false, "no wgs2 instantiation");
}

void wgs_launch(at::Tensor Wp, at::Tensor X, at::Tensor out, int64_t m, int64_t N,
                int64_t K, int64_t NTOK, int64_t TILES, int64_t G, int64_t SPLIT,
                int64_t SK, int64_t MODE, int64_t OCC, int64_t FLAT) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const long MR = NTOK * TILES;
    const int sh = (int)((K / SK) * MR * 2) + 64;
    dim3 grid((unsigned)((N / 128) * SK)), block(256u);
    const uint4* w = reinterpret_cast<const uint4*>(Wp.data_ptr());
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr());
    void* o = out.data_ptr();
#define WCASE(nt, g, md, oc, fl)                                                          \
    if (NTOK == nt && TILES == 1 && G == g && MODE == md && OCC == oc && FLAT == fl) {    \
        cudaFuncSetAttribute(wgs_k<nt, 1, g, md, oc, fl>,                                 \
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);    \
        wgs_k<nt, 1, g, md, oc, fl><<<grid, block, sh, stream>>>(w, x, o, (int)m, (int)N, \
                                                             (int)K, (int)SK, (int)SPLIT);\
        return;                                                                           \
    }
    WCASE(16, 2, 0, 1, 0) WCASE(16, 4, 0, 1, 0) WCASE(16, 8, 0, 1, 0)
    WCASE(16, 2, 0, 2, 0) WCASE(16, 4, 0, 2, 0)
    WCASE(32, 2, 0, 1, 0) WCASE(32, 4, 0, 1, 0) WCASE(32, 8, 0, 1, 0)
    WCASE(32, 2, 0, 2, 0) WCASE(32, 4, 0, 2, 0)
    WCASE(16, 2, 0, 1, 1) WCASE(16, 4, 0, 1, 1) WCASE(16, 8, 0, 1, 1)
    WCASE(16, 2, 0, 2, 1) WCASE(16, 4, 0, 2, 1)
    WCASE(32, 2, 0, 1, 1) WCASE(32, 4, 0, 1, 1) WCASE(32, 8, 0, 1, 1)
    WCASE(32, 2, 0, 2, 1) WCASE(32, 4, 0, 2, 1)
    WCASE(16, 4, 1, 1, 0) WCASE(16, 8, 1, 1, 0) WCASE(16, 4, 1, 2, 0)
    WCASE(16, 4, 1, 1, 1) WCASE(16, 8, 1, 1, 1) WCASE(16, 4, 1, 2, 1)
    WCASE(16, 4, 3, 1, 0) WCASE(16, 4, 3, 1, 1)
    WCASE(16, 2, 0, 1, 2) WCASE(16, 4, 0, 1, 2) WCASE(16, 8, 0, 1, 2)
    WCASE(16, 2, 0, 2, 2) WCASE(16, 4, 0, 2, 2)
    WCASE(32, 2, 0, 1, 2) WCASE(32, 4, 0, 1, 2) WCASE(32, 8, 0, 1, 2)
    WCASE(32, 2, 0, 2, 2) WCASE(32, 4, 0, 2, 2)
    TORCH_CHECK(false, "no wgs instantiation");
}

void wgs13_launch(at::Tensor Wm, at::Tensor We, at::Tensor We4, at::Tensor X,
                  at::Tensor out, int64_t m, int64_t N, int64_t K, int64_t NTOK,
                  int64_t G, int64_t SPLIT, int64_t SK, int64_t OCC, int64_t EB) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const long MR = NTOK;
    const int sh = (int)((K / SK) * MR * 2) + 64 + 4096;
    dim3 grid((unsigned)((N / 128) * SK)), block(256u);
    const uint4* w = reinterpret_cast<const uint4*>(Wm.data_ptr());
    const uint4* we = reinterpret_cast<const uint4*>(We.data_ptr());
    const unsigned* we4 = reinterpret_cast<const unsigned*>(We4.data_ptr());
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr());
    void* o = out.data_ptr();
#define W13CASE(nt, g, oc)                                                                \
    if (NTOK == nt && G == g && OCC == oc) {                                              \
        cudaFuncSetAttribute((void (*)(const uint4*, const __nv_bfloat16*, void*, int,    \
                                       int, int, int, int, const uint4*, const unsigned*, \
                                       int))wgs_k<nt, 1, g, 0, oc, 0, 1>,                 \
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);    \
        wgs_k<nt, 1, g, 0, oc, 0, 1><<<grid, block, sh, stream>>>(                        \
            w, x, o, (int)m, (int)N, (int)K, (int)SK, (int)SPLIT, we, we4, (int)EB);      \
        return;                                                                           \
    }
    W13CASE(16, 2, 1) W13CASE(16, 4, 1) W13CASE(16, 2, 2) W13CASE(16, 4, 2)
    W13CASE(32, 2, 1) W13CASE(32, 4, 1) W13CASE(32, 2, 2) W13CASE(32, 4, 2)
    TORCH_CHECK(false, "no wgs13 instantiation");
}
"""

_WGS_CPP_SRC = """
void wgs_launch(at::Tensor Wp, at::Tensor X, at::Tensor out, int64_t m, int64_t N,
                int64_t K, int64_t NTOK, int64_t TILES, int64_t G, int64_t SPLIT,
                int64_t SK, int64_t MODE, int64_t OCC, int64_t FLAT);
void wgs2_launch(at::Tensor Wp, at::Tensor X, at::Tensor out, int64_t m, int64_t N,
                 int64_t K, int64_t NTOK, int64_t TILES, int64_t G, int64_t PM,
                 int64_t SK, int64_t NST);
void reduce_b_launch(at::Tensor P, at::Tensor out, int64_t SK);
void gv2_launch(at::Tensor W, at::Tensor X, at::Tensor out, int64_t N, int64_t K,
                int64_t U, int64_t OUT, int64_t PAIRS);
void wgs4_launch(at::Tensor Wt, at::Tensor xt, at::Tensor out, int64_t m, int64_t N,
                 int64_t K, int64_t NTOK, int64_t TILES, int64_t PM, int64_t SK,
                 int64_t NST, int64_t WD);
void wgs13_launch(at::Tensor Wm, at::Tensor We, at::Tensor We4, at::Tensor X,
                  at::Tensor out, int64_t m, int64_t N, int64_t K, int64_t NTOK,
                  int64_t G, int64_t SPLIT, int64_t SK, int64_t OCC, int64_t EB);
void gv13_launch(at::Tensor Wm, at::Tensor We4, at::Tensor We1, at::Tensor X,
                 at::Tensor out, int64_t N, int64_t K, int64_t U, int64_t WPC,
                 int64_t EB);
void xtile_launch(at::Tensor X, at::Tensor xt, int64_t m, int64_t MR, int64_t K);
void wgs3_launch(at::Tensor Wp, at::Tensor xt, at::Tensor out, int64_t m, int64_t N,
                 int64_t K, int64_t NTOK, int64_t TILES, int64_t G, int64_t PM,
                 int64_t SK, int64_t NST, int64_t WD);
"""


def get_ext():
    global _EXT
    if _EXT is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="okc_wgs_v6_w14p",
            cpp_sources=[_WGS_CPP_SRC],
            cuda_sources=[_WGS_CUDA_SRC],
            functions=["wgs_launch", "wgs2_launch", "wgs3_launch", "xtile_launch",
                       "reduce_b_launch", "gv2_launch", "wgs4_launch", "wgs13_launch", "gv13_launch"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=os.environ.get("WGS_VERBOSE", "0") == "1",
        )
    return _EXT


def _order13(t: torch.Tensor) -> torch.Tensor:
    """[N, K] any dtype -> flat in [nb][wg][lw][ktg][lane][j] order,
    j = q*8 + (2e+h)*2 + p (the wgs13 per-thread 32-weight consumption order)."""
    N, K = t.shape
    v = t.view(N // 128, 2, 4, 2, 8, K // 64, 4, 2, 4, 2)
    #       nb0  wg1 lw2 h3 g4  ktg5  q6 e7 t8 p9
    return v.permute(0, 1, 2, 5, 4, 8, 6, 7, 3, 9).reshape(-1)


def pack13_wgs(w: torch.Tensor):
    """13-bit lossless pack (v5's court-proven scheme: 5-bit exponent window,
    code 0 <=> e == 0) in wgs13 order. Returns (mant u8, exp16 u8, exp4 u8,
    ebias) or None when the tensor does not fit the window."""
    N, K = w.shape
    if N % 128 or K % 64:
        return None
    dev = w.device
    bits = w.view(torch.uint16).to(torch.int32)
    e = (bits >> 7) & 0xFF
    mb = ((bits >> 8) & 0x80) | (bits & 0x7F)
    nz = e != 0
    if not bool(nz.any()):
        return None
    emin, emax = int(e[nz].min()), int(e[nz].max())
    if emax - emin >= 31:
        return None
    ebias = emin - 1
    v = torch.where(nz, e - ebias, torch.zeros_like(e))
    rec = ((mb & 0x80) << 8) | (torch.where(v > 0, v + ebias, torch.zeros_like(v)) << 7) \
        | (mb & 0x7F)
    if not torch.equal(rec, bits):   # hard exactness gate
        return None
    mant = _order13(mb.to(torch.uint8)).contiguous()
    codes = _order13(v).view(-1, 32)                       # per-thread 32 codes
    ar5 = torch.arange(5, device=dev, dtype=torch.int32)
    b160 = ((codes.unsqueeze(-1) >> ar5) & 1).reshape(-1, 5, 32).to(torch.int64)
    pw = torch.ones(32, dtype=torch.int64, device=dev) << torch.arange(
        32, dtype=torch.int64, device=dev)
    words = (b160 * pw).sum(-1)                            # [T, 5] u32 (LE bits)
    byts = [((words >> (8 * b)) & 0xFF).to(torch.uint8) for b in range(4)]
    wb = torch.stack(byts, dim=-1)                         # [T, 5, 4B]
    exp16 = wb[:, :4, :].reshape(-1).contiguous()          # [T][16B]
    exp4 = wb[:, 4, :].reshape(-1).contiguous()            # [T][4B]
    return mant, exp16, exp4, ebias


def pack13_gv(w: torch.Tensor):
    """13-bit pack in NATURAL row-major order for the m1 rows-GEMV:
    (mant u8 [N,K], exp-lo u32 [N,K/8], exp-hi u8 [N,K/8], ebias) or None."""
    N, K = w.shape
    if K % 8:
        return None
    dev = w.device
    bits = w.view(torch.uint16).to(torch.int32)
    e = (bits >> 7) & 0xFF
    mb = ((bits >> 8) & 0x80) | (bits & 0x7F)
    nz = e != 0
    if not bool(nz.any()):
        return None
    emin, emax = int(e[nz].min()), int(e[nz].max())
    if emax - emin >= 31:
        return None
    ebias = emin - 1
    v = torch.where(nz, e - ebias, torch.zeros_like(e))
    rec = ((mb & 0x80) << 8) | (torch.where(v > 0, v + ebias, torch.zeros_like(v)) << 7) \
        | (mb & 0x7F)
    if not torch.equal(rec, bits):
        return None
    mant = mb.to(torch.uint8).contiguous()
    g = v.view(N, K // 8, 8).to(torch.int64)
    sh = (5 * torch.arange(8, device=dev, dtype=torch.int64)).view(1, 1, 8)
    p64 = (g << sh).sum(-1)                                  # 40-bit LE
    e4 = (p64 & 0xFFFFFFFF).to(torch.int32).contiguous()
    e1 = ((p64 >> 32) & 0xFF).to(torch.uint8).contiguous()
    return mant, e4, e1, ebias


def pack_wgs4(w: torch.Tensor) -> torch.Tensor:
    """[N, K] bf16 -> wgs4 A-desc stage images: [nb][ktg][8 kc][128 rows][8e]."""
    N, K = w.shape
    assert N % 128 == 0 and K % 64 == 0
    v = w.view(N // 128, 128, K // 64, 8, 8)
    #       nb0   r1    ktg2    kc3 e4
    return v.permute(0, 2, 3, 1, 4).contiguous().view(-1)


def pack_wgs_flat(w: torch.Tensor, SK: int) -> torch.Tensor:
    """FLAT repack for a fixed (nb x SK) grid: 512B warp-load blocks ordered
    [ktl][q][nb][sk][wg][lw] so the grid's lockstep step reads one contiguous
    window. Pure permutation of pack_wgs output."""
    N, K = w.shape
    nbc, KTtot = N // 128, K // 64
    assert KTtot % SK == 0
    KT = KTtot // SK
    base = pack_wgs(w).view(nbc, 2, 4, SK, KT, 4, 256)
    #                        nb wg lw  sk  ktl q  512B
    return base.permute(4, 5, 0, 3, 1, 2, 6).contiguous().view(-1)


def pack_wgs(w: torch.Tensor) -> torch.Tensor:
    """[N, K] bf16 -> wgmma A-fragment stream pack (pure bf16 permutation).

    Row  = nb*128 + wg*64 + lw*16 + h*8 + g   (wg2, lw4, h2, g8)
    Col  = ktg*64 + q*16 + e*8 + t*2 + p      (q4, e2, t4, p2)
    Out  = [nb][wg][lw][ktg][q][lane=4g+t][u32=2e+h][p]  (16B per lane per q)
    """
    N, K = w.shape
    assert N % 128 == 0 and K % 64 == 0
    v = w.view(N // 128, 2, 4, 2, 8, K // 64, 4, 2, 4, 2)
    #       nb0  wg1 lw2 h3 g4  ktg5  q6 e7 t8 p9
    return v.permute(0, 1, 2, 5, 6, 4, 8, 7, 3, 9).contiguous().view(-1)


# ===== shims: v5 / wgs captured as plain namespace objects (no module edits,
# see court/NOTICE-STATIC-CHECKS.md) BEFORE the v6 dispatch defs shadow them ===
import types as _types
_v5 = _types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn, _mm=_mm,
                             _ext=_ext)
_wgs = _types.SimpleNamespace(get_ext=get_ext, pack_wgs=pack_wgs,
                              pack13_wgs=pack13_wgs, pack_wgs4=pack_wgs4,
                              pack13_gv=pack13_gv)


# ===================== v6 dispatch =====================
# okc: problem=muse_bf16_proj
"""v5p (judge-verified hybrid; see LOG 10-23): v5 (untouched m<=8 CUDA GEMV + mma m8 + fused routers + fallbacks) plus
wgmma streaming kernels (wgs/wgs2, see wgs_kernel.py) for the m>=9 dense buckets.

Dispatch:
  m 9..16   -> wgs  NTOK16 (x resident in smem, split-K fp32/bf16 partials)
  m 17..32  -> wgs  NTOK32
  m 33..256 -> wgs2 NTOK64 x TILES (x-ring staged per 64-k step)
  router    -> v5 paths (fused Triton hi/lo m<=128; wgs-router m256 optional)
Everything not matched by a config entry falls through to v5 (Triton/cuBLAS).
"""

import torch
import triton
import triton.language as tl


_wgs_ext = _wgs.get_ext()

prepare_v5 = _v5.prepare


def prepare(weights):
    state = _v5.prepare(weights)
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        if any(k[0] == name for k in _WGS):
            state["wgs_" + name] = _wgs.pack_wgs(state[name])
        if any(k[0] == name for k in _WGS13):
            pk = _wgs.pack13_wgs(state[name])
            if pk is not None:
                (state["w13m_" + name], state["w13e_" + name],
                 state["w13f_" + name], state["w13b_" + name]) = pk
        if any(k[0] == name for k in _WGS4):
            state["wgs4_" + name] = _wgs.pack_wgs4(state[name])
        if name in _GV13:
            pk = _wgs.pack13_gv(state[name])
            if pk is not None:
                (state["g13m_" + name], state["g13e_" + name],
                 state["g13f_" + name], state["g13b_" + name]) = pk
    return state


# layer -> U for the flat m1 GEMV (gv2); MEASURED DEAD -> keep empty
_GV2 = {}
_GV2R = None
# layer -> (U, WPC) for the 13-bit m1 rows-GEMV (gv13); measured winners:
# pooler 21.60 (v5 23.10), qkv 15.71 (17.60), unpooler-slice 8.16 (9.34); o keeps v5
_GV13 = {
    "unpooler": (8, 8),
}
# (layer, bucket) -> (NTOK, SK, G, OCC) for the 13-bit wgs path (c13)
_WGS13 = {}
# router bucket 256: (BLOCK_N, BLOCK_K, SPLIT_K, warps, stages) for fused m-split
_RMS = (32, 128, 8, 4, 3)          # measured 18.62 vs base 20.61 (rel 3e-6)
# (layer, bucket) -> (NTOK, SK, G, MODE, OCC, SPLIT, FLAT); buckets 16/32 (wgs)
_WGS = {}
# (layer, bucket) -> (NTOK, TILES, PM, SK, NST, WD) for wgs4 (both-desc TMA)
_WGS4 = {}
# bucket -> (NTOK, TILES, SK, G, NST) for the wgs3 stacked hi/lo router
_WGS3R = {}
# (layer, bucket) -> (NTOK, TILES, SK, G, PM, NST, WD); buckets 64/128/256 (wgs3)
_WGS2 = {}


@triton.jit
def _router_fused_m(x_ptr, hi_ptr, lo_ptr, out_ptr, M,
                    N: tl.constexpr, K: tl.constexpr,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    k_per = K // SPLIT_K
    k_start = pid_k * k_per
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_start + k_per, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_t = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                      mask=m_mask[:, None], other=0.0)
        wh = tl.load(hi_ptr + offs_n[:, None] * K + offs_k[None, :])
        wl = tl.load(lo_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(x_t, tl.trans(wh), out_dtype=tl.float32)
        acc += tl.dot(x_t, tl.trans(wl), out_dtype=tl.float32)
    tl.atomic_add(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
                  mask=m_mask[:, None])


def _wbucket(m):
    if m <= 8:
        return None
    for b in (16, 32, 64, 128, 256):
        if m <= b:
            return b
    return None


def kernel_fn(data, state):
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    if layer == "router" and 128 < m <= 256 and _RMS is not None:
        hi, lo = state["router_hi"], state["router_lo"]
        if hi.shape == (n, k):
            BN, BK, SKr, warps, stages = _RMS
            if n % BN == 0 and k % (SKr * BK) == 0:
                x = data["x"]
                out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
                _router_fused_m[(n // BN, SKr, (m + 127) // 128)](
                    x, hi, lo, out, m, N=n, K=k, BLOCK_M=128, BLOCK_N=BN,
                    BLOCK_K=BK, SPLIT_K=SKr, num_warps=warps, num_stages=stages)
                return out
    if layer == "router" and m == 1 and _GV2R is not None:
        pairs = state["router_pairs"]
        if pairs.shape[0] == 2 * n and pairs.shape[1] == k \
                and (k // 8) % (32 * _GV2R) == 0:
            x = data["x"]
            out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
            _wgs_ext.gv2_launch(pairs, x, out, 2 * n, k, _GV2R, 0, 1)
            return out
    if layer in ("qkv_gate", "o", "pooler", "unpooler"):
        b = _wbucket(m)
        w = state[layer]
        if m == 1 and layer in _GV13 and ("g13m_" + layer) in state \
                and w.shape[1] == k and n <= w.shape[0]:
            U, WPC = _GV13[layer]
            if (k // 8) % (32 * U) == 0:
                x = data["x"]
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                _wgs_ext.gv13_launch(state["g13m_" + layer][:n], state["g13e_" + layer][:n],
                                 state["g13f_" + layer][:n], x, out, n, k, U, WPC,
                                 state["g13b_" + layer])
                return out
        if m == 1 and layer in _GV2 and w.shape[1] == k and n <= w.shape[0]:
            U = _GV2[layer]
            if (k // 8) % (32 * U) == 0:
                x = data["x"]
                out = torch.zeros((m, n), dtype=torch.bfloat16, device=x.device)
                _wgs_ext.gv2_launch(w[:n], x, out, n, k, U, 1, 0)
                return out
        if (b in (64, 128, 256) and (layer, b) in _WGS4 and ("wgs4_" + layer) in state
                and w.shape[1] == k and n == w.shape[0] and n % 128 == 0):
            NTOK4, TILES4, PM4, SK4, NST4, WD4 = _WGS4[(layer, b)]
            if (k // SK4) % 64 == 0:
                x = data["x"]
                MR4 = NTOK4 * TILES4
                xt = torch.empty(((k // 64) * 8 * MR4 * 8,), dtype=torch.bfloat16,
                                 device=x.device)
                _wgs_ext.xtile_launch(x, xt, m, MR4, k)
                dt = torch.float32 if PM4 == 1 else torch.bfloat16
                P = torch.empty((SK4, m, n), dtype=dt, device=x.device)
                _wgs_ext.wgs4_launch(state["wgs4_" + layer], xt, P, m, n, k, NTOK4,
                                 TILES4, PM4, SK4, NST4, WD4)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                if PM4 == 1:
                    _v5._ext.reduce_launch(P, out, m, n, SK4, 0)
                else:
                    _wgs_ext.reduce_b_launch(P, out, SK4)
                return out
        if layer == "unpooler" and b in (16, 32) and n == w.shape[0]:
            # v5's Triton entry loses to cuBLAS on this box (court: 0.996/0.989)
            return _v5._mm(data["x"], w)
        if (b in (16, 32) and (layer, b) in _WGS13 and ("w13m_" + layer) in state
                and w.shape[1] == k and n == w.shape[0] and n % 128 == 0):
            NTOK, SK, G, OCC = _WGS13[(layer, b)]
            kslice = k // SK
            if kslice % 64 == 0 and (kslice // 64) % G == 0 \
                    and NTOK * kslice * 2 + 4160 <= 220 * 1024:
                x = data["x"]
                P = torch.empty((SK, m, n), dtype=torch.float32, device=x.device)
                _wgs_ext.wgs13_launch(state["w13m_" + layer], state["w13e_" + layer],
                                  state["w13f_" + layer], x, P, m, n, k, NTOK, G,
                                  1, SK, OCC, state["w13b_" + layer])
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                _v5._ext.reduce_launch(P, out, m, n, SK, 0)
                return out
        if (b in (16, 32) and (layer, b) in _WGS and ("wgs_" + layer) in state
                and w.shape[1] == k and n == w.shape[0] and n % 128 == 0):
            NTOK, SK, G, MODE, OCC, SPLIT, FLAT = _WGS[(layer, b)]
            kslice = k // SK
            if kslice % 64 == 0 and (kslice // 64) % G == 0 \
                    and NTOK * kslice * 2 <= 227 * 1024:
                x = data["x"]
                wp = state["wgs_" + layer]
                xin = x
                if FLAT == 2:
                    xin = torch.empty(((k // 64) * 8 * NTOK * 8,),
                                      dtype=torch.bfloat16, device=x.device)
                    _wgs_ext.xtile_launch(x, xin, m, NTOK, k)
                dt = torch.float32 if SPLIT == 1 else torch.bfloat16
                P = torch.empty((SK, m, n), dtype=dt, device=x.device)
                _wgs_ext.wgs_launch(wp, xin, P, m, n, k, NTOK, 1, G, SPLIT, SK, MODE, OCC,
                                FLAT)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                if SPLIT == 1:
                    _v5._ext.reduce_launch(P, out, m, n, SK, 0)
                else:
                    _wgs_ext.reduce_b_launch(P, out, SK)
                return out
        if (b in (64, 128, 256) and (layer, b) in _WGS2 and ("wgs_" + layer) in state
                and w.shape[1] == k and n == w.shape[0] and n % 128 == 0):
            NTOK2, TILES, SK, G, PM, NST, WD = _WGS2[(layer, b)]
            kslice = k // SK
            if kslice % 64 == 0 and (kslice // 64) % G == 0:
                x = data["x"]
                wp = state["wgs_" + layer]
                MR = NTOK2 * TILES
                xt = torch.empty(((k // 64) * 8 * MR * 8,), dtype=torch.bfloat16,
                                 device=x.device)
                _wgs_ext.xtile_launch(x, xt, m, MR, k)
                if PM == 0:
                    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                    _wgs_ext.wgs3_launch(wp, xt, out, m, n, k, NTOK2, TILES, G, 0, SK,
                                     NST, WD)
                    return out
                dt = torch.float32 if PM == 1 else torch.bfloat16
                P = torch.empty((SK, m, n), dtype=dt, device=x.device)
                _wgs_ext.wgs3_launch(wp, xt, P, m, n, k, NTOK2, TILES, G, PM, SK, NST, WD)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                if PM == 1:
                    _v5._ext.reduce_launch(P, out, m, n, SK, 0)
                else:
                    _wgs_ext.reduce_b_launch(P, out, SK)
                return out
    return _v5.kernel_fn(data, state)


# ===================== g12: 12-bit lossless BF16 planes (wave-11 owner, v10) =====================
"""v10_g12 = v5p_single (judge 1.186) + 12-bit lossless weight planes for ['o', 'pooler', 'qkv_gate', 'unpooler'].

Code (per tensor): the 16-binade exponent window holding the most weights is mapped by
an exact power-of-two rescale (2^ks, undone in fp32 on the output) onto exponents
112..127, so the bf16 high byte is s<<7 | 0x38 | 3 bits and the low byte is stored raw:
12 bits/weight, decode = 2 LOP3 + 1 SHF + 4 PRMT per 8 weights straight into the
mma.sync m16n8k16 A fragment. Weights outside the window (zeros, far tail; ~1e-4) are
stored as code 0 and fixed exactly (acc += -vdec*x; acc += w*x). prepare() gates every
tensor with torch.equal through the CUDA decode; a tensor that fails stays on v5p.
Weights are never changed: lossless repack + in-kernel dequant only.
Dispatch: m==1 gemv_k ['o', 'pooler', 'qkv_gate', 'unpooler']; m 2..8 gemm_k ['o', 'pooler', 'qkv_gate', 'unpooler']; m 9..16 gemm_k ['pooler']
or 2-D ['qkv_gate', 'unpooler']; m 17..32 2-D [].
2-D = gemm3_k (CTA = 16*RB rows x one K-slice; the x slice is staged once in smem and
every warp owns a 16-row tile; fp32 partials, escapes patched in-CTA) + reduce3_k
(sums the slices, scales by 2^-ks, converts to bf16).
"""
import types as _g12_types

_v5p = _g12_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)

_G12_SRC = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <cooperative_groups.h>\n#define DEV __device__ __forceinline__\n\ntemplate <int LDM>\nDEV uint4 ldw(const uint4* p) {\n  uint4 r;\n  if constexpr (LDM == 0) {\n    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"\n        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  } else if constexpr (LDM == 1) {\n    r = __ldcs(p);\n  } else {\n    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"\n        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  }\n  return r;\n}\n\nDEV void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n                  uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "\n      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n\n// 12-bit plane decode: 8 weights -> one m16n8k16 A fragment. 7 INT ops.\n// (a & b) | c in one LOP3; km/kc arrive as kernel arguments so ptxas cannot\n// split the two constants into two immediate-form LOP3s.\nDEV uint32_t andor(uint32_t a, uint32_t b, uint32_t c) {\n  uint32_t d;\n  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));\n  return d;\n}\n\nDEV void g12_dec(uint32_t la, uint32_t lb, uint32_t x, uint32_t km, uint32_t kc, uint32_t& a0,\n                 uint32_t& a1, uint32_t& a2, uint32_t& a3) {\n  const uint32_t ha = andor(x, km, kc);\n  const uint32_t hb = andor(__funnelshift_l(x, x, 4), km, kc);\n  a0 = __byte_perm(la, ha, 0x5140);\n  a1 = __byte_perm(la, ha, 0x7362);\n  a2 = __byte_perm(lb, hb, 0x5140);\n  a3 = __byte_perm(lb, hb, 0x7362);\n}\n\nDEV void g12_frag(uint32_t la, uint32_t lb, uint32_t x, uint32_t b0, uint32_t b1, uint32_t km,\n                  uint32_t kc, float (&acc)[4]) {\n  uint32_t a0, a1, a2, a3;\n  g12_dec(la, lb, x, km, kc, a0, a1, a2, a3);\n  mma16816(acc, a0, a1, a2, a3, b0, b1);\n}\n\n// Escape patches: per CTA a fixed block of MAXP int2 {rl<<16 | k, f32 bits};\n// thread i owns pairs (entry, token) = divmod(i + j*blockDim, MT). The entry and its\n// x value are fetched at kernel start, so the tail only does two smem atomics:\n// acc += -vdec*x; acc += w*x (exact on probe rows).\ntemplate <int MAXP, int MT, int NTHR>\nstruct Patch {\n  static constexpr int PP = (MAXP * MT + NTHR - 1) / NTHR;\n  unsigned rl[PP], xr[PP];\n  int tok[PP];\n  float w[PP];\n  DEV void fetch(const int2* __restrict__ pt, const __nv_bfloat16* __restrict__ xh, int rt, int m, int K) {\n#pragma unroll\n    for (int j = 0; j < PP; ++j) {\n      const int pid = threadIdx.x + j * NTHR;\n      const int e = pid / MT, tk = pid % MT;\n      rl[j] = 0xFFFFu; tok[j] = tk; w[j] = 0.f; xr[j] = 0u;\n      if (e < MAXP) {\n        const int2 en = __ldg(pt + (size_t)rt * MAXP + e);\n        const unsigned r = (unsigned)en.x >> 16;\n        if (r < 16u && tk < m) {\n          rl[j] = r;\n          w[j] = __int_as_float(en.y);\n          xr[j] = reinterpret_cast<const unsigned short*>(xh)[(size_t)tk * K + (en.x & 0xFFFF)];\n        }\n      }\n    }\n  }\n  DEV void apply(float* rs, float vdec) {  // rs[tok*16 + row]\n#pragma unroll\n    for (int j = 0; j < PP; ++j)\n      if (rl[j] < 16u) {\n        const float xv = __int_as_float(xr[j] << 16);\n        atomicAdd(&rs[tok[j] * 16 + rl[j]], -vdec * xv);\n        atomicAdd(&rs[tok[j] * 16 + rl[j]], w[j] * xv);\n      }\n  }\n};\n\n// y[n] = sum_k W[n,k] x[k], m = 1. CTA = one 16-row tile, KS warps split K\n// (SPW k64-chunks each); register ring of U warp-steps in flight.\n// MODE 0 = full, 1 = load-only (same stream, xor into a sink).\ntemplate <bool G12, int KS, int SPW, int U, int LDM, int MODE, int MAXP>\n__global__ void __launch_bounds__(KS * 32, KS >= 16 ? 2 : 1)\ngemv_k(const uint4* __restrict__ wp, const uint4* __restrict__ xg,\n       const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,\n       const int2* __restrict__ pt, float vdec, float oscale, int nc,\n       unsigned* __restrict__ sink, uint32_t km, uint32_t kc) {\n  constexpr int NP = G12 ? 3 : 4;\n  static_assert(SPW % U == 0, "SPW % U");\n  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;\n  const int g = lane >> 2, t = lane & 3;\n  const int rt = blockIdx.x;\n  const int c0 = w * SPW;\n  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;\n  const uint4* xp = xg + (size_t)c0 * 8 + 2 * t;\n  __shared__ float red[KS][16];\n  __shared__ float rs[16];\n  uint4 buf[U][NP];\n  uint4 xb[U][2];\n#pragma unroll\n  for (int u = 0; u < U; ++u) {\n#pragma unroll\n    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<LDM>(p + (size_t)u * (NP * 32) + q * 32);\n    if constexpr (MODE == 0 || MODE == 3) {\n      xb[u][0] = __ldg(xp + u * 8);\n      xb[u][1] = __ldg(xp + u * 8 + 1);\n    }\n  }\n  Patch<(MAXP > 0 ? MAXP : 1), 1, KS * 32> pch;\n  if constexpr (MODE == 0 && MAXP > 0) pch.fetch(pt, xh, rt, 1, nc * 64);\n  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};\n  unsigned xo = 0;\n#pragma unroll 1\n  for (int s0 = 0; s0 < SPW; s0 += U) {\n#pragma unroll\n    for (int u = 0; u < U; ++u) {\n      const int s = s0 + u;\n      if constexpr (MODE == 2) {\n        const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];\n        uint32_t d0, d1, d2, d3;\n        g12_dec(a.x, a.y, xx.x, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;\n        g12_dec(a.z, a.w, xx.y, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;\n        g12_dec(b.x, b.y, xx.z, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;\n        g12_dec(b.z, b.w, xx.w, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;\n      } else if constexpr (MODE == 3) {\n        const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];\n        mma16816(acc[0], a.x, a.y, xx.x, xx.y, xb[u][0].x, xb[u][0].y);\n        mma16816(acc[1], a.z, a.w, xx.z, xx.w, xb[u][0].z, xb[u][0].w);\n        mma16816(acc[0], b.x, b.y, a.x ^ b.z, b.w, xb[u][1].x, xb[u][1].y);\n        mma16816(acc[1], b.z, b.w, a.y ^ b.x, xx.w, xb[u][1].z, xb[u][1].w);\n      } else if constexpr (MODE == 0) {\n        if constexpr (G12) {\n          const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];\n          g12_frag(a.x, a.y, xx.x, xb[u][0].x, xb[u][0].y, km, kc, acc[0]);\n          g12_frag(a.z, a.w, xx.y, xb[u][0].z, xb[u][0].w, km, kc, acc[1]);\n          g12_frag(b.x, b.y, xx.z, xb[u][1].x, xb[u][1].y, km, kc, acc[0]);\n          g12_frag(b.z, b.w, xx.w, xb[u][1].z, xb[u][1].w, km, kc, acc[1]);\n        } else {\n          mma16816(acc[0], buf[u][0].x, buf[u][0].y, buf[u][0].z, buf[u][0].w, xb[u][0].x, xb[u][0].y);\n          mma16816(acc[1], buf[u][1].x, buf[u][1].y, buf[u][1].z, buf[u][1].w, xb[u][0].z, xb[u][0].w);\n          mma16816(acc[0], buf[u][2].x, buf[u][2].y, buf[u][2].z, buf[u][2].w, xb[u][1].x, xb[u][1].y);\n          mma16816(acc[1], buf[u][3].x, buf[u][3].y, buf[u][3].z, buf[u][3].w, xb[u][1].z, xb[u][1].w);\n        }\n      } else {\n#pragma unroll\n        for (int q = 0; q < NP; ++q) xo ^= buf[u][q].x ^ buf[u][q].y ^ buf[u][q].z ^ buf[u][q].w;\n      }\n      if (s + U < SPW) {\n#pragma unroll\n        for (int q = 0; q < NP; ++q) buf[u][q] = ldw<LDM>(p + (size_t)(s + U) * (NP * 32) + q * 32);\n        if constexpr (MODE == 0 || MODE == 3) {\n          xb[u][0] = __ldg(xp + (s + U) * 8);\n          xb[u][1] = __ldg(xp + (s + U) * 8 + 1);\n        }\n      }\n    }\n  }\n  if constexpr (MODE == 1 || MODE == 2) {\n    if (xo == 0x9e3779b9u) sink[0] = xo;\n    return;\n  } else {\n    const float r0 = acc[0][0] + acc[1][0];\n    const float r1 = acc[0][2] + acc[1][2];\n    if (t == 0) {\n      red[w][g] = r0;\n      red[w][g + 8] = r1;\n    }\n    __syncthreads();\n    if (threadIdx.x < 16) {\n      float s = 0.f;\n#pragma unroll\n      for (int i = 0; i < KS; ++i) s += red[i][threadIdx.x];\n      rs[threadIdx.x] = s;\n    }\n    if constexpr (MODE == 0 && MAXP > 0) {\n      __syncthreads();\n      pch.apply(rs, vdec);\n    }\n    __syncthreads();\n    if (threadIdx.x < 16) y[(size_t)rt * 16 + threadIdx.x] = __float2bfloat16(rs[threadIdx.x] * oscale);\n  }\n}\n\n// m = 2..MT tokens: B columns are tokens (NT = MT/8 n8 tiles); lane (g,t) loads\n// x for token 8q+g. Same W stream / decode as gemv_k; x is re-read per CTA.\ntemplate <bool G12, int KS, int SPW, int U, int MT>\n__global__ void __launch_bounds__(KS * 32, KS >= 16 ? 2 : 1)\ngemm_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh,\n       __nv_bfloat16* __restrict__ y, const int2* __restrict__ pt, float vdec, float oscale,\n       int nc, int m, int n, uint32_t km, uint32_t kc) {\n  constexpr int NP = G12 ? 3 : 4;\n  constexpr int NT = MT / 8;\n  constexpr int MAXP = G12 ? 32 : 0;\n  static_assert(SPW % U == 0, "SPW % U");\n  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;\n  const int g = lane >> 2, t = lane & 3;\n  const int rt = blockIdx.x;\n  const int c0 = w * SPW;\n  const int K = nc * 64;\n  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;\n  const uint4* xp[NT];\n#pragma unroll\n  for (int q = 0; q < NT; ++q) {\n    const int tok = min(8 * q + g, m - 1);\n    xp[q] = reinterpret_cast<const uint4*>(xh + (size_t)tok * K) + (size_t)c0 * 8 + 2 * t;\n  }\n  __shared__ float red[KS][MT][16];\n  __shared__ float rs[MT * 16];\n  uint4 buf[U][NP];\n  uint4 xb[U][NT][2];\n#pragma unroll\n  for (int u = 0; u < U; ++u) {\n#pragma unroll\n    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)u * (NP * 32) + q * 32);\n#pragma unroll\n    for (int q = 0; q < NT; ++q) {\n      xb[u][q][0] = __ldg(xp[q] + u * 8);\n      xb[u][q][1] = __ldg(xp[q] + u * 8 + 1);\n    }\n  }\n  Patch<(MAXP > 0 ? MAXP : 1), MT, KS * 32> pch;\n  if constexpr (MAXP > 0) pch.fetch(pt, xh, rt, m, K);\n  float acc[NT][4];\n#pragma unroll\n  for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;\n#pragma unroll 1\n  for (int s0 = 0; s0 < SPW; s0 += U) {\n#pragma unroll\n    for (int u = 0; u < U; ++u) {\n      const int s = s0 + u;\n#pragma unroll\n      for (int j = 0; j < 4; ++j) {\n        uint32_t a0, a1, a2, a3;\n        if constexpr (G12) {\n          const uint32_t la = j < 2 ? (j == 0 ? buf[u][0].x : buf[u][0].z) : (j == 2 ? buf[u][1].x : buf[u][1].z);\n          const uint32_t lb = j < 2 ? (j == 0 ? buf[u][0].y : buf[u][0].w) : (j == 2 ? buf[u][1].y : buf[u][1].w);\n          const uint32_t xx = j == 0 ? buf[u][2].x : j == 1 ? buf[u][2].y : j == 2 ? buf[u][2].z : buf[u][2].w;\n          g12_dec(la, lb, xx, km, kc, a0, a1, a2, a3);\n        } else {\n          a0 = buf[u][j].x; a1 = buf[u][j].y; a2 = buf[u][j].z; a3 = buf[u][j].w;\n        }\n#pragma unroll\n        for (int q = 0; q < NT; ++q) {\n          const uint4 xv = xb[u][q][j >> 1];\n          mma16816(acc[q], a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);\n        }\n      }\n      if (s + U < SPW) {\n#pragma unroll\n        for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)(s + U) * (NP * 32) + q * 32);\n#pragma unroll\n        for (int q = 0; q < NT; ++q) {\n          xb[u][q][0] = __ldg(xp[q] + (s + U) * 8);\n          xb[u][q][1] = __ldg(xp[q] + (s + U) * 8 + 1);\n        }\n      }\n    }\n  }\n#pragma unroll\n  for (int q = 0; q < NT; ++q) {\n    red[w][8 * q + 2 * t][g] = acc[q][0];\n    red[w][8 * q + 2 * t + 1][g] = acc[q][1];\n    red[w][8 * q + 2 * t][g + 8] = acc[q][2];\n    red[w][8 * q + 2 * t + 1][g + 8] = acc[q][3];\n  }\n  __syncthreads();\n  for (int i = threadIdx.x; i < MT * 16; i += KS * 32) {\n    float sum = 0.f;\n#pragma unroll\n    for (int ww = 0; ww < KS; ++ww) sum += red[ww][i >> 4][i & 15];\n    rs[i] = sum;\n  }\n  if constexpr (MAXP > 0) {\n    __syncthreads();\n    pch.apply(rs, vdec);\n  }\n  __syncthreads();\n  for (int i = threadIdx.x; i < m * 16; i += KS * 32)\n    y[(size_t)(i >> 4) * n + (size_t)rt * 16 + (i & 15)] = __float2bfloat16(rs[i] * oscale);\n}\n\n// Row-tile blocking for m 9..32: each warp streams RT 16-row tiles at the same k, so\n// every x B fragment it loads feeds RT tiles (x L2->SM traffic / RT). Patches as Patch.\ntemplate <int MAXP, int MT, int RT, int NTHR>\nstruct PatchR {\n  static constexpr int PP = (RT * MAXP * MT + NTHR - 1) / NTHR;\n  unsigned rl[PP], xr[PP];\n  int tok[PP];\n  float w[PP];\n  DEV void fetch(const int2* __restrict__ pt, const __nv_bfloat16* __restrict__ xh, int rt0, int m, int K) {\n#pragma unroll\n    for (int j = 0; j < PP; ++j) {\n      const int pid = threadIdx.x + j * NTHR;\n      const int r = pid / (MAXP * MT), rem = pid % (MAXP * MT);\n      const int e = rem / MT, tk = rem % MT;\n      rl[j] = 0xFFFFu; tok[j] = tk; w[j] = 0.f; xr[j] = 0u;\n      if (r < RT) {\n        const int2 en = __ldg(pt + (size_t)(rt0 + r) * MAXP + e);\n        const unsigned row = (unsigned)en.x >> 16;\n        if (row < 16u && tk < m) {\n          rl[j] = 16u * r + row;\n          w[j] = __int_as_float(en.y);\n          xr[j] = reinterpret_cast<const unsigned short*>(xh)[(size_t)tk * K + (en.x & 0xFFFF)];\n        }\n      }\n    }\n  }\n  DEV void apply(float* rs, float vdec) {  // rs[tok*(16*RT) + row]\n#pragma unroll\n    for (int j = 0; j < PP; ++j)\n      if (rl[j] < 16u * RT) {\n        const float xv = __int_as_float(xr[j] << 16);\n        atomicAdd(&rs[tok[j] * (16 * RT) + rl[j]], -vdec * xv);\n        atomicAdd(&rs[tok[j] * (16 * RT) + rl[j]], w[j] * xv);\n      }\n  }\n};\n\ntemplate <int KS, int SPW, int U, int MT, int RT>\n__global__ void __launch_bounds__(KS * 32)\ngemm2_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh,\n        __nv_bfloat16* __restrict__ y, const int2* __restrict__ pt, float vdec, float oscale,\n        int nc, int m, int n, uint32_t km, uint32_t kc) {\n  constexpr int NP = 3;\n  constexpr int NT = MT / 8;\n  constexpr int MAXP = 32;\n  static_assert(SPW % U == 0, "SPW % U");\n  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;\n  const int g = lane >> 2, t = lane & 3;\n  const int rt0 = blockIdx.x * RT;\n  const int c0 = w * SPW;\n  const int K = nc * 64;\n  const uint4* p[RT];\n#pragma unroll\n  for (int r = 0; r < RT; ++r) p[r] = wp + ((size_t)(rt0 + r) * nc + c0) * (NP * 32) + lane;\n  const uint4* xp[NT];\n#pragma unroll\n  for (int q = 0; q < NT; ++q) {\n    const int tok = min(8 * q + g, m - 1);\n    xp[q] = reinterpret_cast<const uint4*>(xh + (size_t)tok * K) + (size_t)c0 * 8 + 2 * t;\n  }\n  __shared__ float red[KS][MT][RT * 16];\n  __shared__ float rs[MT * RT * 16];\n  uint4 buf[U][RT][NP];\n  uint4 xb[U][NT][2];\n#pragma unroll\n  for (int u = 0; u < U; ++u) {\n#pragma unroll\n    for (int r = 0; r < RT; ++r)\n#pragma unroll\n      for (int q = 0; q < NP; ++q) buf[u][r][q] = ldw<0>(p[r] + (size_t)u * (NP * 32) + q * 32);\n#pragma unroll\n    for (int q = 0; q < NT; ++q) {\n      xb[u][q][0] = __ldg(xp[q] + u * 8);\n      xb[u][q][1] = __ldg(xp[q] + u * 8 + 1);\n    }\n  }\n  PatchR<MAXP, MT, RT, KS * 32> pch;\n  pch.fetch(pt, xh, rt0, m, K);\n  float acc[RT][NT][4];\n#pragma unroll\n  for (int r = 0; r < RT; ++r)\n#pragma unroll\n    for (int q = 0; q < NT; ++q) acc[r][q][0] = acc[r][q][1] = acc[r][q][2] = acc[r][q][3] = 0.f;\n#pragma unroll 1\n  for (int s0 = 0; s0 < SPW; s0 += U) {\n#pragma unroll\n    for (int u = 0; u < U; ++u) {\n      const int s = s0 + u;\n#pragma unroll\n      for (int r = 0; r < RT; ++r) {\n#pragma unroll\n        for (int j = 0; j < 4; ++j) {\n          const uint32_t la = j < 2 ? (j == 0 ? buf[u][r][0].x : buf[u][r][0].z) : (j == 2 ? buf[u][r][1].x : buf[u][r][1].z);\n          const uint32_t lb = j < 2 ? (j == 0 ? buf[u][r][0].y : buf[u][r][0].w) : (j == 2 ? buf[u][r][1].y : buf[u][r][1].w);\n          const uint32_t xx = j == 0 ? buf[u][r][2].x : j == 1 ? buf[u][r][2].y : j == 2 ? buf[u][r][2].z : buf[u][r][2].w;\n          uint32_t a0, a1, a2, a3;\n          g12_dec(la, lb, xx, km, kc, a0, a1, a2, a3);\n#pragma unroll\n          for (int q = 0; q < NT; ++q) {\n            const uint4 xv = xb[u][q][j >> 1];\n            mma16816(acc[r][q], a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);\n          }\n        }\n      }\n      if (s + U < SPW) {\n#pragma unroll\n        for (int r = 0; r < RT; ++r)\n#pragma unroll\n          for (int q = 0; q < NP; ++q) buf[u][r][q] = ldw<0>(p[r] + (size_t)(s + U) * (NP * 32) + q * 32);\n#pragma unroll\n        for (int q = 0; q < NT; ++q) {\n          xb[u][q][0] = __ldg(xp[q] + (s + U) * 8);\n          xb[u][q][1] = __ldg(xp[q] + (s + U) * 8 + 1);\n        }\n      }\n    }\n  }\n#pragma unroll\n  for (int r = 0; r < RT; ++r)\n#pragma unroll\n    for (int q = 0; q < NT; ++q) {\n      red[w][8 * q + 2 * t][16 * r + g] = acc[r][q][0];\n      red[w][8 * q + 2 * t + 1][16 * r + g] = acc[r][q][1];\n      red[w][8 * q + 2 * t][16 * r + g + 8] = acc[r][q][2];\n      red[w][8 * q + 2 * t + 1][16 * r + g + 8] = acc[r][q][3];\n    }\n  __syncthreads();\n  for (int i = threadIdx.x; i < MT * RT * 16; i += KS * 32) {\n    float sum = 0.f;\n#pragma unroll\n    for (int ww = 0; ww < KS; ++ww) sum += red[ww][i / (RT * 16)][i % (RT * 16)];\n    rs[i] = sum;\n  }\n  __syncthreads();\n  pch.apply(rs, vdec);\n  __syncthreads();\n  for (int i = threadIdx.x; i < m * RT * 16; i += KS * 32)\n    y[(size_t)(i / (RT * 16)) * n + (size_t)rt0 * 16 + (i % (RT * 16))] =\n        __float2bfloat16(rs[i] * oscale);\n}\n\n// 2-D split for m 9..32: CTA = (RB row tiles) x (K-slice of SPW k64 chunks); x[m, kslice]\n// staged ONCE per CTA in smem (16-B cp.async, rows padded by 16 B), each warp owns one\n// 16-row tile over the slice and reads its x fragments from smem (same lane mapping as\n// gemm_k). fp32 partials P[slice][tok][row]; escapes patched in-CTA from smem x;\n// reduce3_k sums the slices, scales by 2^-ks and converts to bf16.\ntemplate <int RB, int SPW, int U, int MT>\n__global__ void __launch_bounds__(RB * 32)\ngemm3_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh,\n        float* __restrict__ P, const int2* __restrict__ pt, float vdec, int nc, int m, int n,\n        uint32_t km, uint32_t kc) {\n  constexpr int NP = 3;\n  constexpr int NT = MT / 8;\n  constexpr int MAXP = 32;\n  constexpr int XS = SPW * 64 + 8;  // smem row stride (bf16), +16 B pad\n  static_assert(SPW % U == 0, "SPW % U");\n  static_assert(MAXP == 32, "one patch entry per lane");\n  extern __shared__ __align__(16) __nv_bfloat16 xs[];\n  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;\n  const int g = lane >> 2, t = lane & 3;\n  const int rt = blockIdx.x * RB + w;\n  const int sl = blockIdx.y;\n  const int c0 = sl * SPW;\n  const int K = nc * 64;\n  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;\n  uint4 buf[U][NP];\n#pragma unroll\n  for (int u = 0; u < U; ++u)\n#pragma unroll\n    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)u * (NP * 32) + q * 32);\n  // stage x slice\n  for (int i = threadIdx.x; i < MT * SPW * 8; i += RB * 32) {\n    const int tok = i / (SPW * 8), v = i - tok * (SPW * 8);\n    const int src = min(tok, m - 1);\n    const unsigned dst = (unsigned)__cvta_generic_to_shared(xs + tok * XS + 8 * v);\n    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst),\n                 "l"(xh + (size_t)src * K + c0 * 64 + 8 * v));\n  }\n  asm volatile("cp.async.commit_group;");\n  // this warp\'s escape entries inside the slice\n  const int2 en = __ldg(pt + (size_t)rt * MAXP + lane);\n  const unsigned prow = (unsigned)en.x >> 16;\n  const int pk = (en.x & 0xFFFF) - c0 * 64;\n  const bool pvalid = prow < 16u && pk >= 0 && pk < SPW * 64;\n  asm volatile("cp.async.wait_all;" ::: "memory");\n  __syncthreads();\n  float acc[NT][4];\n#pragma unroll\n  for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;\n#pragma unroll 1\n  for (int s0 = 0; s0 < SPW; s0 += U) {\n#pragma unroll\n    for (int u = 0; u < U; ++u) {\n      const int s = s0 + u;\n      uint4 xb[NT][2];\n#pragma unroll\n      for (int q = 0; q < NT; ++q) {\n        const uint4* xr = reinterpret_cast<const uint4*>(xs + (8 * q + g) * XS + s * 64 + 16 * t);\n        xb[q][0] = xr[0];\n        xb[q][1] = xr[1];\n      }\n#pragma unroll\n      for (int j = 0; j < 4; ++j) {\n        const uint32_t la = j < 2 ? (j == 0 ? buf[u][0].x : buf[u][0].z) : (j == 2 ? buf[u][1].x : buf[u][1].z);\n        const uint32_t lb = j < 2 ? (j == 0 ? buf[u][0].y : buf[u][0].w) : (j == 2 ? buf[u][1].y : buf[u][1].w);\n        const uint32_t xx = j == 0 ? buf[u][2].x : j == 1 ? buf[u][2].y : j == 2 ? buf[u][2].z : buf[u][2].w;\n        uint32_t a0, a1, a2, a3;\n        g12_dec(la, lb, xx, km, kc, a0, a1, a2, a3);\n#pragma unroll\n        for (int q = 0; q < NT; ++q) {\n          const uint4 xv = xb[q][j >> 1];\n          mma16816(acc[q], a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);\n        }\n      }\n      if (s + U < SPW) {\n#pragma unroll\n        for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)(s + U) * (NP * 32) + q * 32);\n      }\n    }\n  }\n  float* Ps = P + (size_t)sl * m * n + (size_t)rt * 16;\n#pragma unroll\n  for (int q = 0; q < NT; ++q) {\n    const int t0 = 8 * q + 2 * t;\n    if (t0 < m) {\n      Ps[(size_t)t0 * n + g] = acc[q][0];\n      Ps[(size_t)t0 * n + g + 8] = acc[q][2];\n    }\n    if (t0 + 1 < m) {\n      Ps[(size_t)(t0 + 1) * n + g] = acc[q][1];\n      Ps[(size_t)(t0 + 1) * n + g + 8] = acc[q][3];\n    }\n  }\n  __syncwarp();\n  if (pvalid) {\n    const float wv = __int_as_float(en.y);\n    for (int tok = 0; tok < m; ++tok) {\n      const float xv = __bfloat162float(xs[tok * XS + pk]);\n      atomicAdd(Ps + (size_t)tok * n + prow, -vdec * xv);\n      atomicAdd(Ps + (size_t)tok * n + prow, wv * xv);\n    }\n  }\n}\n\n// Large-m variant of gemm3_k (MT 64/128): the step\'s 4 A fragments are decoded once into\n// 16 registers, then the n8 token tiles are swept with x fragments loaded just in time\n// from smem (8 regs live instead of 2*NT*4).\ntemplate <int RB, int SPW, int U, int MT>\n__global__ void __launch_bounds__(RB * 32)\ngemm4_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh,\n        float* __restrict__ P, const int2* __restrict__ pt, float vdec, int nc, int m, int n,\n        uint32_t km, uint32_t kc) {\n  constexpr int NP = 3;\n  constexpr int NT = MT / 8;\n  constexpr int MAXP = 32;\n  constexpr int XS = SPW * 64 + 8;\n  static_assert(SPW % U == 0, "SPW % U");\n  static_assert(MAXP == 32, "one patch entry per lane");\n  extern __shared__ __align__(16) __nv_bfloat16 xs[];\n  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;\n  const int g = lane >> 2, t = lane & 3;\n  const int rt = blockIdx.x * RB + w;\n  const int sl = blockIdx.y;\n  const int c0 = sl * SPW;\n  const int K = nc * 64;\n  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;\n  uint4 buf[U][NP];\n#pragma unroll\n  for (int u = 0; u < U; ++u)\n#pragma unroll\n    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)u * (NP * 32) + q * 32);\n  for (int i = threadIdx.x; i < MT * SPW * 8; i += RB * 32) {\n    const int tok = i / (SPW * 8), v = i - tok * (SPW * 8);\n    const int src = min(tok, m - 1);\n    const unsigned dst = (unsigned)__cvta_generic_to_shared(xs + tok * XS + 8 * v);\n    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst),\n                 "l"(xh + (size_t)src * K + c0 * 64 + 8 * v));\n  }\n  asm volatile("cp.async.commit_group;");\n  const int2 en = __ldg(pt + (size_t)rt * MAXP + lane);\n  const unsigned prow = (unsigned)en.x >> 16;\n  const int pk = (en.x & 0xFFFF) - c0 * 64;\n  const bool pvalid = prow < 16u && pk >= 0 && pk < SPW * 64;\n  asm volatile("cp.async.wait_all;" ::: "memory");\n  __syncthreads();\n  float acc[NT][4];\n#pragma unroll\n  for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;\n#pragma unroll 1\n  for (int s0 = 0; s0 < SPW; s0 += U) {\n#pragma unroll\n    for (int u = 0; u < U; ++u) {\n      const int s = s0 + u;\n      uint32_t a[4][4];\n      g12_dec(buf[u][0].x, buf[u][0].y, buf[u][2].x, km, kc, a[0][0], a[0][1], a[0][2], a[0][3]);\n      g12_dec(buf[u][0].z, buf[u][0].w, buf[u][2].y, km, kc, a[1][0], a[1][1], a[1][2], a[1][3]);\n      g12_dec(buf[u][1].x, buf[u][1].y, buf[u][2].z, km, kc, a[2][0], a[2][1], a[2][2], a[2][3]);\n      g12_dec(buf[u][1].z, buf[u][1].w, buf[u][2].w, km, kc, a[3][0], a[3][1], a[3][2], a[3][3]);\n      if (s + U < SPW) {\n#pragma unroll\n        for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)(s + U) * (NP * 32) + q * 32);\n      }\n#pragma unroll\n      for (int q = 0; q < NT; ++q) {\n        const uint4* xr = reinterpret_cast<const uint4*>(xs + (8 * q + g) * XS + s * 64 + 16 * t);\n        const uint4 x0 = xr[0], x1 = xr[1];\n        mma16816(acc[q], a[0][0], a[0][1], a[0][2], a[0][3], x0.x, x0.y);\n        mma16816(acc[q], a[1][0], a[1][1], a[1][2], a[1][3], x0.z, x0.w);\n        mma16816(acc[q], a[2][0], a[2][1], a[2][2], a[2][3], x1.x, x1.y);\n        mma16816(acc[q], a[3][0], a[3][1], a[3][2], a[3][3], x1.z, x1.w);\n      }\n    }\n  }\n  float* Ps = P + (size_t)sl * m * n + (size_t)rt * 16;\n#pragma unroll\n  for (int q = 0; q < NT; ++q) {\n    const int t0 = 8 * q + 2 * t;\n    if (t0 < m) {\n      Ps[(size_t)t0 * n + g] = acc[q][0];\n      Ps[(size_t)t0 * n + g + 8] = acc[q][2];\n    }\n    if (t0 + 1 < m) {\n      Ps[(size_t)(t0 + 1) * n + g] = acc[q][1];\n      Ps[(size_t)(t0 + 1) * n + g + 8] = acc[q][3];\n    }\n  }\n  __syncwarp();\n  if (pvalid) {\n    const float wv = __int_as_float(en.y);\n    for (int tok = 0; tok < m; ++tok) {\n      const float xv = __bfloat162float(xs[tok * XS + pk]);\n      atomicAdd(Ps + (size_t)tok * n + prow, -vdec * xv);\n      atomicAdd(Ps + (size_t)tok * n + prow, wv * xv);\n    }\n  }\n}\n\n// 2-D split with an in-cluster reduction: the S K-slice CTAs of one row block form a\n// thread-block cluster (1, S, 1). Each CTA keeps its fp32 partial tile [MT][RB*16] in\n// its own smem (escapes patched there), then CTA rank r sums its 1/S share of the tile\n// across the cluster through distributed shared memory and writes bf16. One launch,\n// no global partials.\ntemplate <int RB, int SPW, int U, int MT, int S>\n__global__ void __launch_bounds__(RB * 32)\ngemm5_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh,\n        __nv_bfloat16* __restrict__ y, const int2* __restrict__ pt, float vdec, float oscale,\n        int nc, int m, int n, uint32_t km, uint32_t kc) {\n  namespace cg = cooperative_groups;\n  constexpr int NP = 3;\n  constexpr int NT = MT / 8;\n  constexpr int MAXP = 32;\n  constexpr int XS = SPW * 64 + 8;\n  constexpr int ROWS = RB * 16;\n  static_assert(SPW % U == 0, "SPW % U");\n  static_assert(MAXP == 32, "one patch entry per lane");\n  extern __shared__ __align__(16) unsigned char smem_raw[];\n  float* tile = reinterpret_cast<float*>(smem_raw);                       // [MT][ROWS]\n  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw + MT * ROWS * 4);  // [MT][XS]\n  cg::cluster_group cluster = cg::this_cluster();\n  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;\n  const int g = lane >> 2, t = lane & 3;\n  const int rt = blockIdx.x * RB + w;\n  const int sl = blockIdx.y;\n  const int c0 = sl * SPW;\n  const int K = nc * 64;\n  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;\n  uint4 buf[U][NP];\n#pragma unroll\n  for (int u = 0; u < U; ++u)\n#pragma unroll\n    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)u * (NP * 32) + q * 32);\n  for (int i = threadIdx.x; i < MT * SPW * 8; i += RB * 32) {\n    const int tok = i / (SPW * 8), v = i - tok * (SPW * 8);\n    const int src = min(tok, m - 1);\n    const unsigned dst = (unsigned)__cvta_generic_to_shared(xs + tok * XS + 8 * v);\n    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst),\n                 "l"(xh + (size_t)src * K + c0 * 64 + 8 * v));\n  }\n  asm volatile("cp.async.commit_group;");\n  const int2 en = __ldg(pt + (size_t)rt * MAXP + lane);\n  const unsigned prow = (unsigned)en.x >> 16;\n  const int pk = (en.x & 0xFFFF) - c0 * 64;\n  const bool pvalid = prow < 16u && pk >= 0 && pk < SPW * 64;\n  asm volatile("cp.async.wait_all;" ::: "memory");\n  __syncthreads();\n  float acc[NT][4];\n#pragma unroll\n  for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;\n#pragma unroll 1\n  for (int s0 = 0; s0 < SPW; s0 += U) {\n#pragma unroll\n    for (int u = 0; u < U; ++u) {\n      const int s = s0 + u;\n      uint32_t a[4][4];\n      g12_dec(buf[u][0].x, buf[u][0].y, buf[u][2].x, km, kc, a[0][0], a[0][1], a[0][2], a[0][3]);\n      g12_dec(buf[u][0].z, buf[u][0].w, buf[u][2].y, km, kc, a[1][0], a[1][1], a[1][2], a[1][3]);\n      g12_dec(buf[u][1].x, buf[u][1].y, buf[u][2].z, km, kc, a[2][0], a[2][1], a[2][2], a[2][3]);\n      g12_dec(buf[u][1].z, buf[u][1].w, buf[u][2].w, km, kc, a[3][0], a[3][1], a[3][2], a[3][3]);\n      if (s + U < SPW) {\n#pragma unroll\n        for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)(s + U) * (NP * 32) + q * 32);\n      }\n#pragma unroll\n      for (int q = 0; q < NT; ++q) {\n        const uint4* xr = reinterpret_cast<const uint4*>(xs + (8 * q + g) * XS + s * 64 + 16 * t);\n        const uint4 x0 = xr[0], x1 = xr[1];\n        mma16816(acc[q], a[0][0], a[0][1], a[0][2], a[0][3], x0.x, x0.y);\n        mma16816(acc[q], a[1][0], a[1][1], a[1][2], a[1][3], x0.z, x0.w);\n        mma16816(acc[q], a[2][0], a[2][1], a[2][2], a[2][3], x1.x, x1.y);\n        mma16816(acc[q], a[3][0], a[3][1], a[3][2], a[3][3], x1.z, x1.w);\n      }\n    }\n  }\n#pragma unroll\n  for (int q = 0; q < NT; ++q) {\n    const int t0 = 8 * q + 2 * t;\n    tile[t0 * ROWS + 16 * w + g] = acc[q][0];\n    tile[(t0 + 1) * ROWS + 16 * w + g] = acc[q][1];\n    tile[t0 * ROWS + 16 * w + g + 8] = acc[q][2];\n    tile[(t0 + 1) * ROWS + 16 * w + g + 8] = acc[q][3];\n  }\n  __syncwarp();\n  if (pvalid) {\n    const float wv = __int_as_float(en.y);\n    for (int tok = 0; tok < m; ++tok) {\n      const float xv = __bfloat162float(xs[tok * XS + pk]);\n      atomicAdd(&tile[tok * ROWS + 16 * w + prow], -vdec * xv);\n      atomicAdd(&tile[tok * ROWS + 16 * w + prow], wv * xv);\n    }\n  }\n  cluster.sync();\n  // rank r reduces float4 groups [r*E4/S, (r+1)*E4/S) of the m x ROWS tile\n  const int r = (int)cluster.block_rank();\n  const int E4 = m * (ROWS / 4);\n  const int per = (E4 + S - 1) / S;\n  const int e_beg = r * per, e_end = min(E4, e_beg + per);\n  for (int e = e_beg + (int)threadIdx.x; e < e_end; e += RB * 32) {\n    const int tok = e / (ROWS / 4), r4 = e - tok * (ROWS / 4);\n    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int q = 0; q < S; ++q) {\n      const float4* rp = reinterpret_cast<const float4*>(cluster.map_shared_rank(tile, q)) +\n                         tok * (ROWS / 4) + r4;\n      const float4 v = *rp;\n      sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;\n    }\n    __nv_bfloat162* yo = reinterpret_cast<__nv_bfloat162*>(y + (size_t)tok * n + (size_t)blockIdx.x * ROWS + 4 * r4);\n    yo[0] = __floats2bfloat162_rn(sum.x * oscale, sum.y * oscale);\n    yo[1] = __floats2bfloat162_rn(sum.z * oscale, sum.w * oscale);\n  }\n  cluster.sync();\n}\n\ntemplate <int S>\n__global__ void reduce3_k(const float4* __restrict__ P, __nv_bfloat162* __restrict__ out,\n                          long total4, float oscale) {\n  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;\n  if (i >= total4) return;\n  float4 v[S];\n#pragma unroll\n  for (int s = 0; s < S; ++s) v[s] = __ldcg(P + (long)s * total4 + i);\n  float4 a = v[0];\n#pragma unroll\n  for (int s = 1; s < S; ++s) { a.x += v[s].x; a.y += v[s].y; a.z += v[s].z; a.w += v[s].w; }\n  out[2 * i] = __floats2bfloat162_rn(a.x * oscale, a.y * oscale);\n  out[2 * i + 1] = __floats2bfloat162_rn(a.z * oscale, a.w * oscale);\n}\n\n// gemm3_k + fused reduction: every CTA writes its fp32 partial tile (and patches it),\n// then the LAST CTA of the row block to finish (ticket counter, self-resetting) sums the\n// S partials through L2 in slice order and writes bf16. One launch.\ntemplate <int RB, int SPW, int U, int MT, int S>\n__global__ void __launch_bounds__(RB * 32)\ngemm6_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh,\n        float* __restrict__ P, __nv_bfloat16* __restrict__ y, unsigned* __restrict__ tick,\n        const int2* __restrict__ pt, float vdec, float oscale, int nc, int m, int n,\n        uint32_t km, uint32_t kc) {\n  constexpr int NP = 3;\n  constexpr int NT = MT / 8;\n  constexpr int MAXP = 32;\n  constexpr int XS = SPW * 64 + 8;\n  constexpr int ROWS = RB * 16;\n  static_assert(SPW % U == 0, "SPW % U");\n  static_assert(MAXP == 32, "one patch entry per lane");\n  extern __shared__ __align__(16) __nv_bfloat16 xs[];\n  __shared__ int s_last;\n  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;\n  const int g = lane >> 2, t = lane & 3;\n  const int rb = blockIdx.x;\n  const int rt = rb * RB + w;\n  const int sl = blockIdx.y;\n  const int c0 = sl * SPW;\n  const int K = nc * 64;\n  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;\n  uint4 buf[U][NP];\n#pragma unroll\n  for (int u = 0; u < U; ++u)\n#pragma unroll\n    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)u * (NP * 32) + q * 32);\n  for (int i = threadIdx.x; i < MT * SPW * 8; i += RB * 32) {\n    const int tok = i / (SPW * 8), v = i - tok * (SPW * 8);\n    const int src = min(tok, m - 1);\n    const unsigned dst = (unsigned)__cvta_generic_to_shared(xs + tok * XS + 8 * v);\n    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst),\n                 "l"(xh + (size_t)src * K + c0 * 64 + 8 * v));\n  }\n  asm volatile("cp.async.commit_group;");\n  const int2 en = __ldg(pt + (size_t)rt * MAXP + lane);\n  const unsigned prow = (unsigned)en.x >> 16;\n  const int pk = (en.x & 0xFFFF) - c0 * 64;\n  const bool pvalid = prow < 16u && pk >= 0 && pk < SPW * 64;\n  asm volatile("cp.async.wait_all;" ::: "memory");\n  __syncthreads();\n  float acc[NT][4];\n#pragma unroll\n  for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;\n#pragma unroll 1\n  for (int s0 = 0; s0 < SPW; s0 += U) {\n#pragma unroll\n    for (int u = 0; u < U; ++u) {\n      const int s = s0 + u;\n      uint4 xb[NT][2];\n#pragma unroll\n      for (int q = 0; q < NT; ++q) {\n        const uint4* xr = reinterpret_cast<const uint4*>(xs + (8 * q + g) * XS + s * 64 + 16 * t);\n        xb[q][0] = xr[0];\n        xb[q][1] = xr[1];\n      }\n#pragma unroll\n      for (int j = 0; j < 4; ++j) {\n        const uint32_t la = j < 2 ? (j == 0 ? buf[u][0].x : buf[u][0].z) : (j == 2 ? buf[u][1].x : buf[u][1].z);\n        const uint32_t lb = j < 2 ? (j == 0 ? buf[u][0].y : buf[u][0].w) : (j == 2 ? buf[u][1].y : buf[u][1].w);\n        const uint32_t xx = j == 0 ? buf[u][2].x : j == 1 ? buf[u][2].y : j == 2 ? buf[u][2].z : buf[u][2].w;\n        uint32_t a0, a1, a2, a3;\n        g12_dec(la, lb, xx, km, kc, a0, a1, a2, a3);\n#pragma unroll\n        for (int q = 0; q < NT; ++q) {\n          const uint4 xv = xb[q][j >> 1];\n          mma16816(acc[q], a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);\n        }\n      }\n      if (s + U < SPW) {\n#pragma unroll\n        for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)(s + U) * (NP * 32) + q * 32);\n      }\n    }\n  }\n  float* Ps = P + (size_t)sl * m * n + (size_t)rt * 16;\n#pragma unroll\n  for (int q = 0; q < NT; ++q) {\n    const int t0 = 8 * q + 2 * t;\n    if (t0 < m) {\n      Ps[(size_t)t0 * n + g] = acc[q][0];\n      Ps[(size_t)t0 * n + g + 8] = acc[q][2];\n    }\n    if (t0 + 1 < m) {\n      Ps[(size_t)(t0 + 1) * n + g] = acc[q][1];\n      Ps[(size_t)(t0 + 1) * n + g + 8] = acc[q][3];\n    }\n  }\n  __syncwarp();\n  if (pvalid) {\n    const float wv = __int_as_float(en.y);\n    for (int tok = 0; tok < m; ++tok) {\n      const float xv = __bfloat162float(xs[tok * XS + pk]);\n      atomicAdd(Ps + (size_t)tok * n + prow, -vdec * xv);\n      atomicAdd(Ps + (size_t)tok * n + prow, wv * xv);\n    }\n  }\n  __threadfence();\n  __syncthreads();\n  if (threadIdx.x == 0) s_last = (atomicAdd(tick + rb, 1u) == (unsigned)(S - 1));\n  __syncthreads();\n  if (!s_last) return;\n  __threadfence();\n  const float4* P4 = reinterpret_cast<const float4*>(P);\n  const long sstride4 = (long)m * n / 4;\n  for (int e = threadIdx.x; e < m * (ROWS / 4); e += RB * 32) {\n    const int tok = e / (ROWS / 4), r4 = e - tok * (ROWS / 4);\n    const long base4 = ((long)tok * n + (long)rb * ROWS) / 4 + r4;\n    float4 v[S];\n#pragma unroll\n    for (int q = 0; q < S; ++q) v[q] = __ldcg(P4 + q * sstride4 + base4);\n    float4 a = v[0];\n#pragma unroll\n    for (int q = 1; q < S; ++q) { a.x += v[q].x; a.y += v[q].y; a.z += v[q].z; a.w += v[q].w; }\n    __nv_bfloat162* yo = reinterpret_cast<__nv_bfloat162*>(y + (size_t)tok * n + (size_t)rb * ROWS + 4 * r4);\n    yo[0] = __floats2bfloat162_rn(a.x * oscale, a.y * oscale);\n    yo[1] = __floats2bfloat162_rn(a.z * oscale, a.w * oscale);\n  }\n  if (threadIdx.x == 0) tick[rb] = 0u;\n}\n\n// decode-only (losslessness proof through the real instruction sequence):\n// writes scaled bf16 bits at natural [N,K] positions.\n__global__ void g12_decode_k(const uint4* __restrict__ wp, uint16_t* __restrict__ out, int N, int K,\n                             uint32_t km, uint32_t kc) {\n  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;\n  const int NC = K / 64;\n  if (idx >= (long)(N / 16) * NC * 32) return;\n  const int lane = idx & 31;\n  const long rc = idx >> 5;\n  const int c = rc % NC, rt = rc / NC;\n  const uint4* p = wp + rc * 96 + lane;\n  const uint4 a = p[0], b = p[32], xx = p[64];\n  const uint32_t L[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};\n  const uint32_t X[4] = {xx.x, xx.y, xx.z, xx.w};\n  const int g = lane >> 2, t = lane & 3;\n  const long r0 = (long)(16 * rt + g) * K, r1 = r0 + 8L * K;\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    uint32_t a0, a1, a2, a3;\n    g12_dec(L[2 * j], L[2 * j + 1], X[j], km, kc, a0, a1, a2, a3);\n    const int kk = 64 * c + 16 * t + 4 * j;\n    out[r0 + kk] = a0 & 0xFFFF; out[r0 + kk + 1] = a0 >> 16;\n    out[r1 + kk] = a1 & 0xFFFF; out[r1 + kk + 1] = a1 >> 16;\n    out[r0 + kk + 2] = a2 & 0xFFFF; out[r0 + kk + 3] = a2 >> 16;\n    out[r1 + kk + 2] = a3 & 0xFFFF; out[r1 + kk + 3] = a3 >> 16;\n  }\n}\n\n// v5\'s judge-verified m=1 rows GEMV (gemv_ffma_k<1,1,2>, WPC 4): calibration reference.\n__device__ __forceinline__ float blo(unsigned u) { return __int_as_float(u << 16); }\n__device__ __forceinline__ float bhi(unsigned u) { return __int_as_float(u & 0xffff0000u); }\n__device__ __forceinline__ float dot8(uint4 w, uint4 x, float acc) {\n  acc = fmaf(blo(w.x), blo(x.x), acc); acc = fmaf(bhi(w.x), bhi(x.x), acc);\n  acc = fmaf(blo(w.y), blo(x.y), acc); acc = fmaf(bhi(w.y), bhi(x.y), acc);\n  acc = fmaf(blo(w.z), blo(x.z), acc); acc = fmaf(bhi(w.z), bhi(x.z), acc);\n  acc = fmaf(blo(w.w), blo(x.w), acc); acc = fmaf(bhi(w.w), bhi(x.w), acc);\n  return acc;\n}\n__global__ void v5rows_k(const uint4* __restrict__ W, const uint4* __restrict__ X,\n                         __nv_bfloat16* __restrict__ out, int N, int kvec) {\n  constexpr int U = 2;\n  int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);\n  int lane = threadIdx.x & 31;\n  if (wid >= N) return;\n  const uint4* wp = W + (size_t)wid * kvec;\n  float acc[2] = {0.f, 0.f};\n  for (int kv = lane; kv < kvec; kv += 32 * U) {\n    uint4 wv[U], xf[U];\n#pragma unroll\n    for (int u = 0; u < U; u++) wv[u] = __ldcs(wp + kv + 32 * u);\n#pragma unroll\n    for (int u = 0; u < U; u++) xf[u] = __ldg(X + kv + 32 * u);\n#pragma unroll\n    for (int u = 0; u < U; u++) acc[u & 1] = dot8(wv[u], xf[u], acc[u & 1]);\n  }\n  float v = acc[0] + acc[1];\n#pragma unroll\n  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n  if (lane == 0) out[wid] = __float2bfloat16(v);\n}\n\n// flat pure-read probe (correct uint4 count, unlike bw_test.py:62)\n__global__ void flat_k(const uint4* __restrict__ p, long nvec, unsigned* sink) {\n  long T = (long)gridDim.x * blockDim.x;\n  unsigned s = 0;\n  for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += T) {\n    uint4 v = ldw<0>(p + i);\n    s ^= v.x ^ v.y ^ v.z ^ v.w;\n  }\n  if (s == 0x9e3779b9u) *sink = s;\n}\n\ntemplate <bool G12, int KS, int SPW, int U, int LDM, int MODE>\nstatic void launch_t(const at::Tensor& wp, const at::Tensor& x, at::Tensor& y, const at::Tensor& pt,\n                     double vdec, double oscale, int n, int k, at::Tensor& sink) {\n  auto st = at::cuda::getCurrentCUDAStream();\n  constexpr int MP = (G12 && MODE == 0) ? 32 : 0;\n  gemv_k<G12, KS, SPW, U, LDM, MODE, MP><<<n / 16, KS * 32, 0, st>>>(\n      reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const uint4*>(x.data_ptr()),\n      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),\n      reinterpret_cast<const int2*>(pt.data_ptr()), (float)vdec, (float)oscale, k / 64,\n      reinterpret_cast<unsigned*>(sink.data_ptr()), 0x87878787u, 0x38383838u);\n}\n\nvoid gemv_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,\n                 int64_t n, int64_t k, int64_t g12, int64_t ks, int64_t u, int64_t ldm, int64_t mode,\n                 at::Tensor sink) {\n  const int nc = (int)(k / 64);\n#define C(G, KS_, SPW_, U_, L_, M_)                                                            \\\n  if (g12 == G && ks == KS_ && nc == KS_ * SPW_ && u == U_ && ldm == L_ && mode == M_) {      \\\n    launch_t<G, KS_, SPW_, U_, L_, M_>(wp, x, y, pt, vdec, oscale, (int)n, (int)k, sink);      \\\n    return;                                                                                   \\\n  }\n  C(1,8,16,4,0,0) C(1,16,1,1,0,0) C(1,16,4,4,0,0)\n#undef C\n  TORCH_CHECK(false, "no instantiation for g12=", g12, " ks=", ks, " nc=", nc, " u=", u,\n              " ldm=", ldm, " mode=", mode);\n}\n\nvoid gemm_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,\n                 int64_t m, int64_t n, int64_t k, int64_t g12, int64_t ks, int64_t u, int64_t mt) {\n  const int nc = (int)(k / 64);\n  auto st = at::cuda::getCurrentCUDAStream();\n#define D(G, KS_, SPW_, U_, MT_)                                                                \\\n  if (g12 == G && ks == KS_ && nc == KS_ * SPW_ && u == U_ && mt == MT_) {                     \\\n    gemm_k<G, KS_, SPW_, U_, MT_><<<(unsigned)(n / 16), KS_ * 32, 0, st>>>(                     \\\n        reinterpret_cast<const uint4*>(wp.data_ptr()),                                          \\\n        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),                                   \\\n        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()), \\\n        (float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u);              \\\n    return;                                                                                     \\\n  }\n  D(1,8,2,2,8) D(1,8,16,2,16) D(1,16,4,2,8) D(1,16,8,2,8)\n#undef D\n  TORCH_CHECK(false, "no gemm instantiation g12=", g12, " ks=", ks, " nc=", nc, " u=", u, " mt=", mt);\n}\n\nvoid gemm2_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,\n                  int64_t m, int64_t n, int64_t k, int64_t ks, int64_t u, int64_t mt, int64_t rt) {\n  const int nc = (int)(k / 64);\n  auto st = at::cuda::getCurrentCUDAStream();\n#define E(KS_, SPW_, U_, MT_, RT_)                                                              \\\n  if (ks == KS_ && nc == KS_ * SPW_ && u == U_ && mt == MT_ && rt == RT_) {                     \\\n    gemm2_k<KS_, SPW_, U_, MT_, RT_><<<(unsigned)(n / (16 * RT_)), KS_ * 32, 0, st>>>(          \\\n        reinterpret_cast<const uint4*>(wp.data_ptr()),                                          \\\n        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),                                   \\\n        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()), \\\n        (float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u);              \\\n    return;                                                                                     \\\n  }\n  \n#undef E\n  TORCH_CHECK(false, "no gemm2 instantiation ks=", ks, " nc=", nc, " u=", u, " mt=", mt, " rt=", rt);\n}\n\nvoid gemm3_launch(at::Tensor wp, at::Tensor x, at::Tensor P, at::Tensor y, at::Tensor pt, double vdec,\n                  double oscale, int64_t m, int64_t n, int64_t k, int64_t rb, int64_t spw, int64_t u,\n                  int64_t mt) {\n  const int nc = (int)(k / 64);\n  const int S = nc / (int)spw;\n  auto st = at::cuda::getCurrentCUDAStream();\n  bool done = false;\n#define F(RB_, SPW_, U_, MT_)                                                                   \\\n  if (!done && rb == RB_ && spw == SPW_ && u == U_ && mt == MT_) {                              \\\n    const int sh = MT_ * (SPW_ * 64 + 8) * 2;                                                   \\\n    cudaFuncSetAttribute(gemm3_k<RB_, SPW_, U_, MT_>, cudaFuncAttributeMaxDynamicSharedMemorySize, sh); \\\n    gemm3_k<RB_, SPW_, U_, MT_><<<dim3((unsigned)(n / (16 * RB_)), (unsigned)S), RB_ * 32, sh, st>>>( \\\n        reinterpret_cast<const uint4*>(wp.data_ptr()),                                          \\\n        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), P.data_ptr<float>(),              \\\n        reinterpret_cast<const int2*>(pt.data_ptr()), (float)vdec, nc, (int)m, (int)n,          \\\n        0x87878787u, 0x38383838u);                                                              \\\n    done = true;                                                                                \\\n  }\n  F(8,8,2,16) F(8,8,2,32) F(16,8,2,16) F(16,16,2,32)\n#undef F\n#define G4(RB_, SPW_, U_, MT_)                                                                  \\\n  if (!done && rb == RB_ && spw == SPW_ && u == U_ && mt == MT_) {                              \\\n    const int sh = MT_ * (SPW_ * 64 + 8) * 2;                                                   \\\n    cudaFuncSetAttribute(gemm4_k<RB_, SPW_, U_, MT_>, cudaFuncAttributeMaxDynamicSharedMemorySize, sh); \\\n    gemm4_k<RB_, SPW_, U_, MT_><<<dim3((unsigned)(n / (16 * RB_)), (unsigned)S), RB_ * 32, sh, st>>>( \\\n        reinterpret_cast<const uint4*>(wp.data_ptr()),                                          \\\n        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), P.data_ptr<float>(),              \\\n        reinterpret_cast<const int2*>(pt.data_ptr()), (float)vdec, nc, (int)m, (int)n,          \\\n        0x87878787u, 0x38383838u);                                                              \\\n    done = true;                                                                                \\\n  }\n  \n#undef G4\n  TORCH_CHECK(done, "no gemm3 instantiation rb=", rb, " spw=", spw, " u=", u, " mt=", mt);\n  const long total4 = m * n / 4;\n  const unsigned rgrid = (unsigned)((total4 + 255) / 256);\n  const float4* P4 = reinterpret_cast<const float4*>(P.data_ptr<float>());\n  __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(y.data_ptr());\n  switch (S) {\n    case 2: reduce3_k<2><<<rgrid, 256, 0, st>>>(P4, y2, total4, (float)oscale); break;\n    case 4: reduce3_k<4><<<rgrid, 256, 0, st>>>(P4, y2, total4, (float)oscale); break;\n    case 8: reduce3_k<8><<<rgrid, 256, 0, st>>>(P4, y2, total4, (float)oscale); break;\n    case 16: reduce3_k<16><<<rgrid, 256, 0, st>>>(P4, y2, total4, (float)oscale); break;\n    case 32: reduce3_k<32><<<rgrid, 256, 0, st>>>(P4, y2, total4, (float)oscale); break;\n    default: TORCH_CHECK(false, "reduce S");\n  }\n}\n\nvoid gemm6_launch(at::Tensor wp, at::Tensor x, at::Tensor P, at::Tensor y, at::Tensor tick, at::Tensor pt,\n                  double vdec, double oscale, int64_t m, int64_t n, int64_t k, int64_t rb, int64_t spw,\n                  int64_t u, int64_t mt) {\n  const int nc = (int)(k / 64);\n  const int S = nc / (int)spw;\n  auto st = at::cuda::getCurrentCUDAStream();\n  bool done = false;\n#define J(RB_, SPW_, U_, MT_, S_)                                                               \\\n  if (!done && rb == RB_ && spw == SPW_ && u == U_ && mt == MT_ && S == S_) {                   \\\n    const int sh = MT_ * (SPW_ * 64 + 8) * 2;                                                   \\\n    cudaFuncSetAttribute(gemm6_k<RB_, SPW_, U_, MT_, S_>, cudaFuncAttributeMaxDynamicSharedMemorySize, sh); \\\n    gemm6_k<RB_, SPW_, U_, MT_, S_><<<dim3((unsigned)(n / (16 * RB_)), (unsigned)S_), RB_ * 32, sh, st>>>( \\\n        reinterpret_cast<const uint4*>(wp.data_ptr()),                                          \\\n        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), P.data_ptr<float>(),              \\\n        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<unsigned*>(tick.data_ptr()), \\\n        reinterpret_cast<const int2*>(pt.data_ptr()), (float)vdec, (float)oscale, nc, (int)m,   \\\n        (int)n, 0x87878787u, 0x38383838u);                                                      \\\n    done = true;                                                                                \\\n  }\n  \n#undef J\n  TORCH_CHECK(done, "no gemm6 instantiation rb=", rb, " spw=", spw, " u=", u, " mt=", mt, " S=", S);\n}\n\nvoid gemm5_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,\n                  int64_t m, int64_t n, int64_t k, int64_t rb, int64_t spw, int64_t u, int64_t mt) {\n  const int nc = (int)(k / 64);\n  const int S = nc / (int)spw;\n  auto st = at::cuda::getCurrentCUDAStream();\n  bool done = false;\n#define H(RB_, SPW_, U_, MT_, S_)                                                               \\\n  if (!done && rb == RB_ && spw == SPW_ && u == U_ && mt == MT_ && S == S_) {                   \\\n    auto kfn = gemm5_k<RB_, SPW_, U_, MT_, S_>;                                                 \\\n    const int sh = MT_ * RB_ * 16 * 4 + MT_ * (SPW_ * 64 + 8) * 2;                              \\\n    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, sh);                 \\\n    if (S_ > 8) cudaFuncSetAttribute(kfn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);   \\\n    cudaLaunchConfig_t cfg = {};                                                                \\\n    cfg.gridDim = dim3((unsigned)(n / (16 * RB_)), (unsigned)S_, 1);                            \\\n    cfg.blockDim = dim3(RB_ * 32, 1, 1);                                                        \\\n    cfg.dynamicSmemBytes = sh;                                                                  \\\n    cfg.stream = st;                                                                            \\\n    cudaLaunchAttribute attr[1];                                                                \\\n    attr[0].id = cudaLaunchAttributeClusterDimension;                                           \\\n    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = S_; attr[0].val.clusterDim.z = 1;  \\\n    cfg.attrs = attr; cfg.numAttrs = 1;                                                         \\\n    cudaError_t err = cudaLaunchKernelEx(&cfg, kfn,                                             \\\n        reinterpret_cast<const uint4*>(wp.data_ptr()),                                          \\\n        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),                                   \\\n        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),                                         \\\n        reinterpret_cast<const int2*>(pt.data_ptr()), (float)vdec, (float)oscale, nc, (int)m,   \\\n        (int)n, 0x87878787u, 0x38383838u);                                                      \\\n    TORCH_CHECK(err == cudaSuccess, "gemm5 launch: ", cudaGetErrorString(err));                 \\\n    done = true;                                                                                \\\n  }\n  \n#undef H\n  TORCH_CHECK(done, "no gemm5 instantiation rb=", rb, " spw=", spw, " u=", u, " mt=", mt, " S=", S);\n}\n\nvoid decode_launch(at::Tensor wp, at::Tensor out, int64_t n, int64_t k) {\n  long tot = (n / 16) * (k / 64) * 32;\n  g12_decode_k<<<(unsigned)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(\n      reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()),\n      (int)n, (int)k, 0x87878787u, 0x38383838u);\n}\n\nvoid v5rows_launch(at::Tensor w, at::Tensor x, at::Tensor y, int64_t n, int64_t k) {\n  v5rows_k<<<(unsigned)(n / 4), 128, 0, at::cuda::getCurrentCUDAStream()>>>(\n      reinterpret_cast<const uint4*>(w.data_ptr()), reinterpret_cast<const uint4*>(x.data_ptr()),\n      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), (int)n, (int)(k / 8));\n}\n\nvoid flat_launch(at::Tensor buf, int64_t ctas, int64_t thr, at::Tensor sink) {\n  flat_k<<<(unsigned)ctas, (unsigned)thr, 0, at::cuda::getCurrentCUDAStream()>>>(\n      reinterpret_cast<const uint4*>(buf.data_ptr()), (long)(buf.numel() * buf.element_size() / 16),\n      reinterpret_cast<unsigned*>(sink.data_ptr()));\n}\n'
_G12_CPP = '\nvoid gemv_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,\n                 int64_t n, int64_t k, int64_t g12, int64_t ks, int64_t u, int64_t ldm, int64_t mode,\n                 at::Tensor sink);\nvoid decode_launch(at::Tensor wp, at::Tensor out, int64_t n, int64_t k);\nvoid gemm6_launch(at::Tensor wp, at::Tensor x, at::Tensor P, at::Tensor y, at::Tensor tick, at::Tensor pt,\n                  double vdec, double oscale, int64_t m, int64_t n, int64_t k, int64_t rb, int64_t spw,\n                  int64_t u, int64_t mt);\nvoid gemm5_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,\n                  int64_t m, int64_t n, int64_t k, int64_t rb, int64_t spw, int64_t u, int64_t mt);\nvoid gemm3_launch(at::Tensor wp, at::Tensor x, at::Tensor P, at::Tensor y, at::Tensor pt, double vdec,\n                  double oscale, int64_t m, int64_t n, int64_t k, int64_t rb, int64_t spw, int64_t u,\n                  int64_t mt);\nvoid gemm2_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,\n                  int64_t m, int64_t n, int64_t k, int64_t ks, int64_t u, int64_t mt, int64_t rt);\nvoid gemm_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,\n                 int64_t m, int64_t n, int64_t k, int64_t g12, int64_t ks, int64_t u, int64_t mt);\nvoid v5rows_launch(at::Tensor w, at::Tensor x, at::Tensor y, int64_t n, int64_t k);\nvoid flat_launch(at::Tensor buf, int64_t ctas, int64_t thr, at::Tensor sink);\n'
_g12_ext = _LvExt(
    name="okc_g12_v10",
    cpp_sources=[_G12_CPP],
    cuda_sources=[_G12_SRC],
    functions=['gemv_launch', 'gemm_launch', 'gemm3_launch', 'decode_launch'],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
    verbose=False,
)
_G12_MAXP = 32
_G12_M1 = {'pooler': (8, 4), 'qkv_gate': (8, 4), 'o': (16, 1), 'unpooler': (16, 4)}
_G12_M8 = {'pooler': (16, 2), 'qkv_gate': (16, 2), 'o': (8, 2), 'unpooler': (16, 2)}
_G12_M16 = {'pooler': (8, 2)}
_G12_D = {16: {'qkv_gate': (8, 8, 2), 'unpooler': (16, 8, 2)}}
_G12_LT = {}
_g12_lt_ext = None
if _G12_LT:
    try:
        _g12_lt_ext = load_inline(
            name="okc_g12lt_v10",
            cpp_sources=['\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cublasLt.h>\n#include <map>\n#include <tuple>\n\nstruct G12LtEnt {\n  cublasLtMatmulDesc_t op;\n  cublasLtMatrixLayout_t a, b, c;\n  cublasLtMatmulAlgo_t algo;\n  bool ok;\n};\nstatic cublasLtHandle_t g12_lt = nullptr;\nstatic std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>, G12LtEnt> g12_lt_cache;\n\n// y[m, n] = x[m, k] @ w[n, k]^T with the heuristic algorithm whose (tile id, split-K) match.\nbool lt_mm(at::Tensor x, at::Tensor w, at::Tensor y, at::Tensor ws, int64_t tile, int64_t splitk) {\n  const int64_t m = x.size(0), k = x.size(1), n = y.size(1);\n  auto key = std::make_tuple(m, n, k, tile, splitk, (int64_t)ws.numel());\n  auto it = g12_lt_cache.find(key);\n  if (it == g12_lt_cache.end()) {\n    G12LtEnt e{};\n    e.ok = false;\n    if (!g12_lt && cublasLtCreate(&g12_lt) != CUBLAS_STATUS_SUCCESS) return false;\n    cublasLtMatmulDescCreate(&e.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);\n    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;\n    cublasLtMatmulDescSetAttribute(e.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));\n    cublasLtMatmulDescSetAttribute(e.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));\n    cublasLtMatrixLayoutCreate(&e.a, CUDA_R_16BF, k, n, k);\n    cublasLtMatrixLayoutCreate(&e.b, CUDA_R_16BF, k, m, k);\n    cublasLtMatrixLayoutCreate(&e.c, CUDA_R_16BF, n, m, n);\n    cublasLtMatmulPreference_t pref;\n    cublasLtMatmulPreferenceCreate(&pref);\n    uint64_t wsb = (uint64_t)ws.numel();\n    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));\n    cublasLtMatmulHeuristicResult_t res[32];\n    int got = 0;\n    cublasLtMatmulAlgoGetHeuristic(g12_lt, e.op, e.a, e.b, e.c, e.c, pref, 32, res, &got);\n    cublasLtMatmulPreferenceDestroy(pref);\n    for (int i = 0; i < got; ++i) {\n      int t = -1, sk = -1;\n      size_t sz;\n      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t), &sz);\n      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);\n      if (t == tile && sk == splitk && res[i].workspaceSize <= wsb) {\n        e.algo = res[i].algo;\n        e.ok = true;\n        break;\n      }\n    }\n    it = g12_lt_cache.emplace(key, e).first;\n  }\n  if (!it->second.ok) return false;\n  const float alpha = 1.f, beta = 0.f;\n  const G12LtEnt& e = it->second;\n  return cublasLtMatmul(g12_lt, e.op, &alpha, w.data_ptr(), e.a, x.data_ptr(), e.b, &beta, y.data_ptr(), e.c,\n                        y.data_ptr(), e.c, &e.algo, ws.data_ptr(), (size_t)ws.numel(),\n                        at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS;\n}\n'],
            functions=["lt_mm"],
            extra_include_paths=["/usr/local/cuda/include"],
            extra_ldflags=["-L/usr/local/cuda/lib64", "-lcublasLt"],
            with_cuda=True,
            verbose=False,
        )
    except Exception:  # pragma: no cover - fall back to v5p for these shapes
        _g12_lt_ext = None


def _g12_codec_factory():
    import torch

    ELO_SCALED = 112
    VDEC = 2.0 ** -15  # value (scaled domain) that code 0 decodes to
    _ROWOFF = (0, 0, 8, 8, 0, 0, 8, 8)
    _KOFS = (0, 1, 0, 1, 2, 3, 2, 3)
    # natural k order (wgmma B operand reads x[tok][k] in k order): k = 64c + 16j + 2t + _KNAT[q]
    _KNAT = (0, 1, 0, 1, 8, 9, 8, 9)


    def _u16(w):
        return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


    def _to_i32(v):
        v = v & 0xFFFFFFFF
        return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


    def exp_stats(w):
        """exponent histogram + the best 16-binade window (zeros/denormals never fit)."""
        u = _u16(w)
        e = (u >> 7) & 0xFF
        mag = u & 0x7FFF
        h = torch.bincount(e.flatten(), minlength=256).cpu().long()
        zeros = int((mag == 0).sum())
        den = int(((e == 0) & (mag != 0)).sum())
        hh = h.clone()
        hh[0] = 0
        hh[255] = 0
        c = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(hh, 0)])
        best, elo = -1, 1
        for lo in range(1, 240):
            cnt = int(c[lo + 16] - c[lo])
            if cnt > best:
                best, elo = cnt, lo
        nz = h.clone()
        nz[0] = 0
        used = (nz > 0).nonzero().flatten().tolist()
        ent = 0.0
        p = nz.double() / max(1, int(nz.sum()))
        ent = float(-(p[p > 0] * p[p > 0].log2()).sum())
        return dict(hist=h, zeros=zeros, denormals=den, elo=elo, esc=w.numel() - best,
                    emin=used[0] if used else 0, emax=used[-1] if used else 0, exp_entropy=ent)


    def _gather_index(N, K, device, natural=False):
        NT, NC = N // 16, K // 64
        ar = lambda n: torch.arange(n, device=device, dtype=torch.long)
        rt = ar(NT).view(NT, 1, 1, 1, 1)
        c = ar(NC).view(1, NC, 1, 1, 1)
        l = ar(32).view(1, 1, 32, 1, 1)
        j = ar(4).view(1, 1, 1, 4, 1)
        rowoff = torch.tensor(_ROWOFF, device=device).view(1, 1, 1, 1, 8)
        row = 16 * rt + (l >> 2) + rowoff
        if natural:
            kn = torch.tensor(_KNAT, device=device).view(1, 1, 1, 1, 8)
            k = 64 * c + 16 * j + 2 * (l & 3) + kn
        else:
            kofs = torch.tensor(_KOFS, device=device).view(1, 1, 1, 1, 8)
            k = 64 * c + 16 * (l & 3) + 4 * j + kofs
        return row * K + k  # [NT, NC, 32, 4, 8]


    def encode(w, elo=None, natural=False):
        """w: bf16 [N, K] -> dict(packed int32 [NT,NC,3,32,4], ks, escapes (rows, ks_, wtrue_scaled)).
        natural=True packs the fragments in natural k order (for the wgmma path)."""
        N, K = w.shape
        assert N % 16 == 0 and K % 64 == 0
        st = exp_stats(w)
        if elo is None:
            elo = st["elo"]
        ks = ELO_SCALED - elo
        u = _u16(w)
        e = (u >> 7) & 0xFF
        inwin = (e >= elo) & (e <= elo + 15)
        es = e + ks
        us = (u & 0x807F) | (es << 7)
        lowb = torch.where(inwin, us & 0xFF, torch.zeros_like(us))
        s = torch.where(inwin, (us >> 15) & 1, torch.zeros_like(us))
        h = torch.where(inwin, ((us >> 8) & 0x7F) - 56, torch.zeros_like(us))
        assert int(h.min()) >= 0 and int(h.max()) <= 7
        G = _gather_index(N, K, w.device, natural)
        lg = lowb.flatten().long()[G]
        sg = s.flatten().long()[G]
        hg = h.flatten().long()[G]
        LA = lg[..., 0] | lg[..., 1] << 8 | lg[..., 2] << 16 | lg[..., 3] << 24  # [NT,NC,32,4]
        LB = lg[..., 4] | lg[..., 5] << 8 | lg[..., 6] << 16 | lg[..., 7] << 24
        X = torch.zeros_like(LA)
        for i in range(4):
            byte = sg[..., i] << 7 | hg[..., 4 + ((i + 1) & 3)] << 4 | sg[..., 4 + i] << 3 | hg[..., i]
            X = X | byte << (8 * i)
        p0 = torch.stack([LA[..., 0], LB[..., 0], LA[..., 1], LB[..., 1]], -1)
        p1 = torch.stack([LA[..., 2], LB[..., 2], LA[..., 3], LB[..., 3]], -1)
        p2 = X  # [..., 32, 4] already (j as last dim)
        packed = _to_i32(torch.stack([p0, p1, p2], dim=2))  # [NT,NC,3,32,4]
        esc = (~inwin).nonzero()
        wtrue = w[esc[:, 0], esc[:, 1]].float() * (2.0 ** ks)
        return dict(packed=packed.contiguous(), ks=ks, elo=elo, N=N, K=K, esc_rc=esc,
                    esc_w=wtrue, stats=st, natural=natural)


    def decode_ref(enc):
        """torch emulation of the kernel's bit ops -> bf16 [N, K] (original values, patches applied)."""
        N, K, ks = enc["N"], enc["K"], enc["ks"]
        P = enc["packed"].long() & 0xFFFFFFFF  # [NT,NC,3,32,4]
        L = torch.cat([P[:, :, 0], P[:, :, 1]], -1)  # [NT,NC,32,8] = LA0 LB0 LA1 LB1 LA2 LB2 LA3 LB3
        X = P[:, :, 2]  # [NT,NC,32,4]
        LA = L[..., 0::2]
        LB = L[..., 1::2]
        HA = (X & 0x87878787) | 0x38383838
        XR = ((X << 4) | (X >> 28)) & 0xFFFFFFFF
        HB = (XR & 0x87878787) | 0x38383838
        vals = []
        for i in range(4):  # A0..A3 = byte i of (HA:LA)
            vals.append(((HA >> (8 * i)) & 0xFF) << 8 | ((LA >> (8 * i)) & 0xFF))
        for i in range(4):
            vals.append(((HB >> (8 * i)) & 0xFF) << 8 | ((LB >> (8 * i)) & 0xFF))
        dec = torch.stack(vals, -1)  # [NT,NC,32,4,8] scaled bf16 bits
        return _finish(enc, dec.flatten(), _gather_index(N, K, P.device, enc.get("natural", False)).flatten())


    def _finish(enc, dec_flat, idx_flat):
        """scaled bf16 bits at flat positions -> original bf16 [N,K] with patches."""
        N, K, ks = enc["N"], enc["K"], enc["ks"]
        out = torch.empty(N * K, dtype=torch.long, device=dec_flat.device)
        e = (dec_flat >> 7) & 0xFF
        orig = (dec_flat & 0x807F) | ((e - ks) << 7)
        out[idx_flat] = orig
        out = out.view(N, K)
        rc = enc["esc_rc"]
        if len(rc):
            wt = (enc["esc_w"] * (2.0 ** -ks)).to(torch.bfloat16)
            out[rc[:, 0], rc[:, 1]] = _u16(wt).long()
        o16 = torch.where(out >= 32768, out - 65536, out).to(torch.int16)
        return o16.view(torch.bfloat16)


    def patch_blocks(enc, rows_per_cta, maxp):
        """per-CTA fixed blocks of maxp int2 {rl<<16 | k, f32 bits}; pad rl=0xFFFF."""
        N = enc["N"]
        nb = N // rows_per_cta
        dev = enc["packed"].device
        blk = torch.zeros((nb, maxp, 2), dtype=torch.long, device=dev)
        blk[:, :, 0] = 0xFFFF << 16
        rc = enc["esc_rc"]  # row-major order from nonzero(): sorted by row
        worst = 0
        if len(rc):
            wb = enc["esc_w"].view(torch.int32).long() & 0xFFFFFFFF
            r, k = rc[:, 0], rc[:, 1]
            b = r // rows_per_cta
            cnt = torch.bincount(b, minlength=nb)
            worst = int(cnt.max())
            if worst > maxp:
                raise RuntimeError(f"a CTA has {worst} escapes > {maxp}")
            start = torch.cumsum(cnt, 0) - cnt
            pos = torch.arange(len(r), device=dev) - start[b]
            blk[b, pos, 0] = ((r - b * rows_per_cta) << 16) | k
            blk[b, pos, 1] = wb
        return _to_i32(blk).contiguous(), worst


    def pack_bf16_frag(w):
        """uncompressed twin: same fragment order, 4 x uint4 per (rt, c, lane) = steps j."""
        N, K = w.shape
        G = _gather_index(N, K, w.device)
        ug = _u16(w).flatten().long()[G]  # [NT,NC,32,4,8]
        RA0 = ug[..., 0] | ug[..., 1] << 16
        RA1 = ug[..., 2] | ug[..., 3] << 16
        RB0 = ug[..., 4] | ug[..., 5] << 16
        RB1 = ug[..., 6] | ug[..., 7] << 16
        words = torch.stack([RA0, RA1, RB0, RB1], -1)  # [NT,NC,32,4(j),4]
        return _to_i32(words.permute(0, 1, 3, 2, 4)).contiguous()  # [NT,NC,4,32,4]

    return _g12_types.SimpleNamespace(_u16=_u16, _to_i32=_to_i32, exp_stats=exp_stats, _gather_index=_gather_index, encode=encode, decode_ref=decode_ref, _finish=_finish, patch_blocks=patch_blocks, pack_bf16_frag=pack_bf16_frag, VDEC=VDEC)


_g12c = _g12_codec_factory()


def _g12_pack(w):
    """encode + exactness gate through the CUDA decode; None -> layer stays on v5p."""
    N, K = w.shape
    if N % 16 or K % 64 or K > 65536:
        return None
    enc = _g12c.encode(w)
    try:
        pt, worst = _g12c.patch_blocks(enc, 16, _G12_MAXP)
    except RuntimeError:
        return None
    out = torch.empty((N, K), dtype=torch.int16, device=w.device)
    _g12_ext.decode_launch(enc["packed"], out, N, K)
    dec = out.view(-1).to(torch.int32).long() & 0xFFFF
    ok = torch.equal(_g12c._finish(enc, dec, torch.arange(N * K, device=w.device)), w)
    del out, dec
    if not ok:
        return None
    ew_ = enc["esc_w"].float()
    has_sub = bool(
        (ew_.numel() > 0)
        and (
            ((ew_ != 0.0) & ((ew_.abs() < 4.6566128730773926e-10) | (ew_.abs() >= 256.0))).any().item()
            or ((w != 0) & (w.abs() < 1.1754943508222875e-38)).any().item()
        )
    )
    return {"packed": enc["packed"], "pt": pt, "ks": enc["ks"], "N": N, "K": K, "has_sub": has_sub}


def prepare(weights):
    state = _v5p.prepare(weights)
    for name in ['o', 'pooler', 'qkv_gate', 'unpooler']:
        pk = _g12_pack(state[name])
        if pk is not None:
            state["g12_" + name] = pk
    if _g12_lt_ext is not None:
        state["g12_lt_ws"] = torch.empty(32 * 1024 * 1024, dtype=torch.uint8,
                                         device=next(iter(weights.values())).device)
    torch.cuda.synchronize()
    return state


def _g12_bucket(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else None


def kernel_fn(data, state):
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    lt = _G12_LT.get(layer)
    if lt is not None and _g12_lt_ext is not None and "g12_lt_ws" in state:
        bkt = 128 if 64 < m <= 128 else 256 if 128 < m <= 256 else None
        ent = lt.get(bkt) if bkt is not None else None
        x = data["x"]
        w = state[layer]
        if ent is not None and x.is_contiguous() and w.shape[1] == k and n <= w.shape[0]:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            if _g12_lt_ext.lt_mm(x, w[:n], out, state["g12_lt_ws"], ent[0], ent[1]):
                return out
    pk = state.get("g12_" + layer) if layer != "router" else None
    if pk is not None and pk["K"] == k and n <= pk["N"] and n % 16 == 0:
        x = data["x"]
        nc = k // 64
        if m == 1 and layer in _G12_M1:
            ks, u = _G12_M1[layer]
            if nc % ks == 0 and (nc // ks) % u == 0 and x.is_contiguous():
                out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
                _g12_ext.gemv_launch(pk["packed"], x, out, pk["pt"], _g12c.VDEC,
                                     2.0 ** -pk["ks"], n, k, 1, ks, u, 0, 0, out)
                return out
        b = _g12_bucket(m) if m >= 2 else None
        tab = _G12_M8 if b == 8 else _G12_M16 if b == 16 else None
        if tab is not None and layer in tab and x.is_contiguous():
            ks, u = tab[layer]
            if nc % ks == 0 and (nc // ks) % u == 0:
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                _g12_ext.gemm_launch(pk["packed"], x, out, pk["pt"], _g12c.VDEC,
                                     2.0 ** -pk["ks"], m, n, k, 1, ks, u, b)
                return out
        ent = _G12_D.get(b, {}).get(layer) if b is not None else None
        if ent is not None and x.is_contiguous():
            rb, spw, u = ent
            if nc % spw == 0 and nc // spw in (2, 4, 8, 16, 32) and n % (16 * rb) == 0:
                P = torch.empty((nc // spw, m, n), dtype=torch.float32, device=x.device)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                _g12_ext.gemm3_launch(pk["packed"], x, P, out, pk["pt"], _g12c.VDEC,
                                      2.0 ** -pk["ks"], m, n, k, rb, spw, u, b)
                return out
    return _v5p.kernel_fn(data, state)


# ===================================================================================================
# [proj-gemm] pj layer (v12): Hopper warp-specialized BF16 GEMM (make_v12_pj.py; LOG "[proj-gemm]")
# out = x @ W^T with exact BF16 weights (pure SW128 repack, torch.equal-gated) and fp32 accumulation.
# Swap-AB SS-wgmma: W rows = wgmma M, tokens = wgmma N. 1 TMA producer warp + 2 consumer warpgroups per CTA,
# 1 CTA/SM. W tiles by cp.async.bulk with an L2 evict_first policy, x tiles by a TMA tensor map (SWIZZLE_128B,
# built per call from the x pointer), full/empty mbarrier ring. Split-K: CK CTAs of a cluster reduce through
# DSMEM, SK CTAs through a global fp32 workspace + per-tile release/acquire arrival counter, or (router)
# red.global.add into the fp32 output, zeroed in-kernel by the k-split-0 CTA behind a per-tile generation flag.
# Router: the FP32 weight as its BF16 hi + lo pair (the rule's allowed split) stacked along K.
# WF 1 (m 9..32): W in v10's lossless 12-bit g12 code (natural fragment order, torch.equal-gated through
# _g12c.decode_ref), decoded in-register into the wgmma RS A operand; escapes (zeros / far tail, ~1e-4) are
# fixed exactly on the fp32 partial (+= -2^-15 x, += w x); the exact 2^-ks rescale is undone at the store.
import types as _pj_types

_v10 = _pj_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)

_PJ_SRC = r'''
#define PJ_XCH 2
#define PJ_ESCD 1
#define PJ_XCH_MAXE 0
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef PJ_XCH
#define PJ_XCH 0
#endif
#ifndef PJ_ESCD
#define PJ_ESCD 0
#endif
namespace pj {
#define DINL __device__ __forceinline__

DINL unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void bulk_g2s(unsigned dst, const void* src, unsigned bytes, unsigned bar, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DINL void bulk_s2cluster(unsigned dst_cluster, unsigned src_cta, unsigned bytes, unsigned bar_cluster) {
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}

// [proj-tails] PJ_XCH 1 helpers: st.async push into a peer CTA's smem (completes on the peer's mbarrier), acq_rel atomic
DINL void st_async_f4(unsigned addr_cluster, float4 v, unsigned bar_cluster) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(addr_cluster), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar_cluster) : "memory");
}
DINL unsigned atom_add_acqrel_gpu(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
// split cluster barrier: every thread arrives once the mbarriers are initialised, waits before the first remote access
DINL void cluster_arrive_rel() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DINL void cluster_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DINL void mbar_wait_cl(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAITC_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra WAITC_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void tma_2d(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DINL uint64_t policy_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
DINL void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL unsigned cluster_ctarank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DINL void cluster_sync_all() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DINL unsigned mapa_u32(unsigned addr, unsigned rank) {
    unsigned r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}
DINL float4 ld_cluster_f4(unsigned addr) {
    float4 v;
    asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
    return v;
}
DINL unsigned atom_add_release_gpu(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
DINL void red_add_f4(float* p, float4 v) {
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DINL void st_release_gpu(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DINL unsigned ld_acquire_gpu(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
template <int N> DINL void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> DINL void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }

DINL void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// K-major SW128 smem descriptor: start>>4, LBO field 1 (unused for swizzled K-major), SBO 1024 B, mode 1 (128B)
DINL uint64_t desc_sw128(unsigned saddr) {
    return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}

DINL void wgmma_ss_n8(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n8(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n16(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n16(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n32(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n32(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n64(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n64(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n128(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n128(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n256(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n256(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}


template <int BT> DINL void wgmma_rs_bt(float* d, const unsigned* a, uint64_t db, int acc) {
    if constexpr (BT == 256) wgmma_rs_n256(d, a, db, acc);
    else if constexpr (BT == 128) wgmma_rs_n128(d, a, db, acc);
    else if constexpr (BT == 64) wgmma_rs_n64(d, a, db, acc);
    else if constexpr (BT == 32) wgmma_rs_n32(d, a, db, acc);
    else if constexpr (BT == 16) wgmma_rs_n16(d, a, db, acc);
    else wgmma_rs_n8(d, a, db, acc);
}
DINL uint4 lds128(unsigned a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
// g12 decode of one k16 step of an A fragment: low bytes LA (A0..A3) / LB (B0..B3), sign/h nibbles X ->
// a0 = (row g, k0..k0+1), a1 = (g+8, k0..), a2 = (g, k0+8..), a3 = (g+8, k0+8..) bf16 pairs (2^ks-scaled)
DINL void g12_dec(unsigned la, unsigned lb, unsigned x, unsigned m, unsigned c, unsigned* a) {
    const unsigned ha = (x & m) | c;
    const unsigned hb = (__funnelshift_l(x, x, 4) & m) | c;
    a[0] = __byte_perm(la, ha, 0x5140);
    a[1] = __byte_perm(la, ha, 0x7362);
    a[2] = __byte_perm(lb, hb, 0x5140);
    a[3] = __byte_perm(lb, hb, 0x7362);
}
DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
template <int BT> DINL void wgmma_bt(float* d, uint64_t da, uint64_t db, int acc) {
    if constexpr (BT == 256) wgmma_ss_n256(d, da, db, acc);
    else if constexpr (BT == 128) wgmma_ss_n128(d, da, db, acc);
    else if constexpr (BT == 64) wgmma_ss_n64(d, da, db, acc);
    else if constexpr (BT == 32) wgmma_ss_n32(d, da, db, acc);
    else if constexpr (BT == 16) wgmma_ss_n16(d, da, db, acc);
    else wgmma_ss_n8(d, da, db, acc);
}

DINL unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
DINL float4 f4scale(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
DINL float4 f4add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
DINL void store_bf16x4(__nv_bfloat16* p, float4 v) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 pk;
    pk.x = *reinterpret_cast<unsigned*>(&lo);
    pk.y = *reinterpret_cast<unsigned*>(&hi);
    *reinterpret_cast<uint2*>(p) = pk;
}

constexpr int PADF = 4;              // fp32 partial tile row pad (conflict-free fragment stores)
constexpr int RING_BUDGET = 225280;
constexpr int MAXST = 16;

// WF 1: escapes per CTA held in smem (prepare checks): a [BT][8] bf16 x box each, so fewer at large BT
template <int BT> __host__ __device__ constexpr int maxe_for() { return BT <= 32 ? 64 : BT <= 64 ? 48 : 32; }
constexpr int MAXE = 64;            // the largest maxe_for (escape descriptor slots)
// WF 1: escape descriptors ED[MAXE] (int2) + per escape the x box [BT rows][8 k] bf16 around its column (TMA)
template <int BT, int WF> __host__ __device__ constexpr int xe_bytes() { return WF ? MAXE * 8 + maxe_for<BT>() * BT * 16 : 0; }
// XT = x tiles per stage: KPS, or 1 for the router's interleaved hi | lo k-tiles sharing one x tile (EPI 2)
template <int BT, int BN, int KPS, int WF = 0, int XT = KPS> __host__ __device__ constexpr int sst_bytes() {
    return KPS * (WF ? BN * 96 : BN * 128) + XT * BT * 128;
}
// [proj-tails] PJ_XCH: the alternative split-K exchange is used by BT <= 32 clusters only (BT 128: 32 KB tiles would
// cost ring stages; those keep the bank's pull path and budget). Receive slots (unpadded [BT][BN] fp32 tiles) live in
// their own region, taken from the ring budget; PJ_XCH 2 budgets from the 227 KB opt-in limit minus barrier words + slack.
template <int BT, int CK> __host__ __device__ constexpr bool xch_on() { return PJ_XCH != 0 && CK > 1 && BT <= 32; }
template <int BT, int BN, int CK> __host__ __device__ constexpr int xch_recv() { return !xch_on<BT, CK>() ? 0 : PJ_XCH == 1 ? CK * BT * BN * 4 : (CK - 1) * BT * BN * 4; }
template <int BT, int CK> __host__ __device__ constexpr int xch_budget() { return (PJ_XCH == 2 && xch_on<BT, CK>()) ? 232448 - 2 * MAXST * 8 - 48 - 1024 : RING_BUDGET; }
template <int BT, int BN, int KPS, int WF = 0, int XT = KPS, int CKR = 1> __host__ __device__ constexpr int nst_for() {
    return (xch_budget<BT, CKR>() - xe_bytes<BT, WF>() - xch_recv<BT, BN, CKR>()) / sst_bytes<BT, BN, KPS, WF, XT>() > MAXST
         ? MAXST : (xch_budget<BT, CKR>() - xe_bytes<BT, WF>() - xch_recv<BT, BN, CKR>()) / sst_bytes<BT, BN, KPS, WF, XT>();
}
template <int BT, int BN> __host__ __device__ constexpr int part_bytes() { return BT * (BN + PADF) * 4; }
// DSMEM push: (CK-1) receive slots of ceil(BT/CK) partial rows after the partial tile
template <int BT, int BN, int CK> __host__ __device__ constexpr int recv_bytes() {
    return 0 * CK;
}
// [0, areg): ring, later the fp32 partial tile | [areg, +xe_bytes): WF 1 escape descriptors + x boxes | barriers
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS> __host__ __device__ constexpr int areg_bytes() {
    return nst_for<BT, BN, KPS, WF, XT, CK>() * sst_bytes<BT, BN, KPS, WF, XT>() > part_bytes<BT, BN>() + recv_bytes<BT, BN, CK>()
         ? nst_for<BT, BN, KPS, WF, XT, CK>() * sst_bytes<BT, BN, KPS, WF, XT>() : part_bytes<BT, BN>() + recv_bytes<BT, BN, CK>();
}
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS> __host__ __device__ constexpr int bar_off() {
    return areg_bytes<BT, BN, KPS, CK, WF, XT>() + xe_bytes<BT, WF>();
}
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS> __host__ __device__ constexpr int smem_bytes() {
    return bar_off<BT, BN, KPS, CK, WF, XT>() + 2 * MAXST * 8 + 48 + xch_recv<BT, BN, CK>() + 1024;
}

// MODE 0 = full; 2 = W loads only (consumers wait + release; epilogue runs on zeros);
// 4 = no loads (producer arrives, wgmma on stale smem: the consumer-structure ceiling); 5 = W loads + wgmma, no x
// EPI 0: bf16 out (split-K by CK / SK as above). EPI 1 (router): fp32 out, W k-tiles past NKX reuse x k-tile
// kt mod NKX (hi | lo stacked along K), split-K SK by red.global.add into the output, which the ks == 0 CTA
// zeroes at kernel start (idle producer warps) and publishes with a per-tile generation flag.
// TS 1 (BN 64): both consumer WGs consume every stage, WG c computing tokens [c*BT/2, (c+1)*BT/2) of the same 64 W
// rows (wgmma N = BT/2); stages release twice as fast as with alternating WGs, so large stages (big W bulk copies,
// faster on a clean L2) keep a deep enough ring
template <int BT, int BN, int KPS, int CK, int SK, int MODE, int EPI = 0, int WF = 0, int TS = 0, bool HAS_SUB = false>
__global__ void __launch_bounds__(384, 1) pj_gemm(const __grid_constant__ CUtensorMap tmx,
                                                  const __grid_constant__ CUtensorMap tmxe,   // WF 1: x boxes [BT, 8]
                                                  const char* __restrict__ wp,
                                                  void* __restrict__ outv,
                                                  float* __restrict__ ws,
                                                  unsigned* __restrict__ cnt,
                                                  int M, int N, int NKT, int NKX,
                                                  unsigned long long* __restrict__ tbuf,
                                                  const int* __restrict__ esc_rk, const float* __restrict__ esc_w,
                                                  const int* __restrict__ esc_off, float wscale, unsigned dm,
                                                  unsigned dc, const __nv_bfloat16* __restrict__ xg) {
    __nv_bfloat16* __restrict__ out = reinterpret_cast<__nv_bfloat16*>(outv);
    static_assert(CK == 1 || SK == 1, "DSMEM and global split-K are exclusive");
    static_assert(EPI == 0 || CK == 1, "router epilogue reduces by red.add");
    constexpr int EPR = EPI == 2 ? 1 : EPI;                   // epilogue kind: 1 = router (fp32 red.add)
    static_assert(BN == 64 || BN == 128, "BN");
    constexpr int S = CK * SK;
    static_assert(EPI != 2 || (KPS == 2 && WF == 0), "router EPI 2: (hi, lo) k-tile pair per stage");
    static_assert(nst_for<BT, BN, KPS, WF, (EPI == 2 ? 1 : KPS), CK>() >= 3,
                  "ring too shallow: a stage is released only after its consumer issues the next one (deadlock at 2)");
    constexpr int XT = EPI == 2 ? 1 : KPS;                    // x tiles per stage
    constexpr int NST = nst_for<BT, BN, KPS, WF, XT, CK>();
    constexpr int WKT = WF ? BN * 96 : BN * 128, XKT = BT * 128;   // bytes per k-tile
    constexpr int AREG = areg_bytes<BT, BN, KPS, CK, WF, XT>();
    constexpr int WSB = KPS * WKT, SST = WSB + XT * XKT;
    constexpr int BAROFF = bar_off<BT, BN, KPS, CK, WF, XT>();
    constexpr int PR = BN + PADF;                             // partial row pitch (floats)
    constexpr int RW = PR / 4, QW = BN / 4;                   // float4 per partial row / per output row slice
    constexpr bool TSP = BN == 64 && TS == 1;
    constexpr int BTW = TSP ? BT / 2 : BT;                    // tokens per consumer WG (wgmma N)
    constexpr bool ALT = BN == 64 && !TSP;                    // the two WGs alternate stages
    constexpr int STEP = ALT ? 2 : 1;
    constexpr bool ESCD = PJ_ESCD != 0 && WF == 1 && BT <= 32 && BN == 64 && EPR == 0;   // [proj-tails] pj_esc.py
    constexpr int ESCD_MAXNE = HAS_SUB ? 32 : 48;             // escape slots left to the boxes; D lives in 48..63 (32..63 float2 when HAS_SUB)
    constexpr int NCW = ALT ? 4 : 8;                          // consumer warps releasing each stage
    extern __shared__ char smem_raw[];
    const unsigned sraw = smem_u32(smem_raw);
    const unsigned base = (sraw + 1023u) & ~1023u;
    char* sm = smem_raw + (base - sraw);
    const unsigned fullb = base + BAROFF, emptyb = fullb + MAXST * 8, recvb = emptyb + MAXST * 8;
    const unsigned escb = recvb + 16;                         // WF 1: escape x boxes landed
    const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
    const int rt = blockIdx.x, tt = blockIdx.y, ks = blockIdx.z;
    const int nstg = NKT / KPS;
    const int sb = (int)(((long)nstg * ks) / S), se = (int)(((long)nstg * (ks + 1)) / S);
    const int KTS = se - sb;
    const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    if (tbuf && tid == 0) tbuf[cta * 8 + 0] = gtimer();
    if (tid == 0) {
        for (int s = 0; s < NST; s++) {
            mbar_init(fullb + 8 * s, 1);
            mbar_init(emptyb + 8 * s, NCW);
        }
        mbar_init(recvb, 1);
        if (WF == 1) mbar_init(escb, 1);                      // WF 1: escape x boxes landed (expect_tx)
        if (ESCD) mbar_init(recvb + 32, 1);                   // [proj-tails] ESCD: D tile ready
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    const int tile = tt * gridDim.x + rt;
    unsigned* gen_s = reinterpret_cast<unsigned*>(sm + BAROFF + 2 * MAXST * 8 + 8);
    if (EPR == 1 && tid == 32) *gen_s = atomicAdd(cnt + tile, 1u) / (unsigned)S;   // this call's generation
    __syncthreads();
    if (xch_on<BT, CK>()) cluster_arrive_rel();             // [proj-tails] mbarriers initialised; waited on before remote use

    if (wg == 0) {
        reg_dec<40>();
        if (tid == 0) {
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmx) : "memory");
            const uint64_t pol = policy_evict_first();
            const char* wsrc = wp + ((size_t)rt * NKT + (size_t)sb * KPS) * WKT;
            const int t0 = tt * BT;
            int s = 0;
            unsigned ph = 0;
            for (int i = 0; i < KTS; i++) {
                if (i >= NST) mbar_wait(emptyb + 8 * s, ph ^ 1);
                const unsigned st = base + s * SST, fb = fullb + 8 * s;
                if (MODE == 4) { mbar_arrive(fb); if (++s == NST) { s = 0; ph ^= 1; } continue; }
                if (MODE == 5) {                       // W only from HBM, x skipped (wgmma on stale x)
                    mbar_expect_tx(fb, WSB);
                    bulk_g2s(st, wsrc + (size_t)i * WSB, WSB, fb, pol);
                    if (++s == NST) { s = 0; ph ^= 1; }
                    continue;
                }
                mbar_expect_tx(fb, MODE == 2 ? WSB : SST);
                bulk_g2s(st, wsrc + (size_t)i * WSB, WSB, fb, pol);
                if (MODE != 2) {
                    if (EPI == 2) {
                        tma_2d(st + WSB, &tmx, (sb + i) * 64, t0, fb);        // stage = x k-tile sb + i
                    } else {
#pragma unroll
                        for (int j = 0; j < KPS; j++)
                            tma_2d(st + WSB + j * XKT, &tmx, (((sb + i) * KPS + j) % NKX) * 64, t0, fb);
                    }
                }
                if (++s == NST) { s = 0; ph ^= 1; }
            }
        }
        if (WF == 1 && (tid >> 5) == 1) {
            // escapes of this CTA (row tile rt, k-split ks): descriptors to smem, then one TMA box [BT tokens][8 k]
            // around each escape column (issued at kernel start, lands long before the epilogue; per-stage work
            // from the ring's x tiles delayed stage release, scattered global gathers waited on HBM latency)
            const int e0 = esc_off[rt * S + ks], ne = esc_off[rt * S + ks + 1] - e0;
            int2* ED = reinterpret_cast<int2*>(sm + AREG);
            for (int u = lane; u < ne; u += 32) ED[u] = make_int2(esc_rk[e0 + u], __float_as_int(esc_w[e0 + u]));
            __syncwarp();
            if (lane == 0) {
                asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmxe) : "memory");
                mbar_expect_tx(escb, (unsigned)(ne * BT * 16));
                for (int e = 0; e < ne; e++)
                    tma_2d(base + AREG + MAXE * 8 + e * BT * 16, &tmxe, (ED[e].x & 0xFFFF) & ~7, tt * BT, escb);
            }
        }
        if constexpr (ESCD) {
            // [proj-tails] ESCD: warps 2-3 (thread j = output row j) build D[t][j] from the escape boxes during the main loop
            if (tid >= 32) named_bar_sync(4, 96);                 // warp 1 has written the descriptors and issued the boxes
            if (tid >= 64) {
                const int ne = esc_off[rt * S + ks + 1] - esc_off[rt * S + ks];
                if (ne > 0 && ne <= ESCD_MAXNE && PJ_ESCD != 2) {   // PJ_ESCD 2 = diagnostic: boxes issued, no D (wrong results)
                    const int j = tid - 64;
                    const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
                    const __nv_bfloat16* XB = reinterpret_cast<const __nv_bfloat16*>(sm + AREG + MAXE * 8);
                    if constexpr (!HAS_SUB) {
                        float* DW = reinterpret_cast<float*>(sm + AREG + MAXE * 8 + ESCD_MAXNE * BT * 16);
                        // one scan of the descriptors (broadcast smem reads): bit e set <=> escape e is in my row
                        const int* EDx = reinterpret_cast<const int*>(ED);
                        unsigned long long msk = 0ull;
#pragma unroll 4
                        for (int e = 0; e < ne; e++) msk |= (unsigned long long)((EDx[2 * e] >> 16) == j) << e;
                        mbar_wait(escb, 0);
                        if (tbuf && tid == 64) tbuf[cta * 8 + 6] = gtimer();
#pragma unroll 1
                        for (int t0 = 0; t0 < BT; t0 += 8) {
                            float d[8];
#pragma unroll
                            for (int t = 0; t < 8; t++) d[t] = 0.f;
                            unsigned long long mm = msk;
                            while (mm) {
                                const int e = __ffsll((long long)mm) - 1;
                                mm &= mm - 1ull;
                                const int2 de = ED[e];
                                const float wv = __int_as_float(de.y);
#pragma unroll
                                for (int t = 0; t < 8; t++) {
                                    const float xv = __bfloat162float(XB[(e * BT + t0 + t) * 8 + (de.x & 7)]);
                                    d[t] += fmaf(wv, xv, -3.0517578125e-05f * xv);
                                }
                            }
#pragma unroll
                            for (int t = 0; t < 8; t++) DW[(t0 + t) * BN + j] = d[t];
                        }
                    } else {
                        float2* DW2 = reinterpret_cast<float2*>(sm + AREG + MAXE * 8 + ESCD_MAXNE * BT * 16);
                        const int* EDx = reinterpret_cast<const int*>(ED);
                        unsigned long long msk = 0ull;
#pragma unroll 4
                        for (int e = 0; e < ne; e++) msk |= (unsigned long long)((EDx[2 * e] >> 16) == j) << e;
                        mbar_wait(escb, 0);
                        if (tbuf && tid == 64) tbuf[cta * 8 + 6] = gtimer();
#pragma unroll 1
                        for (int t0 = 0; t0 < BT; t0 += 8) {
                            float dn[8], dp[8];
#pragma unroll
                            for (int t = 0; t < 8; t++) { dn[t] = 0.f; dp[t] = 0.f; }
                            unsigned long long mm = msk;
                            while (mm) {
                                const int e = __ffsll((long long)mm) - 1;
                                mm &= mm - 1ull;
                                const int2 de = ED[e];
                                const float wv = __int_as_float(de.y);
#pragma unroll
                                for (int t = 0; t < 8; t++) {
                                    const float xv = __bfloat162float(XB[(e * BT + t0 + t) * 8 + (de.x & 7)]);
                                    dn[t] += -3.0517578125e-05f * xv;
                                    dp[t] += wv * xv;
                                }
                            }
#pragma unroll
                            for (int t = 0; t < 8; t++) DW2[(t0 + t) * BN + j] = make_float2(dn[t], dp[t]);
                        }
                    }
                }
                named_bar_sync(5, 64);
                if (tid == 64) {
                    mbar_arrive(recvb + 32);
                    if (tbuf) tbuf[cta * 8 + 7] = gtimer();
                }
            }
        }
        if (EPR == 1 && ks == 0 && tid >= 32) {
            // zero this tile of the fp32 output, then publish generation + 1 (release after the stores)
            float* of = reinterpret_cast<float*>(outv);
            const int rows = min(BT, M - tt * BT);
            for (int u = tid - 32; u < rows * (BN / 4); u += 96)
                *reinterpret_cast<float4*>(of + (size_t)(tt * BT + u / (BN / 4)) * N + rt * BN + 4 * (u % (BN / 4))) =
                    make_float4(0.f, 0.f, 0.f, 0.f);
            __threadfence();
            named_bar_sync(2, 96);
            if (tid == 32) st_release_gpu(cnt + 2048 + tile, *gen_s + 1u);
        }
        __syncwarp();
        if (CK > 1) { if (xch_on<BT, CK>()) cluster_wait_acq(); else { cluster_sync_all(); cluster_sync_all(); } }   // match the consumers' epilogue barriers
        return;
    }

    reg_inc<232>();
    const int cw = wg - 1;
    const int ctid = tid - 128;
    const int ne_c = ESCD ? esc_off[rt * S + ks + 1] - esc_off[rt * S + ks] : 0;   // [proj-tails] ESCD
    const bool dla = ESCD && PJ_ESCD != 2 && ne_c > 0 && ne_c <= ESCD_MAXNE;
    const unsigned arow = BN == 128 ? (unsigned)cw * 8192u : 0u;   // this WG's 64-row A sub-tile
    const unsigned xoffw = TSP ? (unsigned)cw * (BT / 2) * 128u : 0u;  // TS: this WG's token half of the x tile
    float acc[BTW / 2];
#pragma unroll
    for (int i = 0; i < BTW / 2; i++) acc[i] = 0.f;
    if constexpr (WF == 1) {
        // 12-bit W: this warp's 16-row slab of the stage = [3 parts][32 lanes][16 B]; decode into the A banks
        const unsigned rowoff = (unsigned)(((BN == 128 ? cw * 4 : 0) + ((tid >> 5) & 3)) * 1536 + lane * 16);
        unsigned bA[16 * KPS], bB[16 * KPS];
        int ps = -1;
#define PJ_RS_STAGE(I, BK)                                                                                  \
        {                                                                                                   \
            const int s_ = (I) % NST;                                                                       \
            mbar_wait(fullb + 8 * s_, (unsigned)((I) / NST) & 1u);                                          \
            if (tbuf && ctid == 0 && (I) == 0) tbuf[cta * 8 + 1] = gtimer();                                \
            const unsigned st_ = base + s_ * SST;                                                           \
            _Pragma("unroll")                                                                               \
            for (int j = 0; j < KPS; j++) {                                                                 \
                const unsigned wa = st_ + j * WKT + rowoff;                                                 \
                const uint4 p0 = lds128(wa), p1 = lds128(wa + 512), p2 = lds128(wa + 1024);                 \
                g12_dec(p0.x, p0.y, p2.x, dm, dc, BK + 16 * j + 0);                                         \
                g12_dec(p0.z, p0.w, p2.y, dm, dc, BK + 16 * j + 4);                                         \
                g12_dec(p1.x, p1.y, p2.z, dm, dc, BK + 16 * j + 8);                                         \
                g12_dec(p1.z, p1.w, p2.w, dm, dc, BK + 16 * j + 12);                                        \
            }                                                                                               \
            _Pragma("unroll")                                                                               \
            for (int r_ = 0; r_ < 16 * KPS; r_++) fence_u(BK[r_]);   /* decode done before the fence */     \
            wg_fence();                                                                                     \
            _Pragma("unroll")                                                                               \
            for (int j = 0; j < KPS; j++) {                                                                 \
                _Pragma("unroll")                                                                           \
                for (int q = 0; q < 4; q++)                                                                 \
                    wgmma_rs_bt<BTW>(acc, BK + 16 * j + 4 * q, desc_sw128(st_ + WSB + j * XKT + xoffw + q * 32), \
                                    (ps >= 0 || j > 0 || q > 0) ? 1 : 0);                                   \
            }                                                                                               \
            wg_commit();                                                                                    \
            wg_wait<1>();                                                                                   \
            if (ps >= 0 && lane == 0) mbar_arrive(emptyb + 8 * ps);                                         \
            ps = s_;                                                                                        \
        }
        // unconditional A/B pairs + a peeled A tail: a conditional B inside the loop let ptxas see bank A
        // redefined while its group might still be in flight (C7513 serialization at BT >= 128)
        int i = ALT ? cw : 0;
        for (; i + STEP < KTS; i += 2 * STEP) {
            PJ_RS_STAGE(i, bA)
            PJ_RS_STAGE(i + STEP, bB)
        }
        if (i < KTS) PJ_RS_STAGE(i, bA)
#undef PJ_RS_STAGE
        wg_wait<0>();
#pragma unroll
        for (int i = 0; i < 16 * KPS; i++) { fence_u(bA[i]); fence_u(bB[i]); }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 2] = gtimer();
    } else {
        int ps = -1;
        for (int i = ALT ? cw : 0; i < KTS; i += STEP) {
            const int s = i % NST;
            mbar_wait(fullb + 8 * s, (unsigned)(i / NST) & 1u);
            if (tbuf && ctid == 0 && i == 0) tbuf[cta * 8 + 1] = gtimer();
            if (MODE == 0 || MODE == 4 || MODE == 5) {
                const unsigned st = base + s * SST;
                wg_fence();
#pragma unroll
                for (int j = 0; j < KPS; j++) {
#pragma unroll
                    for (int q = 0; q < 4; q++)
                        wgmma_bt<BTW>(acc, desc_sw128(st + j * WKT + arow + q * 32),
                                      desc_sw128(st + WSB + (EPI == 2 ? 0 : j) * XKT + xoffw + q * 32),
                                     (ps >= 0 || j > 0 || q > 0) ? 1 : 0);
                }
                wg_commit();
                wg_wait<1>();
                if (ps >= 0 && lane == 0) mbar_arrive(emptyb + 8 * ps);
                ps = s;
            } else {
                if (lane == 0) mbar_arrive(emptyb + 8 * s);
            }
        }
        if (MODE == 0 || MODE == 4 || MODE == 5) wg_wait<0>();
        if (tbuf && ctid == 0) tbuf[cta * 8 + 2] = gtimer();
    }
    // both consumer WGs done reading the ring before it is reused for the fp32 partial tile
    named_bar_sync(1, 256);
    float* P = reinterpret_cast<float*>(sm);
    if constexpr (!HAS_SUB) {
        {
            const int r0 = (BN == 128 ? cw * 64 : 0) + ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
            const int tw0 = TSP ? cw * BTW : 0;
            if constexpr (ALT && ESCD) {
                float dv[BTW / 2];
#pragma unroll
                for (int i = 0; i < BTW / 2; i++) dv[i] = 0.f;
                if (cw == 1) {
#pragma unroll
                    for (int j = 0; j < BTW / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++)
                                P[(8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
                } else if (dla) {
                    const float* DL = reinterpret_cast<const float*>(sm + AREG + MAXE * 8 + ESCD_MAXNE * BT * 16);
                    mbar_wait(recvb + 32, 0);
#pragma unroll
                    for (int j = 0; j < BTW / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++)
                                dv[4 * j + 2 * h + e] = DL[(8 * j + 2 * c + e) * BN + r0 + 8 * h];
                }
                named_bar_sync(1, 256);
                if (cw == 0) {
#pragma unroll
                    for (int j = 0; j < BT / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++) {
                                const int idx = (8 * j + 2 * c + e) * PR + r0 + 8 * h;
                                const int k = 4 * j + 2 * h + e;
                                P[idx] = (P[idx] + dv[k]) + acc[k];
                            }
                }
            } else {
            if (!ALT || cw == 1) {
                if constexpr (ESCD) {
                    const float* DL = reinterpret_cast<const float*>(sm + AREG + MAXE * 8 + ESCD_MAXNE * BT * 16);
                    float dv[BTW / 2];
#pragma unroll
                    for (int i = 0; i < BTW / 2; i++) dv[i] = 0.f;
                    if (dla) {
                        mbar_wait(recvb + 32, 0);
#pragma unroll
                        for (int j = 0; j < BTW / 8; j++)
#pragma unroll
                            for (int h = 0; h < 2; h++)
#pragma unroll
                                for (int e = 0; e < 2; e++)
                                    dv[4 * j + 2 * h + e] = DL[(tw0 + 8 * j + 2 * c + e) * BN + r0 + 8 * h];
                    }
#pragma unroll
                    for (int j = 0; j < BTW / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++)
                                P[(tw0 + 8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e] + dv[4 * j + 2 * h + e];
                } else {
#pragma unroll
                    for (int j = 0; j < BTW / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++)
                                P[(tw0 + 8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
                }
            }
            if (ALT) {
                named_bar_sync(1, 256);
                if (cw == 0) {
#pragma unroll
                    for (int j = 0; j < BT / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++)
                                P[(8 * j + 2 * c + e) * PR + r0 + 8 * h] += acc[4 * j + 2 * h + e];
                }
            }
            }
        }
        if (WF == 1 && !(ESCD && ne_c <= ESCD_MAXNE)) {
            named_bar_sync(1, 256);
            mbar_wait(escb, 0);
            const int ne = esc_off[rt * S + ks + 1] - esc_off[rt * S + ks];
            const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
            const __nv_bfloat16* XB = reinterpret_cast<const __nv_bfloat16*>(sm + AREG + MAXE * 8);
            if (BT <= 32) {
                for (int u = ctid; u < ne * BT; u += 256) {
                    const int e = u / BT, t = u % BT;
                    const int2 d = ED[e];
                    const float xv = __bfloat162float(XB[(e * BT + t) * 8 + (d.x & 7)]);
                    atomicAdd(P + t * PR + (d.x >> 16), fmaf(__int_as_float(d.y), xv, -3.0517578125e-05f * xv));
                }
            } else if (ctid < BT) {
                const int t = ctid;
                for (int e = 0; e < ne; e++) {
                    const int2 d = ED[e];
                    const float xv = __bfloat162float(XB[(e * BT + t) * 8 + (d.x & 7)]);
                    P[t * PR + (d.x >> 16)] += fmaf(__int_as_float(d.y), xv, -3.0517578125e-05f * xv);
                }
            }
        }
    } else {
        {
            const int r0 = (BN == 128 ? cw * 64 : 0) + ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
            const int tw0 = TSP ? cw * BTW : 0;
            if constexpr (ALT && ESCD) {
                float2 dv2[BTW / 2];
#pragma unroll
                for (int i = 0; i < BTW / 2; i++) dv2[i] = make_float2(0.f, 0.f);
                if (cw == 1) {
#pragma unroll
                    for (int j = 0; j < BTW / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++)
                                P[(8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
                } else if (dla) {
                    const float2* DL2 = reinterpret_cast<const float2*>(sm + AREG + MAXE * 8 + ESCD_MAXNE * BT * 16);
                    mbar_wait(recvb + 32, 0);
#pragma unroll
                    for (int j = 0; j < BTW / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++)
                                dv2[4 * j + 2 * h + e] = DL2[(8 * j + 2 * c + e) * BN + r0 + 8 * h];
                }
                named_bar_sync(1, 256);
                if (cw == 0) {
#pragma unroll
                    for (int j = 0; j < BT / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++) {
                                const int idx = (8 * j + 2 * c + e) * PR + r0 + 8 * h;
                                const int k = 4 * j + 2 * h + e;
                                const float p_sum = __fadd_rn(P[idx], acc[k]);
                                P[idx] = __fadd_rn(__fadd_rn(p_sum, dv2[k].x), dv2[k].y);
                            }
                }
            } else {
            if (!ALT || cw == 1) {
                if constexpr (ESCD) {
                    const float2* DL2 = reinterpret_cast<const float2*>(sm + AREG + MAXE * 8 + ESCD_MAXNE * BT * 16);
                    float2 dv2[BTW / 2];
#pragma unroll
                    for (int i = 0; i < BTW / 2; i++) dv2[i] = make_float2(0.f, 0.f);
                    if (dla) {
                        mbar_wait(recvb + 32, 0);
#pragma unroll
                        for (int j = 0; j < BTW / 8; j++)
#pragma unroll
                            for (int h = 0; h < 2; h++)
#pragma unroll
                                for (int e = 0; e < 2; e++)
                                    dv2[4 * j + 2 * h + e] = DL2[(tw0 + 8 * j + 2 * c + e) * BN + r0 + 8 * h];
                    }
#pragma unroll
                    for (int j = 0; j < BTW / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++) {
                                const int k = 4 * j + 2 * h + e;
                                P[(tw0 + 8 * j + 2 * c + e) * PR + r0 + 8 * h] = __fadd_rn(__fadd_rn(acc[k], dv2[k].x), dv2[k].y);
                            }
                } else {
#pragma unroll
                    for (int j = 0; j < BTW / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++)
                                P[(tw0 + 8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
                }
            }
            if (ALT) {
                named_bar_sync(1, 256);
                if (cw == 0) {
#pragma unroll
                    for (int j = 0; j < BT / 8; j++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int e = 0; e < 2; e++)
                                P[(8 * j + 2 * c + e) * PR + r0 + 8 * h] += acc[4 * j + 2 * h + e];
                }
            }
            }
        }
        if (WF == 1 && !(ESCD && ne_c <= ESCD_MAXNE)) {
            named_bar_sync(1, 256);
            mbar_wait(escb, 0);
            const int ne = esc_off[rt * S + ks + 1] - esc_off[rt * S + ks];
            const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
            const __nv_bfloat16* XB = reinterpret_cast<const __nv_bfloat16*>(sm + AREG + MAXE * 8);
            if (BT <= 32) {
                for (int u = ctid; u < ne * BT; u += 256) {
                    const int e = u / BT, t = u % BT;
                    const int2 d = ED[e];
                    const float xv = __bfloat162float(XB[(e * BT + t) * 8 + (d.x & 7)]);
                    atomicAdd(P + t * PR + (d.x >> 16), -3.0517578125e-05f * xv);
                }
                named_bar_sync(1, 256);
                for (int u = ctid; u < ne * BT; u += 256) {
                    const int e = u / BT, t = u % BT;
                    const int2 d = ED[e];
                    const float xv = __bfloat162float(XB[(e * BT + t) * 8 + (d.x & 7)]);
                    atomicAdd(P + t * PR + (d.x >> 16), __int_as_float(d.y) * xv);
                }
            } else if (ctid < BT) {
                const int t = ctid;
                for (int e = 0; e < ne; e++) {
                    const int2 d = ED[e];
                    const float xv = __bfloat162float(XB[(e * BT + t) * 8 + (d.x & 7)]);
                    P[t * PR + (d.x >> 16)] = __fadd_rn(__fadd_rn(P[t * PR + (d.x >> 16)], -3.0517578125e-05f * xv), __int_as_float(d.y) * xv);
                }
            }
        }
    }
    const float4* P4 = reinterpret_cast<const float4*>(P);
    __nv_bfloat16* orow = out + (size_t)rt * BN;
    if (EPR == 1) {
        named_bar_sync(1, 256);
        if (ctid == 0) {
            const unsigned want = *gen_s + 1u;
            while ((int)(ld_acquire_gpu(cnt + 2048 + tile) - want) < 0) { }
        }
        named_bar_sync(1, 256);
        float* of = reinterpret_cast<float*>(outv);
        for (int u = ctid; u < BT * QW; u += 256) {
            const int tg = tt * BT + u / QW;
            if (tg < M) red_add_f4(of + (size_t)tg * N + rt * BN + 4 * (u % QW), P4[(u / QW) * RW + u % QW]);
        }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        return;
    }
    if (CK > 1) {
#if PJ_XCH == 2
      if constexpr (xch_on<BT, CK>()) {
        // [proj-tails] fixed root (see pj_xch.py): ranks 1..CK-1 st.async-push their unpadded fp32 tile into rank 0's
        // receive slot and leave; rank 0 waits for CK-1 tiles on its mbarrier, adds, stores the whole output tile.
        // No cluster barrier, no atomics. Slots live in their own smem region (a push may land during rank 0's mainloop).
        named_bar_sync(1, 256);                               // P (escapes applied) complete
        if (tbuf && ctid == 0) tbuf[cta * 8 + 5] = gtimer();
        cluster_wait_acq();                                   // peers' mbarriers initialised (arrive at kernel start)
        const unsigned zr = cluster_ctarank();
        constexpr unsigned SLOTOFF = (unsigned)BAROFF + 2u * MAXST * 8u + 48u;
        constexpr int PBX = BT * BN * 4;                      // pushed tile: unpadded [BT][BN] fp32
        if (zr != 0) {
            const unsigned dst = mapa_u32(base + SLOTOFF + (unsigned)((zr - 1) * PBX), 0u);
            const unsigned bar = mapa_u32(recvb, 0u);
            for (int u = ctid; u < BT * QW; u += 256) st_async_f4(dst + 16u * u, P4[(u / QW) * RW + u % QW], bar);
            if (tbuf && ctid == 0) { tbuf[cta * 8 + 3] = 0; tbuf[cta * 8 + 4] = gtimer(); }
            return;                                           // nothing is ever written into this CTA's smem
        }
        if (ctid == 0) mbar_expect_tx(recvb, (unsigned)((CK - 1) * PBX));
        constexpr int NP4 = (BT * QW + 255) / 256;
        float4 vp[NP4];
#pragma unroll
        for (int q = 0; q < NP4; q++) {
            const int u = ctid + 256 * q;
            if (u < BT * QW) vp[q] = P4[(u / QW) * RW + u % QW];
        }
        mbar_wait_cl(recvb, 0);
        if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = gtimer();
        const float4* slots = reinterpret_cast<const float4*>(sm + SLOTOFF);
#pragma unroll
        for (int q = 0; q < NP4; q++) {
            const int u = ctid + 256 * q;
            if (u < BT * QW) {
                float4 v = vp[q];
#pragma unroll
                for (int r = 1; r < CK; r++) v = f4add(v, slots[(r - 1) * (BT * QW) + u]);
                const int tg = tt * BT + u / QW;
                if (tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(v, wscale));
            }
        }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        return;
      }
#elif PJ_XCH == 1
      if constexpr (xch_on<BT, CK>()) {
        // [proj-tails] push + last arriver (see pj_xch.py). Counter word per tile: byte lane r = rank r arrived (0 / 1).
        // Receive slots live in their own smem region (after the barrier words): a push lands while the receiver may
        // still be streaming through its ring or reading its escape boxes.
        named_bar_sync(1, 256);                               // P (escapes applied) complete
        if (tbuf && ctid == 0) tbuf[cta * 8 + 5] = gtimer();
        cluster_wait_acq();                                   // peers' mbarriers initialised (arrive at kernel start)
        const unsigned zr = cluster_ctarank();
        constexpr unsigned SLOTOFF = (unsigned)BAROFF + 2u * MAXST * 8u + 48u;
        unsigned* xw = reinterpret_cast<unsigned*>(sm + BAROFF + 2 * MAXST * 8 + 24);
        if (ctid == 0) *xw = atom_add_acqrel_gpu(cnt + tile, 1u << (8 * zr));
        named_bar_sync(1, 256);
        const unsigned old = *xw;
        int narr = 0;
#pragma unroll
        for (int r = 0; r < CK; r++) narr += (int)((old >> (8 * r)) & 0xFFu);
        constexpr int PBX = BT * BN * 4;                      // pushed tile: unpadded [BT][BN] fp32
        const float4* slots = reinterpret_cast<const float4*>(sm + SLOTOFF);
        if (narr == CK - 1) {
            if (ctid == 0) {
                *reinterpret_cast<volatile unsigned*>(cnt + tile) = 0u;    // every rank's add is in: reset for the next call
                mbar_expect_tx(recvb, (unsigned)((CK - 1) * PBX));
            }
            mbar_wait_cl(recvb, 0);
            if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = gtimer();
            for (int u = ctid; u < BT * QW; u += 256) {
                float4 v = P4[(u / QW) * RW + u % QW];
#pragma unroll
                for (int r = 0; r < CK; r++)
                    if (r != (int)zr) v = f4add(v, slots[r * (BT * QW) + u]);
                const int tg = tt * BT + u / QW;
                if (tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(v, wscale));
            }
        } else {
            // push my tile into slot zr of every rank that had not arrived; those ranks wait for narr pushes before leaving
            for (int r = 0; r < CK; r++) {
                if (r == (int)zr || ((old >> (8 * r)) & 0xFFu)) continue;
                const unsigned dst = mapa_u32(base + SLOTOFF + (unsigned)(zr * PBX), (unsigned)r);
                const unsigned bar = mapa_u32(recvb, (unsigned)r);
                for (int u = ctid; u < BT * QW; u += 256) st_async_f4(dst + 16u * u, P4[(u / QW) * RW + u % QW], bar);
            }
            if (narr) {
                if (ctid == 0) mbar_expect_tx(recvb, (unsigned)(narr * PBX));
                mbar_wait_cl(recvb, 0);
            }
            if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = 0;
        }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        return;
      }
#endif
        // DSMEM pull: CTA z-rank r reduces tokens [r*BT/CK, (r+1)*BT/CK) from every CTA's partial tile, all
        // remote loads of a batch issued before any add (a load->add chain stalls the in-order warp per load).
        // Measured equal to a bulk smem->smem push (one copy per peer): DSMEM moves ~35 GB/s per SM either way.
        if (tbuf && ctid == 0) tbuf[cta * 8 + 5] = gtimer();
        cluster_sync_all();                                   // every CTA's partial tile is in its smem
        if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = gtimer();
        const unsigned zr = cluster_ctarank();
        const int ta = (int)zr * BT / CK, tb = ((int)zr + 1) * BT / CK;
        constexpr int MAXU = (((BT + CK - 1) / CK) * QW + 255) / 256;
        constexpr int UB = MAXU < 8 ? MAXU : 8;               // units per load batch (all loads, then adds)
        float4 v[MAXU];
#pragma unroll
        for (int j0 = 0; j0 < MAXU; j0 += UB) {
            float4 w[CK][UB];
#pragma unroll
            for (int j = j0; j < j0 + UB && j < MAXU; j++) {
                const int u = ctid + j * 256;
                const unsigned off = base + (unsigned)(((ta + u / QW) * RW + u % QW) * 16);
#pragma unroll
                for (int r = 0; r < CK; r++)
                    w[r][j - j0] = (u < (tb - ta) * QW) ? ld_cluster_f4(mapa_u32(off, (unsigned)r))
                                                         : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (int j = j0; j < j0 + UB && j < MAXU; j++) {
                v[j] = w[0][j - j0];
#pragma unroll
                for (int r = 1; r < CK; r++) v[j] = f4add(v[j], w[r][j - j0]);
            }
        }
#pragma unroll
        for (int j = 0; j < MAXU; j++) {
            const int u = ctid + j * 256;
            const int tg = tt * BT + ta + u / QW;
            if (u < (tb - ta) * QW && tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(v[j], wscale));
        }
        cluster_sync_all();                                   // peers finished reading this CTA's smem
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        return;
    }
    named_bar_sync(1, 256);
    if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = gtimer();
    if (SK == 1) {
        for (int u = ctid; u < BT * QW; u += 256) {
            const int tg = tt * BT + u / QW;
            if (tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(P4[(u / QW) * RW + u % QW], wscale));
        }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        return;
    }
    // global split-K exchange
    const int ta = ks * BT / SK, tb = (ks + 1) * BT / SK;
    constexpr int MAXU = (((BT + SK - 1) / SK) * QW + 255) / 256;
    float4 v[MAXU];
#pragma unroll
    for (int j = 0; j < MAXU; j++) {
        const int u = ctid + j * 256;
        v[j] = (u < (tb - ta) * QW) ? P4[(ta + u / QW) * RW + u % QW] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4* wsl = reinterpret_cast<float4*>(ws) + (size_t)(tile * SK + ks) * (BT * QW);
#pragma unroll 4
    for (int u = ctid; u < BT * QW; u += 256) {
        const int t = u / QW;
        if (t < ta || t >= tb) __stcg(wsl + u, P4[t * RW + u % QW]);
    }
    named_bar_sync(1, 256);
    if (ctid == 0) {
        const unsigned old = atom_add_release_gpu(cnt + tile, 1u);
        const unsigned target = old - old % (unsigned)SK + (unsigned)SK;
        while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
    }
    named_bar_sync(1, 256);
    const float4* w0 = reinterpret_cast<const float4*>(ws) + (size_t)tile * SK * (BT * QW);
    float4 w[SK > 1 ? SK - 1 : 1][MAXU];
#pragma unroll
    for (int r = 0; r < SK - 1; r++) {
        const int rr = r < ks ? r : r + 1;
#pragma unroll
        for (int j = 0; j < MAXU; j++) {
            const int u = ctid + j * 256;
            w[r][j] = (u < (tb - ta) * QW) ? __ldcg(w0 + (size_t)rr * (BT * QW) + ta * QW + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
#pragma unroll
    for (int r = 0; r < SK - 1; r++)
#pragma unroll
        for (int j = 0; j < MAXU; j++) v[j] = f4add(v[j], w[r][j]);
#pragma unroll
    for (int j = 0; j < MAXU; j++) {
        const int u = ctid + j * 256;
        const int tg = tt * BT + ta + u / QW;
        if (u < (tb - ta) * QW && tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(v[j], wscale));
    }
    if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
}

}  // namespace pj

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>

static PFN_cuTensorMapEncodeTiled_v12000 pj_encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 f = nullptr;
    if (!f) {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
        TORCH_CHECK(p != nullptr, "pj: cuTensorMapEncodeTiled unavailable");
        f = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    }
    return f;
}

// wp: packed W [N/BN, KW/64, BN, 8, 8] bf16 (KW = K, or 2K for the router's hi | lo); x [M, K] bf16;
// out [M, N]: bf16 (EPI 0) or fp32 (EPI 1)
template <int BT, int BN, int KPS, int CK, int SK, int EPI, int WF, int TS, bool HAS_SUB = false>
static void pj_run(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& ws,
                   torch::Tensor& cnt, const torch::Tensor& erk, const torch::Tensor& ew, const torch::Tensor& eoff,
                   double wscale) {
    const int M = (int)x.size(0), KX = (int)x.size(1), N = (int)out.size(1);
    const int NKT = (int)wp.size(1), NKX = KX / 64;
    TORCH_CHECK(N % BN == 0 && KX % 64 == 0 && NKT % KPS == 0 && (NKT / KPS) >= CK * SK, "pj: shape");
    TORCH_CHECK(EPI >= 1 ? NKT == 2 * NKX : NKT == NKX, "pj: K");
    TORCH_CHECK(EPI >= 1 || SK == 1 || (size_t)(N / BN) * ((M + BT - 1) / BT) * SK * BT * BN <= (size_t)ws.numel(),
                "pj: ws");
    TORCH_CHECK((SK == 1 && EPI == 0) || (N / BN) * ((M + BT - 1) / BT) <= 2048, "pj: cnt");
    CUtensorMap tm, tme;
    cuuint64_t gdim[2] = {(cuuint64_t)KX, (cuuint64_t)M};
    cuuint64_t gstr[1] = {(cuuint64_t)KX * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)BT};
    cuuint32_t es[2] = {1, 1};
    CUresult r = pj_encode_fn()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, box, es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "pj: tensor map encode failed ", (int)r);
    tme = tm;
    if (WF == 1) {   // escape x boxes [BT tokens][8 k] (no swizzle)
        cuuint32_t boxe[2] = {8, (cuuint32_t)BT};
        r = pj_encode_fn()(&tme, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, boxe, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                           CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        TORCH_CHECK(r == CUDA_SUCCESS, "pj: escape tensor map encode failed ", (int)r);
    }
    TORCH_CHECK(WF == 0 || eoff.numel() == (N / BN) * CK * SK + 1, "pj: escape offsets");
    auto fn = pj::pj_gemm<BT, BN, KPS, CK, SK, 0, EPI, WF, TS, HAS_SUB>;
    constexpr int smem = pj::smem_bytes<BT, BN, KPS, CK, WF, (EPI == 2 ? 1 : KPS)>();
    static bool set = false;
    if (!set) {
        TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                    "pj: smem attribute");
        set = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(N / BN, (M + BT - 1) / BT, CK * SK);
    cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = CK;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, fn, tm, tme, (const char*)wp.data_ptr(), out.data_ptr(),
                                             ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(), M, N, NKT, NKX,
                                             (unsigned long long*)nullptr, erk.data_ptr<int>(), ew.data_ptr<float>(),
                                             eoff.data_ptr<int>(), (float)wscale, 0x87878787u, 0x38383838u,
                                             (const __nv_bfloat16*)x.data_ptr());
    TORCH_CHECK(e == cudaSuccess, "pj: launch failed ", cudaGetErrorString(e));
}

void pj_launch(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
               torch::Tensor erk, torch::Tensor ew, torch::Tensor eoff, double wscale, int64_t cfg_id) {
    switch (cfg_id) {
        case 0: pj_run<16, 64, 1, 1, 32, 1, 0, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 1: pj_run<16, 64, 4, 2, 1, 0, 1, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 2: pj_run<16, 64, 2, 3, 1, 0, 1, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 3: pj_run<16, 64, 4, 1, 1, 0, 1, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 4: pj_run<32, 64, 2, 2, 1, 0, 1, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 5: pj_run<32, 64, 2, 3, 1, 0, 1, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 6: pj_run<32, 64, 2, 1, 16, 1, 0, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 7: pj_run<32, 64, 2, 1, 1, 0, 1, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 8: pj_run<128, 64, 2, 2, 1, 0, 0, 1>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 9: pj_run<128, 64, 2, 3, 1, 0, 0, 1>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 10: pj_run<128, 64, 2, 1, 32, 1, 0, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 11: pj_run<64, 64, 2, 1, 8, 2, 0, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 101: pj_run<16, 64, 4, 2, 1, 0, 1, 0, true>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 102: pj_run<16, 64, 2, 3, 1, 0, 1, 0, true>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 103: pj_run<16, 64, 4, 1, 1, 0, 1, 0, true>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 104: pj_run<32, 64, 2, 2, 1, 0, 1, 0, true>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 105: pj_run<32, 64, 2, 3, 1, 0, 1, 0, true>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        case 107: pj_run<32, 64, 2, 1, 1, 0, 1, 0, true>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
        default: TORCH_CHECK(false, "pj: unknown cfg ", cfg_id);
    }
}
'''

_PJ_CPP = 'void pj_launch(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, torch::Tensor erk, torch::Tensor ew, torch::Tensor eoff, double wscale, int64_t cfg_id);\n'

_pj_ext = _LvExt(
    name="okc_pj_w13_w14p",
    cpp_sources=[_PJ_CPP],
    cuda_sources=[_PJ_SRC],
    functions=["pj_launch"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
    verbose=False,
)
_PJ_CFGS = [(16, 64, 1, 1, 32, 1, 0, 0), (16, 64, 4, 2, 1, 0, 1, 0), (16, 64, 2, 3, 1, 0, 1, 0), (16, 64, 4, 1, 1, 0, 1, 0), (32, 64, 2, 2, 1, 0, 1, 0), (32, 64, 2, 3, 1, 0, 1, 0), (32, 64, 2, 1, 16, 1, 0, 0), (32, 64, 2, 1, 1, 0, 1, 0), (128, 64, 2, 2, 1, 0, 0, 1), (128, 64, 2, 3, 1, 0, 0, 1), (128, 64, 2, 1, 32, 1, 0, 0), (64, 64, 2, 1, 8, 2, 0, 0)]                 # cfg id -> (BT, BN, KPS, CK, SK, EPI, WF, TS)
_PJ_TABLE = {8: {'router': 0}, 16: {'pooler': 1, 'qkv_gate': 2, 'router': 0, 'unpooler': 3}, 32: {'pooler': 4, 'qkv_gate': 5, 'router': 6, 'unpooler': 7}, 128: {'pooler': 8, 'qkv_gate': 9, 'router': 10}, 256: {'router': 11}}               # m bucket -> {layer: cfg id}
_PJ_CNT = 4096                       # per cfg id: [0, 2048) arrival counters, [2048, 4096) router zero flags
_PJ_MAX_CTAS = 132                   # SK > 1 spins on peers of the same tile: every CTA must be co-resident


def _pj_bucket(m):
    return (1 if m == 1 else 8 if 2 <= m <= 8 else 16 if 9 <= m <= 16 else 32 if 17 <= m <= 32
            else 128 if 33 <= m <= 128 else 256 if 129 <= m <= 256 else None)


def _pj_swz(bn, device):
    """[bn, 8] index: physical 16 B chunk p of row r holds logical chunk p ^ (r & 7) (and vice versa)."""
    return torch.arange(8, device=device).view(1, 8) ^ (torch.arange(bn, device=device).view(bn, 1) & 7)


def _pj_pack(w, bn):
    """W [N, K] bf16 -> [N/bn, K/64, bn, 8 chunks (SW128 swizzled), 8] (pure permutation), or None."""
    N, K = w.shape
    if N % bn or K % 64 or w.dtype != torch.bfloat16:
        return None
    nt, nk = N // bn, K // 64
    idx = _pj_swz(bn, w.device).view(1, 1, bn, 8, 1).expand(nt, nk, bn, 8, 8)
    pk = torch.gather(w.contiguous().view(nt, bn, nk, 8, 8).permute(0, 2, 1, 3, 4), 3, idx).contiguous()
    back = torch.gather(pk, 3, idx).permute(0, 2, 1, 3, 4).reshape(N, K)
    return pk if torch.equal(back, w) else None


def _pj12_pack(w, bn):
    """W bf16 [N, K] -> (g12 natural-order words regrouped [N/bn, K/64, bn/16, 3, 32, 4] int32, enc), or None."""
    N, K = w.shape
    if N % bn or K % 64 or w.dtype != torch.bfloat16:
        return None
    enc = _g12c.encode(w, natural=True)
    if not torch.equal(_g12c.decode_ref(enc), w):
        return None
    pk = enc["packed"].view(N // bn, bn // 16, K // 64, 3, 32, 4).permute(0, 2, 1, 3, 4, 5).contiguous()
    return pk, enc


def _pj12_escapes(enc, bn, s, kps):
    """Per-CTA escape lists for a split of s CTAs over K (stage boundaries exactly as the kernel's):
    (row_local << 16 | k) int32, w (2^ks-scaled) fp32, offsets [(N/bn)*s + 1] int32, worst count."""
    N, K = enc["N"], enc["K"]
    rc, wv = enc["esc_rc"], enc["esc_w"]
    dev = enc["packed"].device
    nstg = (K // 64) // kps
    sb = torch.tensor([nstg * i // s for i in range(s + 1)], device=dev)
    rb = rc[:, 0] // bn
    ksi = torch.searchsorted(sb, (rc[:, 1] // 64) // kps, right=True) - 1
    key = rb * s + ksi
    order = torch.argsort(key * K + rc[:, 1])
    rk = (((rc[:, 0] - rb * bn) << 16) | rc[:, 1])[order].to(torch.int32).contiguous()
    ew = wv[order].float().contiguous()
    cnt = torch.bincount(key, minlength=(N // bn) * s)
    off = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), torch.cumsum(cnt, 0)]).to(torch.int32)
    return rk, ew, off.contiguous(), int(cnt.max()) if len(cnt) else 0


def _pj12_maxe(bt):
    """pj_gen5 maxe_for<BT>: escapes per CTA held in smem (an x box [BT][8] each)."""
    return 64 if bt <= 32 else 48 if bt <= 64 else 32


def prepare(weights):
    state = _v10.prepare(weights)
    dev = state["pooler"].device
    if torch.cuda.get_device_properties(dev).multi_processor_count < _PJ_MAX_CTAS:
        return state                     # pj grids assume 132 co-resident CTAs
    need = {}
    for tab in _PJ_TABLE.values():
        for layer, cid in tab.items():
            if _PJ_CFGS[cid][6] == 0:
                need.setdefault(layer, set()).add((_PJ_CFGS[cid][1], _PJ_CFGS[cid][5]))
    for b, tab in _PJ_TABLE.items():          # 12-bit layers: packed W per BN + escape lists per cfg
        for layer, cid in tab.items():
            bt, bn, kps, ck, sk, epi, wf, ts = _PJ_CFGS[cid]
            if wf != 1:
                continue
            key = "pj12_%d_%s" % (bn, layer)
            if key not in state:
                r = _pj12_pack(state[layer], bn)
                if r is None:
                    continue
                state[key], state["pj12enc_%d_%s" % (bn, layer)] = r
            enc = state["pj12enc_%d_%s" % (bn, layer)]
            rk, ew, off, worst = _pj12_escapes(enc, bn, ck * sk, kps)
            if worst <= _pj12_maxe(bt):
                has_sub = bool(
                    (ew.numel() > 0)
                    and (
                        ((ew != 0.0) & ((ew.abs() < 4.6566128730773926e-10) | (ew.abs() >= 256.0))).any().item()
                        or ((state[layer] != 0) & (state[layer].abs() < 1.1754943508222875e-38)).any().item()
                    )
                )
                state["pj12e_%d_%s" % (cid, layer)] = (rk, ew, off, 2.0 ** -enc["ks"], has_sub)
    for k in [k for k in state if k.startswith("pj12enc_")]:
        del state[k]
    state["pj_dummy_i"] = torch.zeros(2, dtype=torch.int32, device=dev)
    state["pj_dummy_f"] = torch.zeros(2, dtype=torch.float32, device=dev)
    for layer, bns in need.items():
        for bn, epi in sorted(bns):
            if layer == "router":
                w = weights["router"].to(dev).float()
                hi = w.to(torch.bfloat16)
                lo = (w - hi.float()).to(torch.bfloat16)
                if epi == 2:            # (hi k-tile, lo k-tile) pairs: one stage shares its x tile
                    nk = hi.shape[1] // 64
                    src = torch.stack([hi.view(-1, nk, 64), lo.view(-1, nk, 64)], dim=2).reshape(hi.shape[0], -1)
                else:                   # hi | lo stacked along K
                    src = torch.cat([hi, lo], dim=1)
                src = src.contiguous()
            else:
                src = state[layer]
            pk = _pj_pack(src, bn)
            if pk is not None:
                state["pj%d_%s_e%d" % (bn, layer, epi)] = pk
    wsn = 64
    for b, tab in _PJ_TABLE.items():
        for layer, cid in tab.items():
            bt, bn, kps, ck, sk, epi, wf, ts = _PJ_CFGS[cid]
            if sk > 1 and epi == 0:
                n = state[layer].shape[0]
                wsn = max(wsn, (n // bn) * ((b + bt - 1) // bt) * sk * bt * bn)
    state["pj_ws"] = torch.empty(wsn, dtype=torch.float32, device=dev)
    state["pj_cnt"] = torch.zeros(len(_PJ_CFGS) * _PJ_CNT, dtype=torch.int32, device=dev)
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    b = _pj_bucket(m)
    cid = _PJ_TABLE.get(b, {}).get(layer) if b is not None else None
    if cid is not None:
        bt, bn, kps, ck, sk, epi, wf, ts = _PJ_CFGS[cid]
        esc = state.get("pj12e_%d_%s" % (cid, layer)) if wf == 1 else None
        wp = (state.get("pj%d_%s_e%d" % (bn, layer, epi)) if wf == 0
              else (state.get("pj12_%d_%s" % (bn, layer)) if esc else None))
        x = data["x"]
        ctas = (n // bn) * ((m + bt - 1) // bt) * ck * sk
        kw = k * (2 if epi >= 1 else 1)
        if (wp is not None and "pj_ws" in state and x.is_contiguous() and x.dtype == torch.bfloat16
                and x.data_ptr() % 16 == 0 and x.shape[0] == m and x.shape[1] == k
                and n % bn == 0 and n <= wp.shape[0] * bn and kw == wp.shape[1] * 64
                and (kw // 64 // kps) >= ck * sk and ((sk == 1 and epi == 0) or ctas <= _PJ_MAX_CTAS)):
            out = torch.empty((m, n), dtype=torch.float32 if epi >= 1 else torch.bfloat16, device=x.device)
            if esc is not None:
                erk, ew, eoff, wsc, has_sub = esc
                launch_cid = cid + (100 if has_sub else 0)
            else:
                erk, ew, eoff, wsc = state["pj_dummy_i"], state["pj_dummy_f"], state["pj_dummy_i"], 1.0
                launch_cid = cid
            _pj_ext.pj_launch(x, wp, out, state["pj_ws"], state["pj_cnt"][cid * _PJ_CNT:(cid + 1) * _PJ_CNT],
                              erk, ew, eoff, wsc, launch_cid)
            return out
    return _v10.kernel_fn(data, state)

# ===================================================================================================
# [proj-router] router layer (make_router_layer.py; LOG "[proj-router]"): one kernel per m bucket, no memset node.
# out[m, 256] fp32 = x @ W^T for the FP32 router weight W, fp32 accumulation, fp32 output.
#   m == 1: r1_k, the FP32 weight as given (exact fp32 FFMA, x bf16 -> fp32 exactly); one expert per CTA over the
#     whole K (W row + x row by bulk copies issued at entry), warp shuffles + an 8-warp fold, plain fp32 stores.
#     No split-K, so no zeroing, counters or atomics.
#   m 2..256: rwg_k, W as its BF16 hi + lo pair (hi = bf16(W), lo = bf16(W - hi): the rule's allowed split) with both
#     products accumulated into ONE fp32 accumulator. Swap-AB SS-wgmma (experts = wgmma M, tokens = N), CTA tile 64
#     experts x T tokens, a TMA producer warp (W hi | lo tiles prepacked SW128, one bulk copy per k-tile; x by a TMA
#     tensor map), the hi and lo wgmmas read the same x tile. Split-K over S CTAs (grid z) by red.global.add.v4 into
#     the output, which the ks == 0 CTA zeroes at kernel start and publishes with a per-tile generation flag (arrival
#     counters, never reset).
#   m > 256 and anything unexpected falls through to the previous layer unchanged.
# J6 (when _RT_G12R is non-empty): the base's own g12 12-bit GEMV / GEMM kernels (gemv_k m = 1, gemm_k m 2..8; device
#   code copied verbatim into this extension) at retuned (KS, SPW, U) per layer, on the base's packed planes and escape
#   lists (state["g12_<layer>"]); the base compiles only its own configs. Q = 1 selects gemv_kq / gemm_kq: the same
#   math with the escape entries loaded at entry and their x values gathered after the main loop (L1 hits), so no
#   dependent global chain waits behind the CTA's own W stream.
import types as _rt_types

_rt_prev = _rt_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)

_RT_SRC = r'''// [proj-router] router kernels as submitted (the measured MODE 0 paths of router_wg.cuh, experiment switches removed).
// out[M, 256] fp32 = x[M, 8192] bf16 @ W^T for the FP32 router weight W [256, 8192]:
//   r1_k  (M == 1): W as given, exact fp32 FFMA, one expert per CTA over the whole K, no split-K.
//   rwg_k (M >= 2): W as its BF16 hi + lo pair (hi = bf16(W), lo = bf16(W - hi)), both products accumulated into one
//                   fp32 accumulator by SS-wgmma; split-K by red.global.add.v4 into an output zeroed in-kernel.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace rt {
#define DINL __device__ __forceinline__

DINL unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void bulk_g2s(unsigned dst, const void* src, unsigned bytes, unsigned bar, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DINL void bulk_g2s_nohint(unsigned dst, const void* src, unsigned bytes, unsigned bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DINL void tma_2d(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DINL uint64_t policy_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
DINL void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL void red_add_f4(float* p, float4 v) {
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DINL void st_release_gpu(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DINL unsigned ld_acquire_gpu(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
DINL uint4 lds128(unsigned addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}
DINL void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// CUTLASS warpgroup_fence_operand: keep accumulator reads/writes on the right side of the wgmma fence / waits
template <int NR> DINL void wg_fence_acc(float* acc) {
#pragma unroll
    for (int i = 0; i < NR; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
}
// K-major SW128 smem descriptor: start >> 4, LBO 1 (unused when swizzled), SBO 1024 B (8-row group pitch), 128B mode
DINL uint64_t desc_sw128(unsigned saddr) {
    return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
DINL void wgmma_n8(float* d, uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\nwgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "l"(da), "l"(db), "r"(1));
}
DINL void wgmma_n16(float* d, uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "l"(da), "l"(db), "r"(1));
}
DINL void wgmma_n32(float* d, uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(da), "l"(db), "r"(1));
}
DINL void wgmma_n64(float* d, uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(1));
}
DINL void wgmma_n128(float* d, uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db), "r"(1));
}
DINL void wgmma_n256(float* d, uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "l"(da), "l"(db), "r"(1));
}
template <int NT> DINL void wgmma_nt(float* d, uint64_t da, uint64_t db) {
    if constexpr (NT == 256) wgmma_n256(d, da, db);
    else if constexpr (NT == 128) wgmma_n128(d, da, db);
    else if constexpr (NT == 64) wgmma_n64(d, da, db);
    else if constexpr (NT == 32) wgmma_n32(d, da, db);
    else if constexpr (NT == 16) wgmma_n16(d, da, db);
    else wgmma_n8(d, da, db);
}

constexpr int RNE = 256;            // experts
constexpr int RK = 8192;            // hidden
constexpr int NKT = RK / 64;        // 64-wide k-tiles
constexpr int PADF = 4;             // fp32 partial tile row pad (conflict-free fragment stores)
constexpr int RING_MAX = 200704;    // ring budget (bytes)
constexpr int CNT_FLAG = 1024;      // per-config counter block: [0, 1024) arrivals per tile, [1024, 2048) zero flags

template <int T> __host__ __device__ constexpr int wg_sst() { return 16384 + T * 128; }
template <int T, int S> __host__ __device__ constexpr int wg_nst() {
    return (NKT / S) * wg_sst<T>() <= RING_MAX ? NKT / S : RING_MAX / wg_sst<T>();
}
template <int T> __host__ __device__ constexpr int wg_part() { return T * (64 + PADF) * 4; }
template <int T, int S> __host__ __device__ constexpr int wg_baroff() {
    return wg_nst<T, S>() * wg_sst<T>() > wg_part<T>() ? wg_nst<T, S>() * wg_sst<T>() : wg_part<T>();
}
template <int T, int S> __host__ __device__ constexpr int wg_smem() { return wg_baroff<T, S>() + 512 + 1024; }

// M >= 2: swap-AB SS-wgmma, experts = wgmma M (64 per CTA), tokens = N (T per CTA, 8..256).
// CTA = producer warpgroup (warp 0 issues every copy; warps 1-3 run the zero / flag protocol) + 1 consumer warpgroup.
// Per k-tile stage: W hi | lo tiles (64 experts x 64 k each, prepacked SW128, one 16 KB bulk copy) + x [T, 64] by the
// TMA tensor map tmx; the hi and lo wgmmas read the same x tile and accumulate into one fp32 accumulator.
// Split-K over S CTAs (grid z): each CTA's fp32 partial tile goes through smem to red.global.add.v4 into the output.
// The ks == 0 CTA's warps 1-3 zero the tile at kernel start and publish (st.release after a named barrier) the
// tile's generation + 1; every CTA takes its generation from its arrival count (cnt[tile], never reset) and polls the
// flag during the mainloop, so the consumers' red.adds are ordered after the zeroing. All CTAs must be co-resident.
// wp layout: [4 (64-expert tile)][128 (k-tile)][2 (hi, lo)][64 rows][64] bf16, chunk c of row r at c ^ (r & 7).
template <int T, int S>
__global__ void __launch_bounds__(256, 1) rwg_k(const __grid_constant__ CUtensorMap tmx, const char* __restrict__ wp,
                                               float* __restrict__ out, unsigned* __restrict__ cnt, int M) {
    constexpr int E = 64, WSB = 16384;
    constexpr int SST = wg_sst<T>();
    constexpr int NST = wg_nst<T, S>();
    constexpr int KTS = NKT / S;                    // k-tiles per CTA
    constexpr int BAROFF = wg_baroff<T, S>();
    constexpr int PR = E + PADF, RW = PR / 4, QW = E / 4;
    static_assert(NKT % S == 0 && NST >= 1 && NST <= 32, "S");
    static_assert(T == 8 || T == 16 || T == 32 || T == 64 || T == 128 || T == 256, "T");
    extern __shared__ char smem_raw[];
    const unsigned sraw = smem_u32(smem_raw);
    const unsigned base = (sraw + 1023u) & ~1023u;
    char* sm = smem_raw + (base - sraw);
    const unsigned fullb = base + BAROFF, emptyb = fullb + 8 * 32;
    unsigned* gen_s = reinterpret_cast<unsigned*>(sm + BAROFF + 8 * 64);
    const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
    const int et = blockIdx.x, tt = blockIdx.y, ks = blockIdx.z;
    const int tile = tt * gridDim.x + et;
    if (tid == 0) {
        for (int s = 0; s < NST; s++) {
            mbar_init(fullb + 8 * s, 1);
            mbar_init(emptyb + 8 * s, 4);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (wg == 0) {
        if (tid == 0) {
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmx) : "memory");
            const uint64_t pol = policy_evict_first();
            const char* wsrc = wp + ((size_t)et * NKT + (size_t)ks * KTS) * WSB;
            int s = 0;
            unsigned ph = 0;
            for (int i = 0; i < KTS; i++) {
                if (i >= NST) mbar_wait(emptyb + 8 * s, ph ^ 1);
                const unsigned st = base + s * SST, fb = fullb + 8 * s;
                mbar_expect_tx(fb, SST);
                if constexpr (T == 64 && S == 8) {
                    if (gridDim.y > 1) bulk_g2s_nohint(st, wsrc + (size_t)i * WSB, WSB, fb);
                    else bulk_g2s(st, wsrc + (size_t)i * WSB, WSB, fb, pol);
                } else {
                    bulk_g2s(st, wsrc + (size_t)i * WSB, WSB, fb, pol);
                }
                tma_2d(st + WSB, &tmx, (ks * KTS + i) * 64, tt * T, fb);
                if (++s == NST) { s = 0; ph ^= 1; }
            }
        } else if (tid >= 32) {
            if (tid == 32) *gen_s = atomicAdd(cnt + tile, 1u) / (unsigned)S;   // this call's generation
            named_bar_sync(2, 96);
            const unsigned g = *gen_s;
            if (ks == 0) {
                const int rows = min(T, M - tt * T);
                for (int u = tid - 32; u < rows * QW; u += 96)
                    *reinterpret_cast<float4*>(out + (size_t)(tt * T + u / QW) * RNE + et * E + 4 * (u % QW)) =
                        make_float4(0.f, 0.f, 0.f, 0.f);
                named_bar_sync(2, 96);                 // orders every warp's zero stores before the release
                if (tid == 32) st_release_gpu(cnt + CNT_FLAG + tile, g + 1u);
            }
            if (tid == 32) {
                while ((int)(ld_acquire_gpu(cnt + CNT_FLAG + tile) - (g + 1u)) < 0) { }
            }
            named_bar_arrive(3, 96 + 128);             // consumers sync on barrier 3 before their red.adds
        }
        return;
    }

    const int ctid = tid - 128;
    float acc[T / 2];
#pragma unroll
    for (int i = 0; i < T / 2; i++) acc[i] = 0.f;
    wg_fence_acc<T / 2>(acc);
    {
        int ps = -1;
        for (int i = 0; i < KTS; i++) {
            const int s = i % NST;
            mbar_wait(fullb + 8 * s, (unsigned)(i / NST) & 1u);
            const unsigned st = base + s * SST;
            wg_fence();
            wg_fence_acc<T / 2>(acc);
#pragma unroll
            for (int q = 0; q < 4; q++)
                wgmma_nt<T>(acc, desc_sw128(st + q * 32), desc_sw128(st + WSB + q * 32));          // hi
#pragma unroll
            for (int q = 0; q < 4; q++)
                wgmma_nt<T>(acc, desc_sw128(st + 8192 + q * 32), desc_sw128(st + WSB + q * 32));   // lo
            wg_commit();
            wg_wait<1>();
            wg_fence_acc<T / 2>(acc);
            if (ps >= 0 && lane == 0) mbar_arrive(emptyb + 8 * ps);
            ps = s;
        }
        wg_wait<0>();
        wg_fence_acc<T / 2>(acc);
    }
    named_bar_sync(1, 128);                            // every consumer is done reading the ring
    float* P = reinterpret_cast<float*>(sm);           // partial tile P[token][expert], row pitch PR (fp32: the
    {                                                  // accumulators are stored, never converted, before the wait)
        const int r0 = ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
#pragma unroll
        for (int j = 0; j < T / 8; j++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int e = 0; e < 2; e++)
                    P[(8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
    }
    named_bar_sync(3, 96 + 128);                       // partial tile written + the output tile is zeroed
    const float4* P4 = reinterpret_cast<const float4*>(P);
    const int rows = min(T, M - tt * T);
    for (int u = ctid; u < rows * QW; u += 128)
        red_add_f4(out + (size_t)(tt * T + u / QW) * RNE + et * E + 4 * (u % QW), P4[(u / QW) * RW + u % QW]);
}

DINL unsigned atom_add_release_gpu(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

template <int T, int S>
__global__ void __launch_bounds__(256, 1) rwg2_k(const __grid_constant__ CUtensorMap tmx, const char* __restrict__ wp,
                                                 float* __restrict__ out, unsigned* __restrict__ cnt, int M) {
    constexpr int E = 64, WSB = 16384;
    constexpr int SST = wg_sst<T>();
    constexpr int NST = wg_nst<T, S>();
    constexpr int KTS = NKT / S;
    constexpr int BAROFF = wg_baroff<T, S>();
    constexpr int PR = E + PADF, RW = PR / 4, QW = E / 4;
    static_assert(NKT % S == 0 && NST >= 1 && NST <= 32, "S");
    static_assert(T == 8 || T == 16 || T == 32 || T == 64 || T == 128 || T == 256, "T");
    extern __shared__ __align__(1024) char smem_raw[];
    const unsigned sraw = smem_u32(smem_raw);
    const unsigned base = (sraw + 1023u) & ~1023u;
    char* sm = smem_raw + (base - sraw);
    const unsigned fullb = base + BAROFF, emptyb = fullb + 8 * 32;
    const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
    const int et = blockIdx.x, tt = blockIdx.y, ks = blockIdx.z;
    const int tile = tt * gridDim.x + et;
    if (tid == 0) {
        for (int s = 0; s < NST; s++) {
            mbar_init(fullb + 8 * s, 1);
            mbar_init(emptyb + 8 * s, 4);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (wg == 0) {
        if (tid == 0) {
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmx) : "memory");
            const uint64_t pol = policy_evict_first();
            const char* wsrc = wp + ((size_t)et * NKT + (size_t)ks * KTS) * WSB;
            int s = 0;
            unsigned ph = 0;
            for (int i = 0; i < KTS; i++) {
                if (i >= NST) mbar_wait(emptyb + 8 * s, ph ^ 1);
                const unsigned st = base + s * SST, fb = fullb + 8 * s;
                mbar_expect_tx(fb, SST);
                if (gridDim.y > 1) bulk_g2s_nohint(st, wsrc + (size_t)i * WSB, WSB, fb);
                else bulk_g2s(st, wsrc + (size_t)i * WSB, WSB, fb, pol);
                tma_2d(st + WSB, &tmx, (ks * KTS + i) * 64, tt * T, fb);
                if (++s == NST) { s = 0; ph ^= 1; }
            }
        } else if (tid >= 32) {
            const int rows = max(0, min(T, M - tt * T));
            const int total_f4 = rows * QW;
            const int z_lo = (total_f4 * ks) / S;
            const int z_hi = (total_f4 * (ks + 1)) / S;
            for (int u = z_lo + (tid - 32); u < z_hi; u += 96)
                *reinterpret_cast<float4*>(out + (size_t)(tt * T + (u >> 4)) * RNE + et * E + ((u & 15) << 2)) =
                    make_float4(0.f, 0.f, 0.f, 0.f);
            named_bar_sync(2, 96);
            if (tid < 64) {
                if (tid == 32) {
                    const unsigned old = atom_add_release_gpu(cnt + tile, 1u);
                    const unsigned want = old - (old % (unsigned)S) + (unsigned)S;
                    while ((int)(ld_acquire_gpu(cnt + tile) - want) < 0) __nanosleep(100);
                }
                __syncwarp();
                named_bar_arrive(3, 32 + 128);
            }
        }
        return;
    }

    const int ctid = tid - 128;
    float acc[T / 2];
#pragma unroll
    for (int i = 0; i < T / 2; i++) acc[i] = 0.f;
    wg_fence_acc<T / 2>(acc);
    {
        int ps = -1;
        for (int i = 0; i < KTS; i++) {
            const int s = i % NST;
            mbar_wait(fullb + 8 * s, (unsigned)(i / NST) & 1u);
            const unsigned st = base + s * SST;
            wg_fence();
            wg_fence_acc<T / 2>(acc);
#pragma unroll
            for (int q = 0; q < 4; q++)
                wgmma_nt<T>(acc, desc_sw128(st + q * 32), desc_sw128(st + WSB + q * 32));
#pragma unroll
            for (int q = 0; q < 4; q++)
                wgmma_nt<T>(acc, desc_sw128(st + 8192 + q * 32), desc_sw128(st + WSB + q * 32));
            wg_commit();
            wg_wait<1>();
            wg_fence_acc<T / 2>(acc);
            if (ps >= 0 && lane == 0) mbar_arrive(emptyb + 8 * ps);
            ps = s;
        }
        wg_wait<0>();
        wg_fence_acc<T / 2>(acc);
    }
    named_bar_sync(1, 128);
    float* P = reinterpret_cast<float*>(sm);
    {
        const int r0 = ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
#pragma unroll
        for (int j = 0; j < T / 8; j++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int e = 0; e < 2; e++)
                    P[(8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
    }
    named_bar_sync(3, 32 + 128);
    const float4* P4 = reinterpret_cast<const float4*>(P);
    const int rows = max(0, min(T, M - tt * T));
    if (rows > 0) {
        const int r_shift = (ks * 5) % rows;
        for (int u = ctid; u < rows * QW; u += 128) {
            const int r_lin = u >> 4;
            const int c_f4 = u & 15;
            int r_tok = r_lin + r_shift;
            if (r_tok >= rows) r_tok -= rows;
            red_add_f4(out + (size_t)(tt * T + r_tok) * RNE + et * E + (c_f4 << 2), P4[r_tok * RW + c_f4]);
        }
    }
}

// M == 1: CTA b owns expert b over the whole K with the FP32 weight as given (exact fp32 FFMA; x bf16 -> fp32 exactly).
// The W row (two 16 KB halves, one mbarrier each) and the x row arrive by bulk copies issued at entry; thread t owns
// float4 chunks c = t + 256 i; warp shuffles + an 8-warp smem fold; one plain fp32 store. No cross-CTA traffic.
constexpr int R1_SMEM = 32768 + 16384 + 8 * 4 + 256 + 128;
__global__ void __launch_bounds__(256, 1) r1_k(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                              float* __restrict__ out) {
    extern __shared__ __align__(128) char smem_raw[];
    const unsigned sbase = (smem_u32(smem_raw) + 127u) & ~127u;
    char* sm = smem_raw + (sbase - smem_u32(smem_raw));
    const unsigned w_s = sbase, x_s = sbase + 32768;
    float* red = reinterpret_cast<float*>(sm + 32768 + 16384);
    const unsigned bar = sbase + 32768 + 16384 + 8 * 4;        // [0], [1] W halves, [2] x
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int e = blockIdx.x;
    if (tid == 0) {
        for (int b = 0; b < 3; b++) mbar_init(bar + 8 * b, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        const uint64_t pol = policy_evict_first();
        const char* wrow = reinterpret_cast<const char*>(w + (size_t)e * 8192);
        mbar_expect_tx(bar, 16384);
        bulk_g2s(w_s, wrow, 16384, bar, pol);
        mbar_expect_tx(bar + 16, 16384);
        bulk_g2s_nohint(x_s, x, 16384, bar + 16);
        mbar_expect_tx(bar + 8, 16384);
        bulk_g2s(w_s + 16384, wrow + 16384, 16384, bar + 8, pol);
    }
    __syncthreads();
    float acc = 0.f;
    mbar_wait(bar + 16, 0);
#pragma unroll
    for (int h = 0; h < 2; h++) {                       // row half: k in [4096 h, 4096 h + 4096)
        mbar_wait(bar + 8 * h, 0);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int c = h * 1024 + i * 256 + tid;    // float4 chunk index within the row
            uint2 u;
            asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(u.x), "=r"(u.y) : "r"(x_s + c * 8));
            const uint4 wu = lds128(w_s + c * 16);
            acc = fmaf(__uint_as_float(wu.x), __uint_as_float(u.x << 16), acc);
            acc = fmaf(__uint_as_float(wu.y), __uint_as_float(u.x & 0xffff0000u), acc);
            acc = fmaf(__uint_as_float(wu.z), __uint_as_float(u.y << 16), acc);
            acc = fmaf(__uint_as_float(wu.w), __uint_as_float(u.y & 0xffff0000u), acc);
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < 8; q++) v += red[q];
        out[e] = v;
    }
}

}  // namespace rt

// [proj-router] J6: the g12 12-bit GEMV / GEMM device code, VERBATIM from the base file's _G12_SRC (v10 g12 layer:
// ldw, mma16816, the 7-op plane decode, escape Patch, gemv_k for m = 1, gemm_k for m 2..MT), so the layer can launch
// instantiations the base does not compile (retuned KS / SPW / U per layer) on the base's own packed planes.
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>
#define DEV __device__ __forceinline__

template <int LDM>
DEV uint4 ldw(const uint4* p) {
  uint4 r;
  if constexpr (LDM == 0) {
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  } else if constexpr (LDM == 1) {
    r = __ldcs(p);
  } else {
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  }
  return r;
}

DEV void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                  uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 12-bit plane decode: 8 weights -> one m16n8k16 A fragment. 7 INT ops.
// (a & b) | c in one LOP3; km/kc arrive as kernel arguments so ptxas cannot
// split the two constants into two immediate-form LOP3s.
DEV uint32_t andor(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

DEV void g12_dec(uint32_t la, uint32_t lb, uint32_t x, uint32_t km, uint32_t kc, uint32_t& a0,
                 uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t ha = andor(x, km, kc);
  const uint32_t hb = andor(__funnelshift_l(x, x, 4), km, kc);
  a0 = __byte_perm(la, ha, 0x5140);
  a1 = __byte_perm(la, ha, 0x7362);
  a2 = __byte_perm(lb, hb, 0x5140);
  a3 = __byte_perm(lb, hb, 0x7362);
}

DEV void g12_frag(uint32_t la, uint32_t lb, uint32_t x, uint32_t b0, uint32_t b1, uint32_t km,
                  uint32_t kc, float (&acc)[4]) {
  uint32_t a0, a1, a2, a3;
  g12_dec(la, lb, x, km, kc, a0, a1, a2, a3);
  mma16816(acc, a0, a1, a2, a3, b0, b1);
}

// Escape patches: per CTA a fixed block of MAXP int2 {rl<<16 | k, f32 bits};
// thread i owns pairs (entry, token) = divmod(i + j*blockDim, MT). The entry and its
// x value are fetched at kernel start, so the tail only does two smem atomics:
// acc += -vdec*x; acc += w*x (exact on probe rows).
template <int MAXP, int MT, int NTHR>
struct Patch {
  static constexpr int PP = (MAXP * MT + NTHR - 1) / NTHR;
  unsigned rl[PP], xr[PP];
  int tok[PP];
  float w[PP];
  DEV void fetch(const int2* __restrict__ pt, const __nv_bfloat16* __restrict__ xh, int rt, int m, int K) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      const int e = pid / MT, tk = pid % MT;
      rl[j] = 0xFFFFu; tok[j] = tk; w[j] = 0.f; xr[j] = 0u;
      if (e < MAXP) {
        const int2 en = __ldg(pt + (size_t)rt * MAXP + e);
        const unsigned r = (unsigned)en.x >> 16;
        if (r < 16u && tk < m) {
          rl[j] = r;
          w[j] = __int_as_float(en.y);
          xr[j] = reinterpret_cast<const unsigned short*>(xh)[(size_t)tk * K + (en.x & 0xFFFF)];
        }
      }
    }
  }
  DEV void apply(float* rs, float vdec) {  // rs[tok*16 + row]
#pragma unroll
    for (int j = 0; j < PP; ++j)
      if (rl[j] < 16u) {
        const float xv = __int_as_float(xr[j] << 16);
        atomicAdd(&rs[tok[j] * 16 + rl[j]], -vdec * xv);
        atomicAdd(&rs[tok[j] * 16 + rl[j]], w[j] * xv);
      }
  }
};

// [proj-tails] TAIL2 escape handling (see g12_tail.py): entries loaded at entry (pinned), x values gathered with pinned
// 32-bit loads where gather() is called, both staged to smem after the main loop; the cross-warp sum thread of output
// (tok, row) scans the MAXP entries and adds (w - vdec) * x itself. One epilogue barrier, no smem CAS atomics.
template <int MAXP, int MT, int NTHR, bool HAS_SUB = false>
struct Esc2 {
  using ScT = float;
  static constexpr int PP = (MAXP * MT + NTHR - 1) / NTHR;
  int2 en[PP];
  unsigned xr[PP];
  DEV void load(const int2* __restrict__ pt, int rt) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      const int e = pid / MT;
      if (e < MAXP) {
        const int2* a = pt + (size_t)rt * MAXP + e;
        asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(en[j].x), "=r"(en[j].y) : "l"(a));
      } else {
        en[j] = make_int2((int)0xFFFF0000, 0);
      }
    }
  }
  DEV void gather(const __nv_bfloat16* __restrict__ xh, int m, int K) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      const int tk = pid % MT;
      const unsigned r = (unsigned)en[j].x >> 16;
      if (r < 16u && tk < m) {       // the aligned 32-bit word holding x[tk][k]; the half is picked in stage()
        const unsigned* a = reinterpret_cast<const unsigned*>(xh + (size_t)tk * K + (en[j].x & 0xFFFE));
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(xr[j]) : "l"(a));
      } else {
        xr[j] = 0u;
      }
    }
  }
  DEV void stage(int* srow, float* sc, float vdec) {   // srow[e] = output row (0xFFFF = empty), sc[e][tok] = (w - vdec) * x
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      const int e = pid / MT, tk = pid % MT;
      if (e < MAXP) {
        if (tk == 0) srow[e] = (int)((unsigned)en[j].x >> 16);
        const unsigned xh16 = (en[j].x & 1) ? (xr[j] >> 16) : (xr[j] & 0xFFFFu);
        sc[e * MT + tk] = (__int_as_float(en[j].y) - vdec) * __int_as_float(xh16 << 16);
      }
    }
  }
  DEV float fix_warp(float vdec) const {   // MT == 1, warp 0 (lane e holds entry e): row sum for lane (lanes >= 16 junk)
    static_assert(MAXP == 32 || MAXP == 1, "fix_warp: one entry per lane");
    const int lane = threadIdx.x & 31;
    const unsigned r = (unsigned)en[0].x >> 16;
    const unsigned xh16 = (en[0].x & 1) ? (xr[0] >> 16) : (xr[0] & 0xFFFFu);
    const float c = (r < 16u) ? (__int_as_float(en[0].y) - vdec) * __int_as_float(xh16 << 16) : 0.f;
    const int rr = (r < 16u) ? (int)r : -1;
    float s = 0.f;
#pragma unroll
    for (int e = 0; e < MAXP; ++e) {
      const int re = __shfl_sync(0xffffffffu, rr, e);
      const float ce = __shfl_sync(0xffffffffu, c, e);
      s += (re == lane) ? ce : 0.f;
    }
    return s;
  }
  DEV static float fix(const int* srow, const float* sc, int tok, int row) {
    float s = 0.f;
#pragma unroll 8
    for (int e = 0; e < MAXP; ++e)
      if (srow[e] == row) s += sc[e * MT + tok];
    return s;
  }
};

template <int MAXP, int MT, int NTHR>
struct Esc2<MAXP, MT, NTHR, true> {
  using ScT = float2;
  static constexpr int PP = (MAXP * MT + NTHR - 1) / NTHR;
  int2 en[PP];
  unsigned xr[PP];
  DEV void load(const int2* __restrict__ pt, int rt) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      const int e = pid / MT;
      if (e < MAXP) {
        const int2* a = pt + (size_t)rt * MAXP + e;
        asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(en[j].x), "=r"(en[j].y) : "l"(a));
      } else {
        en[j] = make_int2((int)0xFFFF0000, 0);
      }
    }
  }
  DEV void gather(const __nv_bfloat16* __restrict__ xh, int m, int K) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      const int tk = pid % MT;
      const unsigned r = (unsigned)en[j].x >> 16;
      if (r < 16u && tk < m) {
        const unsigned* a = reinterpret_cast<const unsigned*>(xh + (size_t)tk * K + (en[j].x & 0xFFFE));
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(xr[j]) : "l"(a));
      } else {
        xr[j] = 0u;
      }
    }
  }
  DEV void stage(int* srow, float2* sc, float vdec) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      const int e = pid / MT, tk = pid % MT;
      if (e < MAXP) {
        if (tk == 0) srow[e] = (int)((unsigned)en[j].x >> 16);
        const unsigned xh16 = (en[j].x & 1) ? (xr[j] >> 16) : (xr[j] & 0xFFFFu);
        const float xv = __int_as_float(xh16 << 16);
        sc[e * MT + tk] = make_float2(-vdec * xv, __int_as_float(en[j].y) * xv);
      }
    }
  }
  DEV float fix_warp(float s, float vdec) const {
    static_assert(MAXP == 32 || MAXP == 1, "fix_warp: one entry per lane");
    const int lane = threadIdx.x & 31;
    const unsigned r = (unsigned)en[0].x >> 16;
    const unsigned xh16 = (en[0].x & 1) ? (xr[0] >> 16) : (xr[0] & 0xFFFFu);
    const float xv = __int_as_float(xh16 << 16);
    const float cn = (r < 16u) ? (-vdec * xv) : 0.f;
    const float cp = (r < 16u) ? (__int_as_float(en[0].y) * xv) : 0.f;
    const int rr = (r < 16u) ? (int)r : -1;
#pragma unroll
    for (int e = 0; e < MAXP; ++e) {
      const int re = __shfl_sync(0xffffffffu, rr, e);
      const float ne = __shfl_sync(0xffffffffu, cn, e);
      const float pe = __shfl_sync(0xffffffffu, cp, e);
      if (re == lane) s = __fadd_rn(__fadd_rn(s, ne), pe);
    }
    return s;
  }
  DEV static float fix(float s, const int* srow, const float2* sc, int tok, int row) {
#pragma unroll 8
    for (int e = 0; e < MAXP; ++e) {
      if (srow[e] == row) {
        const float2 c = sc[e * MT + tok];
        s = __fadd_rn(__fadd_rn(s, c.x), c.y);
      }
    }
    return s;
  }
};

// y[n] = sum_k W[n,k] x[k], m = 1. CTA = one 16-row tile, KS warps split K
// (SPW k64-chunks each); register ring of U warp-steps in flight.
// MODE 0 = full, 1 = load-only (same stream, xor into a sink).
template <bool G12, int KS, int SPW, int U, int LDM, int MODE, int MAXP, bool HAS_SUB = false>
__global__ void __launch_bounds__(KS * 32, KS >= 16 ? 2 : 1)
gemv_k(const uint4* __restrict__ wp, const uint4* __restrict__ xg,
       const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,
       const int2* __restrict__ pt, float vdec, float oscale, int nc,
       unsigned* __restrict__ sink, uint32_t km, uint32_t kc) {
  constexpr int NP = G12 ? 3 : 4;
  static_assert(SPW % U == 0, "SPW % U");
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int rt = blockIdx.x;
  const int c0 = w * SPW;
  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
  const uint4* xp = xg + (size_t)c0 * 8 + 2 * t;
  __shared__ float red[KS][16];
  uint4 buf[U][NP];
  uint4 xb[U][2];
#pragma unroll
  for (int u = 0; u < U; ++u) {
#pragma unroll
    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<LDM>(p + (size_t)u * (NP * 32) + q * 32);
    if constexpr (MODE == 0 || MODE == 3) {
      xb[u][0] = __ldg(xp + u * 8);
      xb[u][1] = __ldg(xp + u * 8 + 1);
    }
  }
  Esc2<(MAXP > 0 ? MAXP : 1), 1, KS * 32, HAS_SUB> pch;
  if constexpr (MODE == 0 && MAXP > 0) { pch.load(pt, rt); pch.gather(xh, 1, nc * 64); }
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  unsigned xo = 0;
#pragma unroll 1
  for (int s0 = 0; s0 < SPW; s0 += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int s = s0 + u;
      if constexpr (MODE == 2) {
        const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];
        uint32_t d0, d1, d2, d3;
        g12_dec(a.x, a.y, xx.x, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;
        g12_dec(a.z, a.w, xx.y, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;
        g12_dec(b.x, b.y, xx.z, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;
        g12_dec(b.z, b.w, xx.w, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;
      } else if constexpr (MODE == 3) {
        const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];
        mma16816(acc[0], a.x, a.y, xx.x, xx.y, xb[u][0].x, xb[u][0].y);
        mma16816(acc[1], a.z, a.w, xx.z, xx.w, xb[u][0].z, xb[u][0].w);
        mma16816(acc[0], b.x, b.y, a.x ^ b.z, b.w, xb[u][1].x, xb[u][1].y);
        mma16816(acc[1], b.z, b.w, a.y ^ b.x, xx.w, xb[u][1].z, xb[u][1].w);
      } else if constexpr (MODE == 0) {
        if constexpr (G12) {
          const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];
          g12_frag(a.x, a.y, xx.x, xb[u][0].x, xb[u][0].y, km, kc, acc[0]);
          g12_frag(a.z, a.w, xx.y, xb[u][0].z, xb[u][0].w, km, kc, acc[1]);
          g12_frag(b.x, b.y, xx.z, xb[u][1].x, xb[u][1].y, km, kc, acc[0]);
          g12_frag(b.z, b.w, xx.w, xb[u][1].z, xb[u][1].w, km, kc, acc[1]);
        } else {
          mma16816(acc[0], buf[u][0].x, buf[u][0].y, buf[u][0].z, buf[u][0].w, xb[u][0].x, xb[u][0].y);
          mma16816(acc[1], buf[u][1].x, buf[u][1].y, buf[u][1].z, buf[u][1].w, xb[u][0].z, xb[u][0].w);
          mma16816(acc[0], buf[u][2].x, buf[u][2].y, buf[u][2].z, buf[u][2].w, xb[u][1].x, xb[u][1].y);
          mma16816(acc[1], buf[u][3].x, buf[u][3].y, buf[u][3].z, buf[u][3].w, xb[u][1].z, xb[u][1].w);
        }
      } else {
#pragma unroll
        for (int q = 0; q < NP; ++q) xo ^= buf[u][q].x ^ buf[u][q].y ^ buf[u][q].z ^ buf[u][q].w;
      }
      if (s + U < SPW) {
#pragma unroll
        for (int q = 0; q < NP; ++q) buf[u][q] = ldw<LDM>(p + (size_t)(s + U) * (NP * 32) + q * 32);
        if constexpr (MODE == 0 || MODE == 3) {
          xb[u][0] = __ldg(xp + (s + U) * 8);
          xb[u][1] = __ldg(xp + (s + U) * 8 + 1);
        }
      }
    }
  }
  if constexpr (MODE == 1 || MODE == 2) {
    if (xo == 0x9e3779b9u) sink[0] = xo;
    return;
  } else {
    const float r0 = acc[0][0] + acc[1][0];
    const float r1 = acc[0][2] + acc[1][2];
    if (t == 0) {
      red[w][g] = r0;
      red[w][g + 8] = r1;
    }
    __syncthreads();
    if (w == 0) {
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < KS; ++i) s += red[i][lane & 15];
      if constexpr (!HAS_SUB) { if constexpr (MODE == 0 && MAXP > 0) s += pch.fix_warp(vdec); }
      else { if constexpr (MODE == 0 && MAXP > 0) s = pch.fix_warp(s, vdec); }
      if (lane < 16) y[(size_t)rt * 16 + lane] = __float2bfloat16(s * oscale);
    }
  }
}

// m = 2..MT tokens: B columns are tokens (NT = MT/8 n8 tiles); lane (g,t) loads
// x for token 8q+g. Same W stream / decode as gemv_k; x is re-read per CTA.
template <bool G12, int KS, int SPW, int U, int MT, bool HAS_SUB = false>
__global__ void __launch_bounds__(KS * 32, KS >= 16 ? 2 : 1)
gemm_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh,
       __nv_bfloat16* __restrict__ y, const int2* __restrict__ pt, float vdec, float oscale,
       int nc, int m, int n, uint32_t km, uint32_t kc) {
  constexpr int NP = G12 ? 3 : 4;
  constexpr int NT = MT / 8;
  constexpr int MAXP = G12 ? 32 : 0;
  static_assert(SPW % U == 0, "SPW % U");
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int rt = blockIdx.x;
  const int c0 = w * SPW;
  const int K = nc * 64;
  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
  const uint4* xp[NT];
#pragma unroll
  for (int q = 0; q < NT; ++q) {
    const int tok = min(8 * q + g, m - 1);
    xp[q] = reinterpret_cast<const uint4*>(xh + (size_t)tok * K) + (size_t)c0 * 8 + 2 * t;
  }
  __shared__ float red[KS][MT][16];
  using EscT = Esc2<(MAXP > 0 ? MAXP : 1), MT, KS * 32, HAS_SUB>;
  __shared__ int s_row[(MAXP > 0 ? MAXP : 1)];
  __shared__ typename EscT::ScT s_c[(MAXP > 0 ? MAXP : 1) * MT];
  uint4 buf[U][NP];
  uint4 xb[U][NT][2];
#pragma unroll
  for (int u = 0; u < U; ++u) {
#pragma unroll
    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)u * (NP * 32) + q * 32);
#pragma unroll
    for (int q = 0; q < NT; ++q) {
      xb[u][q][0] = __ldg(xp[q] + u * 8);
      xb[u][q][1] = __ldg(xp[q] + u * 8 + 1);
    }
  }
  EscT pch;
  if constexpr (MAXP > 0) { pch.load(pt, rt); pch.gather(xh, m, K); }
  float acc[NT][4];
#pragma unroll
  for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
#pragma unroll 1
  for (int s0 = 0; s0 < SPW; s0 += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int s = s0 + u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t a0, a1, a2, a3;
        if constexpr (G12) {
          const uint32_t la = j < 2 ? (j == 0 ? buf[u][0].x : buf[u][0].z) : (j == 2 ? buf[u][1].x : buf[u][1].z);
          const uint32_t lb = j < 2 ? (j == 0 ? buf[u][0].y : buf[u][0].w) : (j == 2 ? buf[u][1].y : buf[u][1].w);
          const uint32_t xx = j == 0 ? buf[u][2].x : j == 1 ? buf[u][2].y : j == 2 ? buf[u][2].z : buf[u][2].w;
          g12_dec(la, lb, xx, km, kc, a0, a1, a2, a3);
        } else {
          a0 = buf[u][j].x; a1 = buf[u][j].y; a2 = buf[u][j].z; a3 = buf[u][j].w;
        }
#pragma unroll
        for (int q = 0; q < NT; ++q) {
          const uint4 xv = xb[u][q][j >> 1];
          mma16816(acc[q], a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
        }
      }
      if (s + U < SPW) {
#pragma unroll
        for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)(s + U) * (NP * 32) + q * 32);
#pragma unroll
        for (int q = 0; q < NT; ++q) {
          xb[u][q][0] = __ldg(xp[q] + (s + U) * 8);
          xb[u][q][1] = __ldg(xp[q] + (s + U) * 8 + 1);
        }
      }
    }
  }
#pragma unroll
  for (int q = 0; q < NT; ++q) {
    red[w][8 * q + 2 * t][g] = acc[q][0];
    red[w][8 * q + 2 * t + 1][g] = acc[q][1];
    red[w][8 * q + 2 * t][g + 8] = acc[q][2];
    red[w][8 * q + 2 * t + 1][g + 8] = acc[q][3];
  }
  if constexpr (MAXP > 0) pch.stage(s_row, s_c, vdec);
  __syncthreads();
  for (int i = threadIdx.x; i < m * 16; i += KS * 32) {
    const int tok = i >> 4, row = i & 15;
    float sum = 0.f;
#pragma unroll
    for (int ww = 0; ww < KS; ++ww) sum += red[ww][tok][row];
    if constexpr (!HAS_SUB) { if constexpr (MAXP > 0) sum += pch.fix(s_row, s_c, tok, row); }
    else { if constexpr (MAXP > 0) sum = pch.fix(sum, s_row, s_c, tok, row); }
    y[(size_t)tok * n + (size_t)rt * 16 + row] = __float2bfloat16(sum * oscale);
  }
}

// ---- [proj-router] J6: gemv_k / gemm_k with the escape x gather moved behind the main loop (new code) -----------
// The base prologue loads each escape entry and then its x value (an address that depends on the entry) before the
// main loop; both wait behind the CTA's own W stream and stall the warp (0.3-0.6 us measured at m = 1). Here the
// entries are loaded at entry with volatile loads (issued there, consumed later) and the x values are gathered after
// the main loop, when every x chunk of the CTA has passed through L1 (__ldg), so the gather is an L1 hit.
template <int MAXP, int MT, int NTHR>
struct PatchQ {
  static constexpr int PP = (MAXP * MT + NTHR - 1) / NTHR;
  int2 en[PP];
  unsigned rl[PP], xr[PP];
  int tok[PP];
  DEV void load(const int2* __restrict__ pt, int rt) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      const int e = pid / MT;
      if (e < MAXP) {
        const int2* a = pt + (size_t)rt * MAXP + e;
        asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(en[j].x), "=r"(en[j].y) : "l"(a));
      } else {
        en[j] = make_int2((int)0xFFFF0000, 0);
      }
    }
  }
  DEV void gather(const __nv_bfloat16* __restrict__ xh, int m, int K) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      const int tk = pid % MT;
      const unsigned r = (unsigned)en[j].x >> 16;
      rl[j] = 0xFFFFu; tok[j] = tk; xr[j] = 0u;
      if (r < 16u && tk < m) {
        rl[j] = r;
        xr[j] = reinterpret_cast<const unsigned short*>(xh)[(size_t)tk * K + (en[j].x & 0xFFFF)];
      }
    }
  }
  DEV void apply(float* rs, float vdec) {
#pragma unroll
    for (int j = 0; j < PP; ++j)
      if (rl[j] < 16u) {
        const float xv = __int_as_float(xr[j] << 16);
        atomicAdd(&rs[tok[j] * 16 + rl[j]], -vdec * xv);
        atomicAdd(&rs[tok[j] * 16 + rl[j]], __int_as_float(en[j].y) * xv);
      }
  }
};

template <int KS, int SPW, int U, bool HAS_SUB = false>
__global__ void __launch_bounds__(KS * 32, KS >= 16 ? 2 : 1)
gemv_kq(const uint4* __restrict__ wp, const uint4* __restrict__ xg, const __nv_bfloat16* __restrict__ xh,
        __nv_bfloat16* __restrict__ y, const int2* __restrict__ pt, float vdec, float oscale, int nc,
        uint32_t km, uint32_t kc) {
  constexpr int NP = 3, MAXP = 32;
  static_assert(SPW % U == 0, "SPW % U");
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int rt = blockIdx.x;
  const int c0 = w * SPW;
  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
  const uint4* xp = xg + (size_t)c0 * 8 + 2 * t;
  __shared__ float red[KS][16];
  uint4 buf[U][NP];
  uint4 xb[U][2];
#pragma unroll
  for (int u = 0; u < U; ++u) {
#pragma unroll
    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)u * (NP * 32) + q * 32);
    xb[u][0] = __ldg(xp + u * 8);
    xb[u][1] = __ldg(xp + u * 8 + 1);
  }
  Esc2<MAXP, 1, KS * 32, HAS_SUB> pch;
  if constexpr (!(SPW == U && U == 8)) pch.load(pt, rt);
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
  for (int s0 = 0; s0 < SPW; s0 += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int s = s0 + u;
      if (u == (SPW > U ? 0 : U == 8 ? 4 : U / 2) && s0 == SPW - U) { if constexpr (SPW == U && U == 8) pch.load(pt, rt); pch.gather(xh, 1, nc * 64); }
      const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];
      g12_frag(a.x, a.y, xx.x, xb[u][0].x, xb[u][0].y, km, kc, acc[0]);
      g12_frag(a.z, a.w, xx.y, xb[u][0].z, xb[u][0].w, km, kc, acc[1]);
      g12_frag(b.x, b.y, xx.z, xb[u][1].x, xb[u][1].y, km, kc, acc[0]);
      g12_frag(b.z, b.w, xx.w, xb[u][1].z, xb[u][1].w, km, kc, acc[1]);
      if (s + U < SPW) {
#pragma unroll
        for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)(s + U) * (NP * 32) + q * 32);
        xb[u][0] = __ldg(xp + (s + U) * 8);
        xb[u][1] = __ldg(xp + (s + U) * 8 + 1);
      }
    }
  }
  const float r0 = acc[0][0] + acc[1][0];
  const float r1 = acc[0][2] + acc[1][2];
  if (t == 0) {
    red[w][g] = r0;
    red[w][g + 8] = r1;
  }
  __syncthreads();
  if (w == 0) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < KS; ++i) s += red[i][lane & 15];
    if constexpr (!HAS_SUB) s += pch.fix_warp(vdec);
    else s = pch.fix_warp(s, vdec);
    if (lane < 16) y[(size_t)rt * 16 + lane] = __float2bfloat16(s * oscale);
  }
}

template <int KS, int SPW, int U, int MT, bool HAS_SUB = false>
__global__ void __launch_bounds__(KS * 32, KS >= 16 ? 2 : 1)
gemm_kq(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh,
        __nv_bfloat16* __restrict__ y, const int2* __restrict__ pt, float vdec, float oscale,
        int nc, int m, int n, uint32_t km, uint32_t kc) {
  constexpr int NP = 3, MAXP = 32;
  constexpr int NT = MT / 8;
  static_assert(SPW % U == 0, "SPW % U");
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int rt = blockIdx.x;
  const int c0 = w * SPW;
  const int K = nc * 64;
  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
  const uint4* xp[NT];
#pragma unroll
  for (int q = 0; q < NT; ++q) {
    const int tok = min(8 * q + g, m - 1);
    xp[q] = reinterpret_cast<const uint4*>(xh + (size_t)tok * K) + (size_t)c0 * 8 + 2 * t;
  }
  __shared__ float red[KS][MT][16];
  using EscT = Esc2<MAXP, MT, KS * 32, HAS_SUB>;
  __shared__ int s_row[MAXP];
  __shared__ typename EscT::ScT s_c[MAXP * MT];
  uint4 buf[U][NP];
  uint4 xb[U][NT][2];
#pragma unroll
  for (int u = 0; u < U; ++u) {
#pragma unroll
    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)u * (NP * 32) + q * 32);
#pragma unroll
    for (int q = 0; q < NT; ++q) {
      xb[u][q][0] = __ldg(xp[q] + u * 8);
      xb[u][q][1] = __ldg(xp[q] + u * 8 + 1);
    }
  }
  EscT pch;
  if constexpr (!(SPW == U && U == 8)) pch.load(pt, rt);
  float acc[NT][4];
#pragma unroll
  for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
#pragma unroll 1
  for (int s0 = 0; s0 < SPW; s0 += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int s = s0 + u;
      if (u == (SPW > U ? 0 : U == 8 ? 4 : U / 2) && s0 == SPW - U) { if constexpr (SPW == U && U == 8) pch.load(pt, rt); pch.gather(xh, m, K); }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t a0, a1, a2, a3;
        const uint32_t la = j < 2 ? (j == 0 ? buf[u][0].x : buf[u][0].z) : (j == 2 ? buf[u][1].x : buf[u][1].z);
        const uint32_t lb = j < 2 ? (j == 0 ? buf[u][0].y : buf[u][0].w) : (j == 2 ? buf[u][1].y : buf[u][1].w);
        const uint32_t xx = j == 0 ? buf[u][2].x : j == 1 ? buf[u][2].y : j == 2 ? buf[u][2].z : buf[u][2].w;
        g12_dec(la, lb, xx, km, kc, a0, a1, a2, a3);
#pragma unroll
        for (int q = 0; q < NT; ++q) {
          const uint4 xv = xb[u][q][j >> 1];
          mma16816(acc[q], a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
        }
      }
      if (s + U < SPW) {
#pragma unroll
        for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)(s + U) * (NP * 32) + q * 32);
#pragma unroll
        for (int q = 0; q < NT; ++q) {
          xb[u][q][0] = __ldg(xp[q] + (s + U) * 8);
          xb[u][q][1] = __ldg(xp[q] + (s + U) * 8 + 1);
        }
      }
    }
  }
#pragma unroll
  for (int q = 0; q < NT; ++q) {
    red[w][8 * q + 2 * t][g] = acc[q][0];
    red[w][8 * q + 2 * t + 1][g] = acc[q][1];
    red[w][8 * q + 2 * t][g + 8] = acc[q][2];
    red[w][8 * q + 2 * t + 1][g + 8] = acc[q][3];
  }
  pch.stage(s_row, s_c, vdec);
  __syncthreads();
  for (int i = threadIdx.x; i < m * 16; i += KS * 32) {
    const int tok = i >> 4, row = i & 15;
    float sum = 0.f;
#pragma unroll
    for (int ww = 0; ww < KS; ++ww) sum += red[ww][tok][row];
    if constexpr (!HAS_SUB) sum += pch.fix(s_row, s_c, tok, row);
    else sum = pch.fix(sum, s_row, s_c, tok, row);
    y[(size_t)tok * n + (size_t)rt * 16 + row] = __float2bfloat16(sum * oscale);
  }
}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>

static PFN_cuTensorMapEncodeTiled_v12000 rt_encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 f = nullptr;
    if (!f) {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
        TORCH_CHECK(p != nullptr, "rt: cuTensorMapEncodeTiled unavailable");
        f = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    }
    return f;
}

// x [M, 8192] bf16; wp [4][128][2][64][64] bf16 (router_layer _rt_pack_wg); out [M, 256] fp32; cnt this cfg's block
template <int T, int S>
static void rt_run_wg(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& cnt) {
    const int M = (int)x.size(0);
    TORCH_CHECK(x.size(1) == rt::RK && out.size(0) == M && out.size(1) == rt::RNE, "rt: shape");
    TORCH_CHECK(4 * ((M + T - 1) / T) <= rt::CNT_FLAG, "rt: tiles");
    CUtensorMap tm;
    cuuint64_t gdim[2] = {(cuuint64_t)rt::RK, (cuuint64_t)M};
    cuuint64_t gstr[1] = {(cuuint64_t)rt::RK * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)T};
    cuuint32_t es[2] = {1, 1};
    const CUresult r = rt_encode_fn()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, box, es,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "rt: tensor map encode failed ", (int)r);
    auto fn = rt::rwg_k<T, S>;
    constexpr int smem = rt::wg_smem<T, S>();
    static bool set = false;
    if (!set) {
        TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                    "rt: smem attribute");
        set = true;
    }
    fn<<<dim3(rt::RNE / 64, (M + T - 1) / T, S), 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        tm, (const char*)wp.data_ptr(), out.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(), M);
    const cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "rt: launch failed ", cudaGetErrorString(e));
}

template <int T, int S>
static void rt_run_wg2(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& cnt) {
    const int M = (int)x.size(0);
    TORCH_CHECK(x.size(1) == rt::RK && out.size(0) == M && out.size(1) == rt::RNE, "rt: shape");
    TORCH_CHECK(4 * ((M + T - 1) / T) <= rt::CNT_FLAG, "rt: tiles");
    CUtensorMap tm;
    cuuint64_t gdim[2] = {(cuuint64_t)rt::RK, (cuuint64_t)M};
    cuuint64_t gstr[1] = {(cuuint64_t)rt::RK * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)T};
    cuuint32_t es[2] = {1, 1};
    const CUresult r = rt_encode_fn()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, box, es,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "rt: tensor map encode failed ", (int)r);
    auto fn = rt::rwg2_k<T, S>;
    constexpr int smem = rt::wg_smem<T, S>();
    static bool set = false;
    if (!set) {
        TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                    "rt2: smem attribute");
        set = true;
    }
    fn<<<dim3(rt::RNE / 64, (M + T - 1) / T, S), 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        tm, (const char*)wp.data_ptr(), out.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(), M);
    const cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "rt2: launch failed ", cudaGetErrorString(e));
}

// m == 1: x [1, 8192] bf16, w [256, 8192] fp32 (the weight as given), out [1, 256] fp32
void rt_r1(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
    TORCH_CHECK(x.size(0) == 1 && x.size(1) == rt::RK && w.size(0) == rt::RNE && w.size(1) == rt::RK, "rt: r1 shape");
    auto fn = rt::r1_k;
    constexpr int smem = rt::R1_SMEM;
    static bool set = false;
    if (!set) {
        TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                    "rt: smem attribute");
        set = true;
    }
    fn<<<rt::RNE, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>());
    const cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "rt: r1 launch failed ", cudaGetErrorString(e));
}

void rt_wg(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor cnt, int64_t cfg_id) {
    switch (cfg_id) {
        case 0: rt_run_wg<8, 32>(x, wp, out, cnt); break;
        case 1: rt_run_wg<16, 32>(x, wp, out, cnt); break;
        case 2: rt_run_wg<32, 16>(x, wp, out, cnt); break;
        case 3: rt_run_wg<64, 16>(x, wp, out, cnt); break;
        case 4: rt_run_wg<64, 8>(x, wp, out, cnt); break;
        case 6: rt_run_wg2<64, 16>(x, wp, out, cnt); break;
        case 9: rt_run_wg2<64, 8>(x, wp, out, cnt); break;
        default: TORCH_CHECK(false, "rt: unknown wg cfg ", cfg_id);
    }
}

// J6: the base's g12 gemv_k (m = 1) / gemm_k (MT 8, m 2..8) at the layer's retuned configs; q = 1: gemv_kq / gemm_kq
void rt_g12v(torch::Tensor wp, torch::Tensor x, torch::Tensor y, torch::Tensor pt, double vdec, double oscale,
             int64_t n, int64_t k, int64_t ks, int64_t spw, int64_t u, int64_t q, int64_t has_sub) {
    auto st = at::cuda::getCurrentCUDAStream();
#define RTV(KS_, SPW_, U_)                                                                                    \
    if (q == 0 && ks == KS_ && spw == SPW_ && u == U_) {                                                     \
        if (!has_sub)                                                                                         \
            gemv_k<true, KS_, SPW_, U_, 0, 0, 32, false><<<(unsigned)(n / 16), KS_ * 32, 0, st>>>(            \
                reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const uint4*>(x.data_ptr()),  \
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), \
                reinterpret_cast<const int2*>(pt.data_ptr()), (float)vdec, (float)oscale, (int)(k / 64), nullptr, \
                0x87878787u, 0x38383838u);                                                                    \
        else                                                                                                  \
            gemv_k<true, KS_, SPW_, U_, 0, 0, 32, true><<<(unsigned)(n / 16), KS_ * 32, 0, st>>>(             \
                reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const uint4*>(x.data_ptr()),  \
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), \
                reinterpret_cast<const int2*>(pt.data_ptr()), (float)vdec, (float)oscale, (int)(k / 64), nullptr, \
                0x87878787u, 0x38383838u);                                                                    \
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "rt: g12v launch");                                   \
        return;                                                                                               \
    }
#define RTVQ(KS_, SPW_, U_)                                                                                   \
    if (q == 1 && ks == KS_ && spw == SPW_ && u == U_) {                                                     \
        if (!has_sub)                                                                                         \
            gemv_kq<KS_, SPW_, U_, false><<<(unsigned)(n / 16), KS_ * 32, 0, st>>>(                           \
                reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const uint4*>(x.data_ptr()),  \
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), \
                reinterpret_cast<const int2*>(pt.data_ptr()), (float)vdec, (float)oscale, (int)(k / 64),      \
                0x87878787u, 0x38383838u);                                                                    \
        else                                                                                                  \
            gemv_kq<KS_, SPW_, U_, true><<<(unsigned)(n / 16), KS_ * 32, 0, st>>>(                            \
                reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const uint4*>(x.data_ptr()),  \
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), \
                reinterpret_cast<const int2*>(pt.data_ptr()), (float)vdec, (float)oscale, (int)(k / 64),      \
                0x87878787u, 0x38383838u);                                                                    \
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "rt: g12vq launch");                                  \
        return;                                                                                               \
    }
RTV(8, 2, 1) RTVQ(8, 16, 4) RTVQ(8, 16, 8) RTVQ(16, 4, 4) RTVQ(16, 8, 2)
#undef RTV
#undef RTVQ
    TORCH_CHECK(false, "rt: no g12v instantiation ", ks, " ", spw, " ", u, " ", q);
}
void rt_g12m(torch::Tensor wp, torch::Tensor x, torch::Tensor y, torch::Tensor pt, double vdec, double oscale,
             int64_t m, int64_t n, int64_t k, int64_t ks, int64_t spw, int64_t u, int64_t q, int64_t has_sub) {
    auto st = at::cuda::getCurrentCUDAStream();
#define RTM(KS_, SPW_, U_)                                                                                    \
    if (q == 0 && ks == KS_ && spw == SPW_ && u == U_) {                                                     \
        if (!has_sub)                                                                                         \
            gemm_k<true, KS_, SPW_, U_, 8, false><<<(unsigned)(n / 16), KS_ * 32, 0, st>>>(                   \
                reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), \
                reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()), \
                (float)vdec, (float)oscale, (int)(k / 64), (int)m, (int)n, 0x87878787u, 0x38383838u);        \
        else                                                                                                  \
            gemm_k<true, KS_, SPW_, U_, 8, true><<<(unsigned)(n / 16), KS_ * 32, 0, st>>>(                    \
                reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), \
                reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()), \
                (float)vdec, (float)oscale, (int)(k / 64), (int)m, (int)n, 0x87878787u, 0x38383838u);        \
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "rt: g12m launch");                                   \
        return;                                                                                               \
    }
#define RTMQ(KS_, SPW_, U_)                                                                                   \
    if (q == 1 && ks == KS_ && spw == SPW_ && u == U_) {                                                     \
        if (!has_sub)                                                                                         \
            gemm_kq<KS_, SPW_, U_, 8, false><<<(unsigned)(n / 16), KS_ * 32, 0, st>>>(                        \
                reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), \
                reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()), \
                (float)vdec, (float)oscale, (int)(k / 64), (int)m, (int)n, 0x87878787u, 0x38383838u);        \
        else                                                                                                  \
            gemm_kq<KS_, SPW_, U_, 8, true><<<(unsigned)(n / 16), KS_ * 32, 0, st>>>(                         \
                reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), \
                reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()), \
                (float)vdec, (float)oscale, (int)(k / 64), (int)m, (int)n, 0x87878787u, 0x38383838u);        \
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "rt: g12mq launch");                                  \
        return;                                                                                               \
    }
RTM(8, 2, 1) RTM(16, 4, 2) RTMQ(16, 8, 2) RTMQ(16, 4, 2)
#undef RTM
#undef RTMQ
    TORCH_CHECK(false, "rt: no g12m instantiation ", ks, " ", spw, " ", u, " ", q);
}
'''

_RT_CPP = r'''
void rt_wg(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor cnt, int64_t cfg_id);
void rt_r1(torch::Tensor x, torch::Tensor w, torch::Tensor out);
void rt_g12v(torch::Tensor wp, torch::Tensor x, torch::Tensor y, torch::Tensor pt, double vdec, double oscale,
             int64_t n, int64_t k, int64_t ks, int64_t spw, int64_t u, int64_t q, int64_t has_sub);
void rt_g12m(torch::Tensor wp, torch::Tensor x, torch::Tensor y, torch::Tensor pt, double vdec, double oscale,
             int64_t m, int64_t n, int64_t k, int64_t ks, int64_t spw, int64_t u, int64_t q, int64_t has_sub);
'''

import hashlib as _rt_hashlib
_rt_ext = _LvExt(
    name="okc_rt_w18_" + _rt_hashlib.md5(_RT_SRC.encode()).hexdigest()[:8],
    cpp_sources=[_RT_CPP],
    cuda_sources=[_RT_SRC],
    functions=["rt_wg", "rt_r1", "rt_g12v", "rt_g12m"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
    verbose=False,
)
_RT_WG = {8: (0, 8, 32), 16: (1, 16, 32), 32: (2, 32, 16), 128: (6, 64, 16), 256: (9, 64, 8)}            # m bucket (upper edge) -> (cfg id, T, S); cfg ids index the C++ switch
_RT_CNT = 2048             # per cfg id: [0, 1024) arrival counters per tile, [1024, 2048) zero flags
_RT_MAX_CTAS = 132         # split-K CTAs spin on the ks == 0 CTA of their tile: every CTA must be co-resident
_RT_G12R = {('unpooler', 8): (16, 4, 2), ('o', 1): (8, 2, 1), ('qkv_gate', 1): (16, 8, 2, 1), ('o', 8): (8, 2, 1), ('unpooler', 1): (16, 4, 4, 1), ('pooler', 1): (8, 16, 4, 1), ('pooler', 8): (16, 8, 2, 1), ('qkv_gate', 8): (16, 8, 2, 1)}        # (layer, 1 | 8) -> (KS, SPW, U[, Q]): g12 gemv_k at m = 1, gemm_k MT 8 at m 2..8


def _rt_split(w):
    w = w.float()
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    return hi, lo


def _rt_pack_wg(hi, lo):
    """hi, lo [256, 8192] bf16 -> [4 (64-expert tile), 128 (k-tile), 2 (hi, lo), 64 rows, 8 chunks (SW128), 8],
    chunk c of row r stored at c ^ (r & 7) (a pure permutation); None unless it unpacks bit-exactly."""
    n, k = hi.shape
    if n != 256 or k != 8192:
        return None
    sw = (torch.arange(8, device=hi.device).view(1, 8) ^ (torch.arange(64, device=hi.device).view(64, 1) & 7))
    idx = sw.view(1, 1, 1, 64, 8, 1).expand(4, 128, 2, 64, 8, 8)
    src = torch.stack([hi, lo], 0).view(2, 4, 64, 128, 8, 8).permute(1, 3, 0, 2, 4, 5)   # et, kt, h, r, c, e
    pk = torch.gather(src, 4, idx).contiguous()
    back = torch.gather(pk, 4, idx).permute(2, 0, 3, 1, 4, 5).reshape(2, 256, 8192)
    return pk if (torch.equal(back[0], hi) and torch.equal(back[1], lo)) else None


def prepare(weights):
    state = _rt_prev.prepare(weights)
    w = weights["router"]
    dev = w.device if w.is_cuda else torch.device("cuda")
    if torch.cuda.get_device_properties(dev).multi_processor_count < _RT_MAX_CTAS:
        return state
    w32 = w.to(dev).float().contiguous()
    hi, lo = _rt_split(w32)
    pk = _rt_pack_wg(hi, lo)
    if pk is not None:
        state["rt_wg"] = pk
        state["rt_cnt"] = torch.zeros(13 * _RT_CNT, dtype=torch.int32, device=dev)
    if w32.shape == (256, 8192):
        state["rt_w32"] = w32
    return state


def _rt_router(x, state, m):
    if not (x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[0] == m and x.shape[1] == 8192
            and x.is_contiguous() and x.data_ptr() % 16 == 0):
        return None
    if m == 1:
        w32 = state.get("rt_w32")
        if w32 is None:
            return None
        out = torch.empty((1, 256), dtype=torch.float32, device=x.device)
        _rt_ext.rt_r1(x, w32, out)
        return out
    pk = state.get("rt_wg")
    if pk is None:
        return None
    for i, (edge, (cid, t, s)) in enumerate(sorted(_RT_WG.items())):
        lo_edge = sorted(_RT_WG)[i - 1] if i else 1
        if lo_edge < m <= edge:
            if 4 * ((m + t - 1) // t) * s > _RT_MAX_CTAS:
                return None
            out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
            _rt_ext.rt_wg(x, pk, out, state["rt_cnt"][cid * _RT_CNT:(cid + 1) * _RT_CNT], cid)
            return out
    return None


def _rt_g12(x, state, layer, m, n, k):
    ent = _RT_G12R.get((layer, 1 if m == 1 else 8 if 2 <= m <= 8 else 0))
    pk = state.get("g12_" + layer)
    if ent is None or pk is None:
        return None
    ks, spw, u = ent[:3]
    q = ent[3] if len(ent) > 3 else 0
    if not (pk["K"] == k and n <= pk["N"] and n % 16 == 0 and k // 64 == ks * spw and spw % u == 0
            and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[0] == m and x.shape[1] == k):
        return None
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    hs = 1 if pk.get("has_sub", False) else 0
    if m == 1:
        _rt_ext.rt_g12v(pk["packed"], x, out, pk["pt"], _g12c.VDEC, 2.0 ** -pk["ks"], n, k, ks, spw, u, q, hs)
    else:
        _rt_ext.rt_g12m(pk["packed"], x, out, pk["pt"], _g12c.VDEC, 2.0 ** -pk["ks"], m, n, k, ks, spw, u, q, hs)
    return out


def kernel_fn(data, state):
    cfg = data["config"]
    if cfg["layer"] == "router" and cfg["n"] == 256 and cfg["k"] == 8192:
        out = _rt_router(data["x"], state, cfg["m"])
        if out is not None:
            return out
    elif _RT_G12R:
        out = _rt_g12(data["x"], state, cfg["layer"], cfg["m"], cfg["n"], cfg["k"])
        if out is not None:
            return out
    return _rt_prev.kernel_fn(data, state)

# ===================================================================================================
# [proj-gemm] pk layer (make_pk_layer.py; LOG "[proj-gemm] m=128 / 256 re-look"): big-tile split-K bf16 GEMM.
# out[m, n] bf16 = x @ W^T, fp32 accumulation, W bit-identical (used in place through a TMA tensor map).
#   CTA tile 128 tokens (wgmma M, 2 consumer warpgroups x m64) x BN W rows (wgmma N) x a K slice; grid
#   (n / BN, m / 128, S). At 2 token tiles the CTA pair sharing a W tile is a cluster (1, 2, 1): each issues half the
#   W box multicast to both. Split-K exchange per consumer warp (16 token rows, owned by K slice warp % S): non-owners
#   store fp32 fragment rows to a workspace, bar.sync, one atom.add.release.gpu on the tile counter (generation
#   target old - old % S + S, never reset); owners ld.acquire, add, store bf16 by stmatrix + TMA (rows past m
#   clipped). Every CTA of a tile must be co-resident: grids stay <= 132 CTAs.
#   Routes: {('pooler', 4096, 8192): (241, 256, 128, 2)} ((layer, n, k) -> (m lo, m hi, BN, S));
#   everything else falls through to the previous layer unchanged.
import types as _pk_types

_pk_prev = _pk_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)

_PK_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace pk {
#define DINL __device__ __forceinline__

DINL unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_arrive_remote(unsigned bar_cluster) {
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void tma_2d(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DINL void tma_2d_mc(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar, unsigned short mask) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                 " [%0], [%1, {%2, %3}], [%4], %5;"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
DINL void tma_store_2d(const CUtensorMap* map, unsigned src, int c0, int c1) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
                 :: "l"((uint64_t)map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
DINL void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DINL void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DINL void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DINL void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL unsigned cluster_ctarank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DINL void cluster_sync_all() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DINL unsigned mapa_u32(unsigned addr, unsigned rank) {
    unsigned r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}
DINL unsigned atom_add_release_gpu(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
DINL unsigned ld_acquire_gpu(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
template <int N> DINL void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> DINL void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }
DINL void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DINL void stmatrix_x4(unsigned addr, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DINL unsigned pack_bf16(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned*>(&v);
}
DINL unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
DINL uint64_t desc_sw128(unsigned saddr) {
    return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}

DINL void wgmma_ss_n64(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n128(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n192(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n256(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "l"(da), "l"(db), "r"(acc));
}


template <int BN> DINL void wgmma_bn(float* d, uint64_t da, uint64_t db, int acc) {
    if constexpr (BN == 256) wgmma_ss_n256(d, da, db, acc);
    else if constexpr (BN == 192) wgmma_ss_n192(d, da, db, acc);
    else if constexpr (BN == 128) wgmma_ss_n128(d, da, db, acc);
    else wgmma_ss_n64(d, da, db, acc);
}

constexpr int TT = 128;                                // tokens per CTA tile (2 consumer warpgroups x m64)
constexpr int SMEM_MAX = 232448 - 1024 - 256;
// a ring stage holds KPS k-tiles: [x kt 0 .. KPS-1 | W kt 0 .. KPS-1]
template <int BN, int KPS> __host__ __device__ constexpr int stage_bytes() { return KPS * (TT + BN) * 128; }
template <int BN, int KPS> __host__ __device__ constexpr int nst_for() {
    return SMEM_MAX / stage_bytes<BN, KPS>() > 8 ? 8 : SMEM_MAX / stage_bytes<BN, KPS>();
}
template <int BN, int KPS> __host__ __device__ constexpr int smem_bytes() {
    return nst_for<BN, KPS>() * stage_bytes<BN, KPS>() + 1024 + 256;
}

// MODE 0 full | 4 no loads (wgmma on stale smem) | 6 no output (exchange still runs) | 7 no exchange (S slices
// each store their own partial as if owner: wrong values, timing of the exchange-free kernel)
template <int BN, int MC, int MODE, int KPS = 1, int FENCE = 0>
__global__ void __launch_bounds__(384, 1) pk_gemm(const __grid_constant__ CUtensorMap tmx,   // x [M, K], box [64, 128]
                                                  const __grid_constant__ CUtensorMap tmw,   // W [N, K], box [64, BN / MC]
                                                  const __grid_constant__ CUtensorMap tmo,   // out [M, N], box [64, 16]
                                                  float* __restrict__ ws, unsigned* __restrict__ cnt,
                                                  int M, int N, int NKT, int S,
                                                  unsigned long long* __restrict__ tbuf) {
    constexpr int XB = TT * 128, WB = BN * 128, SB = stage_bytes<BN, KPS>(), WH = WB / MC;
    constexpr int NST = nst_for<BN, KPS>();
    constexpr int NJ = BN / 8;                          // 8-column fragment blocks per row
    constexpr int NCH = (BN + 63) / 64;                 // 64-column output chunks (last may be partial)
    static_assert(NST >= 3, "ring");
    static_assert(MC == 1 || MC == 2, "cluster");
    static_assert(BN % (8 * MC) == 0, "W half box rows");
    static_assert(BN % 64 == 0, "64-column TMA store chunks must not cross into the next tile");
    extern __shared__ char smem_raw[];
    const unsigned sraw = smem_u32(smem_raw);
    const unsigned base = (sraw + 1023u) & ~1023u;
    const unsigned fullb = base + NST * SB, emptyb = fullb + 8 * NST, infob = emptyb + 8 * NST;
    unsigned* info = reinterpret_cast<unsigned*>(smem_raw + (infob - sraw));
    const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
    const int tn = blockIdx.x, tm = blockIdx.y, ks = blockIdx.z;
    const int n0 = tn * BN, m0 = tm * TT;
    // K split in whole stages (NKT % KPS == 0, host-checked): no runtime predicate around the wgmmas (ptxas would
    // inject warpgroup.arrive fences and serialize them, C7519)
    const int nsg = NKT / KPS, sg0 = (nsg * ks) / S, nk = (nsg * (ks + 1)) / S - sg0, kt0 = sg0 * KPS;
    const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const unsigned crank = MC > 1 ? cluster_ctarank() : 0u;
    if (tbuf && tid == 0) {
        tbuf[cta * 8 + 0] = gtimer();
        tbuf[cta * 8 + 5] = clock64();
    }
    if (tid == 0) {
        for (int s = 0; s < NST; s++) {
            mbar_init(fullb + 8 * s, 1);
            mbar_init(emptyb + 8 * s, 8 * MC);                // every consumer warp of both CTAs releases
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (MC > 1) cluster_sync_all(); else __syncthreads();

    if (wg == 0) {
        reg_dec<40>();
        if (tid == 0) {
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmx) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmw) : "memory");
            for (int i = 0; i < nk; i++) {
                const int s = i % NST;
                if (i >= NST) mbar_wait(emptyb + 8 * s, ((i / NST) & 1) ^ 1);
                const unsigned fb = fullb + 8 * s, st = base + s * SB;
                if (MODE == 4) { mbar_arrive(fb); continue; }
                mbar_expect_tx(fb, SB);                         // own x tiles + the whole W tiles (both halves)
                for (int j = 0; j < KPS; j++) {
                    const int kc = (kt0 + i * KPS + j) * 64;
                    tma_2d(st + j * XB, &tmx, kc, m0, fb);
                    if (MC > 1) tma_2d_mc(st + KPS * XB + j * WB + crank * WH, &tmw, kc, n0 + (int)crank * (BN / MC), fb,
                                          (unsigned short)3);
                    else tma_2d(st + KPS * XB + j * WB, &tmw, kc, n0, fb);
                }
            }
        }
        __syncwarp();
        if (MC > 1) cluster_sync_all();                          // matches the consumers' exit barrier
        return;
    }

    reg_inc<232>();
    const int c = wg - 1, warp = (tid >> 5) & 3, gw = c * 4 + warp;
    const int ctid = tid & 127;
    if (ctid == 0 && c == 0) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmo) : "memory");
    float acc[BN / 2];
    const unsigned peer = MC > 1 ? (crank ^ 1u) : 0u;
    for (int i = 0; i < nk; i++) {
        const int s = i % NST;
        mbar_wait(fullb + 8 * s, (i / NST) & 1);
        if (tbuf && i == 0 && tid == 128) tbuf[cta * 8 + 1] = gtimer();
        const unsigned xs = base + s * SB + c * 64 * 128, wsm = base + s * SB + KPS * XB;
        wg_fence();
#pragma unroll
        for (int j = 0; j < KPS; j++) {
#pragma unroll
            for (int q = 0; q < 4; q++)
                wgmma_bn<BN>(acc, desc_sw128(xs + j * XB + q * 32), desc_sw128(wsm + j * WB + q * 32),
                             (i | j | q) ? 1 : 0);
        }
        wg_commit();
        wg_wait<1>();
        if (i > 0 && lane == 0) {
            const unsigned eb = emptyb + 8 * ((i - 1) % NST);
            mbar_arrive(eb);
            if (MC > 1) mbar_arrive_remote(mapa_u32(eb, peer));
        }
    }
    wg_wait<0>();
    if (lane == 0 && nk > 0) {
        const unsigned eb = emptyb + 8 * ((nk - 1) % NST);
        mbar_arrive(eb);
        if (MC > 1) mbar_arrive_remote(mapa_u32(eb, peer));
    }
    if (nk == 0) {
#pragma unroll
        for (int j = 0; j < BN / 2; j++) acc[j] = 0.f;
    }
    if (tbuf && tid == 128) tbuf[cta * 8 + 2] = gtimer();

    // split-K exchange: warp gw (rows [16 gw, 16 gw + 16) of the tile) is owned by K slice gw % S
    const int tile = tm * gridDim.x + tn;
    const bool owner = (gw % S) == ks || MODE == 7;
    if (S > 1 && MODE != 7) {
        if (!owner) {
            float4* dst = reinterpret_cast<float4*>(ws) + (((size_t)tile * 8 + gw) * S + ks) * (NJ * 32) + lane;
#pragma unroll
            for (int j = 0; j < NJ; j++)
                __stcg(dst + j * 32, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
            if (FENCE) __threadfence();                     // (bar.sync + the gpu-scope release add order them)
        }
        named_bar_sync(1, 256);
        if (tid == 128) {
            const unsigned old = atom_add_release_gpu(cnt + tile, 1u);
            info[0] = old - old % (unsigned)S + (unsigned)S;    // this call's generation target
        }
        named_bar_sync(1, 256);
        if (owner) {
            const unsigned target = info[0];
            if (lane == 0)
                while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
            __syncwarp();
            const float4* src = reinterpret_cast<const float4*>(ws) + ((size_t)tile * 8 + gw) * S * (NJ * 32) + lane;
            for (int r = 0; r < S; r++) {
                if (r == ks) continue;
                const float4* p = src + (size_t)r * (NJ * 32);
#pragma unroll
                for (int j = 0; j < NJ; j++) {
                    const float4 v = __ldcg(p + j * 32);
                    acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
                }
            }
        }
    }
    if (tbuf && tid == 128) tbuf[cta * 8 + 3] = gtimer();

    // owner warps: bf16 through stmatrix into [NCH chunks][16 rows][128 B] SW128 staging (ring slots: every
    // consumer is past the mainloop), then one TMA store per chunk (rows past M / columns past N clipped)
    if (S == 1 || MODE == 7) named_bar_sync(1, 256);          // (S > 1 already synchronized above)
    if (owner && MODE != 6 && m0 + gw * 16 < M) {
        const unsigned stg = base + gw * (NCH * 2048);
#pragma unroll
        for (int cc = 0; cc < NCH; cc++) {
#pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                const int j0 = cc * 8 + 2 * jj;
                if (j0 < NJ) {
                    const unsigned r0 = pack_bf16(acc[4 * j0 + 0], acc[4 * j0 + 1]);
                    const unsigned r1 = pack_bf16(acc[4 * j0 + 2], acc[4 * j0 + 3]);
                    const unsigned r2 = j0 + 1 < NJ ? pack_bf16(acc[4 * j0 + 4], acc[4 * j0 + 5]) : 0u;
                    const unsigned r3 = j0 + 1 < NJ ? pack_bf16(acc[4 * j0 + 6], acc[4 * j0 + 7]) : 0u;
                    const int mi = lane >> 3, row = (mi & 1) * 8 + (lane & 7);
                    const int u = 2 * jj + (mi >> 1);
                    stmatrix_x4(stg + cc * 2048 + row * 128 + ((u ^ (row & 7)) << 4), r0, r1, r2, r3);
                }
            }
        }
        fence_async_smem();
        __syncwarp();
        if (lane == 0) {
#pragma unroll
            for (int cc = 0; cc < NCH; cc++)
                if (n0 + cc * 64 < N) tma_store_2d(&tmo, stg + cc * 2048, n0 + cc * 64, m0 + gw * 16);
            bulk_commit();
            bulk_wait0();
        }
    }
    if (tbuf && tid == 128) {
        tbuf[cta * 8 + 4] = gtimer();
        tbuf[cta * 8 + 6] = clock64();
    }
    if (MC > 1) cluster_sync_all();                              // the peer may still arrive on our barriers
}
}  // namespace pk

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>

static PFN_cuTensorMapEncodeTiled_v12000 pk_encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 f = nullptr;
    if (!f) {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
        TORCH_CHECK(p != nullptr, "pk: cuTensorMapEncodeTiled unavailable");
        f = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    }
    return f;
}
// row-major bf16 [rows, cols], box [64 cols, brows], SWIZZLE_128B
static CUtensorMap pk_map(const torch::Tensor& t, int rows, int cols, int brows) {
    CUtensorMap m;
    cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
    cuuint64_t gstr[1] = {(cuuint64_t)cols * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)brows};
    cuuint32_t es[2] = {1, 1};
    const CUresult r = pk_encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), gdim, gstr, box, es,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "pk: tensor map encode failed ", (int)r);
    return m;
}

template <int BN, int MC>
static void pk_run(const torch::Tensor& x, const torch::Tensor& w, torch::Tensor& out, torch::Tensor& ws,
                   torch::Tensor& cnt, int S) {
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
    const int ntn = N / BN, ntm = (M + 127) / 128;
    TORCH_CHECK(w.size(1) == K && out.size(0) == M && out.size(1) == N && N % BN == 0 && K % 64 == 0, "pk: shape");
    TORCH_CHECK(ntm == MC && ntn * ntm * S <= 132 && (K / 64) >= S, "pk: grid");
    TORCH_CHECK(S == 1 || (size_t)ntn * ntm * 8 * S * 16 * BN <= (size_t)ws.numel(), "pk: ws");
    TORCH_CHECK(ntn * ntm <= cnt.numel(), "pk: cnt");
    const CUtensorMap tx = pk_map(x, M, K, 128), tw = pk_map(w, N, K, BN / MC), to = pk_map(out, M, N, 16);
    auto fn = pk::pk_gemm<BN, MC, 0, 1>;
    constexpr int smem = pk::smem_bytes<BN, 1>();
    static bool set = false;
    if (!set) {
        TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                    "pk: smem attribute");
        set = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(ntn, ntm, S);
    cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = MC;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, fn, tx, tw, to, ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                             M, N, K / 64, S, (unsigned long long*)nullptr);
    TORCH_CHECK(e == cudaSuccess, "pk: launch failed ", cudaGetErrorString(e));
}

// x [M, K] bf16 (M <= 256), w [N, K] bf16 (as given), out [M, N] bf16, ws fp32 workspace, cnt this route's counters
void pk_launch(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t bn,
               int64_t s) {
    const bool two = x.size(0) > 128;
    if (bn == 128) { if (two) pk_run<128, 2>(x, w, out, ws, cnt, (int)s); else pk_run<128, 1>(x, w, out, ws, cnt, (int)s); }
    else if (bn == 192) { if (two) pk_run<192, 2>(x, w, out, ws, cnt, (int)s); else pk_run<192, 1>(x, w, out, ws, cnt, (int)s); }
    else TORCH_CHECK(false, "pk: BN ", bn);
}
"""

_PK_CPP = "void pk_launch(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t bn, int64_t s);\n"

_pk_ext = _LvExt(
    name="okc_pk_v13pka",
    cpp_sources=[_PK_CPP],
    cuda_sources=[_PK_SRC],
    functions=["pk_launch"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
    verbose=False,
)
_PK_ROUTES = {('pooler', 4096, 8192): (241, 256, 128, 2)}
_PK_MAX_CTAS = 132


def prepare(weights):
    state = _pk_prev.prepare(weights)
    dev = state["pooler"].device if "pooler" in state else torch.device("cuda")
    if torch.cuda.get_device_properties(dev).multi_processor_count < _PK_MAX_CTAS:
        return state
    wsn, ncnt = 64, 0
    for (layer, n, k), (mlo, mhi, bn, s) in _PK_ROUTES.items():
        ntm = (mhi + 127) // 128
        wsn = max(wsn, (n // bn) * ntm * 8 * s * 16 * bn)
        ncnt += (n // bn) * ntm
    state["pk_ws"] = torch.empty(wsn, dtype=torch.float32, device=dev)
    state["pk_cnt"] = torch.zeros(max(ncnt, 1), dtype=torch.int32, device=dev)
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    r = _PK_ROUTES.get((layer, n, k))
    if r is not None and "pk_ws" in state and r[0] <= m <= r[1]:
        mlo, mhi, bn, s = r
        x, w = data["x"], state.get(layer)
        if (w is not None and w.dtype == torch.bfloat16 and w.is_contiguous() and tuple(w.shape) == (n, k)
                and w.data_ptr() % 16 == 0 and x.dtype == torch.bfloat16 and x.is_contiguous()
                and x.data_ptr() % 16 == 0 and tuple(x.shape) == (m, k)
                and (n // bn) * ((m + 127) // 128) * s <= _PK_MAX_CTAS):
            off = 0
            for key, (a, b, bn2, s2) in _PK_ROUTES.items():
                if key == (layer, n, k):
                    break
                off += (key[1] // bn2) * ((b + 127) // 128)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _pk_ext.pk_launch(x, w, out, state["pk_ws"], state["pk_cnt"][off:], bn, s)
            return out
    return _pk_prev.kernel_fn(data, state)

# ===================================================================================================
# [proj-codec] m128 layer v9 (pcodec_mk_m128w.py; LOG "[proj-codec]"): the m128 layer v8 below with WF 3 = the 13-bit
# window code: g12 words + one E bit plane per 16-row slab (4-bit high exponent field, 32 binades: the official weights'
# nonzero exponents span 26-32 binades), so only exact zeros (0-8 per tensor) escape and EM 5's fix runs on <= 1 escape
# per CTA instead of 20-60. torch.equal-gated through g13 decode_ref (kernel-op emulation). Intercepts its routes first.
# [proj-m128] m128 layer v8 (make_m128_layer8.py; LOG "[proj-m128]"): 12-bit pj GEMM for the m 65..128 bucket of the
# pooler / unpooler / qkv_gate projections (the base runs bf16 pj BN64 or cuBLAS there). pj_gen8 = pj_gen5's Hopper
# warp-specialized GEMM (swap-AB wgmma, TMA producer warp, 2 consumer warpgroups, 1 CTA/SM, BN 128 BT 128) with
#   WF 1: W in the lossless 12-bit g12 code (the base's _g12c.encode(natural=True), torch.equal-gated through
#         decode_ref; _pj12_pack with BN 128), decoded in-register into the wgmma RS A operand;
#   EM 6: escapes (zeros / far tail, ~7e-5 of the weights, decoded as 2^-15 in the scaled domain) are fixed exactly on
#         the tensor core by the k-split CTA that streams them: a 1 KB per-CTA metadata block (own escapes in k order,
#         per-stage offsets, stage mask) is fetched once; an otherwise idle producer-side warp copies each escape's x
#         column out of the ring's x tile into a SW128 B tile Xe[BT][64] while the stage is resident; after the loop the
#         consumers add A x Xe over 16-escape chunks with A = w_e (exact bf16) and A = -2^-15 at (row, slot) as RS
#         fragments; the exact 2^-ks rescale is at the store;
#   split-K SK over grid z with a register-direct, counter-free exchange: each CTA stores the token groups it does not
#         own straight from its wgmma fragments (XB 1: bf16 partials, ~1.4e-3 rel-L2 of a 1e-2 tolerance; probe rows
#         exact) as 8-byte strong stores into the owner's slab; the slab holds an all-ones sentinel between calls (cvt
#         NaN is canonical, a sentinel-valued partial is remapped), the owner polls its units until none is the
#         sentinel, re-arms them and adds register by register (all CTAs co-resident: grid <= 132, 1 CTA / SM).
# Everything else (and any shape / layout the gate below rejects) falls through to the previous layer unchanged.
import types as _m128w_types

_m128w_prev = _m128w_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)

_M128W_SRC = r'''// [proj-def] escape capture switches (pb/pd_mk_a.py): PD_EM5 = the EM 5 / 9 capture path
#define PD_EM5 (EM == 5 || EM == 9)
#define PD_CAPB 2
#define PD_XB27 (XB == 2 || XB == 7 || XB == 8)
#define PD_CAPW ((SK >= 7 && PD_XB27 && PD_EM5) ? 2 : 1)

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

namespace pj {
#define DINL __device__ __forceinline__

DINL unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void bulk_g2s(unsigned dst, const void* src, unsigned bytes, unsigned bar, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DINL void bulk_s2cluster(unsigned dst_cluster, unsigned src_cta, unsigned bytes, unsigned bar_cluster) {
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DINL void tma_2d(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
// XM 2: x rows [BT/2 * rank, +BT/2) of the k-tile land at the same CTA-relative offset in both CTAs of the pair
DINL void tma_2d_mcast(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar, unsigned short mask) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
// plain (CTA-scope) arrive on a peer CTA's mbarrier (the .release.cluster form serialized the consumers: +6 us / 16 stages)
DINL void mbar_arrive_remote(unsigned bar_cluster) {
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster) : "memory");
}
DINL unsigned short lds_u16(unsigned a) {
    unsigned short v;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
    return v;
}
DINL void sts_u16(unsigned a, unsigned short v) { asm volatile("st.shared.u16 [%0], %1;" :: "r"(a), "h"(v) : "memory"); }
DINL void sts128(unsigned a, uint4 v) {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DINL uint64_t policy_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
DINL void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL unsigned cluster_ctarank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DINL void cluster_sync_all() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DINL unsigned mapa_u32(unsigned addr, unsigned rank) {
    unsigned r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}
DINL float4 ld_cluster_f4(unsigned addr) {
    float4 v;
    asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
    return v;
}
DINL unsigned atom_add_release_gpu(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
DINL unsigned atom_add_acqrel_gpu(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
DINL void red_add_f4(float* p, float4 v) {
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DINL void st_release_gpu(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DINL unsigned ld_acquire_gpu(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
DINL void bulk_reduce_add_f32(void* gdst, unsigned ssrc, unsigned bytes) {
    asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                 :: "l"(gdst), "r"(ssrc), "r"(bytes) : "memory");
}
DINL void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
// [proj-b] XB 2 epilogue helpers
DINL void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DINL void tma_reduce_add_2d(const CUtensorMap* map, int c0, int c1, unsigned src) {
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
DINL void red_v4_bf16x2(__nv_bfloat16* p, uint4 v) {
    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DINL void tma_store_2d(const CUtensorMap* map, int c0, int c1, unsigned src) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
DINL void stsm_x4_trans(unsigned addr, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DINL void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DINL void st_relaxed_b64(void* p, unsigned long long v) {
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
DINL unsigned long long ld_relaxed_b64(const void* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
constexpr unsigned long long XL_SENT = 0xFFFFFFFFFFFFFFFFull;   // EM 6 empty unit (never produced: cvt / wgmma NaN is canonical)
constexpr unsigned long long XL_CANON = 0x7FFF7FFF7FFF7FFFull;  // what a (impossible) sentinel-valued partial is stored as
template <int N> DINL void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> DINL void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }

DINL void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// K-major SW128 smem descriptor: start>>4, LBO field 1 (unused for swizzled K-major), SBO 1024 B, mode 1 (128B)
DINL uint64_t desc_sw128(unsigned saddr) {
    return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}

DINL void wgmma_ss_n8(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n8(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n16(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n16(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n32(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n32(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n64(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n64(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n128(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n128(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n256(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n256(float* d, const unsigned* a, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}


template <int BT> DINL void wgmma_rs_bt(float* d, const unsigned* a, uint64_t db, int acc) {
    if constexpr (BT == 256) wgmma_rs_n256(d, a, db, acc);
    else if constexpr (BT == 128) wgmma_rs_n128(d, a, db, acc);
    else if constexpr (BT == 64) wgmma_rs_n64(d, a, db, acc);
    else if constexpr (BT == 32) wgmma_rs_n32(d, a, db, acc);
    else if constexpr (BT == 16) wgmma_rs_n16(d, a, db, acc);
    else wgmma_rs_n8(d, a, db, acc);
}
DINL uint4 lds128(unsigned a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
// g12 decode of one k16 step of an A fragment: low bytes LA (A0..A3) / LB (B0..B3), sign/h nibbles X ->
// a0 = (row g, k0..k0+1), a1 = (g+8, k0..), a2 = (g, k0+8..), a3 = (g+8, k0+8..) bf16 pairs (2^ks-scaled)
DINL void g12_dec(unsigned la, unsigned lb, unsigned x, unsigned m, unsigned c, unsigned* a) {
    const unsigned ha = (x & m) | c;
    const unsigned hb = (__funnelshift_l(x, x, 4) & m) | c;
    a[0] = __byte_perm(la, ha, 0x5140);
    a[1] = __byte_perm(la, ha, 0x7362);
    a[2] = __byte_perm(lb, hb, 0x5140);
    a[3] = __byte_perm(lb, hb, 0x7362);
}
// 13-bit window decode (WF 3): X as g12 (s at bit 7, h & 7 at bits 0-2 of each byte; rotate 4 for the B half), bit 3 of h
// from the E plane (pre-shifted so the fragment's bit sits at bit 3 of each byte); high byte = s<<7 | 0x30 | h
DINL void g13_dec(unsigned la, unsigned lb, unsigned x, unsigned ea, unsigned eb, unsigned m, unsigned c, unsigned* a) {
    const unsigned ha = (((x & 0xF7F7F7F7u) | (ea & 0x08080808u)) & m) | c;
    const unsigned xr = __funnelshift_l(x, x, 4);
    const unsigned hb = (((xr & 0xF7F7F7F7u) | (eb & 0x08080808u)) & m) | c;
    a[0] = __byte_perm(la, ha, 0x5140);
    a[1] = __byte_perm(la, ha, 0x7362);
    a[2] = __byte_perm(lb, hb, 0x5140);
    a[3] = __byte_perm(lb, hb, 0x7362);
}
DINL unsigned lds32(unsigned a) {
    unsigned v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
template <int BT> DINL void wgmma_bt(float* d, uint64_t da, uint64_t db, int acc) {
    if constexpr (BT == 256) wgmma_ss_n256(d, da, db, acc);
    else if constexpr (BT == 128) wgmma_ss_n128(d, da, db, acc);
    else if constexpr (BT == 64) wgmma_ss_n64(d, da, db, acc);
    else if constexpr (BT == 32) wgmma_ss_n32(d, da, db, acc);
    else if constexpr (BT == 16) wgmma_ss_n16(d, da, db, acc);
    else wgmma_ss_n8(d, da, db, acc);
}

DINL unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
DINL float4 f4scale(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
DINL unsigned pack_bf16x2(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&p);
}
DINL uint4 pack_bf16x8(float4 a, float4 b) {
    return make_uint4(pack_bf16x2(a.x, a.y), pack_bf16x2(a.z, a.w), pack_bf16x2(b.x, b.y), pack_bf16x2(b.z, b.w));
}
DINL float2 unpack_bf16x2(unsigned u) {
    const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&u);
    return __bfloat1622float2(p);
}
DINL void unpack_bf16x8(uint4 u, float4& a, float4& b) {
    const float2 p0 = unpack_bf16x2(u.x), p1 = unpack_bf16x2(u.y), p2 = unpack_bf16x2(u.z), p3 = unpack_bf16x2(u.w);
    a = make_float4(p0.x, p0.y, p1.x, p1.y); b = make_float4(p2.x, p2.y, p3.x, p3.y);
}
DINL void store_bf16x8(__nv_bfloat16* p, float4 a, float4 b) {
    *reinterpret_cast<uint4*>(p) = pack_bf16x8(a, b);
}
DINL float4 f4add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
DINL void store_bf16x4(__nv_bfloat16* p, float4 v) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 pk;
    pk.x = *reinterpret_cast<unsigned*>(&lo);
    pk.y = *reinterpret_cast<unsigned*>(&hi);
    *reinterpret_cast<uint2*>(p) = pk;
}

constexpr int PADF = 4;              // fp32 partial tile row pad (conflict-free fragment stores)
constexpr int RING_BUDGET = 225280;
constexpr int MAXST = 16;

// WF 1: escapes per CTA held in smem (prepare checks): a [BT][8] bf16 x box each, so fewer at large BT
template <int BT> __host__ __device__ constexpr int maxe_for() { return BT <= 32 ? 64 : BT <= 64 ? 48 : 32; }
constexpr int MAXE = 64;            // the largest maxe_for (escape descriptor slots)
// WF 1: escape descriptors ED[MAXE] (int2) + per escape the x box [BT rows][8 k] bf16 around its column (TMA)
constexpr int MAXE2 = 64;            // EM 1: escapes per CTA: int2 descriptor + one bf16 x column [BT] each (+ stage offsets)
// EM 2: one 1024 B per-CTA metadata block, fetched by a single TMA bulk at kernel start: ED[64] int2 @0 ((r << 16) | k,
// w scaled), SOFF[KTS + 1] @512 (escape list offsets per stage), WMASK[8] u64 @800 (escapes per consumer warp = 16-row
// slab), stage mask u64 @896, ne @904; then the captured x columns [MAXE2][BT] bf16
constexpr int META_BYTES = 1024, META_SOFF = 512, META_WMASK = 800, META_MASK = 896, META_NE = 904;
// EM 3: one 3072 B metadata block per ROW TILE (all S k-split CTAs read the same one): ED[256] int2 @0 ((r << 16) | k,
// w scaled) sorted by (row, k), ROFF[BN + 1] @2048 (per-row offsets), ne @2576; then the x values of every escape for
// this CTA's owned token slice, XC[e][TPC] bf16 (16 KB: MAXE3 * TPC * 2), gathered from global x by the capture warps
constexpr int META3_BYTES = 3072, META3_ROFF = 2048, META3_NE = 2576, XC3_BYTES = 16384;
// EM 4: one 4096 B block per CTA: own escapes (this k-range, k order) ED[64] int2 @0, SOFF[KTS + 1] @512, GIDX[64] u16
// @784 (index of each own escape in the row tile's row-sorted list), stage mask u64 @952, ne_own @960, ne_tile @964;
// the row tile's row-sorted list ED_T[256] int2 @1024 and ROFF[BN + 1] @3072 (identical in the S CTAs of a tile).
// During the loop the capture warp fills XC[e_own][BT] bf16 from the ring (16 KB after the block); after the loop the
// owned-token slices of those columns travel with the split-K exchange and land in MXV[e_tile][TPC] (ring region).
constexpr int META4_BYTES = 4096, M4_SOFF = 512, M4_GIDX = 784, M4_MASK = 952, M4_NE = 960, M4_NET = 964, M4_EDT = 1024,
              M4_ROFF = 3072, MXV_OFF = 32768;
// EM 8: one 3072 B block per ROW TILE: the row tile's escapes sorted by (k, row) ED_T[256] int2 @0, KOFF[NKT + 1] @2048
// (per k-tile offsets); then (CTA-local smem) XD[64] int2 @3072 (row, w of each capture slot), 4 chunk barriers @3584,
// KC[MAXST] int2 @3648 (per ring slot: k-group, escapes before this stage), NE8 @3776; Xe at +4096
constexpr int META8_BYTES = 3072, M8_KOFF = 2048, XD8_OFF = 3072, XF8_OFF = 3584, KC8_OFF = 3648, NE8_OFF = 3776, XE8_OFF = 4096;
template <int BT, int S> __host__ __device__ constexpr int tpc_for() { return ((BT / 8 + S - 1) / S) * 8; }
template <int BT, int S> __host__ __device__ constexpr int maxe3_for() {
    return XC3_BYTES / (tpc_for<BT, S>() * 2) < 256 ? XC3_BYTES / (tpc_for<BT, S>() * 2) : 256;
}
template <int BT, int WF, int EM = 0> __host__ __device__ constexpr int xe_bytes() {
    return WF == 0 ? 0 : EM == 8 ? XE8_OFF + BT * 128 : EM >= 5 ? META_BYTES + BT * 128 + (EM == 7 ? 64 : 0) : EM == 4 ? META4_BYTES + MAXE2 * BT * 2 : EM == 3 ? META3_BYTES + XC3_BYTES : EM == 2 ? META_BYTES + MAXE2 * BT * 2
         : EM == 1 ? MAXE2 * 8 + MAXE2 * BT * 2 + 1024 : MAXE * 8 + maxe_for<BT>() * BT * 16;
}
// XT = x tiles per stage: KPS, or 1 for the router's interleaved hi | lo k-tiles sharing one x tile (EPI 2)
template <int BT, int BN, int KPS, int WF = 0, int XT = KPS> __host__ __device__ constexpr int sst_bytes() {
    return KPS * (WF == 2 ? 0 : WF == 3 ? BN * 104 : WF ? BN * 96 : BN * 128) + XT * BT * 128;
}
template <int BT, int BN> __host__ __device__ constexpr int ring_budget_for() {
    return (BT == 256 && BN == 64) ? 229376 : RING_BUDGET;
}
template <int BT, int BN, int KPS, int WF = 0, int XT = KPS, int EM = 0> __host__ __device__ constexpr int nst_for() {
    return (ring_budget_for<BT, BN>() - xe_bytes<BT, WF, EM>()) / sst_bytes<BT, BN, KPS, WF, XT>() > MAXST
         ? MAXST : (ring_budget_for<BT, BN>() - xe_bytes<BT, WF, EM>()) / sst_bytes<BT, BN, KPS, WF, XT>();
}
template <int BT, int BN> __host__ __device__ constexpr int part_bytes() { return BT * (BN + PADF) * 4; }
// DSMEM push: (CK-1) receive slots of ceil(BT/CK) partial rows after the partial tile
template <int BT, int BN, int CK> __host__ __device__ constexpr int recv_bytes() {
    return 0 * CK;
}
// [0, areg): ring, later the fp32 partial tile | [areg, +xe_bytes): WF 1 escape descriptors + x boxes | barriers
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS, int EM = 0> __host__ __device__ constexpr int areg_bytes() {
    return nst_for<BT, BN, KPS, WF, XT, EM>() * sst_bytes<BT, BN, KPS, WF, XT>() > part_bytes<BT, BN>() + recv_bytes<BT, BN, CK>()
         ? nst_for<BT, BN, KPS, WF, XT, EM>() * sst_bytes<BT, BN, KPS, WF, XT>() : part_bytes<BT, BN>() + recv_bytes<BT, BN, CK>();
}
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS, int EM = 0> __host__ __device__ constexpr int bar_off() {
    return areg_bytes<BT, BN, KPS, CK, WF, XT, EM>() + xe_bytes<BT, WF, EM>();
}
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS, int EM = 0> __host__ __device__ constexpr int smem_bytes() {
    return bar_off<BT, BN, KPS, CK, WF, XT, EM>() + 2 * MAXST * 8 + 48 + 1024;
}

// MODE 0 = full; 2 = W loads only (consumers wait + release; epilogue runs on zeros);
// 4 = no loads (producer arrives, wgmma on stale smem: the consumer-structure ceiling); 5 = W loads + wgmma, no x
// EPI 0: bf16 out (split-K by CK / SK as above). EPI 1 (router): fp32 out, W k-tiles past NKX reuse x k-tile
// kt mod NKX (hi | lo stacked along K), split-K SK by red.global.add into the output, which the ks == 0 CTA
// zeroes at kernel start (idle producer warps) and publishes with a per-tile generation flag.
// EM 1 (WF 1, BN 128): no smem x-box table; esc_off is [N/BN][nstg + 1] stage-granular offsets into the (row tile, k)-
// sorted escape list; the consumer warps copy each escape's x column [BT] out of the ring's x tile while the stage is
// resident (4 LDS.16 + 4 STS.16 per lane per escape) and the epilogue applies w x - 2^-15 x from those columns.
// XM 2: clusters of 2 CTAs along grid x (row tiles rt, rt + 1 share the x tile): each CTA TMA-multicasts its half of
// the x box to both, the empty barriers count both CTAs' consumer warps (local + remote arrive).
// TS 1 (BN 64): both consumer WGs consume every stage, WG c computing tokens [c*BT/2, (c+1)*BT/2) of the same 64 W
// rows (wgmma N = BT/2); stages release twice as fast as with alternating WGs, so large stages (big W bulk copies,
// faster on a clean L2) keep a deep enough ring
template <int BT, int BN, int KPS, int CK, int SK, int MODE, int EPI = 0, int WF = 0, int TS = 0, int EM = 0, int XM = 1,
          int XB = 0, int IL = 0>
__global__ void __launch_bounds__(384, 1) pj_gemm(const __grid_constant__ CUtensorMap tmx,
                                                  const __grid_constant__ CUtensorMap tmxe,   // WF 1: x boxes [BT, 8]
                                                  const char* __restrict__ wp,
                                                  void* __restrict__ outv,
                                                  float* __restrict__ ws,
                                                  unsigned* __restrict__ cnt,
                                                  int M, int N, int NKT, int NKX,
                                                  unsigned long long* __restrict__ tbuf,
                                                  const int* __restrict__ esc_rk, const float* __restrict__ esc_w,
                                                  const int* __restrict__ esc_off, float wscale, unsigned dm,
                                                  unsigned dc, const __nv_bfloat16* __restrict__ xg) {
    __nv_bfloat16* __restrict__ out = reinterpret_cast<__nv_bfloat16*>(outv);
    static_assert(CK == 1 || SK == 1, "DSMEM and global split-K are exclusive");
    static_assert(EPI == 0 || CK == 1, "router epilogue reduces by red.add");
    constexpr int EPR = EPI == 2 ? 1 : EPI;                   // epilogue kind: 1 = router (fp32 red.add)
    static_assert(BN == 64 || BN == 128, "BN");
    constexpr int S = CK * SK;
    static_assert(EM == 0 || EM >= 10 || ((WF == 1 || WF == 3) && ((BN == 128 && TS == 0) || (BN == 64 && TS == 1)) && EPI == 0), "EM 1/2: 12-bit, both WGs on every stage");
    static_assert(XB == 0 || (PD_XB27 && SK >= 1 && EPI == 0 && BN % 8 == 0) || (SK > 1 && EPI == 0 && BN % 8 == 0), "XB: bf16 partials");
    static_assert(!PD_XB27 || ((EM == 5 || EM == 9) && CK == 1 && XM == 1 && ((BN == 128 && TS == 0) || (BN == 64 && TS == 1))), "XB 2/7: bf16 epilogue on EM 5/9");
    static_assert(XB != 7 || (BT == 128 && BN == 128 && TS == 0 && SK > 1), "XB 7: hybrid 25% TMA + 75% LSU epilogue");
    static_assert(XB != 8 || ((BT == 32 || BT == 128) && BN == 128 && TS == 0 && SK > 1), "XB 8: all-LSU staggered epilogue");
    static_assert(PD_CAPW == 1 || (PD_CAPW == 2 && PD_CAPB > 0 && PD_EM5 && PD_XB27), "[proj-def] second capture warp: XB 2/7, EM 5 / 9");
    static_assert(EM != 3 || ((WF == 1 || WF == 3) && BN == 128 && TS == 0 && EPI == 0 && CK == 1 && SK > 1 && XM == 1 && BT % 8 == 0),
                  "EM 3: 12-bit BN 128, global split-K, register-direct exchange");
    static_assert(IL == 0 || EM == 3, "IL: interleaved k-tiles need per-row-tile escape metadata (EM 3)");
    static_assert(EM != 4 || ((WF == 1 || WF == 3) && BN == 128 && TS == 0 && EPI == 0 && CK == 1 && SK > 1 && XM == 1 && BT % 8 == 0),
                  "EM 4: 12-bit BN 128, global split-K, register-direct exchange with escape slices");
    static_assert((EM != 10 && EM != 11 && EM != 12) || (WF == 0 && BN == 128 && TS == 0 && EPI == 0 && CK == 1 && SK > 1 && BT % 8 == 0 && IL == 0),
                  "EM 10: register-direct split-K exchange, BN 128, no escapes");
    static_assert(EM < 5 || EM >= 10 || ((WF == 1 || WF == 3) && ((BN == 128 && TS == 0) || (BN == 64 && TS == 1)) && EPI == 0 && CK == 1 && SK >= 1 && XM == 1 && BT % 8 == 0 && IL == 0),
                  "EM 5/6/9: 12-bit, tensor-core escape fix");
    constexpr int XCOL_OFF = EM == 8 ? XE8_OFF : EM >= 5 ? META_BYTES : EM == 4 ? META4_BYTES : EM == 3 ? META3_BYTES : EM == 2 ? META_BYTES : MAXE2 * 8;   // x columns
    constexpr int SOFF_OFF = EM == 2 ? META_SOFF : MAXE2 * 8 + MAXE2 * BT * 2; // EM: per-stage escape offsets
    static_assert(XM == 1 || (XM == 2 && CK == 1 && EPI == 0 && WF != 2 && BT % 16 == 0), "XM 2: x multicast pair along grid x");
    static_assert(EPI != 2 || (KPS == 2 && WF == 0), "router EPI 2: (hi, lo) k-tile pair per stage");
    static_assert(nst_for<BT, BN, KPS, WF, (EPI == 2 ? 1 : KPS), EM>() >= 3,
                  "ring too shallow: a stage is released only after its consumer issues the next one (deadlock at 2)");
    constexpr int XT = EPI == 2 ? 1 : KPS;                    // x tiles per stage
    constexpr int NST = nst_for<BT, BN, KPS, WF, XT, EM>();
    constexpr int WKT = WF == 2 ? 0 : WF == 3 ? BN * 104 : WF ? BN * 96 : BN * 128, XKT = BT * 128;   // ring W bytes per k-tile
    constexpr unsigned VDZ = WF == 3 ? 0xB000u : 0xB800u;   // -(escape decode value): -2^-31 (WF 3) / -2^-15 (WF 1)
    static_assert(WF != 2 || (BN == 64 && KPS == 1 && TS == 0 && EPI == 0),
                  "WF 2 (register-streamed 12-bit W): BN 64, alternating WGs, one k-tile per stage");
    constexpr int AREG = areg_bytes<BT, BN, KPS, CK, WF, XT, EM>();
    constexpr int WSB = KPS * WKT, SST = WSB + XT * XKT;
    constexpr int BAROFF = bar_off<BT, BN, KPS, CK, WF, XT, EM>();
    constexpr int PR = BN + PADF;                             // partial row pitch (floats)
    constexpr int RW = PR / 4, QW = BN / 4;                   // float4 per partial row / per output row slice
    constexpr bool TSP = BN == 64 && TS == 1;
    constexpr int BTW = TSP ? BT / 2 : BT;                    // tokens per consumer WG (wgmma N)
    constexpr bool ALT = BN == 64 && !TSP;                    // the two WGs alternate stages
    constexpr int STEP = ALT ? 2 : 1;
    constexpr int NCW = ALT ? 4 : 8;                          // consumer warps releasing each stage
    extern __shared__ char smem_raw[];
    const unsigned sraw = smem_u32(smem_raw);
    const unsigned base = (sraw + 1023u) & ~1023u;
    char* sm = smem_raw + (base - sraw);
    const unsigned fullb = base + BAROFF, emptyb = fullb + MAXST * 8, recvb = emptyb + MAXST * 8;
    const unsigned escb = recvb + 16;                         // WF 1: escape x boxes landed / EM 2: metadata block landed
    const unsigned capb = escb + 8;                           // EM 2: capture warp done with every stage's x columns
    const unsigned zb = recvb + 32;                           // XB 2: every token slice of this tile is zero
    const unsigned xfb = EM == 8 ? base + AREG + XF8_OFF : base + AREG + META_BYTES + BT * 128;  // EM 7/8: chunk barriers [4]
    const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
    const unsigned xpeer = XM > 1 ? (cluster_ctarank() ^ 1u) : 0u;              // XM 2: the other CTA of the pair
    const unsigned xcolb = base + AREG + XCOL_OFF;                                 // EM: x columns [e][BT] bf16
    const int rt = blockIdx.x, tt = blockIdx.y, ks = blockIdx.z;
    const int nstg = NKT / KPS;
    const int sb = (int)(((long)nstg * ks) / S), se = (int)(((long)nstg * (ks + 1)) / S);
    const int g0 = IL ? ks : sb, gs = IL ? S : 1;              // this CTA's stage i = global k-tile group g0 + i * gs
    const int KTS = IL ? (nstg - ks + S - 1) / S : se - sb;
    const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    if (tbuf && tid == 0) tbuf[cta * 8 + 0] = gtimer();
    if (tid == 0) {
        for (int s = 0; s < NST; s++) {
            mbar_init(fullb + 8 * s, 1);
            mbar_init(emptyb + 8 * s, (NCW + (EM == 2 || (EM >= 4 && EM < 10) ? (PD_EM5 ? PD_CAPW : 1) : 0)) * XM);   // EM 2/4/5/6: + the capture warp
        }
        mbar_init(recvb, 1);
        mbar_init(capb, EM == 3 ? 3 : PD_EM5 ? PD_CAPW : 1);                     // EM 3: three capture warps
        if (WF >= 1) mbar_init(escb, 1);                      // WF 1/2: escape x boxes landed (expect_tx)
        if (PD_XB27 && SK > 1) mbar_init(zb, 1);
        if (EM == 7 || EM == 8) for (int c4 = 0; c4 < 4; c4++) mbar_init(xfb + 8 * c4, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    const int tile = tt * gridDim.x + rt;
    unsigned* gen_s = reinterpret_cast<unsigned*>(sm + BAROFF + 2 * MAXST * 8 + 8);
    if (EPR == 1 && tid == 32) *gen_s = atomicAdd(cnt + tile, 1u) / (unsigned)S;   // this call's generation
    if constexpr (XM > 1) cluster_sync_all();   // the peer's barriers exist before any remote arrive / multicast lands
    __syncthreads();

    if (wg == 0) {
        reg_dec<40>();
        if (tid == 0) {
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmx) : "memory");
            const uint64_t pol = policy_evict_first();
            const char* wsrc = wp + ((size_t)rt * NKT + (size_t)g0 * KPS) * WKT;   // stage i at + i * gs * WSB
            const int t0 = tt * BT;
            const unsigned xr = XM > 1 ? cluster_ctarank() : 0u;    // XM 2: this CTA issues x rows [xr*BT/2, +BT/2) to both
            int s = 0;
            unsigned ph = 0;
            if constexpr (EM == 8) {
                int2* KC = reinterpret_cast<int2*>(sm + AREG + KC8_OFF);
                const int* KOFF = reinterpret_cast<const int*>(sm + AREG + M8_KOFF);
                int D8 = (nstg / S) / 4;                          // tile-uniform: from the shortest range
                if (nstg / S - D8 < NST) D8 = 0;
                const int F8 = KTS - D8;
                unsigned* tk = cnt + 2048 + tile;
                const unsigned TPC8 = (unsigned)(S * D8 + S);     // tickets per call: every pooled stage + one miss per CTA
                const char* wsr = wp + (size_t)rt * NKT * WKT;
                unsigned tkt = 0u, tbase = 0u;
                int cpool = 0;
                bool meta = false;
                int i = 0;
                for (;; i++) {
                    int g;
                    if (i < F8) {
                        g = sb + i;
                    } else {
                        if (D8 == 0) break;
                        if (i == F8) { tkt = atomicAdd(tk, 1u); tbase = tkt - tkt % TPC8; }
                        const unsigned loc = tkt - tbase;
                        if (loc >= (unsigned)(S * D8)) break;
                        const int r8 = (int)(loc % (unsigned)S), d8 = (int)(loc / (unsigned)S);
                        g = (int)(((long)nstg * (r8 + 1)) / S) - D8 + d8;
                        tkt = atomicAdd(tk, 1u);                  // next ticket in flight during the empty wait
                    }
                    if (i >= NST) mbar_wait(emptyb + 8 * s, ph ^ 1);
                    int cp = 0;                                   // escapes of this CTA's stages before this one (0 = unknown)
                    if (i >= NST) {
                        if (!meta) { mbar_wait(escb, 0); meta = true; }
                        cp = i <= F8 ? KOFF[(sb + i) * KPS] - KOFF[sb * KPS] : cpool;
                        if (i >= F8) cpool = cp + KOFF[(g + 1) * KPS] - KOFF[g * KPS];
                    }
                    const unsigned st = base + s * SST, fb = fullb + 8 * s;
                    KC[s] = make_int2(g, cp);
                    if (MODE == 4) { mbar_arrive(fb); if (++s == NST) { s = 0; ph ^= 1; } continue; }
                    mbar_expect_tx(fb, MODE == 2 ? WSB : SST);
                    bulk_g2s(st, wsr + (size_t)g * KPS * WKT, WSB, fb, pol);
                    if (MODE != 2) {
#pragma unroll
                        for (int j = 0; j < KPS; j++) tma_2d(st + WSB + j * XKT, &tmx, ((g * KPS + j) % NKX) * 64, t0, fb);
                    }
                    if (++s == NST) { s = 0; ph ^= 1; }
                }
                if (i >= NST) mbar_wait(emptyb + 8 * s, ph ^ 1);  // end marker in the next slot
                KC[s] = make_int2(-1, 0);
                mbar_arrive(fullb + 8 * s);
            } else
            for (int i = 0; i < KTS; i++) {
                if (i >= NST) mbar_wait(emptyb + 8 * s, ph ^ 1);
                const unsigned st = base + s * SST, fb = fullb + 8 * s;
                if (MODE == 4) { mbar_arrive(fb); if (++s == NST) { s = 0; ph ^= 1; } continue; }
                if (MODE == 5) {                       // W only from HBM, x skipped (wgmma on stale x)
                    mbar_expect_tx(fb, WSB);
                    bulk_g2s(st, wsrc + (size_t)i * gs * WSB, WSB, fb, pol);
                    if (++s == NST) { s = 0; ph ^= 1; }
                    continue;
                }
                mbar_expect_tx(fb, MODE == 2 ? WSB : SST);
                if (WSB) bulk_g2s(st, wsrc + (size_t)i * gs * WSB, WSB, fb, pol);
                if (MODE != 2) {
                    if (EPI == 2) {
                        tma_2d(st + WSB, &tmx, (sb + i) * 64, t0, fb);        // stage = x k-tile sb + i
                    } else {
#pragma unroll
                        for (int j = 0; j < KPS; j++) {
                            if constexpr (XM > 1)
                                tma_2d_mcast(st + WSB + j * XKT + xr * (BT / XM) * 128u, &tmx, (((g0 + i * gs) * KPS + j) % NKX) * 64,
                                             t0 + (int)xr * (BT / XM), fb, (unsigned short)((1u << XM) - 1u));
                            else
                                tma_2d(st + WSB + j * XKT, &tmx, (((g0 + i * gs) * KPS + j) % NKX) * 64, t0, fb);
                        }
                    }
                }
                if (++s == NST) { s = 0; ph ^= 1; }
            }
        }
        if (EM == 3 && (tid >> 5) >= 1) {
            // EM 3 capture warps: the row tile's metadata block by one bulk copy (warp 1), then the three warps gather
            // x[t][k_e] (bf16, from global x: L2-resident) for every escape e and the owned token slice t in [8 jb, 8 je)
            // into XC[e][TPC]; the owner applies the escapes to its slice after the exchange. No ring access at all.
            constexpr int TPC = tpc_for<BT, S>(), TPL = (TPC + 31) / 32, UB = TPL > 1 ? 4 : 8;
            const int cwp = (tid >> 5) - 1;
            if (cwp == 0 && lane == 0) {
                mbar_expect_tx(escb, META3_BYTES);
                bulk_g2s(base + AREG, reinterpret_cast<const char*>(esc_rk) + (size_t)rt * META3_BYTES, META3_BYTES, escb,
                         policy_evict_first());
            }
            mbar_wait(escb, 0);
            const int ne = *reinterpret_cast<const int*>(sm + AREG + META3_NE);
            const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
            const unsigned short* xs = reinterpret_cast<const unsigned short*>(xg);
            const int J = BT / 8, jb = J * ks / S, je = J * (ks + 1) / S;
            const int ntok = 8 * (je - jb);
            const int tg0 = tt * BT + 8 * jb;
            for (int e0 = cwp; e0 < ne; e0 += 3 * UB) {
                unsigned short v[UB][TPL];
#pragma unroll
                for (int u = 0; u < UB; u++) {
                    const int e = e0 + 3 * u;
                    const int k = e < ne ? (ED[e].x & 0xFFFF) : 0;
#pragma unroll
                    for (int p = 0; p < TPL; p++) {
                        const int t = lane + 32 * p;
                        v[u][p] = (e < ne && t < ntok && tg0 + t < M) ? __ldg(xs + (size_t)(tg0 + t) * NKX * 64 + k) : (unsigned short)0;
                    }
                }
#pragma unroll
                for (int u = 0; u < UB; u++) {
                    const int e = e0 + 3 * u;
                    if (e < ne) {
#pragma unroll
                        for (int p = 0; p < TPL; p++) {
                            const int t = lane + 32 * p;
                            if (t < TPC) sts_u16(xcolb + (unsigned)(e * TPC + t) * 2u, v[u][p]);
                        }
                    }
                }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(capb);
        } else if (EM == 8 && (tid >> 5) == 1) {
            // EM 8 capture warp: the row tile's k-sorted escape list + per-k-tile offsets (one bulk copy), then for every
            // published stage the escapes of its k-group: x column -> Xe slot, (row, w) -> XD[slot]; chunk barriers per 16
            if (lane == 0) {
                mbar_expect_tx(escb, META8_BYTES);
                bulk_g2s(base + AREG, reinterpret_cast<const char*>(esc_rk) + (size_t)rt * META8_BYTES, META8_BYTES, escb,
                         policy_evict_first());
            }
            for (int u = lane; u < BT * 8; u += 32) sts128(xcolb + (unsigned)u * 16u, make_uint4(0u, 0u, 0u, 0u));
            mbar_wait(escb, 0);
            const int2* EDT = reinterpret_cast<const int2*>(sm + AREG);
            const int* KOFF = reinterpret_cast<const int*>(sm + AREG + M8_KOFF);
            int2* XD = reinterpret_cast<int2*>(sm + AREG + XD8_OFF);
            const int2* KC = reinterpret_cast<const int2*>(sm + AREG + KC8_OFF);
            int s = 0, slot = 0;
            unsigned ph = 0;
            for (;;) {
                mbar_wait(fullb + 8 * s, ph);
                const int g = KC[s].x;
                if (g < 0) break;
                const int ea = KOFF[g * KPS], eb = KOFF[(g + 1) * KPS];
                const unsigned stp = base + s * SST;
                for (int e = ea; e < eb && slot < 64; e++) {
                    const int2 d = EDT[e];
                    const int k = d.x & 0xFFFF, kl = k & 63, j = (k >> 6) - g * KPS;
                    const unsigned xs = stp + WSB + j * XKT + (((kl >> 3) ^ (lane & 7)) << 4) + (kl & 7) * 2;
                    const unsigned xc = xcolb + (unsigned)lane * 128u + ((((unsigned)slot >> 3) ^ (unsigned)(lane & 7)) << 4) + (unsigned)(slot & 7) * 2u;
#pragma unroll
                    for (int q = 0; q < (BT >= 32 ? BT / 32 : 1); q++) if (BT >= 32 || lane + 32 * q < BT) sts_u16(xc + q * 4096, lds_u16(xs + (lane + 32 * q) * 128));
                    if (lane == 0) XD[slot] = d;
                    slot++;
                    if ((slot & 15) == 0) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncwarp();
                        if (lane == 0) mbar_arrive(xfb + 8 * ((slot >> 4) - 1));
                    }
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(emptyb + 8 * s);
                if (++s == NST) { s = 0; ph ^= 1; }
            }
            if (lane == 0) *reinterpret_cast<int*>(sm + AREG + NE8_OFF) = slot;
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(capb);
        } else if ((EM == 2 || (EM >= 4 && EM != 8 && EM < 10)) && (tid >> 5) == 1) {
            // EM 2/4 capture warp: this CTA's metadata block by one bulk copy, then for every stage (gated by one mask
            // bit) the escapes' x columns [BT] bf16 out of the resident x tile; arrives on the stage's empty barrier
            // like a consumer warp, so the consumers never touch escapes inside the main loop
            constexpr int MB = EM == 4 ? META4_BYTES : META_BYTES;
            if (lane == 0) {
                mbar_expect_tx(escb, MB);
                bulk_g2s(base + AREG, reinterpret_cast<const char*>(esc_rk) + (size_t)(rt * S + ks) * MB, MB, escb,
                         policy_evict_first());
            }
            if constexpr (EM >= 5) {   // Xe = 0: unused slots of a used chunk meet zero A entries (0 x garbage NaN = NaN)
                for (int u = lane; u < BT * 8; u += 32) sts128(xcolb + (unsigned)u * 16u, make_uint4(0u, 0u, 0u, 0u));
            }
            if constexpr (PD_EM5 && PD_CAPW == 2 && PD_XB27) asm volatile("bar.arrive 8, 64;" ::: "memory");   // [proj-def] Xe zeroed
            mbar_wait(escb, 0);
            const unsigned long long emask = *reinterpret_cast<const unsigned long long*>(sm + AREG + (EM == 4 ? M4_MASK : META_MASK));
            const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
            const int* SOFF = reinterpret_cast<const int*>(sm + AREG + (EM == 4 ? M4_SOFF : META_SOFF));
            int s = 0;
            unsigned ph = 0;
            for (int i = 0; i < KTS; i++) {
                mbar_wait(fullb + 8 * s, ph);
                if ((emask >> i) & 1ull) {
                    const unsigned stp = base + s * SST;
                    if constexpr (PD_EM5 && PD_CAPB > 0) {   // [proj-def] batched capture (warp 1)
                        const int ea = SOFF[i], eb = SOFF[i + 1];
                        for (int e0 = ea + 0; e0 < eb; e0 += PD_CAPB * PD_CAPW) {
                            constexpr int BTQ = BT >= 32 ? (BT / 32) : 1;
                            unsigned bxs[PD_CAPB], bxc[PD_CAPB];
                            unsigned short bv[PD_CAPB][BTQ];
#pragma unroll
                            for (int b = 0; b < PD_CAPB; b++) {
                                const int e = e0 + b * PD_CAPW < eb ? e0 + b * PD_CAPW : e0;
                                const int k = ED[e].x & 0xFFFF, kl = k & 63, j = (k >> 6) - (sb + i) * KPS;
                                bxs[b] = stp + WSB + j * XKT + (((kl >> 3) ^ (lane & 7)) << 4) + (kl & 7) * 2;
                                bxc[b] = xcolb + (unsigned)lane * 128u + ((((unsigned)e >> 3) ^ (unsigned)(lane & 7)) << 4) + (unsigned)(e & 7) * 2u;
                            }
#pragma unroll
                            for (int b = 0; b < PD_CAPB; b++)
#pragma unroll
                                for (int q = 0; q < BTQ; q++) bv[b][q] = (BT >= 32 || lane + 32 * q < BT) ? lds_u16(bxs[b] + (lane + 32 * q) * 128) : (unsigned short)0;
#pragma unroll
                            for (int b = 0; b < PD_CAPB; b++)
#pragma unroll
                                for (int q = 0; q < BTQ; q++) if (BT >= 32 || lane + 32 * q < BT) sts_u16(bxc[b] + q * 4096, bv[b][q]);
                        }
                    } else
                    for (int e = SOFF[i]; e < SOFF[i + 1]; e++) {
                        const int k = ED[e].x & 0xFFFF, kl = k & 63, j = (k >> 6) - (sb + i) * KPS;
                        const unsigned xs = stp + WSB + j * XKT + (((kl >> 3) ^ (lane & 7)) << 4) + (kl & 7) * 2;
                        if constexpr (EM >= 5) {   // Xe[t][e] in the x tile's own SW128 layout (t & 7 == lane & 7)
                            const unsigned xc = xcolb + (unsigned)lane * 128u + ((((unsigned)e >> 3) ^ (unsigned)(lane & 7)) << 4) + (unsigned)(e & 7) * 2u;
#pragma unroll
                            for (int q = 0; q < (BT >= 32 ? BT / 32 : 1); q++) if (BT >= 32 || lane + 32 * q < BT) sts_u16(xc + q * 4096, lds_u16(xs + (lane + 32 * q) * 128));
                            if constexpr (EM == 7) {   // chunk e / 16 complete: publish it to the consumers' in-loop issue
                                if (((e + 1) & 15) == 0 && e < 64) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    __syncwarp();
                                    if (lane == 0) mbar_arrive(xfb + 8 * (e >> 4));
                                }
                            }
                        } else {
                            const unsigned xc = xcolb + (unsigned)(e * BT + lane) * 2u;
#pragma unroll
                            for (int q = 0; q < (BT >= 32 ? BT / 32 : 1); q++) if (BT >= 32 || lane + 32 * q < BT) sts_u16(xc + q * 64, lds_u16(xs + (lane + 32 * q) * 128));
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) {
                    mbar_arrive(emptyb + 8 * s);
                    if constexpr (XM > 1) mbar_arrive_remote(mapa_u32(emptyb + 8 * s, xpeer));
                }
                if (++s == NST) { s = 0; ph ^= 1; }
            }
            if constexpr (EM >= 5) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // Xe -> wgmma (async proxy)
            __syncwarp();
            if (lane == 0) mbar_arrive(capb);
        } else if (EM == 1 && (tid >> 5) == 1) {
            // EM 1: descriptors + per-stage offsets into smem; the x columns come out of the ring (consumer warps)
            const int* eo = esc_off + (size_t)rt * (nstg + 1);
            const int e0 = eo[sb], ne = eo[se] - e0;
            int2* ED = reinterpret_cast<int2*>(sm + AREG);
            int* SOFF = reinterpret_cast<int*>(sm + AREG + MAXE2 * 8 + MAXE2 * BT * 2);
            for (int u = lane; u < ne; u += 32) ED[u] = make_int2(esc_rk[e0 + u], __float_as_int(esc_w[e0 + u]));
            for (int u = lane; u <= KTS; u += 32) SOFF[u] = eo[sb + u] - e0;
            __syncwarp();
            if (lane == 0) mbar_arrive(escb);
        } else if (WF >= 1 && (tid >> 5) == 1) {
            // escapes of this CTA (row tile rt, k-split ks): descriptors to smem, then one TMA box [BT tokens][8 k]
            // around each escape column (issued at kernel start, lands long before the epilogue; per-stage work
            // from the ring's x tiles delayed stage release, scattered global gathers waited on HBM latency)
            const int e0 = esc_off[rt * S + ks], ne = esc_off[rt * S + ks + 1] - e0;
            int2* ED = reinterpret_cast<int2*>(sm + AREG);
            for (int u = lane; u < ne; u += 32) ED[u] = make_int2(esc_rk[e0 + u], __float_as_int(esc_w[e0 + u]));
            __syncwarp();
            if (lane == 0) {
                asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmxe) : "memory");
                mbar_expect_tx(escb, (unsigned)(ne * BT * 16));
                for (int e = 0; e < ne; e++)
                    tma_2d(base + AREG + MAXE * 8 + e * BT * 16, &tmxe, (ED[e].x & 0xFFFF) & ~7, tt * BT, escb);
            }
        }
        if (PD_XB27 && tid >= 64) {
            if constexpr (SK > 1) {
                // [w13] immediate L2 zeroing at t=0 while stage-0 HBM TMA is in flight (restores v17_pd_d.py cold-L2 speed)
                constexpr int JJ = BT / 8;
                const int jb = JJ * ks / S, je = JJ * (ks + 1) / S;
                const int rows = (!TSP && BN == 128) ? (min(8 * je, M - tt * BT) - 8 * jb) : max(0, min(8 * je, M - tt * BT) - 8 * jb);
                for (int u = tid - 64; u < rows * (BN / 8); u += 64)
                    *reinterpret_cast<uint4*>(out + (size_t)(tt * BT + 8 * jb + u / (BN / 8)) * N + rt * BN + 8 * (u % (BN / 8))) =
                        make_uint4(0u, 0u, 0u, 0u);
                named_bar_sync(4, 64);
                if (tid == 64) {
                    const unsigned old = atom_add_release_gpu(cnt + tile, 1u);
                    const unsigned want = old - old % (unsigned)S + (unsigned)S;
                    while ((int)(ld_acquire_gpu(cnt + tile) - want) < 0) __nanosleep(500);
                    mbar_arrive(zb);
                }
            }
            if constexpr (PD_EM5 && PD_CAPW == 2 && PD_XB27) {
                if ((tid >> 5) == 3) {   // [proj-def] second capture warp: odd escapes of every stage
                    mbar_wait(escb, 0);
                    const unsigned long long emask = *reinterpret_cast<const unsigned long long*>(sm + AREG + META_MASK);
                    const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
                    const int* SOFF = reinterpret_cast<const int*>(sm + AREG + META_SOFF);
                    named_bar_sync(8, 64);                    // warp 1 has zeroed Xe
                    int s = 0;
                    unsigned ph = 0;
                    for (int i = 0; i < KTS; i++) {
                        mbar_wait(fullb + 8 * s, ph);
                        if ((emask >> i) & 1ull) {
                            const unsigned stp = base + s * SST;
                        const int ea = SOFF[i], eb = SOFF[i + 1];
                        for (int e0 = ea + 1; e0 < eb; e0 += PD_CAPB * PD_CAPW) {
                            constexpr int BTQ = BT >= 32 ? (BT / 32) : 1;
                            unsigned bxs[PD_CAPB], bxc[PD_CAPB];
                            unsigned short bv[PD_CAPB][BTQ];
#pragma unroll
                            for (int b = 0; b < PD_CAPB; b++) {
                                const int e = e0 + b * PD_CAPW < eb ? e0 + b * PD_CAPW : e0;
                                const int k = ED[e].x & 0xFFFF, kl = k & 63, j = (k >> 6) - (sb + i) * KPS;
                                bxs[b] = stp + WSB + j * XKT + (((kl >> 3) ^ (lane & 7)) << 4) + (kl & 7) * 2;
                                bxc[b] = xcolb + (unsigned)lane * 128u + ((((unsigned)e >> 3) ^ (unsigned)(lane & 7)) << 4) + (unsigned)(e & 7) * 2u;
                            }
#pragma unroll
                            for (int b = 0; b < PD_CAPB; b++)
#pragma unroll
                                for (int q = 0; q < BTQ; q++) bv[b][q] = (BT >= 32 || lane + 32 * q < BT) ? lds_u16(bxs[b] + (lane + 32 * q) * 128) : (unsigned short)0;
#pragma unroll
                            for (int b = 0; b < PD_CAPB; b++)
#pragma unroll
                                for (int q = 0; q < BTQ; q++) if (BT >= 32 || lane + 32 * q < BT) sts_u16(bxc[b] + q * 4096, bv[b][q]);
                        }
                        }
                        __syncwarp();
                        if (lane == 0) mbar_arrive(emptyb + 8 * s);
                        if (++s == NST) { s = 0; ph ^= 1; }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (lane == 0) mbar_arrive(capb);
                }
            }
        }
        if (EPR == 1 && ks == 0 && tid >= 32) {
            // zero this tile of the fp32 output, then publish generation + 1 (release after the stores)
            float* of = reinterpret_cast<float*>(outv);
            const int rows = min(BT, M - tt * BT);
            for (int u = tid - 32; u < rows * (BN / 4); u += 96)
                *reinterpret_cast<float4*>(of + (size_t)(tt * BT + u / (BN / 4)) * N + rt * BN + 4 * (u % (BN / 4))) =
                    make_float4(0.f, 0.f, 0.f, 0.f);
            __threadfence();
            named_bar_sync(2, 96);
            if (tid == 32) st_release_gpu(cnt + 2048 + tile, *gen_s + 1u);
        }
        __syncwarp();
        if (CK > 1) { cluster_sync_all(); cluster_sync_all(); }   // match the consumers' two epilogue barriers
        if constexpr (XM > 1) cluster_sync_all();                  // match the consumers' exit barrier
        return;
    }

    reg_inc<232>();
    const int cw = wg - 1;
    const int ctid = tid - 128;
    const int2* EDc = reinterpret_cast<const int2*>(sm + AREG);                    // EM: escape descriptors
    const int* SOFFc = reinterpret_cast<const int*>(sm + AREG + SOFF_OFF);         // EM: stage offsets
#define PJ_RELEASE(PS) { if ((PS) >= 0 && lane == 0) { mbar_arrive(emptyb + 8 * (PS)); \
                         if constexpr (XM > 1) mbar_arrive_remote(mapa_u32(emptyb + 8 * (PS), xpeer)); } }
    const unsigned arow = BN == 128 ? (unsigned)cw * 8192u : 0u;   // this WG's 64-row A sub-tile
    const unsigned xoffw = TSP ? (unsigned)cw * (BT / 2) * 128u : 0u;  // TS: this WG's token half of the x tile
    auto desc_x = [&](unsigned bx0, int qoff) -> uint64_t {
        if constexpr (TSP != 0) return desc_sw128(bx0 + xoffw + (unsigned)qoff);
        else return desc_sw128(bx0 + (unsigned)qoff);
    };
    float acc[BTW / 2];
    int xn_ = 0;                                              // EM 7: escape chunks already applied in the loop
#pragma unroll
    for (int i = 0; i < BTW / 2; i++) acc[i] = 0.f;
    if constexpr (WF == 2) {
        // 12-bit W streamed by LDG straight into registers (natural g12 layout [N/16][K/64][3][32][16 B]: a warp's
        // 16-row slab is contiguous over k), PD k-tiles of prefetch per lane; only x goes through the TMA ring.
        // (TMA bulk streams 3.6-4.1 TB/s at 8-32 KB chunks on a clean L2, register streams 4.3.)
        constexpr int PD = 6;
        const uint4* wl = reinterpret_cast<const uint4*>(wp) +
                          ((size_t)(rt * 4 + ((tid >> 5) & 3)) * NKT * 96 + lane);   // 96 uint4 per (slab, k-tile)
        const int ktb = sb * KPS;                              // first k-tile of this CTA's split
        const int nq = (KTS - cw + 1) / 2;                      // k-tiles of this WG (stages cw, cw + 2, ...)
        uint4 fw[PD][3];
#pragma unroll
        for (int d = 0; d < PD; d++)
            if (d < nq) {
                const uint4* a = wl + (size_t)(ktb + cw + 2 * d) * 96;
                fw[d][0] = __ldcs(a); fw[d][1] = __ldcs(a + 32); fw[d][2] = __ldcs(a + 64);
            }
        unsigned bA[16], bB[16];
        int ps = -1;
#define PJ_LS_STAGE(Q, D, BK)                                                                               \
        {                                                                                                   \
            const int i_ = cw + 2 * (Q);                                                                    \
            const int s_ = i_ % NST;                                                                        \
            g12_dec(fw[D][0].x, fw[D][0].y, fw[D][2].x, dm, dc, BK + 0);                                    \
            g12_dec(fw[D][0].z, fw[D][0].w, fw[D][2].y, dm, dc, BK + 4);                                    \
            g12_dec(fw[D][1].x, fw[D][1].y, fw[D][2].z, dm, dc, BK + 8);                                    \
            g12_dec(fw[D][1].z, fw[D][1].w, fw[D][2].w, dm, dc, BK + 12);                                   \
            if ((Q) + PD < nq) {                                                                            \
                const uint4* a_ = wl + (size_t)(ktb + cw + 2 * ((Q) + PD)) * 96;                            \
                fw[D][0] = __ldcs(a_); fw[D][1] = __ldcs(a_ + 32); fw[D][2] = __ldcs(a_ + 64);              \
            }                                                                                               \
            _Pragma("unroll")                                                                               \
            for (int r_ = 0; r_ < 16; r_++) fence_u(BK[r_]);                                                \
            mbar_wait(fullb + 8 * s_, (unsigned)(i_ / NST) & 1u);                                           \
            if (tbuf && ctid == 0 && (Q) == 0) tbuf[cta * 8 + 1] = gtimer();                                \
            const unsigned st_ = base + s_ * SST;                                                           \
            wg_fence();                                                                                     \
            _Pragma("unroll")                                                                               \
            for (int q = 0; q < 4; q++)                                                                     \
                wgmma_rs_bt<BT>(acc, BK + 4 * q, desc_sw128(st_ + q * 32), (ps >= 0 || q > 0) ? 1 : 0);    \
            wg_commit();                                                                                    \
            wg_wait<1>();                                                                                   \
            PJ_RELEASE(ps);                                         \
            ps = s_;                                                                                        \
        }
        // PD-unrolled body (static FIFO slots), banks alternate per k-tile (PD even); peeled tail of whole pairs
        int q0 = 0;
        for (; q0 + PD <= nq; q0 += PD) {
#pragma unroll
            for (int d = 0; d < PD; d += 2) {
                PJ_LS_STAGE(q0 + d, d, bA)
                PJ_LS_STAGE(q0 + d + 1, d + 1, bB)
            }
        }
#pragma unroll
        for (int d = 0; d < PD; d += 2) {
            if (q0 + d + 1 < nq) {
                PJ_LS_STAGE(q0 + d, d, bA)
                PJ_LS_STAGE(q0 + d + 1, d + 1, bB)
            } else if (q0 + d < nq) {
                PJ_LS_STAGE(q0 + d, d, bA)
            }
        }
#undef PJ_LS_STAGE
        wg_wait<0>();
#pragma unroll
        for (int i = 0; i < 16; i++) { fence_u(bA[i]); fence_u(bB[i]); }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 2] = gtimer();
    } else if constexpr (WF == 1 || WF == 3) {
        // 12-bit W (WF 3: + E plane): this warp's 16-row slab of the stage = [3 parts][32 lanes][16 B]; decode into the A banks
        const unsigned rowoff = (unsigned)(((BN == 128 ? cw * 4 : 0) + ((tid >> 5) & 3)) * (WF == 3 ? 1664 : 1536) + lane * 16);
        unsigned bA[16 * KPS], bB[16 * KPS];
        unsigned cA[8], cB[8];                                // EM 7: chunk A fragments (w | -2^-15), bank parity
        int ps = -1;
        int xnf_ = 0;                                         // EM 7: full chunks of this CTA
        const int* SOFF7 = reinterpret_cast<const int*>(sm + AREG + META_SOFF);
        const int c7 = lane & 3, r07 = (BN == 128 ? cw * 64 : 0) + ((tid >> 5) & 3) * 16 + (lane >> 2);
        if constexpr (EM == 7) {
            mbar_wait(escb, 0);
            xnf_ = *reinterpret_cast<const int*>(sm + AREG + META_NE) >> 4;
        }
        if constexpr (EM == 8) xnf_ = 4;
        unsigned da9[4][4], dz9[4][4];                        // EM 9: fix fragments, built before the loop
        int nch9 = 0;
        if constexpr (EM == 9) {
            mbar_wait(escb, 0);
            const int ne9 = *reinterpret_cast<const int*>(sm + AREG + META_NE);
            nch9 = (ne9 + 15) >> 4;
#pragma unroll
            for (int ch = 0; ch < 4; ch++) {
#pragma unroll
                for (int q = 0; q < 4; q++) { da9[ch][q] = 0u; dz9[ch][q] = 0u; }
#pragma unroll
                for (int hk = 0; hk < 2; hk++)
#pragma unroll
                    for (int el = 0; el < 2; el++) {
                        const int e = 16 * ch + 8 * hk + 2 * c7 + el;
                        const int2 d = EDc[e];
                        const int r = e < ne9 ? (int)((unsigned)d.x >> 16) : -1;
                        const unsigned wb = (unsigned)d.y >> 16, sh = 16u * (unsigned)el;
                        if (r == r07) { da9[ch][2 * hk] |= wb << sh; dz9[ch][2 * hk] |= VDZ << sh; }
                        if (r == r07 + 8) { da9[ch][2 * hk + 1] |= wb << sh; dz9[ch][2 * hk + 1] |= VDZ << sh; }
                    }
            }
        }
        const int2* KC8 = reinterpret_cast<const int2*>(sm + AREG + KC8_OFF);
        const int2* EDx = reinterpret_cast<const int2*>(sm + AREG + (EM == 8 ? XD8_OFF : 0));
#define PJ_RS_STAGE(I, BK, CR)                                                                              \
        {                                                                                                   \
            const int s_ = (I) % NST;                                                                       \
            mbar_wait(fullb + 8 * s_, (unsigned)((I) / NST) & 1u);                                          \
            if constexpr (EM == 8) { if (KC8[s_].x < 0) break; }                                            \
            if (tbuf && ctid == 0 && (I) == 0) tbuf[cta * 8 + 1] = gtimer();                                \
            const unsigned st_ = base + s_ * SST;                                                           \
            _Pragma("unroll")                                                                               \
            for (int j = 0; j < KPS; j++) {                                                                 \
                const unsigned wa = st_ + j * WKT + rowoff;                                                 \
                const uint4 p0 = lds128(wa), p1 = lds128(wa + 512), p2 = lds128(wa + 1024);                 \
                if constexpr (WF == 3) {                                                                    \
                    const unsigned ev_ = lds32(wa + 1536 - 12 * lane);                                      \
                    g13_dec(p0.x, p0.y, p2.x, ev_ << 3, ev_ << 2, dm, dc, BK + 16 * j + 0);                 \
                    g13_dec(p0.z, p0.w, p2.y, ev_ << 1, ev_, dm, dc, BK + 16 * j + 4);                      \
                    g13_dec(p1.x, p1.y, p2.z, ev_ >> 1, ev_ >> 2, dm, dc, BK + 16 * j + 8);                 \
                    g13_dec(p1.z, p1.w, p2.w, ev_ >> 3, ev_ >> 4, dm, dc, BK + 16 * j + 12);                \
                } else {                                                                                    \
                g12_dec(p0.x, p0.y, p2.x, dm, dc, BK + 16 * j + 0);                                         \
                g12_dec(p0.z, p0.w, p2.y, dm, dc, BK + 16 * j + 4);                                         \
                g12_dec(p1.x, p1.y, p2.z, dm, dc, BK + 16 * j + 8);                                         \
                g12_dec(p1.z, p1.w, p2.w, dm, dc, BK + 16 * j + 12);                                        \
                }                                                                                           \
            }                                                                                               \
            _Pragma("unroll")                                                                                   \
            for (int r_ = 0; r_ < 16 * KPS; r_++) fence_u(BK[r_]);   /* decode done before the fence */         \
            bool xg_ = false;                                                                                   \
            if constexpr (EM == 7) xg_ = xn_ < xnf_ && SOFF7[(I)] >= 16 * (xn_ + 1);                            \
            /* EM 8: no in-loop chunks (EM 7's two-variant stage costs the loop 0.5-2.3 us, probe6) */                            \
            if (xg_) {   /* EM 7: a complete stage variant with chunk xn_'s correction (no wgmma under a partial branch) */\
                const int xc_ = xn_++;                                                                          \
                mbar_wait(xfb + 8 * xc_, 0u);                                                                   \
                _Pragma("unroll")                                                                               \
                for (int q = 0; q < 8; q++) CR[q] = 0u;                                                         \
                _Pragma("unroll")                                                                               \
                for (int hk = 0; hk < 2; hk++)                                                                  \
                    _Pragma("unroll")                                                                           \
                    for (int el = 0; el < 2; el++) {                                                            \
                        const int2 d_ = EDx[16 * xc_ + 8 * hk + 2 * c7 + el];                                   \
                        const int rr_ = (int)((unsigned)d_.x >> 16);                                            \
                        const unsigned sh_ = 16u * (unsigned)el, wb_ = (unsigned)d_.y >> 16;                    \
                        if (rr_ == r07) { CR[2 * hk] |= wb_ << sh_; CR[4 + 2 * hk] |= VDZ << sh_; }         \
                        if (rr_ == r07 + 8) { CR[2 * hk + 1] |= wb_ << sh_; CR[5 + 2 * hk] |= VDZ << sh_; } \
                    }                                                                                           \
                _Pragma("unroll")                                                                               \
                for (int r_ = 0; r_ < 8; r_++) fence_u(CR[r_]);                                                 \
                wg_fence();                                                                                     \
                _Pragma("unroll")                                                                               \
                for (int j = 0; j < KPS; j++) {                                                                 \
                    _Pragma("unroll")                                                                           \
                    for (int q = 0; q < 4; q++)                                                                 \
                        wgmma_rs_bt<BTW>(acc, BK + 16 * j + 4 * q, desc_x(st_ + WSB + j * XKT, q * 32),\
                                        (ps >= 0 || j > 0 || q > 0) ? 1 : 0);                                   \
                }                                                                                               \
                wgmma_rs_bt<BTW>(acc, CR, desc_sw128(xcolb + xc_ * 32), 1);                                     \
                wgmma_rs_bt<BTW>(acc, CR + 4, desc_sw128(xcolb + xc_ * 32), 1);                                 \
                wg_commit();                                                                                    \
                wg_wait<1>();                                                                                   \
            } else {                                                                                            \
                wg_fence();                                                                                     \
                _Pragma("unroll")                                                                               \
                for (int j = 0; j < KPS; j++) {                                                                 \
                    _Pragma("unroll")                                                                           \
                    for (int q = 0; q < 4; q++)                                                                 \
                        wgmma_rs_bt<BTW>(acc, BK + 16 * j + 4 * q, desc_x(st_ + WSB + j * XKT, q * 32),\
                                        (ps >= 0 || j > 0 || q > 0) ? 1 : 0);                                   \
                }                                                                                               \
                wg_commit();                                                                                    \
                wg_wait<1>();                                                                                   \
            }                                                                                                   \
            if constexpr (EM == 1) {                                                                            \
                /* this stage's escapes: warp e % 8 copies x[:, k_e] (bf16) out of the resident x tile */       \
                const int ea_ = SOFFc[(I)], eb_ = SOFFc[(I) + 1];                                               \
                for (int e_ = ea_ + (ctid >> 5); e_ < eb_; e_ += 8) {                                           \
                    const int k_ = EDc[e_].x & 0xFFFF, kl_ = k_ & 63, j_ = (k_ >> 6) - (sb + (I)) * KPS;        \
                    const unsigned xs_ = st_ + WSB + j_ * XKT + (((kl_ >> 3) ^ (lane & 7)) << 4) + (kl_ & 7) * 2; \
                    const unsigned xc_ = xcolb + (unsigned)(e_ * BT + lane) * 2u;                               \
                    _Pragma("unroll")                                                                           \
                    for (int q_ = 0; q_ < (BT >= 32 ? BT / 32 : 1); q_++) if (BT >= 32 || lane + 32 * q_ < BT) sts_u16(xc_ + q_ * 64, lds_u16(xs_ + (lane + 32 * q_) * 128)); \
                }                                                                                               \
            }                                                                                                   \
            PJ_RELEASE(ps);                                         \
            ps = s_;                                                                                        \
        }
        // unconditional A/B pairs + a peeled A tail: a conditional B inside the loop let ptxas see bank A
        // redefined while its group might still be in flight (C7513 serialization at BT >= 128)
        if constexpr (EM == 1) mbar_wait(escb, 0);               // descriptors + stage offsets in smem
        if constexpr (EM == 8) {
            for (int i = 0;; i += 2) {                            // until the end marker
                PJ_RS_STAGE(i, bA, cA)
                PJ_RS_STAGE(i + 1, bB, cB)
            }
        } else {
            int i = ALT ? cw : 0;
            for (; i + STEP < KTS; i += 2 * STEP) {
                PJ_RS_STAGE(i, bA, cA)
                PJ_RS_STAGE(i + STEP, bB, cB)
            }
            if (i < KTS) do { PJ_RS_STAGE(i, bA, cA) } while (0);
        }
#undef PJ_RS_STAGE
        if constexpr (EM == 9) {
            if (nch9 > 0 && (MODE == 0 || MODE == 4)) {
                mbar_wait(capb, 0);                           // Xe complete; the last stage's group is still running
#pragma unroll
                for (int ch = 0; ch < 4; ch++)
#pragma unroll
                    for (int q = 0; q < 4; q++) { fence_u(da9[ch][q]); fence_u(dz9[ch][q]); }
                wg_fence();
#pragma unroll
                for (int ch = 0; ch < 4; ch++) {
                    if (ch < nch9) {
                        wgmma_rs_bt<BTW>(acc, dz9[ch], desc_x(xcolb, ch * 32), 1);
                        wgmma_rs_bt<BTW>(acc, da9[ch], desc_x(xcolb, ch * 32), 1);
                    }
                }
                wg_commit();
            }
            wg_wait<0>();
#pragma unroll
            for (int ch = 0; ch < 4; ch++)
#pragma unroll
                for (int q = 0; q < 4; q++) { fence_u(da9[ch][q]); fence_u(dz9[ch][q]); }
        } else {
            wg_wait<0>();
        }
        if constexpr (EM == 7 || EM == 8) {
#pragma unroll
            for (int r_ = 0; r_ < 8; r_++) { fence_u(cA[r_]); fence_u(cB[r_]); }
        }
#pragma unroll
        for (int i = 0; i < 16 * KPS; i++) { fence_u(bA[i]); fence_u(bB[i]); }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 2] = gtimer();
    } else {
        int ps = -1;
        for (int i = ALT ? cw : 0; i < KTS; i += STEP) {
            const int s = i % NST;
            mbar_wait(fullb + 8 * s, (unsigned)(i / NST) & 1u);
            if (tbuf && ctid == 0 && i == 0) tbuf[cta * 8 + 1] = gtimer();
            if (MODE == 0 || MODE == 4 || MODE == 5) {
                const unsigned st = base + s * SST;
                wg_fence();
#pragma unroll
                for (int j = 0; j < KPS; j++) {
#pragma unroll
                    for (int q = 0; q < 4; q++)
                        wgmma_bt<BTW>(acc, desc_sw128(st + j * WKT + arow + q * 32),
                                      desc_x(st + WSB + (EPI == 2 ? 0 : j) * XKT, q * 32),
                                     (ps >= 0 || j > 0 || q > 0) ? 1 : 0);
                }
                wg_commit();
                wg_wait<1>();
                PJ_RELEASE(ps);
                ps = s;
            } else {
                if (lane == 0) {
                    mbar_arrive(emptyb + 8 * s);
                    if constexpr (XM > 1) mbar_arrive_remote(mapa_u32(emptyb + 8 * s, xpeer));
                }
            }
        }
        if (MODE == 0 || MODE == 4 || MODE == 5) wg_wait<0>();
        if (tbuf && ctid == 0) tbuf[cta * 8 + 2] = gtimer();
    }
    if constexpr (EM >= 5) {
        // ---- EM 5/6: own escapes on the tensor core (before the exchange), then the split-K exchange ----
        constexpr int J = BT / 8, JQ = (J + S - 1) / S;
        constexpr int PR3 = BN + PADF, RW3 = PR3 / 4;
        const int jb = J * ks / S, je = J * (ks + 1) / S, ntok = 8 * (je - jb);
        const int r0 = (BN == 128 ? cw * 64 : 0) + ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
        float* P = reinterpret_cast<float*>(sm);
        if (MODE == 0 || MODE == 4 || MODE == 5) wg_wait<0>();
        if constexpr (EM < 10) mbar_wait(escb, 0);
        if constexpr (EM == 8) mbar_wait(capb, 0);            // NE8 / XD written by the capture warp
        const int ne = EM >= 10 ? 0 : *reinterpret_cast<const int*>(sm + AREG + (EM == 8 ? NE8_OFF : META_NE));
        const int2* EDf = reinterpret_cast<const int2*>(sm + AREG + (EM == 8 ? XD8_OFF : 0));
        const int xn0 = (EM == 7 || EM == 8) ? xn_ : 0;                   // EM 7: chunks [0, xn0) already applied in the loop
        if (EM != 9 && EM < 10 && ((ne + 15) >> 4) > xn0 && (MODE == 0 || MODE == 4)) {
            // slot e of chunk ch = k16 column 16 ch + e % 16 of the A operand; thread (g, c) holds rows r0, r0 + 8 at
            // columns 2c, 2c + 1 (regs 0 / 1) and 2c + 8, 2c + 9 (regs 2 / 3); low half = even column
            const int nch = (ne + 15) >> 4;
            unsigned da[4][4], dz[4][4];
#pragma unroll
            for (int ch = 0; ch < 4; ch++) {
#pragma unroll
                for (int q = 0; q < 4; q++) { da[ch][q] = 0u; dz[ch][q] = 0u; }
                if (ch >= xn0 && ch < nch) {
#pragma unroll
                    for (int hk = 0; hk < 2; hk++)
#pragma unroll
                        for (int el = 0; el < 2; el++) {
                            const int e = 16 * ch + 8 * hk + 2 * c + el;
                            const int2 d = EDf[e < 64 ? e : 63];
                            const int r = e < ne ? (int)((unsigned)d.x >> 16) : -1;
                            const unsigned wb = (unsigned)d.y >> 16;      // bf16 bits of the exact scaled weight
                            const unsigned sh = 16u * (unsigned)el;
                            if (r == r0) { da[ch][2 * hk] |= wb << sh; dz[ch][2 * hk] |= VDZ << sh; }
                            if (r == r0 + 8) { da[ch][2 * hk + 1] |= wb << sh; dz[ch][2 * hk + 1] |= VDZ << sh; }
                        }
                }
            }
            mbar_wait(capb, 0);                               // Xe complete (fence.proxy.async by the capture warp)
            wg_fence();
#pragma unroll
            for (int ch = 0; ch < 4; ch++) {
                if (ch >= xn0 && ch < nch) {
                    wgmma_rs_bt<BTW>(acc, dz[ch], desc_x(xcolb, ch * 32), 1);
                    wgmma_rs_bt<BTW>(acc, da[ch], desc_x(xcolb, ch * 32), 1);
                }
            }
            wg_commit();
            wg_wait<0>();
#pragma unroll
            for (int ch = 0; ch < 4; ch++)
#pragma unroll
                for (int q = 0; q < 4; q++) { fence_u(da[ch][q]); fence_u(dz[ch][q]); }
        }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 6] = gtimer();
        if constexpr (XB == 7) {
            constexpr int TMA_ROWS = 32;
            constexpr int LSU_ITERS = (128 - TMA_ROWS) / 16;
            mbar_wait(capb, 0);
            named_bar_sync(1, 256);
            const int lg = tid & 127;
            const unsigned bx = base + (unsigned)cw * (BT * 128);
            {
                const int w4 = lg >> 5, mi = lane >> 3, rr = lane & 7;
                const int q = 2 * w4 + (mi & 1);
#pragma unroll
                for (int j0 = 0; j0 < J; j0 += 2) {
                    const int t = 8 * (j0 + (mi >> 1)) + rr;
                    stsm_x4_trans(bx + (unsigned)(t * 128 + ((q ^ rr) << 4)),
                                  pack_bf16x2(acc[4 * j0] * wscale, acc[4 * j0 + 1] * wscale),
                                  pack_bf16x2(acc[4 * j0 + 2] * wscale, acc[4 * j0 + 3] * wscale),
                                  pack_bf16x2(acc[4 * j0 + 4] * wscale, acc[4 * j0 + 5] * wscale),
                                  pack_bf16x2(acc[4 * j0 + 6] * wscale, acc[4 * j0 + 7] * wscale));
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            if (lg == 0) {
                mbar_wait(zb, 0);
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            named_bar_sync(5 + cw, 128);
            if (lg == 0 && tt * BT < M) {
                tma_reduce_add_2d(&tmxe, rt * BN + 64 * cw, tt * BT, bx);
                bulk_commit();
            }
#pragma unroll
            for (int u = 0; u < LSU_ITERS; u++) {
                const int idx = (u << 7) + lg;
                const int tok = TMA_ROWS + (idx >> 3);
                const int gm = tt * BT + tok;
                if (gm < M) {
                    const int col8 = idx & 7;
                    const uint4 v = lds128(bx + (unsigned)(tok * 128 + ((col8 ^ (tok & 7)) << 4)));
                    red_v4_bf16x2(out + (size_t)gm * N + rt * BN + 64 * cw + 8 * col8, v);
                }
            }
            if (lg == 0 && tt * BT < M) {
                bulk_wait_read0();
            }
            return;
        }
        if constexpr (XB == 8) {
            constexpr int LSU_ITERS = BT / 16;
            constexpr int MULT = (LSU_ITERS == 2) ? 1 : 5;
            const int col0 = rt * BN + 64 * cw;
            mbar_wait(capb, 0);
            named_bar_sync(1, 256);
            const int lg = tid & 127;
            const unsigned bx = base + (unsigned)cw * (BT * 128);
            {
                const int w4 = lg >> 5, mi = lane >> 3, rr = lane & 7;
                const int q = 2 * w4 + (mi & 1);
#pragma unroll
                for (int j0 = 0; j0 < J; j0 += 2) {
                    const int t = 8 * (j0 + (mi >> 1)) + rr;
                    stsm_x4_trans(bx + (unsigned)(t * 128 + ((q ^ rr) << 4)),
                                  pack_bf16x2(acc[4 * j0] * wscale, acc[4 * j0 + 1] * wscale),
                                  pack_bf16x2(acc[4 * j0 + 2] * wscale, acc[4 * j0 + 3] * wscale),
                                  pack_bf16x2(acc[4 * j0 + 4] * wscale, acc[4 * j0 + 5] * wscale),
                                  pack_bf16x2(acc[4 * j0 + 6] * wscale, acc[4 * j0 + 7] * wscale));
                }
            }
            if (lg == 0) {
                mbar_wait(zb, 0);
            }
            named_bar_sync(5 + cw, 128);
#pragma unroll
            for (int u = 0; u < LSU_ITERS; u++) {
                const int it = (u + ks * MULT) % LSU_ITERS;
                const int tok = (it << 4) + (lg >> 3);
                const int gm = tt * BT + tok;
                if (gm < M) {
                    const int col8 = lg & 7;
                    const uint4 v = lds128(bx + (unsigned)(tok * 128 + ((col8 ^ (tok & 7)) << 4)));
                    red_v4_bf16x2(out + (size_t)gm * N + col0 + 8 * col8, v);
                }
            }
            return;
        }
        if constexpr (XB == 2) {
            if constexpr (!TSP && BN == 128 && SK > 1) {
                mbar_wait(capb, 0);
                named_bar_sync(1, 256);
                {
                    const int w4 = (tid >> 5) & 3, mi = lane >> 3, rr = lane & 7;
                    const int q = 2 * w4 + (mi & 1);
                    const unsigned bx = base + (unsigned)cw * (BT * 128);
#pragma unroll
                    for (int j0 = 0; j0 < J; j0 += 2) {
                        const int t = 8 * (j0 + (mi >> 1)) + rr;
                        stsm_x4_trans(bx + (unsigned)(t * 128 + ((q ^ rr) << 4)),
                                      pack_bf16x2(acc[4 * j0] * wscale, acc[4 * j0 + 1] * wscale),
                                      pack_bf16x2(acc[4 * j0 + 2] * wscale, acc[4 * j0 + 3] * wscale),
                                      pack_bf16x2(acc[4 * j0 + 4] * wscale, acc[4 * j0 + 5] * wscale),
                                      pack_bf16x2(acc[4 * j0 + 6] * wscale, acc[4 * j0 + 7] * wscale));
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                named_bar_sync(5 + cw, 128);
                if ((tid & 127) == 0) {
                    mbar_wait(zb, 0);
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                    tma_reduce_add_2d(&tmxe, rt * BN + 64 * cw, tt * BT, base + (unsigned)cw * (BT * 128));
                    bulk_commit();
                    bulk_wait_read0();
                }
                return;
            }
            constexpr int JW = BTW / 8;
            const unsigned bx = base + (unsigned)cw * (BTW * 128);
            mbar_wait(capb, 0);                               // the capture warp is done with the ring
            named_bar_sync(1, 256);                           // both WGs done with the ring
            {
                const int w4 = (tid >> 5) & 3, mi = lane >> 3, rr = lane & 7;
                const int q = 2 * w4 + (mi & 1);
#pragma unroll
                for (int j0 = 0; j0 < JW; j0 += 2) {
                    const int t = 8 * (j0 + (mi >> 1)) + rr;
                    stsm_x4_trans(bx + (unsigned)(t * 128 + ((q ^ rr) << 4)),
                                  pack_bf16x2(acc[4 * j0] * wscale, acc[4 * j0 + 1] * wscale),
                                  pack_bf16x2(acc[4 * j0 + 2] * wscale, acc[4 * j0 + 3] * wscale),
                                  pack_bf16x2(acc[4 * j0 + 4] * wscale, acc[4 * j0 + 5] * wscale),
                                  pack_bf16x2(acc[4 * j0 + 6] * wscale, acc[4 * j0 + 7] * wscale));
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic smem writes -> bulk (async) reads
            named_bar_sync(5 + cw, 128);                      // this WG's box is complete
            if ((tid & 127) == 0) {
                const int c0 = rt * BN + (BN == 128 ? 64 * cw : 0);
                const int c1 = tt * BT + (TSP ? cw * BTW : 0);
                if constexpr (SK > 1) {
                    mbar_wait(zb, 0);
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                    if (c1 < M) {
                        tma_reduce_add_2d(&tmxe, c0, c1, bx);
                        bulk_commit();
                        bulk_wait_read0();
                    }
                } else {
                    if (c1 < M) {
                        tma_store_2d(&tmxe, c0, c1, bx);
                        bulk_commit();
                        bulk_wait_read0();
                    }
                }
            }
            return;
        }
        if constexpr (EM == 11 || EM == 12) {
            // fp32 partials summed in an L2 tile in fragment order: gb[tile][j][256 thr] float4
            float4* gb = reinterpret_cast<float4*>(ws) + (size_t)tile * J * 256;
            named_bar_sync(1, 256);                           // both WGs done with the ring
            if constexpr (EM == 11) {
                float4* Ps = reinterpret_cast<float4*>(sm);    // [J][256] float4 = BT * BN * 4 B in the ring
#pragma unroll
                for (int j = 0; j < J; j++) {
                    const int q = (j * S + S - 1) / J;
                    if (q != ks) Ps[j * 256 + ctid] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic smem writes -> bulk (async) reads
                named_bar_sync(1, 256);
                if (ctid == 0) {
                    for (int q = 0; q < S; q++) {
                        if (q == ks) continue;
                        const int qb = J * q / S, qe = J * (q + 1) / S;
                        if (qe > qb) bulk_reduce_add_f32(gb + (size_t)qb * 256, base + (unsigned)qb * 4096u, (unsigned)(qe - qb) * 4096u);
                    }
                    bulk_commit();
                    bulk_wait0();                                  // the reduce writes performed
                    asm volatile("fence.proxy.async.global;" ::: "memory");      // async-proxy writes before the release
                }
            } else {
#pragma unroll
                for (int j = 0; j < J; j++) {
                    const int q = (j * S + S - 1) / J;
                    if (q != ks) red_add_f4(reinterpret_cast<float*>(gb + (size_t)j * 256 + ctid),
                                            make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
                }
                named_bar_sync(1, 256);
            }
            if (tbuf && ctid == 0) tbuf[cta * 8 + 5] = gtimer();
            if (ctid == 0) {
                const unsigned old = atom_add_acqrel_gpu(cnt + tile, 1u);
                if (old % (unsigned)S != (unsigned)(S - 1)) {
                    const unsigned target = old - old % (unsigned)S + (unsigned)S;
                    while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
                }
            }
            named_bar_sync(1, 256);
            if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = gtimer();
            float4 pv[JQ];
#pragma unroll
            for (int jj = 0; jj < JQ; jj++) pv[jj] = (jb + jj < je) ? __ldcg(gb + (size_t)(jb + jj) * 256 + ctid) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int jj = 0; jj < JQ; jj++) if (jb + jj < je) __stcg(gb + (size_t)(jb + jj) * 256 + ctid, make_float4(0.f, 0.f, 0.f, 0.f));
#pragma unroll
            for (int j = 0; j < J; j++) {
                const int q = (j * S + S - 1) / J, qb = J * q / S, jj = j - qb;
                if (q == ks) {
                    acc[4 * j] += pv[jj].x; acc[4 * j + 1] += pv[jj].y; acc[4 * j + 2] += pv[jj].z; acc[4 * j + 3] += pv[jj].w;
#pragma unroll
                    for (int h = 0; h < 2; h++)
#pragma unroll
                        for (int e = 0; e < 2; e++) P[(8 * jj + 2 * c + e) * PR3 + r0 + 8 * h] = acc[4 * j + 2 * h + e];
                }
            }
        } else if constexpr (EM == 5 || EM == 7 || EM == 8 || EM == 9 || EM == 10) {
            float4* ws4 = reinterpret_cast<float4*>(ws);
            uint2* ws2 = reinterpret_cast<uint2*>(ws);
#pragma unroll
            for (int j = 0; j < J; j++) {
                const int q = (j * S + S - 1) / J, qb = J * q / S;
                if (q != ks) {
                    const size_t unit = ((size_t)(tile * S + q) * S + ks) * (JQ * 256) + (size_t)(j - qb) * 256 + ctid;
                    if constexpr (XB == 0)
                        __stcg(ws4 + unit, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
                    else
                        __stcg(ws2 + unit, make_uint2(pack_bf16x2(acc[4 * j], acc[4 * j + 1]), pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3])));
                }
            }
            named_bar_sync(1, 256);
            if (tbuf && ctid == 0) tbuf[cta * 8 + 5] = gtimer();
            if (ctid == 0) {
                const unsigned old = atom_add_acqrel_gpu(cnt + tile, 1u);
                if (old % (unsigned)S != (unsigned)(S - 1)) {
                    const unsigned target = old - old % (unsigned)S + (unsigned)S;
                    while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
                }
            }
            named_bar_sync(1, 256);
            if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = gtimer();
            // peers' units of my owned groups, all loads first; bf16 partials stay packed (2 regs / unit) until the add
            using PU = typename std::conditional<XB == 0, float4, uint2>::type;
            PU pv[JQ][(S > 1) ? (S - 1) : 1];
#pragma unroll
            for (int jj = 0; jj < JQ; jj++)
#pragma unroll
                for (int r = 0; r < S - 1; r++) {
                    const int w = r < ks ? r : r + 1;
                    const size_t unit = ((size_t)(tile * S + ks) * S + w) * (JQ * 256) + (size_t)jj * 256 + ctid;
                    if constexpr (XB == 0)
                        pv[jj][r] = (jb + jj < je) ? __ldcg(ws4 + unit) : make_float4(0.f, 0.f, 0.f, 0.f);
                    else
                        pv[jj][r] = (jb + jj < je) ? __ldcg(ws2 + unit) : make_uint2(0u, 0u);
                }
#pragma unroll
            for (int j = 0; j < J; j++) {
                const int q = (j * S + S - 1) / J, qb = J * q / S, jj = j - qb;
                if (q == ks) {
#pragma unroll
                    for (int r = 0; r < S - 1; r++) {
                        float4 p4;
                        if constexpr (XB == 0) {
                            p4 = pv[jj][r];
                        } else {
                            const float2 a = unpack_bf16x2(pv[jj][r].x), b = unpack_bf16x2(pv[jj][r].y);
                            p4 = make_float4(a.x, a.y, b.x, b.y);
                        }
                        acc[4 * j] += p4.x; acc[4 * j + 1] += p4.y; acc[4 * j + 2] += p4.z; acc[4 * j + 3] += p4.w;
                    }
#pragma unroll
                    for (int h = 0; h < 2; h++)
#pragma unroll
                        for (int e = 0; e < 2; e++) P[(8 * jj + 2 * c + e) * PR3 + r0 + 8 * h] = acc[4 * j + 2 * h + e];
                }
            }
        } else {
            // EM 6: unit = 8 B (XB 1: 4 bf16 of one fragment group; XB 0: half of the 4 fp32), one strong store each
            constexpr int UPG = XB ? 1 : 2;                       // 8-byte units per fragment group
            unsigned long long* wsu = reinterpret_cast<unsigned long long*>(ws);
#pragma unroll
            for (int j = 0; j < J; j++) {
                const int q = (j * S + S - 1) / J, qb = J * q / S;
                if (q != ks) {
                    const size_t unit = (((size_t)(tile * S + q) * S + ks) * (JQ * 256) + (size_t)(j - qb) * 256 + ctid) * UPG;
                    if constexpr (XB == 1) {
                        unsigned long long v = (unsigned long long)pack_bf16x2(acc[4 * j], acc[4 * j + 1]) |
                                               ((unsigned long long)pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3]) << 32);
                        if (v == XL_SENT) v = XL_CANON;
                        st_relaxed_b64(wsu + unit, v);
                    } else {
#pragma unroll
                        for (int hh = 0; hh < 2; hh++) {
                            unsigned long long v = (unsigned long long)__float_as_uint(acc[4 * j + 2 * hh]) |
                                                   ((unsigned long long)__float_as_uint(acc[4 * j + 2 * hh + 1]) << 32);
                            if (v == XL_SENT) v = 0x7FFFFFFF7FFFFFFFull;
                            st_relaxed_b64(wsu + unit + hh, v);
                        }
                    }
                }
            }
            if (tbuf && ctid == 0) tbuf[cta * 8 + 5] = gtimer();
            // my units: written by the same thread index of each peer; poll until none is the sentinel
            constexpr int NU = JQ * (S - 1) * UPG;
            static_assert(NU <= 64, "EM 6: pending mask");
            unsigned long long pv[(NU > 0) ? NU : 1];
            unsigned long long pend = 0ull;
#pragma unroll
            for (int jj = 0; jj < JQ; jj++)
#pragma unroll
                for (int r = 0; r < S - 1; r++)
#pragma unroll
                    for (int hh = 0; hh < UPG; hh++) {
                        const int w = r < ks ? r : r + 1, i = (jj * (S - 1) + r) * UPG + hh;
                        const size_t unit = (((size_t)(tile * S + ks) * S + w) * (JQ * 256) + (size_t)jj * 256 + ctid) * UPG + hh;
                        if (jb + jj < je) {
                            pv[i] = ld_relaxed_b64(wsu + unit);
                            if (pv[i] == XL_SENT) pend |= 1ull << i;
                        } else {
                            pv[i] = 0ull;
                        }
                    }
            while (pend) {
#pragma unroll
                for (int jj = 0; jj < JQ; jj++)
#pragma unroll
                    for (int r = 0; r < S - 1; r++)
#pragma unroll
                        for (int hh = 0; hh < UPG; hh++) {
                            const int w = r < ks ? r : r + 1, i = (jj * (S - 1) + r) * UPG + hh;
                            if ((pend >> i) & 1ull) {
                                const size_t unit = (((size_t)(tile * S + ks) * S + w) * (JQ * 256) + (size_t)jj * 256 + ctid) * UPG + hh;
                                pv[i] = ld_relaxed_b64(wsu + unit);
                                if (pv[i] != XL_SENT) pend &= ~(1ull << i);
                            }
                        }
            }
            // re-arm my units for the next call (coherence-after the peer's store this thread observed)
#pragma unroll
            for (int jj = 0; jj < JQ; jj++)
#pragma unroll
                for (int r = 0; r < S - 1; r++)
#pragma unroll
                    for (int hh = 0; hh < UPG; hh++) {
                        const int w = r < ks ? r : r + 1;
                        const size_t unit = (((size_t)(tile * S + ks) * S + w) * (JQ * 256) + (size_t)jj * 256 + ctid) * UPG + hh;
                        if (jb + jj < je) st_relaxed_b64(wsu + unit, XL_SENT);
                    }
            if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = gtimer();
            named_bar_sync(1, 256);                           // both WGs done with the ring before P overwrites it
#pragma unroll
            for (int j = 0; j < J; j++) {
                const int q = (j * S + S - 1) / J, qb = J * q / S, jj = j - qb;
                if (q == ks) {
#pragma unroll
                    for (int r = 0; r < S - 1; r++) {
                        float4 p4;
                        if constexpr (XB == 1) {
                            const unsigned long long u = pv[(jj * (S - 1) + r)];
                            const float2 a = unpack_bf16x2((unsigned)u), b = unpack_bf16x2((unsigned)(u >> 32));
                            p4 = make_float4(a.x, a.y, b.x, b.y);
                        } else {
                            const unsigned long long u0 = pv[(jj * (S - 1) + r) * 2], u1 = pv[(jj * (S - 1) + r) * 2 + 1];
                            p4 = make_float4(__uint_as_float((unsigned)u0), __uint_as_float((unsigned)(u0 >> 32)),
                                             __uint_as_float((unsigned)u1), __uint_as_float((unsigned)(u1 >> 32)));
                        }
                        acc[4 * j] += p4.x; acc[4 * j + 1] += p4.y; acc[4 * j + 2] += p4.z; acc[4 * j + 3] += p4.w;
                    }
#pragma unroll
                    for (int h = 0; h < 2; h++)
#pragma unroll
                        for (int e = 0; e < 2; e++) P[(8 * jj + 2 * c + e) * PR3 + r0 + 8 * h] = acc[4 * j + 2 * h + e];
                }
            }
        }
        named_bar_sync(1, 256);
        if (tbuf && ctid == 0) tbuf[cta * 8 + 7] = gtimer();
        const float4* P4 = reinterpret_cast<const float4*>(P);
        __nv_bfloat16* orow = out + (size_t)rt * BN;
        for (int u = ctid; u < ntok * (BN / 8); u += 256) {
            const int t = u / (BN / 8), cc = u % (BN / 8);
            const int tg = tt * BT + 8 * jb + t;
            if (tg < M) store_bf16x8(orow + (size_t)tg * N + 8 * cc, f4scale(P4[t * RW3 + 2 * cc], wscale), f4scale(P4[t * RW3 + 2 * cc + 1], wscale));
        }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        return;
    }
    if constexpr (EM == 4) {
        // EM 3's register-direct exchange (see below) plus the escape x slices: this CTA's own escapes' x columns
        // (captured from the ring, all BT tokens) are cut into the S owners' token slices and stored next to the
        // fragments under the tile-global escape index; the owner pulls every slice of the row tile into MXV and
        // applies all escapes of the tile to its slice from the row-sorted list.
        constexpr int J = BT / 8, JQ = (J + S - 1) / S, TPC = JQ * 8, TPL = (TPC + 31) / 32, TC = TPC / 8;
        constexpr int PR3 = BN + PADF, RW3 = PR3 / 4;
        const int jb = J * ks / S, je = J * (ks + 1) / S, ntok = 8 * (je - jb);
        const int r0 = cw * 64 + ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
        float* P = reinterpret_cast<float*>(sm);
        float4* ws4 = reinterpret_cast<float4*>(ws);
        uint2* ws2 = reinterpret_cast<uint2*>(ws);
        const size_t ntiles = (size_t)gridDim.x * gridDim.y;
        uint4* wsx = reinterpret_cast<uint4*>(ws) + ntiles * (size_t)(S * S * JQ * (XB ? 128 : 256));   // escape slices
        const int ne_own = *reinterpret_cast<const int*>(sm + AREG + M4_NE);
        const int ne_tile = *reinterpret_cast<const int*>(sm + AREG + M4_NET);
        const unsigned short* GIDX = reinterpret_cast<const unsigned short*>(sm + AREG + M4_GIDX);
        const unsigned xcb = base + AREG + XCOL_OFF, mxvb = base + MXV_OFF;
        if (MODE == 0 || MODE == 4 || MODE == 5) wg_wait<0>();
#pragma unroll
        for (int j = 0; j < J; j++) {
            const int q = (j * S + S - 1) / J, qb = J * q / S;
            if (q != ks) {
                const size_t unit = ((size_t)(tile * S + q) * S + ks) * (JQ * 256) + (size_t)(j - qb) * 256 + ctid;
                if constexpr (XB == 0)
                    __stcg(ws4 + unit, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
                else
                    __stcg(ws2 + unit, make_uint2(pack_bf16x2(acc[4 * j], acc[4 * j + 1]), pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3])));
            }
        }
        mbar_wait(escb, 0);
        mbar_wait(capb, 0);                                   // own x columns complete
        for (int u = ctid; u < ne_own * S * TC; u += 256) {
            const int i = u / (S * TC), rem = u % (S * TC), q = rem / TC, cc = rem % TC;
            const int qb = J * q / S;
            const uint4 v = lds128(xcb + (unsigned)(i * BT + 8 * qb + 8 * cc) * 2u);
            __stcg(wsx + ((size_t)(tile * S + q) * 256 + GIDX[i]) * TC + cc, v);
        }
        named_bar_sync(1, 256);
        if (tbuf && ctid == 0) tbuf[cta * 8 + 5] = gtimer();
        if (ctid == 0) {
            const unsigned old = atom_add_acqrel_gpu(cnt + tile, 1u);
            if (tbuf) tbuf[cta * 8 + 6] = gtimer();
            if (old % (unsigned)S != (unsigned)(S - 1)) {
                const unsigned target = old - old % (unsigned)S + (unsigned)S;
                while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
            }
        }
        named_bar_sync(1, 256);
        if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = gtimer();
        // imports, all loads first: the tile's escape x slices for my tokens, then the peers' fragments
        constexpr int EU = (256 * TC + 255) / 256;            // escape slice units per thread (upper bound)
        uint4 ev[EU];
#pragma unroll
        for (int k = 0; k < EU; k++) {
            const int u = ctid + k * 256;
            ev[k] = (u < ne_tile * TC) ? __ldcg(wsx + ((size_t)(tile * S + ks) * 256) * TC + u) : make_uint4(0u, 0u, 0u, 0u);
        }
        float4 pv[JQ][(S > 1) ? (S - 1) : 1];
#pragma unroll
        for (int jj = 0; jj < JQ; jj++)
#pragma unroll
            for (int r = 0; r < S - 1; r++) {
                const int w = r < ks ? r : r + 1;
                const size_t unit = ((size_t)(tile * S + ks) * S + w) * (JQ * 256) + (size_t)jj * 256 + ctid;
                if constexpr (XB == 0) {
                    pv[jj][r] = (jb + jj < je) ? __ldcg(ws4 + unit) : make_float4(0.f, 0.f, 0.f, 0.f);
                } else {
                    const uint2 u = (jb + jj < je) ? __ldcg(ws2 + unit) : make_uint2(0u, 0u);
                    const float2 a = unpack_bf16x2(u.x), b = unpack_bf16x2(u.y);
                    pv[jj][r] = make_float4(a.x, a.y, b.x, b.y);
                }
            }
#pragma unroll
        for (int k = 0; k < EU; k++) {
            const int u = ctid + k * 256;
            if (u < ne_tile * TC) sts128(mxvb + (unsigned)u * 16u, ev[k]);
        }
#pragma unroll
        for (int j = 0; j < J; j++) {
            const int q = (j * S + S - 1) / J, qb = J * q / S, jj = j - qb;
            if (q == ks) {
#pragma unroll
                for (int r = 0; r < S - 1; r++) {
                    acc[4 * j] += pv[jj][r].x; acc[4 * j + 1] += pv[jj][r].y;
                    acc[4 * j + 2] += pv[jj][r].z; acc[4 * j + 3] += pv[jj][r].w;
                }
#pragma unroll
                for (int h = 0; h < 2; h++)
#pragma unroll
                    for (int e = 0; e < 2; e++) P[(8 * jj + 2 * c + e) * PR3 + r0 + 8 * h] = acc[4 * j + 2 * h + e];
            }
        }
        named_bar_sync(1, 256);
        if (tbuf && ctid == 0) tbuf[cta * 8 + 7] = gtimer();
        {   // escapes of the row tile on the owned slice: warp w owns rows [16 w, 16 w + 16), lanes = tokens
            const int wid = cw * 4 + ((tid >> 5) & 3);
            const int* ROFF = reinterpret_cast<const int*>(sm + AREG + M4_ROFF);
            const int2* EDT = reinterpret_cast<const int2*>(sm + AREG + M4_EDT);
            const unsigned short* MXV = reinterpret_cast<const unsigned short*>(sm + MXV_OFF);
            const int ea = ROFF[16 * wid], eb = ROFF[16 * wid + 16];
            if (ea < eb) {
                for (int rr = 16 * wid; rr < 16 * wid + 16; rr++) {
                    const int ra = ROFF[rr], rb_ = ROFF[rr + 1];
                    if (ra == rb_) continue;
                    float v[TPL];
#pragma unroll
                    for (int p = 0; p < TPL; p++) v[p] = P[(lane + 32 * p) * PR3 + rr];
                    for (int e = ra; e < rb_; e++) {
                        const int2 d = EDT[e];
                        const float we = __int_as_float(d.y) - 3.0517578125e-05f;
#pragma unroll
                        for (int p = 0; p < TPL; p++) {
                            const int t = lane + 32 * p;
                            const unsigned short xu = t < TPC ? MXV[e * TPC + t] : (unsigned short)0;
                            v[p] = fmaf(we, __uint_as_float((unsigned)xu << 16), v[p]);
                        }
                    }
#pragma unroll
                    for (int p = 0; p < TPL; p++) P[(lane + 32 * p) * PR3 + rr] = v[p];
                }
            }
        }
        named_bar_sync(1, 256);
        const float4* P4 = reinterpret_cast<const float4*>(P);
        __nv_bfloat16* orow = out + (size_t)rt * BN;
        for (int u = ctid; u < ntok * (BN / 8); u += 256) {
            const int t = u / (BN / 8), cc = u % (BN / 8);
            const int tg = tt * BT + 8 * jb + t;
            if (tg < M) store_bf16x8(orow + (size_t)tg * N + 8 * cc, f4scale(P4[t * RW3 + 2 * cc], wscale), f4scale(P4[t * RW3 + 2 * cc + 1], wscale));
        }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        return;
    }
    if constexpr (EM == 3) {
        // register-direct split-K exchange: token group j (8 tokens = 4 fragment registers) is owned by CTA
        // q(j) = (j S + S - 1) / J; every CTA stores its non-owned groups straight from the fragments into the owner's
        // slab ws[tile][q][writer][jj][256 threads] (fragment order, so the owner adds the peers' values register by
        // register), one acq_rel arrival per CTA (the last arriver skips the poll), then the owned groups go through a
        // small smem tile [TPC][BN] for the escape fix (row-sorted list, one warp per 16 rows, lanes = tokens) and the
        // coalesced bf16 store.
        constexpr int J = BT / 8, JQ = (J + S - 1) / S, TPC = JQ * 8, TPL = (TPC + 31) / 32;
        constexpr int PR3 = BN + PADF, RW3 = PR3 / 4;
        const int jb = J * ks / S, je = J * (ks + 1) / S, ntok = 8 * (je - jb);
        const int r0 = cw * 64 + ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
        float* P = reinterpret_cast<float*>(sm);
        float4* ws4 = reinterpret_cast<float4*>(ws);
        uint2* ws2 = reinterpret_cast<uint2*>(ws);
        if (MODE == 0 || MODE == 4 || MODE == 5) wg_wait<0>();
#pragma unroll
        for (int j = 0; j < J; j++) {
            constexpr int dummy = 0; (void)dummy;
            const int q = (j * S + S - 1) / J, qb = J * q / S;
            if (q != ks) {
                const size_t unit = ((size_t)(tile * S + q) * S + ks) * (JQ * 256) + (size_t)(j - qb) * 256 + ctid;
                if constexpr (XB == 0)
                    __stcg(ws4 + unit, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
                else
                    __stcg(ws2 + unit, make_uint2(pack_bf16x2(acc[4 * j], acc[4 * j + 1]), pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3])));
            }
        }
        named_bar_sync(1, 256);
        if (tbuf && ctid == 0) tbuf[cta * 8 + 5] = gtimer();
        if (ctid == 0) {
            const unsigned old = atom_add_acqrel_gpu(cnt + tile, 1u);
            if (tbuf) tbuf[cta * 8 + 6] = gtimer();
            if (old % (unsigned)S != (unsigned)(S - 1)) {
                const unsigned target = old - old % (unsigned)S + (unsigned)S;
                while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
            }
        }
        named_bar_sync(1, 256);
        if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = gtimer();
        // peers' values of my owned groups: all loads first
        float4 pv[JQ][(S > 1) ? (S - 1) : 1];
#pragma unroll
        for (int jj = 0; jj < JQ; jj++)
#pragma unroll
            for (int r = 0; r < S - 1; r++) {
                const int w = r < ks ? r : r + 1;
                const size_t unit = ((size_t)(tile * S + ks) * S + w) * (JQ * 256) + (size_t)jj * 256 + ctid;
                if constexpr (XB == 0) {
                    pv[jj][r] = (jb + jj < je) ? __ldcg(ws4 + unit) : make_float4(0.f, 0.f, 0.f, 0.f);
                } else {
                    const uint2 u = (jb + jj < je) ? __ldcg(ws2 + unit) : make_uint2(0u, 0u);
                    const float2 a = unpack_bf16x2(u.x), b = unpack_bf16x2(u.y);
                    pv[jj][r] = make_float4(a.x, a.y, b.x, b.y);
                }
            }
#pragma unroll
        for (int j = 0; j < J; j++) {
            const int q = (j * S + S - 1) / J, qb = J * q / S, jj = j - qb;
            if (q == ks) {
#pragma unroll
                for (int r = 0; r < S - 1; r++) {
                    acc[4 * j] += pv[jj][r].x; acc[4 * j + 1] += pv[jj][r].y;
                    acc[4 * j + 2] += pv[jj][r].z; acc[4 * j + 3] += pv[jj][r].w;
                }
#pragma unroll
                for (int h = 0; h < 2; h++)
#pragma unroll
                    for (int e = 0; e < 2; e++) P[(8 * jj + 2 * c + e) * PR3 + r0 + 8 * h] = acc[4 * j + 2 * h + e];
            }
        }
        named_bar_sync(1, 256);
        if (tbuf && ctid == 0) tbuf[cta * 8 + 7] = gtimer();
        // escapes of this row tile on the owned slice: warp w owns rows [16 w, 16 w + 16), lanes = tokens
        mbar_wait(escb, 0);
        mbar_wait(capb, 0);
        {
            const int wid = cw * 4 + ((tid >> 5) & 3);
            const int* ROFF = reinterpret_cast<const int*>(sm + AREG + META3_ROFF);
            const unsigned short* XC = reinterpret_cast<const unsigned short*>(sm + AREG + META3_BYTES);
            const int ea = ROFF[16 * wid], eb = ROFF[16 * wid + 16];
            if (ea < eb) {
                for (int rr = 16 * wid; rr < 16 * wid + 16; rr++) {
                    const int ra = ROFF[rr], rb_ = ROFF[rr + 1];
                    if (ra == rb_) continue;
                    float v[TPL];
#pragma unroll
                    for (int p = 0; p < TPL; p++) v[p] = P[(lane + 32 * p) * PR3 + rr];
                    for (int e = ra; e < rb_; e++) {
                        const int2 d = EDc[e];
                        const float we = __int_as_float(d.y) - 3.0517578125e-05f;
#pragma unroll
                        for (int p = 0; p < TPL; p++) {
                            const int t = lane + 32 * p;
                            const unsigned short xu = t < TPC ? XC[e * TPC + t] : (unsigned short)0;
                            v[p] = fmaf(we, __uint_as_float((unsigned)xu << 16), v[p]);
                        }
                    }
#pragma unroll
                    for (int p = 0; p < TPL; p++) P[(lane + 32 * p) * PR3 + rr] = v[p];
                }
            }
        }
        named_bar_sync(1, 256);
        const float4* P4 = reinterpret_cast<const float4*>(P);
        __nv_bfloat16* orow = out + (size_t)rt * BN;
        for (int u = ctid; u < ntok * (BN / 8); u += 256) {
            const int t = u / (BN / 8), cc = u % (BN / 8);
            const int tg = tt * BT + 8 * jb + t;
            if (tg < M) store_bf16x8(orow + (size_t)tg * N + 8 * cc, f4scale(P4[t * RW3 + 2 * cc], wscale), f4scale(P4[t * RW3 + 2 * cc + 1], wscale));
        }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        return;
    }
    if constexpr (EM == 2) {
        // escapes straight into the accumulator fragments: an escape decoded as 2^-15 (scaled domain), so the warp
        // holding W row r_e adds (w_e - 2^-15) x[t][k_e] over its tokens; x columns from the capture warp (capb)
        mbar_wait(escb, 0);
        mbar_wait(capb, 0);
        const int wid = cw * 4 + ((tid >> 5) & 3);                                 // 16-row slab of this warp
        unsigned long long wm = reinterpret_cast<const unsigned long long*>(sm + AREG + META_WMASK)[wid];
        const __nv_bfloat162* XC2 = reinterpret_cast<const __nv_bfloat162*>(sm + AREG + XCOL_OFF);
        while (wm) {
            const int e = __ffsll((long long)wm) - 1;
            wm &= wm - 1ull;
            const int2 d = EDc[e];
            const int rl = (d.x >> 16) & 15;                                       // row within the slab
            const float we = __int_as_float(d.y) - 3.0517578125e-05f;
            if ((lane >> 2) == (rl & 7)) {
                const __nv_bfloat162* xc = XC2 + e * (BT / 2) + (lane & 3);
                if (rl & 8) {
#pragma unroll
                    for (int j = 0; j < BT / 8; j++) {
                        const float2 xv = __bfloat1622float2(xc[4 * j]);
                        acc[4 * j + 2] = fmaf(we, xv.x, acc[4 * j + 2]);
                        acc[4 * j + 3] = fmaf(we, xv.y, acc[4 * j + 3]);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < BT / 8; j++) {
                        const float2 xv = __bfloat1622float2(xc[4 * j]);
                        acc[4 * j + 0] = fmaf(we, xv.x, acc[4 * j + 0]);
                        acc[4 * j + 1] = fmaf(we, xv.y, acc[4 * j + 1]);
                    }
                }
            }
        }
    }
    // both consumer WGs done reading the ring before it is reused for the fp32 partial tile
    named_bar_sync(1, 256);
    float* P = reinterpret_cast<float*>(sm);
    {
        const int r0 = (BN == 128 ? cw * 64 : 0) + ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
        const int tw0 = TSP ? cw * BTW : 0;
        if (!ALT || cw == 1) {
#pragma unroll
            for (int j = 0; j < BTW / 8; j++)
#pragma unroll
                for (int h = 0; h < 2; h++)
#pragma unroll
                    for (int e = 0; e < 2; e++)
                        P[(tw0 + 8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
        }
        if (ALT) {
            named_bar_sync(1, 256);
            if (cw == 0) {
#pragma unroll
                for (int j = 0; j < BT / 8; j++)
#pragma unroll
                    for (int h = 0; h < 2; h++)
#pragma unroll
                        for (int e = 0; e < 2; e++)
                            P[(8 * j + 2 * c + e) * PR + r0 + 8 * h] += acc[4 * j + 2 * h + e];
            }
        }
    }
    if (EM == 1) {
        // escapes decode as 2^-15 (scaled domain): P[t][r] += -2^-15 * x[t][k] + w * x[t][k], x from the captured columns
        named_bar_sync(1, 256);
        const int ne = SOFFc[KTS];
        const __nv_bfloat16* XC = reinterpret_cast<const __nv_bfloat16*>(sm + AREG + MAXE2 * 8);
        if (ctid < BT) {
            const int t = ctid;
            for (int e = 0; e < ne; e++) {
                const int2 d = EDc[e];
                const float xv = __bfloat162float(XC[e * BT + t]);
                P[t * PR + (d.x >> 16)] += fmaf(__int_as_float(d.y), xv, -3.0517578125e-05f * xv);
            }
        }
    } else if (WF >= 1 && EM == 0) {
        // escapes decode as 2^-15 (scaled domain): P[t][r] += -2^-15 * x[t][k], then += w * x[t][k]
        named_bar_sync(1, 256);
        mbar_wait(escb, 0);
        const int ne = esc_off[rt * S + ks + 1] - esc_off[rt * S + ks];
        const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
        const __nv_bfloat16* XBX = reinterpret_cast<const __nv_bfloat16*>(sm + AREG + MAXE * 8);
        // BT <= 32: (escape, token) pairs over all 256 threads with smem atomics; larger BT: one thread per token
        // row walks every escape in order (atomics on rows of the same few banks cost ~3 us at BT=128, the
        // per-token loop ~1 us more than the atomics at BT <= 32)
        if (BT <= 32) {
            for (int u = ctid; u < ne * BT; u += 256) {
                const int e = u / BT, t = u % BT;
                const int2 d = ED[e];
                const float xv = __bfloat162float(XBX[(e * BT + t) * 8 + (d.x & 7)]);
                atomicAdd(P + t * PR + (d.x >> 16), fmaf(__int_as_float(d.y), xv, -3.0517578125e-05f * xv));
            }
        } else if (ctid < BT) {
            const int t = ctid;
            for (int e = 0; e < ne; e++) {
                const int2 d = ED[e];
                const float xv = __bfloat162float(XBX[(e * BT + t) * 8 + (d.x & 7)]);
                P[t * PR + (d.x >> 16)] += fmaf(__int_as_float(d.y), xv, -3.0517578125e-05f * xv);
            }
        }
    }
    const float4* P4 = reinterpret_cast<const float4*>(P);
    __nv_bfloat16* orow = out + (size_t)rt * BN;
    if (EPR == 1) {
        named_bar_sync(1, 256);
        if (ctid == 0) {
            const unsigned want = *gen_s + 1u;
            while ((int)(ld_acquire_gpu(cnt + 2048 + tile) - want) < 0) { }
        }
        named_bar_sync(1, 256);
        float* of = reinterpret_cast<float*>(outv);
        for (int u = ctid; u < BT * QW; u += 256) {
            const int tg = tt * BT + u / QW;
            if (tg < M) red_add_f4(of + (size_t)tg * N + rt * BN + 4 * (u % QW), P4[(u / QW) * RW + u % QW]);
        }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        return;
    }
    if (CK > 1) {
        // DSMEM pull: CTA z-rank r reduces tokens [r*BT/CK, (r+1)*BT/CK) from every CTA's partial tile, all
        // remote loads of a batch issued before any add (a load->add chain stalls the in-order warp per load).
        // Measured equal to a bulk smem->smem push (one copy per peer): DSMEM moves ~35 GB/s per SM either way.
        cluster_sync_all();                                   // every CTA's partial tile is in its smem
        if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = gtimer();
        const unsigned zr = cluster_ctarank();
        const int ta = (int)zr * BT / CK, tb = ((int)zr + 1) * BT / CK;
        constexpr int MAXU = (((BT + CK - 1) / CK) * QW + 255) / 256;
        constexpr int UB = MAXU < 8 ? MAXU : 8;               // units per load batch (all loads, then adds)
        float4 v[MAXU];
#pragma unroll
        for (int j0 = 0; j0 < MAXU; j0 += UB) {
            float4 w[CK][UB];
#pragma unroll
            for (int j = j0; j < j0 + UB && j < MAXU; j++) {
                const int u = ctid + j * 256;
                const unsigned off = base + (unsigned)(((ta + u / QW) * RW + u % QW) * 16);
#pragma unroll
                for (int r = 0; r < CK; r++)
                    w[r][j - j0] = (u < (tb - ta) * QW) ? ld_cluster_f4(mapa_u32(off, (unsigned)r))
                                                         : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (int j = j0; j < j0 + UB && j < MAXU; j++) {
                v[j] = w[0][j - j0];
#pragma unroll
                for (int r = 1; r < CK; r++) v[j] = f4add(v[j], w[r][j - j0]);
            }
        }
#pragma unroll
        for (int j = 0; j < MAXU; j++) {
            const int u = ctid + j * 256;
            const int tg = tt * BT + ta + u / QW;
            if (u < (tb - ta) * QW && tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(v[j], wscale));
        }
        cluster_sync_all();                                   // peers finished reading this CTA's smem
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        return;
    }
    named_bar_sync(1, 256);
    if (tbuf && ctid == 0) tbuf[cta * 8 + 3] = gtimer();
    if (SK == 1) {
        for (int u = ctid; u < BT * QW; u += 256) {
            const int tg = tt * BT + u / QW;
            if (tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(P4[(u / QW) * RW + u % QW], wscale));
        }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        if constexpr (XM > 1) cluster_sync_all();             // no remote arrive may land after a CTA exits
        return;
    }
    // global split-K exchange
    const int ta = ks * BT / SK, tb = (ks + 1) * BT / SK;
    constexpr int MAXU = (((BT + SK - 1) / SK) * QW + 255) / 256;
    float4 v[MAXU];
#pragma unroll
    for (int j = 0; j < MAXU; j++) {
        const int u = ctid + j * 256;
        v[j] = (u < (tb - ta) * QW) ? P4[(ta + u / QW) * RW + u % QW] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if constexpr (XB == 1) {
        // bf16 partials: 8 per 16 B unit, QW / 2 units per partial row
        constexpr int QH = QW / 2;
        constexpr int MAXU2 = (((BT + SK - 1) / SK) * QH + 255) / 256;
        uint4* wsl = reinterpret_cast<uint4*>(ws) + (size_t)(tile * SK + ks) * (BT * QH);
#pragma unroll 4
        for (int u = ctid; u < BT * QH; u += 256) {
            const int t = u / QH, c = u % QH;
            if (t < ta || t >= tb) __stcg(wsl + u, pack_bf16x8(P4[t * RW + 2 * c], P4[t * RW + 2 * c + 1]));
        }
        named_bar_sync(1, 256);
        if (tbuf && ctid == 0) tbuf[cta * 8 + 5] = gtimer();
        if (ctid == 0) {
            const unsigned old = atom_add_release_gpu(cnt + tile, 1u);
            if (tbuf) tbuf[cta * 8 + 6] = gtimer();
            const unsigned target = old - old % (unsigned)SK + (unsigned)SK;
            while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
        }
        named_bar_sync(1, 256);
        if (tbuf && ctid == 0) tbuf[cta * 8 + 7] = gtimer();
        const uint4* w0 = reinterpret_cast<const uint4*>(ws) + (size_t)tile * SK * (BT * QH);
        uint4 w[SK > 1 ? SK - 1 : 1][MAXU2];
#pragma unroll
        for (int r = 0; r < SK - 1; r++) {
            const int rr = r < ks ? r : r + 1;
#pragma unroll
            for (int j = 0; j < MAXU2; j++) {
                const int u = ctid + j * 256;
                w[r][j] = (u < (tb - ta) * QH) ? __ldcg(w0 + (size_t)rr * (BT * QH) + ta * QH + u) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int j = 0; j < MAXU2; j++) {
            const int u = ctid + j * 256;
            const int t = ta + u / QH, c = u % QH;
            if (u < (tb - ta) * QH) {
                float4 a = P4[t * RW + 2 * c], b = P4[t * RW + 2 * c + 1];
#pragma unroll
                for (int r = 0; r < SK - 1; r++) {
                    float4 pa, pb;
                    unpack_bf16x8(w[r][j], pa, pb);
                    a = f4add(a, pa); b = f4add(b, pb);
                }
                const int tg = tt * BT + t;
                if (tg < M) store_bf16x8(orow + (size_t)tg * N + 8 * c, f4scale(a, wscale), f4scale(b, wscale));
            }
        }
        if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
        if constexpr (XM > 1) cluster_sync_all();             // no remote arrive may land after a CTA exits
        return;
    }
    float4* wsl = reinterpret_cast<float4*>(ws) + (size_t)(tile * SK + ks) * (BT * QW);
#pragma unroll 4
    for (int u = ctid; u < BT * QW; u += 256) {
        const int t = u / QW;
        if (t < ta || t >= tb) __stcg(wsl + u, P4[t * RW + u % QW]);
    }
    named_bar_sync(1, 256);
    if (tbuf && ctid == 0) tbuf[cta * 8 + 5] = gtimer();
    if (ctid == 0) {
        const unsigned old = atom_add_release_gpu(cnt + tile, 1u);
        if (tbuf) tbuf[cta * 8 + 6] = gtimer();
        const unsigned target = old - old % (unsigned)SK + (unsigned)SK;
        while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
    }
    named_bar_sync(1, 256);
    if (tbuf && ctid == 0) tbuf[cta * 8 + 7] = gtimer();
    const float4* w0 = reinterpret_cast<const float4*>(ws) + (size_t)tile * SK * (BT * QW);
    float4 w[SK > 1 ? SK - 1 : 1][MAXU];
#pragma unroll
    for (int r = 0; r < SK - 1; r++) {
        const int rr = r < ks ? r : r + 1;
#pragma unroll
        for (int j = 0; j < MAXU; j++) {
            const int u = ctid + j * 256;
            w[r][j] = (u < (tb - ta) * QW) ? __ldcg(w0 + (size_t)rr * (BT * QW) + ta * QW + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
#pragma unroll
    for (int r = 0; r < SK - 1; r++)
#pragma unroll
        for (int j = 0; j < MAXU; j++) v[j] = f4add(v[j], w[r][j]);
#pragma unroll
    for (int j = 0; j < MAXU; j++) {
        const int u = ctid + j * 256;
        const int tg = tt * BT + ta + u / QW;
        if (u < (tb - ta) * QW && tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(v[j], wscale));
    }
    if (tbuf && ctid == 0) tbuf[cta * 8 + 4] = gtimer();
    if constexpr (XM > 1) cluster_sync_all();                 // no remote arrive may land after a CTA exits
}

}  // namespace pj

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>

static PFN_cuTensorMapEncodeTiled_v12000 m128_encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 f = nullptr;
    if (!f) {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
        TORCH_CHECK(p != nullptr, "m128: cuTensorMapEncodeTiled unavailable");
        f = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    }
    return f;
}

// wp: 12-bit W [N/BN, K/64, BN/16, 3, 32, 4] int32; x [M, K] bf16; out [M, N] bf16; meta: EM 4 per-CTA metadata
// blocks int32 [N/BN * S, 1024]; ws: split-K workspace (S*S*JQ*1024 fp32 + S*256*TPC bf16 per output tile); cnt: arrival
// counters; wscale = 2^-ks
template <int BT, int BN, int KPS, int CK, int SK, int EM, int XM, int XB, int IL, int WF, int TS = 0>
static void m128_run(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& ws,
                     torch::Tensor& cnt, const torch::Tensor& meta, double wscale) {
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
    const int NKT = (int)wp.size(1);
    constexpr int S = CK * SK, JQ = (BT / 8 + S - 1) / S, TPC = JQ * 8;
    TORCH_CHECK(N % (BN * XM) == 0 && K % 64 == 0 && NKT == K / 64 && NKT % KPS == 0 && (NKT / KPS) >= S, "m128: shape");
    TORCH_CHECK(PD_XB27 || (size_t)(N / BN) * ((M + BT - 1) / BT) * (S * S * JQ * 1024 + S * 256 * TPC * 2 / 4) <= (size_t)ws.numel(), "m128: ws");
    TORCH_CHECK((N / BN) * ((M + BT - 1) / BT) <= 2048, "m128: cnt");
    // metadata words: EM 8 one 768-word block per row tile; EM 5/6/7 one 256-word block per CTA; EM 4 1024 per CTA
    const size_t need = EM == 8 ? (size_t)(N / BN) * 768 : (size_t)(N / BN) * S * (EM >= 5 ? 256 : 1024);
    TORCH_CHECK(meta.numel() >= need && meta.is_contiguous() && meta.dtype() == torch::kInt32, "m128: metadata");
    CUtensorMap tm;
    cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)M};
    cuuint64_t gstr[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)(BT / XM)};          // XM 2: each CTA of the pair issues a half box
    cuuint32_t es[2] = {1, 1};
    const CUresult r = m128_encode_fn()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, box, es,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "m128: tensor map encode failed ", (int)r);
    auto fn = pj::pj_gemm<BT, BN, KPS, CK, SK, 0, 0, WF, TS, EM, XM, XB, IL>;
    constexpr int smem = pj::smem_bytes<BT, BN, KPS, CK, WF, KPS, EM>();
    static bool set = false;
    if (!set) {
        TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                    "m128: smem attribute");
        set = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(N / BN, (M + BT - 1) / BT, CK * SK);
    cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = XM;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = CK;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    CUtensorMap tmo = tm;
    if constexpr (XB == 2 || XB == 7) {   // [w17] bf16 out [M][N], box [BTW or 32][64], SW128 (skipped on XB==8 all-LSU)
        cuuint64_t odim[2] = {(cuuint64_t)N, (cuuint64_t)M};
        cuuint64_t ostr[1] = {(cuuint64_t)N * 2};
        constexpr int BTW = (XB == 7) ? 32 : ((BN == 64 && TS == 1) ? BT / 2 : BT);
        cuuint32_t obox[2] = {64, (cuuint32_t)BTW};
        const CUresult ro = m128_encode_fn()(&tmo, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), odim, ostr, obox, es,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        TORCH_CHECK(ro == CUDA_SUCCESS, "m128: out tensor map encode failed ", (int)ro);
        TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kBFloat16 && ((uintptr_t)out.data_ptr()) % 16 == 0, "m128: out");
    }
    const cudaError_t e = cudaLaunchKernelEx(&cfg, fn, tm, tmo, (const char*)wp.data_ptr(), out.data_ptr(),
                                             ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(), M, N, NKT, NKT,
                                             (unsigned long long*)nullptr, meta.data_ptr<int>(), (const float*)nullptr,
                                             (const int*)nullptr, (float)wscale, WF == 3 ? 0x8F8F8F8Fu : 0x87878787u, WF == 3 ? 0x30303030u : 0x38383838u,
                                             (const __nv_bfloat16*)x.data_ptr());
    TORCH_CHECK(e == cudaSuccess, "m128: launch failed ", cudaGetErrorString(e));
}

void m128w_launch(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                 torch::Tensor meta, double wscale, int64_t cfg_id) {
    switch (cfg_id) {
        case 0: m128_run<128, 128, 1, 1, 4, 5, 1, 1, 0, 3>(x, wp, out, ws, cnt, meta, wscale); break;
        case 1: m128_run<128, 128, 1, 1, 7, 5, 1, 1, 0, 3>(x, wp, out, ws, cnt, meta, wscale); break;
        case 2: m128_run<128, 128, 1, 1, 2, 5, 1, 1, 0, 3>(x, wp, out, ws, cnt, meta, wscale); break;
        case 3: m128_run<128, 128, 1, 1, 4, 5, 1, 2, 0, 3>(x, wp, out, ws, cnt, meta, wscale); break;   // [proj-b] XB 2
        case 4: m128_run<128, 128, 1, 1, 7, 5, 1, 2, 0, 3>(x, wp, out, ws, cnt, meta, wscale); break;
        case 5: m128_run<128, 128, 1, 1, 2, 5, 1, 2, 0, 3>(x, wp, out, ws, cnt, meta, wscale); break;
        case 6: m128_run<128, 128, 1, 1, 4, 9, 1, 2, 0, 1>(x, wp, out, ws, cnt, meta, wscale); break;   // [proj-def] WF 1 EM 9 XB 2
        case 7: m128_run<128, 128, 1, 1, 7, 9, 1, 2, 0, 1>(x, wp, out, ws, cnt, meta, wscale); break;
        case 8: m128_run<128, 128, 1, 1, 2, 9, 1, 2, 0, 1>(x, wp, out, ws, cnt, meta, wscale); break;
        case 13: m128_run<32, 128, 1, 1, 7, 9, 1, 2, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;   // [w10b] qkv_gate M=32 (126 CTAs)
        case 18: m128_run<32, 128, 2, 1, 4, 9, 1, 2, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;   // [w13] pooler M=17..32 KPS=2 (128 CTAs)
        case 19: m128_run<32, 128, 2, 1, 7, 9, 1, 2, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;   // [w13] qkv_gate M=17..32 KPS=2 (126 CTAs)
        case 20: m128_run<32, 128, 2, 1, 2, 9, 1, 2, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;   // [w13] unpooler M=17..32 KPS=2 (128 CTAs)
        case 21: m128_run<128, 64, 2, 1, 1, 9, 1, 2, 0, 1, 1>(x, wp, out, ws, cnt, meta, wscale); break;   // [w13] o M=103..128 12-bit KPS=2 TS=1 SK=1 (128 CTAs)
        case 22: m128_run<128, 128, 2, 1, 4, 9, 1, 2, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;  // [w13] pooler M=65..128 KPS=2 (128 CTAs)
        case 23: m128_run<128, 128, 2, 1, 7, 9, 1, 2, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;  // [w13] qkv_gate M=65..128 KPS=2 (126 CTAs)
        case 24: m128_run<128, 128, 2, 1, 2, 9, 1, 2, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;  // [w13] unpooler M=65..128 KPS=2 (128 CTAs)
        case 25: m128_run<128, 128, 1, 1, 4, 9, 1, 7, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;  // [w17] pooler M=65..128 KS-staggered XB=7
        case 28: m128_run<32, 128, 2, 1, 4, 9, 1, 8, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;   // [w17] pooler M=17..32 XB=8 all-LSU
        case 29: m128_run<32, 128, 2, 1, 7, 9, 1, 8, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;   // [w17] qkv_gate M=17..32 XB=8 all-LSU
        case 31: m128_run<128, 128, 1, 1, 4, 9, 1, 8, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;  // [w18] pooler M=65..128 XB=8 all-LSU
        case 32: m128_run<128, 128, 1, 1, 7, 9, 1, 8, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;  // [w18] qkv_gate M=65..128 XB=8 all-LSU
        case 33: m128_run<128, 128, 1, 1, 2, 9, 1, 8, 0, 1, 0>(x, wp, out, ws, cnt, meta, wscale); break;  // [w18] unpooler M=65..128 XB=8 all-LSU
        default: TORCH_CHECK(false, "m128: unknown cfg ", cfg_id);
    }
}
'''

_M128W_CPP = 'void m128w_launch(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, torch::Tensor meta, double wscale, int64_t cfg_id);\n'

import hashlib as _m128w_hashlib
_m128w_ext = _LvExt(
    name="okc_m128w_w18_" + _m128w_hashlib.md5(_M128W_SRC.encode()).hexdigest()[:8],
    cpp_sources=[_M128W_CPP],
    cuda_sources=[_M128W_SRC],
    functions=["m128w_launch"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
    verbose=False,
)
_M128W_CFGS = [
    (128, 128, 1, 1, 4, 5, 1, 1, 0, 3, 0), (128, 128, 1, 1, 7, 5, 1, 1, 0, 3, 0), (128, 128, 1, 1, 2, 5, 1, 1, 0, 3, 0),
    (128, 128, 1, 1, 4, 5, 1, 2, 0, 3, 0), (128, 128, 1, 1, 7, 5, 1, 2, 0, 3, 0), (128, 128, 1, 1, 2, 5, 1, 2, 0, 3, 0),
    (128, 128, 1, 1, 4, 9, 1, 2, 0, 1, 0), (128, 128, 1, 1, 7, 9, 1, 2, 0, 1, 0), (128, 128, 1, 1, 2, 9, 1, 2, 0, 1, 0),
    (256, 64, 1, 1, 2, 9, 1, 2, 0, 1, 1), (256, 64, 1, 1, 3, 9, 1, 2, 0, 1, 1), (256, 64, 1, 1, 1, 9, 1, 2, 0, 1, 1),
    (32, 128, 1, 1, 4, 9, 1, 2, 0, 1, 0), (32, 128, 1, 1, 7, 9, 1, 2, 0, 1, 0), (32, 128, 1, 1, 2, 9, 1, 2, 0, 1, 0),
    (16, 128, 1, 1, 4, 9, 1, 2, 0, 1, 0), (16, 128, 1, 1, 7, 9, 1, 2, 0, 1, 0), (16, 128, 1, 1, 2, 9, 1, 2, 0, 1, 0),
    (32, 128, 2, 1, 4, 9, 1, 2, 0, 1, 0), (32, 128, 2, 1, 7, 9, 1, 2, 0, 1, 0), (32, 128, 2, 1, 2, 9, 1, 2, 0, 1, 0),
    (128, 64, 2, 1, 1, 9, 1, 2, 0, 1, 1),
    (128, 128, 2, 1, 4, 9, 1, 2, 0, 1, 0), (128, 128, 2, 1, 7, 9, 1, 2, 0, 1, 0), (128, 128, 2, 1, 2, 9, 1, 2, 0, 1, 0),
    (128, 128, 1, 1, 4, 9, 1, 7, 0, 1, 0),
    (128, 128, 1, 1, 7, 9, 1, 7, 0, 1, 0), (128, 128, 1, 1, 2, 9, 1, 7, 0, 1, 0),
    (32, 128, 2, 1, 4, 9, 1, 8, 0, 1, 0), (32, 128, 2, 1, 7, 9, 1, 8, 0, 1, 0), (32, 128, 2, 1, 2, 9, 1, 8, 0, 1, 0),
    (128, 128, 1, 1, 4, 9, 1, 8, 0, 1, 0), (128, 128, 1, 1, 7, 9, 1, 8, 0, 1, 0), (128, 128, 1, 1, 2, 9, 1, 8, 0, 1, 0),
]   # cfg id -> (BT, BN, KPS, CK, SK, EM, XM, XB, IL, WF, TS)
_M128W_ROUTES = {'pooler': [(17, 32, 28), (65, 128, 31)], 'qkv_gate': [(17, 32, 29), (65, 128, 7)], 'unpooler': [(17, 32, 20), (65, 128, 33)]}
_M128W_CNT = 4096                 # per cfg id: arrival counters per output tile
_M128W_MAX_CTAS = 132             # SK > 1 spins on the peers of its tile: every CTA must be co-resident
_M128W_META_WORDS = 256           # pj_gen8 META_BYTES / 4: one 1 KB metadata block per CTA (row tile, k-split)
_M128W_MAXE_OWN = 64              # pj_gen8: escapes of one CTA k-range (one Xe column each, 4 chunks of 16)


def _m128w_meta5(enc, bn, s, kps):
    """Per-CTA metadata blocks (pj_gen8 EM 5/6 = pj_gen7 EM 2 layout) int32 [N/bn * s, 256]: own k-range escapes in
    (stage, k, row) order ED[64] (row_local << 16 | k, w 2^ks-scaled fp32 bits) @ word 0, per-stage offsets
    SOFF[KTS + 1] @ 128, stage mask u64 @ 224, ne @ 226. Returns (blocks, worst own escapes per CTA)."""
    N, K = enc["N"], enc["K"]
    rc, wv = enc["esc_rc"], enc["esc_w"]
    dev = enc["packed"].device
    nrb, nstg = N // bn, (K // 64) // kps
    blocks = torch.zeros((nrb * s, _M128W_META_WORDS), dtype=torch.int32, device=dev)
    if len(rc) == 0:
        return blocks, 0
    r_all, k_all = rc[:, 0].long(), rc[:, 1].long()
    wbits = wv.float().contiguous().view(torch.int32)
    rb_all = r_all // bn
    sbk = torch.tensor([nstg * i // s for i in range(s + 1)], device=dev)
    ksi = torch.searchsorted(sbk, (k_all // 64) // kps, right=True) - 1
    key = rb_all * s + ksi
    order = torch.argsort((key * K + k_all) * bn + (r_all - rb_all * bn))
    r_s, k_s, w_s, key_s = r_all[order] - rb_all[order] * bn, k_all[order], wbits[order], key[order]
    cnt = torch.bincount(key_s, minlength=nrb * s)
    start = torch.cumsum(cnt, 0) - cnt
    worst = int(cnt.max())
    if worst > _M128W_MAXE_OWN:
        return blocks, worst
    pos = torch.arange(len(order), device=dev) - start[key_s]
    blocks[key_s, 2 * pos] = ((r_s << 16) | k_s).to(torch.int32)
    blocks[key_s, 2 * pos + 1] = w_s
    stg_local = (k_s // 64) // kps - sbk[ksi[order]]
    kts_max = max(nstg * (i + 1) // s - nstg * i // s for i in range(s))
    assert kts_max <= 64
    sc = torch.zeros((nrb * s, kts_max), dtype=torch.long, device=dev)
    sc.index_put_((key_s, stg_local), torch.ones_like(key_s), accumulate=True)
    soff = torch.cat([torch.zeros((nrb * s, 1), dtype=torch.long, device=dev), torch.cumsum(sc, 1)], 1)
    blocks[:, 128:128 + kts_max + 1] = soff.to(torch.int32)
    bitw = 1 << torch.arange(kts_max, device=dev, dtype=torch.long)
    mask = ((sc > 0).long() * bitw).sum(1)
    lo, hi = mask & 0xFFFFFFFF, (mask >> 32) & 0xFFFFFFFF
    blocks[:, 224] = torch.where(lo >= (1 << 31), lo - (1 << 32), lo).to(torch.int32)
    blocks[:, 225] = torch.where(hi >= (1 << 31), hi - (1 << 32), hi).to(torch.int32)
    blocks[:, 226] = cnt.to(torch.int32)
    return blocks.contiguous(), worst


def _m128w_meta8(enc, bn, s, kps, nst=7):
    """pj_gen8 EM 8 per-ROW-TILE blocks int32 [N/bn, 768]: the row tile's escapes sorted by (k, row) ED_T[256]
    (row_local << 16 | k, w 2^ks-scaled fp32 bits) @ word 0, per-k-tile offsets KOFF[NKT + 1] @ word 512. Returns
    (blocks, worst capture slots per CTA = static k-range escapes + every pooled stage of its tile, worst per tile)."""
    N, K = enc["N"], enc["K"]
    rc, wv = enc["esc_rc"], enc["esc_w"]
    dev = enc["packed"].device
    nrb, nkt = N // bn, K // 64
    nstg = nkt // kps
    blocks = torch.zeros((nrb, 768), dtype=torch.int32, device=dev)
    if nkt + 1 > 256:
        return blocks, 1000, 1000
    if len(rc) == 0:
        return blocks, 0, 0
    r_all, k_all = rc[:, 0].long(), rc[:, 1].long()
    wbits = wv.float().contiguous().view(torch.int32)
    rb_all = r_all // bn
    order = torch.argsort((rb_all * K + k_all) * bn + (r_all - rb_all * bn))
    r_s, k_s, w_s, rb_s = r_all[order] - rb_all[order] * bn, k_all[order], wbits[order], rb_all[order]
    cnt = torch.bincount(rb_s, minlength=nrb)
    worst_tile = int(cnt.max())
    if worst_tile > 256:
        return blocks, 1000, worst_tile
    start = torch.cumsum(cnt, 0) - cnt
    pos = torch.arange(len(order), device=dev) - start[rb_s]
    blocks[rb_s, 2 * pos] = ((r_s << 16) | k_s).to(torch.int32)
    blocks[rb_s, 2 * pos + 1] = w_s
    kc = torch.zeros((nrb, nkt), dtype=torch.long, device=dev)
    kc.index_put_((rb_s, k_s // 64), torch.ones_like(rb_s), accumulate=True)
    koff = torch.cat([torch.zeros((nrb, 1), dtype=torch.long, device=dev), torch.cumsum(kc, 1)], 1)
    blocks[:, 512:512 + nkt + 1] = koff.to(torch.int32)
    d8 = (nstg // s) // 4
    if nstg // s - d8 < nst:
        d8 = 0
    se = [nstg * (i + 1) // s for i in range(s)]
    sb = [nstg * i // s for i in range(s)]
    ko = koff.cpu()
    worst = 0
    for rb in range(nrb):
        pool = sum(int(ko[rb, e * kps] - ko[rb, (e - d8) * kps]) for e in se)
        for i in range(s):
            worst = max(worst, int(ko[rb, (se[i] - d8) * kps] - ko[rb, sb[i] * kps]) + pool)
    return blocks.contiguous(), worst, worst_tile


def _g13_gather(N, K, dev):
    NT, NC = N // 16, K // 64
    ar = lambda n: torch.arange(n, device=dev, dtype=torch.long)
    rt, c, l, j = ar(NT).view(NT, 1, 1, 1, 1), ar(NC).view(1, NC, 1, 1, 1), ar(32).view(1, 1, 32, 1, 1), ar(4).view(1, 1, 1, 4, 1)
    row = 16 * rt + (l >> 2) + torch.tensor((0, 0, 8, 8, 0, 0, 8, 8), device=dev).view(1, 1, 1, 1, 8)
    k = 64 * c + 16 * j + 2 * (l & 3) + torch.tensor((0, 1, 0, 1, 8, 9, 8, 9), device=dev).view(1, 1, 1, 1, 8)
    return row * K + k


def _g13_u16(w):
    return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def _g13_i32(v):
    v = v & 0xFFFFFFFF
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def _g13_encode(w):
    """13-bit window code (natural fragment order): g12 words p0 p1 X [NT, NC, 3, 32, 4] + E plane [NT, NC, 32]."""
    N, K = w.shape
    dev = w.device
    u = _g13_u16(w)
    e = (u >> 7) & 0xFF
    h = torch.bincount(e.flatten(), minlength=256).cpu().long()
    h[0] = 0
    h[255] = 0
    cs = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(h, 0)])
    elo = int(torch.argmax(cs[33:256] - cs[1:224])) + 1          # best window [elo, elo + 31]
    ks = 96 - elo
    inwin = (e >= elo) & (e <= elo + 31)
    us = (u & 0x807F) | (((e + ks) & 0xFF) << 7)
    low = torch.where(inwin, us & 0xFF, torch.zeros_like(us))
    s = torch.where(inwin, (us >> 15) & 1, torch.zeros_like(us))
    hh = torch.where(inwin, ((us >> 8) & 0x7F) - 48, torch.zeros_like(us))
    if int(hh.min()) < 0 or int(hh.max()) > 15:
        return None
    G = _g13_gather(N, K, dev)
    lg, sg, hg = low.flatten().long()[G], s.flatten().long()[G], hh.flatten().long()[G]
    h3, hl = hg >> 3, hg & 7
    LA = lg[..., 0] | lg[..., 1] << 8 | lg[..., 2] << 16 | lg[..., 3] << 24
    LB = lg[..., 4] | lg[..., 5] << 8 | lg[..., 6] << 16 | lg[..., 7] << 24
    X = torch.zeros_like(LA)
    for i in range(4):
        X = X | (sg[..., i] << 7 | hl[..., 4 + ((i + 1) & 3)] << 4 | sg[..., 4 + i] << 3 | hl[..., i]) << (8 * i)
    E = torch.zeros_like(LA[..., 0])
    for j in range(4):
        for b in range(4):
            E = E | (h3[..., j, b] << (8 * b + 2 * j)) | (h3[..., j, 4 + b] << (8 * b + 2 * j + 1))
    p0 = torch.stack([LA[..., 0], LB[..., 0], LA[..., 1], LB[..., 1]], -1)
    p1 = torch.stack([LA[..., 2], LB[..., 2], LA[..., 3], LB[..., 3]], -1)
    packed = _g13_i32(torch.stack([p0, p1, X], dim=2))
    esc = (~inwin).nonzero()
    wv = w[esc[:, 0], esc[:, 1]].float() * (2.0 ** ks)
    return dict(packed=packed.contiguous(), eplane=_g13_i32(E).contiguous(), ks=ks, N=N, K=K, esc_rc=esc, esc_w=wv)


def _g13_decode_ref(enc):
    N, K, ks = enc["N"], enc["K"], enc["ks"]
    P = enc["packed"].long() & 0xFFFFFFFF
    L = torch.cat([P[:, :, 0], P[:, :, 1]], -1)
    X = P[:, :, 2]
    E = enc["eplane"].long() & 0xFFFFFFFF
    LA, LB = L[..., 0::2], L[..., 1::2]
    M3 = 0x08080808
    sh = lambda v, n: ((v << n) if n >= 0 else (v >> -n)) & 0xFFFFFFFF
    vals = []
    for j in range(4):
        x = X[..., j]
        xr = ((x << 4) | (x >> 28)) & 0xFFFFFFFF
        ea, eb = sh(E, 3 - 2 * j), sh(E, 2 - 2 * j)
        ha = (((x & ~M3 & 0xFFFFFFFF) | (ea & M3)) & 0x8F8F8F8F) | 0x30303030
        hb = (((xr & ~M3 & 0xFFFFFFFF) | (eb & M3)) & 0x8F8F8F8F) | 0x30303030
        v = [((ha >> (8 * b)) & 0xFF) << 8 | ((LA[..., j] >> (8 * b)) & 0xFF) for b in range(4)]
        v += [((hb >> (8 * b)) & 0xFF) << 8 | ((LB[..., j] >> (8 * b)) & 0xFF) for b in range(4)]
        vals.append(torch.stack(v, -1))
    dec = torch.stack(vals, 3).flatten()
    idx = _g13_gather(N, K, P.device).flatten()
    ee = (dec >> 7) & 0xFF
    orig = (dec & 0x807F) | (((ee - ks) & 0xFF) << 7)
    out = torch.empty(N * K, dtype=torch.long, device=dec.device)
    out[idx] = orig
    out = out.view(N, K)
    rc = enc["esc_rc"]
    if len(rc):
        out[rc[:, 0], rc[:, 1]] = _g13_u16((enc["esc_w"] * (2.0 ** -ks)).to(torch.bfloat16)).long()
    return torch.where(out >= 32768, out - 65536, out).to(torch.int16).view(torch.bfloat16)


def _pj13_pack(w, bn):
    """W bf16 [N, K] -> (13-bit words regrouped [N/bn, K/64, bn/16, 416] int32, enc), torch.equal-gated, or None."""
    N, K = w.shape
    if N % bn or K % 64 or w.dtype != torch.bfloat16:
        return None
    enc = _g13_encode(w)
    if enc is None or not torch.equal(_g13_decode_ref(enc), w):
        return None
    NT, NC = N // 16, K // 64
    slab = torch.cat([enc["packed"].view(NT, NC, 384), enc["eplane"].view(NT, NC, 32)], -1)    # [NT, NC, 416]
    pk = slab.view(N // bn, bn // 16, NC, 416).permute(0, 2, 1, 3).contiguous()
    return pk, enc


def prepare(weights):
    state = _m128w_prev.prepare(weights)
    dev = state["pooler"].device if "pooler" in state else torch.device("cuda")
    if torch.cuda.get_device_properties(dev).multi_processor_count < _M128W_MAX_CTAS:
        return state
    wsn = 64
    enc_cache = {}
    meta_cache = {}
    for layer, wins in _M128W_ROUTES.items():
        w = state.get(layer)
        if w is None or w.dtype != torch.bfloat16:
            continue
        N, K = w.shape
        for mlo, mhi, cid in wins:
            bt, bn, kps, ck, sk, em, xm, xb, il, wf, ts = _M128W_CFGS[cid]
            s = ck * sk
            if N % (bn * xm) or K % (64 * kps):
                continue
            ekey = (layer, wf)
            if ekey not in enc_cache:
                if wf == 3:
                    enc = _g13_encode(w)
                    if enc is None or not torch.equal(_g13_decode_ref(enc), w):
                        enc = None
                else:
                    enc = _g12c.encode(w, natural=True)
                    if not torch.equal(_g12c.decode_ref(enc), w):
                        enc = None
                    elif len(enc["esc_w"]) > 0 and (
                        int((enc["esc_w"].float().contiguous().view(torch.int32) & 0xFFFF).abs().max()) != 0
                        or bool((~torch.isfinite(enc["esc_w"])).any().item())
                        or bool(((enc["esc_w"] != 0) & (enc["esc_w"].abs() < 1.1754943508222875e-38)).any().item())
                        or bool(((w != 0) & (w.abs() < 1.1754943508222875e-38)).any().item())
                    ):
                        enc = None
                enc_cache[ekey] = enc
            enc = enc_cache[ekey]
            if enc is None:
                continue
            wkey = "m128w_w_%d_%d_%s" % (wf, bn, layer)
            pk = state.get(wkey)
            if pk is None and wf == 1:
                _pjk = state.get("pj12_%d_%s" % (bn, layer))
                pk = _pjk.clone() if _pjk is not None else None
            if pk is None:
                if wf == 3:
                    NT, NC = N // 16, K // 64
                    slab = torch.cat([enc["packed"].view(NT, NC, 384), enc["eplane"].view(NT, NC, 32)], -1)
                    pk = slab.view(N // bn, bn // 16, NC, 416).permute(0, 2, 1, 3).contiguous()
                else:
                    pk = enc["packed"].view(N // bn, bn // 16, K // 64, 3, 32, 4).permute(0, 2, 1, 3, 4, 5).contiguous()
            mkey = (layer, wf, bn, s, kps, em)
            if mkey not in meta_cache:
                if em == 8:
                    meta, worst_own, _ = _m128w_meta8(enc, bn, s, kps)
                else:
                    meta, worst_own = _m128w_meta5(enc, bn, s, kps)
                meta_cache[mkey] = (meta, worst_own)
            meta, worst_own = meta_cache[mkey]
            if worst_own > _M128W_MAXE_OWN:
                continue
            state[wkey] = pk
            state["m128w_e_%d_%s" % (cid, layer)] = (meta, 2.0 ** -enc["ks"])
            if xb not in (2, 7, 8):
                jq = (bt // 8 + s - 1) // s
                tiles = (N // bn) * ((mhi + bt - 1) // bt)
                wsn = max(wsn, tiles * (s * s * jq * 1024 + s * 256 * (jq * 8) * 2 // 4))
    # EM 6: every exchange unit holds the all-ones sentinel between calls (each call re-arms what it consumed)
    state["m128w_ws"] = torch.full((wsn,), -1, dtype=torch.int32, device=dev).view(torch.float32)
    state["m128w_cnt"] = torch.zeros(len(_M128W_CFGS) * _M128W_CNT, dtype=torch.int32, device=dev)
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    wins = _M128W_ROUTES.get(layer)
    if wins is not None and "m128w_ws" in state:
        for mlo, mhi, cid in wins:
            if mlo <= m <= mhi:
                bt, bn, kps, ck, sk, em, xm, xb, il, wf, ts = _M128W_CFGS[cid]
                wp = state.get("m128w_w_%d_%d_%s" % (wf, bn, layer))
                esc = state.get("m128w_e_%d_%s" % (cid, layer))
                x = data["x"]
                if (wp is not None and esc is not None and x.is_contiguous() and x.dtype == torch.bfloat16
                        and x.data_ptr() % 16 == 0 and x.shape[0] == m and x.shape[1] == k and n % (bn * xm) == 0
                        and n == wp.shape[0] * bn and k == wp.shape[1] * 64 and ((k // 64) // kps) >= ck * sk
                        and (n // bn) * ((m + bt - 1) // bt) * ck * sk <= _M128W_MAX_CTAS):
                    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                    meta, wsc = esc
                    _m128w_ext.m128w_launch(x, wp, out, state["m128w_ws"],
                                            state["m128w_cnt"][cid * _M128W_CNT:(cid + 1) * _M128W_CNT], meta, wsc, cid)
                    return out
                break
    return _m128w_prev.kernel_fn(data, state)


# ===================================================================================================
# [proj-next] gxt layer (pn_mk_gxt.py; LOG "[proj-next]"): routes {'pooler': [(2, 8, (2, 8, 16, 2, 8, 2)), (9, 16, (2, 8, 16, 2, 16, 2))], 'unpooler': [(9, 16, (4, 4, 16, 2, 16, 2))], 'o': [(2, 8, (4, 4, 4, 2, 8, 2)), (9, 16, (4, 4, 4, 2, 16, 2))]} (layer -> (m_lo, m_hi, (R, G, SPW, U, MT, EM)))
# on the base's lossless 12-bit g12
# planes. W streams by LDG into a per-warp register ring (the m8 gemm_kq decode + mma.sync), x B fragments by __ldg in
# the same ring (the R row-tile warps of a k-group share them through L1); CTA = R row tiles x G k-groups over the
# whole K (no split-K, no cluster), 128 CTAs; a helper warp builds the escape corrections ((w - 2^-15) x, exact) off
# the stream's path (3 more helpers exit at entry); in-CTA fold over the k-groups; the exact 2^-ks rescale is undone
# at the bf16 store.
import types as _gx_types

_gx_prev = _gx_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)
_GX_SRC = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
// [proj-next] gxt: 12-bit lossless GEMM for m 9..16 (pooler / unpooler / o), y[m, n] = x[m, K] @ W[:n]^T.
// Production version of gx16 (pn_gx16.cuh; measurements in LOG "[proj-next]" 2026-10-26/27).
// W: the bank's g12 planes (state["g12_<layer>"]: per 16-row tile and k64 chunk 3 x 32 uint4, gemm_kq k order, exact
// 2^ks rescale undone at the store) streamed by LDG into a per-warp register ring, decoded in registers (7 INT ops per
// 8 weights) into mma.sync m16n8k16 A fragments; x B fragments by __ldg in the same ring (same queue position as the W
// loads; the R row-tile warps of a k-group share the x lines through L1). CTA = R row tiles x G k-groups streaming
// warps over the whole K (no split-K, no cluster): warp (r = w % R, gk = w / R) streams row tile blockIdx.x * R + r
// over k64 chunks gk*SPW .. gk*SPW + SPW. In-CTA fold over the G k-groups in smem, bf16 store.
// Escapes (code 0 decodes to 2^-15; zeros / far tail; the bank's g12 patch list, <= 32 per 16-row tile) are fixed
// exactly by adding (w - 2^-15) * x[tok][k] in fp32 (both products exact), by one of two mechanisms:
//   EM 1 (tail gather, 512 threads): the main loop has no escape code; in the last ring block every warp gathers, for
//        up to 16 of its own escapes, x[tok][k] with __ldg (lane = token tok = lane & 15 for half lane >> 4, 8 slots
//        each) and adds the fixes into its fold slice after the loop; more than 16 escapes in one warp range (never
//        seen: max 6-10 over 5 weight seeds) take a serial slow path.
//   EM 2 (helper warps, R*G*32 + 128 threads): warp R*G collects the CTA's escapes and their x values (one round trip
//        per 32 escapes) into its own correction buffers, warps R*G+1 .. R*G+3 exit at entry (one helper per SMSP).
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

namespace gxt {
#define GXT __device__ __forceinline__

GXT uint4 ldw(const uint4* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
GXT void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
GXT uint32_t andor(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
GXT void g12_dec(uint32_t la, uint32_t lb, uint32_t x, uint32_t km, uint32_t kc, uint32_t& a0, uint32_t& a1,
                 uint32_t& a2, uint32_t& a3) {
  const uint32_t ha = andor(x, km, kc);
  const uint32_t hb = andor(__funnelshift_l(x, x, 4), km, kc);
  a0 = __byte_perm(la, ha, 0x5140);
  a1 = __byte_perm(la, ha, 0x7362);
  a2 = __byte_perm(lb, hb, 0x5140);
  a3 = __byte_perm(lb, hb, 0x7362);
}

template <int R, int G, int EM>
constexpr int nthreads() { return R * G * 32 + (EM >= 2 ? 128 : 0); }

template <int R, int G, int MT, int EM, bool HAS_SUB = false>
constexpr int smem_bytes() {   // fold [G][MT][RS] (+ EM 2: corrections (32/MT) x [MT][RS] (x2 if HAS_SUB) + escape list [32R] int2)
  return G * MT * (R * 16 + 4) * 4 + (EM >= 2 ? (HAS_SUB ? 64 : 32) * (R * 16 + 4) * 4 + R * 32 * 8 : 0);
}

template <int R, int G, int SPW, int U, int MT, int EM, bool HAS_SUB = false>
__global__ void __launch_bounds__(nthreads<R, G, EM>(), 1)
gxt_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,
      const int2* __restrict__ pt, float vdec, float oscale, int nc, int m, int n, uint32_t km, uint32_t kc) {
  constexpr int NP = 3, NT = MT / 8;
  constexpr int ROWS = R * 16, RS = ROWS + 4;   // fold row stride: fragment stores hit banks (8t + g), distinct
  static_assert(MT == 8 || MT == 16 || MT == 32, "gxt: MT 8 / 16 / 32");
  static_assert(EM == 2 || MT == 16, "gxt: EM 1 assumes MT 16");
  static_assert(SPW % U == 0 && SPW > U, "gxt: SPW");
  static_assert(EM == 1 || EM == 2 || EM == 3, "gxt: EM");   // EM 3 = EM 2 + one named barrier per step per k-group (probe)
  static_assert((MT * ROWS / 4) <= R * G * 32, "one float4 of the tile per streaming thread");
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* red = reinterpret_cast<float*>(smem_raw);   // [G][MT][RS]
  float* cor = red + G * MT * RS;                    // EM 2: [32 / MT][MT][RS]
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int K = nc * 64;
  const int rb = blockIdx.x;

  if constexpr (!HAS_SUB) {
    if constexpr (EM >= 2) {
      if (w > R * G) return;   // helpers 1..3 (they only keep the warp -> SMSP layout of the streaming warps)
      if (w == R * G) {
        for (int i = lane; i < 32 * RS; i += 32) cor[i] = 0.f;
        int2 e4[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
          const int2* a = pt + (size_t)(rb * R + rr) * 32 + lane;
          asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(e4[rr].x), "=r"(e4[rr].y) : "l"(a));
        }
        int2* lst = reinterpret_cast<int2*>(cor + 32 * RS);
        int nesc = 0;
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
          const unsigned row = (unsigned)e4[rr].x >> 16;
          const bool ok = row < 16u;
          const unsigned em = __ballot_sync(0xffffffffu, ok);
          const int pos = __popc(em & ((1u << lane) - 1u));
          if (ok) lst[nesc + pos] = make_int2((int)(((16 * rr + (int)row) << 16) | (e4[rr].x & 0xFFFF)), e4[rr].y);
          nesc += __popc(em);
        }
        __syncwarp();
        constexpr int HS = 32 / MT;
        const int h = lane / MT;
        const int tl = lane % MT;
        const int tk = min(tl, m - 1);
        float* corh = cor + h * MT * RS;
        for (int e0 = 0; e0 < nesc; e0 += 16 * HS) {
          float xv[16];
          int2 d[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int e = e0 + h + HS * i;
            d[i] = (e < nesc) ? lst[e] : make_int2(0, 0);
          }
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int e = e0 + h + HS * i;
            xv[i] = (e < nesc) ? __bfloat162float(__ldg(xh + (size_t)tk * K + (d[i].x & 0xFFFF))) : 0.f;
          }
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int e = e0 + h + HS * i;
            if (e < nesc) corh[tl * RS + (d[i].x >> 16)] += (__int_as_float(d[i].y) - vdec) * xv[i];
          }
        }
        __syncthreads();
        return;
      }
    }
  } else {
    if constexpr (EM >= 2) {
      if (w > R * G) return;
      if (w == R * G) {
        for (int i = lane; i < 64 * RS; i += 32) cor[i] = 0.f;
        int2 e4[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
          const int2* a = pt + (size_t)(rb * R + rr) * 32 + lane;
          asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(e4[rr].x), "=r"(e4[rr].y) : "l"(a));
        }
        int2* lst = reinterpret_cast<int2*>(cor + 64 * RS);
        int nesc = 0;
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
          const unsigned row = (unsigned)e4[rr].x >> 16;
          const bool ok = row < 16u;
          const unsigned em = __ballot_sync(0xffffffffu, ok);
          const int pos = __popc(em & ((1u << lane) - 1u));
          if (ok) lst[nesc + pos] = make_int2((int)(((16 * rr + (int)row) << 16) | (e4[rr].x & 0xFFFF)), e4[rr].y);
          nesc += __popc(em);
        }
        __syncwarp();
        constexpr int HS = 32 / MT;
        const int h = lane / MT;
        const int tl = lane % MT;
        const int tk = min(tl, m - 1);
        float* corh_n = cor + h * MT * RS;
        float* corh_p = cor + (32 + h * MT) * RS;
        for (int e0 = 0; e0 < nesc; e0 += 16 * HS) {
          float xv[16];
          int2 d[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int e = e0 + h + HS * i;
            d[i] = (e < nesc) ? lst[e] : make_int2(0, 0);
          }
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int e = e0 + h + HS * i;
            xv[i] = (e < nesc) ? __bfloat162float(__ldg(xh + (size_t)tk * K + (d[i].x & 0xFFFF))) : 0.f;
          }
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int e = e0 + h + HS * i;
            if (e < nesc) {
              const int idx = tl * RS + (d[i].x >> 16);
              corh_n[idx] += -vdec * xv[i];
              corh_p[idx] += __int_as_float(d[i].y) * xv[i];
            }
          }
        }
        __syncthreads();
        return;
      }
    }
  }

  // ------------------------------------------------------------------------------------------- streaming warps
  const int g = lane >> 2, t = lane & 3;
  const int r = w % R, gk = w / R;
  const int rt = rb * R + r;
  const int c0 = gk * SPW;
  int2 en = make_int2((int)0xFFFF0000, 0);
  if constexpr (EM == 1) {   // entry l of this row tile: issued first, consumed in the last ring block
    const int2* a = pt + (size_t)rt * 32 + lane;
    asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(en.x), "=r"(en.y) : "l"(a));
  }
  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
  const uint4* xp[NT];
#pragma unroll
  for (int q = 0; q < NT; ++q) {
    const int tok = min(8 * q + g, m - 1);
    xp[q] = reinterpret_cast<const uint4*>(xh + (size_t)tok * K) + (size_t)c0 * 8 + 2 * t;
  }
  uint4 buf[U][NP];
  uint4 xb[U][NT][2];
#pragma unroll
  for (int u = 0; u < U; ++u) {
#pragma unroll
    for (int q = 0; q < NP; ++q) buf[u][q] = ldw(p + (size_t)u * (NP * 32) + q * 32);
#pragma unroll
    for (int q = 0; q < NT; ++q) {
      xb[u][q][0] = __ldg(xp[q] + u * 8);
      xb[u][q][1] = __ldg(xp[q] + u * 8 + 1);
    }
  }
  float acc[NT][4];
#pragma unroll
  for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;

  auto step = [&](auto uc, int s) {
    constexpr int u = decltype(uc)::value;
    if constexpr (EM == 3) asm volatile("bar.sync %0, %1;" :: "r"(1 + gk), "r"(R * 32) : "memory");
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t la = j < 2 ? (j == 0 ? buf[u][0].x : buf[u][0].z) : (j == 2 ? buf[u][1].x : buf[u][1].z);
      const uint32_t lb = j < 2 ? (j == 0 ? buf[u][0].y : buf[u][0].w) : (j == 2 ? buf[u][1].y : buf[u][1].w);
      const uint32_t xx = j == 0 ? buf[u][2].x : j == 1 ? buf[u][2].y : j == 2 ? buf[u][2].z : buf[u][2].w;
      uint32_t a0, a1, a2, a3;
      g12_dec(la, lb, xx, km, kc, a0, a1, a2, a3);
#pragma unroll
      for (int q = 0; q < NT; ++q) {
        const uint4 xv = xb[u][q][j >> 1];
        mma16816(acc[q], a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
      }
    }
    if (s + U < SPW) {
#pragma unroll
      for (int q = 0; q < NP; ++q) buf[u][q] = ldw(p + (size_t)(s + U) * (NP * 32) + q * 32);
#pragma unroll
      for (int q = 0; q < NT; ++q) {
        xb[u][q][0] = __ldg(xp[q] + (s + U) * 8);
        xb[u][q][1] = __ldg(xp[q] + (s + U) * 8 + 1);
      }
    }
  };
  auto block = [&](int s0) {
    step(std::integral_constant<int, 0>{}, s0);
    if constexpr (U > 1) step(std::integral_constant<int, 1>{}, s0 + 1);
    if constexpr (U > 2) step(std::integral_constant<int, 2>{}, s0 + 2);
    if constexpr (U > 3) step(std::integral_constant<int, 3>{}, s0 + 3);
  };
  static_assert(U >= 1 && U <= 4, "gxt: U");

#pragma unroll 1
  for (int s0 = 0; s0 < SPW - U; s0 += U) block(s0);

  // EM 1: gather the x values of this warp's escapes (up to 16) now, consume after the last block
  const int h = lane >> 4, tk = lane & 15;
  float xg[8];
  int erw[8];
  float ewt[8];
  int nesc = 0;
  unsigned emask = 0u;
  if constexpr (EM == 1) {
    const unsigned erow = (unsigned)en.x >> 16;
    const int ek = en.x & 0xFFFF;
    const bool mine = erow < 16u && ek >= c0 * 64 && ek < (c0 + SPW) * 64;
    emask = __ballot_sync(0xffffffffu, mine);
    nesc = __popc(emask);
    const int tkc = min(tk, m - 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned pos = __fns(emask, 0, h * 8 + i + 1);
      const int src = pos < 32u ? (int)pos : 0;
      const int ke = __shfl_sync(0xffffffffu, ek, src);           // shuffles unconditional (all lanes take part)
      const int rsh = __shfl_sync(0xffffffffu, (int)erow, src);
      ewt[i] = __shfl_sync(0xffffffffu, __int_as_float(en.y), src);
      erw[i] = pos < 32u ? rsh : -1;
      xg[i] = pos < 32u ? __bfloat162float(__ldg(xh + (size_t)tkc * K + ke)) : 0.f;
    }
  }
  block(SPW - U);

  // fragments -> fold slice
  float* rw = red + gk * MT * RS + 16 * r;
#pragma unroll
  for (int q = 0; q < NT; ++q) {
    const int t0 = 8 * q + 2 * t;
    rw[t0 * RS + g] = acc[q][0];
    rw[(t0 + 1) * RS + g] = acc[q][1];
    rw[t0 * RS + g + 8] = acc[q][2];
    rw[(t0 + 1) * RS + g + 8] = acc[q][3];
  }
  if constexpr (EM == 1) {
    __syncwarp();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (h == hh) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (erw[i] >= 0) {
            if constexpr (!HAS_SUB) rw[tk * RS + erw[i]] += (ewt[i] - vdec) * xg[i];
            else rw[tk * RS + erw[i]] = __fadd_rn(__fadd_rn(rw[tk * RS + erw[i]], -vdec * xg[i]), ewt[i] * xg[i]);
          }
      }
      __syncwarp();
    }
    if (nesc > 16) {   // slow path (never seen on 5 weight seeds): escapes 17.. one by one, lane = token
      const unsigned erow = (unsigned)en.x >> 16;
      const int ek = en.x & 0xFFFF;
      for (int jj = 16; jj < nesc; ++jj) {
        const int src = (int)__fns(emask, 0, jj + 1);
        const int ke = __shfl_sync(0xffffffffu, ek, src);
        const int re = __shfl_sync(0xffffffffu, (int)erow, src);
        const float we = __shfl_sync(0xffffffffu, __int_as_float(en.y), src);
        if (lane < MT) {
          if constexpr (!HAS_SUB) rw[lane * RS + re] += (we - vdec) * __bfloat162float(__ldg(xh + (size_t)min(lane, m - 1) * K + ke));
          else {
            const float xv_ = __bfloat162float(__ldg(xh + (size_t)min(lane, m - 1) * K + ke));
            rw[lane * RS + re] = __fadd_rn(__fadd_rn(rw[lane * RS + re], -vdec * xv_), we * xv_);
          }
        }
        __syncwarp();
      }
    }
  }
  __syncthreads();
  const int i4 = threadIdx.x;   // one float4 (4 consecutive rows of one token) per thread
  if (i4 < MT * ROWS / 4) {
    const int tok = i4 / (ROWS / 4);
    const int row4 = (i4 % (ROWS / 4)) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < G; ++q) {
      const float4 a = *reinterpret_cast<const float4*>(red + q * MT * RS + tok * RS + row4);
      v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
    }
    if constexpr (!HAS_SUB) {
      if constexpr (EM >= 2) {
#pragma unroll
        for (int hh = 0; hh < 32 / MT; ++hh) {
          const float4 a = *reinterpret_cast<const float4*>(cor + hh * MT * RS + tok * RS + row4);
          v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
        }
      }
    } else {
      if constexpr (EM >= 2) {
#pragma unroll
        for (int hh = 0; hh < 32 / MT; ++hh) {
          const float4 an = *reinterpret_cast<const float4*>(cor + hh * MT * RS + tok * RS + row4);
          v.x = __fadd_rn(v.x, an.x); v.y = __fadd_rn(v.y, an.y);
          v.z = __fadd_rn(v.z, an.z); v.w = __fadd_rn(v.w, an.w);
        }
#pragma unroll
        for (int hh = 0; hh < 32 / MT; ++hh) {
          const float4 ap = *reinterpret_cast<const float4*>(cor + (32 + hh * MT) * RS + tok * RS + row4);
          v.x = __fadd_rn(v.x, ap.x); v.y = __fadd_rn(v.y, ap.y);
          v.z = __fadd_rn(v.z, ap.z); v.w = __fadd_rn(v.w, ap.w);
        }
      }
    }
    if (tok < m) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x * oscale, v.y * oscale);
      __nv_bfloat162 hi = __floats2bfloat162_rn(v.z * oscale, v.w * oscale);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(y + (size_t)tok * n + (size_t)rb * ROWS + row4) = pk;
    }
  }
}

}  // namespace gxt

void gxt_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m,
                int64_t n, int64_t k, int64_t R, int64_t G, int64_t SPW, int64_t U, int64_t MT, int64_t EM, int64_t has_sub) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int nc = (int)(k / 64);
  TORCH_CHECK(nc == G * SPW, "gxt: nc != G*SPW");
  TORCH_CHECK(n % (16 * R) == 0 && m >= 1 && m <= MT, "gxt: shape");
#define GXT_DISPATCH(R_, G_, SPW_, U_, MT_, EM_)                                                                   \
  if (R == R_ && G == G_ && SPW == SPW_ && U == U_ && MT == MT_ && EM == EM_) {                                   \
    if (!has_sub) {                                                                                               \
      auto kfn = gxt::gxt_k<R_, G_, SPW_, U_, MT_, EM_, false>;                                                    \
      constexpr int smem = gxt::smem_bytes<R_, G_, MT_, EM_, false>();                                             \
      static bool set_f = false;                                                                                   \
      if (!set_f) {                                                                                               \
        TORCH_CHECK(cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "gxt smem"); \
        set_f = true;                                                                                              \
      }                                                                                                           \
      kfn<<<(unsigned)(n / (R_ * 16)), gxt::nthreads<R_, G_, EM_>(), smem, st>>>(                                  \
          (const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)y.data_ptr(),           \
          (const int2*)pt.data_ptr(), (float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u);   \
    } else {                                                                                                     \
      auto kfn = gxt::gxt_k<R_, G_, SPW_, U_, MT_, EM_, true>;                                                     \
      constexpr int smem = gxt::smem_bytes<R_, G_, MT_, EM_, true>();                                              \
      static bool set_t = false;                                                                                   \
      if (!set_t) {                                                                                               \
        TORCH_CHECK(cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "gxt smem"); \
        set_t = true;                                                                                              \
      }                                                                                                           \
      kfn<<<(unsigned)(n / (R_ * 16)), gxt::nthreads<R_, G_, EM_>(), smem, st>>>(                                  \
          (const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)y.data_ptr(),           \
          (const int2*)pt.data_ptr(), (float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u);   \
    }                                                                                                             \
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "gxt launch");                                                  \
    return;                                                                                                        \
  }
  GXT_DISPATCH(2, 8, 16, 2, 8, 2)
  GXT_DISPATCH(2, 8, 16, 2, 16, 2)
  GXT_DISPATCH(4, 4, 4, 2, 8, 2)
  GXT_DISPATCH(4, 4, 4, 2, 16, 2)
  GXT_DISPATCH(4, 4, 16, 2, 16, 2)
#undef GXT_DISPATCH
  TORCH_CHECK(false, "gxt: no instantiation");
}
'''
_GX_CPP = ("void gxt_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, "
           "int64_t m, int64_t n, int64_t k, int64_t R, int64_t G, int64_t SPW, int64_t U, int64_t MT, int64_t EM, int64_t has_sub);")
_gx_ext = _LvExt(name="okc_gx_w13_w14p", cpp_sources=[_GX_CPP], cuda_sources=[_GX_SRC], functions=["gxt_launch"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
_GX_CFG = {'pooler': [(2, 8, (2, 8, 16, 2, 8, 2)), (9, 16, (2, 8, 16, 2, 16, 2))], 'unpooler': [(9, 16, (4, 4, 16, 2, 16, 2))], 'o': [(1, 8, (4, 4, 4, 2, 8, 2)), (9, 16, (4, 4, 4, 2, 16, 2))]}
_GX_VDEC = 2.0 ** -15   # g12 code 0 decodes to 2^-15 (scaled domain)
# [proj-def] o MT 8 route extended to m 1 (pb/pd_mk_c.py)


def prepare(weights):
    return _gx_prev.prepare(weights)


def kernel_fn(data, state):
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    c = None
    for (lo, hi, cc) in _GX_CFG.get(layer, ()):
        if lo <= m <= hi:
            c = cc
    if c is not None:
        pk = state.get("g12_" + layer)
        x = data["x"]
        if (pk is not None and pk["K"] == k and n <= pk["N"] and n % (16 * c[0]) == 0 and k // 64 == c[1] * c[2]
                and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[0] == m and x.shape[1] == k
                and x.is_contiguous() and x.data_ptr() % 16 == 0):
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _gx_ext.gxt_launch(pk["packed"], x, out, pk["pt"], _GX_VDEC, 2.0 ** -pk["ks"], m, n, k, *c, 1 if pk.get("has_sub", False) else 0)
            return out
    return _gx_prev.kernel_fn(data, state)


# ===================================================================================================
# [proj-next] gxc layer (pn_mk_gxc.py; LOG "[proj-next]"): routes {'o': [(17, 32, (4, 4, 3, 32, 26))]} (layer -> (m_lo, m_hi, (G, SPW, D, MT, EM)))
# CTA = one 64-row group (4 row tiles = one warpgroup per k-group) x G k-groups over the whole K, 128 CTAs; the g12 planes
# (natural k order, packed and torch.equal-gated in prepare) and x reach smem through one per-lane cp.async group per
# step, D steps deep, issued right after the step's wgmma.m64n32k16 (RS: decoded A in registers, x as the SW128 B
# operand); exact escape fixes (w - 2^-15) x from the smem x slots by the streaming warps (base patch lists); in-CTA
# fold over the k-groups; the exact 2^-ks rescale is undone at the bf16 store.
import types as _gc_types

_gc_prev = _gc_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)
_GC_SRC = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
// [proj-next] gxw: m 17..32 probe (not a submission) — gxt structure with RS-wgmma instead of mma.sync.
// CTA = R = 4 row tiles (one 64-row warpgroup per k-group) x G k-groups over the whole K, 128 CTAs (unpooler / o).
// W: g12 planes in NATURAL k order (bank codec, natural=True), LDG into a per-warp register ring (U steps), decoded
// into the warp's 16-row slice of the m64 A operand (4 k16 blocks x 4 regs), double-buffered A banks.
// x: each warp of the group cp.async's its 8 tokens (2 x 16 B per lane) of the step's [MT][64] slot in the same
// program position as its W loads (U steps ahead), NS = U + 2 slots (128B-swizzled, wgmma K-major SW128 layout);
// at the step: cp.async.wait_group + fence.proxy.async + one named barrier per k-group, then 4 x wgmma.m64n32k16 RS.
// Rows >= m of every slot are zeroed once at entry and never copied (clamped duplicate rows serialize on one line).
// EM 0: no escape fix (probe: wrong on escape columns, ~1e-3 rel). EM 2: + 4 helper warps (one per SMSP): warp 4G builds
// the CTA's escape corrections (w - 2^-15) x[tok][k] from the bank's g12 patch list (lane = token, 16 escapes per round)
// into its own buffer, warps 4G+1..4G+3 exit at entry. Fold over the G k-groups (+ corrections) as gxt; bf16 store.
// EM 6: streaming warps take escape x from the smem slots. EM 8 / 9: bottleneck probes (no x traffic / no W after prologue).
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

namespace gxw {
#define GXW __device__ __forceinline__

GXW uint4 ldw(const uint4* p) {   // volatile: stays in program order with the wgmma / cp.async asm (ring position)
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
GXW uint32_t andor(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
GXW void g12_dec(uint32_t la, uint32_t lb, uint32_t x, uint32_t km, uint32_t kc, uint32_t* a) {
  const uint32_t ha = andor(x, km, kc);
  const uint32_t hb = andor(__funnelshift_l(x, x, 4), km, kc);
  a[0] = __byte_perm(la, ha, 0x5140);
  a[1] = __byte_perm(la, ha, 0x7362);
  a[2] = __byte_perm(lb, hb, 0x5140);
  a[3] = __byte_perm(lb, hb, 0x7362);
}
GXW void fence_u(uint32_t& x) { asm volatile("" : "+r"(x)); }
GXW void fence_f(float& x) { asm volatile("" : "+f"(x)); }
GXW void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
GXW void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> GXW void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
GXW uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
GXW void wgmma_rs_n32(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
GXW uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

template <int G, int MT, int U>
constexpr int smem_bytes() {   // 1 KB align + x slots [G][U+2][MT*128] + fold [G][MT][68] + corrections [MT][68] + list [128] int2
  return 1024 + G * (U + 2) * MT * 128 + G * MT * (64 + 4) * 4 + MT * (64 + 4) * 4 + 4 * 32 * 8;
}
template <int G, int EM>
constexpr int nthreads() { return 4 * G * 32 + ((EM >= 2 && EM <= 5) ? 128 : 0); }   // EM 4 / 5: diagnostics of EM 2

template <int G, int SPW, int U, int MT, int EM>
__global__ void __launch_bounds__(nthreads<G, EM>(), 1)
gxw_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y, float oscale,
      const int2* __restrict__ pt, float vdec, int nc, int m, int n, uint32_t km, uint32_t kc) {
  constexpr int R = 4, NP = 3, NS = U + 2;
  constexpr int ROWS = 64, RS = ROWS + 4;
  constexpr int SLOTB = MT * 128;
  static_assert(MT == 32, "gxw: MT 32 (m64n32 wgmma)");
  static_assert(SPW % U == 0 && SPW > U, "gxw: SPW");
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const uint32_t base0 = smem_u32(smem_raw);
  const uint32_t xbase = (base0 + 1023u) & ~1023u;
  float* red = reinterpret_cast<float*>(smem_raw + (xbase - base0) + G * NS * SLOTB);   // [G][MT][RS]
  float* cor = red + G * MT * RS;                                                          // [MT][RS] (EM 2)
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if constexpr (EM >= 2 && EM <= 5) {
    if (w > 4 * G || (EM == 4 && w == 4 * G)) return;   // EM 4: 640-thread launch, every helper exits
  }
  if constexpr (EM == 2 || EM == 5) {
    if (w == 4 * G) {   // escape helper: the CTA's 4 row tiles' patch entries (<= 32 each), all of K
      for (int i = lane; i < MT * RS; i += 32) cor[i] = 0.f;
      const int Kh = nc * 64;
      int2 e4[4];
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int2* a = pt + (size_t)(blockIdx.x * 4 + rr) * 32 + lane;
        asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(e4[rr].x), "=r"(e4[rr].y) : "l"(a));
      }
      int2* lst = reinterpret_cast<int2*>(cor + MT * RS);
      int nesc = 0;
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const unsigned row = (unsigned)e4[rr].x >> 16;
        const bool ok = row < 16u;
        const unsigned em = __ballot_sync(0xffffffffu, ok);
        const int pos = __popc(em & ((1u << lane) - 1u));
        if (ok) lst[nesc + pos] = make_int2((int)(((16 * rr + (int)row) << 16) | (e4[rr].x & 0xFFFF)), e4[rr].y);
        nesc += __popc(em);
      }
      __syncwarp();
      const int tk = min(lane, m - 1);   // lane = token (MT 32)
      for (int e0 = 0; e0 < nesc; e0 += 16) {
        float xv[16];
        int2 d[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) d[i] = (e0 + i < nesc) ? lst[e0 + i] : make_int2(0, 0);
#pragma unroll
        for (int i = 0; i < 16; ++i)
          xv[i] = (EM == 2 && e0 + i < nesc) ? __bfloat162float(__ldg(xh + (size_t)tk * Kh + (d[i].x & 0xFFFF))) : 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i)
          if (e0 + i < nesc) cor[lane * RS + (d[i].x >> 16)] += (__int_as_float(d[i].y) - vdec) * xv[i];
      }
      __syncthreads();
      return;
    }
  }
  const int g = lane >> 2, t = lane & 3;
  const int r = w & 3, gk = w >> 2;   // warp r of warpgroup gk: rows 16 r .. 16 r + 15 of the CTA's 64
  const int rb = blockIdx.x;
  const int rt = rb * R + r;
  const int c0 = gk * SPW;
  const int K = nc * 64;
  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
  const uint32_t xg = xbase + (uint32_t)(gk * NS * SLOTB);
  // this lane's two 16-B pieces of the step's slot: token row 8 r + (lane >> 2), units 2 (lane & 3) + {0, 1}
  const int xrow = 8 * r + (lane >> 2);
  const __nv_bfloat16* xsrc = xh + (size_t)min(xrow, m - 1) * K + (size_t)c0 * 64 + 16 * (lane & 3);
  const uint32_t xd0 = (uint32_t)(xrow * 128 + (((2 * (lane & 3)) ^ (xrow & 7)) << 4));
  const uint32_t xd1 = (uint32_t)(xrow * 128 + (((2 * (lane & 3) + 1) ^ (xrow & 7)) << 4));
  const bool xlive = xrow < m;
  if (!xlive) {   // rows >= m: zero once in every slot, never copied
#pragma unroll
    for (int sl_ = 0; sl_ < NS; ++sl_) {
      const uint32_t sb = xg + (uint32_t)(sl_ * SLOTB);
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(sb + xd0), "r"(0u) : "memory");
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(sb + xd1), "r"(0u) : "memory");
    }
  }
  // probes: EM 8 no x traffic; 12 = 8 without fence.proxy.async; 13 = 12 without the k-group barrier; 14 = 13 without
  // the wgmma (decoded A xor-folded into acc[0]); 15 = EM 0 without fence.proxy.async (x race, timing only)
  constexpr bool NOX = (EM == 8 || EM == 12 || EM == 13 || EM == 14);
  constexpr bool NOFENCE = (EM == 12 || EM == 13 || EM == 14 || EM == 15);
  constexpr bool NOBAR = (EM == 13 || EM == 14);
  constexpr bool NOMMA = (EM == 14);
  auto issue_x = [&](int s) {
    if (!NOX && xlive) {
      const uint32_t sl = xg + (uint32_t)((s % NS) * SLOTB);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sl + xd0), "l"(xsrc + (size_t)s * 64) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sl + xd1), "l"(xsrc + (size_t)s * 64 + 8) : "memory");
    }
  };

  uint4 buf[U][NP];
#pragma unroll
  for (int u = 0; u < U; ++u) {
#pragma unroll
    for (int q = 0; q < NP; ++q) buf[u][q] = ldw(p + (size_t)u * (NP * 32) + q * 32);
    issue_x(u);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  uint32_t bA[16], bB[16];
  // EM 6: escapes of this warp (its 16-row tile, its k-group's k range) from the smem x slots. Entry l of the tile is
  // loaded now and first used at step 1 (no step-0 dependency on the cold load); step 1 also catches up step 0 (slots
  // of steps 0 and 1 are still valid there: step s's slot is rewritten by the cp.async issued at step s + 2).
  float* rw = red + gk * MT * RS + 16 * r;   // this warp's fold slice; EM 6 accumulates corrections into it
  int2 en = make_int2((int)0xFFFF0000, 0);
  unsigned emask_steps = 0u;
  int estep = -1;
  if constexpr (EM == 6 || EM == 7) {
    const int2* a = pt + (size_t)rt * 32 + lane;
    asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(en.x), "=r"(en.y) : "l"(a));
#pragma unroll
    for (int i = lane; i < MT * 4; i += 32)
      *reinterpret_cast<float4*>(rw + (i >> 2) * RS + 4 * (i & 3)) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  // EM 7: lane-private: the lane holding entry l fixes it for every token from the slot (no warp-sync intrinsics)
  auto fix_lane = [&](int se) {
    const uint32_t sl = xg + (uint32_t)((se % NS) * SLOTB);
    const int ke = en.x & 63;
    const int re = (int)((unsigned)en.x >> 16);
    const float dw = __int_as_float(en.y) - vdec;
#pragma unroll 4
    for (int tok = 0; tok < MT; ++tok) {
      const uint32_t ad = sl + tok * 128 + ((((ke >> 3)) ^ (tok & 7)) << 4) + (ke & 7) * 2;
      unsigned short hv;
      asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hv) : "r"(ad));
      atomicAdd(rw + tok * RS + re, dw * __uint_as_float(((uint32_t)hv) << 16));
    }
  };
  auto fix_step = [&](int se) {   // add (w - vdec) x[tok][k] for this warp's escapes of step se (lane = token)
    unsigned em = __ballot_sync(0xffffffffu, estep == se);
    const uint32_t sl = xg + (uint32_t)((se % NS) * SLOTB);
    while (em) {
      const int e = __ffs(em) - 1;
      em &= em - 1;
      const int ke = __shfl_sync(0xffffffffu, en.x & 0xFFFF, e) & 63;
      const int re = __shfl_sync(0xffffffffu, (int)((unsigned)en.x >> 16), e);
      const float we = __shfl_sync(0xffffffffu, __int_as_float(en.y), e);
      const int tok = lane;   // MT 32
      const uint32_t ad = sl + tok * 128 + ((((ke >> 3)) ^ (tok & 7)) << 4) + (ke & 7) * 2;
      unsigned short hv;
      asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hv) : "r"(ad));
      rw[tok * RS + re] += (we - vdec) * __uint_as_float(((uint32_t)hv) << 16);
      __syncwarp();
    }
  };

  auto step = [&](auto uc, auto bc, int s, auto lc) {
    constexpr int u = decltype(uc)::value;
    constexpr int bk = decltype(bc)::value;
    constexpr bool LD = decltype(lc)::value;   // main loop: refill slot u with step s + U; peeled last block: no loads
    uint32_t* A = bk ? bB : bA;
    g12_dec(buf[u][0].x, buf[u][0].y, buf[u][2].x, km, kc, A + 0);
    g12_dec(buf[u][0].z, buf[u][0].w, buf[u][2].y, km, kc, A + 4);
    g12_dec(buf[u][1].x, buf[u][1].y, buf[u][2].z, km, kc, A + 8);
    g12_dec(buf[u][1].z, buf[u][1].w, buf[u][2].w, km, kc, A + 12);
#pragma unroll
    for (int i = 0; i < 16; ++i) fence_u(A[i]);
    if constexpr (LD) {
      if constexpr (EM != 9) {   // EM 9 (probe): W only in the prologue (decodes stale planes), x as EM 0
#pragma unroll
        for (int q = 0; q < NP; ++q) buf[u][q] = ldw(p + (size_t)(s + U) * (NP * 32) + q * 32);
      }
      issue_x(s + U);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group %0;" :: "n"(U) : "memory");   // this lane's pieces of step s have landed
    if constexpr (!NOFENCE) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if constexpr (!NOBAR) asm volatile("bar.sync %0, %1;" :: "r"(1 + gk), "r"(128) : "memory");
    const uint32_t sl = xg + (uint32_t)((s % NS) * SLOTB);
    if constexpr (EM == 7) {
      if (s == 1) {
        const unsigned erow = (unsigned)en.x >> 16;
        const int ek = en.x & 0xFFFF;
        estep = (erow < 16u && ek >= c0 * 64 && ek < (c0 + SPW) * 64) ? (ek >> 6) - c0 : -1;
        if (estep == 0) fix_lane(0);
      }
      if (s >= 1 && estep == s) fix_lane(s);
    }
    if constexpr (EM == 6) {
      if (s == 1) {
        const unsigned erow = (unsigned)en.x >> 16;
        const int ek = en.x & 0xFFFF;
        estep = (erow < 16u && ek >= c0 * 64 && ek < (c0 + SPW) * 64) ? (ek >> 6) - c0 : -1;
        emask_steps = __reduce_or_sync(0xffffffffu, estep >= 0 ? (1u << estep) : 0u);
        if (emask_steps & 1u) fix_step(0);
      }
      if (s >= 1 && ((emask_steps >> s) & 1u)) fix_step(s);
    }
    if constexpr (NOMMA) {
      uint32_t h = 0;
#pragma unroll
      for (int i = 0; i < 16; ++i) h ^= A[i];
      acc[0] += __uint_as_float(h & 0x007FFFFFu);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) fence_f(acc[i]);
      wg_fence();
#pragma unroll
      for (int q = 0; q < 4; ++q) wgmma_rs_n32(acc, A + 4 * q, desc_sw128(sl + q * 32), (s > 0 || q > 0) ? 1 : 0);
      wg_commit();
      wg_wait<1>();   // the previous step's wgmmas (other A bank, slot s-1) are done
#pragma unroll
      for (int i = 0; i < 16; ++i) fence_f(acc[i]);
    }
  };
  static_assert(U == 2 || U == 4, "gxw: U 2 / 4 (A banks alternate by step parity)");
  auto block = [&](int s0, auto lc) {
    step(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, s0, lc);
    step(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, s0 + 1, lc);
    if constexpr (U == 4) {
      step(std::integral_constant<int, 2 % U>{}, std::integral_constant<int, 0>{}, s0 + 2, lc);
      step(std::integral_constant<int, 3 % U>{}, std::integral_constant<int, 1>{}, s0 + 3, lc);
    }
  };
#pragma unroll 1
  for (int s0 = 0; s0 < SPW - U; s0 += U) block(s0, std::true_type{});
  block(SPW - U, std::false_type{});
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 16; ++i) fence_f(acc[i]);
  // wgmma m64n32 D layout per warp = mma.sync C layout per n8 tile q: acc[4q + c]
  if constexpr (EM == 6 || EM == 7) __syncwarp();
#pragma unroll
  for (int q = 0; q < MT / 8; ++q) {
    const int t0 = 8 * q + 2 * t;
    if constexpr (EM == 6 || EM == 7) {
      rw[t0 * RS + g] += acc[4 * q + 0];
      rw[(t0 + 1) * RS + g] += acc[4 * q + 1];
      rw[t0 * RS + g + 8] += acc[4 * q + 2];
      rw[(t0 + 1) * RS + g + 8] += acc[4 * q + 3];
    } else {
      rw[t0 * RS + g] = acc[4 * q + 0];
      rw[(t0 + 1) * RS + g] = acc[4 * q + 1];
      rw[t0 * RS + g + 8] = acc[4 * q + 2];
      rw[(t0 + 1) * RS + g + 8] = acc[4 * q + 3];
    }
  }
  __syncthreads();
  const int i4 = threadIdx.x;
  if (i4 < MT * ROWS / 4) {
    const int tok = i4 / (ROWS / 4);
    const int row4 = (i4 % (ROWS / 4)) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < G; ++q) {
      const float4 a = *reinterpret_cast<const float4*>(red + q * MT * RS + tok * RS + row4);
      v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
    }
    if constexpr (EM == 2 || EM == 5) {
      const float4 a = *reinterpret_cast<const float4*>(cor + tok * RS + row4);
      v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
    }
    if (tok < m) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x * oscale, v.y * oscale);
      __nv_bfloat162 hi = __floats2bfloat162_rn(v.z * oscale, v.w * oscale);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(y + (size_t)tok * n + (size_t)rb * ROWS + row4) = pk;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// gxb: gxw with the W planes delivered by per-warp 1-D bulk copies (cp.async.bulk + mbarrier complete_tx) into a D-deep
// smem ring (W bytes in flight per SM = 16 warps x D x 1.5 KB, no register cost), LDS.128 x 3 per lane per step.
// x as gxw (cp.async per lane, depth 2, own commit-group FIFO). The slot of step s - 1 is refilled at step s (its data
// went through decode into the previous step's wgmma A operand). Fold aliased onto the W ring after the loop.
// EM 10: no escape fix (bound). EM 11: + L2 evict_first policy on W. EM 18: EM 10 without x traffic (probe).
GXW void mbar_init(uint32_t a, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt) : "memory"); }
GXW void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
GXW void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mb) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mb) : "memory");
}
GXW void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t mb, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mb), "l"(pol) : "memory");
}
GXW void mbar_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\n"
               "bra LAB_WAIT;\nDONE:\n}\n" :: "r"(a), "r"(ph) : "memory");
}
GXW uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a) : "memory");
  return r;
}

template <int G, int MT, int D>
constexpr int smem_bytes_b() {   // 1 KB align + x slots [G][4][MT*128] + W ring [4G][D][1536] + mbarriers [4G][D]
  return 1024 + G * 4 * MT * 128 + 4 * G * D * 1536 + 4 * G * D * 8;
}

template <int G, int SPW, int D, int MT, int EM>
__global__ void __launch_bounds__(4 * G * 32, 1)
gxb_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y, float oscale,
      const int2* __restrict__ pt, float vdec, int nc, int m, int n, uint32_t km, uint32_t kc) {
  constexpr int NSX = 4, XU = 2;
  constexpr int ROWS = 64, RS = ROWS + 4;
  constexpr int SLOTB = MT * 128, WSB = 1536;
  static_assert(MT == 32, "gxb: MT 32 (m64n32 wgmma)");
  static_assert(SPW % 2 == 0 && SPW >= D && D >= 2, "gxb: SPW / D");
  static_assert(4 * G * D * WSB >= G * MT * RS * 4, "gxb: fold alias");
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const uint32_t base0 = smem_u32(smem_raw);
  const uint32_t xbase = (base0 + 1023u) & ~1023u;
  const uint32_t wbase = xbase + (uint32_t)(G * NSX * SLOTB);
  const uint32_t mbase = wbase + (uint32_t)(4 * G * D * WSB);
  float* red = reinterpret_cast<float*>(smem_raw + (wbase - base0));   // [G][MT][RS], after the loop
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int r = w & 3, gk = w >> 2;
  const int rb = blockIdx.x;
  const int rt = rb * 4 + r;
  const int c0 = gk * SPW;
  const int K = nc * 64;
  const uint4* wsrc = wp + ((size_t)rt * nc + c0) * 96;
  const uint32_t wsl = wbase + (uint32_t)(w * D * WSB);
  const uint32_t mbw = mbase + (uint32_t)(w * D * 8);
  uint64_t pol = 0;
  if constexpr (EM == 11) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  auto wfetch = [&](int slot, int sstep) {
    mbar_expect(mbw + 8 * slot, WSB);
    if constexpr (EM == 11) bulk_g2s_h(wsl + slot * WSB, wsrc + (size_t)sstep * 96, WSB, mbw + 8 * slot, pol);
    else bulk_g2s(wsl + slot * WSB, wsrc + (size_t)sstep * 96, WSB, mbw + 8 * slot);
  };
  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < D; ++j) mbar_init(mbw + 8 * j, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
    for (int j = 0; j < D; ++j) wfetch(j, j);
  }
  __syncwarp();
  const uint32_t xg = xbase + (uint32_t)(gk * NSX * SLOTB);
  const int xrow = 8 * r + (lane >> 2);
  const __nv_bfloat16* xsrc = xh + (size_t)min(xrow, m - 1) * K + (size_t)c0 * 64 + 16 * (lane & 3);
  const uint32_t xd0 = (uint32_t)(xrow * 128 + (((2 * (lane & 3)) ^ (xrow & 7)) << 4));
  const uint32_t xd1 = (uint32_t)(xrow * 128 + (((2 * (lane & 3) + 1) ^ (xrow & 7)) << 4));
  const bool xlive = xrow < m;
  if (!xlive) {
#pragma unroll
    for (int sl_ = 0; sl_ < NSX; ++sl_) {
      const uint32_t sb = xg + (uint32_t)(sl_ * SLOTB);
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(sb + xd0), "r"(0u) : "memory");
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(sb + xd1), "r"(0u) : "memory");
    }
  }
  auto issue_x = [&](int s) {
    if (EM != 18 && xlive) {
      const uint32_t sl = xg + (uint32_t)((s % NSX) * SLOTB);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sl + xd0), "l"(xsrc + (size_t)s * 64) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sl + xd1), "l"(xsrc + (size_t)s * 64 + 8) : "memory");
    }
  };
#pragma unroll
  for (int u = 0; u < XU; ++u) {
    issue_x(u);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  uint32_t bA[16], bB[16];
  int js = 0, ph = 0;   // slot of step s and its mbarrier parity
  auto step = [&](auto bc, int s) {
    constexpr int bk = decltype(bc)::value;
    uint32_t* A = bk ? bB : bA;
    mbar_wait(mbw + 8 * js, (uint32_t)ph);
    const uint32_t ws = wsl + (uint32_t)(js * WSB) + lane * 16;
    const uint4 w0 = lds128(ws), w1 = lds128(ws + 512), w2 = lds128(ws + 1024);
    g12_dec(w0.x, w0.y, w2.x, km, kc, A + 0);
    g12_dec(w0.z, w0.w, w2.y, km, kc, A + 4);
    g12_dec(w1.x, w1.y, w2.z, km, kc, A + 8);
    g12_dec(w1.z, w1.w, w2.w, km, kc, A + 12);
#pragma unroll
    for (int i = 0; i < 16; ++i) fence_u(A[i]);
    if (lane == 0 && s >= 1 && s - 1 + D < SPW) wfetch(js == 0 ? D - 1 : js - 1, s - 1 + D);
    if (++js == D) { js = 0; ph ^= 1; }
    if (s + XU < SPW) issue_x(s + XU);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group %0;" :: "n"(XU) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, %1;" :: "r"(1 + gk), "r"(128) : "memory");
    const uint32_t sl = xg + (uint32_t)((s % NSX) * SLOTB);
#pragma unroll
    for (int i = 0; i < 16; ++i) fence_f(acc[i]);
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; ++q) wgmma_rs_n32(acc, A + 4 * q, desc_sw128(sl + q * 32), (s > 0 || q > 0) ? 1 : 0);
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int i = 0; i < 16; ++i) fence_f(acc[i]);
  };
#pragma unroll 1
  for (int s0 = 0; s0 < SPW; s0 += 2) {
    step(std::integral_constant<int, 0>{}, s0);
    step(std::integral_constant<int, 1>{}, s0 + 1);
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 16; ++i) fence_f(acc[i]);
  __syncthreads();   // every warp is done with the W ring (all issued copies were consumed): the fold may alias it
  float* rw = red + gk * MT * RS + 16 * r;
#pragma unroll
  for (int q = 0; q < MT / 8; ++q) {
    const int t0 = 8 * q + 2 * t;
    rw[t0 * RS + g] = acc[4 * q + 0];
    rw[(t0 + 1) * RS + g] = acc[4 * q + 1];
    rw[t0 * RS + g + 8] = acc[4 * q + 2];
    rw[(t0 + 1) * RS + g + 8] = acc[4 * q + 3];
  }
  __syncthreads();
  const int i4 = threadIdx.x;
  if (i4 < MT * ROWS / 4) {
    const int tok = i4 / (ROWS / 4);
    const int row4 = (i4 % (ROWS / 4)) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < G; ++q) {
      const float4 a = *reinterpret_cast<const float4*>(red + q * MT * RS + tok * RS + row4);
      v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
    }
    if (tok < m) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x * oscale, v.y * oscale);
      __nv_bfloat162 hi = __floats2bfloat162_rn(v.z * oscale, v.w * oscale);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(y + (size_t)tok * n + (size_t)rb * ROWS + row4) = pk;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// gxc: gxw with W through a per-lane cp.async (LDGSTS) smem ring of depth D: one commit group per step carries both
// W(s+D) and x(s+D), issued right AFTER the step's wgmma is issued (so the RS-wgmma's hold on the warp never delays
// the next issue). W slots are lane-private (no barrier); x slots are shared by the k-group's 4 warps (barrier + proxy
// fence as gxw). Measured motivation (logs proj-next_gxw_b11 / ws2): the pure stream of this geometry is 12.93 us,
// decode in the loop is free, but a wgmma before the issue point costs +0.75 us (RS-wgmma blocks the warp).
// EM 20: no escape fix (bound). EM 26: escapes taken from the smem x slots by the streaming warps (EM 6 scheme).
template <int G, int MT, int D>
constexpr int smem_bytes_c() {   // 1 KB align + x slots [G][D+2][MT*128] + W ring [4G][D+1][1536] + fold [G][MT][68]
  return 1024 + G * (D + 2) * MT * 128 + 4 * G * (D + 1) * 1536 + G * MT * (64 + 4) * 4;
}

template <int G, int SPW, int D, int MT, int EM>
__global__ void __launch_bounds__(4 * G * 32, 1)
gxc_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y, float oscale,
      const int2* __restrict__ pt, float vdec, int nc, int m, int n, uint32_t km, uint32_t kc) {
  constexpr int NSX = D + 2, NSW = D + 1;
  constexpr int ROWS = 64, RS = ROWS + 4;
  constexpr int SLOTB = MT * 128, WSB = 1536;
  static_assert(MT == 32, "gxc: MT 32 (m64n32 wgmma)");
  static_assert(SPW % 2 == 0 && SPW > D && D >= 2, "gxc: SPW / D");
  static_assert(EM != 26 || SPW <= NSX, "gxc EM 26: SPW <= NSX so all X slots stay live post-loop");
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const uint32_t base0 = smem_u32(smem_raw);
  const uint32_t xbase = (base0 + 1023u) & ~1023u;
  const uint32_t wbase = xbase + (uint32_t)(G * NSX * SLOTB);
  float* red = reinterpret_cast<float*>(smem_raw + (wbase - base0) + 4 * G * NSW * WSB);   // [G][MT][RS]
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int r = w & 3, gk = w >> 2;
  const int rb = blockIdx.x;
  const int rt = rb * 4 + r;
  const int c0 = gk * SPW;
  const int K = nc * 64;
  const uint4* wsrc = wp + ((size_t)rt * nc + c0) * 96 + lane;
  const uint32_t wsl = wbase + (uint32_t)(w * NSW * WSB) + lane * 16;   // + slot * WSB + plane * 512
  const uint32_t xg = xbase + (uint32_t)(gk * NSX * SLOTB);
  const int xrow = 8 * r + (lane >> 2);
  const __nv_bfloat16* xsrc = xh + (size_t)min(xrow, m - 1) * K + (size_t)c0 * 64 + 16 * (lane & 3);
  const uint32_t xd0 = (uint32_t)(xrow * 128 + (((2 * (lane & 3)) ^ (xrow & 7)) << 4));
  const uint32_t xd1 = (uint32_t)(xrow * 128 + (((2 * (lane & 3) + 1) ^ (xrow & 7)) << 4));
  const bool xlive = xrow < m;
  if (!xlive) {
#pragma unroll
    for (int sl_ = 0; sl_ < NSX; ++sl_) {
      const uint32_t sb = xg + (uint32_t)(sl_ * SLOTB);
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(sb + xd0), "r"(0u) : "memory");
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(sb + xd1), "r"(0u) : "memory");
    }
  }
  auto issue = [&](int s) {   // W(s) + x(s) into their slots, one commit group
    const uint32_t ws = wsl + (uint32_t)((s % NSW) * WSB);
#pragma unroll
    for (int q = 0; q < 3; ++q)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(ws + q * 512), "l"(wsrc + (size_t)s * 96 + q * 32) : "memory");
    if (xlive) {
      const uint32_t sl = xg + (uint32_t)((s % NSX) * SLOTB);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sl + xd0), "l"(xsrc + (size_t)s * 64) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sl + xd1), "l"(xsrc + (size_t)s * 64 + 8) : "memory");
    }
  };
#pragma unroll
  for (int u = 0; u < D; ++u) {
    issue(u);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  uint32_t bA[16], bB[16];
  float* rw = red + gk * MT * RS + 16 * r;
  int2 en = make_int2((int)0xFFFF0000, 0);
  unsigned emask_steps = 0u;
  int estep = -1;
  if constexpr (EM == 26) {
    const int2* a = pt + (size_t)rt * 32 + lane;
    asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(en.x), "=r"(en.y) : "l"(a));
  }
  auto fix_step = [&](int se) {
    unsigned em = __ballot_sync(0xffffffffu, estep == se);
    const uint32_t sl = xg + (uint32_t)((se % NSX) * SLOTB);
    while (em) {
      const int e = __ffs(em) - 1;
      em &= em - 1;
      const int ke = __shfl_sync(0xffffffffu, en.x & 0xFFFF, e) & 63;
      const int re = __shfl_sync(0xffffffffu, (int)((unsigned)en.x >> 16), e);
      const float we = __shfl_sync(0xffffffffu, __int_as_float(en.y), e);
      const int tok = lane;
      const uint32_t ad = sl + tok * 128 + ((((ke >> 3)) ^ (tok & 7)) << 4) + (ke & 7) * 2;
      unsigned short hv;
      asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hv) : "r"(ad));
      const float xv = __uint_as_float(((uint32_t)hv) << 16);
      rw[tok * RS + re] = __fadd_rn(__fadd_rn(rw[tok * RS + re], -vdec * xv), we * xv);
      __syncwarp();
    }
  };
  auto step = [&](auto bc, int s) {
    constexpr int bk = decltype(bc)::value;
    uint32_t* A = bk ? bB : bA;
    asm volatile("cp.async.wait_group %0;" :: "n"(D - 1) : "memory");   // group s (W(s), x(s)) has landed
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, %1;" :: "r"(1 + gk), "r"(128) : "memory");
    const uint32_t ws = wsl + (uint32_t)((s % NSW) * WSB);
    const uint4 w0 = lds128(ws), w1 = lds128(ws + 512), w2 = lds128(ws + 1024);
    g12_dec(w0.x, w0.y, w2.x, km, kc, A + 0);
    g12_dec(w0.z, w0.w, w2.y, km, kc, A + 4);
    g12_dec(w1.x, w1.y, w2.z, km, kc, A + 8);
    g12_dec(w1.z, w1.w, w2.w, km, kc, A + 12);
#pragma unroll
    for (int i = 0; i < 16; ++i) fence_u(A[i]);
    // [w13] EM 26 escape fixes run post-loop after acc -> rw (SPW <= NSX)
    const uint32_t sl = xg + (uint32_t)((s % NSX) * SLOTB);
#pragma unroll
    for (int i = 0; i < 16; ++i) fence_f(acc[i]);
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; ++q) wgmma_rs_n32(acc, A + 4 * q, desc_sw128(sl + q * 32), (s > 0 || q > 0) ? 1 : 0);
    wg_commit();
    if (s + D < SPW) issue(s + D);   // W slot (s-1) was decoded at s-1; x slot (s-2) was read by wgmma(s-2) (done)
    asm volatile("cp.async.commit_group;" ::: "memory");
    wg_wait<1>();
#pragma unroll
    for (int i = 0; i < 16; ++i) fence_f(acc[i]);
  };
#pragma unroll 1
  for (int s0 = 0; s0 < SPW; s0 += 2) {
    step(std::integral_constant<int, 0>{}, s0);
    step(std::integral_constant<int, 1>{}, s0 + 1);
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 16; ++i) fence_f(acc[i]);
#pragma unroll
  for (int q = 0; q < MT / 8; ++q) {
    const int t0 = 8 * q + 2 * t;
    rw[t0 * RS + g] = acc[4 * q + 0];
    rw[(t0 + 1) * RS + g] = acc[4 * q + 1];
    rw[t0 * RS + g + 8] = acc[4 * q + 2];
    rw[(t0 + 1) * RS + g + 8] = acc[4 * q + 3];
  }
  if constexpr (EM == 26) {
    __syncwarp();
    const unsigned erow = (unsigned)en.x >> 16;
    const int ek = en.x & 0xFFFF;
    estep = (erow < 16u && ek >= c0 * 64 && ek < (c0 + SPW) * 64) ? (ek >> 6) - c0 : -1;
    emask_steps = __reduce_or_sync(0xffffffffu, estep >= 0 ? (1u << estep) : 0u);
    while (emask_steps) {
      const int se = __ffs(emask_steps) - 1;
      emask_steps &= emask_steps - 1u;
      fix_step(se);
    }
  }
  __syncthreads();
  const int i4 = threadIdx.x;
  if (i4 < MT * ROWS / 4) {
    const int tok = i4 / (ROWS / 4);
    const int row4 = (i4 % (ROWS / 4)) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < G; ++q) {
      const float4 a = *reinterpret_cast<const float4*>(red + q * MT * RS + tok * RS + row4);
      v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
    }
    if (tok < m) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x * oscale, v.y * oscale);
      __nv_bfloat162 hi = __floats2bfloat162_rn(v.z * oscale, v.w * oscale);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(y + (size_t)tok * n + (size_t)rb * ROWS + row4) = pk;
    }
  }
}

}  // namespace gxw

void gxc_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m,
                int64_t n, int64_t k, int64_t G, int64_t SPW, int64_t D, int64_t MT, int64_t EM) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int nc = (int)(k / 64);
  TORCH_CHECK(nc == G * SPW, "gxc: nc != G*SPW");
  TORCH_CHECK(n % 64 == 0 && m >= 1 && m <= MT, "gxc: shape");
  if (G == 4 && SPW == 4 && D == 3 && MT == 32 && EM == 26) {
    auto kfn = gxw::gxc_k<4, 4, 3, 32, 26>;
    constexpr int smem = gxw::smem_bytes_c<4, 32, 3>();
    static bool set_ = false;
    if (!set_) {
      TORCH_CHECK(cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "gxc smem");
      set_ = true;
    }
    kfn<<<(unsigned)(n / 64), 512, smem, st>>>(
        (const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)y.data_ptr(), (float)oscale,
        (const int2*)pt.data_ptr(), (float)vdec, nc, (int)m, (int)n, 0x87878787u, 0x38383838u);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "gxc launch");
    return;
  }
  TORCH_CHECK(false, "gxc: no instantiation");
}
'''
_GC_CPP = ("void gxc_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, "
           "int64_t m, int64_t n, int64_t k, int64_t G, int64_t SPW, int64_t D, int64_t MT, int64_t EM);")
_gc_ext = _LvExt(name="okc_gc_w13_w14p", cpp_sources=[_GC_CPP], cuda_sources=[_GC_SRC], functions=["gxc_launch"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
_GC_CFG = {'o': [(17, 32, (4, 4, 3, 32, 26))]}
_GC_VDEC = 2.0 ** -15   # g12 code 0 decodes to 2^-15 (scaled domain)


def _gc_pack(w, g12):
    """natural-k g12 planes of w; None unless the decode emulation is bit-exact and ks / escapes match the base pack."""
    N, K = w.shape
    if g12 is None or g12["N"] != N or g12["K"] != K or N % 64 or K % 64:
        return None
    if tuple(g12["pt"].shape) != (N // 16, 32, 2):
        return None
    enc = _g12c.encode(w, natural=True)
    if enc["ks"] != g12["ks"]:
        return None
    ok = torch.equal(_g12c.decode_ref(enc), w)
    if not ok:
        return None
    return {"packed": enc["packed"].contiguous(), "ks": enc["ks"], "N": N, "K": K}


def prepare(weights):
    state = _gc_prev.prepare(weights)
    for name in _GC_CFG:
        pk = _gc_pack(state[name], state.get("g12_" + name))
        if pk is not None:
            state["gxc_" + name] = pk
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    c = None
    for (lo, hi, cc) in _GC_CFG.get(layer, ()):
        if lo <= m <= hi:
            c = cc
    if c is not None:
        pk = state.get("gxc_" + layer)
        g12 = state.get("g12_" + layer)
        x = data["x"]
        if (pk is not None and g12 is not None and pk["K"] == k and n == pk["N"] and n % 64 == 0
                and k // 64 == c[0] * c[1] and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[0] == m
                and x.shape[1] == k and x.is_contiguous() and x.data_ptr() % 16 == 0):
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _gc_ext.gxc_launch(pk["packed"], x, out, g12["pt"], _GC_VDEC, 2.0 ** -pk["ks"], m, n, k, *c)
            return out
    return _gc_prev.kernel_fn(data, state)


# ===================================================================================================
# [layer-verify] lt layer (lv_mk_lt.py; LOG "[layer-verify]" 2026-10-27): qkv_gate / o / pooler / unpooler at m around 256
# by cuBLASLt with pinned configs: out[m, n] bf16 = x @ W^T, fp32 accumulation (cuBLASLt algo 66, split-K 1, no epilogue).
#   What: a config is a fixed (tile, stages, split-K, custom option, cluster shape, operand layout) for one layer. The
#   configs were found by our own exhaustive search of every such combination under the judge's protocol
#   (muse_bf16_proj/lv_lt_search.py: CUDA graph, 256 MB read flush, 300 us gate, paired against the bank route). pooler /
#   unpooler / o multiply by a lossless transposed copy of W (Wt [k][n] bf16, the same values, made once in prepare);
#   qkv_gate uses W as given with row-order descriptors. Each layer is routed over the contiguous m range where its config
#   passed cublasLtMatmulAlgoCheck and was measured faster than the bank route at m 192 / 224 / 240 / 248 / 256 / 264 /
#   288 / 320; every other (layer, m) keeps the previous layer's route.
#   Guards: prepare requires cuBLASLt 130101 (cuBLAS 13.1.1, the judge image's build the configs were searched on) and
#   runs cublasLtMatmulAlgoCheck for every routed (layer, m); on any failure that m keeps the previous route (the bank's
#   kernel, or cuBLAS with its own heuristic).
#   Credit: the search was seeded with the judged configs pinned in NathenFernandes' public muse-bf16-proj v18 entry
#   (MIT License, judge job 66d8b007; read as text). The unpooler config shipped here is identical to that entry's
#   unpooler config; the pooler and qkv_gate configs use the same algorithm configuration as that entry's with a
#   different operand layout; the o config is our own. The search harness and all code in this layer are ours.
import types as _lt_types

_lt_prev = _lt_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)
_LT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <vector>

#define LTC(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, "cublasLt failed: ", #x)

static cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) LTC(cublasLtCreate(&h));
  return h;
}

struct LtDesc { cublasLtMatmulDesc_t op = nullptr; cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr; };

// layout bit 0: row-order descriptors (A = x [m][k], B = W); bit 1: W given transposed (Wt [k][n], no transpose op)
static LtDesc& lt_desc(int m, int n, int k, int layout) {
  static std::map<std::tuple<int, int, int, int>, LtDesc> cache;
  auto key = std::make_tuple(m, n, k, layout);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  LtDesc d;
  LTC(cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const bool row = layout & 1, tw = layout & 2;
  cublasOperation_t ta, tb;
  if (row) {
    ta = CUBLAS_OP_N;
    tb = tw ? CUBLAS_OP_N : CUBLAS_OP_T;
    LTC(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, m, k, k));
    LTC(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, tw ? k : n, tw ? n : k, tw ? n : k));
    LTC(cublasLtMatrixLayoutCreate(&d.d, CUDA_R_16BF, m, n, n));
    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    for (auto l : {d.a, d.b, d.d}) LTC(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o)));
  } else {
    ta = tw ? CUBLAS_OP_N : CUBLAS_OP_T;
    tb = CUBLAS_OP_N;
    LTC(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, tw ? n : k, tw ? k : n, tw ? n : k));
    LTC(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k));
    LTC(cublasLtMatrixLayoutCreate(&d.d, CUDA_R_16BF, n, m, n));
  }
  LTC(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LTC(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  return cache.emplace(key, d).first->second;
}

// cfg = {algo id, tile, split-K, reduction, swizzle, custom option, stages, inner shape, cluster shape}
static bool lt_algo(const std::vector<int64_t>& c, cublasLtMatmulAlgo_t* a) {
  if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             CUDA_R_16BF, (int)c[0], a) != CUBLAS_STATUS_SUCCESS)
    return false;
  for (int i = 1; i < 9; i++) {
    auto at = (cublasLtMatmulAlgoConfigAttributes_t)i;
    cublasStatus_t s;
    if (i >= 7) { uint16_t v = (uint16_t)c[i]; s = cublasLtMatmulAlgoConfigSetAttribute(a, at, &v, sizeof(v)); }
    else { uint32_t v = (uint32_t)c[i]; s = cublasLtMatmulAlgoConfigSetAttribute(a, at, &v, sizeof(v)); }
    if (s != CUBLAS_STATUS_SUCCESS) return false;
  }
  return true;
}

int64_t lt_version() { return (int64_t)cublasLtGetVersion(); }

// workspace bytes the pinned config needs, or -1 when cuBLASLt rejects it for this problem
int64_t lt_check(int64_t m, int64_t n, int64_t k, int64_t layout, std::vector<int64_t> cfg) {
  auto& d = lt_desc((int)m, (int)n, (int)k, (int)layout);
  cublasLtMatmulAlgo_t a;
  if (!lt_algo(cfg, &a)) return -1;
  cublasLtMatmulHeuristicResult_t res = {};
  if (cublasLtMatmulAlgoCheck(lt_handle(), d.op, d.a, d.b, d.d, d.d, &a, &res) != CUBLAS_STATUS_SUCCESS) return -1;
  if (res.state != CUBLAS_STATUS_SUCCESS) return -1;
  return (int64_t)res.workspaceSize;
}

void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t layout, std::vector<int64_t> cfg, torch::Tensor ws) {
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  auto& d = lt_desc(m, n, k, (int)layout);
  cublasLtMatmulAlgo_t a;
  TORCH_CHECK(lt_algo(cfg, &a), "lt: config");
  const float alpha = 1.f, beta = 0.f;
  const void* A = (layout & 1) ? x.data_ptr() : w.data_ptr();
  const void* B = (layout & 1) ? w.data_ptr() : x.data_ptr();
  LTC(cublasLtMatmul(lt_handle(), d.op, &alpha, A, d.a, B, d.b, &beta, out.data_ptr(), d.d, out.data_ptr(), d.d, &a,
                     ws.data_ptr(), (size_t)ws.numel(), at::cuda::getCurrentCUDAStream()));
}
"""
_lt_ext = _LvExt(name="okc_lv_lt_m256_v1", cpp_sources=[_LT_CPP], functions=["lt_version", "lt_check", "lt_run"],
                      with_cuda=True, extra_cflags=["-O3"], extra_ldflags=["-lcublasLt"], verbose=False)
_LT_VERSION = 130101   # cuBLAS 13.1.1, the build the configs were searched on (the judge image's)
# layer -> (layout, cfg, m lo, m hi); m 256 measured paired vs v17_gx_b on box-1 (event us incl. fee): pooler 30.45 -> 26.29
# (pk before), qkv_gate 21.87 -> 19.66, unpooler 26.72 -> 25.74, o 11.38 -> 11.04 (cuBLAS default before)
_LT_ROUTES = {'pooler': (2, (66, 18, 1, 0, 0, 0, 35, 0, 2), 208, 256), 'qkv_gate': (1, (66, 124, 1, 0, 0, 0, 35, 0, 2), 232, 256), 'unpooler': (3, (66, 20, 1, 0, 0, 4, 35, 0, 2), 240, 256), 'o': (2, (66, 20, 1, 0, 0, 4, 35, 0, 5), 244, 256)}


def prepare(weights):
    routes, need = {}, 1 << 20
    try:
        if _lt_ext.lt_version() == _LT_VERSION:
            for layer, (lay, cfg, mlo, mhi) in _LT_ROUTES.items():
                w = weights.get(layer)
                if w is None or w.dtype != torch.bfloat16 or w.dim() != 2 or not w.is_cuda:
                    continue
                n, k = int(w.shape[0]), int(w.shape[1])
                ms = set()
                for m in range(mlo, mhi + 1):
                    ws = _lt_ext.lt_check(m, n, k, lay, list(cfg))
                    if ws >= 0:
                        ms.add(m)
                        need = max(need, ws)
                if ms:
                    wl = w.t().contiguous() if lay & 2 else w.clone()   # lossless: the same BF16 values
                    routes[layer] = (lay, list(cfg), wl, n, k, frozenset(ms))
    except Exception:   # any cuBLASLt problem: keep every previous route
        routes = {}
    state = _lt_prev.prepare(weights)
    if routes:
        state["lv_lt"] = {"routes": routes, "ws": torch.empty(need, dtype=torch.uint8, device="cuda")}
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    lt = state.get("lv_lt")
    if lt is not None:
        cfg = data["config"]
        r = lt["routes"].get(cfg["layer"])
        x = data["x"]
        if (r is not None and cfg["m"] in r[5] and cfg["n"] == r[3] and cfg["k"] == r[4] and x.dtype == torch.bfloat16 and x.dim() == 2
                and x.shape[0] == cfg["m"] and x.shape[1] == r[4] and x.is_contiguous() and x.data_ptr() % 16 == 0):
            out = torch.empty((cfg["m"], r[3]), dtype=torch.bfloat16, device=x.device)
            _lt_ext.lt_run(x, r[2], out, r[0], r[1], lt["ws"])
            return out
    return _lt_prev.kernel_fn(data, state)


# ===================================================================================================
# [proj-b] qkv_gate m 2..8 on pb::g1k (pb/pb_small.cuh; LOG "[proj-b]"): the base's g12 planes and patch lists, CTA = 2 row tiles x
#   16 k-groups (1024 threads, 72 CTAs), 2-deep register ring, TAIL2-style escapes per row tile, in-CTA fold. Geometry idea from
#   chenwainuo's gv qkv kernel (Apache-2.0); own code. Everything else falls through unchanged.
import types as _pb_types

_pb_prev = _pb_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)
_PB_SRC = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>
namespace pb {
#define PBD __device__ __forceinline__
// ---------------------------------------------------------------- g12 planes (bank format, see _g12_codec_factory)
PBD uint4 ldw(const uint4* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
PBD void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
PBD uint32_t andor(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
PBD void g12_dec(uint32_t la, uint32_t lb, uint32_t x, uint32_t km, uint32_t kc, uint32_t& a0, uint32_t& a1,
                 uint32_t& a2, uint32_t& a3) {
  const uint32_t ha = andor(x, km, kc);
  const uint32_t hb = andor(__funnelshift_l(x, x, 4), km, kc);
  a0 = __byte_perm(la, ha, 0x5140);
  a1 = __byte_perm(la, ha, 0x7362);
  a2 = __byte_perm(lb, hb, 0x5140);
  a3 = __byte_perm(lb, hb, 0x7362);
}

// Escape entries of R row tiles (the bank's patch blocks: 32 int2 {row << 16 | k, f32 bits} per 16-row tile).
// Slot pid = threadIdx.x + j * NTHR -> (r, e, tk) = (pid / (32 MT), (pid / MT) % 32, pid % MT).
template <int R, int MT, int NTHR, bool HAS_SUB = false>
struct EscR {
  using ScT = float;
  static constexpr int NS = R * 32 * MT;
  static constexpr int PP = (NS + NTHR - 1) / NTHR;
  int2 en[PP];
  unsigned xr[PP];
  PBD void load(const int2* __restrict__ pt, int rt0) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      if (pid < NS) {
        const int r = pid / (32 * MT), e = (pid / MT) % 32;
        const int2* a = pt + (size_t)(rt0 + r) * 32 + e;
        asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(en[j].x), "=r"(en[j].y) : "l"(a));
      } else {
        en[j] = make_int2((int)0xFFFF0000, 0);
      }
    }
  }
  PBD void gather(const __nv_bfloat16* __restrict__ xh, int m, int K) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      const int tk = pid % MT;
      const unsigned row = (unsigned)en[j].x >> 16;
      if (pid < NS && row < 16u && tk < m) {
        const unsigned* a = reinterpret_cast<const unsigned*>(xh + (size_t)tk * K + (en[j].x & 0xFFFE));
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(xr[j]) : "l"(a));
      } else {
        xr[j] = 0u;
      }
    }
  }
  // srow[r * 32 + e] = row (0xFFFF empty); sc[(r * 32 + e) * MT + tk] = (w - vdec) * x
  PBD void stage(int* srow, float* sc, float vdec) const {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      if (pid < NS) {
        const int tk = pid % MT, re = pid / MT;
        if (tk == 0) srow[re] = (int)((unsigned)en[j].x >> 16);
        const unsigned xh16 = (en[j].x & 1) ? (xr[j] >> 16) : (xr[j] & 0xFFFFu);
        sc[re * MT + tk] = (__int_as_float(en[j].y) - vdec) * __int_as_float(xh16 << 16);
      }
    }
  }
  PBD static float fix(const int* srow, const float* sc, int r, int tok, int row) {
    float s = 0.f;
#pragma unroll 8
    for (int e = 0; e < 32; ++e)
      if (srow[r * 32 + e] == row) s += sc[(r * 32 + e) * MT + tok];
    return s;
  }
};

template <int R, int MT, int NTHR>
struct EscR<R, MT, NTHR, true> {
  using ScT = float2;
  static constexpr int NS = R * 32 * MT;
  static constexpr int PP = (NS + NTHR - 1) / NTHR;
  int2 en[PP];
  unsigned xr[PP];
  PBD void load(const int2* __restrict__ pt, int rt0) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      if (pid < NS) {
        const int r = pid / (32 * MT), e = (pid / MT) % 32;
        const int2* a = pt + (size_t)(rt0 + r) * 32 + e;
        asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(en[j].x), "=r"(en[j].y) : "l"(a));
      } else {
        en[j] = make_int2((int)0xFFFF0000, 0);
      }
    }
  }
  PBD void gather(const __nv_bfloat16* __restrict__ xh, int m, int K) {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      const int tk = pid % MT;
      const unsigned row = (unsigned)en[j].x >> 16;
      if (pid < NS && row < 16u && tk < m) {
        const unsigned* a = reinterpret_cast<const unsigned*>(xh + (size_t)tk * K + (en[j].x & 0xFFFE));
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(xr[j]) : "l"(a));
      } else {
        xr[j] = 0u;
      }
    }
  }
  PBD void stage(int* srow, float2* sc, float vdec) const {
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      const int pid = threadIdx.x + j * NTHR;
      if (pid < NS) {
        const int tk = pid % MT, re = pid / MT;
        if (tk == 0) srow[re] = (int)((unsigned)en[j].x >> 16);
        const unsigned xh16 = (en[j].x & 1) ? (xr[j] >> 16) : (xr[j] & 0xFFFFu);
        const float xv = __int_as_float(xh16 << 16);
        sc[re * MT + tk] = make_float2(-vdec * xv, __int_as_float(en[j].y) * xv);
      }
    }
  }
  PBD static float fix(float s, const int* srow, const float2* sc, int r, int tok, int row) {
#pragma unroll 8
    for (int e = 0; e < 32; ++e) {
      if (srow[r * 32 + e] == row) {
        const float2 c = sc[(r * 32 + e) * MT + tok];
        s = __fadd_rn(__fadd_rn(s, c.x), c.y);
      }
    }
    return s;
  }
};

template <int R, int KS, int SPW, int U, int MT, int XJ, int MINB, bool HAS_SUB = false>
__global__ void __launch_bounds__(R * KS * 32, MINB)
g1k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,
    const int2* __restrict__ pt, float vdec, float oscale, int nc, int m, int n, uint32_t km, uint32_t kc) {
  constexpr int NP = 3, NTHR = R * KS * 32;
  static_assert(SPW % U == 0, "SPW % U");
  static_assert(MT == 1 || MT == 8, "MT 1 or 8");
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int r = w % R, kg = w / R;
  const int rt0 = blockIdx.x * R, rt = rt0 + r;
  const int c0 = kg * SPW;
  const int K = nc * 64;
  const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
  // MT 1: every lane loads x[16t .. 16t+16) of the chunk (all 8 B columns = token 0); MT 8: B column g = token g
  const int tok = MT == 1 ? 0 : min(g, m - 1);
  const uint4* xp = reinterpret_cast<const uint4*>(xh + (size_t)tok * K) + (size_t)c0 * 8 + 2 * t;
  using EscT = EscR<R, MT, NTHR, HAS_SUB>;
  __shared__ float red[R][KS][MT][16];
  __shared__ int s_row[R * 32];
  __shared__ typename EscT::ScT s_c[R * 32 * MT];
  uint4 buf[U][NP];
  uint4 xb[XJ ? 1 : U][2];
#pragma unroll
  for (int u = 0; u < U; ++u) {
#pragma unroll
    for (int q = 0; q < NP; ++q) buf[u][q] = ldw(p + (size_t)u * (NP * 32) + q * 32);
    if constexpr (!XJ) {
      xb[u][0] = __ldg(xp + u * 8);
      xb[u][1] = __ldg(xp + u * 8 + 1);
    }
  }
  EscT esc;
  esc.load(pt, rt0);
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
  for (int s0 = 0; s0 < SPW; s0 += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int s = s0 + u;
      if (u == (SPW > U ? 0 : U / 2) && s0 == SPW - U) esc.gather(xh, m, K);
      uint4 x0, x1;
      if constexpr (XJ) {
        x0 = __ldg(xp + s * 8);
        x1 = __ldg(xp + s * 8 + 1);
      } else {
        x0 = xb[u][0];
        x1 = xb[u][1];
      }
      const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];
      uint32_t d0, d1, d2, d3;
      g12_dec(a.x, a.y, xx.x, km, kc, d0, d1, d2, d3);
      mma16816(acc[0], d0, d1, d2, d3, x0.x, x0.y);
      g12_dec(a.z, a.w, xx.y, km, kc, d0, d1, d2, d3);
      mma16816(acc[1], d0, d1, d2, d3, x0.z, x0.w);
      g12_dec(b.x, b.y, xx.z, km, kc, d0, d1, d2, d3);
      mma16816(acc[0], d0, d1, d2, d3, x1.x, x1.y);
      g12_dec(b.z, b.w, xx.w, km, kc, d0, d1, d2, d3);
      mma16816(acc[1], d0, d1, d2, d3, x1.z, x1.w);
      if (s + U < SPW) {
#pragma unroll
        for (int q = 0; q < NP; ++q) buf[u][q] = ldw(p + (size_t)(s + U) * (NP * 32) + q * 32);
        if constexpr (!XJ) {
          xb[u][0] = __ldg(xp + (s + U) * 8);
          xb[u][1] = __ldg(xp + (s + U) * 8 + 1);
        }
      }
    }
  }
  if constexpr (MT == 1) {
    if (t == 0) {
      red[r][kg][0][g] = acc[0][0] + acc[1][0];
      red[r][kg][0][g + 8] = acc[0][2] + acc[1][2];
    }
  } else {
    red[r][kg][2 * t][g] = acc[0][0] + acc[1][0];
    red[r][kg][2 * t + 1][g] = acc[0][1] + acc[1][1];
    red[r][kg][2 * t][g + 8] = acc[0][2] + acc[1][2];
    red[r][kg][2 * t + 1][g + 8] = acc[0][3] + acc[1][3];
  }
  esc.stage(s_row, s_c, vdec);
  __syncthreads();
  for (int i = threadIdx.x; i < R * m * 16; i += NTHR) {
    const int rr = i / (m * 16), tk = (i / 16) % m, row = i & 15;
    float sum = 0.f;
#pragma unroll
    for (int q = 0; q < KS; ++q) sum += red[rr][q][tk][row];
    if constexpr (!HAS_SUB) sum += EscT::fix(s_row, s_c, rr, tk, row);
    else sum = EscT::fix(sum, s_row, s_c, rr, tk, row);
    y[(size_t)tk * n + (size_t)(rt0 + rr) * 16 + row] = __float2bfloat16(sum * oscale);
  }
}

}  // namespace pb

void pb_g1k_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m, int64_t n,
                   int64_t k, int64_t has_sub) {
  const int nc = (int)(k / 64);
  TORCH_CHECK(nc == 16 * 8 && n % 32 == 0 && m >= 1 && m <= 8, "pb_g1k: shape");
  if (!has_sub)
    pb::g1k<2, 16, 8, 2, 8, 0, 1, false><<<(unsigned)(n / 32), 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)y.data_ptr(), (const int2*)pt.data_ptr(),
        (float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u);
  else
    pb::g1k<2, 16, 8, 2, 8, 0, 1, true><<<(unsigned)(n / 32), 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)y.data_ptr(), (const int2*)pt.data_ptr(),
        (float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "pb_g1k launch");
}
'''
_PB_CPP = ("void pb_g1k_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m, "
           "int64_t n, int64_t k, int64_t has_sub);")
_pb_ext = _LvExt(name="okc_pb_w13_w14p", cpp_sources=[_PB_CPP], cuda_sources=[_PB_SRC], functions=["pb_g1k_launch"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
_PB_VDEC = 2.0 ** -15   # g12 code 0 decodes to 2^-15 (scaled domain)


def prepare(weights):
    return _pb_prev.prepare(weights)


def kernel_fn(data, state):
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    if layer == "qkv_gate" and 2 <= m <= 8:
        pk = state.get("g12_qkv_gate")
        x = data["x"]
        if (pk is not None and pk["K"] == k == 8192 and n <= pk["N"] and n % 32 == 0 and x.dtype == torch.bfloat16
                and x.is_contiguous() and x.shape[0] == m and x.shape[1] == k):
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _pb_ext.pb_g1k_launch(pk["packed"], x, out, pk["pt"], _PB_VDEC, 2.0 ** -pk["ks"], m, n, k, 1 if pk.get("has_sub", False) else 0)
            return out
    return _pb_prev.kernel_fn(data, state)


# ===================================================================================================
# [proj-b] o at m 65..128 on pbo::ok_k<128, 8> (pb/pb_o.cuh, pb/pb_mk_ra.py --ok; LOG "[proj-b]"): bf16 W as given (no repack),
#   swap-AB SS-wgmma, CTA = 64 W rows x the whole 128-token tile over the full K (128 CTAs), one warpgroup, 8 of the 16 k-tile
#   stages requested at kernel entry and the rest refilled as stages retire; W / x / out by TMA tensor maps (SW128, rows >= m
#   zero-filled / clipped by the maps), fp32 accumulation, stmatrix + one TMA store. Requesting the ring at entry follows the
#   public NathenFernandes v18 entry's o kernel (MIT); the code is ours. Everything else falls through unchanged.
import types as _ok_types

_ok_prev = _ok_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)
_OK_SRC = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
// [proj-b] o projection at m <= BN (one token tile): out[m][8192] bf16 = x[m][1024] @ W[8192][1024]^T, W bf16 as given.
// Swap-AB SS-wgmma: CTA = 64 W rows (wgmma M) x BN tokens (wgmma N) over the whole K (16 k-tiles of 64), 128 CTAs, one
// consumer warpgroup. W and x arrive by TMA tensor-map boxes ({64 k, 64 rows} / {64 k, BN tokens}, SW128); ST k-tile stages,
// all issued by thread 0 at entry (ST >= 16: no refill), else refilled by thread 0 once a stage's wgmma group has retired.
// fp32 accumulation; epilogue = stmatrix(.trans) into one SW128 box [BN][64] + one TMA tensor store (rows >= m dropped by the
// map bounds). (Design idea: NathenFernandes v18 o-layer kernel, MIT; own code.)
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace pbo {
#define PBO __device__ __forceinline__

PBO unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
PBO void mbar_init(unsigned bar, unsigned count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
PBO void mbar_expect_tx(unsigned bar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
PBO void mbar_wait(unsigned bar, unsigned phase) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
               :: "r"(bar), "r"(phase) : "memory");
}
PBO void tma_2d(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
PBO void tma_2d_nohint(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
PBO void tma_store_2d(const CUtensorMap* map, int c0, int c1, unsigned src) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];"
               :: "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
PBO uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
// x is a caller input that is not rewritten between calls: it is loaded with NO cache hint (default priority). An evict_last
// policy could keep its lines past an L2 flush between calls; an explicit createpolicy evict_normal ran +2.3..+3.0 us slower at
// o m128 (pb_small_bench, LOG "[proj-b] 04:41 PDT"), no hint = evict_last speed.
// K-major SW128 smem descriptor: start >> 4, LBO 1 (unused), SBO 1024 B (8 rows x 128 B), 128B swizzle
PBO uint64_t desc_sw128(unsigned saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
PBO void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
PBO void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> PBO void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
PBO unsigned pack_bf16x2(float a, float b) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const unsigned*>(&p);
}
PBO void stsm_x4_trans(unsigned addr, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

PBO void wgmma_ss_n128(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db), "r"(acc));
}
template <int N> PBO void wgmma_ss_n(float* d, uint64_t da, uint64_t db, int acc) { wgmma_ss_n128(d, da, db, acc); }


template <int BN, int ST>
__global__ void __launch_bounds__(128, 1) ok_k(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx,
                                               const __grid_constant__ CUtensorMap to) {
  constexpr int NKT = 16;                                   // K 1024 = 16 k-tiles of 64
  constexpr int WB = 64 * 128, XB = BN * 128, SB = WB + XB;  // W box 8 KB + x box BN x 128 B per k-tile
  constexpr int NI = ST < NKT ? ST : NKT;                    // stages issued at entry
  constexpr int J = BN / 8;
  static_assert(ST >= 2 && BN % 16 == 0 && BN <= 256, "ok_k config");
  extern __shared__ __align__(1024) char smem_raw[];
  const unsigned base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const unsigned fullb = base + ST * SB;
  const int tid = threadIdx.x, lane = tid & 31;
  const int n0 = blockIdx.x * 64;
  const uint64_t pw = policy_evict_first();
  if (tid == 0) {
    for (int s = 0; s < ST; s++) mbar_init(fullb + 8 * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
    for (int i = 0; i < NI; i++) {
      const unsigned st = base + i * SB, fb = fullb + 8 * i;
      mbar_expect_tx(fb, SB);
      tma_2d(st, &tw, 64 * i, n0, fb, pw);
      tma_2d_nohint(st + WB, &tx, 64 * i, 0, fb);
    }
  }
  __syncthreads();
  float acc[BN / 2];
#pragma unroll
  for (int q = 0; q < BN / 2; q++) acc[q] = 0.f;
#pragma unroll 1
  for (int i = 0; i < NKT; i++) {
    const int s = i % ST;
    const unsigned st = base + s * SB;
    mbar_wait(fullb + 8 * s, (unsigned)((i / ST) & 1));
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgmma_ss_n<BN>(acc, desc_sw128(st + kk * 32), desc_sw128(st + WB + kk * 32), (i | kk) ? 1 : 0);
    wg_commit();
    if constexpr (ST < NKT) {
      wg_wait<1>();                                          // stage i - 1's group retired: its slot can be refilled
      const int r = i - 1 + ST;
      if (tid == 0 && i >= 1 && r < NKT) {
        const int sr = (i - 1) % ST;
        const unsigned str = base + sr * SB, fbr = fullb + 8 * sr;
        mbar_expect_tx(fbr, SB);
        tma_2d(str, &tw, 64 * r, n0, fbr, pw);
        tma_2d_nohint(str + WB, &tx, 64 * r, 0, fbr);
      }
    }
  }
  wg_wait<0>();
  // epilogue: acc[4 j + 2 h + e] = C[row 16 w4 + g + 8 h][token 8 j + 2 c + e]; stmatrix .trans writes token rows of 8 contiguous
  // output columns = one 16-B chunk of the SW128 box [BN tokens][64 cols] (chunk q ^ (t & 7)) at the ring start
  {
    const int w4 = tid >> 5, mi = lane >> 3, rr = lane & 7;
    const int q = 2 * w4 + (mi & 1);
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += 2) {
      const int t = 8 * (j0 + (mi >> 1)) + rr;
      stsm_x4_trans(base + (unsigned)(t * 128 + ((q ^ rr) << 4)), pack_bf16x2(acc[4 * j0], acc[4 * j0 + 1]),
                    pack_bf16x2(acc[4 * j0 + 2], acc[4 * j0 + 3]), pack_bf16x2(acc[4 * j0 + 4], acc[4 * j0 + 5]),
                    pack_bf16x2(acc[4 * j0 + 6], acc[4 * j0 + 7]));
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    tma_store_2d(&to, n0, 0, base);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

template <int BN, int ST> constexpr int ok_smem() { return ST * (64 * 128 + BN * 128) + 8 * ST + 1024 + 64; }

}  // namespace pbo

static PFN_cuTensorMapEncodeTiled_v12000 ok_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 f = nullptr;
  if (!f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "ok: no cuTensorMapEncodeTiled");
    f = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return f;
}
static CUtensorMap ok_map(void* ptr, int cols, int rows, int box_rows) {   // bf16 [rows][cols], box {64 cols, box_rows}, SW128
  CUtensorMap m;
  cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t gstr[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = ok_encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, gdim, gstr, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "ok: tensor map encode ", (int)r);
  return m;
}
constexpr int OK_SMEM = pbo::ok_smem<128, 8>();
void ok_init() {
  ok_encode_fn();
  TORCH_CHECK(cudaFuncSetAttribute(pbo::ok_k<128, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, OK_SMEM) == cudaSuccess, "ok smem");
}
void ok_launch(at::Tensor x, at::Tensor w, at::Tensor out) {
  const int m = (int)x.size(0);
  TORCH_CHECK(m >= 1 && m <= 128 && x.size(1) == 1024 && w.size(0) == 8192 && w.size(1) == 1024 && out.size(0) == m && out.size(1) == 8192,
              "ok: shape");
  CUtensorMap tw = ok_map(w.data_ptr(), 1024, 8192, 64), tx = ok_map(x.data_ptr(), 1024, m, 128), to = ok_map(out.data_ptr(), 8192, m, 128);
  pbo::ok_k<128, 8><<<128, 128, OK_SMEM, at::cuda::getCurrentCUDAStream()>>>(tw, tx, to);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "ok launch");
}
'''
_OK_KW = dict(name="okc_pb_ok_lb3", cpp_sources=["void ok_init();\nvoid ok_launch(at::Tensor x, at::Tensor w, at::Tensor out);"],
              cuda_sources=[_OK_SRC], functions=["ok_init", "ok_launch"],
              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
_ok_ext = _LvExt(**_OK_KW) if "_LvExt" in globals() else load_inline(**_OK_KW)   # threaded build when the base has parbuild


def prepare(weights):
    state = _ok_prev.prepare(weights)
    _ok_ext.ok_init()
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    if cfg["layer"] == "o" and 65 <= cfg["m"] <= 128 and cfg["n"] == 8192 and cfg["k"] == 1024:
        m = cfg["m"]
        w = state.get("o")
        x = data["x"]
        if (w is not None and w.dtype == torch.bfloat16 and w.is_contiguous() and tuple(w.shape) == (8192, 1024)
                and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous() and tuple(x.shape) == (m, 1024)
                and x.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0):
            out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
            _ok_ext.ok_launch(x, w, out)
            return out
    return _ok_prev.kernel_fn(data, state)

# ===================================================================================================
# [ag-special] Wave-14 pure 0-ULP BF16 swap-AB SS-WGMMA for o (m 240..256) & qkv_gate (m 145..256)
#   - Contiguous SW128 pre-tiled weights wt64 [128, 16, 64, 64] & wt128 [18, 128, 2, 64, 64] packed losslessly
#     in prepare(weights) with pre-encoded CUtensorMap descriptors (L2_128B + L2::evict_first).
#   - Single {64, 256} TMA boxes for X (no cache hint) and output (tma_store_2d on o; hardware noftz BF16
#     cp.reduce.async.bulk...add on qkv_gate Split-K=7 with Stage-0-deferred L2 zeroing).
#   - Zero ptxas C7515 serialization via wg_fence_acc, REG:154 / REG:168, STACK:0.
import hashlib as _bf256_hashlib
import types as _bf256_types

_bf256_prev = _bf256_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)
_BF256_SRC = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace pbf256 {

#define PBF256 __device__ __forceinline__

PBF256 unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
PBF256 void mbar_init(unsigned bar, unsigned cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt));
}
PBF256 void mbar_expect_tx(unsigned bar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
PBF256 void mbar_arrive(unsigned bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
PBF256 void mbar_wait(unsigned bar, unsigned phase) {
  asm volatile(
      "{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
      :: "r"(bar), "r"(phase) : "memory");
}
PBF256 void named_bar_sync(int id, int cnt) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(cnt) : "memory");
}

template <int NREG> PBF256 void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(NREG)); }
template <int NREG> PBF256 void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(NREG)); }

PBF256 uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
PBF256 void tma_2d(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
      :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
PBF256 void tma_2d_nohint(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
      :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
PBF256 void tma_store_2d(const CUtensorMap* map, int c0, int c1, unsigned src) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];"
      :: "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
PBF256 void tma_reduce_add_2d(const CUtensorMap* map, int c0, int c1, unsigned src) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
      :: "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(src) : "memory");
}

PBF256 unsigned atom_add_release_gpu(unsigned* ptr, unsigned val) {
  unsigned old;
  asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
  return old;
}
PBF256 unsigned ld_acquire_gpu(const unsigned* ptr) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

PBF256 uint64_t desc_sw128(unsigned saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
PBF256 void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
PBF256 void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> PBF256 void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

template <int N>
PBF256 void wg_fence_acc(float (&d)[N]) {
  #pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}

PBF256 void stsm_x4_trans(unsigned saddr, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
PBF256 unsigned pack_bf16x2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  unsigned u;
  memcpy(&u, &v, sizeof(u));
  return u;
}

PBF256 void wgmma_ss_n128(float d[64], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),  "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(scale_d));
}

template <int ST>
constexpr int ok128_smem() { return ST * (8192 + 16384) + ST * 8 + 1024; }

// o projection (m 103..128): [m, 1024] x [8192, 1024]^T, 128 CTAs x 128 threads, ST=9, SK=1, pre-tiled wt64
template <int ST>
__global__ void __launch_bounds__(128, 1)
ok128_k(const __grid_constant__ CUtensorMap tw64,
        const __grid_constant__ CUtensorMap tx128,
        const __grid_constant__ CUtensorMap to128) {
  constexpr int NKT = 16;
  constexpr int WB = 8192, XB = 16384, SB = WB + XB;
  extern __shared__ __align__(1024) char smem_raw[];
  const unsigned base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const unsigned bars = base + ST * SB;

  const int tid = threadIdx.x, lane = tid & 31;
  const int rt = (int)blockIdx.x;
  const int n0 = rt * 64;
  const int w_row_base = rt * (NKT * 64);
  const uint64_t pw = policy_evict_first();

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tw64) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tx128) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&to128) : "memory");
    for (int s = 0; s < ST; s++) mbar_init(bars + 8 * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < ST; s++) {
      const unsigned st = base + s * SB, b = bars + 8 * s;
      mbar_expect_tx(b, SB);
      tma_2d(st, &tw64, 0, w_row_base + s * 64, b, pw);
      tma_2d_nohint(st + WB, &tx128, s * 64, 0, b);
    }
  }
  __syncthreads();

  float acc[64];
  #pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  wg_fence_acc(acc);

  #pragma unroll 1
  for (int i = 0; i < NKT; i++) {
    const int s = i % ST;
    const unsigned st = base + s * SB;
    mbar_wait(bars + 8 * s, (unsigned)((i / ST) & 1));
    wg_fence_acc(acc);
    wg_fence();
    #pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      wgmma_ss_n128(acc, desc_sw128(st + kk * 32), desc_sw128(st + WB + kk * 32), (i | kk) ? 1 : 0);
    }
    wg_commit();
    wg_fence_acc(acc);
    wg_wait<1>();
    const int next_k = i - 1 + ST;
    if (i >= 1 && next_k < NKT && tid == 0) {
      const int ps = (i - 1) % ST;
      const unsigned pst = base + ps * SB, pb = bars + 8 * ps;
      mbar_expect_tx(pb, SB);
      tma_2d(pst, &tw64, 0, w_row_base + next_k * 64, pb, pw);
      tma_2d_nohint(pst + WB, &tx128, next_k * 64, 0, pb);
    }
  }
  wg_wait<0>();
  wg_fence_acc(acc);
  __syncthreads();

  const int warp = tid >> 5;
  const int mi = lane >> 3, rr = lane & 7;
  const int q = 2 * warp + (mi & 1);
  #pragma unroll
  for (int j0 = 0; j0 < 16; j0 += 2) {
    const int t = 8 * (j0 + (mi >> 1)) + rr;
    const unsigned saddr = base + (unsigned)(t * 128 + ((q ^ rr) << 4));
    stsm_x4_trans(saddr,
                  pack_bf16x2(acc[4 * j0 + 0], acc[4 * j0 + 1]),
                  pack_bf16x2(acc[4 * j0 + 2], acc[4 * j0 + 3]),
                  pack_bf16x2(acc[4 * j0 + 4], acc[4 * j0 + 5]),
                  pack_bf16x2(acc[4 * j0 + 6], acc[4 * j0 + 7]));
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    tma_store_2d(&to128, n0, 0, base);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

PBF256 void wgmma_ss_n256(float d[128], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
      "%128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]),   "+f"(d[1]),   "+f"(d[2]),   "+f"(d[3]),   "+f"(d[4]),   "+f"(d[5]),   "+f"(d[6]),   "+f"(d[7]),
        "+f"(d[8]),   "+f"(d[9]),   "+f"(d[10]),  "+f"(d[11]),  "+f"(d[12]),  "+f"(d[13]),  "+f"(d[14]),  "+f"(d[15]),
        "+f"(d[16]),  "+f"(d[17]),  "+f"(d[18]),  "+f"(d[19]),  "+f"(d[20]),  "+f"(d[21]),  "+f"(d[22]),  "+f"(d[23]),
        "+f"(d[24]),  "+f"(d[25]),  "+f"(d[26]),  "+f"(d[27]),  "+f"(d[28]),  "+f"(d[29]),  "+f"(d[30]),  "+f"(d[31]),
        "+f"(d[32]),  "+f"(d[33]),  "+f"(d[34]),  "+f"(d[35]),  "+f"(d[36]),  "+f"(d[37]),  "+f"(d[38]),  "+f"(d[39]),
        "+f"(d[40]),  "+f"(d[41]),  "+f"(d[42]),  "+f"(d[43]),  "+f"(d[44]),  "+f"(d[45]),  "+f"(d[46]),  "+f"(d[47]),
        "+f"(d[48]),  "+f"(d[49]),  "+f"(d[50]),  "+f"(d[51]),  "+f"(d[52]),  "+f"(d[53]),  "+f"(d[54]),  "+f"(d[55]),
        "+f"(d[56]),  "+f"(d[57]),  "+f"(d[58]),  "+f"(d[59]),  "+f"(d[60]),  "+f"(d[61]),  "+f"(d[62]),  "+f"(d[63]),
        "+f"(d[64]),  "+f"(d[65]),  "+f"(d[66]),  "+f"(d[67]),  "+f"(d[68]),  "+f"(d[69]),  "+f"(d[70]),  "+f"(d[71]),
        "+f"(d[72]),  "+f"(d[73]),  "+f"(d[74]),  "+f"(d[75]),  "+f"(d[76]),  "+f"(d[77]),  "+f"(d[78]),  "+f"(d[79]),
        "+f"(d[80]),  "+f"(d[81]),  "+f"(d[82]),  "+f"(d[83]),  "+f"(d[84]),  "+f"(d[85]),  "+f"(d[86]),  "+f"(d[87]),
        "+f"(d[88]),  "+f"(d[89]),  "+f"(d[90]),  "+f"(d[91]),  "+f"(d[92]),  "+f"(d[93]),  "+f"(d[94]),  "+f"(d[95]),
        "+f"(d[96]),  "+f"(d[97]),  "+f"(d[98]),  "+f"(d[99]),  "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
        "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
        "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
        "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(scale_d));
}

template <int ST>
constexpr int ok256_smem() { return ST * (8192 + 32768) + ST * 16 + 1024; }

// o projection (m 240..256): [m, 1024] x [8192, 1024]^T, 128 CTAs x 128 threads, ST=5, SK=1
template <int ST>
__global__ void __launch_bounds__(128, 1)
ok256_k(const __grid_constant__ CUtensorMap tw64,
        const __grid_constant__ CUtensorMap tx256,
        const __grid_constant__ CUtensorMap to256) {
  constexpr int NKT = 16;
  constexpr int WB = 8192, XB = 32768, SB = WB + XB;
  extern __shared__ __align__(1024) char smem_raw[];
  const unsigned base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const unsigned bars = base + ST * SB;

  const int tid = threadIdx.x;
  const int rt = (int)blockIdx.x;
  const int n0 = rt * 64;
  const int w_row_base = rt * (NKT * 64);
  const uint64_t pw = policy_evict_first();

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tw64) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tx256) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&to256) : "memory");
    for (int s = 0; s < ST; s++) mbar_init(bars + 8 * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < ST; s++) {
      const unsigned st = base + s * SB, b = bars + 8 * s;
      mbar_expect_tx(b, SB);
      tma_2d(st, &tw64, 0, w_row_base + s * 64, b, pw);
      tma_2d_nohint(st + WB, &tx256, s * 64, 0, b);
    }
  }
  __syncthreads();

  float acc[128];
  #pragma unroll
  for (int i = 0; i < 128; i++) acc[i] = 0.f;
  wg_fence_acc(acc);

  #pragma unroll 1
  for (int i = 0; i < NKT; i++) {
    const int s = i % ST;
    const unsigned st = base + s * SB;
    mbar_wait(bars + 8 * s, (unsigned)((i / ST) & 1));
    wg_fence_acc(acc);
    wg_fence();
    #pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      wgmma_ss_n256(acc, desc_sw128(st + kk * 32), desc_sw128(st + WB + kk * 32), (i | kk) ? 1 : 0);
    }
    wg_commit();
    wg_fence_acc(acc);
    wg_wait<1>();
    const int next_k = i - 1 + ST;
    if (i >= 1 && next_k < NKT && tid == 0) {
      const int ps = (i - 1) % ST;
      const unsigned pst = base + ps * SB, pb = bars + 8 * ps;
      mbar_expect_tx(pb, SB);
      tma_2d(pst, &tw64, 0, w_row_base + next_k * 64, pb, pw);
      tma_2d_nohint(pst + WB, &tx256, next_k * 64, 0, pb);
    }
  }
  wg_wait<0>();
  wg_fence_acc(acc);
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int mi = lane >> 3, rr = lane & 7;
  const int q = 2 * warp + (mi & 1);
  #pragma unroll
  for (int j0 = 0; j0 < 32; j0 += 2) {
    const int t = 8 * (j0 + (mi >> 1)) + rr;
    const unsigned saddr = base + (unsigned)(t * 128 + ((q ^ rr) << 4));
    stsm_x4_trans(saddr,
                  pack_bf16x2(acc[4 * j0 + 0], acc[4 * j0 + 1]),
                  pack_bf16x2(acc[4 * j0 + 2], acc[4 * j0 + 3]),
                  pack_bf16x2(acc[4 * j0 + 4], acc[4 * j0 + 5]),
                  pack_bf16x2(acc[4 * j0 + 6], acc[4 * j0 + 7]));
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    tma_store_2d(&to256, n0, 0, base);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

template <int ST>
constexpr int rs256_smem() { return ST * (16384 + 32768) + ST * 16 + 16 + 1024; }

// qkv_gate projection (m 145..256): [m, 8192] x [2304, 8192]^T, 18x7=126 CTAs x 384 threads, ST=4, SK=7, DEFER_Z=1
template <int ST, int SK, int DEFER_Z>
__global__ void __launch_bounds__(384, 1)
rs256_k(const __grid_constant__ CUtensorMap tw128,
        const __grid_constant__ CUtensorMap tx256,
        const __grid_constant__ CUtensorMap to256,
        __nv_bfloat16* __restrict__ out,
        unsigned* __restrict__ cnt,
        int M, int N, int NKT) {
  constexpr int WB = 16384, XB = 32768, SB = WB + XB;
  extern __shared__ __align__(1024) char smem_raw[];
  const unsigned base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const unsigned fullb = base + ST * SB;
  const unsigned emptyb = fullb + ST * 8;
  const unsigned zb = emptyb + ST * 8;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int rt = (int)blockIdx.x, ks = (int)blockIdx.y;
  const int n0 = rt * 128;
  const int k_lo = (NKT * ks) / SK;
  const int k_hi = (NKT * (ks + 1)) / SK;
  const int k_cnt = k_hi - k_lo;

  if (tid == 0) {
    for (int s = 0; s < ST; s++) {
      mbar_init(fullb + 8 * s, 1);
      mbar_init(emptyb + 8 * s, 8);
    }
    mbar_init(zb, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (wg == 0) {
    reg_dec<40>();
    if (tid == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tw128) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tx256) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&to256) : "memory");
      const uint64_t pw = policy_evict_first();
      const int w_row_base = (rt * NKT + k_lo) * 128;
      for (int i = 0; i < k_cnt; i++) {
        const int s = i % ST;
        if (i >= ST) mbar_wait(emptyb + 8 * s, (unsigned)(((i - ST) / ST) & 1));
        const unsigned st = base + s * SB, fb = fullb + 8 * s;
        mbar_expect_tx(fb, SB);
        tma_2d(st, &tw128, 0, w_row_base + i * 128, fb, pw);
        tma_2d_nohint(st + 16384, &tx256, (k_lo + i) * 64, 0, fb);
      }
    } else if (tid >= 64) {
      if constexpr (DEFER_Z == 1) {
        if (k_cnt > 0) mbar_wait(fullb, 0);
      }
      const int r_lo = (M * ks) / SK, r_hi = (M * (ks + 1)) / SK;
      const int rows = r_hi - r_lo;
      for (int u = tid - 64; u < rows * 16; u += 64) {
        *reinterpret_cast<uint4*>(out + (size_t)(r_lo + (u >> 4)) * N + n0 + ((u & 15) << 3)) =
            make_uint4(0u, 0u, 0u, 0u);
      }
      named_bar_sync(4, 64);
      if (tid == 64) {
        const unsigned old = atom_add_release_gpu(cnt + rt, 1u);
        const unsigned want = old - (old % (unsigned)SK) + (unsigned)SK;
        while ((int)(ld_acquire_gpu(cnt + rt) - want) < 0) __nanosleep(150);
        mbar_arrive(zb);
      }
    }
  } else {
    reg_inc<168>();
    const int cw = wg - 1;
    const int ctid = tid - 128;
    const int w4 = (tid >> 5) & 3;
    float acc[128];
    #pragma unroll
    for (int q = 0; q < 128; q++) acc[q] = 0.f;
    wg_fence_acc(acc);

    #pragma unroll 1
    for (int i = 0; i < k_cnt; i++) {
      const int s = i % ST;
      const unsigned st = base + s * SB;
      const unsigned wst = st + (unsigned)(cw * 8192);
      mbar_wait(fullb + 8 * s, (unsigned)((i / ST) & 1));
      wg_fence_acc(acc);
      wg_fence();
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        wgmma_ss_n256(acc, desc_sw128(wst + kk * 32), desc_sw128(st + 16384u + kk * 32), (i | kk) ? 1 : 0);
      }
      wg_commit();
      wg_fence_acc(acc);
      wg_wait<1>();
      if (i >= 1 && lane == 0) mbar_arrive(emptyb + 8 * ((i - 1) % ST));
    }
    wg_wait<0>();
    wg_fence_acc(acc);
    named_bar_sync(1, 256);

    const unsigned ebase = base + (unsigned)(cw * 32768);
    const int mi = lane >> 3, rr = lane & 7;
    const int q = 2 * w4 + (mi & 1);
    #pragma unroll
    for (int j0 = 0; j0 < 32; j0 += 2) {
      const int t = 8 * (j0 + (mi >> 1)) + rr;
      const unsigned saddr = ebase + (unsigned)(t * 128 + ((q ^ rr) << 4));
      stsm_x4_trans(saddr,
                    pack_bf16x2(acc[4 * j0 + 0], acc[4 * j0 + 1]),
                    pack_bf16x2(acc[4 * j0 + 2], acc[4 * j0 + 3]),
                    pack_bf16x2(acc[4 * j0 + 4], acc[4 * j0 + 5]),
                    pack_bf16x2(acc[4 * j0 + 6], acc[4 * j0 + 7]));
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (cw == 0) {
      named_bar_sync(2, 128);
      if (ctid == 0) {
        mbar_wait(zb, 0);
        asm volatile("fence.proxy.async.global;" ::: "memory");
        tma_reduce_add_2d(&to256, n0, 0, ebase);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
    } else {
      named_bar_sync(3, 128);
      if (ctid == 128) {
        mbar_wait(zb, 0);
        asm volatile("fence.proxy.async.global;" ::: "memory");
        tma_reduce_add_2d(&to256, n0 + 64, 0, ebase);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
    }
  }
}

} // namespace pbf256

static PFN_cuTensorMapEncodeTiled_v12000 bf256_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 f = nullptr;
  if (!f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "bf256: no cuTensorMapEncodeTiled");
    f = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return f;
}

static CUtensorMap bf256_map(void* ptr, int cols, int rows, int box_rows, CUtensorMapL2promotion l2p) {
  CUtensorMap m;
  cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t gstr[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64u, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1u, 1u};
  const CUresult r = bf256_encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, gdim, gstr, box, es,
                                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                       l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "bf256: tensor map encode ", (int)r);
  return m;
}

at::Tensor bf256_encode_w(at::Tensor wt, int64_t box_rows) {
  auto t = at::empty({(int64_t)sizeof(CUtensorMap)}, at::dtype(at::kByte));
  CUtensorMap m = bf256_map(wt.data_ptr(), 64, (int)wt.size(0), (int)box_rows, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  memcpy(t.data_ptr(), &m, sizeof(CUtensorMap));
  return t;
}

constexpr int BF256_OK128_SMEM = pbf256::ok128_smem<9>();
constexpr int BF256_OK_SMEM = pbf256::ok256_smem<5>();
constexpr int BF256_RS_SMEM = pbf256::rs256_smem<4>();

void bf256_init() {
  bf256_encode_fn();
  TORCH_CHECK(cudaFuncSetAttribute(pbf256::ok128_k<9>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF256_OK128_SMEM) == cudaSuccess,
              "bf256 ok128 smem");
  TORCH_CHECK(cudaFuncSetAttribute(pbf256::ok256_k<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF256_OK_SMEM) == cudaSuccess,
              "bf256 ok smem");
  TORCH_CHECK(cudaFuncSetAttribute(pbf256::rs256_k<4, 7, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF256_RS_SMEM) == cudaSuccess,
              "bf256 rs smem");
}

void bf256_o128_launch(at::Tensor x, at::Tensor tw_buf, at::Tensor out) {
  const int m = (int)x.size(0);
  TORCH_CHECK(m >= 1 && m <= 128 && x.size(1) == 1024 && out.size(0) == m && out.size(1) == 8192, "bf256 o128 shape");
  const CUtensorMap& tw = *reinterpret_cast<const CUtensorMap*>(tw_buf.data_ptr());
  CUtensorMap tx = bf256_map(x.data_ptr(), 1024, m, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  CUtensorMap to = bf256_map(out.data_ptr(), 8192, m, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  pbf256::ok128_k<9><<<128u, 128, BF256_OK128_SMEM, at::cuda::getCurrentCUDAStream()>>>(tw, tx, to);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "bf256 o128 launch");
}

void bf256_o_launch(at::Tensor x, at::Tensor tw_buf, at::Tensor out) {
  const int m = (int)x.size(0);
  TORCH_CHECK(m >= 1 && m <= 256 && x.size(1) == 1024 && out.size(0) == m && out.size(1) == 8192, "bf256 o shape");
  const CUtensorMap& tw = *reinterpret_cast<const CUtensorMap*>(tw_buf.data_ptr());
  CUtensorMap tx = bf256_map(x.data_ptr(), 1024, m, 256, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  CUtensorMap to = bf256_map(out.data_ptr(), 8192, m, 256, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  pbf256::ok256_k<5><<<128u, 128, BF256_OK_SMEM, at::cuda::getCurrentCUDAStream()>>>(tw, tx, to);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "bf256 o launch");
}

void bf256_qkv_launch(at::Tensor x, at::Tensor tw_buf, at::Tensor out, at::Tensor cnt) {
  const int m = (int)x.size(0);
  const CUtensorMap& tw = *reinterpret_cast<const CUtensorMap*>(tw_buf.data_ptr());
  CUtensorMap tx = bf256_map(x.data_ptr(), 8192, m, 256, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  CUtensorMap to = bf256_map(out.data_ptr(), 2304, m, 256, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  pbf256::rs256_k<4, 7, 1><<<dim3(18u, 7u), 384, BF256_RS_SMEM, at::cuda::getCurrentCUDAStream()>>>(
      tw, tx, to, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      reinterpret_cast<unsigned*>(cnt.data_ptr<int>()), m, 2304, 128);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "bf256 qkv launch");
}
'''
_BF256_CPP = """
at::Tensor bf256_encode_w(at::Tensor wt, int64_t box_rows);
void bf256_init();
void bf256_o128_launch(at::Tensor x, at::Tensor tw_buf, at::Tensor out);
void bf256_o_launch(at::Tensor x, at::Tensor tw_buf, at::Tensor out);
void bf256_qkv_launch(at::Tensor x, at::Tensor tw_buf, at::Tensor out, at::Tensor cnt);
"""
_BF256_KW = dict(
    name="okc_pbf256_w16_" + _bf256_hashlib.md5(_BF256_SRC.encode()).hexdigest()[:8],
    cpp_sources=[_BF256_CPP],
    cuda_sources=[_BF256_SRC],
    functions=["bf256_encode_w", "bf256_init", "bf256_o128_launch", "bf256_o_launch", "bf256_qkv_launch"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
    verbose=False,
)
_bf256_ext = _LvExt(**_BF256_KW) if "_LvExt" in globals() else load_inline(**_BF256_KW)
_BF256_EN_O = True
_BF256_EN_O128 = True
_BF256_EN_QKV = True


def prepare(weights):
    state = _bf256_prev.prepare(weights)
    _bf256_ext.bf256_init()
    if _BF256_EN_O:
        wo = weights.get("o")
        if wo is not None and wo.is_cuda and wo.dtype == torch.bfloat16 and wo.dim() == 2 and tuple(wo.shape) == (8192, 1024):
            wto = wo.contiguous().view(128, 64, 16, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)
            state["bf256_o"] = (wto, _bf256_ext.bf256_encode_w(wto, 64))
    if _BF256_EN_QKV:
        wq = weights.get("qkv_gate")
        if wq is not None and wq.is_cuda and wq.dtype == torch.bfloat16 and wq.dim() == 2 and tuple(wq.shape) == (2304, 8192):
            wtq = wq.contiguous().view(18, 2, 64, 128, 64).permute(0, 3, 1, 2, 4).contiguous().view(-1, 64)
            state["bf256_qkv"] = (wtq, _bf256_ext.bf256_encode_w(wtq, 128))
            state["bf256_cnt"] = torch.zeros(32, dtype=torch.int32, device=wq.device)
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    layer = cfg["layer"]
    if _BF256_EN_QKV and layer == "qkv_gate" and 145 <= cfg["m"] <= 256 and cfg["n"] == 2304 and cfg["k"] == 8192:
        pq = state.get("bf256_qkv")
        x = data["x"]
        m = cfg["m"]
        if (pq is not None and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
                and tuple(x.shape) == (m, 8192) and x.data_ptr() % 16 == 0):
            out = torch.empty((m, 2304), dtype=torch.bfloat16, device=x.device)
            _bf256_ext.bf256_qkv_launch(x, pq[1], out, state["bf256_cnt"])
            return out
    elif _BF256_EN_O and _BF256_EN_O128 and layer == "o" and 103 <= cfg["m"] <= 128 and cfg["n"] == 8192 and cfg["k"] == 1024:
        po = state.get("bf256_o")
        x = data["x"]
        m = cfg["m"]
        if (po is not None and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
                and tuple(x.shape) == (m, 1024) and x.data_ptr() % 16 == 0):
            out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
            _bf256_ext.bf256_o128_launch(x, po[1], out)
            return out
    elif _BF256_EN_O and layer == "o" and 240 <= cfg["m"] <= 256 and cfg["n"] == 8192 and cfg["k"] == 1024:
        po = state.get("bf256_o")
        x = data["x"]
        m = cfg["m"]
        if (po is not None and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
                and tuple(x.shape) == (m, 1024) and x.data_ptr() % 16 == 0):
            out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
            _bf256_ext.bf256_o_launch(x, po[1], out)
            return out
    return _bf256_prev.kernel_fn(data, state)


def _lv_join():
    # [layer-verify] the import ends when every threaded build is done; the proxies become the extension modules
    for f_ in _LV_FUTS:
        f_.result()
    for k_, v_ in list(globals().items()):
        if isinstance(v_, _LvExt):
            globals()[k_] = v_._f.result()


_lv_join()


# ===================================================================================================
# [proj-def] nearby-shape dispatch (pb/pd_mk_e.py; LOG "[proj-def] nearby-shape audit"): no device code. The m windows below lost to
#   the baseline's own dispatch in a same-process A/B (pb/pd_xover.py, judge protocol) and run it again (_mm on the weight as given):
#   qkv_gate / pooler 33..64 (pj_gemm 128-bucket, 0.51-0.67x), o 65..102 (ok_k), unpooler 65..96 (m128w 12-bit), qkv_gate 232..238
#   (pinned cuBLASLt). Router m 257..512 runs rwg_k on balanced chunks of <= 256 rows (every chunk > 128 rows: cfg 4, <= 128 CTAs;
#   the tile counters are per-call generations, so chunks reuse them in stream order). Pooler m 161..192 runs the lt layer's pinned
#   pooler config (lt_check per m at prepare; lt won every m of the window in two same-process sweeps, lost at 129..160 / 193..207).
#   Everything else falls through unchanged.
import types as _pe_types

_pe_prev = _pe_types.SimpleNamespace(prepare=prepare, kernel_fn=kernel_fn)
_PE_MM = {'qkv_gate': ((33, 64),), 'pooler': ((33, 64),), 'o': ((65, 102),), 'unpooler': ((65, 96),)}   # layer -> m windows
_PE_RT = (257, 512)
_PE_LT = ('pooler', 161, 192)


def prepare(weights):
    state = _pe_prev.prepare(weights)
    lt = state.get("lv_lt")
    r = lt["routes"].get(_PE_LT[0]) if lt is not None else None
    if r is not None:
        ms, need = set(), 0
        try:
            for m in range(_PE_LT[1], _PE_LT[2] + 1):
                ws = _lt_ext.lt_check(m, r[3], r[4], r[0], r[1])
                if ws >= 0:
                    ms.add(m)
                    need = max(need, ws)
        except Exception:   # any cuBLASLt problem: no extra lt shapes
            ms = set()
        if ms:
            ws = lt["ws"] if need <= lt["ws"].numel() else torch.empty(need, dtype=torch.uint8, device="cuda")
            state["pe_lt"] = (frozenset(ms), ws)
    torch.cuda.synchronize()
    return state


def _pe_router(x, state, m):
    pk = state.get("rt_wg")
    if not (pk is not None and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[0] == m and x.shape[1] == 8192
            and x.is_contiguous() and x.data_ptr() % 16 == 0):
        return None
    cid = _RT_WG[256][0]
    nch = (m + 255) // 256
    csz = (m + nch - 1) // nch
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    for s0 in range(0, m, csz):
        _rt_ext.rt_wg(x[s0:s0 + csz], pk, out[s0:s0 + csz], state["rt_cnt"][cid * _RT_CNT:(cid + 1) * _RT_CNT], cid)
    return out


def kernel_fn(data, state):
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    win = _PE_MM.get(layer)
    if win is not None and any(lo <= m <= hi for lo, hi in win):
        w = state.get(layer)
        x = data["x"]
        if (w is not None and w.dim() == 2 and w.shape[1] == k and n <= w.shape[0] and x.dim() == 2 and x.shape[0] == m
                and x.shape[1] == k):
            return _mm(x, w[:n])
    elif layer == "router" and _PE_RT[0] <= m <= _PE_RT[1] and n == 256 and k == 8192:
        out = _pe_router(data["x"], state, m)
        if out is not None:
            return out
    elif layer == _PE_LT[0] and m in state.get("pe_lt", ((),))[0]:
        r = state["lv_lt"]["routes"][layer]
        x = data["x"]
        if (n == r[3] and k == r[4] and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[0] == m and x.shape[1] == k
                and x.is_contiguous() and x.data_ptr() % 16 == 0):
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _lt_ext.lt_run(x, r[2], out, r[0], r[1], state["pe_lt"][1])
            return out
    return _pe_prev.kernel_fn(data, state)
