# okc: problem=muse_attention_decode
# d1s FX tail diet on D1KR (session 3)
"""Fused FP8 paged decode attention for sm_90a.

Three kernels chained with programmatic dependent launch:
  1. prologue: per-head RMSNorm of q and k, interleaved RoPE (sliding layers), FP8 E4M3 query,
     the new K/V rows written into the FP8 cache.
  2. split-KV attention: the tokens every request attends over are concatenated and cut into
     equal contiguous ranges, one per CTA (merge-path), so length skew never idles SMs. Each
     CTA streams page-table entries and 64-token K/V tiles of a KV-head pair with cp.async into
     swizzled smem rings, does QK^T and PV with f16 mma.sync (the E4M3 query, keys and values
     are converted exactly to f16 in registers; FP8 mma.sync is emulated on sm_90), an online
     softmax, and writes one unnormalized partial per request it touches. The grid is one wave.
  3. combine: merges each row's partials, then RMSNorm x sigmoid(gate) to BF16.
Decode steps (q_len 1) run 2 with the mma operands swapped (attn_dec_kernel): keys fill the mma's M
side and the 8 query heads of a KV head its N side, so no row is padding. On sliding layers (up to 64
requests x head pairs) it runs as one 8- or 16-CTA cluster per request that merges its partials through
distributed shared memory and writes the output, with no combine kernel.
Verify blocks on full layers use an FP8-wgmma variant of 2 (attn_wg_kernel); at page size 1 a
warp-specialized one (attn_ws_kernel: a producer warpgroup gathers, four consumer warpgroups take
alternating tiles and write two partials per head). Sliding-layer blocks of 2
to 8 tokens run everything in one kernel, attn_sl1_kernel: a thread-block cluster of one-KV-head CTAs per
(request, KV head) splits the window, and the partials merge through distributed shared memory.
Sliding decode steps past 16 one-head clusters run attn_sd2_kernel, the same design with both KV heads of
a pair per CTA, so each gather instruction covers whole 128-byte K/V rows.
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


CUDA_SRC = r"""
#ifndef W2J
#define W2J 1
#endif
#ifndef PTV4
#define PTV4 1
#endif
#ifndef OFF32
#define OFF32 1  // attn_ws gather: row addresses as a 32-bit offset from a block-uniform base (pools under 4 GB)
#endif
#ifndef RINGC
#define RINGC 1
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#ifndef DWRITER
#define DWRITER 1
#endif
#ifndef M8MERGE
#define M8MERGE 1
#endif
#define DEVI __device__ __forceinline__
#define MAXSEG 128
#ifndef PMERGE
#define PMERGE 1
#endif
#ifndef LZT_WS
#define LZT_WS 16384.f
#endif
static_assert(LZT_WS <= 16384.f);
#ifndef LZT_SL
#define LZT_SL 16384.f
#endif
static_assert(LZT_SL <= 16384.f);
#ifndef LZH_WS
#define LZH_WS 6.f
#endif
static_assert(LZH_WS >= 0.f && LZH_WS <= 8.f);
#ifndef LZH_SL
#define LZH_SL 3.f
#endif
static_assert(LZH_SL >= 0.f && LZH_SL <= 8.f);
#ifndef WSSKIP
#define WSSKIP 1
#endif
#ifndef DTS
#define DTS 2
#endif
#ifndef SLCL
#define SLCL 64
#endif
#ifndef SLCL16
#define SLCL16 16
#endif
#ifndef SAM3
#define SAM3 1
#endif
#ifndef SAM2
#define SAM2 1
#endif
#ifndef SAM
#define SAM 1
#endif
#ifndef QDIST
#define QDIST 1
#endif
#ifndef CMRG
#define CMRG 1
#endif
#ifndef FUSEDEC
#define FUSEDEC 1  // full-layer decode, one request: no prologue kernel
#endif
#ifndef WSPEN
#define WSPEN 640
#endif
#ifndef B1SCHED
#define B1SCHED 1  // attn_dec: one-request schedule by thread 0
#endif
#ifndef STB1
#define STB1 1  // decode-1 full: static split of the page table (page-table loads before the cache length)
#endif
#ifndef LASTQ
#define LASTQ 2  // STB1: the last CTA (it also makes the new token's K/V) takes LASTQ quarters of a share
#endif
#ifndef TAL
#define TAL 1  // STB1: tile-aligned split (whole 64-key tiles per CTA)
#endif
#ifndef D1POL
#define D1POL 1  // decode-1 full CTA count: 0 whole CTAs per SM, 1 four tiles on two per SM and three past them, 2 four tiles each
#endif
#ifndef TALW
#define TALW 1  // attn_ws one-request schedule: whole 64-key tiles per CTA
#endif
#ifndef CMBCL
#define CMBCL 4  // decode-1 full rows (ALLC): a cluster of CMBCL combine CTAs per row
#endif
#ifndef CMB3
#define CMB3 1  // decode-1 full rows (ALLC): all of a warp's partial loads in flight at once
#endif
#ifndef CMB3K
#define CMB3K 24
#endif
#ifndef SCSHADOW
#define SCSHADOW 1
#endif
#ifndef QDL1
#define QDL1 1  // attn_sl1 at q_len 1 preps its queries locally (no QDIST hand-off)
#endif
#ifndef SELFL
#define SELFL 1  // sl1 push merge: a rank's partials of its own rows by st.shared, not st.async to itself
#endif
#ifndef SWAPD
#define SWAPD 0
#endif
#ifndef SWAP2
#define SWAP2 1
#endif
#ifndef LZT_SW
#define LZT_SW 16384.f
#endif
#ifndef SD2VRS
#define SD2VRS 1  // sd2 SWAP2: E4M3 PV, V^T from the stage into registers (ldmatrix.trans), P^T as E4M3
#ifndef SD2KVS
#define SD2KVS 1  // sd2 d16s (ER): K and V on separate stage barriers, softmax before V lands
#endif
#ifndef SD2WG
#define SD2WG 4  // sd2 d16s: consumer warpgroups per CTA (0: the CL11 single-warpgroup instance)
#endif
#endif
static_assert(LZT_SW <= 16384.f);
#ifndef DSTAGES_NC
#define DSTAGES_NC 2
#endif
#ifndef DSTAGES
#define DSTAGES 3
#endif
#ifndef WSTAGES
#define WSTAGES 4
#endif
#ifndef GSTAGES
#define GSTAGES 4
#endif
#ifndef VSTAGES
#define VSTAGES 6
#endif

#ifdef INSTR
__device__ unsigned long long g_dbg[132 * 20 * 8];
#define TSTAMP(v) unsigned v = (unsigned)clock();
#define ACC(i, a, b) acc[i] += (b) - (a);
#else
#define TSTAMP(v)
#define ACC(i, a, b)
#endif
DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEVI void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
// for (i = t0; i < lim; i += STEP) with t0 in [0, STEP) and lim <= MAXN known at compile time (MAXN > 0):
// a fixed trip count and predicates, so it compiles to straight-line code; MAXN == 0 keeps the generic loop
template <int MAXN, int STEP, typename F> DEVI void floop(int t0, int lim, F f) {
  if constexpr (MAXN > 0) {
#pragma unroll
    for (int it = 0; it < (MAXN + STEP - 1) / STEP; it++)
      if (t0 + STEP * it < lim) f(t0 + STEP * it);
  } else {
    for (int i = t0; i < lim; i += STEP) f(i);
  }
}

DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma_fp8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t e4m3x2_to_f16x2(uint32_t v) {
  uint32_t r;
  uint16_t h = (uint16_t)v;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h));
  return r;
}
DEVI uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %1, %2;\n" : "=r"(r) : "r"(a), "r"(sel));
  return r;
}
DEVI uint32_t pack_f16(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// RoPE sin and cos of an fp32 angle at full fp32 accuracy (no hardware approximation), as CUDA's sincosf
// computes them: the quadrant reduction x - k pi/2 by a three-part FMA Cody-Waite split for |x| < 105615 (the
// range where it is exact enough; larger angles take the fp64 reduction behind a branch, inline: a call in
// the sl1 kernels cost verify 16 sliding 7%), then the minimax
// polynomials for sin and cos on |r| <= pi/4 in fp32 FMAs (Cephes sinf/cosf, about 1 ulp).
DEVI void sc_poly(float rf, int q, float* s, float* c) {
  const float z = rf * rf;
  const float ps = fmaf(fmaf(-1.95152959e-4f, z, 8.33216087e-3f), z, -1.66666546e-1f);
  const float sn = fmaf(ps * z, rf, rf);
  const float pc = fmaf(fmaf(2.44331571e-5f, z, -1.38873163e-3f), z, 4.16666457e-2f);
  const float cn = fmaf(fmaf(pc, z, -0.5f), z, 1.0f);
  const float S = (q & 1) ? cn : sn, C = (q & 1) ? sn : cn;
  *s = (q & 2) ? -S : S;
  *c = ((q + 1) & 2) ? -C : C;
}
DEVI float2 rope_red64(float x) {
  const double xd = (double)x;
  const double kd = rint(xd * 0.63661977236758134308);
  double r = fma(-kd, 1.5707963267948965580, xd);
  r = fma(-kd, 6.1232339957367658e-17, r);
  return make_float2((float)r, __int_as_float((int)(long long)kd));
}
DEVI void rope_sc(float x, float* s, float* c) {
  const float j = fmaf(x, 0.636619772f, 12582912.0f);
  int q = __float_as_int(j);
  const float k = j - 12582912.0f;
  float r = fmaf(-k, 1.5707963705062866f, x);
  r = fmaf(-k, -4.371138828673793e-08f, r);
  r = fmaf(-k, -1.7151245100058819e-15f, r);
  if (!(fabsf(x) < 105615.f)) {
    const float2 rq = rope_red64(x);
    r = rq.x;
    q = __float_as_int(rq.y);
  }
  sc_poly(r, q, s, c);
}
// 1 / p to within half an ulp: the hardware reciprocal refined by one Newton step (p normal, as theta^(i/32) is)
DEVI float rcp_nr(float p) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(p));
  return fmaf(fmaf(-p, r, 1.0f), r, r);
}
DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// sl1 FP32 push-merge layout: column 8 j + 2 t4 (+1) of a row at float 16 t4 + 2 j (+1), so each thread's 16
// values of a row are one 64-B run (four v4 stores)
// M8 merge: thread s8 of a row holds dim pairs q = 0..3 at column m8col(s8, q) (FP32: 32 B at 32 s8)
DEVI int m8col(int s8, int q) {
  return 16 * (s8 >> 1) + 4 * (s8 & 1) + 8 * (q & 1) + 2 * (q >> 1);
}
DEVI int f32pos(int col) { return 16 * ((col >> 1) & 3) + 2 * (col >> 3) + (col & 1); }
// swizzled FP32 slot layout (bank-conflict-free pushes): logical 16-B chunk 4 (j >> 1) + t4 of column 8 j + 2 t4 (+1)
// holds j even/odd at +0/+2; the chunk index is XORed with 4 on odd slots
DEVI int f32p(int slot, int col) {
  const int j = col >> 3, t4 = (col >> 1) & 3;
  return slot * 64 + 4 * ((4 * (j >> 1) + t4) ^ (4 * (slot & 1))) + 2 * (j & 1) + (col & 1);
}
DEVI float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Tokens request b attends over: [start, cs) where cs = cache_seqlens[b].
DEVI void req_range(const int* cache_seqlens, int b, int L, int window, int& start, int& cs) {
  cs = cache_seqlens[b];
  int p0 = cs - L;
  start = window > 0 ? max(0, p0 - window + 1) : 0;
}

// ---------------------------------------------------------------------------------------------
// 1. prologue
__global__ void __launch_bounds__(256) prologue_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, uint8_t* __restrict__ q8,
    int Hq, int Hkv, float theta, float4* __restrict__ zbuf = nullptr, int nz4 = 0) {
  pdl_launch();
  // REDM: the attention's additive accumulator starts at zero
  for (int i = (blockIdx.y * gridDim.x + blockIdx.x) * 256 + threadIdx.x; i < nz4; i += gridDim.x * gridDim.y * 256)
    zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  const int t = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.x * 8 + warp;
  if (h >= Hq + Hkv) return;
  const int W = (2 * Hq + 2 * Hkv) * 64;
  const __nv_bfloat16* row = qkv + (int64_t)t * W;
  const int off = h * 64;  // q heads then k heads, contiguous
  __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(row + off + 2 * lane);
  float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
  float ss = warp_sum(x0 * x0 + x1 * x1);
  float r = rsqrtf(ss / 64.f + 1e-5f);
  x0 *= r;
  x1 *= r;
  if (theta > 0.f) {
    float pos = (float)positions[t];
    float inv = rcp_nr(powf(theta, (float)(2 * lane) / 64.0f));
    float ang = pos * inv;
    float sn, cs;
    rope_sc(ang, &sn, &cs);
    float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
    x0 = y0;
    x1 = y1;
  }
  if (h < Hq) {
    __nv_fp8x2_storage_t p = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<__nv_fp8x2_storage_t*>(q8 + ((int64_t)t * Hq + h) * 64 + 2 * lane) = p;
  } else {
    const int kh = h - Hq;
    const int64_t loc = cache_loc[t];
    const float ks = k_scale[0], vs = v_scale[0];
    __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(x0 / ks, x1 / ks), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + (loc * Hkv + kh) * 64 + 2 * lane) = pk;
    __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(row + (Hq + Hkv + kh) * 64 + 2 * lane);
    float v0 = __bfloat162float(v2.x) / vs, v1 = __bfloat162float(v2.y) / vs;
    __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + (loc * Hkv + kh) * 64 + 2 * lane) = pv;
  }
}

// PSM (WSDEC): the same work from at most one 128-thread CTA per SM, each warp looping over (token, head) rows.
// attn_ws holds 640 x 96 registers, so a 256-thread prologue CTA keeps attn_ws's CTA off its SM until it exits;
// a 128-thread one (24 registers) fits beside it.
__global__ void __launch_bounds__(128) prologue_s_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, uint8_t* __restrict__ q8,
    int Hq, int Hkv, float theta, float4* __restrict__ zbuf, int nz4, int T) {
  pdl_launch();
  for (int i = blockIdx.x * 128 + threadIdx.x; i < nz4; i += gridDim.x * 128)
    zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int NH = Hq + Hkv, W = (2 * Hq + 2 * Hkv) * 64;
  for (int it = blockIdx.x * 4 + warp; it < T * NH; it += gridDim.x * 4) {
    const int t = it / NH, h = it - t * NH;
    const __nv_bfloat16* row = qkv + (int64_t)t * W;
    __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(row + h * 64 + 2 * lane);
    float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
    float ss = warp_sum(x0 * x0 + x1 * x1);
    float r = rsqrtf(ss / 64.f + 1e-5f);
    x0 *= r;
    x1 *= r;
    if (theta > 0.f) {
      float pos = (float)positions[t];
      float inv = rcp_nr(powf(theta, (float)(2 * lane) / 64.0f));
      float ang = pos * inv;
      float sn, cs;
      rope_sc(ang, &sn, &cs);
      float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
      x0 = y0;
      x1 = y1;
    }
    if (h < Hq) {
      __nv_fp8x2_storage_t p = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<__nv_fp8x2_storage_t*>(q8 + ((int64_t)t * Hq + h) * 64 + 2 * lane) = p;
    } else {
      const int kh = h - Hq;
      const int64_t loc = cache_loc[t];
      const float ks = k_scale[0], vs = v_scale[0];
      __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(x0 / ks, x1 / ks), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + (loc * Hkv + kh) * 64 + 2 * lane) = pk;
      __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(row + (Hq + Hkv + kh) * 64 + 2 * lane);
      float v0 = __bfloat162float(v2.x) / vs, v1 = __bfloat162float(v2.y) / vs;
      __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + (loc * Hkv + kh) * 64 + 2 * lane) = pv;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// 2. split-KV attention.
// Grid (NC, Hkv/2). A CTA owns a contiguous range of the concatenated attended tokens and a
// KV-head pair. Warps: hh (2 heads) x mg (MTH/MT row groups) x ts (TS token halves).
template <int MT, int MTH, int TS, int STAGES>
__global__ void __launch_bounds__(2 * (MTH / MT) * TS * 32, 1) attn_kernel(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    float* __restrict__ part_o, float2* __restrict__ part_ml,
    int B, int L, int Hq, int Hkv, int ps, int maxp, int window, int NC, float scale_log2_base) {
  constexpr int NMG = MTH / MT;
  constexpr int NW = 2 * NMG * TS;
  constexpr int TOKW = 64 / TS;  // tokens of each tile one warp handles
  constexpr int NTW = TOKW / 8;
  constexpr int NT = NW * 32;
  constexpr int RP = MTH * 16;
  constexpr int RSTEP = NT / 8;
  constexpr int NR = 64 / RSTEP;
  constexpr int NACC = MT * 32 + MT * 4;
  constexpr int STAGE_BYTES = 16384;

  extern __shared__ __align__(128) uint8_t smem[];
  float* mbuf = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES);  // [NW/TS pairs][NACC][32]
  __shared__ int s_b[MAXSEG], s_t0[MAXSEG], s_t1[MAXSEG], s_tbeg[MAXSEG], s_tend[MAXSEG], s_st[MAXSEG], s_p0[MAXSEG];
  __shared__ int s_nseg, s_ntiles;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, hp = blockIdx.y;
  const int R = 8 * L;

  // ---- schedule (reads only inputs, so it runs before the dependency wait)
  if (warp == 0) {
    long long T = 0;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0;
      if (b < B) { int st, cs; req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
#pragma unroll
      for (int o = 16; o; o >>= 1) len += __shfl_xor_sync(0xffffffffu, len, o);
      T += len;
    }
    // 32-bit split when (c + 1) * T fits: the 64-bit division is a ~100-instruction subroutine
    long long g0, g1;
    if (T < (1LL << 23) && NC <= 512) {
      g0 = (long long)((unsigned)c * (unsigned)T / (unsigned)NC);
      g1 = (long long)((unsigned)(c + 1) * (unsigned)T / (unsigned)NC);
    } else {
      g0 = (long long)c * T / NC;
      g1 = (long long)(c + 1) * T / NC;
    }
    long long carry = 0;
    int nseg = 0, tiles = 0;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0, st = 0, cs = 0;
      if (b < B) { req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
      int incl = len;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
      long long E = carry + incl, S = E - len;
      bool ov = (b < B) && (g0 < E) && (g1 > S);
      int t0 = 0, t1 = 0, nt = 0;
      if (ov) {
        t0 = (int)(max(g0, S) - S);
        t1 = (int)(min(g1, E) - S);
        nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      }
      unsigned m = __ballot_sync(0xffffffffu, ov);
      int idx = nseg + __popc(m & ((1u << lane) - 1));
      int tincl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, tincl, o); if (lane >= o) tincl += v; }
      if (ov && idx < MAXSEG) {
        s_b[idx] = b; s_t0[idx] = t0; s_t1[idx] = t1; s_st[idx] = st; s_p0[idx] = cs - L;
        s_tbeg[idx] = tiles + tincl - nt; s_tend[idx] = tiles + tincl;
      }
      nseg += __popc(m);
      tiles += __shfl_sync(0xffffffffu, tincl, 31);
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) { s_nseg = min(nseg, MAXSEG); s_ntiles = tiles; }
  }
  __syncthreads();
  const int nseg = s_nseg, ntiles = s_ntiles;
  const int rowstride = Hkv * 64;
  const float scale_log2 = scale_log2_base * k_scale[0];

  pdl_wait();

  // ---- producer: page-table entries stream through an smem ring PTS tiles deep, STAGES tiles
  // ahead of the K/V gathers, so a gather never waits on its row index.
  constexpr int PTS = 2 * STAGES;
  int* s_pt = reinterpret_cast<int*>(smem + STAGES * STAGE_BYTES + (TS > 1 ? NW / TS : 0) * NACC * 32 * 4);
  const int chunk = tid & 7, rbase = tid >> 3;
  int pt_seg = 0, kv_seg = 0;
  auto issue_pt = [&](int kt) {
    if (kt >= ntiles) return;
    while (kt >= s_tend[pt_seg]) pt_seg++;
    if (tid < 64) {
      const int b = s_b[pt_seg], st = s_st[pt_seg];
      const int lbase = s_t0[pt_seg] + (kt - s_tbeg[pt_seg]) * 64;
      const int cnt = min(64, s_t1[pt_seg] - lbase);
      if (tid < cnt) {
        int kp = st + lbase + tid;
        cp_async4(smem_u32(s_pt + (kt % PTS) * 64 + tid), page_table + (int64_t)b * maxp + (ps == 1 ? kp : kp / ps));
      }
    }
  };
  auto issue_kv = [&](int kt) {
    if (kt >= ntiles) return;
    while (kt >= s_tend[kv_seg]) kv_seg++;
    const int st = s_st[kv_seg];
    const int lbase = s_t0[kv_seg] + (kt - s_tbeg[kv_seg]) * 64;
    const int cnt = min(64, s_t1[kv_seg] - lbase);
    const uint32_t kb = smem_u32(smem + (kt % STAGES) * STAGE_BYTES);
    const int* pt = s_pt + (kt % PTS) * 64;
#pragma unroll
    for (int i = 0; i < NR; i++) {
      int r = rbase + i * RSTEP;
      uint32_t dst = kb + r * 128 + ((chunk ^ (r & 7)) << 4);
      bool ok = r < cnt;
      int64_t off = 0;
      if (ok) {
        int kp = st + lbase + r;
        int row = ps == 1 ? pt[r] : pt[r] * ps + kp % ps;
        off = (int64_t)row * rowstride + hp * 128 + chunk * 16;
      }
      cp_async16(dst, k_cache + off, ok ? 16 : 0);
      cp_async16(dst + 8192, v_cache + off, ok ? 16 : 0);
    }
  };

  // ---- consumer state
  const int g = lane >> 2, t4 = lane & 3;
  const int ts = warp % TS, mg = (warp / TS) % NMG, hh = warp / (TS * NMG);
  const int kvh = hp * 2 + hh;
  uint32_t qa[MT][4][4];
  float o[MT][4][2][4];
  float m_r[MT][2], l_r[MT][2];
  int cseg = 0;

  auto reset = [&](int seg) {
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
      for (int cc = 0; cc < 4; cc++)
#pragma unroll
        for (int p = 0; p < 2; p++)
#pragma unroll
          for (int e = 0; e < 4; e++) o[mt][cc][p][e] = 0.f;
      m_r[mt][0] = m_r[mt][1] = -INFINITY;
      l_r[mt][0] = l_r[mt][1] = 0.f;
    }
    if (seg < nseg) {
      const int b = s_b[seg];
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          int r = (mg * MT + mt) * 16 + g + hr * 8;
          int j = r >> 3, gi = r & 7;
          const uint8_t* qp = q8 + (((int64_t)(b * L + j) * Hq) + kvh * 8 + gi) * 64 + 4 * t4;
#pragma unroll
          for (int ks = 0; ks < 2; ks++) {
            uint32_t lo = 0, hi = 0;
            if (r < R) {
              lo = *reinterpret_cast<const uint32_t*>(qp + ks * 32);
              hi = *reinterpret_cast<const uint32_t*>(qp + ks * 32 + 16);
            }
            // f16 A fragments; within each 16-d chunk, mma k (2t, 2t+1) is d (4t, 4t+1) and
            // k (2t+8, 2t+9) is d (4t+2, 4t+3), matching the K fragments ldmatrix gives.
            qa[mt][2 * ks][hr] = e4m3x2_to_f16x2(lo);
            qa[mt][2 * ks][2 + hr] = e4m3x2_to_f16x2(lo >> 16);
            qa[mt][2 * ks + 1][hr] = e4m3x2_to_f16x2(hi);
            qa[mt][2 * ks + 1][2 + hr] = e4m3x2_to_f16x2(hi >> 16);
          }
        }
    }
  };

  auto finalize = [&](int seg) {
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        float l = l_r[mt][hr];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        l_r[mt][hr] = l;
      }
    float* mb = mbuf + (warp / TS) * NACC * 32 + lane;
    if (TS == 2 && ts == 1) {
      int k = 0;
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int cc = 0; cc < 4; cc++)
#pragma unroll
          for (int p = 0; p < 2; p++)
#pragma unroll
            for (int e = 0; e < 4; e++) mb[(k++) * 32] = o[mt][cc][p][e];
        mb[(k++) * 32] = m_r[mt][0]; mb[(k++) * 32] = m_r[mt][1];
        mb[(k++) * 32] = l_r[mt][0]; mb[(k++) * 32] = l_r[mt][1];
      }
    }
    if (TS == 2) __syncthreads();
    if (ts == 0) {
      if (TS == 2) {
        int k = 0;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          float o1[4][2][4];
#pragma unroll
          for (int cc = 0; cc < 4; cc++)
#pragma unroll
            for (int p = 0; p < 2; p++)
#pragma unroll
              for (int e = 0; e < 4; e++) o1[cc][p][e] = mb[(k++) * 32];
          float m1[2], l1[2];
          m1[0] = mb[(k++) * 32]; m1[1] = mb[(k++) * 32];
          l1[0] = mb[(k++) * 32]; l1[1] = mb[(k++) * 32];
#pragma unroll
          for (int hr = 0; hr < 2; hr++) {
            float ms = fmaxf(m_r[mt][hr], m1[hr]);
            float bs = ms == -INFINITY ? 0.f : ms;
            float f0 = exp2f(m_r[mt][hr] - bs), f1 = exp2f(m1[hr] - bs);
            m_r[mt][hr] = ms;
            l_r[mt][hr] = l_r[mt][hr] * f0 + l1[hr] * f1;
#pragma unroll
            for (int cc = 0; cc < 4; cc++)
#pragma unroll
              for (int p = 0; p < 2; p++)
#pragma unroll
                for (int e = 0; e < 2; e++)
                  o[mt][cc][p][hr * 2 + e] = o[mt][cc][p][hr * 2 + e] * f0 + o1[cc][p][hr * 2 + e] * f1;
          }
        }
      }
      const int b = seg < nseg ? s_b[seg] : 0;
      const int64_t slotbase = ((int64_t)hp * (NC + B) + c + b) * (2 * RP) + hh * RP;
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          int r = (mg * MT + mt) * 16 + g + hr * 8;
          if (r < R) {
            float* dst = part_o + (slotbase + r) * 64 + 4 * t4;
#pragma unroll
            for (int cc = 0; cc < 4; cc++) {
              float4 v = make_float4(o[mt][cc][0][hr * 2], o[mt][cc][1][hr * 2], o[mt][cc][0][hr * 2 + 1],
                                     o[mt][cc][1][hr * 2 + 1]);
              *reinterpret_cast<float4*>(dst + cc * 16) = v;
            }
            if (t4 == 0) part_ml[slotbase + r] = make_float2(m_r[mt][hr], l_r[mt][hr]);
          }
        }
    }
    if (TS == 2) __syncthreads();
  };

  // ---- pipeline
  for (int s = 0; s < 2 * STAGES - 1; s++) issue_pt(s);
  cp_commit();
  reset(0);
  cp_wait<0>();
  __syncthreads();
#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) {
    issue_kv(s);
    cp_commit();
  }

  for (int kt = 0; kt < ntiles; kt++) {
    issue_kv(kt + STAGES - 1);
    issue_pt(kt + 2 * STAGES - 1);
    cp_commit();
    cp_wait<STAGES - 1>();
    __syncthreads();

    while (kt >= s_tend[cseg]) {
      finalize(cseg);
      cseg++;
      reset(cseg);
    }
    const int st = s_st[cseg], p0 = s_p0[cseg];
    const int lbase = s_t0[cseg] + (kt - s_tbeg[cseg]) * 64;
    const int cnt = min(64, s_t1[cseg] - lbase);
    const int kfirst = st + lbase;
    const bool need_mask = cnt < 64 || (kfirst + cnt - 1 > p0) || (window > 0 && kfirst < p0 + L - window);

    const uint32_t kb = smem_u32(smem + (kt % STAGES) * STAGE_BYTES);
    const uint32_t vb = kb + 8192;
    float s[MT][NTW][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int nt = 0; nt < NTW; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) s[mt][nt][e] = 0.f;
#pragma unroll
    for (int nt = 0; nt < NTW; nt++) {
      int row = ts * TOKW + nt * 8 + (lane & 7);
      int ch = hh * 4 + (lane >> 3);
      uint32_t k0, k1, k2, k3;
      ldsm_x4(kb + row * 128 + ((ch ^ (row & 7)) << 4), k0, k1, k2, k3);
      const uint32_t kh[8] = {e4m3x2_to_f16x2(k0), e4m3x2_to_f16x2(k0 >> 16), e4m3x2_to_f16x2(k1),
                              e4m3x2_to_f16x2(k1 >> 16), e4m3x2_to_f16x2(k2), e4m3x2_to_f16x2(k2 >> 16),
                              e4m3x2_to_f16x2(k3), e4m3x2_to_f16x2(k3 >> 16)};
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        mma_f16(s[mt][nt], qa[mt][0], kh[0], kh[1]);
        mma_f16(s[mt][nt], qa[mt][1], kh[2], kh[3]);
        mma_f16(s[mt][nt], qa[mt][2], kh[4], kh[5]);
        mma_f16(s[mt][nt], qa[mt][3], kh[6], kh[7]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int nt = 0; nt < NTW; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) s[mt][nt][e] *= scale_log2;
    if (need_mask) {
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          int r = (mg * MT + mt) * 16 + g + hr * 8;
          int j = min(r >> 3, L - 1);
          int pj = p0 + j;
#pragma unroll
          for (int nt = 0; nt < NTW; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              int col = ts * TOKW + nt * 8 + 2 * t4 + e;
              int kp = kfirst + col;
              bool ok = col < cnt && kp <= pj && (window <= 0 || kp > pj - window);
              if (!ok) s[mt][nt][hr * 2 + e] = -INFINITY;
            }
        }
    }
    // online softmax
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < NTW; nt++) mx = fmaxf(mx, fmaxf(s[mt][nt][hr * 2], s[mt][nt][hr * 2 + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        float mnew = fmaxf(m_r[mt][hr], mx);
        float base = mnew == -INFINITY ? 0.f : mnew;
        float corr = ex2(m_r[mt][hr] - base);
        m_r[mt][hr] = mnew;
        float sum = 0.f;
#pragma unroll
        for (int nt = 0; nt < NTW; nt++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            float p = ex2(s[mt][nt][hr * 2 + e] - base);
            s[mt][nt][hr * 2 + e] = p;
            sum += p;
          }
        l_r[mt][hr] = l_r[mt][hr] * corr + sum;
#pragma unroll
        for (int cc = 0; cc < 4; cc++)
#pragma unroll
          for (int p = 0; p < 2; p++)
#pragma unroll
            for (int e = 0; e < 2; e++) o[mt][cc][p][hr * 2 + e] *= corr;
      }
    // PV
#pragma unroll
    for (int kk = 0; kk < NTW / 2; kk++) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        pa[mt][0] = pack_f16(s[mt][2 * kk][0], s[mt][2 * kk][1]);
        pa[mt][1] = pack_f16(s[mt][2 * kk][2], s[mt][2 * kk][3]);
        pa[mt][2] = pack_f16(s[mt][2 * kk + 1][0], s[mt][2 * kk + 1][1]);
        pa[mt][3] = pack_f16(s[mt][2 * kk + 1][2], s[mt][2 * kk + 1][3]);
      }
#pragma unroll
      for (int cp = 0; cp < 2; cp++) {
        int row = ts * TOKW + kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        int ch = hh * 4 + 2 * cp + (lane >> 4);
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vb + row * 128 + ((ch ^ (row & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          uint32_t x = prmt(cc ? r2 : r0, 0x3120), y = prmt(cc ? r3 : r1, 0x3120);
          uint32_t b0e = e4m3x2_to_f16x2(x), b0o = e4m3x2_to_f16x2(x >> 16);
          uint32_t b1e = e4m3x2_to_f16x2(y), b1o = e4m3x2_to_f16x2(y >> 16);
#pragma unroll
          for (int mt = 0; mt < MT; mt++) {
            mma_f16(o[mt][2 * cp + cc][0], pa[mt], b0e, b1e);
            mma_f16(o[mt][2 * cp + cc][1], pa[mt], b0o, b1o);
          }
        }
      }
    }
    __syncthreads();
  }
  pdl_launch();
  while (cseg < nseg) {
    finalize(cseg);
    cseg++;
    reset(cseg);
  }
}

// ---------------------------------------------------------------------------------------------
// 2a. decode steps (q_len 1): attn_kernel's schedule and gather ring with the mma operands swapped.
// S^T = K Q^T puts 16 keys on the mma's M side and a KV head's 8 query heads on N, so no row of the
// m16n8k16 tile is padding; P^T goes back to a B fragment with movmatrix, and O^T = V^T P^T. Warps:
// hh (2 heads) x ts (TS key slices of each 64-key tile).
DEVI uint32_t movm_t(uint32_t x) {
  uint32_t r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x));
  return r;
}

DEVI uint32_t dmapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI float2 dld_cluster_f2(uint32_t a) {
  float2 v;
  asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory");
  return v;
}
DEVI void dcluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

// CLU > 0: one cluster of CLU CTAs per request (sliding layers): rank r takes a contiguous share of the
// request's 64-key tiles, the CTAs' partials merge through distributed shared memory, and the cluster
// writes the RMSNorm x sigmoid(gate) output itself (no combine kernel).
// FUSE (full-layer decode step of one request, no RoPE): no prologue kernel. reset() preps the FP8 queries
// from qkv, and the CTA whose range ends at the new token makes that token's FP8 K/V rows, writes them to
// the cache and patches them into its last gathered tile (its copy of that row may be stale).
template <int TS, int STAGES, int CLU, bool FUSE = false, bool ADD = false>
__global__ void __launch_bounds__(2 * TS * 32) attn_dec_kernel(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    float* __restrict__ part_o, float2* __restrict__ part_ml,
    int B, int L, int Hq, int Hkv, int ps, int maxp, int window, int NC, float scale_log2_base,
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
    const int64_t* __restrict__ cache_loc, float* __restrict__ wacc = nullptr) {
  constexpr int NW = 2 * TS;
  constexpr int NT = NW * 32;
  constexpr int MPW = 4 / TS;  // 16-key m-tiles per warp per 64-key tile
  constexpr int RP = 16;
  constexpr int RSTEP = NT / 8;
  constexpr int NR = 64 / RSTEP;
  constexpr int NACC = 20;
  constexpr int STAGE_BYTES = 16384;

  extern __shared__ __align__(128) uint8_t smem[];
  float* mbuf = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES);  // [2][TS-1][NACC][32]
  __shared__ int s_b[MAXSEG], s_t0[MAXSEG], s_t1[MAXSEG], s_tbeg[MAXSEG], s_tend[MAXSEG], s_st[MAXSEG], s_p0[MAXSEG];
  __shared__ int s_nseg, s_ntiles, s_dep;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, hp = blockIdx.y;

  // ---- schedule (as attn_kernel)
  if (CLU > 0) {
    if (tid == 0) {
      constexpr int CLN = CLU > 0 ? CLU : 1;
      const int b = c / CLN, rank = c % CLN;
      int st, cs;
      req_range(cache_seqlens, b, L, window, st, cs);
      const int len = cs - st, nt = (len + 63) / 64;
      const int i0 = rank * nt / CLN, i1 = (rank + 1) * nt / CLN;
      s_b[0] = b; s_st[0] = st; s_p0[0] = cs - L;
      s_t0[0] = min(64 * i0, len); s_t1[0] = min(64 * i1, len);
      s_tbeg[0] = 0; s_tend[0] = i1 - i0;
      s_nseg = 1; s_ntiles = i1 - i0;
      s_dep = s_t1[0] > cs - L - st ? max(0, cs - L - st - s_t0[0]) / 64 : INT_MAX;
    }
  } else if (FUSE && B == 1 && STB1) {
    // one request, full layer: the page table's capacity split evenly over the NC CTAs, so the first
    // tiles' page-table loads go out with the cache-length load instead of after it; the length then
    // trims the range
    int csv = 0;
    if (tid == 0) csv = cache_seqlens[0];
    const int cap = maxp * ps;
    const long long wtot = 4LL * (NC - 1) + LASTQ;
#if TAL
    // tile-aligned: the last CTA takes about LASTQ quarters of a share in whole tiles, the others split the
    // remaining tiles evenly, the extra ones to the CTAs dispatched first
    int t0, t1s;
    {
      const int T = (cap + 63) / 64;
      const int Tl = NC == 1 ? T : min(T, max(1, (int)((2LL * T * LASTQ + wtot) / (2 * wtot))));
      const int R = T - Tl, n = NC - 1;
      if (c == NC - 1) { t0 = 64 * R; t1s = cap; }
      else {
        const int base = R / n, ex = R - base * n, a = c * base + min(c, ex);
        t0 = 64 * a; t1s = 64 * (a + base + (c < ex));
      }
    }
#else
    const int t0 = (int)(4LL * c * cap / wtot), t1s = c == NC - 1 ? cap : (int)(4LL * (c + 1) * cap / wtot);
#endif
    if (tid < 64) {
      int* s_pt0 = reinterpret_cast<int*>(smem + STAGES * STAGE_BYTES + 2 * (TS - 1) * NACC * 32 * 4);
#pragma unroll
      for (int kt = 0; kt < 2 * STAGES - 1; kt++) {
        const int kp = t0 + kt * 64 + tid;
        if (kp < t1s) cp_async4(smem_u32(s_pt0 + (kt % (2 * STAGES)) * 64 + tid), page_table + (ps == 1 ? kp : kp / ps));
      }
    }
    cp_commit();
    if (tid == 0) {
      const int t1 = max(t0, min(t1s, csv - L + L));
      const int nt = (t1 - t0 + 63) / 64;
      s_b[0] = 0; s_t0[0] = t0; s_t1[0] = t1; s_st[0] = 0; s_p0[0] = csv - L;
      s_tbeg[0] = 0; s_tend[0] = nt;
      s_nseg = 1;
      s_ntiles = nt;
      s_dep = INT_MAX;
    }
  } else if (B == 1 && B1SCHED) {
    // one request: its range split evenly over the NC CTAs, without the warp scans of the general case
    if (tid == 0) {
      int st, cs;
      req_range(cache_seqlens, 0, L, window, st, cs);
      const int len = cs - st;
      const int t0 = (int)((long long)c * len / NC), t1 = (int)((long long)(c + 1) * len / NC);
      const bool ov = t0 < len && t1 > 0;  // (as the general case: an empty range still writes its partial)
      const int nt = ov ? (t1 - t0 + 63) / 64 : 0;
      s_b[0] = 0; s_t0[0] = t0; s_t1[0] = t1; s_st[0] = st; s_p0[0] = cs - L;
      s_tbeg[0] = 0; s_tend[0] = nt;
      s_nseg = ov ? 1 : 0;
      s_ntiles = nt;
      s_dep = ov && nt > 0 && t1 > cs - L - st ? max(0, cs - L - st - t0) / 64 : INT_MAX;
    }
  } else if (warp == 0) {
    long long T = 0;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0;
      if (b < B) { int st, cs; req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
#pragma unroll
      for (int o = 16; o; o >>= 1) len += __shfl_xor_sync(0xffffffffu, len, o);
      T += len;
    }
    // 32-bit split when (c + 1) * T fits: the 64-bit division is a ~100-instruction subroutine
    long long g0, g1;
    if (T < (1LL << 23) && NC <= 512) {
      g0 = (long long)((unsigned)c * (unsigned)T / (unsigned)NC);
      g1 = (long long)((unsigned)(c + 1) * (unsigned)T / (unsigned)NC);
    } else {
      g0 = (long long)c * T / NC;
      g1 = (long long)(c + 1) * T / NC;
    }
    long long carry = 0;
    int nseg = 0, tiles = 0, dmin = INT_MAX;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0, st = 0, cs = 0;
      if (b < B) { req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
      int incl = len;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
      long long E = carry + incl, S = E - len;
      bool ov = (b < B) && (g0 < E) && (g1 > S);
      int t0 = 0, t1 = 0, nt = 0;
      if (ov) {
        t0 = (int)(max(g0, S) - S);
        t1 = (int)(min(g1, E) - S);
        nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      }
      unsigned m = __ballot_sync(0xffffffffu, ov);
      int idx = nseg + __popc(m & ((1u << lane) - 1));
      int tincl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, tincl, o); if (lane >= o) tincl += v; }
      if (ov && idx < MAXSEG) {
        s_b[idx] = b; s_t0[idx] = t0; s_t1[idx] = t1; s_st[idx] = st; s_p0[idx] = cs - L;
        s_tbeg[idx] = tiles + tincl - nt; s_tend[idx] = tiles + tincl;
      }
      int dep = INT_MAX;
      if (ov && nt > 0 && t1 > cs - L - st) dep = tiles + tincl - nt + max(0, cs - L - st - t0) / 64;
#pragma unroll
      for (int o = 16; o; o >>= 1) dep = min(dep, __shfl_xor_sync(0xffffffffu, dep, o));
      dmin = min(dmin, dep);
      nseg += __popc(m);
      tiles += __shfl_sync(0xffffffffu, tincl, 31);
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) { s_nseg = min(nseg, MAXSEG); s_ntiles = tiles; s_dep = dmin; }
  }
  __syncthreads();
  const int nseg = s_nseg, ntiles = s_ntiles;
  const int rowstride = Hkv * 64;
  const float scale_log2 = scale_log2_base * k_scale[0];
#ifndef DECPDL
#define DECPDL 0
#endif
  // K/V tiles before the first one holding a new key (written by the prologue) are gathered before
  // waiting for it
  const int dep_tile = DECPDL ? min(s_dep, STAGES - 1) : 0;
#ifndef DECEARLY
#define DECEARLY 1
#endif
  if (DECEARLY && CLU == 0) pdl_launch();  // the combine's CTAs can then take free SM slots and wait there

  constexpr int PTS = 2 * STAGES;
  int* s_pt = reinterpret_cast<int*>(smem + STAGES * STAGE_BYTES + 2 * (TS - 1) * NACC * 32 * 4);
  const int chunk = tid & 7, rbase = tid >> 3;
  int pt_seg = 0, kv_seg = 0;
  auto issue_pt = [&](int kt) {
    if (kt >= ntiles) return;
    while (kt >= s_tend[pt_seg]) pt_seg++;
    if (tid < 64) {
      const int b = s_b[pt_seg], st = s_st[pt_seg];
      const int lbase = s_t0[pt_seg] + (kt - s_tbeg[pt_seg]) * 64;
      const int cnt = min(64, s_t1[pt_seg] - lbase);
      if (tid < cnt) {
        int kp = st + lbase + tid;
        cp_async4(smem_u32(s_pt + ((unsigned)kt % PTS) * 64 + tid), page_table + (int64_t)b * maxp + (ps == 1 ? kp : kp / ps));
      }
    }
  };
  auto issue_kv = [&](int kt) {
    if (kt >= ntiles) return;
    while (kt >= s_tend[kv_seg]) kv_seg++;
    const int st = s_st[kv_seg];
    const int lbase = s_t0[kv_seg] + (kt - s_tbeg[kv_seg]) * 64;
    const int cnt = min(64, s_t1[kv_seg] - lbase);
    const uint32_t kb = smem_u32(smem + ((unsigned)kt % STAGES) * STAGE_BYTES);
    const int* pt = s_pt + ((unsigned)kt % PTS) * 64;
#pragma unroll
    for (int i = 0; i < NR; i++) {
      int r = rbase + i * RSTEP;
      uint32_t dst = kb + r * 128 + ((chunk ^ (r & 7)) << 4);
      bool ok = r < cnt;
      int64_t off = 0;
      if (ok) {
        int kp = st + lbase + r;
        int row = ps == 1 ? pt[r] : pt[r] * ps + kp % ps;
        off = (int64_t)row * rowstride + hp * 128 + chunk * 16;
      }
      cp_async16(dst, k_cache + off, ok ? 16 : 0);
      cp_async16(dst + 8192, v_cache + off, ok ? 16 : 0);
    }
  };

  // ---- consumer state: lane (g, t4) holds query head g's B fragments, and S^T / O^T entries for
  // keys (or dims) g, g+8 and heads 2*t4, 2*t4+1.
  const int g = lane >> 2, t4 = lane & 3;
  const int ts = warp % TS, hh = warp / TS;
  const int kvh = hp * 2 + hh;
  uint32_t qb[4][2];
  float o[4][4];
  float m_r[2], l_r[2];
  int cseg = 0;

  auto reset = [&](int seg) {
#pragma unroll
    for (int cc = 0; cc < 4; cc++)
#pragma unroll
      for (int e = 0; e < 4; e++) o[cc][e] = 0.f;
    m_r[0] = m_r[1] = -INFINITY;
    l_r[0] = l_r[1] = 0.f;
    if (FUSE && seg < nseg) {
      // the prologue's numerics: rmsnorm in fp32, then e4m3 (SATFINITE); this lane's dims 4 t4 + 16 j (+3)
      const int b = s_b[seg];
      const __nv_bfloat16* qr = qkv + (int64_t)b * ((2 * Hq + 2 * Hkv) * 64) + (kvh * 8 + g) * 64 + 4 * t4;
      float y[16], ss = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint2 u = *reinterpret_cast<const uint2*>(qr + 16 * j);
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x), c2 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
        y[4 * j] = __bfloat162float(a.x);
        y[4 * j + 1] = __bfloat162float(a.y);
        y[4 * j + 2] = __bfloat162float(c2.x);
        y[4 * j + 3] = __bfloat162float(c2.y);
#pragma unroll
        for (int e = 0; e < 4; e++) ss += y[4 * j + e] * y[4 * j + e];
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss / 64.f + 1e-5f);
      uint32_t w4[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t p01 = __nv_cvt_float2_to_fp8x2(make_float2(y[4 * j] * r, y[4 * j + 1] * r), __NV_SATFINITE, __NV_E4M3);
        const uint32_t p23 = __nv_cvt_float2_to_fp8x2(make_float2(y[4 * j + 2] * r, y[4 * j + 3] * r), __NV_SATFINITE, __NV_E4M3);
        w4[j] = p01 | (p23 << 16);
      }
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        const uint32_t lo = w4[2 * ks], hi = w4[2 * ks + 1];
        qb[2 * ks][0] = e4m3x2_to_f16x2(lo);
        qb[2 * ks][1] = e4m3x2_to_f16x2(lo >> 16);
        qb[2 * ks + 1][0] = e4m3x2_to_f16x2(hi);
        qb[2 * ks + 1][1] = e4m3x2_to_f16x2(hi >> 16);
      }
    } else if (seg < nseg) {
      const int b = s_b[seg];
      const uint8_t* qp = q8 + ((int64_t)b * Hq + kvh * 8 + g) * 64 + 4 * t4;
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        uint32_t lo = *reinterpret_cast<const uint32_t*>(qp + ks * 32);
        uint32_t hi = *reinterpret_cast<const uint32_t*>(qp + ks * 32 + 16);
        // within each 16-d chunk, mma k (2t, 2t+1) is d (4t, 4t+1) and k (2t+8, 2t+9) is d (4t+2, 4t+3)
        qb[2 * ks][0] = e4m3x2_to_f16x2(lo);
        qb[2 * ks][1] = e4m3x2_to_f16x2(lo >> 16);
        qb[2 * ks + 1][0] = e4m3x2_to_f16x2(hi);
        qb[2 * ks + 1][1] = e4m3x2_to_f16x2(hi >> 16);
      }
    }
  };

  auto finalize = [&](int seg) {
#pragma unroll
    for (int hc = 0; hc < 2; hc++) {
      float l = l_r[hc];
      l += __shfl_xor_sync(0xffffffffu, l, 4);
      l += __shfl_xor_sync(0xffffffffu, l, 8);
      l += __shfl_xor_sync(0xffffffffu, l, 16);
      l_r[hc] = l;
    }
    if (TS > 1) {
      if (ts > 0) {
        float* mb = mbuf + ((hh * (TS - 1)) + ts - 1) * NACC * 32 + lane;
        int k = 0;
#pragma unroll
        for (int cc = 0; cc < 4; cc++)
#pragma unroll
          for (int e = 0; e < 4; e++) mb[(k++) * 32] = o[cc][e];
        mb[(k++) * 32] = m_r[0]; mb[(k++) * 32] = m_r[1];
        mb[(k++) * 32] = l_r[0]; mb[(k++) * 32] = l_r[1];
      }
      __syncthreads();
      if (ts == 0) {
#pragma unroll
        for (int w = 0; w < TS - 1; w++) {
          const float* mb = mbuf + ((hh * (TS - 1)) + w) * NACC * 32 + lane;
#pragma unroll
          for (int hc = 0; hc < 2; hc++) {
            float m1 = mb[(16 + hc) * 32], l1 = mb[(18 + hc) * 32];
            float ms = fmaxf(m_r[hc], m1);
            float bs = ms == -INFINITY ? 0.f : ms;
            float f0 = exp2f(m_r[hc] - bs), f1 = exp2f(m1 - bs);
            m_r[hc] = ms;
            l_r[hc] = l_r[hc] * f0 + l1 * f1;
#pragma unroll
            for (int cc = 0; cc < 4; cc++) {
              o[cc][hc] = o[cc][hc] * f0 + mb[(cc * 4 + hc) * 32] * f1;
              o[cc][2 + hc] = o[cc][2 + hc] * f0 + mb[(cc * 4 + 2 + hc) * 32] * f1;
            }
          }
        }
      }
    }
    if (CLU > 0) {
      // partial -> own smem (stage 0 is free once the tile loop is done): [16 rows][64] o, then [16] (m, l)
      float* so = reinterpret_cast<float*>(smem);
      float2* sml = reinterpret_cast<float2*>(smem + 16 * 64 * 4);
      if (ts == 0) {
#pragma unroll
        for (int hc = 0; hc < 2; hc++) {
          const int r = hh * 8 + 2 * t4 + hc;
#pragma unroll
          for (int cc = 0; cc < 4; cc++)
            *reinterpret_cast<float2*>(so + r * 64 + cc * 16 + 2 * g) = make_float2(o[cc][hc], o[cc][2 + hc]);
          if (g == 0) sml[r] = make_float2(m_r[hc], l_r[hc]);
        }
      }
      dcluster_sync();
      constexpr int CLN = CLU > 0 ? CLU : 1;
      constexpr int RPR = 16 / CLN;  // rows each rank merges, one warp per row
      const int rank = c % CLN;
      if (warp < RPR) {
        const int r = rank * RPR + warp;
        const int b = s_b[0];
        const int qh = hp * 16 + r;
        const int W = (2 * Hq + 2 * Hkv) * 64;
        const __nv_bfloat162 g2 =
            *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)b * W + (Hq + 2 * Hkv) * 64 + qh * 64 + 2 * lane);
        const uint32_t aml = smem_u32(sml + r), ao = smem_u32(so + r * 64 + 2 * lane);
        float2 ml[CLN], ov[CLN];
#pragma unroll
        for (int k = 0; k < CLN; k++) {
          ml[k] = dld_cluster_f2(dmapa(aml, k));
          ov[k] = dld_cluster_f2(dmapa(ao, k));
        }
        float M = -INFINITY;
#pragma unroll
        for (int k = 0; k < CLN; k++) M = fmaxf(M, ml[k].x);
        const float base = M == -INFINITY ? 0.f : M;
        float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int k = 0; k < CLN; k++) {
          const float w = exp2f(ml[k].x - base);
          l += ml[k].y * w;
          a0 += ov[k].x * w;
          a1 += ov[k].y * w;
        }
        const float inv = __fdividef(v_scale[0], l);
        a0 *= inv;
        a1 *= inv;
        const float rr = rsqrtf(warp_sum(a0 * a0 + a1 * a1) / 64.f + 1e-5f);
        const float g0 = __bfloat162float(g2.x), g1 = __bfloat162float(g2.y);
        *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)b * Hq * 64 + qh * 64 + 2 * lane) =
            __floats2bfloat162_rn(__fdividef(a0 * rr, 1.f + __expf(-g0)), __fdividef(a1 * rr, 1.f + __expf(-g1)));
      }
      dcluster_sync();
      return;
    }
    if constexpr (ADD) {
      // REDM: the split's partial, scaled by 2^m, added into the request's rows [hp][b][hh][8]
      if (ts == 0 && seg < nseg) {
        const int64_t gq = ((int64_t)hp * B + s_b[seg]) * 16;
        const int64_t nacc = (int64_t)gridDim.y * B * 16 * 64;
#pragma unroll
        for (int hc = 0; hc < 2; hc++) {
          const int r = hh * 8 + 2 * t4 + hc;
          const float f = ex2(m_r[hc]);
          float* dst = wacc + (gq + r) * 64 + 2 * g;
#pragma unroll
          for (int cc = 0; cc < 4; cc++)
            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(dst + cc * 16), "f"(o[cc][hc] * f),
                         "f"(o[cc][2 + hc] * f) : "memory");
          if (g == 0) asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(wacc + nacc + gq + r), "f"(l_r[hc] * f) : "memory");
        }
      }
      if (TS > 1) __syncthreads();
      return;
    }
    if (ts == 0) {
      const int b = seg < nseg ? s_b[seg] : 0;
      const int64_t slotbase = ((int64_t)hp * (NC + B) + c + b) * (2 * RP) + hh * RP;
#pragma unroll
      for (int hc = 0; hc < 2; hc++) {
        const int r = 2 * t4 + hc;
        float* dst = part_o + (slotbase + r) * 64 + 2 * g;
#pragma unroll
        for (int cc = 0; cc < 4; cc++) *reinterpret_cast<float2*>(dst + cc * 16) = make_float2(o[cc][hc], o[cc][2 + hc]);
        if (g == 0) part_ml[slotbase + r] = make_float2(m_r[hc], l_r[hc]);
      }
    }
    if (TS > 1) __syncthreads();
  };

  // ---- pipeline
  if (!(FUSE && B == 1 && STB1))  // (STB1: issued with the schedule)
    for (int s = 0; s < 2 * STAGES - 1; s++) issue_pt(s);
  cp_commit();
  if (dep_tile == 0) {
    pdl_wait();
    reset(0);
  }
  cp_wait<0>();
  __syncthreads();
  for (int s = 0; s < STAGES - 1; s++) {
    if (s == dep_tile && s > 0) {
      pdl_wait();
      reset(0);
    }
    issue_kv(s);
    cp_commit();
  }
  if (dep_tile >= STAGES - 1) {
    pdl_wait();
    reset(0);
  }
  // FUSE: the new token is the last key of the CTA whose range ends at the request's end
  const bool fuse_cta = FUSE && nseg > 0 && ntiles > 0 && s_t1[nseg - 1] == s_p0[nseg - 1] + L - s_st[nseg - 1];
  uint32_t nk2 = 0, nv2 = 0;
  if (FUSE && fuse_cta && warp < 2) {
    const int b = s_b[nseg - 1], kvw = hp * 2 + warp;
    const __nv_bfloat16* row = qkv + (int64_t)b * ((2 * Hq + 2 * Hkv) * 64);
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(row + (Hq + kvw) * 64 + 2 * lane);
    const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(row + (Hq + Hkv + kvw) * 64 + 2 * lane);
    const int64_t loc = cache_loc[b];
    const float ks = k_scale[0], vs = v_scale[0];
    float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
    const float r = rsqrtf(warp_sum(x0 * x0 + x1 * x1) / 64.f + 1e-5f);
    x0 *= r;
    x1 *= r;
    const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(x0 / ks, x1 / ks), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(
        make_float2(__bfloat162float(v2.x) / vs, __bfloat162float(v2.y) / vs), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<__nv_fp8x2_storage_t*>(const_cast<uint8_t*>(k_cache) + (loc * Hkv + kvw) * 64 + 2 * lane) = pk;
    *reinterpret_cast<__nv_fp8x2_storage_t*>(const_cast<uint8_t*>(v_cache) + (loc * Hkv + kvw) * 64 + 2 * lane) = pv;
    nk2 = pk;
    nv2 = pv;
  }

  for (int kt = 0; kt < ntiles; kt++) {
    issue_kv(kt + STAGES - 1);
    issue_pt(kt + 2 * STAGES - 1);
    cp_commit();
    cp_wait<STAGES - 1>();
    __syncthreads();

    while (kt >= s_tend[cseg]) {
      finalize(cseg);
      cseg++;
      reset(cseg);
    }
    const int st = s_st[cseg], p0 = s_p0[cseg];
    const int lbase = s_t0[cseg] + (kt - s_tbeg[cseg]) * 64;
    const int cnt = min(64, s_t1[cseg] - lbase);
    const int kfirst = st + lbase;
    const bool need_mask = cnt < 64 || (kfirst + cnt - 1 > p0) || (window > 0 && kfirst < p0 + 1 - window);

    const uint32_t kb = smem_u32(smem + ((unsigned)kt % STAGES) * STAGE_BYTES);
    const uint32_t vb = kb + 8192;
    if constexpr (FUSE) {
      if (fuse_cta && kt == ntiles - 1) {
        if (warp < 2) {
          // key row cnt - 1 of the last tile; head 2 hp + warp at bytes 64 warp .. of the 128-B row
          const int r = cnt - 1, byte = 64 * warp + 2 * lane, ch = byte >> 4;
          const uint32_t a = kb + r * 128 + ((ch ^ (r & 7)) << 4) + (byte & 15);
          asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(a), "h"((unsigned short)nk2) : "memory");
          asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(a + 8192), "h"((unsigned short)nv2) : "memory");
        }
        __syncthreads();
      }
    }
    float s[MPW][4];
#pragma unroll
    for (int mi = 0; mi < MPW; mi++) {
      const int k0 = (ts * MPW + mi) * 16;
#pragma unroll
      for (int e = 0; e < 4; e++) s[mi][e] = 0.f;
      uint32_t ka[4], kc8[4];
      const int ch = hh * 4 + (lane >> 3);
      int row = k0 + (lane & 7);
      ldsm_x4(kb + row * 128 + ((ch ^ (row & 7)) << 4), ka[0], ka[1], ka[2], ka[3]);
      row += 8;
      ldsm_x4(kb + row * 128 + ((ch ^ (row & 7)) << 4), kc8[0], kc8[1], kc8[2], kc8[3]);
#pragma unroll
      for (int cc = 0; cc < 4; cc++) {
        const uint32_t a[4] = {e4m3x2_to_f16x2(ka[cc]), e4m3x2_to_f16x2(kc8[cc]), e4m3x2_to_f16x2(ka[cc] >> 16),
                               e4m3x2_to_f16x2(kc8[cc] >> 16)};
        mma_f16(s[mi], a, qb[cc][0], qb[cc][1]);
      }
#pragma unroll
      for (int e = 0; e < 4; e++) s[mi][e] *= scale_log2;
      if (need_mask) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int col = k0 + g + (e >> 1) * 8;
          const int kp = kfirst + col;
          const bool ok = col < cnt && kp <= p0 && (window <= 0 || kp > p0 - window);
          if (!ok) s[mi][e] = -INFINITY;
        }
      }
    }
    // online softmax over this warp's keys, per query head 2*t4 + hc
#pragma unroll
    for (int hc = 0; hc < 2; hc++) {
      float mx = -INFINITY;
#pragma unroll
      for (int mi = 0; mi < MPW; mi++) mx = fmaxf(mx, fmaxf(s[mi][hc], s[mi][2 + hc]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
      const float mnew = fmaxf(m_r[hc], mx);
      const float base = mnew == -INFINITY ? 0.f : mnew;
      const float corr = ex2(m_r[hc] - base);
      m_r[hc] = mnew;
      float sum = 0.f;
#pragma unroll
      for (int mi = 0; mi < MPW; mi++) {
        s[mi][hc] = ex2(s[mi][hc] - base);
        s[mi][2 + hc] = ex2(s[mi][2 + hc] - base);
        sum += s[mi][hc] + s[mi][2 + hc];
      }
      l_r[hc] = l_r[hc] * corr + sum;
#pragma unroll
      for (int cc = 0; cc < 4; cc++) {
        o[cc][hc] *= corr;
        o[cc][2 + hc] *= corr;
      }
    }
    // O^T += V^T P^T
#pragma unroll
    for (int mi = 0; mi < MPW; mi++) {
      const int k0 = (ts * MPW + mi) * 16;
      const uint32_t pb0 = movm_t(pack_f16(s[mi][0], s[mi][1]));
      const uint32_t pb1 = movm_t(pack_f16(s[mi][2], s[mi][3]));
#pragma unroll
      for (int cp = 0; cp < 2; cp++) {
        const int row = k0 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ch = hh * 4 + 2 * cp + (lane >> 4);
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vb + row * 128 + ((ch ^ (row & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          const uint32_t x = prmt(cc ? r2 : r0, 0x3120), y = prmt(cc ? r3 : r1, 0x3120);
          const uint32_t a[4] = {e4m3x2_to_f16x2(x), e4m3x2_to_f16x2(x >> 16), e4m3x2_to_f16x2(y),
                                 e4m3x2_to_f16x2(y >> 16)};
          mma_f16(o[2 * cp + cc], a, pb0, pb1);
        }
      }
    }
    __syncthreads();
  }
  pdl_launch();
  while (cseg < nseg) {
    finalize(cseg);
    cseg++;
    reset(cseg);
  }
}

// ---------------------------------------------------------------------------------------------
// 3'. REDM: the accumulated rows [hp][b][hh][8 L] (each split's 2^m-scaled partial added in f32) -> RMSNorm x
// sigmoid(gate); one warp per output row, launched with PDL behind the attention kernel
__global__ void __launch_bounds__(256) redm_fin_kernel(float* __restrict__ wacc, const __nv_bfloat16* __restrict__ qkv,
                                                       const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
                                                       int B, int L, int Hq, int Hkv, int rez = 0) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  const int R = 8 * L;
  const bool live = row < B * L * Hq;
  const int t = live ? row / Hq : 0, qh = row % Hq, b = t / L, j = t % L;
  const int W = (2 * Hq + 2 * Hkv) * 64;
  // (inputs, not written by the attention: loaded before the dependency wait)
  __nv_bfloat162 g2 = __floats2bfloat162_rn(0.f, 0.f);
  if (live) g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)t * W + (Hq + 2 * Hkv) * 64 + qh * 64 + 2 * lane);
  const float vsc = v_scale[0];
  pdl_wait();
  if (!live) return;
  const int hp = qh >> 4, hh = (qh >> 3) & 1, gi = qh & 7;
  const int64_t rr = (((int64_t)hp * B + b) * 2 + hh) * R + j * 8 + gi;
  const int64_t nacc = (int64_t)(Hkv / 2) * B * 2 * R * 64;
  const float2 a = __ldcg(reinterpret_cast<const float2*>(wacc + rr * 64) + lane);
  const float inv = __fdividef(vsc, __ldcg(wacc + nacc + rr));
  // NOPRO: the persistent accumulator goes back to zero for the next call (no zeroing launch ahead of attn_ws)
  if (rez) {
    __stcg(reinterpret_cast<float2*>(wacc + rr * 64) + lane, make_float2(0.f, 0.f));
    if (lane == 0) __stcg(wacc + nacc + rr, 0.f);
  }
  const float a0 = a.x * inv, a1 = a.y * inv;
  const float rn = rsqrtf(warp_sum(a0 * a0 + a1 * a1) / 64.f + 1e-5f);
  const float g0 = __bfloat162float(g2.x), g1 = __bfloat162float(g2.y);
  *reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)t * Hq + qh) * 64 + 2 * lane) =
      __floats2bfloat162_rn(__fdividef(a0 * rn, 1.f + __expf(-g0)), __fdividef(a1 * rn, 1.f + __expf(-g1)));
}

// ---------------------------------------------------------------------------------------------
// 3. combine + RMSNorm x sigmoid(gate). max(8, WPR) warps per CTA; WPR warps per output row.
template <int WPR, bool ALLC = false, bool ONE = false, int CL = 1, bool H16 = false>
__global__ void __launch_bounds__((WPR > 8 ? WPR : 8) * 32) combine_kernel(
    const float* __restrict__ part_o, const float2* __restrict__ part_ml, const __nv_bfloat16* __restrict__ qkv,
    const int* __restrict__ cache_seqlens, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
    int B, int L, int Hq, int Hkv, int window, int NC, int RP) {
  constexpr int NWARP = WPR > 8 ? WPR : 8;
  constexpr int RPC = NWARP / WPR;
  __shared__ float sm[NWARP][68];
  // CL > 1 (WPR >= 8, one row per CTA): a cluster of CL CTAs per row, rank r taking the row's partials
  // sub + WPR * r, stride WPR * CL; ranks 1.. push their merged (m, l, o) into rank 0's xs
  __shared__ float xs[CL][68];
  static_assert(CL == 1 || WPR >= 8, "cluster combine: one row per CTA");
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  const int crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rowid = (CL > 1 ? (int)(blockIdx.x / CL) : (int)blockIdx.x) * RPC + warp / WPR, sub = warp % WPR;
  const int sube = sub + WPR * crank;
  constexpr int WPRE = WPR * CL;
  const bool live = rowid < B * L * Hq;
  const int t = live ? rowid / Hq : 0, qh = rowid % Hq;
  const int b = t / L, j = t % L;
  long long T = 0, Sb = 0;
#ifndef B1C
#define B1C 1
#endif
  // (the request totals are only needed with more than one request)
  if (!(ALLC || (B1C && B == 1)))
  for (int base = 0; base < B; base += 32) {
    int bb = base + lane, len = 0;
    if (bb < B) { int st, cs; req_range(cache_seqlens, bb, L, window, st, cs); len = cs - st; }
    int before = bb < b ? len : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      len += __shfl_xor_sync(0xffffffffu, len, o);
      before += __shfl_xor_sync(0xffffffffu, before, o);
    }
    T += len;
    Sb += before;
  }
  // (attn_ws's WSPEN split: the same virtual tokens before every request but the first)
  if (RP == 128 && B > 1) { T += (long long)WSPEN * (B - 1); Sb += (long long)WSPEN * b; }
  int st, cs;
  req_range(cache_seqlens, b, L, window, st, cs);
  const long long Eb = Sb + (cs - st);
  // one request: the same bounds without the 64-bit divisions (Sb = 0 and Eb = T, so c_hi is NC - 1)
  const int T1 = max(cs - st, 1);
  const int c_lo = ALLC ? 0 : B1C && B == 1 ? (T1 >= NC ? 0 : (NC + T1 - 1) / T1 - 1)
                                            : (int)(((Sb + 1) * NC + T - 1) / T) - 1;
  const int c_hi = ALLC ? NC - 1 : B1C && B == 1 ? NC - 1 : (int)((Eb * NC + T - 1) / T) - 1;
  const int hp = qh >> 4, hh = (qh >> 3) & 1, gi = qh & 7;
  const int prow = hh * RP + j * 8 + gi;
  // RP 128: each slot holds two partials per head (attn_ws_kernel's tile parities), 64 rows apart
  const int npar = RP == 128 && !PMERGE ? 2 : 1;

  // inputs, not written by the attention kernels: load them before the dependency wait
  const int W = (2 * Hq + 2 * Hkv) * 64;
  __nv_bfloat162 g2 = __floats2bfloat162_rn(0.f, 0.f);
  float vsc = 0.f;
#ifndef HOISTC
#define HOISTC 1
#endif
  constexpr bool hoist = HOISTC && WPR >= 8;  // (measured worse on the verify-16 combine, WPR 4)
  // H16 (attn_ws one-request partials, normalized FP32 O / l): lane p holds column 16 (p >> 3) + 8 (p & 1) + 2 ((p >> 1) & 3)
  const int cl = H16 ? 16 * (lane >> 3) + 8 * (lane & 1) + 2 * ((lane >> 1) & 3) : 2 * lane;
  if (hoist && live && sub == 0) {
    g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)t * W + (Hq + 2 * Hkv) * 64 + qh * 64 + cl);
    vsc = v_scale[0];
  }
#ifndef PFW
#define PFW 2
#endif
  // decode-1 full rows: the combine CTAs are resident long before the attention ends, so each warp
  // warms its first partial's lines (and their translations) in L2 before the dependency wait
  if (PFW && ALLC && live && lane == 0 && c_lo + sube <= c_hi) {
    const int64_t r0 = ((int64_t)hp * (NC + B) + c_lo + sube + b) * (2 * RP) + prow;
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(part_o + r0 * 64));
    if (PFW >= 2) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(part_ml + r0));
  }
  if (PFW >= 3 && ALLC && live && c_lo + sube + WPRE * lane <= c_hi) {
    const int64_t rk = ((int64_t)hp * (NC + B) + c_lo + sube + WPRE * lane + b) * (2 * RP) + prow;
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(part_o + rk * 64));
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(part_o + rk * 64 + 32));
    if (PFW >= 4) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(part_ml + rk));
  }
  pdl_wait();
  float m = -INFINITY, l = 0.f, a0 = 0.f, a1 = 0.f;
#ifndef CMB2
#define CMB2 0
#endif
  const int cnt = c_lo + sube <= c_hi ? ((c_hi - c_lo - sube) / WPRE + 1) * npar : 0;
  auto pidx = [&](int k) {
    const int cc = c_lo + sube + WPRE * (k / npar), pp = k % npar;
    return ((int64_t)hp * (NC + B) + cc + b) * (2 * RP) + prow + 64 * pp;
  };
#ifndef CMB4
#define CMB4 1
#endif
  // all of a warp's partial loads in flight at once (MK of them, predicated on cnt), then one merge pass
  auto cmb3 = [&]<int MK>() {
    float2 mlv;
    float2 ov[MK];
    if (CMB4 && npar == 1) {
      // partial k of this warp is a fixed stride from partial 0: one address add per load instead of the
      // 64-bit index math per load (the straight-line issue of that math, cold in the i-cache, was the cost)
      const int64_t r0 = pidx(0);
      const int rs = WPRE * (2 * RP);
      mlv = lane < cnt ? part_ml[r0 + lane * rs] : make_float2(-INFINITY, 0.f);
      const float2* p = reinterpret_cast<const float2*>(part_o + r0 * 64) + lane;
#pragma unroll
      for (int k = 0; k < MK; k++) ov[k] = k < cnt ? p[k * rs * 32] : make_float2(0.f, 0.f);
    } else {
      mlv = lane < cnt ? part_ml[pidx(lane)] : make_float2(-INFINITY, 0.f);
#pragma unroll
      for (int k = 0; k < MK; k++)
        ov[k] = k < cnt ? *reinterpret_cast<const float2*>(part_o + pidx(k) * 64 + 2 * lane) : make_float2(0.f, 0.f);
    }
    float M = mlv.x;
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    const float bs = M == -INFINITY ? 0.f : M;
    const float wl = exp2f(mlv.x - bs);
    l = warp_sum(mlv.y * wl);
    m = M;
    const float wa = H16 ? wl * mlv.y : wl;  // (H16: the partials are O / l)
#pragma unroll
    for (int k = 0; k < MK; k++) {
      const float wk = __shfl_sync(0xffffffffu, wa, k);
      a0 += wk * ov[k].x;
      a1 += wk * ov[k].y;
    }
  };
  // (CMB4: the unrolled count is the smallest of 9, 17 and 32 that holds this warp's partials)
  // (ONE: the batch-1 verify rows, launched as their own instantiation so the others keep their registers)
  bool done = false;
  if constexpr (ALLC || ONE) {
    if (CMB3 && live && cnt <= (CMB4 && npar == 1 ? 32 : CMB3K)) {
      if (CMB4 && npar == 1) {
        if (cnt <= 9) cmb3.template operator()<9>();
        else if (cnt <= 17) cmb3.template operator()<17>();
        else if constexpr (CL == 1) cmb3.template operator()<32>();
        else done = false;
      } else {
        cmb3.template operator()<CMB3K>();
      }
      done = !(CL > 1 && CMB4 && npar == 1 && cnt > 17);
    }
  }
  if (done) {
  } else if (CMB2 && live && cnt <= 32) {
    // up to 32 partials per warp: their (m, l) one per lane first, then the weighted O sum with every
    // load independent of the others
    const float2 mlv = lane < cnt ? part_ml[pidx(lane)] : make_float2(-INFINITY, 0.f);
    float M = mlv.x;
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    const float bs = M == -INFINITY ? 0.f : M;
    const float wl = lane < cnt ? exp2f(mlv.x - bs) : 0.f;
    l = warp_sum(mlv.y * wl);
    m = M;
#pragma unroll 8
    for (int k = 0; k < cnt; k++) {
      const float wk = __shfl_sync(0xffffffffu, wl, k);
      const float2 ov = *reinterpret_cast<const float2*>(part_o + pidx(k) * 64 + 2 * lane);
      a0 += wk * ov.x;
      a1 += wk * ov.y;
    }
  } else if (live) {
    // (unroll 8 measured better for the B = 1 rows, WPR >= 8, and worse at WPR 4)
    constexpr int UNR = WPR >= 8 ? 8 : 4;
#pragma unroll UNR
    for (int cc = c_lo + sube; cc <= c_hi; cc += WPRE) {
      for (int pp = 0; pp < npar; pp++) {
        const int64_t idx = ((int64_t)hp * (NC + B) + cc + b) * (2 * RP) + prow + 64 * pp;
        float2 ml = part_ml[idx];
        float2 ov = *reinterpret_cast<const float2*>(part_o + idx * 64 + 2 * lane);
        float mn = fmaxf(m, ml.x);
        float bs = mn == -INFINITY ? 0.f : mn;
        float f0 = exp2f(m - bs), f1 = exp2f(ml.x - bs);
        l = l * f0 + ml.y * f1;
        a0 = a0 * f0 + ov.x * f1;
        a1 = a1 * f0 + ov.y * f1;
        m = mn;
      }
    }
  }
  if (WPR > 1) {
    sm[warp][2 * lane] = a0;
    sm[warp][2 * lane + 1] = a1;
    if (lane == 0) { sm[warp][64] = m; sm[warp][65] = l; }
    __syncthreads();
    if (CL == 1 && sub != 0) return;
    if (sub == 0) {
    float ms = -INFINITY;
#pragma unroll
    for (int w = 0; w < WPR; w++) ms = fmaxf(ms, sm[warp + w][64]);
    float bs = ms == -INFINITY ? 0.f : ms;
    a0 = a1 = l = 0.f;
#pragma unroll
    for (int w = 0; w < WPR; w++) {
      float f = exp2f(sm[warp + w][64] - bs);
      l += sm[warp + w][65] * f;
      a0 += sm[warp + w][2 * lane] * f;
      a1 += sm[warp + w][2 * lane + 1] * f;
    }
    m = ms;
    }
  }
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // every rank has started
    if (sub == 0 && crank != 0) {
      const uint32_t xa = dmapa(smem_u32(&xs[crank][0]), 0);
      asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n" :: "r"(xa + 8 * lane), "f"(a0), "f"(a1) : "memory");
      if (lane == 0) asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n" :: "r"(xa + 256), "f"(m), "f"(l) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (crank != 0 || sub != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    float ms = m;
#pragma unroll
    for (int r = 1; r < CL; r++) ms = fmaxf(ms, xs[r][64]);
    const float bs = ms == -INFINITY ? 0.f : ms;
    const float f0 = exp2f(m - bs);
    l *= f0;
    a0 *= f0;
    a1 *= f0;
#pragma unroll
    for (int r = 1; r < CL; r++) {
      const float f = exp2f(xs[r][64] - bs);
      l += xs[r][65] * f;
      a0 += xs[r][2 * lane] * f;
      a1 += xs[r][2 * lane + 1] * f;
    }
  }
  if (!live) return;
  if (!hoist) {
    g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)t * W + (Hq + 2 * Hkv) * 64 + qh * 64 + cl);
    vsc = v_scale[0];
  }
  const float inv = __fdividef(vsc, l);
  a0 *= inv;
  a1 *= inv;
  float ss = warp_sum(a0 * a0 + a1 * a1);
  float rr = rsqrtf(ss / 64.f + 1e-5f);
  float g0 = __bfloat162float(g2.x), g1 = __bfloat162float(g2.y);
  float y0 = __fdividef(a0 * rr, 1.f + __expf(-g0)), y1 = __fdividef(a1 * rr, 1.f + __expf(-g1));
  *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)t * Hq * 64 + qh * 64 + cl) = __floats2bfloat162_rn(y0, y1);
}

// 3b. SLIM1: the batch-1 one-request (H16) combine as its own small kernel. The same math as combine_kernel's
// ONE/H16/CMB4 path, straight-line with nothing else in it: its code is fetched cold from DRAM after the
// dependency wait, and the shared kernel's 40 KB of variants spread the executed path over many more lines.
template <int WPR, int MK>
__global__ void __launch_bounds__(WPR * 32) comb1_kernel(
    const float* __restrict__ part_o, const float2* __restrict__ part_ml, const __nv_bfloat16* __restrict__ qkv,
    const int* __restrict__ cache_seqlens, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
    int L, int Hq, int Hkv, int window, int NC, int RP) {
  __shared__ float sm[WPR][68];
  const int sub = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t = blockIdx.x / Hq, qh = blockIdx.x % Hq;
  int st, cs;
  req_range(cache_seqlens, 0, L, window, st, cs);
  const int T1 = max(cs - st, 1);
  const int c_lo = T1 >= NC ? 0 : (NC + T1 - 1) / T1 - 1;
  const int hp = qh >> 4, hh = (qh >> 3) & 1, gi = qh & 7;
  const int prow = hh * RP + t * 8 + gi;
  const int cl = 16 * (lane >> 3) + 8 * (lane & 1) + 2 * ((lane >> 1) & 3);
  const int W = (2 * Hq + 2 * Hkv) * 64;
  __nv_bfloat162 g2 = __floats2bfloat162_rn(0.f, 0.f);
  float vsc = 0.f;
  if (sub == 0) {
    g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)t * W + (Hq + 2 * Hkv) * 64 + qh * 64 + cl);
    vsc = v_scale[0];
  }
  const int cnt = c_lo + sub <= NC - 1 ? (NC - 1 - c_lo - sub) / WPR + 1 : 0;
  const int64_t r0 = ((int64_t)hp * (NC + 1) + c_lo + sub) * (2 * RP) + prow;
  const int rs = WPR * (2 * RP);
  pdl_wait();
  const float2 mlv = lane < cnt ? part_ml[r0 + lane * rs] : make_float2(-INFINITY, 0.f);
  const float2* p = reinterpret_cast<const float2*>(part_o + r0 * 64) + lane;
  float2 hv[MK];
#pragma unroll
  for (int k = 0; k < MK; k++) hv[k] = k < cnt ? p[k * rs * 32] : make_float2(0.f, 0.f);
  float M = mlv.x;
#pragma unroll
  for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  const float bs = M == -INFINITY ? 0.f : M;
  const float wl = exp2f(mlv.x - bs);
  float l = warp_sum(mlv.y * wl);
  const float wa = wl * mlv.y;  // (the partials are O / l)
  float a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int k = 0; k < MK; k++) {
    const float2 ov = hv[k];
    const float wk = __shfl_sync(0xffffffffu, wa, k);
    a0 += wk * ov.x;
    a1 += wk * ov.y;
  }
  sm[sub][2 * lane] = a0;
  sm[sub][2 * lane + 1] = a1;
  if (lane == 0) { sm[sub][64] = M; sm[sub][65] = l; }
  __syncthreads();
  if (sub != 0) return;
  float ms = -INFINITY;
#pragma unroll
  for (int w = 0; w < WPR; w++) ms = fmaxf(ms, sm[w][64]);
  const float bm = ms == -INFINITY ? 0.f : ms;
  a0 = a1 = l = 0.f;
#pragma unroll
  for (int w = 0; w < WPR; w++) {
    const float f = exp2f(sm[w][64] - bm);
    l += sm[w][65] * f;
    a0 += sm[w][2 * lane] * f;
    a1 += sm[w][2 * lane + 1] * f;
  }
  const float inv = __fdividef(vsc, l);
  a0 *= inv;
  a1 *= inv;
  const float rr = rsqrtf(warp_sum(a0 * a0 + a1 * a1) / 64.f + 1e-5f);
  const float g0 = __bfloat162float(g2.x), g1 = __bfloat162float(g2.y);
  const float y0 = __fdividef(a0 * rr, 1.f + __expf(-g0)), y1 = __fdividef(a1 * rr, 1.f + __expf(-g1));
  *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)t * Hq * 64 + qh * 64 + cl) = __floats2bfloat162_rn(y0, y1);
}

// ---------------------------------------------------------------------------------------------
// 2b. verify-block attention (q_len 5..8): one warpgroup per KV head of a pair, the head's 8 query
// heads x the block's tokens filling the 64 rows of a wgmma tile. QK^T is FP8 wgmma (E4M3 query
// against the E4M3 cache rows straight from the 128B-swizzled stage), PV is f16 wgmma with P
// from registers and V converted exactly to f16 in a swizzled MN-major tile. Same schedule,
// gather ring and partial layout as attn_kernel.
DEVI uint64_t gdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEVI void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI void reg_fence(float* d) {
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEVI void wgmma_qk(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {@R32@}, %32, %33, p, 1, 1;\n}\n"
               : @F32@
               : "l"(da), "l"(db), "r"(scale_d));
}
// QKRS: Q (E4M3) from registers as the A fragment: reg r = row 16w + g + 8(r & 1), dims 16(r >> 1) + 4t4.. of the k32 chunk
DEVI void wgmma_qkr(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {@R32@}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
               : @F32@
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
DEVI void wgmma_qk8(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(da), "l"(db), "r"(scale_d));
}
// O^T (64 dims x 8 heads) += V^T (E4M3 A fragments in registers) . P^T (E4M3 K-major smem), FP32 accumulators
DEVI void wgmma_pv8r(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
DEVI void wgmma_pv(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {@R32@}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
               : @F32@
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// O^T (64 dims x 8 queries) += V^T (f16 MN-major tile from smem) . P^T (f16 K-major [8 queries][keys] tile)
DEVI void wgmma_pvs(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(da), "l"(db));
}
// fp8 PV (WSF8): O^T rows 0-63 dims, P (E4M3, registers) x V^T (E4M3, K-major smem), FP32 accumulators
DEVI void wgmma_pv8(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {@R32@}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
               : @F32@
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// WSSCH: QK into f16 accumulators (reg r = f32 elements 2r, 2r + 1), and PV with an E4M3 ones block in V^T rows 64-71
DEVI void wgmma_qkr16(uint32_t* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {@R16@}, {%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
               : @U16@
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
DEVI void wgmma_pv8x(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {@R36@}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
               : @F36@
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
DEVI void reg_fence16u(uint32_t* d) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(d[i]) :: "memory");
}
DEVI uint32_t hfma2_sat(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.sat.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
DEVI uint32_t hfma2_u(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
DEVI uint32_t hmax2_u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// bar.red.or over a named barrier: true in every thread when any of the n threads passed true
DEVI bool bar_or(int id, int n, bool v) {
  uint32_t r;
  asm volatile("{\n.reg .pred p, q;\nsetp.ne.b32 p, %1, 0;\nbar.red.or.pred q, %2, %3, p;\nselp.u32 %0, 1, 0, q;\n}\n"
               : "=r"(r) : "r"((int)v), "r"(id), "r"(n) : "memory");
  return r != 0;
}
DEVI uint32_t prmt2(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
DEVI uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEVI void reg_fence4(float* d) {
#pragma unroll
  for (int i = 0; i < 4; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEVI uint32_t pack_f16_rn(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
#ifndef MBAR
#define MBAR 1
#endif
#ifndef PLATE
#define PLATE 1
#endif
DEVI void mbar_init(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(n) : "memory");
}
DEVI void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
DEVI void mbar_cp_arrive(uint64_t* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
DEVI void mbar_wait_a(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
DEVI void mbar_wait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
               :: "r"(smem_u32(b)), "r"(ph) : "memory");
}
// four E4M3 bytes -> two f16x2 (bytes 0,1 in a; bytes 2,3 in b)
DEVI void e4m3x4_to_f16x4(uint32_t v, uint32_t& a, uint32_t& b) {
  asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.rn.f16x2.e4m3x2 %0, lo;\ncvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
      : "=r"(a), "=r"(b) : "r"(v));
}

// FXB (sl1 QS at the fixed reference 2^0): P and V in BF16, whose 8-bit exponent holds 2^s for every logit under
// the host's guard (|s| <= 72.25 scale_log2 <= 90). E4M3 -> BF16 exactly: sign to bit 15, exponent and mantissa
// to bits 4-10 (E4M3 denormals land on BF16 denormals), then x 2^120 rebiases the exponent (7 -> 127).
template <bool FXB>
DEVI void e4m3x4_to_pvx4(uint32_t v, uint32_t& a, uint32_t& b) {
  if constexpr (FXB) {
    const uint32_t ta = prmt2(v, 0u, 0x1404u), tb = prmt2(v, 0u, 0x3424u);
    const uint32_t ua = ((ta >> 4) & 0x07F007F0u) | (ta & 0x80008000u), ub = ((tb >> 4) & 0x07F007F0u) | (tb & 0x80008000u);
    asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(a) : "r"(ua), "r"(0x7B807B80u));
    asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(b) : "r"(ub), "r"(0x7B807B80u));
  } else {
    e4m3x4_to_f16x4(v, a, b);
  }
}
template <bool FXB>
DEVI uint32_t e4m3x2_to_pvx2(unsigned short pv) {
  uint32_t vh;
  if constexpr (FXB) {
    const uint32_t t = prmt2((uint32_t)pv, 0u, 0x1404u);
    const uint32_t u = ((t >> 4) & 0x07F007F0u) | (t & 0x80008000u);
    asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(vh) : "r"(u), "r"(0x7B807B80u));
  } else {
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(vh) : "h"(pv));
  }
  return vh;
}
template <bool FXB>
DEVI uint32_t pack_px(float lo, float hi) {
  if constexpr (FXB) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
  } else {
    return pack_f16_rn(lo, hi);
  }
}
template <bool FXB>
DEVI void wgmma_pvx(float* d, const uint32_t* a, uint64_t db) {
  if constexpr (FXB) {
    asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {@R32@}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
                 : @F32@
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
  } else {
    wgmma_pv(d, a, db);
  }
}

DEVI float fsum8(const float* f) {
  return ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]));
}
template <int STAGES, bool PS1>
__global__ void __launch_bounds__(256, 2) attn_wg_kernel(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    float* __restrict__ part_o, float2* __restrict__ part_ml,
    int B, int L, int Hq, int Hkv, int ps, int maxp, int window, int NC, float scale_log2_base) {
  constexpr int RP = 64;
  constexpr int STAGE_BYTES = 16384;
  constexpr int NT = 256, RSTEP = NT / 8, NR = 64 / RSTEP;
  extern __shared__ uint8_t smem_raw[];
  // aligned by an offset from smem_raw, so the compiler keeps it a shared-memory pointer (LDS/STS, not generic LD/ST)
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t qs = smem_u32(smem + STAGES * STAGE_BYTES);    // [64 rows][128 B]: both heads' FP8 queries
  const uint32_t v16base = qs + 8192;                           // [2 bufs][2 heads][64 keys][128 B] f16 V
  int* s_pt = reinterpret_cast<int*>(smem + STAGES * STAGE_BYTES + 8192 + 32768);
  __shared__ int s_b[MAXSEG], s_t0[MAXSEG], s_t1[MAXSEG], s_tbeg[MAXSEG], s_tend[MAXSEG], s_st[MAXSEG], s_p0[MAXSEG];
  __shared__ int s_nseg, s_ntiles;
  __shared__ __align__(8) uint64_t full_bar[STAGES], empty_bar[STAGES];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, hp = blockIdx.y;
  const int R = 8 * L;

  if (warp == 0) {
    long long T = 0;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0;
      if (b < B) { int st, cs; req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
#pragma unroll
      for (int o = 16; o; o >>= 1) len += __shfl_xor_sync(0xffffffffu, len, o);
      T += len;
    }
    // 32-bit split when (c + 1) * T fits: the 64-bit division is a ~100-instruction subroutine
    long long g0, g1;
    if (T < (1LL << 23) && NC <= 512) {
      g0 = (long long)((unsigned)c * (unsigned)T / (unsigned)NC);
      g1 = (long long)((unsigned)(c + 1) * (unsigned)T / (unsigned)NC);
    } else {
      g0 = (long long)c * T / NC;
      g1 = (long long)(c + 1) * T / NC;
    }
    long long carry = 0;
    int nseg = 0, tiles = 0;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0, st = 0, cs = 0;
      if (b < B) { req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
      int incl = len;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
      long long E = carry + incl, S = E - len;
      bool ov = (b < B) && (g0 < E) && (g1 > S);
      int t0 = 0, t1 = 0, nt = 0;
      if (ov) {
        t0 = (int)(max(g0, S) - S);
        t1 = (int)(min(g1, E) - S);
        nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      }
      unsigned m = __ballot_sync(0xffffffffu, ov);
      int idx = nseg + __popc(m & ((1u << lane) - 1));
      int tincl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, tincl, o); if (lane >= o) tincl += v; }
      if (ov && idx < MAXSEG) {
        s_b[idx] = b; s_t0[idx] = t0; s_t1[idx] = t1; s_st[idx] = st; s_p0[idx] = cs - L;
        s_tbeg[idx] = tiles + tincl - nt; s_tend[idx] = tiles + tincl;
      }
      nseg += __popc(m);
      tiles += __shfl_sync(0xffffffffu, tincl, 31);
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) { s_nseg = min(nseg, MAXSEG); s_ntiles = tiles; }
  }
  if (MBAR && tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(&full_bar[s], 256);
      mbar_init(&empty_bar[s], 256);
    }
  }
  // Page-table ring starts as row 0, so rows past a segment's end (gathered unpredicated on page
  // size 1, then masked) always read valid cache rows.
  if (PS1)
    for (int i = tid; i < 2 * STAGES * 64; i += 256) s_pt[i] = 0;
  __syncthreads();
  const int nseg = s_nseg, ntiles = s_ntiles;
  const int rowstride = Hkv * 64;
  const float sl2 = scale_log2_base * k_scale[0];

  pdl_wait();

  constexpr int PTS = 2 * STAGES;
  const int chunk = tid & 7, rbase = tid >> 3;
  // Producer cursors: tiles are issued in order, so each keeps the next tile's first key and its
  // segment's end instead of looking the segment up per tile.
  int pt_seg = 0, pt_kp = 0, pt_end = 0;
  const int* pt_row = page_table;
  int kv_seg = 0, kv_kp = 0, kv_end = 0;
  if (nseg > 0) {
    pt_kp = kv_kp = s_st[0] + s_t0[0];
    pt_end = kv_end = s_st[0] + s_t1[0];
    pt_row = page_table + (int64_t)s_b[0] * maxp;
  }
  const uint8_t* kc_col = k_cache + hp * 128 + chunk * 16;
  const uint8_t* vc_col = v_cache + hp * 128 + chunk * 16;
  auto issue_pt = [&](int kt) {
    if (kt >= ntiles) return;
    if (tid < min(64, pt_end - pt_kp)) {
      const int kp = pt_kp + tid;
      cp_async4(smem_u32(s_pt + (kt % PTS) * 64 + tid), pt_row + (PS1 ? kp : kp / ps));
    }
    pt_kp += 64;
    if (pt_kp >= pt_end && pt_seg + 1 < nseg) {
      pt_seg++;
      pt_kp = s_st[pt_seg] + s_t0[pt_seg];
      pt_end = s_st[pt_seg] + s_t1[pt_seg];
      pt_row = page_table + (int64_t)s_b[pt_seg] * maxp;
    }
  };
  const uint32_t dsto = smem_u32(smem) + rbase * 128 + ((chunk ^ (rbase & 7)) << 4);
  const uint32_t ptso = smem_u32(s_pt) + rbase * 4;
  auto issue_kv = [&](int kt) {
    if (kt >= ntiles) return;
    if (PS1) {
      // Unpredicated: stale ring entries are valid rows, masked later.
      const uint32_t kb = dsto + (kt % STAGES) * STAGE_BYTES;
      const uint32_t pts = ptso + (kt % PTS) * 256;
      uint32_t pe0, pe1;
      asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(pe0) : "r"(pts) : "memory");
      asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(pe1) : "r"(pts + 128) : "memory");
      const size_t o0 = (size_t)pe0 * (uint32_t)rowstride, o1 = (size_t)pe1 * (uint32_t)rowstride;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb), "l"(kc_col + o0) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 8192), "l"(vc_col + o0) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 4096), "l"(kc_col + o1) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 12288), "l"(vc_col + o1) : "memory");
      return;
    }
    const int cnt = min(64, kv_end - kv_kp);
    const uint32_t kb = smem_u32(smem + (kt % STAGES) * STAGE_BYTES);
    const uint32_t pts = smem_u32(s_pt + (kt % PTS) * 64);
#pragma unroll
    for (int i = 0; i < NR; i++) {
      const int r = rbase + i * RSTEP;
      const uint32_t dst = kb + r * 128 + ((chunk ^ (r & 7)) << 4);
      const bool ok = r < cnt;
      int pe;
      asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(pe) : "r"(pts + 4 * r) : "memory");
      const int row = PS1 ? pe : pe * ps + (kv_kp + r) % ps;
      const int64_t off = ok ? (int64_t)row * rowstride : 0;
      cp_async16(dst, kc_col + off, ok ? 16 : 0);
      cp_async16(dst + 8192, vc_col + off, ok ? 16 : 0);
    }
    kv_kp += 64;
    if (kv_kp >= kv_end && kv_seg + 1 < nseg) {
      kv_seg++;
      kv_kp = s_st[kv_seg] + s_t0[kv_seg];
      kv_end = s_st[kv_seg] + s_t1[kv_seg];
    }
  };

  // ---- consumer state: warpgroup hh owns KV head hp*2+hh; warp w of it rows 16w.., lane rows g, g+8
  const int hh = tid >> 7, wtid = tid & 127, w = wtid >> 5;
  const int g = lane >> 2, t4 = lane & 3;
  const int kvh = hp * 2 + hh;
  const int r0 = 16 * w + g;
  float S[32], O[32];
  float m_r[2], l_r[2];
  int cseg = 0;

  auto reset = [&](int seg) {
#pragma unroll
    for (int i = 0; i < 32; i++) O[i] = 0.f;
    m_r[0] = m_r[1] = -INFINITY;
    l_r[0] = l_r[1] = 0.f;
    if (seg < nseg) {
      const int b = s_b[seg];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int q = wtid + 128 * i, row = q & 63, cc = q >> 6;
        const int j = row >> 3, gi = row & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < R) v = *reinterpret_cast<const uint4*>(q8 + (((int64_t)(b * L + j) * Hq) + kvh * 8 + gi) * 64 + 16 * cc);
        uint32_t dst = qs + row * 128 + (((4 * hh + cc) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      fence_async();
      bar_named(1 + hh, 128);
    }
  };

  auto finalize = [&](int seg) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      float l = l_r[hr];
      l += __shfl_xor_sync(0xffffffffu, l, 1);
      l += __shfl_xor_sync(0xffffffffu, l, 2);
      l_r[hr] = l;
    }
    const int b = seg < nseg ? s_b[seg] : 0;
    const int64_t slotbase = ((int64_t)hp * (NC + B) + c + b) * (2 * RP) + hh * RP;
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int r = r0 + 8 * hr;
      if (r < R) {
        float* dst = part_o + (slotbase + r) * 64 + 2 * t4;
#pragma unroll
        for (int j = 0; j < 8; j++)
          *reinterpret_cast<float2*>(dst + 8 * j) = make_float2(O[4 * j + 2 * hr], O[4 * j + 2 * hr + 1]);
        if (t4 == 0) part_ml[slotbase + r] = make_float2(m_r[hr], l_r[hr]);
      }
    }
  };

  // ---- pipeline
  for (int s = 0; s < 2 * STAGES - 1; s++) issue_pt(s);
  cp_commit();
  reset(0);
  cp_wait<0>();
  __syncthreads();
#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) {
    issue_kv(s);
    if (MBAR) {
      if (s < ntiles) mbar_cp_arrive(&full_bar[s]);
    } else {
      cp_commit();
    }
  }

  // Segment state in registers: key of tile kt is seg_k0 + 64 kt; tiles past seg_lim or before
  // seg_wlo need the mask.
  int seg_tend = 0, seg_k0 = 0, seg_kend = 0, seg_p0 = 0, seg_lim = 0, seg_wlo = 0;
  auto load_seg = [&](int s) {
    if (s < nseg) {
      seg_tend = s_tend[s];
      seg_p0 = s_p0[s];
      const int st = s_st[s];
      seg_k0 = st + s_t0[s] - 64 * s_tbeg[s];
      seg_kend = st + s_t1[s];
      seg_lim = min(seg_kend - 1, seg_p0);
      seg_wlo = window > 0 ? seg_p0 + L - window : INT_MIN;
    } else {
      seg_tend = INT_MAX;
    }
  };
  load_seg(0);
  const uint64_t dq0 = gdesc(qs + 64 * hh), dq1 = gdesc(qs + 64 * hh + 32);
  const uint64_t dk0 = gdesc(smem_u32(smem) + 64 * hh);
  const uint64_t dv0 = gdesc(v16base + hh * 8192);

  for (int kt = 0; kt < ntiles; kt++) {
    if (MBAR) {
      // Stage (kt-1)%STAGES is free once both warpgroups released tile kt-1.
      if (!PLATE && kt + STAGES - 1 < ntiles) {
        if (kt >= 1) mbar_wait(&empty_bar[(kt - 1) % STAGES], ((kt - 1) / STAGES) & 1);
        issue_kv(kt + STAGES - 1);
        issue_pt(kt + 2 * STAGES - 1);
        mbar_cp_arrive(&full_bar[(kt + STAGES - 1) % STAGES]);
      }
      mbar_wait(&full_bar[kt % STAGES], (kt / STAGES) & 1);
      fence_async();
    } else {
    cp_wait<STAGES - 2>();
    fence_async();
    __syncthreads();
    issue_kv(kt + STAGES - 1);
    issue_pt(kt + 2 * STAGES - 1);
    cp_commit();
    }

    if (kt >= seg_tend) {
      wg_wait<0>();
      reg_fence(O);
      while (kt >= seg_tend) {
        finalize(cseg);
        cseg++;
        reset(cseg);
        load_seg(cseg);
      }
    }
    const int p0 = seg_p0;
    const int kfirst = seg_k0 + 64 * kt;
    const bool need_mask = kfirst + 63 > seg_lim || kfirst < seg_wlo;

    const uint32_t kb = smem_u32(smem + (kt % STAGES) * STAGE_BYTES);
    const uint32_t vb = kb + 8192;
    const uint32_t v16 = v16base + ((kt & 1) * 2 + hh) * 8192;
    const uint64_t dk = dk0 + (uint32_t)((kt % STAGES) * (STAGE_BYTES >> 4));
    const uint64_t dv = dv0 + (uint32_t)((kt & 1) * 1024);

    // QK^T (FP8 wgmma), async
    reg_fence(S);
    wg_fence();
    wgmma_qk(S, dq0, dk, 0);
    wgmma_qk(S, dq1, dk + 2, 1);
    wg_commit();
    if (MBAR && PLATE && kt + STAGES - 1 < ntiles) {
      if (kt >= 1) mbar_wait(&empty_bar[(kt - 1) % STAGES], ((kt - 1) / STAGES) & 1);
      issue_kv(kt + STAGES - 1);
      issue_pt(kt + 2 * STAGES - 1);
      mbar_cp_arrive(&full_bar[(kt + STAGES - 1) % STAGES]);
    }

    // V (FP8) -> f16 MN-major swizzled tile, overlapping the QK
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int row = wtid & 63, cc = (wtid >> 6) + 2 * i;
      uint32_t x0, x1, x2, x3;
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vb + row * 128 + (((4 * hh + cc) ^ (row & 7)) << 4)));
      uint32_t y[8];
      e4m3x4_to_f16x4(x0, y[0], y[1]);
      e4m3x4_to_f16x4(x1, y[2], y[3]);
      e4m3x4_to_f16x4(x2, y[4], y[5]);
      e4m3x4_to_f16x4(x3, y[6], y[7]);
      const uint32_t d0 = v16 + row * 128 + (((2 * cc) ^ (row & 7)) << 4);
      const uint32_t d1 = v16 + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4);
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
    }

    wg_wait<0>();
    reg_fence(S);
    reg_fence(O);
    if (MBAR) mbar_arrive(&empty_bar[kt % STAGES]);  // this thread is done with the stage

    if (need_mask) {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const int r = r0 + 8 * hr;
        const int pj = p0 + min(r >> 3, L - 1);
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int col = 8 * j + 2 * t4 + e;
            const int kp = kfirst + col;
            const bool ok = kp < seg_kend && kp <= pj && (window <= 0 || kp > pj - window);
            if (!ok) S[4 * j + 2 * hr + e] = -INFINITY;
          }
      }
    }
    // Online softmax against a lazily updated max m. Fast path: P = 2^(s*scale - m) with the
    // current m, accepted when every row's partial sum is <= 256 (so every P is exact in f16).
    // Otherwise (and while m is still -inf) the exact path takes the true row max, rescales O
    // and l, and recomputes P.
    uint32_t pa[4][4];
    float rs[2];
    auto exp_tile = [&]() {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const float base = m_r[hr] == -INFINITY ? 0.f : m_r[hr];
        uint32_t p[8];
        float f[8];  // the row sum adds the unrounded FP32 exponentials, as FA3 does
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float e0 = ex2(fmaf(S[4 * j + 2 * hr], sl2, -base)), e1 = ex2(fmaf(S[4 * j + 2 * hr + 1], sl2, -base));
          p[j] = pack_f16_rn(e0, e1);
          f[j] = e0 + e1;
          pa[j >> 1][(j & 1) * 2 + hr] = p[j];
        }
        rs[hr] = fsum8(f);
      }
    };
    exp_tile();
    const bool bad = (!(rs[0] <= 256.f) || !(rs[1] <= 256.f) || m_r[0] == -INFINITY || m_r[1] == -INFINITY);
    if (__any_sync(0xffffffffu, bad)) {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; j++) a[j] = fmaxf(S[4 * j + 2 * hr], S[4 * j + 2 * hr + 1]);
        a[0] = fmaxf(a[0], a[1]); a[2] = fmaxf(a[2], a[3]); a[4] = fmaxf(a[4], a[5]); a[6] = fmaxf(a[6], a[7]);
        a[0] = fmaxf(a[0], a[2]); a[4] = fmaxf(a[4], a[6]);
        float mx = fmaxf(a[0], a[4]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mnew = fmaxf(m_r[hr], mx * sl2);
        const float corr = ex2(m_r[hr] - (mnew == -INFINITY ? 0.f : mnew));
        m_r[hr] = mnew;
        l_r[hr] *= corr;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          O[4 * j + 2 * hr] *= corr;
          O[4 * j + 2 * hr + 1] *= corr;
        }
      }
      exp_tile();
    }
    l_r[0] += rs[0];
    l_r[1] += rs[1];

    fence_async();
    bar_named(1 + hh, 128);
    reg_fence(O);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgmma_pv(O, pa[kk], dv + kk * 128);
    wg_commit();
  }
  wg_wait<0>();
  reg_fence(O);
  pdl_launch();
  while (cseg < nseg) {
    finalize(cseg);
    cseg++;
    reset(cseg);
  }
}

template <int STAGES>
static size_t attn_wg_smem() { return 1024 + STAGES * 16384 + 8192 + 32768 + 2 * STAGES * 64 * 4; }

template <int STAGES>
static int attn_wg_wave() {
  static int wave = 0;
  if (!wave) {
    size_t smem = attn_wg_smem<STAGES>();
    auto kern = attn_wg_kernel<STAGES, true>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_wg_kernel<STAGES, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 256, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    wave = max(1, occ) * sms;
  }
  return wave;
}

// ---------------------------------------------------------------------------------------------
// 2b'. warp-specialized verify-block attention for full layers on page size 1: attn_wg_kernel's
// schedule, softmax and masking, one CTA of 640 threads per SM. Warpgroup 0 (32 registers) only
// streams the page table and the K/V rows into an 8-stage ring, up to LAG tiles in flight.
// Warpgroups 1-4 (112 registers) run QK, the V convert (under the QK), softmax and PV: warpgroup
// 1 + hh + 2 par owns KV head hp*2+hh on the CTA's tiles of parity par, with its own query tile and
// two f16 V buffers, and writes its own partial (rows par*64.. of the head's RP = 128), which the
// combine merges. Barriers: full (producer cp.async), empty (consumers done with the stage).
#ifndef WSK
#define WSK 1
#endif
#ifndef WSLAG
#define WSLAG 5
#endif
#ifndef WSTB
#define WSTB 1  // attn_ws one-request full layer: page-table loads before the cache length (see the kernel)
#endif
#ifndef WSLAG_FEW
#define WSLAG_FEW 2
#endif
#ifndef WSST
#define WSST 8
#endif
#ifndef WSPC
#define WSPC 0
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef CREG
#define CREG 112
#endif
// QP (one request, no RoPE): the consumers make their FP8 queries from qkv, so only the producer's gather of
// the tile holding the step's new keys waits for the prologue (which still writes them into the cache).
// QP == 2: no prologue at all; before gathering that tile, the producer of the CTA owning new keys writes them.
template <int STAGES, int LAG, int QP = 0, bool ADD = false, bool D1 = false, bool QV = false, int QL = 0>
__global__ void __launch_bounds__(640, 1) attn_ws_kernel(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    float* __restrict__ part_o, float2* __restrict__ part_ml,
    int B, int L, int Hq, int Hkv, int maxp, int window, int NC, float scale_log2_base,
    const __nv_bfloat16* __restrict__ qkv = nullptr, uint8_t* kcw = nullptr, uint8_t* vcw = nullptr,
    const float* __restrict__ v_scale = nullptr, const int64_t* __restrict__ cache_loc = nullptr,
    float* __restrict__ wacc = nullptr, int h16 = 0, int o32 = 0, int tb = 0, int tex = 0) {
  constexpr int RP = 128;
#ifndef WSB1C
#define WSB1C 1
#endif
  // QP == 2 runs only for one request on a full layer (host: wsqp): fold that in, so the instance carries no
  // multi-request or window code
  if constexpr (WSB1C && QP == 2) {
    B = 1;
    window = 0;
    o32 = 1;  // (host: wsqp also needs pools under 4 GB)
    // QL > 0 (host: L == QL): the query length too, so the row bounds fold away
    // (and the head counts: host also needs Hq == 16, Hkv == 2)
    if constexpr (QL > 0) {
      L = QL;
      Hq = 16;
      Hkv = 2;
      h16 = 1;  // (host: and h16, the normalized-partial store)
    }
  }
  // D1 (WSDEC): batched full-layer decode steps, one query token, so each consumer warpgroup's rows 8-63 are
  // padding: warps 1-3 skip their softmax (P = 0) and warp 0 its second row half
  if constexpr (D1) {
    L = 1;
    window = 0;
  }
  // QV with QL > 0 (host: batched full-layer verify with exactly QL query tokens): the query length is compile time
  if constexpr (QV && QL > 0) {
    L = QL;
    window = 0;
  }
  constexpr int STAGE_BYTES = 16384;
  constexpr int PTS = 16, PLA = LAG + 1;
  static_assert(LAG < STAGES && PLA < PTS, "ring sizes");
  extern __shared__ uint8_t smem_raw[];
  // aligned by an offset from smem_raw, so the compiler keeps it a shared-memory pointer (LDS/STS, not generic LD/ST)
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t v16base = sbase + STAGES * STAGE_BYTES;  // [4 consumers][2 bufs][64 keys][128 B] f16 V
  const uint32_t qsbase = v16base + 65536;                // [2 parities][64 rows][128 B]: both heads' FP8 queries
  int* s_pt = reinterpret_cast<int*>(smem + STAGES * STAGE_BYTES + 65536 + 16384);
  __shared__ int s_b[MAXSEG], s_t0[MAXSEG], s_t1[MAXSEG], s_tbeg[MAXSEG], s_tend[MAXSEG], s_st[MAXSEG], s_p0[MAXSEG];
  __shared__ int s_nseg, s_ntiles, s_dep;
  __shared__ __align__(8) uint64_t full_bar[STAGES], empty_bar[STAGES];
  constexpr int NV = 4;  // WSPC: f16 V slots [2 heads][64 keys][128 B], converted by the producer
  __shared__ __align__(8) uint64_t v16r_bar[NV], v16e_bar[NV];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, hp = blockIdx.y;
  const int R = 8 * L;

  // WSTB (one request, full layer): the tile-aligned split runs over the page table's capacity, so threads
  // 0-63 (the producer's page-table threads) issue the first PLA tiles' page-table loads beside the
  // cache-length load; the length then trims the range (every CTA writes its partial, empty or not)
  const bool wstb = WSTB && B == 1 && B1SCHED && window == 0;
  int st_t0 = 0, st_t1 = 0;
  if (wstb) {
    const int cap = maxp;  // (page size 1)
    // (the QL instances: T / NC and T % NC from the host, so no division sits before the page-table loads)
    const int T = (cap + 63) / 64, base = QL > 0 ? tb : T / NC, ex = QL > 0 ? tex : T - base * NC, a = c * base + min(c, ex);
    st_t0 = min(cap, 64 * a);
    st_t1 = min(cap, 64 * (a + base + (c < ex)));
    if (tid < 64) {
#pragma unroll
      for (int t = 0; t < PLA; t++) {
        const int kp = st_t0 + 64 * t + tid;
        if (kp < st_t1) cp_async4(smem_u32(s_pt + (t % PTS) * 64 + (PTV4 ? ((tid & 15) * 4 + (tid >> 4)) : tid)), page_table + kp);
      }
      cp_commit();
    }
    if (tid == 32) {
      int st, cs;
      req_range(cache_seqlens, 0, L, window, st, cs);
      const int len = cs - st;
      const int t0 = min(len, st_t0), t1 = min(len, st_t1);
      const int nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      s_b[0] = 0; s_t0[0] = t0; s_t1[0] = t1; s_st[0] = st; s_p0[0] = cs - L;
      s_tbeg[0] = 0; s_tend[0] = nt;
      s_nseg = 1;
      s_ntiles = nt;
      s_dep = nt > 0 && t1 > cs - L - st ? max(0, cs - L - st - t0) / 64 : INT_MAX;
    }
  } else if (B == 1 && B1SCHED) {
    // one request: its range split evenly over the NC CTAs, without the warp scans of the general case
    // (warp 1, so thread 0's barrier inits run beside it)
    if (tid == 32) {
      int st, cs;
      req_range(cache_seqlens, 0, L, window, st, cs);
      const int len = cs - st;
#if TALW
      // whole 64-key tiles per CTA, the extra ones to the CTAs dispatched first
      const int T = (len + 63) / 64, base = T / NC, ex = T - base * NC, a = c * base + min(c, ex);
      const int t0 = min(len, 64 * a), t1 = min(len, 64 * (a + base + (c < ex)));
#else
      const int t0 = (int)((long long)c * len / NC), t1 = (int)((long long)(c + 1) * len / NC);
#endif
      const bool ov = t0 < len && t1 > 0;  // (as the general case: an empty range still writes its partial)
      const int nt = ov && t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      s_b[0] = 0; s_t0[0] = t0; s_t1[0] = t1; s_st[0] = st; s_p0[0] = cs - L;
      s_tbeg[0] = 0; s_tend[0] = nt;
      s_nseg = ov ? 1 : 0;
      s_ntiles = nt;
      s_dep = ov && nt > 0 && t1 > cs - L - st ? max(0, cs - L - st - t0) / 64 : INT_MAX;
    }
  } else if (warp == 0) {
    // WSPEN: every request start but the first counts WSPEN virtual tokens (a CTA that switches requests
    // pays the segment switch, so it gets fewer keys)
    const int pen = B > 1 ? WSPEN : 0;
    long long T = (long long)pen * (B - 1);
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0;
      if (b < B) { int st, cs; req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
#pragma unroll
      for (int o = 16; o; o >>= 1) len += __shfl_xor_sync(0xffffffffu, len, o);
      T += len;
    }
    // 32-bit split when (c + 1) * T fits: the 64-bit division is a ~100-instruction subroutine
    long long g0, g1;
    if (T < (1LL << 23) && NC <= 512) {
      g0 = (long long)((unsigned)c * (unsigned)T / (unsigned)NC);
      g1 = (long long)((unsigned)(c + 1) * (unsigned)T / (unsigned)NC);
    } else {
      g0 = (long long)c * T / NC;
      g1 = (long long)(c + 1) * T / NC;
    }
    long long carry = 0;
    int nseg = 0, tiles = 0, dmin = INT_MAX;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0, st = 0, cs = 0;
      if (b < B) { req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
      int incl = len + (b > 0 && b < B ? pen : 0);
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
      long long E = carry + incl, S = E - len;
      bool ov = (b < B) && (g0 < E) && (g1 > S);
      int t0 = 0, t1 = 0, nt = 0;
      if (ov) {
        t0 = (int)(max(g0, S) - S);
        t1 = (int)(min(g1, E) - S);
        nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      }
      unsigned m = __ballot_sync(0xffffffffu, ov);
      int idx = nseg + __popc(m & ((1u << lane) - 1));
      int tincl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, tincl, o); if (lane >= o) tincl += v; }
      if (ov && idx < MAXSEG) {
        s_b[idx] = b; s_t0[idx] = t0; s_t1[idx] = t1; s_st[idx] = st; s_p0[idx] = cs - L;
        s_tbeg[idx] = tiles + tincl - nt; s_tend[idx] = tiles + tincl;
      }
      // first tile holding one of the step's new keys (written by the prologue)
      int dep = INT_MAX;
      if (ov && nt > 0 && t1 > cs - L - st) dep = tiles + tincl - nt + max(0, cs - L - st - t0) / 64;
#pragma unroll
      for (int o = 16; o; o >>= 1) dep = min(dep, __shfl_xor_sync(0xffffffffu, dep, o));
      dmin = min(dmin, dep);
      nseg += __popc(m);
      tiles += __shfl_sync(0xffffffffu, tincl, 31);
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) { s_nseg = min(nseg, MAXSEG); s_ntiles = tiles; s_dep = dmin; }
  }
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(&full_bar[s], WSPC ? 64 : 128);
      mbar_init(&empty_bar[s], WSPC ? 320 : 256);
    }
    for (int s = 0; s < NV; s++) {
      mbar_init(&v16r_bar[s], 64);
      mbar_init(&v16e_bar[s], 256);
    }
  }
  // Page-table ring starts as row 0, so rows past a segment's end (gathered unpredicated, then
  // masked) always read valid cache rows.
  for (int i = tid; i < PTS * 64; i += 640)
    if (!wstb || i >= PLA * 64) s_pt[i] = 0;  // (WSTB: the first PLA tiles' rows are in flight)
  __syncthreads();
  const int nseg = QP == 2 ? 1 : s_nseg, ntiles = s_ntiles;  // (QP == 2: one segment)
  const int rowstride = Hkv * 64;

#ifndef HOISTK
#define HOISTK 0
#endif
  const float ksc_in = HOISTK ? k_scale[0] : 0.f;
#ifndef WSPDL
#define WSPDL 0
#endif
  // The producer gathers the tiles before the first one holding a new key while the prologue still
  // runs; the consumers need its queries from the start.
#ifndef WSQD
#define WSQD 1
#endif
  // WSQD (D1): the consumers make their FP8 queries from qkv and wait for the prologue (the accumulator's zeros)
  // only before their first add; the producer waits at its first new-key tile
  // QV (NPV): batched full-layer verify blocks the same way (no prologue launch: queries, new K/V rows by the consumers)
  constexpr bool QD = (D1 || QV) && WSQD;
#ifndef WSDK
#define WSDK 1
#endif
  // WSDK (D1): no K/V write in the prologue either; the consumers write each new key row of a segment ending at
  // its request's last key, and the producer syncs with them before its first tile holding one
  constexpr bool DK = QD && WSDK;
  const int dep_tile = (WSPDL || QP || QD) ? s_dep : 0;
  if (QP == 2 || DK) {
  } else if ((QP || QD) ? (warp < 4 && dep_tile <= 0) : (warp >= 4 || dep_tile <= 0)) pdl_wait();
#ifndef WSEARLY
#define WSEARLY 0
#endif
  if (WSEARLY) pdl_launch();

  if (warp < 4) {
    // ---------------- producer warpgroup
    // ptxas does not limit this code to the count below, so it must stay above what the producer uses
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(PREG) : "memory");
#if WSPC
    if (warp >= 2) {
      // V converter (warps 2-3): tile t's V (both heads, FP8) -> f16 MN-major swizzled slot t % NV once
      // its rows landed; thread = key row
      const int ct = tid - 64, csw = ct & 7;
      for (int t = 0; t < ntiles; t++) {
        const int slot = t % NV;
        mbar_wait(&full_bar[t % STAGES], (t / STAGES) & 1);
        if (t >= NV) mbar_wait(&v16e_bar[slot], ((t / NV) - 1) & 1);
        const uint32_t src = sbase + (t % STAGES) * STAGE_BYTES + 8192 + ct * 128;
        const uint32_t dst = v16base + slot * 16384 + ct * 128;
#pragma unroll
        for (int q = 0; q < 8; q++) {
          const int ch = q >> 2, cc = q & 3;
          uint32_t x0, x1, x2, x3;
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(src + ((q ^ csw) << 4)));
          uint32_t y[8];
          e4m3x4_to_f16x4(x0, y[0], y[1]);
          e4m3x4_to_f16x4(x1, y[2], y[3]);
          e4m3x4_to_f16x4(x2, y[4], y[5]);
          e4m3x4_to_f16x4(x3, y[6], y[7]);
          const uint32_t d = dst + ch * 8192;
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d + (((2 * cc) ^ csw) << 4)), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d + (((2 * cc + 1) ^ csw) << 4)), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
        }
        mbar_arrive(&empty_bar[t % STAGES]);  // done reading the stage's V
        fence_async();
        mbar_arrive(&v16r_bar[slot]);
      }
      pdl_launch();
      return;
    }
#endif
    constexpr int NPW = WSPC ? 64 : 128, RS = NPW / 8, NK = 64 / RS;  // gather threads, row stride, rows each
    static_assert(!PTV4 || (NPW == 128 && NK == 4), "PTV4 needs 128 gather threads");
    const int chunk = tid & 7, rb = tid >> 3;  // rows rb + RS k, k < NK
#ifdef INSTR
    unsigned long long acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#endif
    int pt_seg = 0, pt_kp = 0, pt_end = 0;
    const int* pt_row = page_table;
    if (nseg > 0) {
      pt_kp = s_st[0] + s_t0[0];
      pt_end = s_st[0] + s_t1[0];
      pt_row = page_table + (int64_t)s_b[0] * maxp;
    }
    const uint32_t ptbase = smem_u32(s_pt);
    auto issue_pt = [&](int t) {
      if (t >= ntiles) return;
      if (tid < min(64, pt_end - pt_kp))
        cp_async4(ptbase + (((unsigned)t % PTS) * 64 + (PTV4 ? ((tid & 15) * 4 + (tid >> 4)) : tid)) * 4, pt_row + pt_kp + tid);
      pt_kp += 64;
      if (QP != 2 && pt_kp >= pt_end && pt_seg + 1 < nseg) {
        pt_seg++;
        pt_kp = s_st[pt_seg] + s_t0[pt_seg];
        pt_end = s_st[pt_seg] + s_t1[pt_seg];
        pt_row = page_table + (int64_t)s_b[pt_seg] * maxp;
      }
    };
    const uint8_t* kc_col = k_cache + hp * 128 + chunk * 16;
    const int64_t vdiff = v_cache - k_cache;
    const uint32_t coff = hp * 128 + chunk * 16;  // (OFF32: this thread's column in a row)
    // smem offset of row rb + 16k (all four rows share the swizzle rb & 7)
    const uint32_t dofs = rb * 128 + ((chunk ^ (rb & 7)) << 4);
    if (wstb) {
      for (int t = 0; t < PLA; t++)
        if (t < ntiles) pt_kp += 64;
    } else {
      for (int t = 0; t < PLA; t++) issue_pt(t);
    }
    cp_commit();
    cp_wait<0>();
    if (wstb && tid < 64) {
      // rows past the trimmed end read cache row 0, as in the zeroed ring
#pragma unroll
      for (int t = 0; t < PLA; t++)
        if (st_t0 + 64 * t + tid >= pt_end) s_pt[(t % PTS) * 64 + (PTV4 ? ((tid & 15) * 4 + (tid >> 4)) : tid)] = 0;
    }
    bar_named(5, NPW);
#ifndef PBAR
#define PBAR 1
#endif
    // PBAR: the ring barriers' shared addresses held in registers (opaque to ptxas), not rebuilt per tile from
    // SR_CgaCtaId
    uint32_t pfb = smem_u32(&full_bar[0]), peb = smem_u32(&empty_bar[0]);
    if (PBAR) asm volatile("" : "+r"(pfb), "+r"(peb));
#ifndef LAGX
#define LAGX 1
#endif
    // LAGX (one request): the CTAs with one tile more than the rest (the first T % NC) keep one more tile in
    // flight, so their larger share streams in about as fast as the others' (lag up to PLA keeps the page-table
    // entries visible: they went out with tile j - PLA's rows)
    int lagc = LAG;
    if (LAGX && wstb) {
      const int Tt = (maxp + 63) / 64;
      if (c < (QL > 0 ? tex : Tt - (Tt / NC) * NC)) lagc = LAG + 1;
    }
    int js = 0, jp = 0, ls = 0, lp = 0;  // RINGC: j % STAGES, (j / STAGES) & 1, and the same for j - lagc
    // OFF32: the loop in two copies, 32-bit row offsets when both pools are at most 4 GB (o32), else 64-bit
    auto ploop = [&](auto o32c) {
    constexpr bool O32 = decltype(o32c)::value;
    for (int j = 0; j < ntiles; j++) {
      // The page-table entries of tile j were issued with tile j - PLA's rows, so waiting for tile
      // j - LAG (all producer threads' copies) makes them visible.
      TSTAMP(pa0)
      if (j >= lagc) {
        if (PBAR) mbar_wait_a(pfb + 8 * (RINGC ? ls : (j - lagc) % STAGES), RINGC ? lp : ((j - lagc) / STAGES) & 1);
        else mbar_wait(&full_bar[(j - lagc) % STAGES], ((j - lagc) / STAGES) & 1);
      }
      TSTAMP(pa1)
      ACC(0, pa0, pa1)
      {
        if (j >= STAGES) {
          if (PBAR) mbar_wait_a(peb + 8 * (RINGC ? js : j % STAGES), RINGC ? jp ^ 1 : ((j / STAGES) - 1) & 1);
          else mbar_wait(&empty_bar[j % STAGES], ((j / STAGES) - 1) & 1);
        }
        if (QP == 2 || DK) {
          if (j == dep_tile) bar_named(11, 640);  // the consumers wrote this CTA's new K/V rows
        } else if (j == dep_tile && j > 0) pdl_wait();
        TSTAMP(pa2)
        ACC(1, pa1, pa2)
        issue_pt(j + PLA);
        const uint32_t kb = sbase + (RINGC ? js : j % STAGES) * STAGE_BYTES + dofs;
        const uint32_t pts = ptbase + ((unsigned)j % PTS) * 256 + (PTV4 ? rb * 16 : rb * 4);
        uint32_t pev[4] = {0u, 0u, 0u, 0u};
        if (PTV4) asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(pev[0]), "=r"(pev[1]), "=r"(pev[2]), "=r"(pev[3]) : "r"(pts) : "memory");
#pragma unroll
        for (int k = 0; k < NK; k++) {
          uint32_t pe;
          if (PTV4) pe = pev[k];
          else asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(pe) : "r"(pts + 4 * RS * k) : "memory");
          const uint8_t* src = kc_col + (size_t)pe * (uint32_t)rowstride;
          if constexpr (O32) {
            const uint32_t off = pe * (uint32_t)rowstride + coff;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 128 * RS * k), "l"(k_cache + off) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 128 * RS * k + 8192), "l"(v_cache + off) : "memory");
          } else {
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 128 * RS * k), "l"(src) : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 128 * RS * k + 8192), "l"(src + vdiff) : "memory");
          }
        }
        if (PBAR) asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(pfb + 8 * (RINGC ? js : j % STAGES)) : "memory");
        else mbar_cp_arrive(&full_bar[j % STAGES]);
        if (++js == STAGES) { js = 0; jp ^= 1; }
        if (j >= lagc && ++ls == STAGES) { ls = 0; lp ^= 1; }
      }
    }
    };
    if (OFF32 && o32) ploop(std::integral_constant<bool, true>{});
    else ploop(std::integral_constant<bool, false>{});
#ifdef INSTR
    if (lane == 0) for (int i = 0; i < 8; i++) g_dbg[((size_t)(blockIdx.x) * 20 + warp) * 8 + i] = acc[i];
#endif
    pdl_launch();
    return;
  }

  // ---------------- consumers: warpgroup 1 + ci, ci = hh + 2 par, owns KV head hp*2+hh on tiles of parity par;
  // warp w of it rows 16w.., lane rows g, g+8
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(CREG) : "memory");
  const float sl2 = scale_log2_base * (HOISTK ? ksc_in : k_scale[0]);
#ifndef WSU
#define WSU 1
#endif
  // WSU: the warpgroup index broadcast from lane 0, so ptxas knows it (and everything derived from it: the
  // descriptors, barrier addresses, ring indices, segment bounds) is warp-uniform
  const int wgu = WSU ? __shfl_sync(0xffffffffu, tid >> 7, 0) : tid >> 7;
  const int ci = wgu - 1, hh = ci & 1, par = ci >> 1, wtid = tid & 127, w = (WSU ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5) & 3;
  const int ntiles_c = WSU ? __shfl_sync(0xffffffffu, ntiles, 0) : ntiles;
  const uint32_t qs = qsbase + (QP ? 0 : par * 8192);
  const int g = lane >> 2, t4 = lane & 3;
  const int kvh = hp * 2 + hh;
  const int r0 = 16 * w + g;
#ifndef WSF8
#define WSF8 1
#endif
#ifndef WSF8QP
#define WSF8QP 1  // the one-request verify rows (QP) too
#endif
#ifndef LZH_F8
#define LZH_F8 0.f
#endif
static_assert(LZH_F8 == 0.f);
  // WSF8: PV in FP8 (E4M3 P and V, FP32 accumulators, as FA3). P is packed to E4M3 straight into the k32 A
  // fragment, V^T is built per tile as E4M3 [64 dims][keys] (both buffers in one 128-B-swizzled 8 KB tile, buffer b
  // in bytes 64 b..); the row sum l adds the unrounded FP32 exponentials
  constexpr bool F8 = WSF8 && (QP == 0 || WSF8QP);
#ifndef WSSWAB
#define WSSWAB 1
#endif
  // WSSWAB (D1): swap-AB. QK as S^T [64 keys x 8 heads] = K . Q^T (m64n8k32, K and Q from smem) and PV as
  // O^T [64 dims x 8 heads] = V^T . P^T (m64n8k32, P^T an E4M3 [8 heads][keys] tile past the V^T tile),
  // so no tensor work goes to the 56 padding rows; every warp's lanes hold keys 16w + g (+8) of heads 2t4 (+1)
#ifndef VTAB
#define VTAB 1
#endif
  constexpr bool SW = D1 && F8 && WSSWAB && VTAB && WSU;
#ifndef VRS
#define VRS 1
#endif
  // VRS (SW): PV's A operand V^T comes from registers (ldmatrix.trans of the stage + prmt), no V^T smem tile;
  // A row g of warp w is dim 16w + 2g, row g + 8 dim 16w + 2g + 1
  const bool pw = D1 && !SW && w > 0;  // (warp-uniform: rows 16w.. are all padding)
#ifndef WSSCH
#define WSSCH 1
#endif
#ifndef SCHH
#define SCHH 3.f
#endif
  // WSSCH (batched full-layer verify, QL instance): S from QK in f16 accumulators; P's E4M3 code bytes as
  // Schraudolph's linear-mantissa 2^x by two HFMA2 per score pair (code = round(8 (x - m + 7)), .sat clamps
  // below 2^-7) and one PRMT per four codes, no MUFU or F2FP; the row sum l comes out of PV through an E4M3 ones
  // block in V^T rows 64-71 (m64n72), so l sums exactly the P that PV used; the lazy reference m sits SCHH
  // binades under the row max, and a code >= 120 (P >= 256) redoes the tile
  constexpr bool SCH = WSSCH && F8 && !SW && QP == 0 && ADD && !D1 && QV && QL > 0;
  float S[32], O[SCH ? 36 : 32];
  uint32_t S16[16];
  uint32_t c0h[2] = {0u, 0u};
  float m_r[2], l_r[2];
  // nb: -(m_r, or 0 while -INF), the exponent offset; fresh: some row still has m_r == -INF (F8 path)
  float nb[2] = {0.f, 0.f};
  bool fresh = true;
  int cseg = 0;
  auto ofence = [&]() {
    if constexpr (SW) reg_fence4(O);
    else if constexpr (SCH) {
      reg_fence(O);
      reg_fence4(O + 32);
    } else reg_fence(O);
  };

  auto reset = [&](int seg) {
#pragma unroll
    for (int i = 0; i < 32; i++) O[i] = 0.f;
    if constexpr (SCH) {
#pragma unroll
      for (int i = 32; i < 36; i++) O[i] = 0.f;
      // the ones block (E4M3 1.0) in V^T rows 64-71, past the tile (rewritten here: PMERGE's hand-over overwrites it)
      asm volatile("st.shared.v2.b32 [%0], {%1, %1};\n" :: "r"(v16base + ci * 16384 + 8192 + 8 * wtid), "r"(0x38383838u) : "memory");
      c0h[0] = c0h[1] = 0u;
    }
    m_r[0] = m_r[1] = -INFINITY;
    l_r[0] = l_r[1] = 0.f;
    nb[0] = nb[1] = 0.f;
    fresh = true;
    if (QP && seg < nseg) {
      // this parity's 32 of the head's 64 rows into the tile both parities read: thread = (row, quarter)
      const int row = par * 32 + (wtid >> 2), qq = wtid & 3;
      const int j = row >> 3, gi = row & 7;
      const uint4* src = reinterpret_cast<const uint4*>(qkv + (int64_t)min(j, L - 1) * ((2 * Hq + 2 * Hkv) * 64) +
                                                        (kvh * 8 + gi) * 64 + 16 * qq);
      const uint4 x0 = src[0], x1 = src[1];
      const uint32_t w[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));
        ss += f.x * f.x + f.y * f.y;
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss / 64.f + 1e-5f);
      uint32_t o[4];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[2 * e]));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[2 * e + 1]));
        const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * r, f0.y * r), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * r, f1.y * r), __NV_SATFINITE, __NV_E4M3);
        o[e] = row < R ? ((uint32_t)p0 | ((uint32_t)p1 << 16)) : 0u;
      }
      const uint32_t dst = qsbase + row * 128 + (((4 * hh + qq) ^ (row & 7)) << 4);
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");
      fence_async();
      bar_named(12 + hh, 256);
    } else if (QV && QD && seg < nseg) {
      // this warpgroup's 64 rows (row = 8 token + q head of kvh) from qkv: thread = (row, quarter), rows past R zero
      const int b = s_b[seg];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int row = 32 * i + (wtid >> 2), qq = wtid & 3;
        const int j = row >> 3, gi = row & 7;
        const uint4* src = reinterpret_cast<const uint4*>(qkv + ((int64_t)b * L + min(j, L - 1)) * ((2 * Hq + 2 * Hkv) * 64) +
                                                          (kvh * 8 + gi) * 64 + 16 * qq);
        const uint4 x0 = src[0], x1 = src[1];
        const uint32_t wv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[e]));
          ss += f.x * f.x + f.y * f.y;
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float r = rsqrtf(ss / 64.f + 1e-5f);
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[2 * e]));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[2 * e + 1]));
          const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * r, f0.y * r), __NV_SATFINITE, __NV_E4M3);
          const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * r, f1.y * r), __NV_SATFINITE, __NV_E4M3);
          o[e] = row < R ? ((uint32_t)p0 | ((uint32_t)p1 << 16)) : 0u;
        }
        const uint32_t dst = qs + row * 128 + (((4 * hh + qq) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");
      }
      fence_async();
      bar_named(1 + ci, 128);
    } else if (QD && seg < nseg) {
      // one query token: rows 0-7 are the KV head's 8 q heads (warp 0: lane = (row, quarter)), rows 8-63 zero
      const int b = s_b[seg];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int q = wtid + 128 * i, row = q & 63, cc = q >> 6;
        if (!SW && row >= 8)
          asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(qs + row * 128 + (((4 * hh + cc) ^ (row & 7)) << 4)), "r"(0u) : "memory");
      }
      if (w == 0) {
        const int row = lane >> 2, qq = lane & 3;
        const uint4* src = reinterpret_cast<const uint4*>(qkv + (int64_t)b * ((2 * Hq + 2 * Hkv) * 64) + (kvh * 8 + row) * 64 + 16 * qq);
        const uint4 x0 = src[0], x1 = src[1];
        const uint32_t wv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[e]));
          ss += f.x * f.x + f.y * f.y;
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float r = rsqrtf(ss / 64.f + 1e-5f);
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[2 * e]));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[2 * e + 1]));
          const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * r, f0.y * r), __NV_SATFINITE, __NV_E4M3);
          const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * r, f1.y * r), __NV_SATFINITE, __NV_E4M3);
          o[e] = (uint32_t)p0 | ((uint32_t)p1 << 16);
        }
        const uint32_t dst = qs + row * 128 + (((4 * hh + qq) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");
      }
      fence_async();
      bar_named(1 + ci, 128);
    } else if (seg < nseg) {
      const int b = s_b[seg];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int q = wtid + 128 * i, row = q & 63, cc = q >> 6;
        const int j = row >> 3, gi = row & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < R) v = *reinterpret_cast<const uint4*>(q8 + (((int64_t)(b * L + j) * Hq) + kvh * 8 + gi) * 64 + 16 * cc);
        uint32_t dst = qs + row * 128 + (((4 * hh + cc) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      fence_async();
      bar_named(1 + ci, 128);
    }
  };

  auto finalize = [&](int seg) {
    if constexpr (SW) {
      // l: this thread's FP32 partial sums over its keys, summed over the warp's lanes g, then over the 4 warps
      float* sr = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES + 14336 + ci * 256) + 32;
#pragma unroll
      for (int cc = 0; cc < 2; cc++) {
        float l = l_r[cc];
        l += __shfl_xor_sync(0xffffffffu, l, 4);
        l += __shfl_xor_sync(0xffffffffu, l, 8);
        l += __shfl_xor_sync(0xffffffffu, l, 16);
        if (g == 0) sr[w * 8 + 2 * t4 + cc] = l;
      }
      bar_named(1 + ci, 128);
#pragma unroll
      for (int cc = 0; cc < 2; cc++) {
        const int q = 2 * t4 + cc;
        l_r[cc] = (sr[q] + sr[8 + q]) + (sr[16 + q] + sr[24 + q]);
      }
      float* xo = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES + (hh + 2) * 16384);
      float* xml = reinterpret_cast<float*>(s_pt + PTS * 64) + hh * 512;
      if (par == 1) {
#pragma unroll
        for (int i = 0; i < 4; i++) xo[i * 128 + wtid] = O[i];
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          xml[cc * 128 + wtid] = m_r[cc];
          xml[(2 + cc) * 128 + wtid] = l_r[cc];
        }
      }
      bar_named(6 + hh, 256);
      if (par == 0) {
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          const float m1 = xml[cc * 128 + wtid], l1 = xml[(2 + cc) * 128 + wtid];
          const float mn = fmaxf(m_r[cc], m1);
          const float bs = mn == -INFINITY ? 0.f : mn;
          const float f0 = ex2(m_r[cc] - bs), f1 = ex2(m1 - bs);
          m_r[cc] = mn;
          l_r[cc] = l_r[cc] * f0 + l1 * f1;
          O[cc] = O[cc] * f0 + xo[cc * 128 + wtid] * f1;
          O[2 + cc] = O[2 + cc] * f0 + xo[(2 + cc) * 128 + wtid] * f1;
        }
      }
      bar_named(8 + hh, 256);
      if (par == 1 || seg >= nseg) return;
      if (QD) pdl_wait();
      // O^T: row 16w + g + 8 (i >> 1) is a dim, column 2t4 + (i & 1) a query head; scaled by 2^m into the request's rows
      const int64_t gq = (((int64_t)hp * B + s_b[seg]) * 2 + hh) * R;
      const int64_t nacc = (int64_t)gridDim.y * B * 2 * R * 64;
#pragma unroll
      for (int cc = 0; cc < 2; cc++) {
        const int q = 2 * t4 + cc;
        const float f = ex2(m_r[cc]);
        float* dst = wacc + (gq + q) * 64 + 16 * w + (VRS ? 2 * g : g);
        asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(dst), "f"(O[cc] * f) : "memory");
        asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(dst + (VRS ? 1 : 8)), "f"(O[2 + cc] * f) : "memory");
        if (w == 0 && g == 0) asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(wacc + nacc + gq + q), "f"(l_r[cc] * f) : "memory");
      }
      return;
    } else {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      if constexpr (SCH) {
        // l: the ones block's column, the whole row's sum of its E4M3 P
        l_r[hr] = O[32 + 2 * hr];
        continue;
      }
      // l: the quad's FP32 partial sums of the row's unrounded exponentials
      float l = l_r[hr];
      l += __shfl_xor_sync(0xffffffffu, l, 1);
      l += __shfl_xor_sync(0xffffffffu, l, 2);
      l_r[hr] = l;
    }
    if (PMERGE) {
      // the two parities' partials of this head merge here: parity 1 hands its FP32 O (in its own, idle, f16 V
      // buffer space) and (m, l) over shared memory, parity 0 merges and writes the one partial
      float* xo = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES + (hh + 2) * 16384);
      float* xml = reinterpret_cast<float*>(s_pt + PTS * 64) + hh * 512;
      if (par == 1 && !(D1 && w != 0)) {
#pragma unroll
        for (int i = 0; i < 32; i++) xo[i * 128 + wtid] = O[i];
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          xml[hr * 128 + wtid] = m_r[hr];
          xml[(2 + hr) * 128 + wtid] = l_r[hr];
        }
      }
      bar_named(6 + hh, 256);
      if (par == 0 && !(D1 && w != 0)) {
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          const float m1 = xml[hr * 128 + wtid], l1 = xml[(2 + hr) * 128 + wtid];
          const float mn = fmaxf(m_r[hr], m1);
          const float bs = mn == -INFINITY ? 0.f : mn;
          const float f0 = ex2(m_r[hr] - bs), f1 = ex2(m1 - bs);
          m_r[hr] = mn;
          l_r[hr] = l_r[hr] * f0 + l1 * f1;
#pragma unroll
          for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              const int k = 4 * j + 2 * hr + e;
              O[k] = O[k] * f0 + xo[k * 128 + wtid] * f1;
            }
        }
      }
      bar_named(8 + hh, 256);
      if (par == 1) return;
    }
    if constexpr (ADD) {
      // REDM: the split's partial (both parities merged), scaled by 2^m, added into the request's rows
      // [hp][b][hh][R]; the logits are < 72 in log2 units, so 2^m keeps every partial in f32 range
      if (seg >= nseg) return;
      if (QD) pdl_wait();
      const int64_t gq = (((int64_t)hp * B + s_b[seg]) * 2 + hh) * R;
      const int64_t nacc = (int64_t)gridDim.y * B * 2 * R * 64;
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const int r = r0 + 8 * hr;
        if (r < R) {
          const float f = ex2(m_r[hr]);
          float* dst = wacc + (gq + r) * 64 + 2 * t4;
#pragma unroll
          for (int j = 0; j < 8; j++)
            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(dst + 8 * j), "f"(O[4 * j + 2 * hr] * f),
                         "f"(O[4 * j + 2 * hr + 1] * f) : "memory");
          if (t4 == 0) asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(wacc + nacc + gq + r), "f"(l_r[hr] * f) : "memory");
        }
      }
      return;
    }
    const int b = seg < nseg ? s_b[seg] : 0;
    const int64_t slotbase = ((int64_t)hp * (NC + B) + c + b) * (2 * RP) + hh * RP + par * 64;
    if (h16) {
      // H16 (one request): the partial as normalized FP32 O / l, one 16-B store per lane and sector
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const int r = r0 + 8 * hr;
        if (r < R) {
          const float inv = l_r[hr] > 0.f ? __fdividef(1.f, l_r[hr]) : 0.f;
          // lane t4's columns of blocks 2s and 2s + 1 as one 16-B store at float 16s + 4t4 (the same column order
          // as the original packed layout, so the readers' lane p holds column 16 (p >> 3) + 8 (p & 1) + 2 ((p >> 1) & 3))
          float* dstf = part_o + (slotbase + r) * 64 + 4 * t4;
#pragma unroll
          for (int sct = 0; sct < 4; sct++)
            *reinterpret_cast<float4*>(dstf + 16 * sct) =
                make_float4(O[8 * sct + 2 * hr] * inv, O[8 * sct + 2 * hr + 1] * inv, O[8 * sct + 4 + 2 * hr] * inv,
                            O[8 * sct + 4 + 2 * hr + 1] * inv);
          if (t4 == 0) part_ml[slotbase + r] = make_float2(m_r[hr], l_r[hr]);
        }
      }
      return;
    }
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int r = r0 + 8 * hr;
      if (r < R) {
        float* dst = part_o + (slotbase + r) * 64 + 2 * t4;
#pragma unroll
        for (int j = 0; j < 8; j++)
          *reinterpret_cast<float2*>(dst + 8 * j) = make_float2(O[4 * j + 2 * hr], O[4 * j + 2 * hr + 1]);
        if (t4 == 0) part_ml[slotbase + r] = make_float2(m_r[hr], l_r[hr]);
      }
    }
    }
  };

  // DEPH: the new-key rows' loads go out before the query prep's (their CTA was the straggler)
  uint2 xv = make_uint2(0u, 0u);
  int64_t loc = 0;
  const bool depc = QP == 2 && s_dep != INT_MAX;
  if (depc) {
    const int t = wtid >> 4, d = (wtid & 15) * 4;
    const __nv_bfloat16* rp = qkv + (int64_t)min(t, L - 1) * ((2 * Hq + 2 * Hkv) * 64) + (Hq + par * Hkv + kvh) * 64 + d;
    xv = *reinterpret_cast<const uint2*>(rp);
    loc = cache_loc[min(t, L - 1)];
  }
  reset(0);
#ifndef QKRS
#define QKRS 1
#endif
#ifndef VTAB
#define VTAB 1
#endif
  uint32_t qa[8];
  auto load_q = [&]() {
    if constexpr (F8 && VTAB && QKRS && QP == 0 && !SW) {
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const int row = 16 * w + g + 8 * (r & 1), chunk = 4 * hh + 2 * (r >> 2) + ((r >> 1) & 1);
        asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(qa[r]) : "r"(qs + row * 128 + ((chunk ^ (row & 7)) << 4) + 4 * t4) : "memory");
      }
    }
  };
  if constexpr (DK) {
    // the new key rows of the segments ending at their request's last key, head kvh: parity 0 writes K, 1 V;
    // thread = (n-th such segment mod 8, 4 dims)
    if (s_dep != INT_MAX) {
      const int k = wtid >> 4, d = (wtid & 15) * 4;
      const unsigned hm = 0xffffu << (lane & 16);
      const float dv = par == 0 ? k_scale[0] : v_scale[0];
      // (QV: each new key row the segment holds, row = (segment, token) pairs in order)
      for (int i = 0, n = 0; i < nseg; i++)
      for (int jt = 0; jt < (QV ? L : 1); jt++) {
        if (QV) {
          const int p = s_p0[i] + jt;
          if (p < s_st[i] + s_t0[i] || p >= s_st[i] + s_t1[i] || (n++ & 7) != k) continue;
        } else if (s_st[i] + s_t1[i] != s_p0[i] + 1 || (n++ & 7) != k) continue;
        const int b = s_b[i];
        const int64_t tk = QV ? (int64_t)b * L + jt : (int64_t)b;
        const uint2 xv = *reinterpret_cast<const uint2*>(qkv + tk * ((2 * Hq + 2 * Hkv) * 64) + (Hq + par * Hkv + kvh) * 64 + d);
        const int64_t loc = cache_loc[tk];
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 bb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        float ss = a.x * a.x + a.y * a.y + bb.x * bb.x + bb.y * bb.y;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(hm, ss, o);
        const float sc = par == 0 ? rsqrtf(ss / 64.f + 1e-5f) : 1.f;
        const __nv_fp8x2_storage_t q0 = __nv_cvt_float2_to_fp8x2(make_float2((a.x * sc) / dv, (a.y * sc) / dv), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t q1 = __nv_cvt_float2_to_fp8x2(make_float2((bb.x * sc) / dv, (bb.y * sc) / dv), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>((par == 0 ? kcw : vcw) + (loc * Hkv + kvh) * 64 + d) = (uint32_t)q0 | ((uint32_t)q1 << 16);
      }
      __threadfence_block();
      asm volatile("bar.arrive 11, 640;\n" ::: "memory");
    }
  }
  if (depc) {
    // the step's new keys in this CTA's range, head kvh: parity 0 writes K, parity 1 V; thread = (token, 4 dims)
    const int p0 = s_p0[0];
    const int lo = max(p0, s_st[0] + s_t0[0]) - p0, hi = min(p0 + L, s_st[0] + s_t1[0]) - p0;
    const int t = wtid >> 4, d = (wtid & 15) * 4;
    const bool mine = t >= lo && t < hi;
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 bb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    float ss = a.x * a.x + a.y * a.y + bb.x * bb.x + bb.y * bb.y;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float sc = par == 0 ? rsqrtf(ss / 64.f + 1e-5f) : 1.f;
    const float dv = par == 0 ? k_scale[0] : v_scale[0];
    const __nv_fp8x2_storage_t q0 = __nv_cvt_float2_to_fp8x2(make_float2((a.x * sc) / dv, (a.y * sc) / dv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t q1 = __nv_cvt_float2_to_fp8x2(make_float2((bb.x * sc) / dv, (bb.y * sc) / dv), __NV_SATFINITE, __NV_E4M3);
    if (mine)
      *reinterpret_cast<uint32_t*>((par == 0 ? kcw : vcw) + (loc * Hkv + kvh) * 64 + d) = (uint32_t)q0 | ((uint32_t)q1 << 16);
    __threadfence_block();
    asm volatile("bar.arrive 11, 640;\n" ::: "memory");
  }
  int seg_tend = 0, seg_k0 = 0, seg_kend = 0, seg_p0 = 0, seg_lim = 0, seg_wlo = 0;
  auto load_seg = [&](int s) {
    if (s < nseg) {
      auto U = [](int x) { return WSU ? __shfl_sync(0xffffffffu, x, 0) : x; };
      seg_tend = U(s_tend[s]);
      seg_p0 = U(s_p0[s]);
      const int st = U(s_st[s]);
      seg_k0 = st + U(s_t0[s]) - 64 * U(s_tbeg[s]);
      seg_kend = st + U(s_t1[s]);
      seg_lim = min(seg_kend - 1, seg_p0);
      seg_wlo = window > 0 ? seg_p0 + L - window : INT_MIN;
    } else {
      seg_tend = INT_MAX;
    }
  };
  load_seg(0);
  load_q();
  const uint64_t dq0 = gdesc(qs + 64 * hh), dq1 = gdesc(qs + 64 * hh + 32);
  const uint64_t dk0 = gdesc(sbase + 64 * hh);
  // this warpgroup's two f16 V buffers [64 keys][128 B], and this thread's convert offsets
  const uint32_t v16w = v16base + ci * 16384;
  const uint64_t dv0 = gdesc(v16w);
  uint32_t vt_ld = 0, vt_st = 0, vt_sel = 0;
  if constexpr (F8) {
    const int li = lane >> 3, lr = lane & 7;
    const int vkey = 16 * w + 2 * ((lr >> 1) + 4 * (lr & 1)) + ((lr & 1) ^ (li & 1));
    vt_ld = vkey * 128 + (((4 * hh + (li >> 1)) ^ (vkey & 7)) << 4);
    // VRS (SW): lane l reads key l (and 32 + l) of this warp's 16 dims, chunk 4hh + w, for ldmatrix.trans
    if constexpr (SW && VRS) vt_ld = lane * 128 + (((4 * hh + w) ^ (lane & 7)) << 4);
    const int dim = 16 * (li >> 1) + 4 * (lr >> 1) + (lr & 1) + 2 * ((li & 1) ^ (lr >> 2));
    vt_st = v16w + dim * 128 + ((w ^ (dim & 7)) << 4);
    vt_sel = ((g & 1) ? 0x1504u : 0x5140u) ^ ((lane & 2) ? 0x2222u : 0u);
  }
#ifndef VTAB
#define VTAB 1
#endif
  // VTAB (WSF8): this thread's V^T offsets, selector and the K / V^T descriptors' low words in a shared table
  // (past parity 0's V^T tiles, which PMERGE's hand-over never touches), re-read each tile: ptxas otherwise
  // rematerializes them from tid every tile
  const uint32_t vtab = v16base + (ci >> 1) * 16384 + 9216 + 16 * (wtid + 128 * (ci & 1));
  if constexpr (F8 && VTAB)
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(vtab), "r"((vt_ld << 16) | vt_sel), "r"(vt_st), "r"((uint32_t)dk0), "r"((uint32_t)dv0) : "memory");
  // (and the warpgroup's Q descriptor and barrier addresses, every thread writing the same 16 B)
  const uint32_t wtab = v16base + 13312 + 16 * ci;
  if constexpr (F8 && VTAB)
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(wtab), "r"((uint32_t)dq0), "r"(smem_u32(&full_bar[0])), "r"(smem_u32(&empty_bar[0])), "r"(0u) : "memory");
  const int crow = wtid & 63, cc0 = wtid >> 6, cc1 = cc0 + 2, csw = crow & 7;
  const uint32_t cvt_src = crow * 128 + (((4 * hh + cc0) ^ csw) << 4);
  const uint32_t cvt_s1 = (uint32_t)(crow * 128 + (((4 * hh + cc1) ^ csw) << 4)) - cvt_src;
  const uint32_t cvt_d00 = crow * 128 + (((2 * cc0) ^ csw) << 4), cvt_d01 = crow * 128 + (((2 * cc0 + 1) ^ csw) << 4);
  const uint32_t cvt_d10 = crow * 128 + (((2 * cc1) ^ csw) << 4), cvt_d11 = crow * 128 + (((2 * cc1 + 1) ^ csw) << 4);

#ifdef INSTR
  unsigned long long acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  TSTAMP(tstart)
#endif
#ifndef VTREG
#define VTREG 1
#endif
  // VTREG: the per-thread V^T offsets and selector held in two registers across the loop (opaque mov, so ptxas
  // can neither rematerialize them from tid nor needs the per-tile table load)
  uint32_t vr0 = 0, vr1 = 0;
  if constexpr (F8 && VTAB && WSU && VTREG) {
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vr0) : "r"((uint32_t)((vt_ld << 16) | vt_sel)));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vr1) : "r"((uint32_t)vt_st));
  }
  // SCH: x = S * slope (log2 units) with slope = 16 c1 exactly, c1 = sl2 / 16 in f16
  const __half c1r = __float2half_rn(sl2 * 0.0625f);
  const float slope = 16.f * __half2float(c1r);
  const uint32_t c1h = (uint32_t)__half_as_ushort(c1r) * 0x10001u;
  (void)slope; (void)c1h;
  int cs_ = par, cp_ = 0;  // RINGC: kt % STAGES, (kt / STAGES) & 1
  for (int kt = par; kt < ntiles_c; kt += 2) {
    // WS1SEG: QP == 2 has one segment ending at ntiles, so no segment switch in the loop
    if (QP != 2 && kt >= seg_tend) {
      wg_wait<0>();
      ofence();
      while (kt >= seg_tend) {
        finalize(cseg);
        cseg++;
        reset(cseg);
        load_seg(cseg);
      }
      load_q();
    }
    const int p0 = seg_p0;
    const int kfirst = seg_k0 + 64 * kt;
    const bool need_mask = kfirst + 63 > seg_lim || kfirst < seg_wlo;
    uint32_t vt0 = 0, vt1 = 0, vt2 = 0, vt3 = 0;
    if constexpr (F8 && VTAB && WSU && VTREG) {
      vt0 = vr0; vt1 = vr1;
    } else if constexpr (F8 && VTAB && WSU)
      asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(vt0), "=r"(vt1) : "r"(vtab) : "memory");
    else if constexpr (F8 && VTAB)
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(vt0), "=r"(vt1), "=r"(vt2), "=r"(vt3) : "r"(vtab) : "memory");
    uint32_t wq = 0, wfb = 0, web = 0, wz = 0;
    if constexpr (WSU) {
      wq = (uint32_t)dq0; wfb = smem_u32(&full_bar[0]); web = smem_u32(&empty_bar[0]);
      vt2 = (uint32_t)dk0; vt3 = (uint32_t)dv0;
    }
    (void)wz;
    if constexpr (F8 && VTAB && !WSU)
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(wq), "=r"(wfb), "=r"(web), "=r"(wz) : "r"(wtab) : "memory");
    const uint64_t dk = F8 && VTAB ? (0x4000004000000000ull | (vt2 + (uint32_t)((RINGC ? cs_ : kt % STAGES) * (STAGE_BYTES >> 4))))
                                   : dk0 + (uint32_t)((kt % STAGES) * (STAGE_BYTES >> 4));
    const uint64_t dv = F8 && VTAB ? (0x4000004000000000ull | (vt3 + (uint32_t)(((kt >> 1) & 1) * 4)))
                      : WSPC ? gdesc(v16base) + (uint32_t)(((kt % NV) * 16384 + hh * 8192) >> 4)
                      : F8 ? dv0 + (uint32_t)(((kt >> 1) & 1) * 4)
                             : dv0 + (uint32_t)(((kt >> 1) & 1) * 512);

    TSTAMP(c0)
    if constexpr (F8 && VTAB) mbar_wait_a(wfb + 8 * (RINGC ? cs_ : kt % STAGES), RINGC ? cp_ : (kt / STAGES) & 1);
    else mbar_wait(&full_bar[kt % STAGES], (kt / STAGES) & 1);
    TSTAMP(c1)
    ACC(0, c0, c1)
    fence_async();
    // QK^T (FP8 wgmma)
    float s4[4];
    if constexpr (SCH) reg_fence16u(S16);
    else if constexpr (!SW) reg_fence(S);
    wg_fence();
    if constexpr (SW) {
      wgmma_qk8(s4, dk, dq0, 0);
      wgmma_qk8(s4, dk + 2, dq1, 1);
    } else if constexpr (F8 && VTAB) {
      if constexpr (SCH) {
        wgmma_qkr16(S16, qa, dk, 0);
        wgmma_qkr16(S16, qa + 4, dk + 2, 1);
      } else if constexpr (QKRS && QP == 0) {
        wgmma_qkr(S, qa, dk, 0);
        wgmma_qkr(S, qa + 4, dk + 2, 1);
      } else {
      wgmma_qk(S, 0x4000004000000000ull | wq, dk, 0);
      wgmma_qk(S, 0x4000004000000000ull | (wq + 2), dk + 2, 1);
      }
    } else {
      wgmma_qk(S, dq0, dk, 0);
      wgmma_qk(S, dq1, dk + 2, 1);
    }
    wg_commit();
    // this head's V (FP8) -> f16 MN-major swizzled tile, overlapping the QK
    uint32_t va[2][4];
    if constexpr (SW && VRS) {
      // keys 32s + l (lane l's row): thread (g, t4) gets keys 2t4, 2t4 + 1 of each 8 at dims 2g, 2g + 1; the k32 A
      // fragment's bytes 4t4 + j are keys 2t4 + {0, 1, 8, 9}[j] of each 16, the P^T tile's logical key order
      const uint32_t la = sbase + (RINGC ? cs_ : kt % STAGES) * STAGE_BYTES + 8192 + (vt0 >> 16);
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        uint32_t x0, y0, x1, y1;
        ldsm_x4_t(la + ks * 4096, x0, y0, x1, y1);
        va[ks][0] = prmt2(x0, y0, 0x6420u);
        va[ks][1] = prmt2(x0, y0, 0x7531u);
        va[ks][2] = prmt2(x1, y1, 0x6420u);
        va[ks][3] = prmt2(x1, y1, 0x7531u);
      }
    } else if constexpr (F8) {
      // E4M3 V^T: warp w writes logical keys 16w.. (key 2t+{0,1,8,9}[i] at logical 4t+i in each 16), all 64 dims.
      // ldmatrix row r of matrix 2p+x: key 2m + ((r&1)^x), m = (r>>1) + 4(r&1) (bank-conflict free); prmt pairs
      // the keys (selector by g parity); stmatrix.trans writes dims (lanes t4 >= 2 swap their dim pairs, conflict free)
      const uint32_t la = sbase + (RINGC ? cs_ : kt % STAGES) * STAGE_BYTES + 8192 + (VTAB ? vt0 >> 16 : vt_ld);
      const uint32_t sa = (VTAB ? vt1 : vt_st) ^ (((kt >> 1) & 1) << 6);
      const uint32_t vsel = VTAB ? vt0 & 0xffffu : vt_sel;
#pragma unroll
      for (int p = 0; p < 2; p++) {
        uint32_t x0, y0, x1, y1;
        ldsm_x4(p ? la ^ 32 : la, x0, y0, x1, y1);
        const uint32_t u0 = prmt2(x0, y0, vsel), v0 = prmt2(x0, y0, vsel ^ 0x2222);
        const uint32_t u1 = prmt2(x1, y1, vsel), v1 = prmt2(x1, y1, vsel ^ 0x2222);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                     :: "r"(sa + p * 4096), "r"(u0), "r"(v0), "r"(u1), "r"(v1) : "memory");
      }
    } else if (!WSPC) {
      const uint32_t vsrc = sbase + (kt % STAGES) * STAGE_BYTES + 8192 + cvt_src;
      const uint32_t vdst = v16w + ((kt >> 1) & 1) * 8192;
#pragma unroll
      for (int i = 0; i < 2; i++) {
        uint32_t x0, x1, x2, x3;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vsrc + (i ? cvt_s1 : 0)));
        uint32_t y[8];
        e4m3x4_to_f16x4(x0, y[0], y[1]);
        e4m3x4_to_f16x4(x1, y[2], y[3]);
        e4m3x4_to_f16x4(x2, y[4], y[5]);
        e4m3x4_to_f16x4(x3, y[6], y[7]);
        const uint32_t d0 = vdst + (i ? cvt_d10 : cvt_d00), d1 = vdst + (i ? cvt_d11 : cvt_d01);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
      }
    }
    TSTAMP(c2)
    ACC(1, c1, c2)
    wg_wait<0>();
    if constexpr (SW) reg_fence4(s4);
    else if constexpr (SCH) reg_fence16u(S16);
    else reg_fence(S);
    ofence();
    TSTAMP(c3)
    ACC(2, c2, c3)
    if constexpr (F8 && VTAB) asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(web + 8 * (RINGC ? cs_ : kt % STAGES)) : "memory");
    else mbar_arrive(&empty_bar[kt % STAGES]);  // done with the stage's K and V
    if (WSPC && kt >= 2) mbar_arrive(&v16e_bar[(kt - 2) % NV]);  // PV of this pair's previous tile is done

    if constexpr (SW) {
      // s4[i]: key kfirst + 16w + g + 8 (i >> 1), head 2t4 + (i & 1)
      if (need_mask) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int kp = kfirst + 16 * w + g + 8 * (i >> 1);
          if (!(kp < seg_kend && kp <= p0)) s4[i] = -INFINITY;
        }
      }
      float p[4];
      bool bad = m_r[0] == -INFINITY || m_r[1] == -INFINITY;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        p[i] = ex2(fmaf(s4[i], sl2, -(m_r[i & 1] == -INFINITY ? 0.f : m_r[i & 1])));
        bad = bad || !(p[i] <= 384.f);
      }
      // lazy max: the heads' running max moves (for the whole warpgroup) only when some P would leave E4M3's range
      if (bar_or(1 + ci, 128, bad)) {
        float* sr = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES + 14336 + ci * 256);
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          float mx = fmaxf(s4[cc], s4[2 + cc]);
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
          if (g == 0) sr[w * 8 + 2 * t4 + cc] = mx;
        }
        bar_named(1 + ci, 128);
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          const int q = 2 * t4 + cc;
          const float mx = fmaxf(fmaxf(sr[q], sr[8 + q]), fmaxf(sr[16 + q], sr[24 + q]));
          const float mnew = fmaxf(m_r[cc], mx * sl2 + LZH_F8);
          const float corr = ex2(m_r[cc] - (mnew == -INFINITY ? 0.f : mnew));
          m_r[cc] = mnew;
          l_r[cc] *= corr;
          O[cc] *= corr;
          O[2 + cc] *= corr;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) p[i] = ex2(fmaf(s4[i], sl2, -(m_r[i & 1] == -INFINITY ? 0.f : m_r[i & 1])));
      }
      // P^T word (head q, keys 2j.. of block w's V^T order): bytes (key g, g ^ 1 of the lane pair) x (h = 0, 1)
      uint16_t b0, b1;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(b0) : "f"(p[2]), "f"(p[0]));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(b1) : "f"(p[3]), "f"(p[1]));
      const bool odd = g & 1;
      const uint32_t recv = __shfl_xor_sync(0xffffffffu, odd ? (uint32_t)b0 : (uint32_t)b1, 4);
      const uint32_t word = odd ? prmt2(recv, (uint32_t)b1, 0x5140u) : prmt2((uint32_t)b0, recv, 0x5140u);
      const int q = 2 * t4 + (int)odd;
      const uint32_t pa_ = v16w + 8192 + q * 128 + ((((4 * ((kt >> 1) & 1)) + w) ^ q) << 4) + 4 * (g >> 1);
      asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(pa_), "r"(word) : "memory");
      l_r[0] += p[0] + p[2];
      l_r[1] += p[1] + p[3];
      fence_async();
      bar_named(1 + ci, 128);
      reg_fence4(O);
      wg_fence();
      if constexpr (VRS) {
        wgmma_pv8r(O, va[0], dv + 512);
        wgmma_pv8r(O, va[1], dv + 514);
      } else {
        wgmma_qk8(O, dv, dv + 512, 1);
        wgmma_qk8(O, dv + 2, dv + 514, 1);
      }
      wg_commit();
      cs_ += 2;
      if (cs_ >= STAGES) { cs_ -= STAGES; cp_ ^= 1; }
      continue;
    }

    if (need_mask && !pw) {
#pragma unroll
      for (int hr = 0; hr < (D1 ? 1 : 2); hr++) {
        const int r = r0 + 8 * hr;
        const int pj = p0 + min(r >> 3, L - 1);
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int col = 8 * j + 2 * t4 + e;
            const int kp = kfirst + col;
            const bool ok = kp < seg_kend && kp <= pj && (window <= 0 || kp > pj - window);
            if constexpr (SCH) {
              if (!ok) S16[2 * j + hr] = (S16[2 * j + hr] & (e ? 0x0000ffffu : 0xffff0000u)) | (e ? 0xfc000000u : 0x0000fc00u);
            } else
            if (!ok) S[4 * j + 2 * hr + e] = -INFINITY;
          }
      }
    }
    // Lazy-max online softmax, as in attn_wg_kernel.
    uint32_t pa[4][4];
    float rs[2];
    auto exp_tile = [&]() {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const float base = m_r[hr] == -INFINITY ? 0.f : m_r[hr];
        uint32_t p[8];
        float f[8];  // the row sum adds the unrounded FP32 exponentials, as FA3 does
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float e0 = ex2(fmaf(S[4 * j + 2 * hr], sl2, -base)), e1 = ex2(fmaf(S[4 * j + 2 * hr + 1], sl2, -base));
          p[j] = pack_f16_rn(e0, e1);
          f[j] = e0 + e1;
          pa[j >> 1][(j & 1) * 2 + hr] = p[j];
        }
        rs[hr] = fsum8(f);
      }
    };
    uint32_t p8[2][4];
    float rs8[2] = {0.f, 0.f};
    // P in E4M3 into the k32 A fragment: chunk c, reg 2h + hr holds keys 32c + 16h + 2t4 + {0, 1, 8, 9};
    // rs8: this thread's FP32 sum of the unrounded exponentials of each row, as FA3 sums its FP32 P
    auto exp_tile8 = [&]() -> bool {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        if (D1 && hr == 1) {
          p8[0][1] = p8[0][3] = p8[1][1] = p8[1][3] = 0u;
          rs8[1] = 0.f;
          continue;
        }
        const float base = nb[hr];
        float f[4];
#pragma unroll
        for (int cq = 0; cq < 2; cq++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int j = 4 * cq + 2 * h;
            const float e0 = ex2(fmaf(S[4 * j + 2 * hr], sl2, base)), e1 = ex2(fmaf(S[4 * j + 2 * hr + 1], sl2, base));
            const float e2 = ex2(fmaf(S[4 * j + 4 + 2 * hr], sl2, base)), e3 = ex2(fmaf(S[4 * j + 4 + 2 * hr + 1], sl2, base));
            const uint32_t x = f32x4_to_e4m3x4(e0, e1, e2, e3);
            f[2 * cq + h] = (e0 + e1) + (e2 + e3);
            p8[cq][2 * h + hr] = x;
          }
        rs8[hr] = (f[0] + f[1]) + (f[2] + f[3]);
      }
      // the exponentials are >= 0, so a partial sum within E4M3's largest (448) bounds each P (and catches NaN)
      return !(rs8[0] <= 448.f) || !(rs8[1] <= 448.f);
    };
    // SCH: two HFMA2 per score pair give 1024 + round(8 (x - m + 7)) (.sat: 0 below 2^-7 of 2^m), whose low
    // bytes are the E4M3 codes; a code >= 127 (NaN, or past 448) redoes the tile
    auto exp_sch = [&]() -> bool {
      uint32_t ov = 0u;
#pragma unroll
      for (int hr = 0; hr < 2; hr++)
#pragma unroll
        for (int cq = 0; cq < 2; cq++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int j = 4 * cq + 2 * h;
            uint32_t a = hfma2_sat(S16[2 * j + hr], c1h, c0h[hr]);
            uint32_t b = hfma2_sat(S16[2 * j + 2 + hr], c1h, c0h[hr]);
            a = hfma2_u(a, 0x58005800u, 0x64006400u);
            b = hfma2_u(b, 0x58005800u, 0x64006400u);
            const uint32_t x = prmt2(a, b, 0x6420u);
            p8[cq][2 * h + hr] = x;
            ov |= x + 0x01010101u;
          }
      return (ov & 0x80808080u) != 0u;
    };
    bool bad = true;
    if constexpr (SCH) {
      if (!WSSKIP || !fresh) bad = exp_sch() || fresh;
    } else if constexpr (F8 && D1) {
      if (pw) {
#pragma unroll
        for (int i = 0; i < 8; i++) p8[i >> 2][i & 3] = 0u;
        bad = false;
      } else if (!WSSKIP || !fresh) bad = exp_tile8() || fresh;
    } else if constexpr (F8) {
      if (!WSSKIP || !fresh) bad = exp_tile8() || fresh;
    } else
    if (!WSSKIP || m_r[0] != -INFINITY) {
      exp_tile();
      bad = !(rs[0] <= LZT_WS) || !(rs[1] <= LZT_WS) || m_r[0] == -INFINITY || m_r[1] == -INFINITY;
    }
#ifdef INSTR
    if (__any_sync(0xffffffffu, bad)) acc[6]++;
#endif
    if constexpr (SCH) {
    if (__any_sync(0xffffffffu, bad)) {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        uint32_t a2 = S16[hr];
#pragma unroll
        for (int j = 1; j < 8; j++) a2 = hmax2_u(a2, S16[2 * j + hr]);
        float mx = fmaxf(__half2float(__ushort_as_half((unsigned short)(a2 & 0xffffu))),
                         __half2float(__ushort_as_half((unsigned short)(a2 >> 16))));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mnew = fmaxf(m_r[hr], mx * slope - SCHH);
        if (mnew != -INFINITY) {
          // the reference the f16 offset c0 = (56 - 8 m) / 128 actually encodes (a fixed point of this map)
          const __half c0 = __float2half_rn((56.f - 8.f * mnew) * 0.0078125f);
          const float meff = (56.f - 128.f * __half2float(c0)) * 0.125f;
          const float corr = ex2(m_r[hr] - meff);
          m_r[hr] = meff;
          c0h[hr] = (uint32_t)__half_as_ushort(c0) * 0x10001u;
#pragma unroll
          for (int j = 0; j < 9; j++) {
            O[4 * j + 2 * hr] *= corr;
            O[4 * j + 2 * hr + 1] *= corr;
          }
        }
      }
      fresh = m_r[0] == -INFINITY || m_r[1] == -INFINITY;
      exp_sch();
    }
    } else if (__any_sync(0xffffffffu, bad)) {
#pragma unroll
      for (int hr = 0; hr < (D1 ? 1 : 2); hr++) {
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; j++) a[j] = fmaxf(S[4 * j + 2 * hr], S[4 * j + 2 * hr + 1]);
        a[0] = fmaxf(a[0], a[1]); a[2] = fmaxf(a[2], a[3]); a[4] = fmaxf(a[4], a[5]); a[6] = fmaxf(a[6], a[7]);
        a[0] = fmaxf(a[0], a[2]); a[4] = fmaxf(a[4], a[6]);
        float mx = fmaxf(a[0], a[4]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mnew = fmaxf(m_r[hr], mx * sl2 + (F8 ? LZH_F8 : LZH_WS));
        const float corr = ex2(m_r[hr] - (mnew == -INFINITY ? 0.f : mnew));
        m_r[hr] = mnew;
        nb[hr] = mnew == -INFINITY ? 0.f : -mnew;
        l_r[hr] *= corr;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          O[4 * j + 2 * hr] *= corr;
          O[4 * j + 2 * hr + 1] *= corr;
        }
      }
      fresh = D1 ? m_r[0] == -INFINITY : m_r[0] == -INFINITY || m_r[1] == -INFINITY;
      if constexpr (F8) exp_tile8();
      else exp_tile();
    }
    if constexpr (SCH) {
    } else if constexpr (F8) {
      l_r[0] += rs8[0];
      l_r[1] += rs8[1];
    } else {
      l_r[0] += rs[0];
      l_r[1] += rs[1];
    }
    TSTAMP(c4)
    ACC(3, c3, c4)
    if (WSPC) {
      mbar_wait(&v16r_bar[kt % NV], (kt / NV) & 1);
    } else {
      fence_async();
      bar_named(1 + ci, 128);
    }
    TSTAMP(c5)
    ACC(4, c4, c5)
    ofence();
    wg_fence();
    if constexpr (SCH) {
      wgmma_pv8x(O, p8[0], dv);
      wgmma_pv8x(O, p8[1], dv + 2);
    } else if constexpr (F8) {
      wgmma_pv8(O, p8[0], dv);
      wgmma_pv8(O, p8[1], dv + 2);
    } else {
#pragma unroll
      for (int kk = 0; kk < 4; kk++) wgmma_pv(O, pa[kk], dv + kk * 128);
    }
    wg_commit();
    cs_ += 2;
    if (cs_ >= STAGES) { cs_ -= STAGES; cp_ ^= 1; }
#ifdef INSTR
    TSTAMP(c6)
    ACC(5, c5, c6)
    acc[7]++;
#endif
  }
  wg_wait<0>();
  ofence();
#ifdef INSTR
  { TSTAMP(tend) acc[6] |= (unsigned long long)(tend - tstart) << 20; }
  if (lane == 0) for (int i = 0; i < 8; i++) g_dbg[((size_t)(blockIdx.x) * 20 + warp) * 8 + i] = acc[i];
#endif
  pdl_launch();
  if constexpr (QP == 2) {
    finalize(0);
  } else {
    while (cseg < nseg) {
      finalize(cseg);
      cseg++;
      reset(cseg);
    }
  }
}

#ifndef WSQP
#define WSQP 2
#endif
#ifndef WSQL8
#define WSQL8 1
#endif
template <int STAGES>
static size_t attn_ws_smem() { return 1024 + STAGES * 16384 + 65536 + 16384 + 16 * 64 * 4 + 4096; }

template <int STAGES, int LAG>
static int attn_ws_wave() {
  static int wave = 0;
  if (!wave) {
    size_t smem = attn_ws_smem<STAGES>();
    auto kern = attn_ws_kernel<STAGES, LAG>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW, WSQP>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW, WSQP, false, false, false, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, LAG, WSQP>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, LAG, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, LAG, 0, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW, 0, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW, 0, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW, 0, true, false, true, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, LAG, 0, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, LAG, 0, true, false, true, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 640, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    wave = max(1, occ) * sms;
  }
  return wave;
}

// ---------------------------------------------------------------------------------------------
// 2c. sliding-window verify blocks: cluster helpers
DEVI void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
DEVI int cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return (int)r;
}
// RMSNorm (and interleaved RoPE with the token's cos/sin) of one 64-wide head, lane holding 2 values.
DEVI float2 norm_rope(uint32_t xb, float theta, float2 csn) {
  __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&xb);
  float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
  const float r = rsqrtf(warp_sum(x0 * x0 + x1 * x1) / 64.f + 1e-5f);
  x0 *= r;
  x1 *= r;
  if (theta > 0.f) {
    const float y0 = x0 * csn.x - x1 * csn.y, y1 = x0 * csn.y + x1 * csn.x;
    x0 = y0;
    x1 = y1;
  }
  return make_float2(x0, x1);
}

// ---------------------------------------------------------------------------------------------
// 2d. sliding-window blocks of 2-8 tokens, the whole step in one kernel: a cluster of CL 128-thread CTAs
// per (request, KV head), one warpgroup and ~48 KB of shared memory per CTA, so up to four fit on an SM.
// Each CTA normalizes and ropes the block's queries itself and runs attn_wg_kernel's core over its share
// of the window's 64-key tiles (counted back from the newest key); the CTA holding the newest tile also
// writes the new K/V rows into the cache and patches them into that tile in shared memory, so its gather
// never waits for the cache write. The partials merge through distributed shared memory, each rank
// finishing its share of the 64 rows with RMSNorm x sigmoid(gate). K and Q tiles are 64-byte rows with
// the 64-byte swizzle.
DEVI uint64_t gdesc64(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)32 << 32) | ((uint64_t)2 << 62);
}
DEVI uint32_t swz64(int row, int c) { return row * 64 + ((c ^ ((row >> 1) & 3)) << 4); }
// non-volatile forms for the merge, which follows a cluster barrier: all of a thread's remote loads can
// then be in flight together
DEVI uint32_t mapa_nv(uint32_t a, int rank) {
  uint32_t r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI uint32_t cluster_sync_tok() {  // cluster barrier; returns 0, which addresses add to stay after it
  uint32_t t;
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\nmov.u32 %0, 0;\n"
               : "=r"(t) :: "memory");
  return t;
}
DEVI float2 ld_cluster_nv(uint32_t a) {
  float2 v;
  asm("ld.shared::cluster.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
  return v;
}

#ifndef NWSCS
#define NWSCS 1
#endif
#ifndef NWS
#define NWS 1
#endif
#ifndef NWC16
#define NWC16 3
#endif
#ifndef NWC32
#define NWC32 2
#endif
#ifndef NWST
#define NWST 2
#endif
#ifndef NWN16
#define NWN16 3
#endif
#ifndef NWN32
#define NWN32 3
#endif
#ifndef NWS16
#define NWS16 0
#endif
#ifndef NWFI
#define NWFI 1
#endif
#ifndef NWPS1
#define NWPS1 1
#endif
#ifndef MRG2
#define MRG2 1
#endif
#ifndef QS2
#define QS2 1
#endif
#ifndef QS2MAX
#define QS2MAX 2
#endif
#ifndef SL1FXB
#define SL1FXB 1
#endif
#ifndef VCW
#define VCW 1
#endif
// VB: f16 V buffers (1 waits for the previous PV before converting, and saves 6 KB of shared memory)
// LT > 0: compiled for q_len LT (the decode step and the 8-token verify block), so the block-length
// loops and masks fold away; LT = 0 takes q_len at run time.
#ifndef WSG
#define WSG 1  // sl1 WS2: shuffled page table + 4 lanes per row
#endif
// WS2: a 256-thread CTA; warps 0-3 gather one key per thread (all of the rank's tiles at once, which needs
// n <= STAGES) and then run the tile loop and merge, while warps 4-7 prep all of the block's query rows
// locally (and, on rank 0, the new rows), so there is no cluster query exchange; they exit after the prep.
// RopeTab: theta^(-2 i / 64) for i < 32, filled per call on the host from a table built once per theta
struct RopeTab { float v[32]; };
static RopeTab g_rt;
template <int CL, int STAGES, bool PUSH, int VB = 2, int LT = 0, bool WS = false, bool WS2 = false, bool QS = false,
          bool PS1 = false, int NW = 1, bool FXB = false>
__global__ void __launch_bounds__(NW > 1 ? 128 * NW : (WS2 ? 256 : 128), NW > 1 ? 1 : (WS2 ? 1 : (CL == 5 ? 3 : 4))) attn_sl1_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int L_arg, int Hq, int Hkv, int ps, int maxp,
    int window, float theta, float scale_log2_base, __grid_constant__ const RopeTab rt) {
  if constexpr (PS1) {  // page size 1 and the TP8 heads (16 q, 2 kv) fixed at compile time, so the index math folds away
    ps = 1;
    Hq = 16;
    Hkv = 2;
  }
  const int L = LT ? LT : L_arg;
  constexpr int STAGE_BYTES = 8192;  // K [64 keys][64 B] then V [64 keys][64 B]
  extern __shared__ uint8_t smem_raw[];
  // aligned by an offset from smem_raw, so the compiler keeps it a shared-memory pointer (LDS/STS, not generic LD/ST)
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t qs = sbase + STAGES * STAGE_BYTES;  // [64 rows][64 B] FP8 queries
  const uint32_t v16base = qs + 4096;                // [2 bufs][64 keys][128 B] f16 V; first the raw q/k/v rows
  constexpr int VREG = VB == 2 ? 16384 : 10240;  // (at least the raw q rows and the writer's rows)
  float2* s_csn = reinterpret_cast<float2*>(smem + STAGES * STAGE_BYTES + 4096 + VREG);  // [8 tokens][32]
  // the block's new rows as an 8-key K tile (FP8, 64 B swizzle) and a 16-key f16 V tile (128 B swizzle)
  const uint32_t mk = smem_u32(s_csn) + 2048, mv = mk + 1024;
  // NW > 1: NW consumer warpgroups per CTA; warpgroup wgi runs the rank's tiles wgi, wgi + NW, .. with its own
  // stages, f16 V buffers and barriers (warpgroup 0 in the regions above, the others past the merge buffer);
  // their FP32 partials combine in shared memory into warpgroup 0's registers before the cluster merge
  constexpr bool MW = NW > 1;
  // FI: the tiles each warpgroup issues before its loop (MW); the rest of its first STAGES issue right after
  // tile 0's QK, so the front's gather traffic does not delay tile 0
  constexpr int FI = (MW && NWFI > 0 && NWFI < STAGES) ? NWFI : STAGES;
  static_assert(!MW || (!WS && !WS2 && !QS && PUSH && VB == 2 && LT == 8), "NW > 1: the sliding-verify instance only");
  constexpr uint32_t XOFF = (STAGES * STAGE_BYTES + 4096 + VREG + 5120 + CL * ((64 + CL - 1) / CL) * 264 + 1023) & ~1023u;
  constexpr uint32_t WGB = (STAGES + VB) * 8192;
  const int wgi = MW ? (int)(threadIdx.x >> 7) : 0;
  const bool wg0 = wgi == 0;
  const uint32_t sb = wgi ? sbase + XOFF + (wgi - 1) * WGB : sbase;    // this warpgroup's stages
  const uint32_t v16b = wgi ? sb + STAGES * STAGE_BYTES : v16base;      // and its f16 V buffers
  __shared__ __align__(8) uint64_t full_bar[STAGES * NW], empty_bar[STAGES * NW];
  uint64_t* const fb = full_bar + wgi * STAGES;
  uint64_t* const eb = empty_bar + wgi * STAGES;
#if SAM
  __shared__ __align__(8) uint64_t merge_bar;  // the partials of this rank's rows, as st.async bytes
#endif
#if SAM3
  __shared__ __align__(8) uint64_t q_bar;  // every rank's FP8 query rows, as st.async bytes
#endif
  // DW: the new rows are prepared by ranks 1 .. L (one token each), which push them into rank 0's mk / mv
  constexpr bool DW = DWRITER && !WS && !WS2 && CL >= 9 && SAM && SAM3 && QDIST && PUSH;
  // SLOC: own rows' partials written locally (the owner then expects CL - 1 ranks' bytes, plus a named barrier)
  constexpr bool SLOC = SELFL && SAM && !SWAPD;
  // 16-CTA clusters (one or two requests): the RoPE angles are computed while the page-table loads fly
  // (and with 7-CTA clusters at VB 2 (verify 16) since the RoPE sincos went full FP32; slower at VB 1)
  constexpr bool SCS = SCSHADOW && (CL >= 9 || (CL == 7 && VB == 2) || (NW > 1 && NWSCS));
  __shared__ __align__(8) uint64_t w_bar;

  const int tid = MW ? (int)(threadIdx.x & 127) : (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int mw = MW ? (int)(threadIdx.x >> 5) : warp;  // the merge's warp (MW: all NW warpgroups merge)
  // this warpgroup's barrier: MW warpgroup 0 uses 3, the others 11 + wgi
  auto wg_sync = [&]() { if constexpr (MW) bar_named(wg0 ? 3 : 11 + wgi, 128); else __syncthreads(); };
  const int rank = cluster_rank();
#if QDIST
#if SAM
  if (threadIdx.x == 0) {
    mbar_init(&merge_bar, 1);
#if SAM3
    mbar_init(&q_bar, 1);
    if (DW) mbar_init(&w_bar, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
#endif
  // every CTA of the cluster must have started before others write its shared memory
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
#endif
  const int b = blockIdx.x / CL, kh = QS ? (int)(blockIdx.y >> 1) : (int)blockIdx.y;
  const int qrb = QS ? 32 * (int)(blockIdx.y & 1) : 0;  // QS: this cluster's query rows are 8 L rows from qrb
  const int R = QS ? 32 : 8 * L;
  const int W = (2 * Hq + 2 * Hkv) * 64;
  // The request's length comes first: the page-table reads and the K/V gathers hang on it, and the
  // query prep (positions, RoPE angles, raw rows) runs while they are in flight.
  // WS2: the prep warps never wait on the length (their raw-row loads go out at once); they reload it for VCW
  const int cs = (WS2 && tid >= 128) ? 0 : cache_seqlens[b];
  // WS2: the scales, the new rows' cache slots and the gates are loaded after each warp's first async copies
  // (they are only needed after barrier 7), so they do not sit ahead of the page-table and raw-row loads
  float ksc = 0.f, vsc = 0.f;
  int64_t loc_l = 0;
  auto load_small = [&]() {
    ksc = k_scale[0];
    vsc = v_scale[0];
    loc_l = lane < L ? cache_loc[b * L + lane] : 0;
  };
  if (!WS2) load_small();
  // warps 0-1 (prod) run cs -> page table -> K/V for all 128 rows of each stage; warps 2-3 prep the
  // queries (and the writer's new rows) from the start, so that prep is off the path to the first tile
  const bool prod = tid < 64;
  const int qt = tid - 64;
  const float pos0 = theta > 0.f && warp < L ? (float)positions[b * L + warp] : 0.f;
  const float pos1 = theta > 0.f && warp + 4 < L ? (float)positions[b * L + warp + 4] : 0.f;
  // merge rows per owner rank
  constexpr int RPC = ((QS ? 32 : 64) + CL - 1) / CL, RPW = (RPC + 4 * NW - 1) / (4 * NW);
  // M8: an owner of more than 4 rows merges them all at once, 8 threads per row (row tid / 8); thread s of a
  // row holds its FP32 dim pairs at columns m8col(s, q), q = 0..3
  constexpr bool M8 = M8MERGE && SAM && CMRG && PUSH && RPW > 1 && RPC <= 16 && !MW;
  // MPRE: the senders scale their partials to the fixed reference 2^0 (O 2^m, l 2^m) whenever the owner runs
  // MRG2's merge, which then is a plain FP32 sum
  const bool MPRE = MRG2 && CMRG && PUSH && !M8 && RPW == 1 && CL <= 32 && !(SWAPD && L == 1) &&
                    (FXB || 72.25f * scale_log2_base <= 90.f);
  // FXB: exps at the fixed reference 2^0 with BF16 P and V (no running max), launched only under the host's guard
  static_assert(!FXB || (QS && WS2 && LT == 8 && !MW && MRG2 && CMRG && PUSH && !M8 && RPW == 1 && CL <= 32 && !SWAPD),
                "FXB: the verify-1 QS instance only");
  constexpr int NG = M8 ? 4 : RPW;
  uint32_t gate[NG];
  auto load_gate = [&]() {
  if constexpr (M8) {
    const int rr = tid >> 3, r = rank * RPC + rr, s8 = tid & 7;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      gate[q] = 0;
      if (rr < RPC && r < R)
        gate[q] = __ldg(reinterpret_cast<const unsigned int*>(qkv + (int64_t)(b * L + ((qrb + r) >> 3)) * W + (Hq + 2 * Hkv) * 64 +
                                                            (kh * 8 + (r & 7)) * 64 + m8col(s8, q)));
    }
  } else {
#pragma unroll
  for (int i = 0; i < RPW; i++) {
    const int rr = mw + 4 * NW * i, r = rank * RPC + rr;
    gate[i] = 0;
    if (rr < RPC && r < R)
      gate[i] = __ldg(reinterpret_cast<const unsigned int*>(qkv + (int64_t)(b * L + ((qrb + r) >> 3)) * W + (Hq + 2 * Hkv) * 64 +
                                                          (kh * 8 + (r & 7)) * 64 + 2 * lane));
  }
  }
  };
  if (!WS2) load_gate();
#if QDIST
  constexpr bool QD = !(QDL1 && LT == 1) && !WS2;
#else
  constexpr bool QD = false;
#endif
  const int qr0 = rank * RPC;
  const int nq = max(0, min(RPC, R - qr0));
  if (!WS2 && (!WS || !prod) && wg0) {
    const int t0 = WS ? qt : tid, tstep = WS ? 64 : 128;
    if constexpr (QD) {
      floop<RPC * 8, WS ? 64 : 128>(t0, nq * 8, [&](int i) {
        const int row = qr0 + (i >> 3);
        cp_async16(v16base + 16 * i, qkv + (int64_t)(b * L + (row >> 3)) * W + kh * 512 + (row & 7) * 64 + (i & 7) * 8, 16);
      });
    } else {
      floop<LT * 64, WS ? 64 : 128>(t0, L * 64, [&](int i) {
        cp_async16(v16base + 16 * i, qkv + (int64_t)(b * L + (i >> 6)) * W + kh * 512 + (i & 63) * 8, 16);
      });
    }
  }
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(&fb[s], WS2 ? 64 : 128);
      mbar_init(&eb[s], 128);
    }
  }
  const int p0 = cs - L;
  const int st = max(0, p0 - window + 1);
  const int ntile = (p0 - st + 63) >> 6;
  const int i0 = rank * ntile / CL, i1 = (rank + 1) * ntile / CL;
  const int n = i1 - i0;
  const int nw = MW ? (n - wgi + NW - 1) / NW : n;  // this warpgroup's tiles
  auto KT = [&](int k) { return MW ? wgi + NW * k : k; };  // its tile k's position in the rank's tiles
  const int kbase = p0 - 64 * i1;  // local tile k holds keys kbase + 64 k ..
  const bool writer = rank == 0;   // writes the new rows to the cache and attends to them
  const bool wload = DW ? false : writer;  // loads and writes the new rows itself
  const int wtok = DW ? rank - 1 : -1;      // DW: the new token this rank prepares (if < L)
  const bool tokr = DW && wtok >= 0 && wtok < L;

  const int chunk = tid & 3, rbase = tid >> 2;
  const int rowstride = Hkv * 64;
  const uint8_t* kc_col = k_cache + kh * 64 + chunk * 16;
  const uint8_t* vc_col = v_cache + kh * 64 + chunk * 16;
  const int* ptr = page_table + (int64_t)b * maxp;
  const uint32_t dsto0 = sb + swz64(rbase, chunk), dsto1 = sb + swz64(rbase + 32, chunk);
  auto pt_load_rb = [&](int k, int rb, int& e0, int& e1) {
    const int kp0 = max(kbase + 64 * k + rb, st), kp1 = max(kbase + 64 * k + rb + 32, st);
    if (ps == 1) {
      e0 = __ldg(ptr + kp0);
      e1 = __ldg(ptr + kp1);
    } else {
      e0 = __ldg(ptr + kp0 / ps) * ps + kp0 % ps;
      e1 = __ldg(ptr + kp1 / ps) * ps + kp1 % ps;
    }
  };
  auto pt_load = [&](int k, int& e0, int& e1) { pt_load_rb(k, rbase, e0, e1); };
  auto issue_rows = [&](int k, int e0, int e1, uint32_t d0, uint32_t d1) {
    const uint32_t so = (k % STAGES) * STAGE_BYTES;
    const size_t o0 = (size_t)e0 * (uint32_t)rowstride, o1 = (size_t)e1 * (uint32_t)rowstride;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(d0 + so), "l"(kc_col + o0) : "memory");
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(d0 + so + 4096), "l"(vc_col + o0) : "memory");
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(d1 + so), "l"(kc_col + o1) : "memory");
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(d1 + so + 4096), "l"(vc_col + o1) : "memory");
    mbar_cp_arrive(&fb[k % STAGES]);
  };
  auto issue_kv = [&](int k, int e0, int e1) { issue_rows(k, e0, e1, dsto0, dsto1); };
  int pe0 = 0, pe1 = 0;  // page-table entries of the next refill, tile STAGES on
  int ce[STAGES][2];     // MW: the page-table entries of the first STAGES tiles
  // the block's new keys and values (tokens warp and warp + 4): into the cache, and into the patch buffer
  // that overwrites their (stale) gathered rows in the newest tile
  auto writer_rows = [&]() {
#pragma unroll 1
    for (int jj = 0; jj < 2; jj++) {
      const int j = warp + 4 * jj;
      if (j >= L) break;
      uint32_t kb2 = *reinterpret_cast<const uint32_t*>(smem + (v16base - sbase) + 8192 + j * 256 + 4 * lane);
      uint32_t vb2 = *reinterpret_cast<const uint32_t*>(smem + (v16base - sbase) + 8192 + j * 256 + 128 + 4 * lane);
      __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&kb2);
      const float2 kx = make_float2(__bfloat162float(x2.x), __bfloat162float(x2.y));
      float ssx = kx.x * kx.x + kx.y * kx.y;
#pragma unroll
      for (int o = 16; o; o >>= 1) ssx += __shfl_xor_sync(0xffffffffu, ssx, o);
      const int64_t loc = __shfl_sync(0xffffffffu, loc_l, j);
      const float rk = rsqrtf(ssx / 64.f + 1e-5f);
      float2 y = make_float2(kx.x * rk, kx.y * rk);
      if (theta > 0.f) {
        const float2 csn = s_csn[j * 32 + lane];
        y = make_float2(y.x * csn.x - y.y * csn.y, y.x * csn.y + y.y * csn.x);
      }
      const int64_t off = (loc * Hkv + kh) * 64 + 2 * lane;
      const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * __fdividef(1.f, ksc), y.y * __fdividef(1.f, ksc)), __NV_SATFINITE, __NV_E4M3);
      __nv_bfloat162 v2 = *reinterpret_cast<__nv_bfloat162*>(&vb2);
      const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(
          make_float2(__bfloat162float(v2.x) * __fdividef(1.f, vsc), __bfloat162float(v2.y) * __fdividef(1.f, vsc)), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pv;
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(mk + swz64(j, lane >> 3) + ((2 * lane) & 15)), "h"((unsigned short)pk) : "memory");
      const uint32_t vh = e4m3x2_to_pvx2<FXB>((unsigned short)pv);
      asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(mv + j * 128 + (((lane >> 2) ^ (j & 7)) << 4) + ((4 * lane) & 15)), "r"(vh) : "memory");
    }
  };
  int csx_pre = 0;
  if constexpr (WS2) {
    if (tid < 128) {
#if WSG
      // warps 2k, 2k + 1 take tile k's rows 32 (w & 1) ..: lane r loads the page-table entry of row r and
      // shuffles it; four lanes per 64-B row (8 rows per warp instruction), K then V; one arrival per thread
      // on the tile's full barrier (64 arrivals)
      const int k = warp >> 1, rb = 32 * (warp & 1);
      int eo = 0;
      if (k < n) {
        const int kp = max(kbase + 64 * k + rb + lane, st);
        eo = ps == 1 ? __ldg(ptr + kp) : __ldg(ptr + kp / ps) * ps + kp % ps;
      }
      const int c = lane & 3;
      int ej[4];
#pragma unroll
      for (int j = 0; j < 4; j++) ej[j] = __shfl_sync(0xffffffffu, eo, (lane >> 2) + 8 * j);
      bar_named(6, 128);  // the barriers are initialized
      if (k < n) {
        const uint32_t so = sbase + (k % STAGES) * STAGE_BYTES;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int r = rb + (lane >> 2) + 8 * j;
          const size_t o = (size_t)ej[j] * (uint32_t)rowstride + kh * 64 + 16 * c;
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(so + swz64(r, c)), "l"(k_cache + o) : "memory");
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(so + 4096 + swz64(r, c)), "l"(v_cache + o) : "memory");
        }
        mbar_cp_arrive(&full_bar[k % STAGES]);
      }
#else
      // key tid of the rank's 128: tile tid / 64, row tid % 64; one page-table load, then its whole 64-B K
      // and V rows (4 + 4 cp.async), arriving on the tile's full barrier (64 arrivals)
      const int k = tid >> 6, row = tid & 63;
      int e = 0;
      if (k < n) {
        const int kp = max(kbase + 64 * k + row, st);
        e = ps == 1 ? __ldg(ptr + kp) : __ldg(ptr + kp / ps) * ps + kp % ps;
      }
      bar_named(6, 128);  // the barriers are initialized
      if (k < n) {
        const uint32_t so = sbase + (k % STAGES) * STAGE_BYTES;
        const size_t o = (size_t)e * (uint32_t)rowstride + kh * 64;
#pragma unroll
        for (int c = 0; c < 4; c++) {
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(so + swz64(row, c)), "l"(k_cache + o + 16 * c) : "memory");
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(so + 4096 + swz64(row, c)), "l"(v_cache + o + 16 * c) : "memory");
        }
        mbar_cp_arrive(&full_bar[k % STAGES]);
      }
#endif
      load_small();
      load_gate();
    } else {
      const int pt_ = tid - 128, pw = warp - 4;
      // only this cluster's R query rows (QS: 32 rows from qrb, half the tokens); the prep loops have fixed
      // trip counts (R <= 64, L <= 8) and predicates, so they compile to straight-line code
#pragma unroll
      for (int it = 0; it < 4; it++) {
        const int i = qrb * 8 + pt_ + 128 * it;
        if (pt_ + 128 * it < R * 8)
          cp_async16(v16base + 16 * i, qkv + (int64_t)(b * L + (i >> 6)) * W + kh * 512 + (i & 63) * 8, 16);
      }
      if (writer && pt_ < L * 16) {
        const int i = pt_;
        const int64_t t = b * L + (i >> 4);
        const int c = i & 15;
        cp_async16(v16base + 8192 + 16 * i, qkv + t * W + (c < 8 ? (Hq + kh) * 64 + c * 8 : (Hq + Hkv + kh) * 64 + (c - 8) * 8), 16);
      }
      cp_commit();
      load_small();
      load_gate();
      csx_pre = cache_seqlens[b];  // for VCW after the sync (no dependent load when the K tiles land)
      // (the positions after the raw-row cp.async: their I2F no longer holds the row loads back one DRAM trip)
      float pj[2] = {0.f, 0.f};
      if (theta > 0.f) {
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const int j = pw + 4 * jj;
          pj[jj] = j < L ? (float)positions[b * L + j] : 0.f;
        }
      }
      if (theta > 0.f) {
        const float inv = rt.v[lane];  // (the exact host table; v1s WS2 prep)
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const int j = pw + 4 * jj;
          if (j < L) {
            float sn, cn;
            rope_sc(pj[jj] * inv, &sn, &cn);
            s_csn[j * 32 + lane] = make_float2(cn, sn);
          }
        }
      }
      if (R < 64) {
#pragma unroll
        for (int it = 0; it < 2; it++) {
          const int i = pt_ + 128 * it;
          if (QS ? (((i >> 2) & 8) != 0) : ((i >> 2) >= R)) asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(qs + 16 * i), "r"(0) : "memory");
        }
      }
      if (writer) {  // keys and values past the block's L stay zero
#pragma unroll
        for (int it = 0; it < 2; it++) {
          const int i = pt_ + 128 * it;
          if (i < 3072 / 16) asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(mk + 16 * i), "r"(0) : "memory");
        }
      }
      cp_wait<0>();
    }
    bar_named(7, 256);  // the raw rows and the angles are in; every warp preps
    {
      // two rows per thread (row = tid / 8 + 32 pass), loads issued together
      const int sub = tid & 7;
      uint32_t x[2][4];
#pragma unroll
      for (int ps4 = 0; ps4 < 2; ps4++) {
        const int row = (tid >> 3) + 32 * ps4;
        if (row < R)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(x[ps4][0]), "=r"(x[ps4][1]), "=r"(x[ps4][2]), "=r"(x[ps4][3]) : "r"(v16base + (qrb + row) * 128 + 16 * sub));
      }
      float y[2][8], rn[2];
#pragma unroll
      for (int ps4 = 0; ps4 < 2; ps4++) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[ps4][i]);
          y[ps4][2 * i] = __bfloat162float(x2.x);
          y[ps4][2 * i + 1] = __bfloat162float(x2.y);
          ss += y[ps4][2 * i] * y[ps4][2 * i] + y[ps4][2 * i + 1] * y[ps4][2 * i + 1];
        }
        rn[ps4] = ss;
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1)
#pragma unroll
        for (int ps4 = 0; ps4 < 2; ps4++) rn[ps4] += __shfl_xor_sync(0xffffffffu, rn[ps4], o);
#pragma unroll
      for (int ps4 = 0; ps4 < 2; ps4++) {
        const int row = (tid >> 3) + 32 * ps4;
        if (row >= R) continue;
        const int j = (qrb + row) >> 3;
        const float r = rsqrtf(rn[ps4] / 64.f + 1e-5f);
        uint32_t pk[2];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float a = y[ps4][2 * i] * r, c = y[ps4][2 * i + 1] * r;
          if (theta > 0.f) {
            const float2 csn = s_csn[j * 32 + 4 * sub + i];
            const float a2 = a * csn.x - c * csn.y;
            c = a * csn.y + c * csn.x;
            a = a2;
          }
          const uint32_t p = __nv_cvt_float2_to_fp8x2(make_float2(a, c), __NV_SATFINITE, __NV_E4M3);
          if (i & 1) pk[i >> 1] |= p << 16; else pk[i >> 1] = p;
        }
        asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" :: "r"(qs + swz64(QS ? ((row >> 3) * 16 + (row & 7)) : row, sub >> 1) + 8 * (sub & 1)), "r"(pk[0]), "r"(pk[1]) : "memory");
      }
      if (writer) {
        // the block's new keys and values (token warp): into the cache, and into the patch buffer
        // that overwrites their (stale) gathered rows in the newest tile
        uint32_t kb2x[1], vb2x[1];
        float2 kx[1];
        float ssx[1];
#pragma unroll
        for (int jj = 0; jj < 1; jj++) {
          const int j = min(warp + jj, L - 1);
          asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(kb2x[jj]) : "r"(v16base + 8192 + j * 256 + 4 * lane));
          asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(vb2x[jj]) : "r"(v16base + 8192 + j * 256 + 128 + 4 * lane));
          __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&kb2x[jj]);
          kx[jj] = make_float2(__bfloat162float(x2.x), __bfloat162float(x2.y));
          ssx[jj] = kx[jj].x * kx[jj].x + kx[jj].y * kx[jj].y;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
          for (int jj = 0; jj < 1; jj++) ssx[jj] += __shfl_xor_sync(0xffffffffu, ssx[jj], o);
#pragma unroll
        for (int jj = 0; jj < 1; jj++) {
          const int j = warp + jj;
          if (j >= L) continue;
          const int64_t loc = __shfl_sync(0xffffffffu, loc_l, j);
          const uint32_t vb2 = vb2x[jj];
          const float rk = rsqrtf(ssx[jj] / 64.f + 1e-5f);
          float2 yk = make_float2(kx[jj].x * rk, kx[jj].y * rk);
          if (theta > 0.f) {
            const float2 csn = s_csn[j * 32 + lane];
            yk = make_float2(yk.x * csn.x - yk.y * csn.y, yk.x * csn.y + yk.y * csn.x);
          }
          const int64_t off = (loc * Hkv + kh) * 64 + 2 * lane;
          const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(yk.x * __fdividef(1.f, ksc), yk.y * __fdividef(1.f, ksc)), __NV_SATFINITE, __NV_E4M3);
          __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(&vb2);
          const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(
              make_float2(__bfloat162float(v2.x) * __fdividef(1.f, vsc), __bfloat162float(v2.y) * __fdividef(1.f, vsc)), __NV_SATFINITE, __NV_E4M3);
          if (qrb == 0) {
          *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
          *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pv;
          }
          asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(mk + swz64(j, lane >> 3) + ((2 * lane) & 15)), "h"((unsigned short)pk) : "memory");
          const uint32_t vh = e4m3x2_to_pvx2<FXB>((unsigned short)pv);
          asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(mv + j * 128 + (((lane >> 2) ^ (j & 7)) << 4) + ((4 * lane) & 15)), "r"(vh) : "memory");
        }
      }
    }
#if QDIST
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // the start arrive; the merge pushes need it
#endif
  } else if constexpr (WS) {
    if (prod) {
      // this thread's rows and those of thread tid + 64 (rows + 16, same chunk); two arrivals per stage
      const uint32_t dstp0 = sbase + swz64(rbase + 16, chunk), dstp1 = sbase + swz64(rbase + 48, chunk);
      int e[STAGES][4];
#pragma unroll
      for (int s = 0; s < STAGES; s++)
        if (s < n) {
          pt_load_rb(s, rbase, e[s][0], e[s][1]);
          pt_load_rb(s, rbase + 16, e[s][2], e[s][3]);
        }
      if (STAGES < n) pt_load(STAGES, pe0, pe1);
      bar_named(6, 64);  // the barriers are initialized
#pragma unroll
      for (int s = 0; s < STAGES; s++)
        if (s < n) {
          issue_rows(s, e[s][0], e[s][1], dsto0, dsto1);
          issue_rows(s, e[s][2], e[s][3], dstp0, dstp1);
        }
#if QDIST
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // the start arrive
#endif
      if (writer) {
        bar_named(8, 128);  // warps 2-3: the new rows are in and their angles computed
        writer_rows();
      }
    } else {
      const int wq = warp - 2;  // tokens wq, wq + 2, wq + 4, wq + 6
      if (writer)
        floop<LT * 16, 64>(qt, L * 16, [&](int i) {
          const int64_t t = b * L + (i >> 4);
          const int c = i & 15;
          cp_async16(v16base + 8192 + 16 * i, qkv + t * W + (c < 8 ? (Hq + kh) * 64 + c * 8 : (Hq + Hkv + kh) * 64 + (c - 8) * 8), 16);
        });
      cp_commit();
      if (theta > 0.f) {
        const int jlo = qr0 >> 3, jhi = nq > 0 ? (qr0 + nq - 1) >> 3 : -1;
        float pj[4];
#pragma unroll
        for (int jj = 0; jj < 4; jj++) {
          const int j = wq + 2 * jj;
          pj[jj] = j < L ? (float)positions[b * L + j] : 0.f;
        }
        const float inv = rcp_nr(powf(theta, (float)(2 * lane) / 64.0f));
#pragma unroll
        for (int jj = 0; jj < 4; jj++) {
          const int j = wq + 2 * jj;
          if (j < L && (!QD || writer || (j >= jlo && j <= jhi))) {
            float sn, cn;
            rope_sc(pj[jj] * inv, &sn, &cn);
            s_csn[j * 32 + lane] = make_float2(cn, sn);
          }
        }
      }
      if (R < 64)
        floop<256, 64>(qt, 256, [&](int i) {
          if (QS ? (((i >> 2) & 8) != 0) : ((i >> 2) >= R)) asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(qs + 16 * i), "r"(0) : "memory");
        });
      if (writer)  // keys and values past the block's L stay zero
        floop<3072 / 16, 64>(qt, 3072 / 16, [&](int i) {
          asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(mk + 16 * i), "r"(0) : "memory");
        });
      cp_wait<0>();
      bar_named(7, 64);
      if (writer) asm volatile("bar.arrive 8, 128;\n" ::: "memory");
#if QDIST
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // the start arrive (every rank has started)
#endif
      // queries -> FP8, 8 threads per 64-wide head row, 8 rows per pass
      const int sub = qt & 7;
      const int nrows = QD ? nq : R;
      constexpr int NRMAX = QD ? RPC : (LT ? (QS ? 32 : 8 * LT) : 0);
#pragma unroll
      for (int lr0 = 0; NRMAX ? lr0 < NRMAX : lr0 < nrows; lr0 += 8) {
        if (NRMAX && lr0 >= nrows) break;
        const int lr = lr0 + (qt >> 3);
        const int row = (QD ? qr0 : 0) + lr;
        uint32_t x[4] = {0u, 0u, 0u, 0u};
        if (lr < nrows)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(v16base + lr * 128 + 16 * sub));
        float y[8], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[i]);
          y[2 * i] = __bfloat162float(x2.x);
          y[2 * i + 1] = __bfloat162float(x2.y);
          ss += y[2 * i] * y[2 * i] + y[2 * i + 1] * y[2 * i + 1];
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lr < nrows) {
          uint32_t pk[2] = {0u, 0u};
          const int j = row >> 3;
          const float r = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float a = y[2 * i] * r, c = y[2 * i + 1] * r;
            if (theta > 0.f) {
              const float2 csn = s_csn[j * 32 + 4 * sub + i];
              const float a2 = a * csn.x - c * csn.y;
              c = a * csn.y + c * csn.x;
              a = a2;
            }
            const uint32_t p = __nv_cvt_float2_to_fp8x2(make_float2(a, c), __NV_SATFINITE, __NV_E4M3);
            if (i & 1) pk[i >> 1] |= p << 16; else pk[i >> 1] = p;
          }
          const uint32_t qa = qs + swz64(row, sub >> 1) + 8 * (sub & 1);
          if constexpr (QD) {
#if SAM3
#pragma unroll 1
            for (int c = 0; c < CL; c++)
              asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
                           :: "r"(mapa_nv(qa, c)), "r"(pk[0]), "r"(pk[1]), "r"(mapa_nv(smem_u32(&q_bar), c)) : "memory");
#endif
          } else {
            asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" :: "r"(qa), "r"(pk[0]), "r"(pk[1]) : "memory");
          }
        }
      }
#if SAM3
      if (QD && qt == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(&q_bar)), "r"(R * 64) : "memory");
#endif
      if (writer) writer_rows();
      if (STAGES < n) pt_load(STAGES, pe0, pe1);
    }
  } else {
    {
      auto& e = ce;
#pragma unroll
      for (int s = 0; s < STAGES; s++)
        if (s < nw) pt_load(KT(s), e[s][0], e[s][1]);
      if (STAGES < nw) pt_load(KT(STAGES), pe0, pe1);
      if (wload && wg0)
        floop<LT * 16, 128>(tid, L * 16, [&](int i) {
          const int64_t t = b * L + (i >> 4);
          const int c = i & 15;
          cp_async16(v16base + 8192 + 16 * i, qkv + t * W + (c < 8 ? (Hq + kh) * 64 + c * 8 : (Hq + Hkv + kh) * 64 + (c - 8) * 8), 16);
        });
      if (tokr && tid >= 32 && tid < 48) {
        const int64_t t = b * L + wtok;
        const int c = tid - 32;
        cp_async16(v16base + 8192 + wtok * 256 + 16 * c, qkv + t * W + (c < 8 ? (Hq + kh) * 64 + c * 8 : (Hq + Hkv + kh) * 64 + (c - 8) * 8), 16);
      }
      cp_commit();
      if constexpr (SCS) {  // the RoPE angles while the page-table loads are in flight
      if (theta > 0.f && (NW == 1 || threadIdx.x < 128)) {
        const float inv = rcp_nr(powf(theta, (float)(2 * lane) / 64.0f));
        float sn, cn;
        const int jlo = qr0 >> 3, jhi = nq > 0 ? (qr0 + nq - 1) >> 3 : -1;
        if (warp < L && (!QD || wload || (warp >= jlo && warp <= jhi) || (tokr && warp == wtok))) {
          rope_sc(pos0 * inv, &sn, &cn);
          s_csn[warp * 32 + lane] = make_float2(cn, sn);
        }
        if (warp + 4 < L && (!QD || wload || (warp + 4 >= jlo && warp + 4 <= jhi) || (tokr && warp + 4 == wtok))) {
          rope_sc(pos1 * inv, &sn, &cn);
          s_csn[(warp + 4) * 32 + lane] = make_float2(cn, sn);
        }
      }
      }
      wg_sync();  // the barriers are initialized
#pragma unroll
      for (int s = 0; s < FI; s++)
        if (s < nw) issue_kv(s, e[s][0], e[s][1]);
    }
    if (wg0) {  // MW: the rest of the prep is warpgroup 0's
    if (!SCS && theta > 0.f) {
      const float inv = rcp_nr(powf(theta, (float)(2 * lane) / 64.0f));
      float sn, cn;
      const int jlo = qr0 >> 3, jhi = nq > 0 ? (qr0 + nq - 1) >> 3 : -1;
      if (warp < L && (!QD || wload || (warp >= jlo && warp <= jhi) || (tokr && warp == wtok))) {
        rope_sc(pos0 * inv, &sn, &cn);
        s_csn[warp * 32 + lane] = make_float2(cn, sn);
      }
      if (warp + 4 < L && (!QD || wload || (warp + 4 >= jlo && warp + 4 <= jhi) || (tokr && warp + 4 == wtok))) {
        rope_sc(pos1 * inv, &sn, &cn);
        s_csn[(warp + 4) * 32 + lane] = make_float2(cn, sn);
      }
    }
    if (R < 64)
      floop<256, 128>(tid, 256, [&](int i) {
        if (QS ? (((i >> 2) & 8) != 0) : ((i >> 2) >= R)) asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(qs + 16 * i), "r"(0) : "memory");
      });
    if (writer)  // keys and values past the block's L stay zero
      floop<3072 / 16, 128>(tid, 3072 / 16, [&](int i) {
        if (DW && (i < 4 * L || (i >= 64 && i < 64 + 8 * L))) return;
        asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(mk + 16 * i), "r"(0) : "memory");
      });

    // queries (and the writer's new keys and values) -> FP8; 8 threads per 64-wide head row
    cp_wait<0>();
    wg_sync();
    if constexpr (QD && MW) {
      // RPC up to 32 rows: (RPC + 15) / 16 passes of 16 rows (row tid / 8 + 16 pass)
      constexpr int QP = (RPC + 15) / 16;
      const int sub = tid & 7;
      uint32_t pk[QP][2];
#pragma unroll
      for (int pp = 0; pp < QP; pp++) {
        const int lr = (tid >> 3) + 16 * pp, row = qr0 + lr;
        uint32_t x[4] = {0u, 0u, 0u, 0u};
        if (lr < nq)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(v16base + lr * 128 + 16 * sub));
        float y[8], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[i]);
          y[2 * i] = __bfloat162float(x2.x);
          y[2 * i + 1] = __bfloat162float(x2.y);
          ss += y[2 * i] * y[2 * i] + y[2 * i + 1] * y[2 * i + 1];
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        pk[pp][0] = pk[pp][1] = 0u;
        if (lr < nq) {
          const int j = row >> 3;
          const float r = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float a = y[2 * i] * r, c = y[2 * i + 1] * r;
            if (theta > 0.f) {
              const float2 csn = s_csn[j * 32 + 4 * sub + i];
              const float a2 = a * csn.x - c * csn.y;
              c = a * csn.y + c * csn.x;
              a = a2;
            }
            const uint32_t p = __nv_cvt_float2_to_fp8x2(make_float2(a, c), __NV_SATFINITE, __NV_E4M3);
            if (i & 1) pk[pp][i >> 1] |= p << 16; else pk[pp][i >> 1] = p;
          }
        }
      }
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
      const uint32_t qb = smem_u32(&q_bar);
#pragma unroll
      for (int pp = 0; pp < QP; pp++) {
        const int lr = (tid >> 3) + 16 * pp, row = qr0 + lr;
        if (lr < nq) {
          const uint32_t a = qs + swz64(row, sub >> 1) + 8 * (sub & 1);
#pragma unroll 1
          for (int c = 0; c < CL; c++)
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
                         :: "r"(mapa_nv(a, c)), "r"(pk[pp][0]), "r"(pk[pp][1]), "r"(mapa_nv(qb, c)) : "memory");
        }
      }
      if (tid == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(qb), "r"(R * 64) : "memory");
    } else if constexpr (QD) {
      const int sub = tid & 7, lr = tid >> 3;  // RPC <= 16 rows: one pass
      const int row = qr0 + lr;
      uint32_t x[4] = {0u, 0u, 0u, 0u};
      if (lr < nq)
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(v16base + lr * 128 + 16 * sub));
      float y[8], ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[i]);
        y[2 * i] = __bfloat162float(x2.x);
        y[2 * i + 1] = __bfloat162float(x2.y);
        ss += y[2 * i] * y[2 * i] + y[2 * i + 1] * y[2 * i + 1];
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      uint32_t pk[2] = {0u, 0u};
      if (lr < nq) {
        const int j = row >> 3;
        const float r = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float a = y[2 * i] * r, c = y[2 * i + 1] * r;
          if (theta > 0.f) {
            const float2 csn = s_csn[j * 32 + 4 * sub + i];
            const float a2 = a * csn.x - c * csn.y;
            c = a * csn.y + c * csn.x;
            a = a2;
          }
          const uint32_t p = __nv_cvt_float2_to_fp8x2(make_float2(a, c), __NV_SATFINITE, __NV_E4M3);
          if (i & 1) pk[i >> 1] |= p << 16; else pk[i >> 1] = p;
        }
      }
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#if SAM3
      // st.async completes on each rank's q_bar, so no release barrier (a GPU-scope MEMBAR) is needed
      if (lr < nq) {
        const uint32_t a = qs + swz64(row, sub >> 1) + 8 * (sub & 1), qb = smem_u32(&q_bar);
#pragma unroll 1
        for (int c = 0; c < CL; c++)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
                       :: "r"(mapa_nv(a, c)), "r"(pk[0]), "r"(pk[1]), "r"(mapa_nv(qb, c)) : "memory");
      }
      if (tid == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(&q_bar)), "r"(R * 64) : "memory");
      if constexpr (DW) {
        if (writer && tid == 0)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(&w_bar)), "r"(L * 192) : "memory");
        if (tokr && warp == 1) {
          const int j = wtok;
          uint32_t kb2, vb2;
          asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(kb2) : "r"(v16base + 8192 + j * 256 + 4 * lane));
          asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(vb2) : "r"(v16base + 8192 + j * 256 + 128 + 4 * lane));
          __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&kb2);
          const float2 kx = make_float2(__bfloat162float(x2.x), __bfloat162float(x2.y));
          const float rk = rsqrtf(warp_sum(kx.x * kx.x + kx.y * kx.y) / 64.f + 1e-5f);
          float2 y = make_float2(kx.x * rk, kx.y * rk);
          if (theta > 0.f) {
            const float2 csn = s_csn[j * 32 + lane];
            y = make_float2(y.x * csn.x - y.y * csn.y, y.x * csn.y + y.y * csn.x);
          }
          const float iks = __fdividef(1.f, ksc), ivs = __fdividef(1.f, vsc);
          const int64_t loc = __shfl_sync(0xffffffffu, loc_l, j);
          const int64_t off = (loc * Hkv + kh) * 64 + 2 * lane;
          const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * iks, y.y * iks), __NV_SATFINITE, __NV_E4M3);
          __nv_bfloat162 v2 = *reinterpret_cast<__nv_bfloat162*>(&vb2);
          const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(
              make_float2(__bfloat162float(v2.x) * ivs, __bfloat162float(v2.y) * ivs), __NV_SATFINITE, __NV_E4M3);
          if (qrb == 0) {
          *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
          *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pv;
          }
          const uint32_t wb = mapa_nv(smem_u32(&w_bar), 0);
          const uint32_t pk2 = (uint32_t)pk | ((uint32_t)__shfl_down_sync(0xffffffffu, (uint32_t)pk, 1) << 16);
          if (!(lane & 1))
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                         :: "r"(mapa_nv(mk + swz64(j, lane >> 3) + ((2 * lane) & 15), 0)), "r"(pk2), "r"(wb) : "memory");
          const uint32_t vh = e4m3x2_to_pvx2<FXB>((unsigned short)pv);
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                       :: "r"(mapa_nv(mv + j * 128 + (((lane >> 2) ^ (j & 7)) << 4) + ((4 * lane) & 15), 0)), "r"(vh), "r"(wb) : "memory");
        }
      }
#else
      if (lr < nq) {
        const uint32_t a = qs + swz64(row, sub >> 1) + 8 * (sub & 1);
#pragma unroll 1
        for (int c = 0; c < CL; c++)
          asm volatile("st.shared::cluster.v2.b32 [%0], {%1, %2};\n" :: "r"(mapa_nv(a, c)), "r"(pk[0]), "r"(pk[1]) : "memory");
      }
      asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
#endif
    } else {
      // up to four rows per thread (row = tid / 8 + 16 pass, warp-uniform against R), loads issued together
      const int sub = tid & 7;
      uint32_t x[4][4];
#pragma unroll
      for (int ps4 = 0; ps4 < 4; ps4++) {
        const int row = (tid >> 3) + 16 * ps4;
        if (row < R)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(x[ps4][0]), "=r"(x[ps4][1]), "=r"(x[ps4][2]), "=r"(x[ps4][3]) : "r"(v16base + row * 128 + 16 * sub));
      }
      float y[4][8], rn[4];
#pragma unroll
      for (int ps4 = 0; ps4 < 4; ps4++) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[ps4][i]);
          y[ps4][2 * i] = __bfloat162float(x2.x);
          y[ps4][2 * i + 1] = __bfloat162float(x2.y);
          ss += y[ps4][2 * i] * y[ps4][2 * i] + y[ps4][2 * i + 1] * y[ps4][2 * i + 1];
        }
        rn[ps4] = ss;
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1)
#pragma unroll
        for (int ps4 = 0; ps4 < 4; ps4++) rn[ps4] += __shfl_xor_sync(0xffffffffu, rn[ps4], o);
#pragma unroll
      for (int ps4 = 0; ps4 < 4; ps4++) {
        const int row = (tid >> 3) + 16 * ps4;
        if (row >= R) continue;
        const int j = row >> 3;
        const float r = rsqrtf(rn[ps4] / 64.f + 1e-5f);
        uint32_t pk[2];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float a = y[ps4][2 * i] * r, c = y[ps4][2 * i + 1] * r;
          if (theta > 0.f) {
            const float2 csn = s_csn[j * 32 + 4 * sub + i];
            const float a2 = a * csn.x - c * csn.y;
            c = a * csn.y + c * csn.x;
            a = a2;
          }
          const uint32_t p = __nv_cvt_float2_to_fp8x2(make_float2(a, c), __NV_SATFINITE, __NV_E4M3);
          if (i & 1) pk[i >> 1] |= p << 16; else pk[i >> 1] = p;
        }
        asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" :: "r"(qs + swz64(row, sub >> 1) + 8 * (sub & 1)), "r"(pk[0]), "r"(pk[1]) : "memory");
      }
#if QDIST
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // the start arrive; the merge pushes need it
#endif
    }
    if (writer && !DW) {
      // the block's new keys and values: into the cache, and into the patch buffer that overwrites their
      // (stale) gathered rows in the newest tile
      // tokens warp and warp + 4, their loads and reductions interleaved
      uint32_t kb2x[2], vb2x[2];
      float2 kx[2];
      float ssx[2];
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const int j = min(warp + 4 * jj, L - 1);
        asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(kb2x[jj]) : "r"(v16base + 8192 + j * 256 + 4 * lane));
        asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(vb2x[jj]) : "r"(v16base + 8192 + j * 256 + 128 + 4 * lane));
        __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&kb2x[jj]);
        kx[jj] = make_float2(__bfloat162float(x2.x), __bfloat162float(x2.y));
        ssx[jj] = kx[jj].x * kx[jj].x + kx[jj].y * kx[jj].y;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int jj = 0; jj < 2; jj++) ssx[jj] += __shfl_xor_sync(0xffffffffu, ssx[jj], o);
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const int j = warp + 4 * jj;
        if (j >= L) continue;
        const int64_t loc = __shfl_sync(0xffffffffu, loc_l, j);
        uint32_t vb2 = vb2x[jj];
        const float rk = rsqrtf(ssx[jj] / 64.f + 1e-5f);
        float2 y = make_float2(kx[jj].x * rk, kx[jj].y * rk);
        if (theta > 0.f) {
          const float2 csn = s_csn[j * 32 + lane];
          y = make_float2(y.x * csn.x - y.y * csn.y, y.x * csn.y + y.y * csn.x);
        }
        const int64_t off = (loc * Hkv + kh) * 64 + 2 * lane;
        const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * __fdividef(1.f, ksc), y.y * __fdividef(1.f, ksc)), __NV_SATFINITE, __NV_E4M3);
        __nv_bfloat162 v2 = *reinterpret_cast<__nv_bfloat162*>(&vb2);
        const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(
            make_float2(__bfloat162float(v2.x) * __fdividef(1.f, vsc), __bfloat162float(v2.y) * __fdividef(1.f, vsc)), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pv;
        // key j of the 8-key K tile (dims 2 lane, 2 lane + 1), and its value as f16 in the 16-key V tile
        asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(mk + swz64(j, lane >> 3) + ((2 * lane) & 15)), "h"((unsigned short)pk) : "memory");
        const uint32_t vh = e4m3x2_to_pvx2<FXB>((unsigned short)pv);
        asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(mv + j * 128 + (((lane >> 2) ^ (j & 7)) << 4) + ((4 * lane) & 15)), "r"(vh) : "memory");
      }
    }
    }  // wg0
  }
  fence_async();
  wg_sync();
  if constexpr (WS2) {
    if (tid >= 128) {  // the prep warps are done
      const int csx = csx_pre, p0x = csx - L, stx = max(0, p0x - window + 1), ntx = (p0x - stx + 63) >> 6;
      if (VCW && W2J && VB == 2 && STAGES >= 2 && (rank + 1) * ntx / CL - rank * ntx / CL == 2) {
        // VCW: they convert the two V tiles to f16 while warps 0-3 run QK^T and the softmax
        // VCS: tile 0 is converted and released (bar 9) before tile 1's wait, so tile 0's PV starts on it alone
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mbar_wait(&full_bar[kk], 0);
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int row = (tid - 128) & 63, cc = ((tid - 128) >> 6) + 2 * i;
        const uint32_t vb = sbase + kk * STAGE_BYTES + 4096, v16 = v16base + kk * 8192;
        uint32_t x0, x1, x2, x3;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vb + swz64(row, cc)));
        uint32_t y[8];
        e4m3x4_to_pvx4<FXB>(x0, y[0], y[1]);
        e4m3x4_to_pvx4<FXB>(x1, y[2], y[3]);
        e4m3x4_to_pvx4<FXB>(x2, y[4], y[5]);
        e4m3x4_to_pvx4<FXB>(x3, y[6], y[7]);
        const uint32_t d0 = v16 + row * 128 + (((2 * cc) ^ (row & 7)) << 4);
        const uint32_t d1 = v16 + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
      }
      fence_async();
      if (kk == 0) asm volatile("bar.arrive 9, 256;\n" ::: "memory");
      else asm volatile("bar.arrive 10, 256;\n" ::: "memory");
    }
      }
      return;
    }
  }
#if QDIST
  if constexpr (QD) {
#if SAM3
    // MW: the other warpgroups' cluster wait (the start arrive), which also acquires q_bar's initialization
    if (MW && !wg0) asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    mbar_wait(&q_bar, 0);  // every rank's query rows are in
#else
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // every rank's query rows are in
#endif
    fence_async();
  }
#endif

  // ---- attention over this CTA's tiles
  const int w = warp;
  const int g = lane >> 2, t4 = lane & 3;
  const int r0 = 16 * w + g;
  const int wlo = max(st, p0 + L - window);
  float S[32], O[32];
  float m_r[2] = {FXB ? 0.f : -INFINITY, FXB ? 0.f : -INFINITY}, l_r[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 32; i++) O[i] = 0.f;
  reg_fence(O);
  const float sl2 = scale_log2_base * ksc;
  const uint64_t dq0 = gdesc64(qs), dq1 = gdesc64(qs + 32);
  const uint64_t dk0 = gdesc64(sb);
  const uint64_t dv0 = gdesc(v16b);
#if SWAPD
  // Decode steps (q_len 1): keys on M and the 8 queries on N (m64n8 wgmmas), so a thread holds 4 scores
  // of its 2 query columns instead of 32 (24 of them padding rows). P goes through shared memory as a
  // K-major [8 queries][64 keys] f16 tile (query rows 8-63 of qs are unused at q_len 1), and O^T
  // (64 dims x 8 queries) accumulates in 4 registers. The running max of a column is shared by the CTA.
  const bool swp = PUSH && L == 1;
  float so[4] = {0.f, 0.f, 0.f, 0.f}, sm[2] = {-INFINITY, -INFINITY}, sls[2] = {0.f, 0.f};
  float* sred = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES + 3072);  // [4 warps][8 columns]
  if (swp) {
    const uint32_t pT = qs + 1024;
    const uint64_t dpT = gdesc(pT);
    float s[4];
    // softmax of the scores s (key rows 16 w + g (+8); key j = row - roff of P^T), then nkk 16-key PV steps
    auto soft_pv = [&](int roff, int nkk, uint64_t dva) {
      float p[4];
      bool bad = sm[0] == -INFINITY || sm[1] == -INFINITY;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        p[i] = ex2(fmaf(s[i], sl2, -(sm[i & 1] == -INFINITY ? 0.f : sm[i & 1])));
        bad = bad || !(p[i] <= LZT_SW);
      }
      if (__syncthreads_or(bad)) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
          float mx = fmaxf(s[c], s[2 + c]);
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
          if (g == 0) sred[w * 8 + 2 * t4 + c] = mx;
        }
        bar_named(4, 128);
#pragma unroll
        for (int c = 0; c < 2; c++) {
          const int q = 2 * t4 + c;
          const float mx = fmaxf(fmaxf(sred[q], sred[8 + q]), fmaxf(sred[16 + q], sred[24 + q]));
          const float mnew = fmaxf(sm[c], mx * sl2 + LZH_SL);
          const float corr = ex2(sm[c] - (mnew == -INFINITY ? 0.f : mnew));
          sm[c] = mnew;
          sls[c] *= corr;
          so[c] *= corr;
          so[2 + c] *= corr;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) p[i] = ex2(fmaf(s[i], sl2, -(sm[i & 1] == -INFINITY ? 0.f : sm[i & 1])));
      }
      uint16_t ph[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const __half h = __float2half_rn(p[i]);
        ph[i] = *reinterpret_cast<const uint16_t*>(&h);
      }
      sls[0] += p[0] + p[2];
      sls[1] += p[1] + p[3];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int j = 16 * w + g + 8 * (i >> 1) - roff, q = 2 * t4 + (i & 1);
        if (j >= 0 && j < 16 * nkk)
          asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(pT + q * 128 + ((((j >> 3) ^ q) & 7) << 4) + 2 * (j & 7)), "h"(ph[i]) : "memory");
      }
      fence_async();
      bar_named(1, 128);
      reg_fence4(so);
      wg_fence();
      for (int kk = 0; kk < nkk; kk++) wgmma_pvs(so, dva + kk * 128, dpT + 2 * kk);
      wg_commit();
    };
    if (writer) {
      // the new key p0, as row 48 of a 64-row A tile that ends with the 16-row new-key tile mk (rows 0-47
      // are other shared memory, masked); its V row is key 0 of the 16-key f16 tile mv
      const uint64_t dmk = gdesc64(mk - 3072);
      wg_fence();
      wgmma_qk8(s, dmk, dq0, 0);
      wgmma_qk8(s, dmk + 2, dq1, 1);
      wg_commit();
      wg_wait<0>();
      reg_fence4(s);
#pragma unroll
      for (int i = 0; i < 4; i++)
        if (16 * w + g + 8 * (i >> 1) != 48) s[i] = -INFINITY;
      soft_pv(48, 1, gdesc(mv));
    }
    for (int k = 0; k < n; k++) {
      mbar_wait(&full_bar[k % STAGES], (k / STAGES) & 1);
      const int kfirst = kbase + 64 * k;
      const uint32_t kb = sbase + (k % STAGES) * STAGE_BYTES;
      const uint32_t vb = kb + 4096;
      const uint32_t v16 = v16base + (k & (VB - 1)) * 8192;
      const uint64_t dk = dk0 + (uint32_t)((k % STAGES) * (STAGE_BYTES >> 4));
      const uint64_t dv = dv0 + (uint32_t)((k & (VB - 1)) * 512);
      fence_async();
      reg_fence4(s);
      wg_fence();
      wgmma_qk8(s, dk, dq0, 0);
      wgmma_qk8(s, dk + 2, dq1, 1);
      wg_commit();
      if (k >= 1 && k + STAGES - 1 < n) {
        mbar_wait(&empty_bar[(k - 1) % STAGES], ((k - 1) / STAGES) & 1);
        issue_kv(k + STAGES - 1, pe0, pe1);
        if (k + STAGES < n) pt_load(k + STAGES, pe0, pe1);
      }
      if constexpr (VB == 1) {
        if (k > 0) {
          wg_wait<1>();
          bar_named(2, 128);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int row = tid & 63, cc = (tid >> 6) + 2 * i;
        uint32_t x0, x1, x2, x3;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vb + swz64(row, cc)));
        uint32_t y[8];
        e4m3x4_to_pvx4<FXB>(x0, y[0], y[1]);
        e4m3x4_to_pvx4<FXB>(x1, y[2], y[3]);
        e4m3x4_to_pvx4<FXB>(x2, y[4], y[5]);
        e4m3x4_to_pvx4<FXB>(x3, y[6], y[7]);
        const uint32_t d0 = v16 + row * 128 + (((2 * cc) ^ (row & 7)) << 4);
        const uint32_t d1 = v16 + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
      }
      wg_wait<0>();
      reg_fence4(s);
      reg_fence4(so);
      mbar_arrive(&empty_bar[k % STAGES]);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int kp = kfirst + 16 * w + g + 8 * (i >> 1);
        if (!(kp >= st && kp <= p0 && kp > p0 - window)) s[i] = -INFINITY;
      }
      soft_pv(0, 4, dv);
    }
    wg_wait<0>();
    reg_fence4(so);
    // column sums: over the warp's key rows, then over the 4 warps
#pragma unroll
    for (int c = 0; c < 2; c++) {
      sls[c] += __shfl_xor_sync(0xffffffffu, sls[c], 4);
      sls[c] += __shfl_xor_sync(0xffffffffu, sls[c], 8);
      sls[c] += __shfl_xor_sync(0xffffffffu, sls[c], 16);
    }
    __syncthreads();
    if (g == 0) {
      sred[w * 8 + 2 * t4] = sls[0];
      sred[w * 8 + 2 * t4 + 1] = sls[1];
    }
    __syncthreads();
  } else
#else
  const bool swp = false;
#endif
  {
  if (writer && wg0) {
    // the block's own keys p0 .. p0 + L - 1 (key c visible to token j when c <= j), while the first
    // tiles' gathers are in flight; this sets the running max, and its PV is waited for with tile 0's QK
    if constexpr (DW) {
      mbar_wait(&w_bar, 0);
      fence_async();
    }
    float s4[4] = {0.f, 0.f, 0.f, 0.f};
    const uint64_t dmk = gdesc64(mk);
    wg_fence();
    wgmma_qk8(s4, dq0, dmk, 0);
    wgmma_qk8(s4, dq1, dmk + 2, 1);
    wg_commit();
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < 4; i++) asm volatile("" : "+f"(s4[i]) :: "memory");
    uint32_t pm[4];
    pm[1] = 0u;  // QS: rows 8-15 are padding
#pragma unroll
    for (int hr = 0; hr < (QS ? 1 : 2); hr++) {
      const int jt = min(QS ? (qrb >> 3) + w : (r0 + 8 * hr) >> 3, L - 1);
#pragma unroll
      for (int e = 0; e < 2; e++)
        if (2 * t4 + e > jt) s4[2 * hr + e] = -INFINITY;
      if constexpr (!FXB) {
      float mx = fmaxf(s4[2 * hr], s4[2 * hr + 1]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      m_r[hr] = mx * sl2;  // key 0 is visible to every token, so this is finite
      }
      const float e0 = ex2(fmaf(s4[2 * hr], sl2, -m_r[hr])), e1 = ex2(fmaf(s4[2 * hr + 1], sl2, -m_r[hr]));
      pm[hr] = pack_px<FXB>(e0, e1);
      l_r[hr] = e0 + e1;
    }
    pm[2] = pm[3] = 0u;
    reg_fence(O);
    wg_fence();
    wgmma_pvx<FXB>(O, pm, gdesc(mv));
    wg_commit();
  }

  if (W2J && WS2 && VB == 2 && STAGES >= 2 && n == 2) {
    mbar_wait(&full_bar[0], 0);
    mbar_wait(&full_bar[1], 0);
    fence_async();
    float S1[32];
    reg_fence(S);
    reg_fence(S1);
    wg_fence();
    wgmma_qk(S, dq0, dk0, 0);
    wgmma_qk(S, dq1, dk0 + 2, 1);
    wgmma_qk(S1, dq0, dk0 + (uint32_t)(STAGE_BYTES >> 4), 0);
    wgmma_qk(S1, dq1, dk0 + (uint32_t)(STAGE_BYTES >> 4) + 2, 1);
    wg_commit();
    if (!VCW) {
#pragma unroll
    for (int kk = 0; kk < 2; kk++)
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int row = tid & 63, cc = (tid >> 6) + 2 * i;
        const uint32_t vb = sbase + kk * STAGE_BYTES + 4096, v16 = v16base + kk * 8192;
        uint32_t x0, x1, x2, x3;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vb + swz64(row, cc)));
        uint32_t y[8];
        e4m3x4_to_pvx4<FXB>(x0, y[0], y[1]);
        e4m3x4_to_pvx4<FXB>(x1, y[2], y[3]);
        e4m3x4_to_pvx4<FXB>(x2, y[4], y[5]);
        e4m3x4_to_pvx4<FXB>(x3, y[6], y[7]);
        const uint32_t d0 = v16 + row * 128 + (((2 * cc) ^ (row & 7)) << 4);
        const uint32_t d1 = v16 + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
      }
    }
    wg_wait<0>();
    reg_fence(S);
    reg_fence(S1);
    reg_fence(O);
    mbar_arrive(&empty_bar[0]);
    mbar_arrive(&empty_bar[1]);
    auto mask_t = [&](float* Sx, int kfirst) {
      if (kfirst + 63 > p0 || kfirst < wlo) {
#pragma unroll
        for (int hr = 0; hr < (QS ? 1 : 2); hr++) {
          const int pj = p0 + min(QS ? (qrb >> 3) + w : (r0 + 8 * hr) >> 3, L - 1);
#pragma unroll
          for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              const int kp = kfirst + 8 * j + 2 * t4 + e;
              if (!(kp >= st && kp <= pj && kp > pj - window)) Sx[4 * j + 2 * hr + e] = -INFINITY;
            }
        }
      }
    };
    mask_t(S, kbase);
    mask_t(S1, kbase + 64);
#pragma unroll
    for (int hr = 0; hr < (FXB ? 0 : QS ? 1 : 2); hr++) {  // FXB: no max pass
      float a[8];
#pragma unroll
      for (int j = 0; j < 8; j++)
        a[j] = fmaxf(fmaxf(S[4 * j + 2 * hr], S[4 * j + 2 * hr + 1]), fmaxf(S1[4 * j + 2 * hr], S1[4 * j + 2 * hr + 1]));
      a[0] = fmaxf(a[0], a[1]); a[2] = fmaxf(a[2], a[3]); a[4] = fmaxf(a[4], a[5]); a[6] = fmaxf(a[6], a[7]);
      a[0] = fmaxf(a[0], a[2]); a[4] = fmaxf(a[4], a[6]);
      float mx = fmaxf(a[0], a[4]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = fmaxf(m_r[hr], mx * sl2 + LZH_SL);
      const float corr = ex2(m_r[hr] - (mnew == -INFINITY ? 0.f : mnew));
      m_r[hr] = mnew;
      l_r[hr] *= corr;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        O[4 * j + 2 * hr] *= corr;
        O[4 * j + 2 * hr + 1] *= corr;
      }
    }
    uint32_t pa0[4][4], pa1[4][4];
    auto exp_t = [&](const float* Sx, uint32_t (*pax)[4]) {
      if (QS) {
#pragma unroll
        for (int j = 0; j < 8; j++) pax[j >> 1][(j & 1) * 2 + 1] = 0u;
      }
#pragma unroll
      for (int hr = 0; hr < (QS ? 1 : 2); hr++) {
        const float base = m_r[hr] == -INFINITY ? 0.f : m_r[hr];
        uint32_t p[8];
        float f[8];  // the row sum adds the unrounded FP32 exponentials, as FA3 does
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float e0 = ex2(fmaf(Sx[4 * j + 2 * hr], sl2, -base)), e1 = ex2(fmaf(Sx[4 * j + 2 * hr + 1], sl2, -base));
          p[j] = pack_px<FXB>(e0, e1);
          f[j] = e0 + e1;
          pax[j >> 1][(j & 1) * 2 + hr] = p[j];
        }
        l_r[hr] += fsum8(f);
      }
    };
    exp_t(S, pa0);
    fence_async();
    if (VCW) bar_named(9, 256);  // warps 4-7 converted the V tiles
    else bar_named(1, 128);
    reg_fence(O);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgmma_pvx<FXB>(O, pa0[kk], dv0 + kk * 128);
    wg_commit();
    exp_t(S1, pa1);  // under tile 0's PV
    if (VCW) bar_named(10, 256);  // warps 4-7 converted V tile 1
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgmma_pvx<FXB>(O, pa1[kk], dv0 + 512 + kk * 128);
    wg_commit();
  } else
  for (int k = 0; k < nw; k++) {
    mbar_wait(&fb[k % STAGES], (k / STAGES) & 1);
    const int kfirst = kbase + 64 * KT(k);
    const bool need_mask = kfirst + 63 > p0 || kfirst < wlo;
    const uint32_t kb = sb + (k % STAGES) * STAGE_BYTES;
    const uint32_t vb = kb + 4096;
    const uint32_t v16 = v16b + (k & (VB - 1)) * 8192;
    const uint64_t dk = dk0 + (uint32_t)((k % STAGES) * (STAGE_BYTES >> 4));
    const uint64_t dv = dv0 + (uint32_t)((k & (VB - 1)) * 512);
    fence_async();

    reg_fence(S);
    wg_fence();
    wgmma_qk(S, dq0, dk, 0);
    wgmma_qk(S, dq1, dk + 2, 1);
    wg_commit();
    if (FI < STAGES && k == 0) {
#pragma unroll
      for (int s = FI; s < STAGES; s++)
        if (s < nw) issue_kv(s, ce[s][0], ce[s][1]);
    }
    if (k >= 1 && k + STAGES - 1 < nw) {
      mbar_wait(&eb[(k - 1) % STAGES], ((k - 1) / STAGES) & 1);
      issue_kv(k + STAGES - 1, pe0, pe1);
      if (k + STAGES < nw) pt_load(KT(k + STAGES), pe0, pe1);
    }
    if constexpr (VB == 1) {
      // one V buffer: every warp's part of the previous PV (each reads the whole tile) must be done
      if (k > 0) {
        wg_wait<1>();
        bar_named(2, 128);
      }
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int row = tid & 63, cc = (tid >> 6) + 2 * i;
      uint32_t x0, x1, x2, x3;
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vb + swz64(row, cc)));
      uint32_t y[8];
      e4m3x4_to_pvx4<FXB>(x0, y[0], y[1]);
      e4m3x4_to_pvx4<FXB>(x1, y[2], y[3]);
      e4m3x4_to_pvx4<FXB>(x2, y[4], y[5]);
      e4m3x4_to_pvx4<FXB>(x3, y[6], y[7]);
      const uint32_t d0 = v16 + row * 128 + (((2 * cc) ^ (row & 7)) << 4);
      const uint32_t d1 = v16 + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4);
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
    }
    wg_wait<0>();
    reg_fence(S);
    reg_fence(O);
    mbar_arrive(&eb[k % STAGES]);

    if (need_mask) {
#pragma unroll
      for (int hr = 0; hr < (QS ? 1 : 2); hr++) {
        const int pj = p0 + min(QS ? (qrb >> 3) + w : (r0 + 8 * hr) >> 3, L - 1);
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int kp = kfirst + 8 * j + 2 * t4 + e;
            if (!(kp >= st && kp <= pj && kp > pj - window)) S[4 * j + 2 * hr + e] = -INFINITY;
          }
      }
    }
    uint32_t pa[4][4];
    float rs[2];
    auto exp_tile = [&]() {
      if (QS) {
        rs[1] = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) pa[j >> 1][(j & 1) * 2 + 1] = 0u;
      }
#pragma unroll
      for (int hr = 0; hr < (QS ? 1 : 2); hr++) {
        const float base = m_r[hr] == -INFINITY ? 0.f : m_r[hr];
        uint32_t p[8];
        float f[8];  // the row sum adds the unrounded FP32 exponentials, as FA3 does
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float e0 = ex2(fmaf(S[4 * j + 2 * hr], sl2, -base)), e1 = ex2(fmaf(S[4 * j + 2 * hr + 1], sl2, -base));
          p[j] = pack_px<FXB>(e0, e1);
          f[j] = e0 + e1;
          pa[j >> 1][(j & 1) * 2 + hr] = p[j];
        }
        rs[hr] = fsum8(f);
      }
    };
    bool bad = true;  // the first tile has no running max yet: go straight to setting it
    if (FXB) {
      exp_tile();  // FXB: the fixed reference needs no max
      bad = false;
    } else if (k > 0) {
      exp_tile();
      bad = QS ? (!(rs[0] <= LZT_SL) || m_r[0] == -INFINITY)
               : (!(rs[0] <= LZT_SL) || !(rs[1] <= LZT_SL) || m_r[0] == -INFINITY || m_r[1] == -INFINITY);
    }
    if (__any_sync(0xffffffffu, bad)) {
#pragma unroll
      for (int hr = 0; hr < (QS ? 1 : 2); hr++) {
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; j++) a[j] = fmaxf(S[4 * j + 2 * hr], S[4 * j + 2 * hr + 1]);
        a[0] = fmaxf(a[0], a[1]); a[2] = fmaxf(a[2], a[3]); a[4] = fmaxf(a[4], a[5]); a[6] = fmaxf(a[6], a[7]);
        a[0] = fmaxf(a[0], a[2]); a[4] = fmaxf(a[4], a[6]);
        float mx = fmaxf(a[0], a[4]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mnew = fmaxf(m_r[hr], mx * sl2 + LZH_SL);
        const float corr = ex2(m_r[hr] - (mnew == -INFINITY ? 0.f : mnew));
        m_r[hr] = mnew;
        l_r[hr] *= corr;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          O[4 * j + 2 * hr] *= corr;
          O[4 * j + 2 * hr + 1] *= corr;
        }
      }
      exp_tile();
    }
    l_r[0] += rs[0];
    l_r[1] += rs[1];

    fence_async();
    bar_named(MW && !wg0 ? 11 + wgi : 1, 128);
    reg_fence(O);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgmma_pvx<FXB>(O, pa[kk], dv + kk * 128);
    wg_commit();
  }
  if constexpr (MW) {
    // the other warpgroups' FP32 partials (O, m, the per-thread l) into warpgroup 0's registers, rescaled to
    // their common max in FP32: [9][128 threads] float4 in each warpgroup's own stage region
    wg_wait<0>();
    reg_fence(O);
    if (!wg0) {
      float4* xo = reinterpret_cast<float4*>(smem + (sb - sbase));
#pragma unroll
      for (int q = 0; q < 8; q++) xo[q * 128 + tid] = make_float4(O[4 * q], O[4 * q + 1], O[4 * q + 2], O[4 * q + 3]);
      xo[8 * 128 + tid] = make_float4(m_r[0], m_r[1], l_r[0], l_r[1]);
      asm volatile("bar.arrive 15, %0;\n" :: "n"(128 * NW) : "memory");
    } else {
      asm volatile("bar.sync 15, %0;\n" :: "n"(128 * NW) : "memory");
#pragma unroll
      for (int x = 1; x < NW; x++) {
        const float4* xo = reinterpret_cast<const float4*>(smem + XOFF + (x - 1) * WGB);
        const float4 ml = xo[8 * 128 + tid];
        const float mo[2] = {ml.x, ml.y}, lo[2] = {ml.z, ml.w};
        float fa[2], fx[2];
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          const float M = fmaxf(m_r[hr], mo[hr]), base = M == -INFINITY ? 0.f : M;
          fa[hr] = ex2(m_r[hr] - base);
          fx[hr] = ex2(mo[hr] - base);
          m_r[hr] = M;
          l_r[hr] = fmaf(l_r[hr], fa[hr], lo[hr] * fx[hr]);
        }
#pragma unroll
        for (int q = 0; q < 8; q++) {
          const float4 v = xo[q * 128 + tid];
          O[4 * q] = fmaf(O[4 * q], fa[0], v.x * fx[0]);
          O[4 * q + 1] = fmaf(O[4 * q + 1], fa[0], v.y * fx[0]);
          O[4 * q + 2] = fmaf(O[4 * q + 2], fa[1], v.z * fx[1]);
          O[4 * q + 3] = fmaf(O[4 * q + 3], fa[1], v.w * fx[1]);
        }
      }
    }
  }
  float pf[2] = {1.f, 1.f};  // MPRE: 2^m of each row (0 for a row with no keys, whose O and l are 0)
  if (MPRE && !swp && !FXB) {
#pragma unroll
    for (int hr = 0; hr < (QS ? 1 : 2); hr++) pf[hr] = ex2(m_r[hr]);
  }
  if constexpr (QS) {
    // (QS: the row sum and its 2^m scale do not depend on PV, so they run under the last PV wgmma)
    l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], 1);
    l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], 2);
    if (MPRE && !swp && !FXB) l_r[0] *= pf[0];
  }
  wg_wait<0>();
  reg_fence(O);

  // ---- partials to smem, merged across the cluster
  if constexpr (!QS) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      l_r[hr] += __shfl_xor_sync(0xffffffffu, l_r[hr], 1);
      l_r[hr] += __shfl_xor_sync(0xffffffffu, l_r[hr], 2);
    }
  }
  if (MPRE && !swp && !FXB) {
#pragma unroll
    for (int hr = 0; hr < (QS ? 1 : 2); hr++) {
      if (!QS) l_r[hr] *= pf[hr];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        O[4 * j + 2 * hr] *= pf[hr];
        O[4 * j + 2 * hr + 1] *= pf[hr];
      }
    }
  }
  }
  float2 mla[RPW][CL], ova[RPW][CL];
  if constexpr (PUSH) {
    // push: each row's partial goes straight into its owner rank's buffer, slot [this rank][row % RPC],
    // so one cluster barrier completes the exchange and the owner merges from its own shared memory
    float* pO = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES + 4096 + VREG + 2048 + 3072);  // [CL][RPC][64]
    float2* pML = reinterpret_cast<float2*>(pO + CL * RPC * 64);                                     // [CL][RPC]
#if SWAPD
    if (swp) {
      // O^T entries (dim 16 w + g (+8), query 2 t4 (+1)) and, from warp 0, each query's (m, l)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int d = 16 * w + g + 8 * (i >> 1), q = 2 * t4 + (i & 1);
        const int owner = q / RPC, slot = rank * RPC + (q - owner * RPC);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n"
                     :: "r"(mapa_nv(smem_u32(pO + f32p(slot, d)), owner)), "f"(so[i]),
                        "r"(mapa_nv(smem_u32(&merge_bar), owner)) : "memory");
      }
      if (w == 0) {
        const int q = lane & 7;
        const float m0 = __shfl_sync(0xffffffffu, sm[0], q >> 1), m1 = __shfl_sync(0xffffffffu, sm[1], q >> 1);
        if (lane < 8) {
          const float l = sred[q] + sred[8 + q] + sred[16 + q] + sred[24 + q];
          const int owner = q / RPC, slot = rank * RPC + (q - owner * RPC);
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                       :: "r"(mapa_nv(smem_u32(pML + slot), owner)), "f"(q & 1 ? m1 : m0), "f"(l),
                          "r"(mapa_nv(smem_u32(&merge_bar), owner)) : "memory");
        }
      }
    }
#endif
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int rg = QS ? (hr == 0 ? 8 * w + g : 64) : r0 + 8 * hr;
      if (rg < R && !swp && wg0) {
        const int owner = rg / RPC, slot = rank * RPC + (rg - owner * RPC);
        const uint32_t dO = mapa_nv(smem_u32(pO + slot * 64 + 2 * t4), owner);
#if SAM
        const uint32_t mb = mapa_nv(smem_u32(&merge_bar), owner);
        // FP32 (unnormalized O, as FA3's split-KV partials): the row's 16 values of this thread in one 64-B run
        // of the owner's slot (f32pos layout), four v4 stores
        (void)dO;
        if (SLOC && owner == rank) {
          const uint32_t sF = smem_u32(pO) + slot * 256;
#pragma unroll
          for (int k = 0; k < 4; k++)
            asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(sF + 16 * ((4 * k + t4) ^ (4 * (slot & 1)))), "f"(O[8 * k + 2 * hr]), "f"(O[8 * k + 2 * hr + 1]),
                            "f"(O[8 * k + 4 + 2 * hr]), "f"(O[8 * k + 5 + 2 * hr]) : "memory");
          if (t4 == 0)
            asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n"
                         :: "r"(smem_u32(pML + slot)), "f"(m_r[hr]), "f"(l_r[hr]) : "memory");
        } else {
          const uint32_t dF = mapa_nv(smem_u32(pO) + slot * 256, owner);
#pragma unroll
          for (int k = 0; k < 4; k++)
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                         :: "r"(dF + 16 * ((4 * k + t4) ^ (4 * (slot & 1)))), "f"(O[8 * k + 2 * hr]), "f"(O[8 * k + 2 * hr + 1]),
                            "f"(O[8 * k + 4 + 2 * hr]), "f"(O[8 * k + 5 + 2 * hr]), "r"(mb) : "memory");
          if (t4 == 0)
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                         :: "r"(mapa_nv(smem_u32(pML + slot), owner)), "f"(m_r[hr]), "f"(l_r[hr]), "r"(mb) : "memory");
        }
#else
#pragma unroll
        for (int j = 0; j < 8; j++)
          asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n"
                       :: "r"(dO + 32 * j), "f"(O[4 * j + 2 * hr]), "f"(O[4 * j + 2 * hr + 1]) : "memory");
        if (t4 == 0)
          asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n"
                       :: "r"(mapa_nv(smem_u32(pML + slot), owner)), "f"(m_r[hr]), "f"(l_r[hr]) : "memory");
#endif
      }
    }
    float sg0 = 0.f, sg1 = 0.f;  // MPRE: the row's gate sigmoids, before the wait
    if (MPRE) {
      __nv_bfloat162 g2 = *reinterpret_cast<__nv_bfloat162*>(&gate[0]);
      sg0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
      sg1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
    }
#if SAM
    {
      // wait for every rank's partials of this rank's rows (none to wait for if it owns no rows)
      const int nown = max(0, min(RPC, R - rank * RPC));
      if (nown > 0) {
        if (threadIdx.x == 0)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                       :: "r"(smem_u32(&merge_bar)), "r"((SLOC ? CL - 1 : CL) * nown * 264) : "memory");
        mbar_wait(&merge_bar, 0);
        if constexpr (SLOC) bar_named(5, 128 * NW);  // this rank's own partials (st.shared) are in
      }
    }
#else
    cluster_sync();
#endif
#if CMRG
    if constexpr (M8) {
      const int rr = tid >> 3, r = rank * RPC + rr, s8 = tid & 7;
      const bool act = rr < RPC && r < R;
      const int rrc = act ? rr : 0;
      float2 ml[CL];
      float2 ov[CL][4];
#pragma unroll
      for (int c = 0; c < CL; c++) {
        ml[c] = pML[c * RPC + rrc];
        const int sl = c * RPC + rrc, o = (s8 >> 2) & 1;  // o: odd-first read order, conflict-free
        const float4* src = reinterpret_cast<const float4*>(pO + sl * 64 + 8 * (s8 ^ (2 * (sl & 1))));
        const float4 x0 = src[o], x1 = src[o ^ 1];
        const float4 u0 = o ? x1 : x0, u1 = o ? x0 : x1;
        ov[c][0] = make_float2(u0.x, u0.y);
        ov[c][1] = make_float2(u0.z, u0.w);
        ov[c][2] = make_float2(u1.x, u1.y);
        ov[c][3] = make_float2(u1.z, u1.w);
      }
      float ms = -INFINITY;
#pragma unroll
      for (int c = 0; c < CL; c++) ms = fmaxf(ms, ml[c].x);
      const float bs = ms == -INFINITY ? 0.f : ms;
      float l = 0.f, a[8];
#pragma unroll
      for (int j = 0; j < 8; j++) a[j] = 0.f;
#pragma unroll
      for (int c = 0; c < CL; c++) {
        const float f = ex2(ml[c].x - bs);
        l = fmaf(ml[c].y, f, l);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float2 v = ov[c][q];
          a[2 * q] = fmaf(v.x, f, a[2 * q]);
          a[2 * q + 1] = fmaf(v.y, f, a[2 * q + 1]);
        }
      }
      const float inv = __fdividef(vsc, l);
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        a[j] *= inv;
        ss = fmaf(a[j], a[j], ss);
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rr2 = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      if (act) {
        const int64_t t = b * L + ((qrb + r) >> 3);
        const int qh = kh * 8 + (r & 7);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          __nv_bfloat162 g2 = *reinterpret_cast<__nv_bfloat162*>(&gate[q]);
          const float y0 = __fdividef(a[2 * q] * rr2, 1.f + __expf(-__bfloat162float(g2.x)));
          const float y1 = __fdividef(a[2 * q + 1] * rr2, 1.f + __expf(-__bfloat162float(g2.y)));
          *reinterpret_cast<__nv_bfloat162*>(out + (t * Hq + qh) * 64 + m8col(s8, q)) =
              __floats2bfloat162_rn(y0, y1);
        }
      }
    } else
    // compact merge: one row at a time (short code: it runs cold, once, on the kernel's critical path)
#if MRG2
    if (MPRE) {
      // MRG2: the senders scaled their partials to the fixed reference 2^0 (|scores| <= 8.5^2 scale_log2 <= 90 keeps
      // 2^m l finite in f32), so the merge is a plain sum; the dim and row sums run as four independent chains
      const int rr = mw, r = rank * RPC + rr;
      if (rr < RPC && r < R) {
        // (FP32: O 2^m and l 2^m of each partial)
        float2 ov[CL];
        float lc[CL];
#pragma unroll
        for (int c = 0; c < CL; c++) {
          ov[c] = *reinterpret_cast<const float2*>(pO + f32p(c * RPC + rr, 2 * lane));
          lc[c] = pML[c * RPC + rr].y;
        }
        float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f}, sl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < CL; c++) {
          s0[c & 3] += ov[c].x;
          s1[c & 3] += ov[c].y;
          sl[c & 3] += lc[c];
        }
        const float l = (sl[0] + sl[1]) + (sl[2] + sl[3]);
        const float inv = __fdividef(vsc, l);
        const float a0 = ((s0[0] + s0[1]) + (s0[2] + s0[3])) * inv;
        const float a1 = ((s1[0] + s1[1]) + (s1[2] + s1[3])) * inv;
        const float rr2 = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / 64.f) + 1e-5f);
        const int64_t t = b * L + ((qrb + r) >> 3);
        const int qh = kh * 8 + (r & 7);
        const float y0 = a0 * rr2 * sg0;
        const float y1 = a1 * rr2 * sg1;
        *reinterpret_cast<__nv_bfloat162*>(out + (t * Hq + qh) * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
      }
    } else
#endif
#pragma unroll 1
    for (int i = 0; i < RPW; i++) {
      const int rr = mw + 4 * NW * i, r = rank * RPC + rr;
      if (rr >= RPC || r >= R) break;
      float2 ml[CL], ov[CL];
#pragma unroll
      for (int c = 0; c < CL; c++) {
        ml[c] = pML[c * RPC + rr];
        ov[c] = *reinterpret_cast<const float2*>(pO + f32p(c * RPC + rr, 2 * lane));
      }
      float ms = -INFINITY;
#pragma unroll
      for (int c = 0; c < CL; c++) ms = fmaxf(ms, ml[c].x);
      const float bs = ms == -INFINITY ? 0.f : ms;
      float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int c = 0; c < CL; c++) {
        const float f = ex2(ml[c].x - bs);
        l = fmaf(ml[c].y, f, l);
        a0 = fmaf(ov[c].x, f, a0);
        a1 = fmaf(ov[c].y, f, a1);
      }
      const float inv = __fdividef(vsc, l);
      a0 *= inv;
      a1 *= inv;
      const float rr2 = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / 64.f) + 1e-5f);
      const int64_t t = b * L + ((qrb + r) >> 3);
      const int qh = kh * 8 + (r & 7);
      uint32_t gi = gate[0];
#pragma unroll
      for (int q = 1; q < RPW; q++)
        if (i == q) gi = gate[q];
      __nv_bfloat162 g2 = *reinterpret_cast<__nv_bfloat162*>(&gi);
      const float y0 = __fdividef(a0 * rr2, 1.f + __expf(-__bfloat162float(g2.x)));
      const float y1 = __fdividef(a1 * rr2, 1.f + __expf(-__bfloat162float(g2.y)));
      *reinterpret_cast<__nv_bfloat162*>(out + (t * Hq + qh) * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
    }
    return;
#else
#pragma unroll
    for (int i = 0; i < RPW; i++) {
      const int rr = min(warp + 4 * i, RPC - 1);
#pragma unroll
      for (int c = 0; c < CL; c++) {
        mla[i][c] = pML[c * RPC + rr];
        ova[i][c] = *reinterpret_cast<const float2*>(pO + f32p(c * RPC + rr, 2 * lane));
      }
    }
#endif
  } else {
    __syncthreads();
    float* sO = reinterpret_cast<float*>(smem);             // [64 rows][64]
    float2* sML = reinterpret_cast<float2*>(smem + 16384);  // [64 rows]
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int rg = QS ? (hr == 0 ? 8 * w + g : 64) : r0 + 8 * hr;
#pragma unroll
      for (int j = 0; j < 8; j++)
        *reinterpret_cast<float2*>(sO + rg * 64 + 8 * j + 2 * t4) = make_float2(O[4 * j + 2 * hr], O[4 * j + 2 * hr + 1]);
      if (t4 == 0) sML[rg] = make_float2(m_r[hr], l_r[hr]);
    }
    const uint32_t tok = cluster_sync_tok();
#pragma unroll
    for (int i = 0; i < RPW; i++) {
      const int r = min(rank * RPC + warp + 4 * i, 63);
      const uint32_t aml = smem_u32(sML + r) + tok, ao = smem_u32(sO + r * 64 + 2 * lane) + tok;
#pragma unroll
      for (int c = 0; c < CL; c++) {
        mla[i][c] = ld_cluster_nv(mapa_nv(aml, c));
        ova[i][c] = ld_cluster_nv(mapa_nv(ao, c));
      }
    }
  }
#pragma unroll
  for (int i = 0; i < RPW; i++) {
    const int rr = warp + 4 * i;
    const int r = rank * RPC + rr;
    if (rr >= RPC || r >= R) continue;
    const float2* ml = mla[i];
    const float2* ov = ova[i];
    float ms = -INFINITY;
#pragma unroll
    for (int c = 0; c < CL; c++) ms = fmaxf(ms, ml[c].x);
    const float bs = ms == -INFINITY ? 0.f : ms;
    float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int c = 0; c < CL; c++) {
      const float f = ex2(ml[c].x - bs);
      l += ml[c].y * f;
      a0 += ov[c].x * f;
      a1 += ov[c].y * f;
    }
    const float inv = __fdividef(vsc, l);
    a0 *= inv;
    a1 *= inv;
    const float rr2 = rsqrtf(warp_sum(a0 * a0 + a1 * a1) / 64.f + 1e-5f);
    const int64_t t = b * L + ((qrb + r) >> 3);
    const int qh = kh * 8 + (r & 7);
    __nv_bfloat162 g2 = *reinterpret_cast<__nv_bfloat162*>(&gate[i]);
    const float y0 = __fdividef(a0 * rr2, 1.f + __expf(-__bfloat162float(g2.x)));
    const float y1 = __fdividef(a1 * rr2, 1.f + __expf(-__bfloat162float(g2.y)));
    *reinterpret_cast<__nv_bfloat162*>(out + (t * Hq + qh) * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
  }
  if constexpr (!PUSH) cluster_sync();  // the other ranks may still be reading this one's partials
}

// stages, FP8 queries, f16 V (double-buffered), cos/sin, new-row patch
// (+ when pushing, the merge buffer: [CL ranks][RPC rows][64] partials and their m, l)
template <int CL, int STAGES, bool PUSH, int VB = 2, int NW = 1>
static constexpr size_t sl1_smem() {
  return NW > 1 ? 1024 + ((STAGES * 8192 + 4096 + (VB == 2 ? 16384 : 10240) + 5120 + CL * ((64 + CL - 1) / CL) * 264 + 1023) & ~1023) +
                      (NW - 1) * (STAGES + VB) * 8192
                : 1024 + STAGES * 8192 + 4096 + (VB == 2 ? 16384 : 10240) + 2048 + 3072 +
         (PUSH ? CL * ((64 + CL - 1) / CL) * (256 + 8) : 0);
}

template <int CL, int STAGES, bool PUSH, int VB = 2, int LT = 0, bool WS = false, bool WS2 = false, bool QS = false, int NW = 1, bool FXB = false>
static int sl1_clusters() {
  static int ncl = -1;
  if (ncl < 0) {
    auto kern = attn_sl1_kernel<CL, STAGES, PUSH, VB, LT, WS, WS2, QS, false, NW, FXB>;
    const size_t smem = sl1_smem<CL, STAGES, PUSH, VB, NW>();
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(CL * 64);
    c.blockDim = dim3(NW > 1 ? 128 * NW : WS2 ? 256 : 128);
    c.dynamicSmemBytes = smem;
    cudaLaunchAttribute a[1];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = CL;
    a[0].val.clusterDim.y = 1;
    a[0].val.clusterDim.z = 1;
    c.attrs = a;
    c.numAttrs = 1;
    ncl = 0;
    cudaOccupancyMaxActiveClusters(&ncl, kern, &c);
  }
  return ncl;
}

template <int CL, int STAGES, bool PUSH, int VB = 2, int LT = 0, bool WS = false, bool WS2 = false, bool QS = false, int NW = 1, bool FXB = false>
static void run_sl1(int B, int Hkv, cudaStream_t stream, const __nv_bfloat16* qkv, const int64_t* pos,
                    const int64_t* loc, uint8_t* kc, uint8_t* vc, const int* pt, const int* csl, const float* ks,
                    const float* vs, __nv_bfloat16* out, int L, int Hq, int ps, int maxp, int window,
                    float theta, float sl2) {
  auto k1 = attn_sl1_kernel<CL, STAGES, PUSH, VB, LT, WS, WS2, QS, VB == 1 || CL == 5 || (NW > 1 && NWPS1), NW, FXB>;  // PS1 measured slower on the VB2 instances
  auto kn = attn_sl1_kernel<CL, STAGES, PUSH, VB, LT, WS, WS2, QS, false, NW, FXB>;
  auto kern = ps == 1 && Hq == 16 && Hkv == 2 ? k1 : kn;
  const size_t smem = sl1_smem<CL, STAGES, PUSH, VB, NW>();
  static bool init = false;
  if (!init) {
    for (auto k : {k1, kn}) {
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      if (CL > 8) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * CL, QS ? 2 * Hkv : Hkv);
  cfg.blockDim = dim3(NW > 1 ? 128 * NW : WS2 ? 256 : 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, qkv, pos, loc, kc, vc, pt, csl, ks, vs, out, L, Hq, Hkv, ps, maxp, window, theta, sl2, g_rt);
}

// ---------------------------------------------------------------------------------------------
// 2e. sliding-window decode steps (q_len 1): attn_sl1_kernel's design with both KV heads of a pair in each
// CTA, so every gather instruction covers whole 128-byte K/V rows (one-head CTAs fetch 64-byte halves,
// which measured ~1.4x slower as a pure gather). The 16 query rows (8 per KV head) sit in rows 0-15 of
// the 64-row wgmma tile: QK^T runs once per head (rows 0-7 keep head 0's scores, rows 8-15 head 1's)
// and PV twice, with the other head's half of P zeroed, so each row only ever sees its own head.
// WG > 1 (d16s): WG consumer warpgroups per CTA, each with its own stage and tiles wgi, wgi + WG, ..., so
// a CTA's tiles are computed in parallel; the warpgroups' FP32 partials combine in shared memory before the
// cluster merge, which warpgroup 0 runs
template <int CL, int STAGES, bool PS1 = false, bool ER = false, int WG = 1>
__global__ void __launch_bounds__(128 * WG, 1) attn_sd2_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int Hq, int Hkv, int ps, int maxp,
    int window, float theta, float scale_log2_base, __grid_constant__ const RopeTab rt) {
  if constexpr (PS1) ps = 1;
  constexpr int STAGE_BYTES = 16384;  // K [2 heads][64 keys][64 B], then V the same
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t qs = sbase + STAGES * STAGE_BYTES;  // [64 rows][64 B] FP8 queries (rows 16-63 zero)
  const uint32_t v16base = qs + 4096;                // [2 heads][64 keys][128 B] f16 V; first the raw rows
  float2* s_csn = reinterpret_cast<float2*>(smem + STAGES * STAGE_BYTES + 4096 + 16384);  // [32]
  // the new rows as one 8-key K tile per head (FP8, 64 B swizzle) and one 16-key f16 V tile per head
  const uint32_t mk = smem_u32(s_csn) + 1024, mv = mk + 1024;
  __shared__ __align__(8) uint64_t full_bar[STAGES], empty_bar[STAGES];
  // KVS (d16s): K and V of a stage land on their own barriers, so QK and the softmax run while V lands
  constexpr bool KVS = ER && SD2KVS && SWAP2 && SD2VRS;
  __shared__ __align__(8) uint64_t vfull_bar[KVS ? STAGES : 1];
#if SAM2
  __shared__ __align__(8) uint64_t merge_bar;  // the partials of this rank's rows, as st.async bytes
#endif

  static_assert(WG == 1 || (STAGES == WG && ER), "one stage per consumer warpgroup");
  const int wgi = WG > 1 ? (int)(threadIdx.x >> 7) : 0;
  const bool wg0 = WG == 1 || wgi == 0;
  const int tid = WG > 1 ? (int)(threadIdx.x & 127) : (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = cluster_rank();
#if SAM2
  if (threadIdx.x == 0) {
    mbar_init(&merge_bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");  // waited for before the push
#endif
  const int b = blockIdx.x / CL, hp = blockIdx.y;
  constexpr int R = 16;
  const int W = (2 * Hq + 2 * Hkv) * 64;
  const int cs = cache_seqlens[b];
  const float ksc = k_scale[0], vsc = v_scale[0];
  const float pos0 = theta > 0.f && warp == 0 ? (float)positions[b] : 0.f;
  const int64_t loc = cache_loc[b];
  constexpr int RPC = (R + CL - 1) / CL, RPW = (RPC + 3) / 4;
  uint32_t gate[RPW];
#pragma unroll
  for (int i = 0; i < RPW; i++) {
    const int rr = warp + 4 * i, r = rank * RPC + rr;
    gate[i] = 0;
    if (wg0 && rr < RPC && r < R)
      gate[i] = __ldg(reinterpret_cast<const unsigned int*>(qkv + (int64_t)b * W + (Hq + 2 * Hkv) * 64 +
                                                          (hp * 16 + r) * 64 + 2 * lane));
  }
  // raw q rows of the pair's 16 query heads (16 x 128 B)
  if (wg0) cp_async16(v16base + 16 * tid, qkv + (int64_t)b * W + hp * 1024 + tid * 8, 16);
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(&full_bar[s], 128);
      mbar_init(&empty_bar[s], 128);
      if constexpr (KVS) mbar_init(&vfull_bar[s], 128);
    }
  }
  const int p0 = cs - 1;
  const int st = max(0, p0 - window + 1);
  const int ntile = (p0 - st + 63) >> 6;
  const int i0 = rank * ntile / CL, i1 = (rank + 1) * ntile / CL;
  const int n = i1 - i0;
  const int kbase = p0 - 64 * i1;
  const bool writer = rank == 0;

  // gather: 8 threads per 128-byte row (chunks 0-3 head 0, 4-7 head 1), rows rb + 16 i
  const int chunk = tid & 7, rb = tid >> 3;
  const int rowstride = Hkv * 64;
  const uint8_t* kc_col = k_cache + hp * 128 + chunk * 16;
  const uint8_t* vc_col = v_cache + hp * 128 + chunk * 16;
  const int* ptr = page_table + (int64_t)b * maxp;
  const uint32_t dsto = sbase + (chunk >> 2) * 4096 + swz64(rb, chunk & 3);  // + 1024 i
  auto pt_load = [&](int k, int* e) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int kp = max(kbase + 64 * k + rb + 16 * i, st);
      e[i] = ps == 1 ? __ldg(ptr + kp) : __ldg(ptr + kp / ps) * ps + kp % ps;
    }
  };
  auto issue_kv = [&](int k, const int* e) {
    const uint32_t so = (k % STAGES) * STAGE_BYTES;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const size_t o = (size_t)e[i] * (uint32_t)rowstride;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsto + so + 1024 * i), "l"(kc_col + o) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsto + so + 1024 * i + 8192), "l"(vc_col + o) : "memory");
    }
    mbar_cp_arrive(&full_bar[k % STAGES]);
  };
  auto issue_k = [&](int k, const int* e) {
    const uint32_t so = (k % STAGES) * STAGE_BYTES;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const size_t o = (size_t)e[i] * (uint32_t)rowstride;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsto + so + 1024 * i), "l"(kc_col + o) : "memory");
    }
    mbar_cp_arrive(&full_bar[k % STAGES]);
  };
  auto issue_v = [&](int k, const int* e) {
    const uint32_t so = (k % STAGES) * STAGE_BYTES;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const size_t o = (size_t)e[i] * (uint32_t)rowstride;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsto + so + 1024 * i + 8192), "l"(vc_col + o) : "memory");
    }
    mbar_cp_arrive(&vfull_bar[KVS ? k % STAGES : 0]);
  };
  int pe[4] = {0, 0, 0, 0};  // page-table entries of the next refill, tile STAGES on
  {
    int e[STAGES][4];
    if constexpr (WG > 1) {
      if (wgi < n) pt_load(wgi, e[0]);
      if (wgi + WG < n) pt_load(wgi + WG, pe);
    } else {
#pragma unroll
      for (int s = 0; s < STAGES; s++)
        if (s < n) pt_load(s, e[s]);
      if (STAGES < n) pt_load(STAGES, pe);
    }
    if (wg0 && writer && tid < 32) {
      const int h = tid >> 4, c = tid & 15;
      cp_async16(v16base + 8192 + 16 * tid,
                 qkv + (int64_t)b * W + (c < 8 ? (Hq + 2 * hp + h) * 64 + c * 8 : (Hq + Hkv + 2 * hp + h) * 64 + (c - 8) * 8), 16);
    }
    cp_commit();
    __syncthreads();  // the barriers are initialized
    if constexpr (WG > 1) {
      if (wgi < n) {
        if constexpr (KVS) {
          issue_k(wgi, e[0]);
          issue_v(wgi, e[0]);
        } else
          issue_kv(wgi, e[0]);
      }
    } else if constexpr (KVS) {
#pragma unroll
      for (int s = 0; s < STAGES; s++)
        if (s < n) issue_k(s, e[s]);
#pragma unroll
      for (int s = 0; s < STAGES; s++)
        if (s < n) issue_v(s, e[s]);
    } else {
#pragma unroll
      for (int s = 0; s < STAGES; s++)
        if (s < n) issue_kv(s, e[s]);
    }
  }
  if (wg0 && theta > 0.f && warp == 0) {
    const float inv = rcp_nr(powf(theta, (float)(2 * lane) / 64.0f));
    float sn, cn;
    rope_sc(pos0 * inv, &sn, &cn);
    s_csn[lane] = make_float2(cn, sn);
  }
  if (wg0)
  for (int i = tid; i < 256; i += 128)
    if ((i >> 2) >= R) asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(qs + 16 * i), "r"(0) : "memory");
  if (wg0 && writer)  // keys and values past the new one stay zero
    for (int i = tid; i < 5120 / 16; i += 128)
      asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(mk + 16 * i), "r"(0) : "memory");

  cp_wait<0>();
  __syncthreads();
  if (wg0) {
    // queries -> FP8: row tid / 8, 8 dims per thread
    const int sub = tid & 7, row = tid >> 3;
    uint32_t x[4];
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(v16base + row * 128 + 16 * sub));
    float y[8], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[i]);
      y[2 * i] = __bfloat162float(x2.x);
      y[2 * i + 1] = __bfloat162float(x2.y);
      ss += y[2 * i] * y[2 * i] + y[2 * i + 1] * y[2 * i + 1];
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float r = rsqrtf(ss / 64.f + 1e-5f);
    uint32_t pk[2];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float a = y[2 * i] * r, c = y[2 * i + 1] * r;
      if (theta > 0.f) {
        const float2 csn = s_csn[4 * sub + i];
        const float a2 = a * csn.x - c * csn.y;
        c = a * csn.y + c * csn.x;
        a = a2;
      }
      const uint32_t p = __nv_cvt_float2_to_fp8x2(make_float2(a, c), __NV_SATFINITE, __NV_E4M3);
      if (i & 1) pk[i >> 1] |= p << 16; else pk[i >> 1] = p;
    }
    asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" :: "r"(qs + swz64(row, sub >> 1) + 8 * (sub & 1)), "r"(pk[0]), "r"(pk[1]) : "memory");
  }
  if (wg0 && writer && warp < 2) {
    // the new key and value of KV head 2 hp + warp: into the cache and into the head's patch tiles
    const int h = warp;
    uint32_t kb2, vb2;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(kb2) : "r"(v16base + 8192 + h * 256 + 4 * lane));
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(vb2) : "r"(v16base + 8192 + h * 256 + 128 + 4 * lane));
    __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&kb2);
    float2 kx = make_float2(__bfloat162float(x2.x), __bfloat162float(x2.y));
    const float rk = rsqrtf(warp_sum(kx.x * kx.x + kx.y * kx.y) / 64.f + 1e-5f);
    float2 y = make_float2(kx.x * rk, kx.y * rk);
    if (theta > 0.f) {
      const float2 csn = s_csn[lane];
      y = make_float2(y.x * csn.x - y.y * csn.y, y.x * csn.y + y.y * csn.x);
    }
    const int64_t off = (loc * Hkv + 2 * hp + h) * 64 + 2 * lane;
    const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * __fdividef(1.f, ksc), y.y * __fdividef(1.f, ksc)), __NV_SATFINITE, __NV_E4M3);
    __nv_bfloat162 v2 = *reinterpret_cast<__nv_bfloat162*>(&vb2);
    const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(
        make_float2(__bfloat162float(v2.x) * __fdividef(1.f, vsc), __bfloat162float(v2.y) * __fdividef(1.f, vsc)), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
    *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pv;
    asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(mk + 512 * h + swz64(0, lane >> 3) + ((2 * lane) & 15)), "h"((unsigned short)pk) : "memory");
    uint32_t vh;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(vh) : "h"((unsigned short)pv));
#if SWAP2 && SD2VRS
    {
      const uint32_t m0 = mv + 2048 * h + 2 * (16 * (lane >> 3) + (lane & 7));
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(m0), "h"((unsigned short)(vh & 0xffffu)) : "memory");
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(m0 + 16), "h"((unsigned short)(vh >> 16)) : "memory");
    }
#else
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(mv + 2048 * h + ((lane >> 2) << 4) + ((4 * lane) & 15)), "r"(vh) : "memory");
#endif
  }
  fence_async();
  __syncthreads();

  // ---- attention over this CTA's tiles
  const int w = warp;
  const int g = lane >> 2, t4 = lane & 3;
  const int wlo = max(st, p0 + 1 - window);
  float S[32], Sb[32], O[32];
  float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 32; i++) O[i] = 0.f;
  reg_fence(O);
  const float sl2 = scale_log2_base * ksc;
  const uint64_t dq0 = gdesc64(qs), dq1 = gdesc64(qs + 32);
  const uint64_t dk0 = gdesc64(sbase);
  const uint64_t dv0 = gdesc(v16base);
#if SWAP2
  // keys on M and each head's 8 queries on N (m64n8 wgmmas): a thread holds 4 scores per head instead of
  // 32 (mostly padding rows); P^T of each head goes through shared memory (query rows 16-63 of qs are
  // unused), O^T of each head (64 dims x 8 queries) accumulates in 4 registers
  constexpr bool swp = true;
  float so[2][4], sm[2][2], sls[2][2];
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int i = 0; i < 4; i++) {
      so[h][i] = 0.f;
      if (i < 2) {
        sm[h][i] = -INFINITY;
        sls[h][i] = 0.f;
      }
    }
  // WG > 1: each warpgroup's P^T and row-max area past the merge area, then the partials exchange
  constexpr uint32_t EXO = (STAGES * STAGE_BYTES + 4096 + 16384 + 1024 + 5120 + CL * RPC * 264 + 1023) & ~1023u;
  float* sred = reinterpret_cast<float*>(WG > 1 ? smem + EXO + 3072 * wgi + 2048 : smem + STAGES * STAGE_BYTES + 3072);  // [4 warps][16 columns]
  // named barriers: 1 (P^T stored), 4 (row maxima), and __syncthreads_or; per warpgroup 4.. when WG > 1
  const int BP = WG > 1 ? 4 + 3 * wgi : 1, BM = WG > 1 ? 5 + 3 * wgi : 4, BO = 6 + 3 * wgi;
  {
    const uint32_t pT = WG > 1 ? sbase + EXO + 3072 * wgi : qs + 1024;  // [2 heads][8 queries][64 keys] f16, 128 B swizzle
    const uint64_t dpT = gdesc(pT);
    float s[2][4];
    auto soft = [&](float (&p)[2][4]) {
      bool bad = false;
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float m = sm[h][i & 1];
          p[h][i] = ex2(fmaf(s[h][i], sl2, -(m == -INFINITY ? 0.f : m)));
          bad = bad || m == -INFINITY || !(p[h][i] <= (SD2VRS ? 384.f : LZT_SW));
        }
      bool anybad;
      if constexpr (WG > 1) {
        uint32_t r;
        asm volatile("{\n .reg .pred p, q;\n setp.ne.u32 p, %1, 0;\n bar.red.or.pred q, %2, 128, p;\n selp.u32 %0, 1, 0, q;\n}\n"
                     : "=r"(r) : "r"((uint32_t)bad), "r"(BO) : "memory");
        anybad = r != 0;
      } else
        anybad = __syncthreads_or(bad);
      if (anybad) {
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int c = 0; c < 2; c++) {
            float mx = fmaxf(s[h][c], s[h][2 + c]);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            if (g == 0) sred[w * 16 + 8 * h + 2 * t4 + c] = mx;
          }
        bar_named(BM, 128);
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int c = 0; c < 2; c++) {
            const int q = 8 * h + 2 * t4 + c;
            const float mx = fmaxf(fmaxf(sred[q], sred[16 + q]), fmaxf(sred[32 + q], sred[48 + q]));
            const float mnew = fmaxf(sm[h][c], mx * sl2 + (SD2VRS ? 0.f : LZH_SL));
            const float corr = ex2(sm[h][c] - (mnew == -INFINITY ? 0.f : mnew));
            sm[h][c] = mnew;
            sls[h][c] *= corr;
            so[h][c] *= corr;
            so[h][2 + c] *= corr;
          }
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float m = sm[h][i & 1];
            p[h][i] = ex2(fmaf(s[h][i], sl2, -(m == -INFINITY ? 0.f : m)));
          }
      }
    };
    auto soft_pv = [&](int roff, int nkk, uint64_t dva0, uint64_t dva1) {
      float p[2][4];
      soft(p);
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint16_t ph[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const __half hv = __float2half_rn(p[h][i]);
          ph[i] = *reinterpret_cast<const uint16_t*>(&hv);
        }
        sls[h][0] += p[h][0] + p[h][2];
        sls[h][1] += p[h][1] + p[h][3];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int j = 16 * w + g + 8 * (i >> 1) - roff, q = 2 * t4 + (i & 1);
          if (j >= 0 && j < 16 * nkk)
            asm volatile("st.shared.u16 [%0], %1;\n"
                         :: "r"(pT + 1024 * h + q * 128 + ((((j >> 3) ^ q) & 7) << 4) + 2 * (j & 7)), "h"(ph[i]) : "memory");
        }
      }
      fence_async();
      bar_named(BP, 128);
      reg_fence4(so[0]);
      reg_fence4(so[1]);
      wg_fence();
      for (int kk = 0; kk < nkk; kk++) {
        wgmma_pvs(so[0], dva0 + kk * 128, dpT + 2 * kk);
        wgmma_pvs(so[1], dva1 + kk * 128, dpT + 64 + 2 * kk);
      }
      wg_commit();
    };
#if SD2VRS
    // E4M3 P^T [8 queries][64 keys] per head (128 B rows, 128B swizzle), its k32 order: bytes 4j.. of each 16 are
    // keys 2j, 2j + 1, 2j + 8, 2j + 9 (the ldmatrix.trans V^T fragments' order); a lane pair (g, g ^ 1) writes one word
    auto soft_pv8 = [&](const uint32_t (&va)[2][2][4]) {
      float p[2][4];
      soft(p);
      const bool odd = g & 1;
      const int q = 2 * t4 + (int)odd;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        sls[h][0] += p[h][0] + p[h][2];
        sls[h][1] += p[h][1] + p[h][3];
        uint16_t b0, b1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(b0) : "f"(p[h][2]), "f"(p[h][0]));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(b1) : "f"(p[h][3]), "f"(p[h][1]));
        const uint32_t recv = __shfl_xor_sync(0xffffffffu, odd ? (uint32_t)b0 : (uint32_t)b1, 4);
        const uint32_t word = odd ? prmt2(recv, (uint32_t)b1, 0x5140u) : prmt2((uint32_t)b0, recv, 0x5140u);
        asm volatile("st.shared.b32 [%0], %1;\n"
                     :: "r"(pT + 1024 * h + q * 128 + ((w ^ q) << 4) + 4 * (g >> 1)), "r"(word) : "memory");
      }
      fence_async();
      bar_named(BP, 128);
      reg_fence4(so[0]);
      reg_fence4(so[1]);
      wg_fence();
      wgmma_pv8r(so[0], va[0][0], dpT);
      wgmma_pv8r(so[0], va[0][1], dpT + 2);
      wgmma_pv8r(so[1], va[1][0], dpT + 64);
      wgmma_pv8r(so[1], va[1][1], dpT + 66);
      wg_commit();
    };
    // lane l reads key 32 ks + l of head h, dims 16 w.. (chunk w of the 64-B swizzled row)
    const uint32_t vofs = lane * 64 + ((w ^ ((lane >> 1) & 3)) << 4);
    auto load_vt = [&](uint32_t vb, uint32_t (&va)[2][2][4]) {
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
          uint32_t x0, y0, x1, y1;
          ldsm_x4_t(vb + 4096 * h + 2048 * ks + vofs, x0, y0, x1, y1);
          va[h][ks][0] = prmt2(x0, y0, 0x6420u);
          va[h][ks][1] = prmt2(x0, y0, 0x7531u);
          va[h][ks][2] = prmt2(x1, y1, 0x6420u);
          va[h][ks][3] = prmt2(x1, y1, 0x7531u);
        }
    };
    // KVS: the softmax first, then V^T once the stage's V has landed
    auto soft_pv8v = [&](int k, uint32_t vb) {
      float p[2][4];
      soft(p);
      mbar_wait(&vfull_bar[KVS ? k % STAGES : 0], (k / STAGES) & 1);
      uint32_t va[2][2][4];
      load_vt(vb, va);
      const bool odd = g & 1;
      const int q = 2 * t4 + (int)odd;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        sls[h][0] += p[h][0] + p[h][2];
        sls[h][1] += p[h][1] + p[h][3];
        uint16_t b0, b1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(b0) : "f"(p[h][2]), "f"(p[h][0]));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(b1) : "f"(p[h][3]), "f"(p[h][1]));
        const uint32_t recv = __shfl_xor_sync(0xffffffffu, odd ? (uint32_t)b0 : (uint32_t)b1, 4);
        const uint32_t word = odd ? prmt2(recv, (uint32_t)b1, 0x5140u) : prmt2((uint32_t)b0, recv, 0x5140u);
        asm volatile("st.shared.b32 [%0], %1;\n"
                     :: "r"(pT + 1024 * h + q * 128 + ((w ^ q) << 4) + 4 * (g >> 1)), "r"(word) : "memory");
      }
      fence_async();
      bar_named(BP, 128);
      reg_fence4(so[0]);
      reg_fence4(so[1]);
      wg_fence();
      wgmma_pv8r(so[0], va[0][0], dpT);
      wgmma_pv8r(so[0], va[0][1], dpT + 2);
      wgmma_pv8r(so[1], va[1][0], dpT + 64);
      wgmma_pv8r(so[1], va[1][1], dpT + 66);
      wg_commit();
    };
#endif
    if (wg0 && writer) {
      // the new key p0 of head h: row 48 of a 64-row A tile ending with the head's 8-row tile at mk + 512 h
      // (rows 0-47 and 49-63 are other shared memory, masked); its value is key 0 of the f16 tile mv + 2048 h
      const uint64_t dmk = gdesc64(mk - 3072);
      wg_fence();
      wgmma_qk8(s[0], dmk, dq0, 0);
      wgmma_qk8(s[0], dmk + 2, dq1, 1);
      wgmma_qk8(s[1], dmk + 32, dq0 + 32, 0);
      wgmma_qk8(s[1], dmk + 34, dq1 + 32, 1);
      wg_commit();
      wg_wait<0>();
      reg_fence4(s[0]);
      reg_fence4(s[1]);
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int i = 0; i < 4; i++)
          if (16 * w + g + 8 * (i >> 1) != 48) s[h][i] = -INFINITY;
      soft_pv(48, 1, gdesc(mv), gdesc(mv + 2048));
    }
    for (int k = WG > 1 ? wgi : 0; k < n; k += WG) {
      mbar_wait(&full_bar[k % STAGES], (k / STAGES) & 1);
      const int kfirst = kbase + 64 * k;
      const uint32_t kb = sbase + (k % STAGES) * STAGE_BYTES;
      const uint32_t vb = kb + 8192;
      const uint64_t dk = dk0 + (uint32_t)((k % STAGES) * (STAGE_BYTES >> 4));
      fence_async();
      reg_fence4(s[0]);
      reg_fence4(s[1]);
      wg_fence();
      wgmma_qk8(s[0], dk, dq0, 0);
      wgmma_qk8(s[0], dk + 2, dq1, 1);
      wgmma_qk8(s[1], dk + 256, dq0 + 32, 0);
      wgmma_qk8(s[1], dk + 258, dq1 + 32, 1);
      wg_commit();
      if (!(ER && SD2VRS) && k >= 1 && k + STAGES - 1 < n) {
        mbar_wait(&empty_bar[(k - 1) % STAGES], ((k - 1) / STAGES) & 1);
        issue_kv(k + STAGES - 1, pe);
        if (k + STAGES < n) pt_load(k + STAGES, pe);
      }
#if SD2VRS
      uint32_t va[2][2][4];
      if constexpr (!KVS) load_vt(vb, va);
#else
      // one V buffer: every warp's part of the previous PV must be done
      if (k > 0) {
        wg_wait<1>();
        bar_named(2, 128);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int row = tid & 63, h = i >> 1, cc = (tid >> 6) + 2 * (i & 1);
        uint32_t x0, x1, x2, x3;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vb + 4096 * h + swz64(row, cc)));
        uint32_t y[8];
        e4m3x4_to_f16x4(x0, y[0], y[1]);
        e4m3x4_to_f16x4(x1, y[2], y[3]);
        e4m3x4_to_f16x4(x2, y[4], y[5]);
        e4m3x4_to_f16x4(x3, y[6], y[7]);
        const uint32_t d0 = v16base + 8192 * h + row * 128 + (((2 * cc) ^ (row & 7)) << 4);
        const uint32_t d1 = v16base + 8192 * h + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
      }
#endif
      wg_wait<0>();
      reg_fence4(s[0]);
      reg_fence4(s[1]);
      reg_fence4(so[0]);
      reg_fence4(so[1]);
      mbar_arrive(&empty_bar[k % STAGES]);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int kp = kfirst + 16 * w + g + 8 * (i >> 1);
        if (!(kp >= st && kp <= p0 && kp > p0 - window)) {
          s[0][i] = -INFINITY;
          s[1][i] = -INFINITY;
        }
      }
#if SD2VRS
      if constexpr (KVS) soft_pv8v(k, vb);
      else soft_pv8(va);
      // early refill (small grids): every thread has waited for QK, holds V^T in registers and passed
      // soft_pv8's named barrier, so this stage is free an iteration before the refill above would take it
      if (ER && k + STAGES < n) {
        if constexpr (KVS) {
          issue_k(k + STAGES, pe);
          issue_v(k + STAGES, pe);
        } else
          issue_kv(k + STAGES, pe);
        if (k + STAGES + (WG > 1 ? WG : 1) < n) pt_load(k + STAGES + (WG > 1 ? WG : 1), pe);
      }
#else
      soft_pv(0, 4, dv0, dv0 + 512);
#endif
    }
    wg_wait<0>();
    reg_fence4(so[0]);
    reg_fence4(so[1]);
    if constexpr (WG > 1) {
      // warpgroups 1.. hand their FP32 (m, l, O) partials to warpgroup 0, thread for thread
      float* xch = reinterpret_cast<float*>(smem + EXO + 3072 * WG);  // [WG - 1][16][128]
      if (wgi > 0) {
        float* x = xch + (wgi - 1) * 2048 + tid;
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int c = 0; c < 2; c++) {
            x[(8 * h + c) * 128] = sm[h][c];
            x[(8 * h + 2 + c) * 128] = sls[h][c];
            x[(8 * h + 4 + c) * 128] = so[h][c];
            x[(8 * h + 6 + c) * 128] = so[h][2 + c];
          }
      }
      __syncthreads();
      if (wgi > 0) return;
#pragma unroll
      for (int j = 0; j < WG - 1; j++) {
        const float* x = xch + j * 2048 + tid;
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int c = 0; c < 2; c++) {
            const float mj = x[(8 * h + c) * 128];
            const float mn = fmaxf(sm[h][c], mj), bs = mn == -INFINITY ? 0.f : mn;
            const float f0 = ex2(sm[h][c] - bs), f1 = ex2(mj - bs);
            sm[h][c] = mn;
            sls[h][c] = sls[h][c] * f0 + x[(8 * h + 2 + c) * 128] * f1;
            so[h][c] = so[h][c] * f0 + x[(8 * h + 4 + c) * 128] * f1;
            so[h][2 + c] = so[h][2 + c] * f0 + x[(8 * h + 6 + c) * 128] * f1;
          }
      }
    }
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int c = 0; c < 2; c++) {
        sls[h][c] += __shfl_xor_sync(0xffffffffu, sls[h][c], 4);
        sls[h][c] += __shfl_xor_sync(0xffffffffu, sls[h][c], 8);
        sls[h][c] += __shfl_xor_sync(0xffffffffu, sls[h][c], 16);
      }
    if constexpr (WG > 1) bar_named(2, 128); else __syncthreads();
    if (g == 0) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        sred[w * 16 + 8 * h + 2 * t4] = sls[h][0];
        sred[w * 16 + 8 * h + 2 * t4 + 1] = sls[h][1];
      }
    }
    if constexpr (WG > 1) bar_named(2, 128); else __syncthreads();
  }
  if (false)
#else
  constexpr bool swp = false;
#endif
  {
  if (writer) {
    // the new key p0 (visible to the token), while the first tiles' gathers are in flight
    float s4[4] = {0.f, 0.f, 0.f, 0.f}, s4b[4] = {0.f, 0.f, 0.f, 0.f};
    const uint64_t dmk = gdesc64(mk), dmkb = gdesc64(mk + 512);
    wg_fence();
    wgmma_qk8(s4, dq0, dmk, 0);
    wgmma_qk8(s4, dq1, dmk + 2, 1);
    wgmma_qk8(s4b, dq0, dmkb, 0);
    wgmma_qk8(s4b, dq1, dmkb + 2, 1);
    wg_commit();
    wg_wait<0>();
    s4[2] = s4b[2];
    s4[3] = s4b[3];
#pragma unroll
    for (int i = 0; i < 4; i++) asm volatile("" : "+f"(s4[i]) :: "memory");
    uint32_t pm[2];
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
#pragma unroll
      for (int e = 0; e < 2; e++)
        if (2 * t4 + e > 0) s4[2 * hr + e] = -INFINITY;
      float mx = fmaxf(s4[2 * hr], s4[2 * hr + 1]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      m_r[hr] = mx * sl2;
      const float e0 = ex2(fmaf(s4[2 * hr], sl2, -m_r[hr])), e1 = ex2(fmaf(s4[2 * hr + 1], sl2, -m_r[hr]));
      pm[hr] = pack_f16_rn(e0, e1);
      l_r[hr] = e0 + e1;
    }
    const uint32_t pa0[4] = {pm[0], 0u, 0u, 0u}, pa1[4] = {0u, pm[1], 0u, 0u};
    reg_fence(O);
    wg_fence();
    wgmma_pv(O, pa0, gdesc(mv));
    wgmma_pv(O, pa1, gdesc(mv + 2048));
    wg_commit();
  }

  for (int k = 0; k < n; k++) {
    mbar_wait(&full_bar[k % STAGES], (k / STAGES) & 1);
    const int kfirst = kbase + 64 * k;
    const bool need_mask = kfirst + 63 > p0 || kfirst < wlo;
    const uint32_t kb = sbase + (k % STAGES) * STAGE_BYTES;
    const uint32_t vb = kb + 8192;
    const uint64_t dk = dk0 + (uint32_t)((k % STAGES) * (STAGE_BYTES >> 4));
    fence_async();

    reg_fence(S);
    reg_fence(Sb);
    wg_fence();
    wgmma_qk(S, dq0, dk, 0);
    wgmma_qk(S, dq1, dk + 2, 1);
    wgmma_qk(Sb, dq0, dk + 256, 0);
    wgmma_qk(Sb, dq1, dk + 258, 1);
    wg_commit();
    if (k >= 1 && k + STAGES - 1 < n) {
      mbar_wait(&empty_bar[(k - 1) % STAGES], ((k - 1) / STAGES) & 1);
      issue_kv(k + STAGES - 1, pe);
      if (k + STAGES < n) pt_load(k + STAGES, pe);
    }
    // one V buffer: every warp's part of the previous PV must be done
    if (k > 0) {
      wg_wait<1>();
      bar_named(2, 128);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int row = tid & 63, h = i >> 1, cc = (tid >> 6) + 2 * (i & 1);
      uint32_t x0, x1, x2, x3;
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vb + 4096 * h + swz64(row, cc)));
      uint32_t y[8];
      e4m3x4_to_f16x4(x0, y[0], y[1]);
      e4m3x4_to_f16x4(x1, y[2], y[3]);
      e4m3x4_to_f16x4(x2, y[4], y[5]);
      e4m3x4_to_f16x4(x3, y[6], y[7]);
      const uint32_t d0 = v16base + 8192 * h + row * 128 + (((2 * cc) ^ (row & 7)) << 4);
      const uint32_t d1 = v16base + 8192 * h + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4);
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
    }
    wg_wait<0>();
    reg_fence(S);
    reg_fence(Sb);
    reg_fence(O);
    mbar_arrive(&empty_bar[k % STAGES]);
    // rows g (hr 0) belong to KV head 0, rows g + 8 (hr 1) to head 1
#pragma unroll
    for (int j = 0; j < 8; j++) {
      S[4 * j + 2] = Sb[4 * j + 2];
      S[4 * j + 3] = Sb[4 * j + 3];
    }

    if (need_mask) {
#pragma unroll
      for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int kp = kfirst + 8 * j + 2 * t4 + e;
          if (!(kp >= st && kp <= p0 && kp > p0 - window)) {
            S[4 * j + e] = -INFINITY;
            S[4 * j + 2 + e] = -INFINITY;
          }
        }
    }
    uint32_t pa[4][4];
    float rs[2];
    auto exp_tile = [&]() {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const float base = m_r[hr] == -INFINITY ? 0.f : m_r[hr];
        uint32_t p[8];
        float f[8];  // the row sum adds the unrounded FP32 exponentials, as FA3 does
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float e0 = ex2(fmaf(S[4 * j + 2 * hr], sl2, -base)), e1 = ex2(fmaf(S[4 * j + 2 * hr + 1], sl2, -base));
          p[j] = pack_f16_rn(e0, e1);
          f[j] = e0 + e1;
          pa[j >> 1][(j & 1) * 2 + hr] = p[j];
        }
        rs[hr] = fsum8(f);
      }
    };
    bool bad = true;
    if (k > 0) {
      exp_tile();
      bad = !(rs[0] <= LZT_SL) || !(rs[1] <= LZT_SL) || m_r[0] == -INFINITY || m_r[1] == -INFINITY;
    }
    if (__any_sync(0xffffffffu, bad)) {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; j++) a[j] = fmaxf(S[4 * j + 2 * hr], S[4 * j + 2 * hr + 1]);
        a[0] = fmaxf(a[0], a[1]); a[2] = fmaxf(a[2], a[3]); a[4] = fmaxf(a[4], a[5]); a[6] = fmaxf(a[6], a[7]);
        a[0] = fmaxf(a[0], a[2]); a[4] = fmaxf(a[4], a[6]);
        float mx = fmaxf(a[0], a[4]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mnew = fmaxf(m_r[hr], mx * sl2 + LZH_SL);
        const float corr = ex2(m_r[hr] - (mnew == -INFINITY ? 0.f : mnew));
        m_r[hr] = mnew;
        l_r[hr] *= corr;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          O[4 * j + 2 * hr] *= corr;
          O[4 * j + 2 * hr + 1] *= corr;
        }
      }
      exp_tile();
    }
    l_r[0] += rs[0];
    l_r[1] += rs[1];

    fence_async();
    bar_named(1, 128);
    reg_fence(O);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      const uint32_t a0[4] = {pa[kk][0], 0u, pa[kk][2], 0u}, a1[4] = {0u, pa[kk][1], 0u, pa[kk][3]};
      wgmma_pv(O, a0, dv0 + kk * 128);
      wgmma_pv(O, a1, dv0 + 512 + kk * 128);
    }
    wg_commit();
  }
  wg_wait<0>();
  reg_fence(O);

  // ---- partials pushed to their owner ranks, merged after one cluster barrier
#pragma unroll
  for (int hr = 0; hr < 2; hr++) {
    l_r[hr] += __shfl_xor_sync(0xffffffffu, l_r[hr], 1);
    l_r[hr] += __shfl_xor_sync(0xffffffffu, l_r[hr], 2);
  }
  }
  float2 mla[RPW][CL], ova[RPW][CL];
  float* pO = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES + 4096 + 16384 + 1024 + 5120);  // [CL][RPC][64]
  float2* pML = reinterpret_cast<float2*>(pO + CL * RPC * 64);                                     // [CL][RPC]
#if SAM2
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // every rank has started (long ago)
#if SWAP2
  {
#if SD2VRS
    // O^T entries (head h: dims 16 w + 2 g, + 1, query 2 t4 + c) and, from warp 0, each row's (m, l)
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int c = 0; c < 2; c++) {
        const int d = 16 * w + 2 * g, rg = 8 * h + 2 * t4 + c;
        const int owner = rg / RPC, slot = rank * RPC + (rg - owner * RPC);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(mapa_nv(smem_u32(pO + slot * 64 + d), owner)), "f"(so[h][c]), "f"(so[h][2 + c]),
                        "r"(mapa_nv(smem_u32(&merge_bar), owner)) : "memory");
      }
#else
    // O^T entries (head h: dim 16 w + g (+8), query 2 t4 (+1)) and, from warp 0, each row's (m, l)
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int d = 16 * w + g + 8 * (i >> 1), rg = 8 * h + 2 * t4 + (i & 1);
        const int owner = rg / RPC, slot = rank * RPC + (rg - owner * RPC);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n"
                     :: "r"(mapa_nv(smem_u32(pO + slot * 64 + d), owner)), "f"(so[h][i]),
                        "r"(mapa_nv(smem_u32(&merge_bar), owner)) : "memory");
      }
#endif
    if (w == 0) {
      const int rg = lane & 15, src = (rg & 7) >> 1;
      const float m00 = __shfl_sync(0xffffffffu, sm[0][0], src), m01 = __shfl_sync(0xffffffffu, sm[0][1], src);
      const float m10 = __shfl_sync(0xffffffffu, sm[1][0], src), m11 = __shfl_sync(0xffffffffu, sm[1][1], src);
      if (lane < 16) {
        const float l = sred[rg] + sred[16 + rg] + sred[32 + rg] + sred[48 + rg];
        const float m = rg < 8 ? (rg & 1 ? m01 : m00) : (rg & 1 ? m11 : m10);
        const int owner = rg / RPC, slot = rank * RPC + (rg - owner * RPC);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(mapa_nv(smem_u32(pML + slot), owner)), "f"(m), "f"(l),
                        "r"(mapa_nv(smem_u32(&merge_bar), owner)) : "memory");
      }
    }
  }
#endif
  if (w == 0 && !swp) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int rg = g + 8 * hr;
      const int owner = rg / RPC, slot = rank * RPC + (rg - owner * RPC);
      const uint32_t dO = mapa_nv(smem_u32(pO + slot * 64 + 2 * t4), owner);
      const uint32_t mb = mapa_nv(smem_u32(&merge_bar), owner);
#pragma unroll
      for (int j = 0; j < 8; j++)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(dO + 32 * j), "f"(O[4 * j + 2 * hr]), "f"(O[4 * j + 2 * hr + 1]), "r"(mb) : "memory");
      if (t4 == 0)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(mapa_nv(smem_u32(pML + slot), owner)), "f"(m_r[hr]), "f"(l_r[hr]), "r"(mb) : "memory");
    }
  }
  {
    const int nown = max(0, min(RPC, R - rank * RPC));
    if (nown == 0) return;
    if (tid == 0)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                   :: "r"(smem_u32(&merge_bar)), "r"(CL * nown * 264) : "memory");
    mbar_wait(&merge_bar, 0);
  }
#else
  if (w == 0) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int rg = g + 8 * hr;
      const int owner = rg / RPC, slot = rank * RPC + (rg - owner * RPC);
      const uint32_t dO = mapa_nv(smem_u32(pO + slot * 64 + 2 * t4), owner);
#pragma unroll
      for (int j = 0; j < 8; j++)
        asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n"
                     :: "r"(dO + 32 * j), "f"(O[4 * j + 2 * hr]), "f"(O[4 * j + 2 * hr + 1]) : "memory");
      if (t4 == 0)
        asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n"
                     :: "r"(mapa_nv(smem_u32(pML + slot), owner)), "f"(m_r[hr]), "f"(l_r[hr]) : "memory");
    }
  }
  cluster_sync();
#endif
#pragma unroll
  for (int i = 0; i < RPW; i++) {
    const int rr = min(warp + 4 * i, RPC - 1);
#pragma unroll
    for (int c = 0; c < CL; c++) {
      mla[i][c] = pML[c * RPC + rr];
      ova[i][c] = *reinterpret_cast<const float2*>(pO + (c * RPC + rr) * 64 + 2 * lane);
    }
  }
#pragma unroll
  for (int i = 0; i < RPW; i++) {
    const int rr = warp + 4 * i;
    const int r = rank * RPC + rr;
    if (rr >= RPC || r >= R) continue;
    const float2* ml = mla[i];
    const float2* ov = ova[i];
    float ms = -INFINITY;
#pragma unroll
    for (int c = 0; c < CL; c++) ms = fmaxf(ms, ml[c].x);
    const float bs = ms == -INFINITY ? 0.f : ms;
    float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int c = 0; c < CL; c++) {
      const float f = ex2(ml[c].x - bs);
      l += ml[c].y * f;
      a0 += ov[c].x * f;
      a1 += ov[c].y * f;
    }
    const float inv = __fdividef(vsc, l);
    a0 *= inv;
    a1 *= inv;
    const float rr2 = rsqrtf(warp_sum(a0 * a0 + a1 * a1) / 64.f + 1e-5f);
    const int qh = hp * 16 + r;
    __nv_bfloat162 g2 = *reinterpret_cast<__nv_bfloat162*>(&gate[i]);
    const float y0 = __fdividef(a0 * rr2, 1.f + __expf(-__bfloat162float(g2.x)));
    const float y1 = __fdividef(a1 * rr2, 1.f + __expf(-__bfloat162float(g2.y)));
    *reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)b * Hq + qh) * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
  }
}

template <int CL, int STAGES, int WG = 1>
static constexpr size_t sd2_smem() {
  return WG > 1 ? 1024 + ((STAGES * 16384 + 4096 + 16384 + 1024 + 5120 + CL * ((16 + CL - 1) / CL) * (256 + 8) + 1023) & ~1023) +
                      WG * 3072 + (WG - 1) * 8192
                : 1024 + STAGES * 16384 + 4096 + 16384 + 1024 + 5120 + CL * ((16 + CL - 1) / CL) * (256 + 8);
}

template <int CL, int STAGES, int WG = 1>
static int sd2_clusters() {
  static int ncl = -1;
  if (ncl < 0) {
    auto kern = attn_sd2_kernel<CL, STAGES, false, (WG > 1), WG>;
    const size_t smem = sd2_smem<CL, STAGES, WG>();
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(CL * 64);
    c.blockDim = dim3(128 * WG);
    c.dynamicSmemBytes = smem;
    cudaLaunchAttribute a[1];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = CL;
    a[0].val.clusterDim.y = 1;
    a[0].val.clusterDim.z = 1;
    c.attrs = a;
    c.numAttrs = 1;
    ncl = 0;
    cudaOccupancyMaxActiveClusters(&ncl, kern, &c);
  }
  return ncl;
}

template <int CL, int STAGES, bool ER = false, int WG = 1>
static void run_sd2(int B, int Hkv, cudaStream_t stream, const __nv_bfloat16* qkv, const int64_t* pos,
                    const int64_t* loc, uint8_t* kc, uint8_t* vc, const int* pt, const int* csl, const float* ks,
                    const float* vs, __nv_bfloat16* out, int L, int Hq, int ps, int maxp, int window,
                    float theta, float sl2) {
  auto k1 = attn_sd2_kernel<CL, STAGES, true, ER, WG>;
  auto kn = attn_sd2_kernel<CL, STAGES, false, ER, WG>;
  auto kern = ps == 1 ? k1 : kn;
  const size_t smem = sd2_smem<CL, STAGES, WG>();
  static bool init = false;
  if (!init) {
    for (auto k : {k1, kn}) {
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      if (CL > 8) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * CL, Hkv / 2);
  cfg.blockDim = dim3(128 * WG);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, qkv, pos, loc, kc, vc, pt, csl, ks, vs, out, Hq, Hkv, ps, maxp, window, theta, sl2, g_rt);
}

// ---------------------------------------------------------------------------------------------
template <typename K, typename... Args>
static void launch(K kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kernel, args...);
}

// a cluster of CL CTAs along x, dependent launch (the combine's cluster split)
template <int CL, typename K, typename... Args>
static void launch_cl(K kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, kernel, args...);
}

template <int MT, int MTH, int TS, int STAGES>
static void run_attn(int NC, int HP, cudaStream_t stream, const uint8_t* q8, const uint8_t* kc, const uint8_t* vc,
                     const int* pt, const int* csl, const float* ks, float* po, float2* pml, int B, int L, int Hq,
                     int Hkv, int ps, int maxp, int window, float sl2) {
  constexpr int NW = 2 * (MTH / MT) * TS;
  constexpr int NACC = MT * 32 + MT * 4;
  size_t smem = STAGES * 16384 + (TS > 1 ? NW / TS : 0) * NACC * 32 * 4 + 2 * STAGES * 64 * 4;
  auto kern = attn_kernel<MT, MTH, TS, STAGES>;
  launch(kern, dim3(NC, HP), dim3(NW * 32), smem, stream, true, q8, kc, vc, pt, csl, ks, po, pml, B, L, Hq, Hkv, ps,
         maxp, window, NC, sl2);
}

// CTAs of this attention kernel that fit on the GPU at once (one full wave).
template <int MT, int MTH, int TS, int STAGES>
static int attn_wave() {
  static int wave = 0;
  if (!wave) {
    constexpr int NW = 2 * (MTH / MT) * TS;
    constexpr int NACC = MT * 32 + MT * 4;
    size_t smem = STAGES * 16384 + (TS > 1 ? NW / TS : 0) * NACC * 32 * 4 + 2 * STAGES * 64 * 4;
    auto kern = attn_kernel<MT, MTH, TS, STAGES>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, NW * 32, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    wave = max(1, occ) * sms;
  }
  return wave;
}

template <int TS, int STAGES>
static size_t dec_smem() { return STAGES * 16384 + 2 * (TS - 1) * 20 * 32 * 4 + 2 * STAGES * 64 * 4; }

template <int TS, int STAGES>
static int dec_wave() {
  static int wave = 0;
  if (!wave) {
    auto kern = attn_dec_kernel<TS, STAGES, 0>;
    const size_t smem = dec_smem<TS, STAGES>();
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_dec_kernel<TS, STAGES, 0, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 2 * TS * 32, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    wave = max(1, occ) * sms;
  }
  return wave;
}

// sliding decode: one cluster of CLU CTAs per request and KV-head pair, launched with PDL after the prologue
template <int TS, int STAGES, int CLU>
static void run_dec_cl(int B, int HP, cudaStream_t stream, const uint8_t* q8, const uint8_t* kc, const uint8_t* vc,
                       const int* pt, const int* csl, const float* ks, int L, int Hq, int Hkv, int ps, int maxp,
                       int window, float sl2, const __nv_bfloat16* qkv, const float* vs, __nv_bfloat16* out) {
  auto kern = attn_dec_kernel<TS, STAGES, CLU>;
  const size_t smem = dec_smem<TS, STAGES>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (CLU > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * CLU, HP);
  cfg.blockDim = dim3(2 * TS * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CLU;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, kern, q8, kc, vc, pt, csl, ks, (float*)nullptr, (float2*)nullptr, B, L, Hq, Hkv, ps, maxp,
                     window, B * CLU, sl2, qkv, vs, out, (const int64_t*)nullptr, (float*)nullptr);
}

static int num_sms() {
  static int sms = 0;
  if (!sms) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  }
  return sms;
}

// ---------------------------------------------------------------------------------------------
// Full-layer decode step of one request with one KV-head pair, as one kernel (no prologue, no combine).
// One CTA per SM. Each CTA's contiguous share of the context (at most NT 64-key tiles) is issued at once
// with cp.async, one mbarrier per tile. Groups of 2 TS warps take the tiles round robin with attn_dec's
// swap-AB tile math, and the CTA merges its warps' partials into one normalized FP32 partial per query
// head. Then a monotone-epoch grid barrier (the counter only grows, by gridDim.x per launch), and CTA
// r < 16 merges query head r over every CTA's partial and writes RMSNorm x sigmoid(gate).
#ifndef B1C
#define B1C 1
#endif
#ifndef B1NT
#define B1NT 13
#endif
#ifndef B1TS
#define B1TS 1
#endif
#ifndef B1EF
#define B1EF 0
#endif
#ifndef B1PF
#define B1PF 0
#endif
#ifndef B1D
#define B1D 3
#endif
#ifndef B1WARM
#define B1WARM 0
#endif
#ifndef B1G2E
#define B1G2E 1
#endif
__device__ unsigned long long g_b1_epoch = 0;
__device__ unsigned g_b1_flag[160 * 32];  // one per 128-B line
#define B1ZOFF(n) (((n) & 1u) * (160 * 16 * 32))
__device__ __align__(16) unsigned long long g_b1_w[160 * 16 * 64];  // [CTA][query head][column]: FP32 O | launch count
__device__ unsigned long long g_b1_l[160 * 16];       // [CTA][query head]: log2-sum-exp | launch count
#if B1DBG
__device__ unsigned long long g_b1_dbg[160 * 8];
#define STAMP(i) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); g_b1_dbg[c * 8 + (i)] = t_; }
torch::Tensor b1dbg() {
  auto t = torch::empty({160 * 8}, torch::TensorOptions().dtype(torch::kInt64));
  cudaMemcpyFromSymbol(t.data_ptr(), g_b1_dbg, sizeof(unsigned long long) * 160 * 8);
  return t;
}
#else
#define STAMP(i) {}
#endif

#ifndef B1RS
#define B1RS 1
#endif
#ifndef B1FX
#define B1FX 1
#endif
#ifndef B1FR
#define B1FR 1
#endif
// B1RS: the CTA-merge slots ([16 warps][8 heads][68] f32 + (m, l)) live past the tile slots while they fit, so
// each warp stores its partial as it leaves the tile loop (one barrier instead of two)
template <int NT>
static constexpr bool b1_rs() { return B1RS && NT <= 11; }
template <int NT>
static size_t b1_smem() { return (size_t)NT * 16384 + (b1_rs<NT>() ? 128 + 16 * 8 * 68 * 4 + 16 * 8 * 8 : NT * 8); }

// FX: every merge at the fixed reference 2^0 (no max passes), while the logit bound keeps 2^m in f32 range
// (host: REDM's guard, 72.25 scale_log2 <= 90)
template <int NT, int TS, bool PS1, bool FX = false>
__global__ void __launch_bounds__(512, 1) attn_b1_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ cache_loc, uint8_t* k_cache, uint8_t* v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, unsigned* part_o, float2* part_ml, __nv_bfloat16* __restrict__ out, int Hq,
    int Hkv, int ps, int maxp, float scale_log2_base) {
  constexpr int NWG = 2 * TS;   // warps per tile group
  constexpr int NG = 16 / NWG;  // tile groups
  constexpr int MPW = 4 / TS;   // 16-key m-tiles per warp per tile
  constexpr int B1DD = B1D > 0 && B1D < NT ? B1D : NT;  // tiles issued at entry; the rest one per landed tile
  // host (forward_b1_branch): one KV-head pair of 8 query heads each, and ps == 1 for PS1, so the address math folds
  Hq = 16;
  Hkv = 2;
  if constexpr (PS1) ps = 1;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + NT * 16384);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, c = blockIdx.x;
  if (tid == 0) STAMP(0)
#if B1PF
  // While cache_seqlens is in flight: L2 prefetch of the page-table span this CTA would get if the request
  // filled its table. A hint only: the split below uses the real length.
  {
    const long long Wt = (long long)maxp * ps;
    const int e0 = (int)((long long)c * Wt / G) / ps, e1 = (int)(((long long)(c + 1) * Wt / G + ps - 1) / ps);
    const int l0 = e0 >> 5, nl = ((e1 + 31) >> 5) - l0;
    if (tid < nl) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(page_table + 32 * (l0 + tid)));
  }
#endif
  // every CTA's flag holds the number of launches so far (each launch has the same grid and bumps its own)
  __shared__ unsigned s_fl;
  if (tid == 0) s_fl = *reinterpret_cast<volatile unsigned*>(g_b1_flag + 32 * c);
  const int len = cache_seqlens[0];
  // the split in 32-bit math when (c + 1) * len fits (G <= 512 with one CTA per SM): the 64-bit division is a
  // ~100-instruction subroutine on the cache_seqlens -> page table -> cp.async chain
  // (host: need <= 64 * B1NT on G <= 144 CTAs keeps the table's span, and so len, under 2^23)
  const int t0 = (int)((unsigned)c * (unsigned)len / (unsigned)G);
  const int t1 = (int)((unsigned)(c + 1) * (unsigned)len / (unsigned)G);
  const int nt = min(NT, (t1 - t0 + 63) >> 6);
  if (tid == 0 && nt >= 0) STAMP(1)
  if (tid < NT) mbar_init(bars + tid, 512);
  // this thread's 16-byte chunk of key row r of every tile (unrolled into registers: measured 1.3 us faster
  // than a coalesced page-table load through shared memory and a rolled issue loop)
  const int chunk = tid & 7, r = tid >> 3;
  int prow[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) {
    const int kp = t0 + 64 * t + r;
    prow[t] = 0;
    if (t < nt && kp < t1) {
      if (PS1) prow[t] = page_table[kp];
      else prow[t] = page_table[kp / ps] * ps + kp % ps;
    }
  }
  __syncthreads();
  const int rowstride = Hkv * 64;
  const uint32_t sb = smem_u32(smem);
#if B1EF
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
#endif
#pragma unroll
  for (int t = 0; t < NT; t++) {
    if (t < nt) {
      const bool ok = t0 + 64 * t + r < t1;
      const uint32_t dst = sb + t * 16384 + r * 128 + ((chunk ^ (r & 7)) << 4);
      const int64_t off = ok ? (int64_t)prow[t] * rowstride + chunk * 16 : 0;
#if B1EF
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(k_cache + off),
                   "r"(ok ? 16 : 0), "l"(pol) : "memory");
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst + 8192),
                   "l"(v_cache + off), "r"(ok ? 16 : 0), "l"(pol) : "memory");
#else
      if (t < B1DD) {
        cp_async16(dst, k_cache + off, ok ? 16 : 0);
        cp_async16(dst + 8192, v_cache + off, ok ? 16 : 0);
      } else {
        // issued later, once tile t - B1DD has landed: park the source offset in this thread's own 16-byte
        // chunk of the tile's slot (only this thread's copy overwrites it)
        asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" :: "r"(dst), "r"((uint32_t)off), "r"((uint32_t)(off >> 32)) : "memory");
        asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(dst + 8), "r"(ok ? 16u : 0u) : "memory");
      }
#endif
      if (t < B1DD) mbar_cp_arrive(bars + t);
    }
  }
  if (tid == 0) STAMP(2)
  // B1ZE: the words go in buffer (launch count & 1); this CTA zeroes its own words of the other buffer now, off the
  // tail (the previous launch, which wrote and merged them, has completed: no PDL on this cooperative launch)
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" :: "l"(g_b1_w + B1ZOFF(s_fl) + c * 16 * 32 + tid), "l"(0ull) : "memory");

  const int gi = warp / NWG, lw = warp % NWG, ts = lw % TS, hh = lw / TS;
  const int g = lane >> 2, t4 = lane & 3;
  const int W = (2 * Hq + 2 * Hkv) * 64;
  const float scale_log2 = scale_log2_base * k_scale[0];
#if B1G2E
  // the final merge's inputs that no CTA writes (merger CTAs, warp 0): loaded at entry, so the cold loads are
  // not outstanding at the loop-end barrier (the merger CTAs were measured the slowest to reach it)
  __nv_bfloat162 g2 = __floats2bfloat162_rn(0.f, 0.f);
  float vsc = 0.f;
  if (c < 16 && warp == 0) {
    g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv + (Hq + 2 * Hkv) * 64 + c * 64 + 2 * lane);
    vsc = v_scale[0];
  }
#endif
  // queries, the prologue's numerics: rmsnorm in fp32, then e4m3; head hh*8 + g, dims 4 t4 + 16 j (+3)
  uint32_t qw[4];
  {
    const __nv_bfloat16* qr = qkv + (hh * 8 + g) * 64 + 4 * t4;
    float y[16], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint2 u = *reinterpret_cast<const uint2*>(qr + 16 * j);
      const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x), c2 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
      y[4 * j] = __bfloat162float(a.x);
      y[4 * j + 1] = __bfloat162float(a.y);
      y[4 * j + 2] = __bfloat162float(c2.x);
      y[4 * j + 3] = __bfloat162float(c2.y);
#pragma unroll
      for (int e = 0; e < 4; e++) ss += y[4 * j + e] * y[4 * j + e];
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rq = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      uint32_t w4[2];
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const float* yy = y + 4 * (j + jj);
        const uint32_t p01 = __nv_cvt_float2_to_fp8x2(make_float2(yy[0] * rq, yy[1] * rq), __NV_SATFINITE, __NV_E4M3);
        const uint32_t p23 = __nv_cvt_float2_to_fp8x2(make_float2(yy[2] * rq, yy[3] * rq), __NV_SATFINITE, __NV_E4M3);
        w4[jj] = p01 | (p23 << 16);
      }
      qw[j] = w4[0];
      qw[j + 1] = w4[1];
    }
  }
  // the new token (the last key of the last CTA): its FP8 K/V rows, made by the group taking that tile
  const bool fuse_cta = c == G - 1 && nt > 0;
  const bool patch = fuse_cta && gi == (nt - 1) % NG && ts == 0;
  uint32_t nk2 = 0, nv2 = 0;
  if (patch) {
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(qkv + (Hq + hh) * 64 + 2 * lane);
    const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(qkv + (Hq + Hkv + hh) * 64 + 2 * lane);
    const int64_t loc = cache_loc[0];
    const float iks = __fdividef(1.f, k_scale[0]), ivs = __fdividef(1.f, v_scale[0]);
    float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
    const float rk = rsqrtf(warp_sum(x0 * x0 + x1 * x1) / 64.f + 1e-5f) * iks;
    x0 *= rk;
    x1 *= rk;
    const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(
        make_float2(__bfloat162float(v2.x) * ivs, __bfloat162float(v2.y) * ivs), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + (loc * Hkv + hh) * 64 + 2 * lane) = pk;
    *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + (loc * Hkv + hh) * 64 + 2 * lane) = pv;
    nk2 = pk;
    nv2 = pv;
  }

  // Two passes over the same code: a dry one (no stores, no waits) while the first tiles are in flight, so
  // the epilogue's instructions are cached when the real pass reaches them.
#pragma unroll 1
  for (int ph = B1WARM ? 0 : 1; ph < 2; ph++) {
  const bool real = ph == 1;
  float o[4][4];
#pragma unroll
  for (int cc = 0; cc < 4; cc++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[cc][e] = 0.f;
  float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
#pragma unroll 1
  for (int t = B1DD < NT ? 0 : gi; t < (real ? nt : 0); t += B1DD < NT ? 1 : NG) {
    if (B1DD < NT) {
      if (t + B1DD < nt) {
        // every thread: tile t has landed, so its share of tile t + B1DD goes out now
        mbar_wait(bars + t, 0);
        const int tt = t + B1DD;
        const uint32_t dst = sb + tt * 16384 + r * 128 + ((chunk ^ (r & 7)) << 4);
        uint32_t lo, hi, nb;
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(lo), "=r"(hi) : "r"(dst) : "memory");
        asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(nb) : "r"(dst + 8) : "memory");
        const int64_t off = (int64_t)(((uint64_t)hi << 32) | lo);
        cp_async16(dst, k_cache + off, nb);
        cp_async16(dst + 8192, v_cache + off, nb);
        mbar_cp_arrive(bars + tt);
      }
      if (t % NG != gi) continue;
    }
    mbar_wait(bars + t, 0);
    if (tid == 0 && t == 0) STAMP(3)
    const int lbase = t0 + 64 * t;
    const int cnt = min(64, t1 - lbase);
    const uint32_t kb = sb + t * 16384, vb = kb + 8192;
    if (fuse_cta && t == nt - 1) {
      if (patch) {
        // key row cnt - 1; head hh at bytes 64 hh .. of the 128-B row
        const int rr = cnt - 1, byte = 64 * hh + 2 * lane, ch = byte >> 4;
        const uint32_t a = kb + rr * 128 + ((ch ^ (rr & 7)) << 4) + (byte & 15);
        asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(a), "h"((unsigned short)nk2) : "memory");
        asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(a + 8192), "h"((unsigned short)nv2) : "memory");
      }
      bar_named(1 + gi, NWG * 32);
    }
    float s[MPW][4];
#pragma unroll
    for (int mi = 0; mi < MPW; mi++) {
      const int k0 = (ts * MPW + mi) * 16;
#pragma unroll
      for (int e = 0; e < 4; e++) s[mi][e] = 0.f;
      uint32_t ka[4], kc8[4];
      const int ch = hh * 4 + (lane >> 3);
      int row = k0 + (lane & 7);
      ldsm_x4(kb + row * 128 + ((ch ^ (row & 7)) << 4), ka[0], ka[1], ka[2], ka[3]);
      row += 8;
      ldsm_x4(kb + row * 128 + ((ch ^ (row & 7)) << 4), kc8[0], kc8[1], kc8[2], kc8[3]);
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const uint32_t a[4] = {ka[2 * j], kc8[2 * j], ka[2 * j + 1], kc8[2 * j + 1]};
        mma_fp8(s[mi], a, qw[2 * j], qw[2 * j + 1]);
      }
#pragma unroll
      for (int e = 0; e < 4; e++) s[mi][e] *= scale_log2;
      if (cnt < 64) {
#pragma unroll
        for (int e = 0; e < 4; e++)
          if (k0 + g + (e >> 1) * 8 >= cnt) s[mi][e] = -INFINITY;
      }
    }
#pragma unroll
    for (int hc = 0; hc < 2; hc++) {
      float mx = -INFINITY;
#pragma unroll
      for (int mi = 0; mi < MPW; mi++) mx = fmaxf(mx, fmaxf(s[mi][hc], s[mi][2 + hc]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
      const float mnew = fmaxf(m_r[hc], mx);
      const float base = mnew == -INFINITY ? 0.f : mnew;
      const float corr = ex2(m_r[hc] - base);
      m_r[hc] = mnew;
      float sum = 0.f;
#pragma unroll
      for (int mi = 0; mi < MPW; mi++) {
        s[mi][hc] = ex2(s[mi][hc] - base);
        s[mi][2 + hc] = ex2(s[mi][2 + hc] - base);
        sum += s[mi][hc] + s[mi][2 + hc];
      }
      l_r[hc] = l_r[hc] * corr + sum;
#pragma unroll
      for (int cc = 0; cc < 4; cc++) {
        o[cc][hc] *= corr;
        o[cc][2 + hc] *= corr;
      }
    }
    static_assert(MPW % 2 == 0, "B1F8 PV takes 32-key pairs of m-tiles");
#pragma unroll
    for (int mp = 0; mp < MPW / 2; mp++) {
      uint32_t pb[2];
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const float* sv = s[2 * mp + u];
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(sv[0], sv[2]), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(sv[1], sv[3]), __NV_SATFINITE, __NV_E4M3);
        pb[u] = movm_t(lo | (hi << 16));
      }
#pragma unroll
      for (int cp = 0; cp < 2; cp++) {
        uint32_t rv[2][4];
#pragma unroll
        for (int u = 0; u < 2; u++) {
          const int k0 = (ts * MPW + 2 * mp + u) * 16;
          const int row = k0 + (lane & 7) + ((lane >> 3) & 1) * 8;
          const int ch = hh * 4 + 2 * cp + (lane >> 4);
          ldsm_x4_t(vb + row * 128 + ((ch ^ (row & 7)) << 4), rv[u][0], rv[u][1], rv[u][2], rv[u][3]);
        }
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          // rows g / g+8 = dims 2g / 2g+1 of the 16-dim chunk; k = keys {2t4, 2t4+8, 2t4+1, 2t4+9} (+16)
          const uint32_t a[4] = {prmt2(rv[0][2 * cc], rv[0][2 * cc + 1], 0x6240),
                                 prmt2(rv[0][2 * cc], rv[0][2 * cc + 1], 0x7351),
                                 prmt2(rv[1][2 * cc], rv[1][2 * cc + 1], 0x6240),
                                 prmt2(rv[1][2 * cc], rv[1][2 * cc + 1], 0x7351)};
          mma_fp8(o[2 * cp + cc], a, pb[0], pb[1]);
        }
      }
    }
  }
#pragma unroll
  for (int hc = 0; hc < 2; hc++) {
    float l = l_r[hc];
    l += __shfl_xor_sync(0xffffffffu, l, 4);
    l += __shfl_xor_sync(0xffffffffu, l, 8);
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    l_r[hc] = l;
  }
#if !B1G2E
  // the final merge's inputs that no CTA writes: load them before the barrier
  __nv_bfloat162 g2 = __floats2bfloat162_rn(0.f, 0.f);
  float vsc = 0.f;
  if (c < 16 && warp == 0) {
    g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv + (Hq + 2 * Hkv) * 64 + c * 64 + 2 * lane);
    vsc = v_scale[0];
  }
#endif
  constexpr bool RS = b1_rs<NT>();
  if (!RS) __syncthreads();  // every tile consumed: the stages are free
  if (tid == 0) STAMP(4)
  // [16 warps][8 heads][68]: rows padded from 64 so the four t4 lanes' stores hit different banks (4-way
  // conflicted at 64: 0.6 us)
  constexpr int MRS = 68;
  float* mo = reinterpret_cast<float*>(smem + (RS ? NT * 16384 + 128 : 0));
  float2* mml = reinterpret_cast<float2*>(smem + (RS ? NT * 16384 + 128 : 0) + 16 * 8 * MRS * 4);  // [16 warps][8 heads]
#pragma unroll
  for (int hc = 0; hc < 2; hc++) {
    const int rr = 2 * t4 + hc;
#pragma unroll
    for (int cc = 0; cc < 4; cc++)
      if (real) *reinterpret_cast<float2*>(mo + (warp * 8 + rr) * MRS + cc * 16 + 2 * g) = make_float2(o[cc][hc], o[cc][2 + hc]);
    if (g == 0 && real) mml[warp * 8 + rr] = make_float2(m_r[hc], l_r[hc]);
  }
  __syncthreads();
  {
    // warp R merges query head R (KV head R / 8) over the CTA's 2 NG warps that hold it
    const int R = warp, hR = R >> 3, qr = R & 7;
    float M = FX ? 0.f : -INFINITY;
    if (!FX)
#pragma unroll
    for (int gg = 0; gg < NG; gg++)
#pragma unroll
      for (int s2 = 0; s2 < TS; s2++) M = fmaxf(M, mml[(gg * NWG + hR * TS + s2) * 8 + qr].x);
    const float bs = M == -INFINITY ? 0.f : M;
    float Ls = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int gg = 0; gg < NG; gg++)
#pragma unroll
      for (int s2 = 0; s2 < TS; s2++) {
        const int w = gg * NWG + hR * TS + s2;
        const float2 ml = mml[w * 8 + qr];
        const float f = ex2(ml.x - bs);
        const float2 ov = *reinterpret_cast<const float2*>(mo + (w * 8 + qr) * MRS + 2 * lane);
        Ls += ml.y * f;
        a0 += ov.x * f;
        a1 += ov.y * f;
      }
    const float inv = Ls > 0.f ? __fdividef(1.f, Ls) : 0.f;
    // B1TAG 3: each lane's two FP32 columns as one 8-byte word of their complemented bits; the merger takes a word
    // once both halves are nonzero (no arithmetic result has all bits set) and zeroes it after use, so the words
    // need no launch count. The row's log2-sum-exp goes in a {lse | count} word as before.
    if (real) {
      const unsigned u0 = ~__float_as_uint(a0 * inv), u1 = ~__float_as_uint(a1 * inv);
      asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1, %2};\n" :: "l"(g_b1_w + B1ZOFF(s_fl + 1) + (c * 16 + R) * 32 + lane),
                   "r"(u0), "r"(u1) : "memory");
      if (lane == 0) {
        // FX: at the fixed reference 2^0 the merger's weight 2^lse is Ls itself, so the word carries Ls (no log2)
        const float lse = FX ? Ls : (Ls > 0.f ? M + log2f(Ls) : -INFINITY);
        const unsigned long long wl = ((unsigned long long)(s_fl + 1) << 32) | __float_as_uint(lse);
        asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" :: "l"(g_b1_l + c * 16 + R), "l"(wl) : "memory");
      }
    }
  }
  __syncthreads();
  const unsigned target = s_fl + 1;
  if (tid == 0 && real) {
    STAMP(5)
    // publish this CTA's partials (the bar.sync above orders every thread's stores before the release)
    // (B1FR: relaxed, as the B1TAG words validate themselves; the release stalled the merger CTAs' warp 0)
    if (B1FR) asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" :: "l"(g_b1_flag + 32 * c), "r"(target) : "memory");
    else asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(g_b1_flag + 32 * c), "r"(target) : "memory");
  }
  if (c >= 16 && real) return;
  // query head c: warp w merges partials w, w + 16, ... once their CTAs' flags reach this launch's count
  // (each lane waits for one flag, then the warp loads all of them at once), then across warps
  const int R = c;
  constexpr int KP = 9;
  // warp w merges partials w, w + 16, ...: every lane polls its word of each (and the row's lse word) until both
  // are this launch's, then zeroes its word for the next launch
  float lsev[KP];
  unsigned long long ovv[KP];
  unsigned pend = 0;
#pragma unroll
  for (int k = 0; k < KP; k++) {
    lsev[k] = FX ? 0.f : -INFINITY;
    ovv[k] = ~0ull;
    if (warp + 16 * k < G) pend |= 1u << k;
  }
  while (true) {
    unsigned long long wo[KP], wl[KP];
#pragma unroll
    for (int k = 0; k < KP; k++) {
      const int i = warp + 16 * k;
      wo[k] = wl[k] = 0ull;
      if (real && ((pend >> k) & 1)) {
        asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];\n" : "=l"(wo[k]) : "l"(g_b1_w + B1ZOFF(target) + (i * 16 + R) * 32 + lane) : "memory");
        asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];\n" : "=l"(wl[k]) : "l"(g_b1_l + i * 16 + R) : "memory");
      }
    }
#pragma unroll
    for (int k = 0; k < KP; k++)
      if (((pend >> k) & 1) && (unsigned)wo[k] != 0u && (unsigned)(wo[k] >> 32) != 0u && (unsigned)(wl[k] >> 32) == target) {
        ovv[k] = wo[k];
        lsev[k] = __uint_as_float((unsigned)wl[k]);
        pend &= ~(1u << k);
      }
    if (!real || __all_sync(0xffffffffu, pend == 0)) break;
  }
  if (tid == 0 && real) STAMP(6)
  float Mw = FX ? 0.f : -INFINITY;
  if (!FX)
#pragma unroll
  for (int k = 0; k < KP; k++) Mw = fmaxf(Mw, lsev[k]);
  const float bw = Mw == -INFINITY ? 0.f : Mw;
  float Lw = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int k = 0; k < KP; k++) {
    const float f = FX ? lsev[k] : ex2(lsev[k] - bw);
    Lw += f;
    a0 += f * __uint_as_float(~(unsigned)ovv[k]);
    a1 += f * __uint_as_float(~(unsigned)(ovv[k] >> 32));
  }
  constexpr int RW = 66, RM = 64;
  float* red = reinterpret_cast<float*>(smem);  // [16][66]
  if (real) {
    red[warp * 66 + 2 * lane] = a0;
    red[warp * 66 + 2 * lane + 1] = a1;
    if (lane == 0) { red[warp * 66 + 64] = Mw; red[warp * 66 + 65] = Lw; }
  }
  __syncthreads();
  if (warp != 0) { if (real) return; continue; }
  float M = -INFINITY;
  if (!FX)
#pragma unroll
  for (int w = 0; w < 16; w++) M = fmaxf(M, red[w * RW + RM]);
  const float bs = M == -INFINITY ? 0.f : M;
  float Ls = 0.f;
  a0 = a1 = 0.f;
#pragma unroll
  for (int w = 0; w < 16; w++) {
    const float f = FX ? 1.f : ex2(red[w * RW + RM] - bs);
    Ls += red[w * RW + RM + 1] * f;
    a0 += red[w * RW + 2 * lane] * f;
    a1 += red[w * RW + 2 * lane + 1] * f;
  }
  const float inv = __fdividef(vsc, Ls);
  a0 *= inv;
  a1 *= inv;
  const float rr = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / 64.f) + 1e-5f);
  const float g0 = __bfloat162float(g2.x), g1 = __bfloat162float(g2.y);
  if (real) *reinterpret_cast<__nv_bfloat162*>(out + R * 64 + 2 * lane) = __floats2bfloat162_rn(
      __fdividef(a0 * rr, 1.f + __expf(-g0)), __fdividef(a1 * rr, 1.f + __expf(-g1)));
  if (lane == 0 && real) STAMP(7)
  }
}

// the one-kernel decode-1 full layer with NT tile slots per CTA, one CTA per SM, all resident at once
template <int NT>
static void run_b1(int G, bool ps1, bool fx, cudaStream_t stream, const __nv_bfloat16* qkv, const int64_t* cache_loc,
                   uint8_t* kc, uint8_t* vc, const int* pt, const int* csl, const float* ks, const float* vs,
                   unsigned* po, float2* pml, __nv_bfloat16* out, int Hq, int Hkv, int ps, int maxp, float sl2) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(attn_b1_kernel<NT, B1TS, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)b1_smem<NT>());
    cudaFuncSetAttribute(attn_b1_kernel<NT, B1TS, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)b1_smem<NT>());
    cudaFuncSetAttribute(attn_b1_kernel<NT, B1TS, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)b1_smem<NT>());
    cudaFuncSetAttribute(attn_b1_kernel<NT, B1TS, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)b1_smem<NT>());
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = b1_smem<NT>();
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative;  // every CTA resident at once (the grid barrier)
  attr[0].val.cooperative = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, fx ? (ps1 ? attn_b1_kernel<NT, B1TS, true, true> : attn_b1_kernel<NT, B1TS, false, true>)
                              : (ps1 ? attn_b1_kernel<NT, B1TS, true> : attn_b1_kernel<NT, B1TS, false>), qkv, cache_loc, kc, vc,
                     pt, csl, ks, vs, po, pml, out, Hq, Hkv, ps, maxp, sl2);
}

// ---------------------------------------------------------------------------------------------
// 2f. sliding decode steps of few requests (latency path): one cluster of CL 256-thread CTAs per (request,
// KV head). The window is cut into 128-key chunks counted back from the newest key, one per CTA, and all
// of a chunk's K/V rows are gathered at once (warps 0-3: a page-table entry, then 4 + 4 16-B cp.async
// per key), while warps 4-5 load and prep the queries
// (RMSNorm, RoPE, f16) and on rank 0 write the new K/V rows into the cache and into slot 0 of its chunk.
// The request's length is loaded before the cluster arrive (a release arrive would put a GPU-scope
// MEMBAR ahead of it). Then each warp takes 16 keys with no tile loop: QK^T as
// m16n8k16 f16 mma (8 query heads on M, keys on N; head dims permuted so a thread's operands are one
// 16-B load), softmax with the warp's own max, and PV as mma with V^T on M (dims) and P straight from the
// score registers. The 8 warp partials merge in shared memory, and each CTA pushes one normalized f32 row
// per query head to that head's owner rank (rank h) with st.async; the owner merges CL rows, applies
// RMSNorm x sigmoid(gate) and writes the output.
#ifdef D1TL
__device__ unsigned long long g_d1tl[4096];
DEVI void tl_stamp(int k) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  g_d1tl[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + k] = t;
}
#define TL(k, dep) do { if ((int)(dep) == 0x7fffffff) asm volatile("trap;"); tl_stamp(k); \
  if ((k) >= 5 && (k) <= 7) g_d1tl[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + 6 + (k)] = clock64(); } while (0)
#else
#define TL(k, dep) do {} while (0)
#endif
#ifndef D1W4
#define D1W4 2
#endif
#ifndef D1QR
#define D1QR 1  // d1s: query rows straight to registers, per-thread RoPE angles
#endif
#ifndef D1SPEC
#define D1SPEC 1  // d1s: speculative page-table loads beside cs
#endif
#ifndef D1W67
#define D1W67 1  // d1s: rank 0 warps 6-7 write the new k / v rows
#endif
#ifndef D1KR
#define D1KR 1  // d1s: compute warps load their K and V fragments straight into registers
#endif
#ifndef D1SG4
#define D1SG4 1  // d1s: coalesced gather
#endif
#ifndef D1BMB
#define D1BMB 3  // D1B CTAs per SM the registers allow
#endif
#ifndef D1KF
#define D1KF 1
#endif
#ifndef D1TREE
#define D1TREE 1
#endif
// D1RT: theta^(-2 i / 64) for i < 32, filled per call on the host from a table built once per theta
#ifndef D1FX
#define D1FX 1  // attn_d1: merges at the fixed reference 2^0 (no max passes) when the logit bound allows
#endif
// HPC: query heads per cluster. HPC 4 (d1s HS2): 8 / HPC clusters per (request, KV head), each attends the whole
// window for all 8 heads (heads are the padded M rows of QK and the N of PV) but merges, pushes and owns only its HPC
template <int CL, int KPC = 128, bool FX = false, bool PS1 = false, int HPC = 8>
__global__ void __launch_bounds__(256, KPC == 256 ? D1BMB : 1) attn_d1_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int Hq, int Hkv, int ps, int maxp,
    int window, float theta, float scale_log2_base, __grid_constant__ const RopeTab rt) {
  static_assert(CL >= 8, "one owner rank per query head");
  if constexpr (PS1) ps = 1;
  static_assert(KPC == 128 || (KPC == 256 && D1W4 >= 2 && D1KF), "D1B: 256 keys per CTA");
  static_assert(HPC == 8 || (HPC == 4 && FX && KPC == 128 && D1W4 >= 2 && D1KR && D1W67), "HS2: the d1s LF path");
  constexpr int NW = KPC / 32;  // compute warps
  constexpr int NCH = 8 / HPC;  // clusters per (request, KV head)
  __shared__ __align__(16) uint8_t sK[KPC * 64];
  __shared__ __align__(16) uint8_t sV[KPC * 64];
  __shared__ __align__(16) float sO[KPC == 128 ? 8 * 8 * 64 : 4];   // [warp][head][dim] (KPC 256: in sK)
  __shared__ __align__(16) uint16_t sQ[8 * 64];   // f16 queries [head][dim]
  __shared__ __align__(16) uint16_t sR[10 * 64];  // raw bf16 rows: 8 query heads, then the new k and v
  __shared__ __align__(16) float rO[CL * 64];      // owner: every rank's normalized row
  __shared__ __align__(8) float2 rML[CL];          // owner: every rank's (max, sum)
  constexpr bool LF = FX && KPC == 128;            // d1s FX: per-lane sums, scaling in the merge, owner sums as floats
  __shared__ __align__(16) float rL[LF ? CL : 4];  // owner (LF): every rank's sum
  __shared__ __align__(16) float sF[LF ? 64 : 4];  // LF: [head][warp] factor 2^m of each warp's partial
  __shared__ __align__(16) float sLL[LF ? 128 : 4];  // LF: [head][warp][t4] sums at the reference 2^0
  __shared__ float2 s_csn[32];
  __shared__ __align__(16) float sM[64];
  __shared__ __align__(16) float sL[64];  // [warp][head] (D1W4: [head][warp])
  __shared__ __align__(8) uint64_t mbar;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = cluster_rank();
  const int b = blockIdx.x / CL / NCH, kh = blockIdx.y;
  const int hs = NCH == 1 ? 0 : (blockIdx.x / CL) % NCH;  // this cluster's head set: heads hs HPC ..
  const int W = (2 * Hq + 2 * Hkv) * 64;
  const __nv_bfloat16* xrow = qkv + (int64_t)b * W;
  if (tid == 0) TL(0, 0);
  // the request's length first: the page-table reads and the gathers hang on it
  const int cs = cache_seqlens[b];
#if D1SPEC
  // D1SPEC (few requests): the window's page-table entries loaded beside cs, speculating that the request fills
  // its page-table row (cs == maxp * ps; SGLang sizes the row to the batch's longest request); reloaded on a miss
  int eo_s = 0;
  const int p0s = maxp * ps - 1;
  if (KPC == 128 && warp < 4) {
    const int kp = p0s - (cluster_rank() * KPC + 32 * warp + lane);
    if (kp >= 0) {
      const int* pa = page_table + (int64_t)b * maxp + (ps == 1 ? kp : kp / ps);
      asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(eo_s) : "l"(pa));
      if (ps != 1) eo_s = eo_s * ps + kp % ps;
    }
  }
#endif
  const bool owner = rank < HPC;
  uint32_t gate = 0;
  float sg0 = 0.f, sg1 = 0.f;
  if (owner && warp == 0)
    gate = __ldg(reinterpret_cast<const unsigned int*>(xrow + (Hq + 2 * Hkv) * 64 + (kh * 8 + hs * HPC + rank) * 64 + 2 * lane));
  if (warp == 1 && lane < 2) {
    // touch both ends of the request's page-table row, so its address translation is in flight with cs
    uint32_t d;
    asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(d) : "l"(page_table + (int64_t)b * maxp + (lane ? maxp - 1 : 0)));
  }
  const float ksc = k_scale[0], vsc = v_scale[0];
  if (tid == 0) {
    mbar_init(&mbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  if (tid == 0) TL(1, cs);
  const int p0 = cs - 1;
  const int nk = p0 - max(0, p0 - window + 1) + 1;  // keys p0, p0 - 1, .. (key index i is p0 - i)
  if (tid == 0 && owner)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(&mbar)), "r"(CL * (LF ? 260 : 264)) : "memory");

  const int g = lane >> 2, t4 = lane & 3;
  const float sl2 = scale_log2_base * ksc;
  const int base = rank * KPC;  // the host keeps the window within CL chunks
#if D1KR
  uint4 kq[4];  // KPC 128: K rows 32 w + g + 8 nt, bytes 16 t4 (the QK B fragment)
  uint2 vq[8];  // KPC 128: V rows 32 w + 16 c + 2 t4 + {0, 1, 8, 9}, bytes 8 g (the PV A fragment)
#endif
  {
    if constexpr (KPC == 256) {
      // D1B: every warp gathers its own 32 rows; warps 4-5 first issue the raw query rows (group Q), then
      // their keys' K and V groups, and prep the queries while the K/V rows land
      const bool qwarp = warp == 4 || warp == 5;
      const int qt = tid - 128;
      const bool writer = rank == 0;
      if (qwarp) {
      // queries (and on rank 0 the new k and v rows), while the gathers are in flight
      cp_async16(smem_u32(sR) + 16 * qt, xrow + kh * 512 + 8 * qt, 16);
      if (writer && qt < 16)
        cp_async16(smem_u32(sR) + 1024 + 16 * qt, xrow + (qt < 8 ? (Hq + kh) * 64 + 8 * qt : (Hq + Hkv + kh) * 64 + 8 * (qt - 8)), 16);
      cp_commit();
      }
      // warp 4's RoPE angle: the position load issues now, the sincos chain runs after its own gather is issued
      const float rpos = (theta > 0.f && warp == 4) ? (float)positions[b] : 0.f;
#ifndef D1BG4
#define D1BG4 1
#endif
#if D1BG4
      {
        // gather, coalesced: warp w's 32 rows (keys base + 32 w + r), four lanes per 64-B row (lane: row
        // (lane >> 2) + 8 j, chunk lane & 3), page-table entry r loaded by lane r and shuffled
        const int ib = base + 32 * warp;
        int eo = 0;
        {
          const int io = ib + lane;
          if (io < nk && io > 0) {
            const int kp = p0 - io;
            eo = ps == 1 ? __ldg(page_table + (int64_t)b * maxp + kp)
                         : __ldg(page_table + (int64_t)b * maxp + kp / ps) * ps + kp % ps;
          }
        }
        const int c = lane & 3;
        int ej[4];
#pragma unroll
        for (int j = 0; j < 4; j++) ej[j] = __shfl_sync(0xffffffffu, eo, (lane >> 2) + 8 * j);
#pragma unroll
        for (int kv = 0; kv < 2; kv++) {
          const uint8_t* src = kv ? v_cache : k_cache;
          const uint32_t dst = smem_u32(kv ? sV : sK);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const int r = 32 * warp + (lane >> 2) + 8 * j, i = base + r;
            const uint32_t d = dst + r * 64 + 16 * c;
            if (i < nk) {
              if (i > 0)
                asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(d),
                             "l"(src + ((int64_t)ej[j] * Hkv + kh) * 64 + 16 * c) : "memory");
            } else {
              asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(d), "r"(0) : "memory");
            }
          }
          cp_commit();  // K, then V
        }
        if (owner && warp == 0) {  // sigmoid(gate) while the rows are in flight
          __nv_bfloat162 g2 = *reinterpret_cast<__nv_bfloat162*>(&gate);
          sg0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
          sg1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
        }
      }
#else
      {
      // gather: key base + tid, K and V rows of head kh (one thread per key measured faster than four
      // lanes per 64-B row: d1s 4.7 vs 5.0 us)
      const int i = base + tid;
      const uint32_t dk = smem_u32(sK) + tid * 64, dv = smem_u32(sV) + tid * 64;
      if (i < nk) {
        if (i > 0) {
          const int kp = p0 - i;
          const int e = ps == 1 ? __ldg(page_table + (int64_t)b * maxp + kp)
                                : __ldg(page_table + (int64_t)b * maxp + kp / ps) * ps + kp % ps;
          if (tid == 1) TL(2, e);
          const uint8_t* ks = k_cache + ((int64_t)e * Hkv + kh) * 64;
          const uint8_t* vs = v_cache + ((int64_t)e * Hkv + kh) * 64;
#if D1KF && D1W4
          // K rows first, in their own group: QK^T and the softmax run while the V rows land
#pragma unroll
          for (int c = 0; c < 4; c++)
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk + 16 * c), "l"(ks + 16 * c) : "memory");
          cp_commit();
#pragma unroll
          for (int c = 0; c < 4; c++)
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dv + 16 * c), "l"(vs + 16 * c) : "memory");
#else
#pragma unroll
          for (int c = 0; c < 4; c++) {
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk + 16 * c), "l"(ks + 16 * c) : "memory");
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dv + 16 * c), "l"(vs + 16 * c) : "memory");
          }
#endif
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; c++) {
          asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(dk + 16 * c), "r"(0) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(dv + 16 * c), "r"(0) : "memory");
        }
      }
#if D1KF && D1W4
      if (!(i < nk && i > 0)) cp_commit();  // every thread has two groups: K, then V
#endif
      cp_commit();
      if (owner && warp == 0) {  // sigmoid(gate) while the rows are in flight
        __nv_bfloat162 g2 = *reinterpret_cast<__nv_bfloat162*>(&gate);
        sg0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
        sg1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
      }
      }
#endif
      if (theta > 0.f && warp == 4) {
        float sn, cn;
        rope_sc(rpos * rt.v[lane], &sn, &cn);
        s_csn[lane] = make_float2(cn, sn);
      }
      if (qwarp) {
        cp_wait<2>();
      bar_named(1, 64);
      {
        const int sub = qt & 7;
        uint4 xv = *reinterpret_cast<const uint4*>(sR + 8 * qt);
        uint32_t x[4] = {xv.x, xv.y, xv.z, xv.w};
        float y[8], ss = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[j]);
          y[2 * j] = __bfloat162float(x2.x);
          y[2 * j + 1] = __bfloat162float(x2.y);
          ss += y[2 * j] * y[2 * j] + y[2 * j + 1] * y[2 * j + 1];
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float r = rsqrtf(ss / 64.f + 1e-5f);
        uint32_t pk[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float a = y[2 * j] * r, c = y[2 * j + 1] * r;
          if (theta > 0.f) {
            const float2 csn = s_csn[4 * sub + j];
            const float a2 = a * csn.x - c * csn.y;
            c = a * csn.y + c * csn.x;
            a = a2;
          }
          pk[j] = pack_f16(a, c);
        }
        *reinterpret_cast<uint4*>(sQ + 8 * qt) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        if (qt == 0) TL(4, pk[0]);
      }
      if (writer) {
        // warp 4: the new key (RMSNorm, RoPE), warp 5: the new value; into the cache and into slot 0
        const int64_t off = (cache_loc[b] * Hkv + kh) * 64 + 2 * lane;
        __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(sR + (warp == 4 ? 512 : 576) + 2 * lane);
        float2 y = make_float2(__bfloat162float(x2.x), __bfloat162float(x2.y));
        __nv_fp8x2_storage_t pk;
        if (warp == 4) {
          const float rk = rsqrtf(warp_sum(y.x * y.x + y.y * y.y) / 64.f + 1e-5f);
          y.x *= rk;
          y.y *= rk;
          if (theta > 0.f) {
            const float2 csn = s_csn[lane];
            y = make_float2(y.x * csn.x - y.y * csn.y, y.x * csn.y + y.y * csn.x);
          }
          const float iks = __fdividef(1.f, ksc);
          pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * iks, y.y * iks), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
          *reinterpret_cast<__nv_fp8x2_storage_t*>(sK + 2 * lane) = pk;
        } else {
          const float ivs = __fdividef(1.f, vsc);
          pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * ivs, y.y * ivs), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pk;
          *reinterpret_cast<__nv_fp8x2_storage_t*>(sV + 2 * lane) = pk;
        }
      }
      }
      cp_wait<1>();
    } else {
    if (warp < 4) {
#if D1SG4
      {
        // gather, coalesced (as D1B): warp w's 32 rows, four lanes per 64-B row, page-table entry r loaded
        // by lane r and shuffled; K group, then V group
        const int ib = base + 32 * warp;
        int eo = 0;
        {
          const int io = ib + lane;
          if (io < nk && io > 0) {
            const int kp = p0 - io;
#if D1SPEC
            if (p0 == p0s) eo = eo_s;
            else
#endif
            eo = ps == 1 ? __ldg(page_table + (int64_t)b * maxp + kp)
                         : __ldg(page_table + (int64_t)b * maxp + kp / ps) * ps + kp % ps;
          }
        }
        const int c = lane & 3;
#if D1KR
        // D1KR: the gather's layout is the fragments' layout, so the rows land in registers: no cp.async, no smem
        // round trip and no block barrier on the slowest warp's K (row 0 on rank 0 is the new token, from smem)
        {
          int ej[4], ev[8];
#pragma unroll
          for (int j = 0; j < 4; j++) ej[j] = __shfl_sync(0xffffffffu, eo, g + 8 * j);
#pragma unroll
          for (int q = 0; q < 8; q++) ev[q] = __shfl_sync(0xffffffffu, eo, 16 * (q >> 2) + 2 * t4 + (q & 1) + 8 * ((q >> 1) & 1));
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const int i = base + 32 * warp + g + 8 * j;
            kq[j] = make_uint4(0u, 0u, 0u, 0u);
            if (i < nk && i > 0)
              asm volatile("ld.global.nc.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                           : "=r"(kq[j].x), "=r"(kq[j].y), "=r"(kq[j].z), "=r"(kq[j].w)
                           : "l"(k_cache + ((int64_t)ej[j] * Hkv + kh) * 64 + 16 * c));
          }
#pragma unroll
          for (int q = 0; q < 8; q++) {
            const int i = base + 32 * warp + 16 * (q >> 2) + 2 * t4 + (q & 1) + 8 * ((q >> 1) & 1);
            vq[q] = make_uint2(0u, 0u);
            if (i < nk && i > 0)
              asm volatile("ld.global.nc.L2::128B.v2.u32 {%0, %1}, [%2];\n"
                           : "=r"(vq[q].x), "=r"(vq[q].y)
                           : "l"(v_cache + ((int64_t)ev[q] * Hkv + kh) * 64 + 8 * g));
          }
        }
#else
        int ej[4];
#pragma unroll
        for (int j = 0; j < 4; j++) ej[j] = __shfl_sync(0xffffffffu, eo, (lane >> 2) + 8 * j);
#pragma unroll
        for (int kv = 0; kv < 2; kv++) {
          const uint8_t* src = kv ? v_cache : k_cache;
          const uint32_t dst = smem_u32(kv ? sV : sK);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const int r = 32 * warp + (lane >> 2) + 8 * j, i = base + r;
            const uint32_t d = dst + r * 64 + 16 * c;
            if (i < nk) {
              if (i > 0)
                asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(d),
                             "l"(src + ((int64_t)ej[j] * Hkv + kh) * 64 + 16 * c) : "memory");
            } else {
              asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(d), "r"(0) : "memory");
            }
          }
          cp_commit();  // K, then V
        }
#endif
        if (owner && warp == 0) {  // sigmoid(gate) while the rows are in flight
          __nv_bfloat162 g2 = *reinterpret_cast<__nv_bfloat162*>(&gate);
          sg0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
          sg1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
        }
      }
#else
      // gather: key base + tid, K and V rows of head kh (one thread per key measured faster than four
      // lanes per 64-B row: d1s 4.7 vs 5.0 us)
      const int i = base + tid;
      const uint32_t dk = smem_u32(sK) + tid * 64, dv = smem_u32(sV) + tid * 64;
      if (i < nk) {
        if (i > 0) {
          const int kp = p0 - i;
          const int e = ps == 1 ? __ldg(page_table + (int64_t)b * maxp + kp)
                                : __ldg(page_table + (int64_t)b * maxp + kp / ps) * ps + kp % ps;
          if (tid == 1) TL(2, e);
          const uint8_t* ks = k_cache + ((int64_t)e * Hkv + kh) * 64;
          const uint8_t* vs = v_cache + ((int64_t)e * Hkv + kh) * 64;
#if D1KF && D1W4
          // K rows first, in their own group: QK^T and the softmax run while the V rows land
#pragma unroll
          for (int c = 0; c < 4; c++)
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk + 16 * c), "l"(ks + 16 * c) : "memory");
          cp_commit();
#pragma unroll
          for (int c = 0; c < 4; c++)
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dv + 16 * c), "l"(vs + 16 * c) : "memory");
#else
#pragma unroll
          for (int c = 0; c < 4; c++) {
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk + 16 * c), "l"(ks + 16 * c) : "memory");
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dv + 16 * c), "l"(vs + 16 * c) : "memory");
          }
#endif
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; c++) {
          asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(dk + 16 * c), "r"(0) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(dv + 16 * c), "r"(0) : "memory");
        }
      }
#if D1KF && D1W4
      if (!(i < nk && i > 0)) cp_commit();  // every thread has two groups: K, then V
#endif
      cp_commit();
      if (owner && warp == 0) {  // sigmoid(gate) while the rows are in flight
        __nv_bfloat162 g2 = *reinterpret_cast<__nv_bfloat162*>(&gate);
        sg0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
        sg1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
      }
#endif
#if D1KR
      // (no cp.async groups)
#elif D1KF && D1W4
      cp_wait<1>();  // this thread's K rows (warp w computes on the rows its own threads gather)
#else
      cp_wait<0>();
#endif
      if (tid == 1) TL(3, 0);
    } else if (warp < 6) {
#if D1QR
      {
        // D1QR: thread qt's 8 query dims straight into registers (no cp.async / smem round trip), its own 4 RoPE
        // angles (no shared angle table, no barrier between warps 4 and 5)
        const int qt = tid - 128, sub = qt & 7;
        uint4 xv;
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(xv.x), "=r"(xv.y), "=r"(xv.z), "=r"(xv.w) : "l"(xrow + kh * 512 + 8 * qt));
        float cs4[4], sn4[4];
        if (theta > 0.f) {
          // lane l takes frequency l; thread sub reads its 4 (4 sub + j) by shuffle
          float sl, cl;
          rope_sc((float)positions[b] * rt.v[lane], &sl, &cl);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            sn4[j] = __shfl_sync(0xffffffffu, sl, 4 * sub + j);
            cs4[j] = __shfl_sync(0xffffffffu, cl, 4 * sub + j);
          }
        }
        uint32_t x[4] = {xv.x, xv.y, xv.z, xv.w};
        float y[8], ss = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[j]);
          y[2 * j] = __bfloat162float(x2.x);
          y[2 * j + 1] = __bfloat162float(x2.y);
          ss += y[2 * j] * y[2 * j] + y[2 * j + 1] * y[2 * j + 1];
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float r = rsqrtf(ss / 64.f + 1e-5f);
        uint32_t pk[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float a = y[2 * j] * r, c = y[2 * j + 1] * r;
          if (theta > 0.f) {
            const float a2 = a * cs4[j] - c * sn4[j];
            c = a * sn4[j] + c * cs4[j];
            a = a2;
          }
          pk[j] = pack_f16(a, c);
        }
        *reinterpret_cast<uint4*>(sQ + 8 * qt) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      }
    } else if (warp > 99) {
#endif
      // queries (and on rank 0 the new k and v rows), while the gathers are in flight
      const int qt = tid - 128;
      const bool writer = rank == 0;
      cp_async16(smem_u32(sR) + 16 * qt, xrow + kh * 512 + 8 * qt, 16);
      if (!D1W67 && writer && qt < 16)
        cp_async16(smem_u32(sR) + 1024 + 16 * qt, xrow + (qt < 8 ? (Hq + kh) * 64 + 8 * qt : (Hq + Hkv + kh) * 64 + 8 * (qt - 8)), 16);
      cp_commit();
      if (theta > 0.f && qt < 32) {
        const float pos = (float)positions[b];
        const float inv = rt.v[lane];
        float sn, cn;
        rope_sc(pos * inv, &sn, &cn);
        s_csn[lane] = make_float2(cn, sn);
      }
      cp_wait<0>();
      bar_named(1, 64);
      {
        const int sub = qt & 7;
        uint4 xv = *reinterpret_cast<const uint4*>(sR + 8 * qt);
        uint32_t x[4] = {xv.x, xv.y, xv.z, xv.w};
        float y[8], ss = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[j]);
          y[2 * j] = __bfloat162float(x2.x);
          y[2 * j + 1] = __bfloat162float(x2.y);
          ss += y[2 * j] * y[2 * j] + y[2 * j + 1] * y[2 * j + 1];
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float r = rsqrtf(ss / 64.f + 1e-5f);
        uint32_t pk[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float a = y[2 * j] * r, c = y[2 * j + 1] * r;
          if (theta > 0.f) {
            const float2 csn = s_csn[4 * sub + j];
            const float a2 = a * csn.x - c * csn.y;
            c = a * csn.y + c * csn.x;
            a = a2;
          }
          pk[j] = pack_f16(a, c);
        }
        *reinterpret_cast<uint4*>(sQ + 8 * qt) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        if (qt == 0) TL(4, pk[0]);
      }
      if (!D1W67 && writer) {
        // warp 4: the new key (RMSNorm, RoPE), warp 5: the new value; into the cache and into slot 0
        const int64_t off = (cache_loc[b] * Hkv + kh) * 64 + 2 * lane;
        __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(sR + (warp == 4 ? 512 : 576) + 2 * lane);
        float2 y = make_float2(__bfloat162float(x2.x), __bfloat162float(x2.y));
        __nv_fp8x2_storage_t pk;
        if (warp == 4) {
          const float rk = rsqrtf(warp_sum(y.x * y.x + y.y * y.y) / 64.f + 1e-5f);
          y.x *= rk;
          y.y *= rk;
          if (theta > 0.f) {
            const float2 csn = s_csn[lane];
            y = make_float2(y.x * csn.x - y.y * csn.y, y.x * csn.y + y.y * csn.x);
          }
          const float iks = __fdividef(1.f, ksc);
          pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * iks, y.y * iks), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
          *reinterpret_cast<__nv_fp8x2_storage_t*>(sK + 2 * lane) = pk;
        } else {
          const float ivs = __fdividef(1.f, vsc);
          pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * ivs, y.y * ivs), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pk;
          *reinterpret_cast<__nv_fp8x2_storage_t*>(sV + 2 * lane) = pk;
        }
      }
    }
#if D1W67
    else if (rank == 0) {
      // D1W67: warp 6 the new key (RMSNorm, RoPE), warp 7 the new value, in parallel with the query prep
      const int64_t off = (cache_loc[b] * Hkv + kh) * 64 + 2 * lane;
      const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(xrow + (warp == 6 ? Hq + kh : Hq + Hkv + kh) * 64 + 2 * lane);
      float2 y = make_float2(__bfloat162float(x2.x), __bfloat162float(x2.y));
      __nv_fp8x2_storage_t pk;
      if (warp == 6) {
        float sn = 0.f, cn = 1.f;
        if (theta > 0.f) {
          const float pos = (float)positions[b];
          const float inv = rt.v[lane];
          rope_sc(pos * inv, &sn, &cn);
        }
        const float rk = rsqrtf(warp_sum(y.x * y.x + y.y * y.y) / 64.f + 1e-5f);
        y.x *= rk;
        y.y *= rk;
        if (theta > 0.f) y = make_float2(y.x * cn - y.y * sn, y.x * sn + y.y * cn);
        const float iks = __fdividef(1.f, ksc);
        pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * iks, y.y * iks), __NV_SATFINITE, __NV_E4M3);
        if (hs == 0) *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;  // (every cluster: slot 0)
        *reinterpret_cast<__nv_fp8x2_storage_t*>(sK + 2 * lane) = pk;
      } else {
        const float ivs = __fdividef(1.f, vsc);
        pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * ivs, y.y * ivs), __NV_SATFINITE, __NV_E4M3);
        if (hs == 0) *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pk;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(sV + 2 * lane) = pk;
      }
    }
#endif
    }
  }
  __syncthreads();
  if (tid == 0) TL(5, 0);
#if D1W4
  // D1W4: warps 0-3 take 32 keys each (warps 4-7 are done); the four partials merge through a lane-major
  // [warp][m-tile][lane] float4 layout (conflict-free STS.128 / LDS.128), and each thread pushes its merged
  // dim pair of two heads straight to their owner ranks
  if (warp >= NW) return;
  {
    // ---- this warp's 32 keys: 32 w + 8 nt + 2 t4 + e
    uint32_t qa[8];
    {
      const uint4 q0 = *reinterpret_cast<const uint4*>(sQ + g * 64 + 16 * t4);
      const uint4 q1 = *reinterpret_cast<const uint4*>(sQ + g * 64 + 16 * t4 + 8);
      qa[0] = q0.x; qa[1] = q0.y; qa[2] = q0.z; qa[3] = q0.w;
      qa[4] = q1.x; qa[5] = q1.y; qa[6] = q1.z; qa[7] = q1.w;
    }
    float S[4][2];
#if D1KR
    if constexpr (KPC == 128) {
      if (base + 32 * warp + g == 0) kq[0] = *reinterpret_cast<const uint4*>(sK + 16 * t4);  // the new key
      if (base + 32 * warp + 2 * t4 == 0) vq[0] = *reinterpret_cast<const uint2*>(sV + 8 * g);  // the new value
    }
#endif
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
#if D1KR
      const uint4 kr = KPC == 128 ? kq[nt] : *reinterpret_cast<const uint4*>(sK + (32 * warp + 8 * nt + g) * 64 + 16 * t4);
#else
      const uint4 kr = *reinterpret_cast<const uint4*>(sK + (32 * warp + 8 * nt + g) * 64 + 16 * t4);
#endif
      const uint32_t kw[4] = {kr.x, kr.y, kr.z, kr.w};
      float acc[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        uint32_t b0, b1;
        e4m3x4_to_f16x4(kw[ks], b0, b1);
        const uint32_t a[4] = {qa[2 * ks], 0u, qa[2 * ks + 1], 0u};
        acc[ks][0] = acc[ks][1] = acc[ks][2] = acc[ks][3] = 0.f;
        mma_f16(acc[ks], a, b0, b1);
      }
      S[nt][0] = (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]);
      S[nt][1] = (acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1]);
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int i = base + 32 * warp + 8 * nt + 2 * t4 + e;
        S[nt][e] = i < nk ? S[nt][e] * sl2 : -INFINITY;
        mx = fmaxf(mx, S[nt][e]);
      }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float m_run = mx;
    const float bs = mx == -INFINITY ? 0.f : mx;
    uint32_t pb[4];
#pragma unroll
    float fb[4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const float e0 = ex2(S[nt][0] - bs), e1 = ex2(S[nt][1] - bs);
      pb[nt] = pack_f16_rn(e0, e1);
      fb[nt] = e0 + e1;
    }
    float l_run = (fb[0] + fb[1]) + (fb[2] + fb[3]);
    float O[4][4];  // O^T of heads 2 t4, 2 t4 + 1 (rows g, g + 8 = dims 8 g + 2 mt, + 1)
#pragma unroll
    for (int i = 0; i < 4; i++) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
#if D1KF
    if (!D1KR || KPC != 128) {
    cp_wait<0>();  // this warp's V rows (rows 32 warp .. + 31, gathered by its own threads)
    __syncwarp();
    }
#endif
#pragma unroll
    for (int c = 0; c < 2; c++) {
#if D1KR
      uint2 va, vb, vc, vd;
      if constexpr (KPC == 128) {
        va = vq[4 * c]; vb = vq[4 * c + 1]; vc = vq[4 * c + 2]; vd = vq[4 * c + 3];
      } else {
        const uint8_t* vr = sV + (32 * warp + 16 * c + 2 * t4) * 64 + 8 * g;
        va = *reinterpret_cast<const uint2*>(vr); vb = *reinterpret_cast<const uint2*>(vr + 64);
        vc = *reinterpret_cast<const uint2*>(vr + 512); vd = *reinterpret_cast<const uint2*>(vr + 576);
      }
#else
      const uint8_t* vr = sV + (32 * warp + 16 * c + 2 * t4) * 64 + 8 * g;
      const uint2 va = *reinterpret_cast<const uint2*>(vr), vb = *reinterpret_cast<const uint2*>(vr + 64);
      const uint2 vc = *reinterpret_cast<const uint2*>(vr + 512), vd = *reinterpret_cast<const uint2*>(vr + 576);
#endif
#pragma unroll
      for (int mt = 0; mt < 4; mt++) {
        const uint32_t xa = mt < 2 ? va.x : va.y, xb = mt < 2 ? vb.x : vb.y;
        const uint32_t xc = mt < 2 ? vc.x : vc.y, xd = mt < 2 ? vd.x : vd.y;
        const uint32_t sel = (mt & 1) ? 0x7362u : 0x5140u;
        uint32_t lo, hi, a[4];
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(lo) : "r"(xa), "r"(xb), "r"(sel));
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(hi) : "r"(xc), "r"(xd), "r"(sel));
        e4m3x4_to_f16x4(lo, a[0], a[1]);
        e4m3x4_to_f16x4(hi, a[2], a[3]);
        mma_f16(O[mt], a, pb[2 * c], pb[2 * c + 1]);
      }
    }

    // ---- the 4 warps' partials, merged lane-major: thread (warp mt, lane) merges m-tile mt of every warp
    if (tid == 0) TL(6, O[3][3]);
    if constexpr (LF) {
      // LF: each lane's sum at the reference 2^0 and each warp's factor go to smem as they are; the merge
      // below sums the 16 lane sums of a head and scales each warp's O by its factor (no shuffles, no FMULs here)
      const float fg = m_run == -INFINITY ? 0.f : ex2(m_run);
      sLL[(g * NW + warp) * 4 + t4] = l_run * fg;
      if (t4 == 0) sF[g * NW + warp] = fg;
    } else {
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);
    }
    if constexpr (FX && !LF) {
      // FX: the partial at the fixed reference 2^0 (|m| <= 72.25 scale_log2 <= 90 on the host's guard), so every
      // merge after this is a plain sum: head g's factor, then heads 2 t4, 2 t4 + 1 (O^T columns) from lanes 8 t4, 8 t4 + 4
      const float fg = m_run == -INFINITY ? 0.f : ex2(m_run);
      l_run *= fg;
      const float f0 = __shfl_sync(0xffffffffu, fg, 8 * t4), f1 = __shfl_sync(0xffffffffu, fg, 8 * t4 + 4);
#pragma unroll
      for (int mt = 0; mt < 4; mt++) {
        O[mt][0] *= f0; O[mt][2] *= f0;
        O[mt][1] *= f1; O[mt][3] *= f1;
      }
    }
    // (KPC 256: warp w's partial goes over its own sK rows 32 w .., which only it reads)
    float4* so4 = reinterpret_cast<float4*>(KPC == 128 ? (void*)sO : (void*)sK);
    if (!LF && t4 == 0) {
      sM[g * NW + warp] = m_run;  // [head][warp]
      sL[g * NW + warp] = l_run;
    }
#pragma unroll
#if D1W4 >= 2
    // (slot lane ^ m-tile: conflict-free for this store and for the head-major read below)
    for (int mt = 0; mt < 4; mt++) so4[(warp * 4 + mt) * 32 + (lane ^ mt)] = make_float4(O[mt][0], O[mt][1], O[mt][2], O[mt][3]);
#else
    for (int mt = 0; mt < 4; mt++) so4[(warp * 4 + mt) * 32 + lane] = make_float4(O[mt][0], O[mt][1], O[mt][2], O[mt][3]);
#endif
    bar_named(2, 32 * NW);
    if (NW > 4 && warp >= 4) return;
#if D1W4 >= 2
    // warp W merges heads 2W, 2W + 1; lane l takes dims 2 l, 2 l + 1 (m-tile l & 3, row group l >> 2), so each
    // warp's pushes to an owner are one contiguous 256-B row
    // (HPC 4: warp W merges only head 4 hs + W, from the slots of lane t4 = head >> 1, component head & 1)
    const int hW = HPC == 8 ? 2 * warp : 4 * hs + warp, mtl = lane & 3, gl = lane >> 2;
    const int st4 = HPC == 8 ? warp : hW >> 1;
    float4 v[NW];
#pragma unroll
    for (int w = 0; w < NW; w++) v[w] = so4[(w * 4 + mtl) * 32 + ((gl * 4 + st4) ^ mtl)];
#else
    const int mt = warp;
    float4 v[4];
#pragma unroll
    for (int w = 0; w < 4; w++) v[w] = so4[(w * 4 + mt) * 32 + lane];
#endif
    float rM[2], rl[2], r0[2], r1[2];
    constexpr int NE = HPC / 4;  // heads this warp merges
#pragma unroll
    for (int e = 0; e < NE; e++) {
#if D1W4 >= 2
      const int h = hW + e;
      const int ce = HPC == 8 ? e : hW & 1;  // the head's component in the float4 slots
#else
      const int ce = e;
      const int h = 2 * t4 + e;
#endif
      float M, l, lo, hi;
      if constexpr (LF) {
        M = 0.f;
        const float4 f4 = *reinterpret_cast<const float4*>(sF + h * 4);
        const float4 la = *reinterpret_cast<const float4*>(sLL + h * 16), lb = *reinterpret_cast<const float4*>(sLL + h * 16 + 4);
        const float4 lc = *reinterpret_cast<const float4*>(sLL + h * 16 + 8), ld = *reinterpret_cast<const float4*>(sLL + h * 16 + 12);
        l = (((la.x + la.y) + (la.z + la.w)) + ((lb.x + lb.y) + (lb.z + lb.w))) +
            (((lc.x + lc.y) + (lc.z + lc.w)) + ((ld.x + ld.y) + (ld.z + ld.w)));
        const float fw[4] = {f4.x, f4.y, f4.z, f4.w};
        lo = ce ? fmaf(v[0].y, fw[0], fmaf(v[1].y, fw[1], fmaf(v[2].y, fw[2], v[3].y * fw[3])))
                : fmaf(v[0].x, fw[0], fmaf(v[1].x, fw[1], fmaf(v[2].x, fw[2], v[3].x * fw[3])));
        hi = ce ? fmaf(v[0].w, fw[0], fmaf(v[1].w, fw[1], fmaf(v[2].w, fw[2], v[3].w * fw[3])))
                : fmaf(v[0].z, fw[0], fmaf(v[1].z, fw[1], fmaf(v[2].z, fw[2], v[3].z * fw[3])));
      } else if constexpr (FX) {
        M = 0.f;
        l = 0.f; lo = 0.f; hi = 0.f;
#pragma unroll
        for (int q = 0; q < NW / 4; q++) {
          const float4 l4 = *reinterpret_cast<const float4*>(sL + h * NW + 4 * q);
          l += (l4.x + l4.y) + (l4.z + l4.w);
        }
#pragma unroll
        for (int w = 0; w < NW; w++) {
          lo += e ? v[w].y : v[w].x;
          hi += e ? v[w].w : v[w].z;
        }
      } else if constexpr (NW == 4) {
      const float4 m4 = *reinterpret_cast<const float4*>(sM + h * 4);
      const float4 l4 = *reinterpret_cast<const float4*>(sL + h * 4);
      M = fmaxf(fmaxf(m4.x, m4.y), fmaxf(m4.z, m4.w));
      const float bm = M == -INFINITY ? 0.f : M;
      const float f0 = ex2(m4.x - bm), f1 = ex2(m4.y - bm), f2 = ex2(m4.z - bm), f3 = ex2(m4.w - bm);
      l = fmaf(l4.x, f0, fmaf(l4.y, f1, fmaf(l4.z, f2, l4.w * f3)));
      lo = e ? fmaf(v[0].y, f0, fmaf(v[1].y, f1, fmaf(v[2].y, f2, v[3].y * f3)))
                         : fmaf(v[0].x, f0, fmaf(v[1].x, f1, fmaf(v[2].x, f2, v[3].x * f3)));
      hi = e ? fmaf(v[0].w, f0, fmaf(v[1].w, f1, fmaf(v[2].w, f2, v[3].w * f3)))
                         : fmaf(v[0].z, f0, fmaf(v[1].z, f1, fmaf(v[2].z, f2, v[3].z * f3)));
      } else {
        float mw[NW], lw[NW], f[NW];
#pragma unroll
        for (int q = 0; q < NW / 4; q++) {
          const float4 m4 = *reinterpret_cast<const float4*>(sM + h * NW + 4 * q);
          const float4 l4 = *reinterpret_cast<const float4*>(sL + h * NW + 4 * q);
          mw[4 * q] = m4.x; mw[4 * q + 1] = m4.y; mw[4 * q + 2] = m4.z; mw[4 * q + 3] = m4.w;
          lw[4 * q] = l4.x; lw[4 * q + 1] = l4.y; lw[4 * q + 2] = l4.z; lw[4 * q + 3] = l4.w;
        }
        M = mw[0];
#pragma unroll
        for (int w = 1; w < NW; w++) M = fmaxf(M, mw[w]);
        const float bm = M == -INFINITY ? 0.f : M;
        l = 0.f; lo = 0.f; hi = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) {
          f[w] = ex2(mw[w] - bm);
          l = fmaf(lw[w], f[w], l);
          lo = fmaf(e ? v[w].y : v[w].x, f[w], lo);
          hi = fmaf(e ? v[w].w : v[w].z, f[w], hi);
        }
      }
      const float il = FX ? 1.f : l > 0.f ? __fdividef(1.f, l) : 0.f;
      rM[e] = M; rl[e] = l; r0[e] = lo * il; r1[e] = hi * il;
    }
    if (tid == 0) TL(7, r0[0]);
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // every rank has started
    if (tid == 0) TL(8, 0);
#pragma unroll
    for (int e = 0; e < NE; e++) {
#if D1W4 >= 2
      const int h = hW + e - hs * HPC;  // the owner rank of head hW + e
      const uint32_t mb = mapa_nv(smem_u32(&mbar), h);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                   :: "r"(mapa_nv(smem_u32(rO + rank * 64 + 2 * lane), h)), "f"(r0[e]), "f"(r1[e]), "r"(mb) : "memory");
      if constexpr (LF) {
        if (lane == 0)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                       :: "r"(mapa_nv(smem_u32(rL + rank), h)), "r"(__float_as_uint(rl[e])), "r"(mb) : "memory");
        continue;
      }
      if (lane == 0)
#else
      const int h = 2 * t4 + e;
      const uint32_t mb = mapa_nv(smem_u32(&mbar), h);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                   :: "r"(mapa_nv(smem_u32(rO + rank * 64 + 8 * g + 2 * mt), h)), "f"(r0[e]), "f"(r1[e]), "r"(mb) : "memory");
      if (warp == 0 && g == 0)
#endif
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(mapa_nv(smem_u32(rML + rank), h)), "f"(rM[e]), "f"(rl[e]), "r"(mb) : "memory");
    }
#else
  {

    // ---- this warp's 16 keys: 16 w + 8 nt + 2 t4 + e
    uint32_t qa[8];
    {
      const uint4 q0 = *reinterpret_cast<const uint4*>(sQ + g * 64 + 16 * t4);
      const uint4 q1 = *reinterpret_cast<const uint4*>(sQ + g * 64 + 16 * t4 + 8);
      qa[0] = q0.x; qa[1] = q0.y; qa[2] = q0.z; qa[3] = q0.w;
      qa[4] = q1.x; qa[5] = q1.y; qa[6] = q1.z; qa[7] = q1.w;
    }
    float S[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; nt++) {
      const uint4 kr = *reinterpret_cast<const uint4*>(sK + (16 * warp + 8 * nt + g) * 64 + 16 * t4);
      const uint32_t kw[4] = {kr.x, kr.y, kr.z, kr.w};
      float acc[4][4];  // one accumulator per k-step: no chain of dependent mma
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        uint32_t b0, b1;
        e4m3x4_to_f16x4(kw[ks], b0, b1);
        const uint32_t a[4] = {qa[2 * ks], 0u, qa[2 * ks + 1], 0u};
        acc[ks][0] = acc[ks][1] = acc[ks][2] = acc[ks][3] = 0.f;
        mma_f16(acc[ks], a, b0, b1);
      }
      S[nt][0] = (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]);
      S[nt][1] = (acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1]);
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; nt++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int i = base + 16 * warp + 8 * nt + 2 * t4 + e;
        S[nt][e] = i < nk ? S[nt][e] * sl2 : -INFINITY;
        mx = fmaxf(mx, S[nt][e]);
      }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float m_run = mx;  // max (log2 units) of head g over the warp's keys
    const float bs = mx == -INFINITY ? 0.f : mx;
    const float e00 = ex2(S[0][0] - bs), e01 = ex2(S[0][1] - bs), e10 = ex2(S[1][0] - bs), e11 = ex2(S[1][1] - bs);
    const uint32_t pb0 = pack_f16_rn(e00, e01);
    const uint32_t pb1 = pack_f16_rn(e10, e11);
    float l_run = (e00 + e01) + (e10 + e11);
    float O[4][4];  // O^T of heads 2 t4, 2 t4 + 1
#pragma unroll
    for (int i = 0; i < 4; i++) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
    // PV: O^T (dims 8 g + 2 mt (+1) x heads 2 t4 (+1)) += V^T (16 keys) P
    {
      const uint8_t* vr = sV + (16 * warp + 2 * t4) * 64 + 8 * g;
      const uint2 va = *reinterpret_cast<const uint2*>(vr), vb = *reinterpret_cast<const uint2*>(vr + 64);
      const uint2 vc = *reinterpret_cast<const uint2*>(vr + 512), vd = *reinterpret_cast<const uint2*>(vr + 576);
#pragma unroll
      for (int mt = 0; mt < 4; mt++) {
        const uint32_t xa = mt < 2 ? va.x : va.y, xb = mt < 2 ? vb.x : vb.y;
        const uint32_t xc = mt < 2 ? vc.x : vc.y, xd = mt < 2 ? vd.x : vd.y;
        const uint32_t sel = (mt & 1) ? 0x7362u : 0x5140u;
        uint32_t lo, hi, a[4];
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(lo) : "r"(xa), "r"(xb), "r"(sel));
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(hi) : "r"(xc), "r"(xd), "r"(sel));
        e4m3x4_to_f16x4(lo, a[0], a[1]);
        e4m3x4_to_f16x4(hi, a[2], a[3]);
        mma_f16(O[mt], a, pb0, pb1);
      }
    }

  // ---- the 8 warps' partials, merged in shared memory
  if (tid == 0) TL(6, O[3][3]);
  l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
  l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);
  if (t4 == 0) {
    sM[warp * 8 + g] = m_run;
    sL[warp * 8 + g] = l_run;
  }
#pragma unroll
  for (int e = 0; e < 2; e++) {
    float* d = sO + (warp * 8 + 2 * t4 + e) * 64 + 8 * g;
    *reinterpret_cast<float4*>(d) = make_float4(O[0][e], O[0][2 + e], O[1][e], O[1][2 + e]);
    *reinterpret_cast<float4*>(d + 4) = make_float4(O[2][e], O[2][2 + e], O[3][e], O[3][2 + e]);
  }
  __syncthreads();
  {
    const int h = warp;  // head h, dims 2 lane, 2 lane + 1
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; w++) M = fmaxf(M, sM[w * 8 + h]);
    const float bs = M == -INFINITY ? 0.f : M;
    float l = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) {
      const float f = ex2(sM[w * 8 + h] - bs);
      l = fmaf(sL[w * 8 + h], f, l);
      const float2 v = *reinterpret_cast<const float2*>(sO + (w * 8 + h) * 64 + 2 * lane);
      o0 = fmaf(v.x, f, o0);
      o1 = fmaf(v.y, f, o1);
    }
    const float il = l > 0.f ? __fdividef(1.f, l) : 0.f;
    if (tid == 0) TL(7, il);
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // every rank has started
    if (tid == 0) TL(8, 0);
    const uint32_t mb = mapa_nv(smem_u32(&mbar), h);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                 :: "r"(mapa_nv(smem_u32(rO + rank * 64 + 2 * lane), h)), "f"(o0 * il), "f"(o1 * il), "r"(mb) : "memory");
    if (lane == 0)
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                   :: "r"(mapa_nv(smem_u32(rML + rank), h)), "f"(M), "f"(l), "r"(mb) : "memory");
  }
#endif
  if (!owner || warp != 0) return;
  mbar_wait(&mbar, 0);
  if (tid == 0) TL(9, 0);
#if D1TREE
  // the owner's merge as trees (4 independent chains), not one dependent chain of CL steps
  static_assert(CL % 4 == 0, "D1TREE: CL a multiple of 4");
  float2 ml[CL], vv[CL];
#pragma unroll
  for (int c = 0; c < CL; c++) {
    if constexpr (!LF) ml[c] = rML[c];
    vv[c] = *reinterpret_cast<const float2*>(rO + c * 64 + 2 * lane);
  }
  float l, a0, a1;
  if constexpr (LF) {
    // LF: the ranks' sums as floats (CL / 4 float4), the rows as plain sums
    float lq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < CL / 4; c++) {
      const float4 l4 = *reinterpret_cast<const float4*>(rL + 4 * c);
      lq[0] += l4.x; lq[1] += l4.y; lq[2] += l4.z; lq[3] += l4.w;
    }
#pragma unroll
    for (int c = 0; c < CL; c++) {
      xq[c & 3] += vv[c].x;
      yq[c & 3] += vv[c].y;
    }
    l = (lq[0] + lq[1]) + (lq[2] + lq[3]);
    a0 = (xq[0] + xq[1]) + (xq[2] + xq[3]); a1 = (yq[0] + yq[1]) + (yq[2] + yq[3]);
  } else if constexpr (FX) {
    // FX: the ranks' unnormalized partials at the reference 2^0: plain sums
    float lq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < CL; c++) {
      lq[c & 3] += ml[c].y;
      xq[c & 3] += vv[c].x;
      yq[c & 3] += vv[c].y;
    }
    l = (lq[0] + lq[1]) + (lq[2] + lq[3]);
    a0 = (xq[0] + xq[1]) + (xq[2] + xq[3]); a1 = (yq[0] + yq[1]) + (yq[2] + yq[3]);
  } else {
  float mq[4] = {ml[0].x, ml[1].x, ml[2].x, ml[3].x};
#pragma unroll
  for (int c = 4; c < CL; c++) mq[c & 3] = fmaxf(mq[c & 3], ml[c].x);
  const float M = fmaxf(fmaxf(mq[0], mq[1]), fmaxf(mq[2], mq[3]));
  float lq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c = 0; c < CL; c++) {
    const float f = ml[c].y * ex2(ml[c].x - M);
    lq[c & 3] += f;
    xq[c & 3] = fmaf(vv[c].x, f, xq[c & 3]);
    yq[c & 3] = fmaf(vv[c].y, f, yq[c & 3]);
  }
  l = (lq[0] + lq[1]) + (lq[2] + lq[3]);
  a0 = (xq[0] + xq[1]) + (xq[2] + xq[3]); a1 = (yq[0] + yq[1]) + (yq[2] + yq[3]);
  }
#else
  float M = -INFINITY;
#pragma unroll
  for (int c = 0; c < CL; c++) M = fmaxf(M, rML[c].x);
  float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int c = 0; c < CL; c++) {
    const float2 ml = rML[c];
    const float f = ml.y * ex2(ml.x - M);
    l += f;
    const float2 v = *reinterpret_cast<const float2*>(rO + c * 64 + 2 * lane);
    a0 = fmaf(v.x, f, a0);
    a1 = fmaf(v.y, f, a1);
  }
#endif
  const float inv = __fdividef(vsc, l);
  a0 *= inv;
  a1 *= inv;
  const float rr = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / 64.f) + 1e-5f);
  const float y0 = a0 * rr * sg0, y1 = a1 * rr * sg1;
  *reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)b * Hq + kh * 8 + hs * HPC + rank) * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
  if (tid == 0) TL(10, y0);
  }
#ifdef D1TL
  if (tid == 0) {
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    g_d1tl[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + 15] = sm;
  }
#endif
}

static int d1_clusters() {
  // one-head clusters of 8 attn_d1<8, 256> CTAs that can be resident at once
  static int ncl = -1;
  if (ncl < 0) {
    auto kern = attn_d1_kernel<8, 256>;
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(8 * 64);
    c.blockDim = dim3(256);
    c.dynamicSmemBytes = 0;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 8;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    c.attrs = at;
    c.numAttrs = 1;
    ncl = 0;
    cudaOccupancyMaxActiveClusters(&ncl, kern, &c);
  }
  return ncl;
}

template <int CL, int KPC = 128, bool FX = false, int HPC = 8>
static void run_d1(int B, int Hkv, cudaStream_t stream, const __nv_bfloat16* qkv, const int64_t* pos,
                   const int64_t* loc, uint8_t* kc, uint8_t* vc, const int* pt, const int* csl, const float* ks,
                   const float* vs, __nv_bfloat16* out, int L, int Hq, int ps, int maxp, int window,
                   float theta, float sl2) {
  auto k1 = attn_d1_kernel<CL, KPC, FX, KPC == 256, HPC>;  // (D1B only: measured faster there, neutral on d1)
  auto kn = attn_d1_kernel<CL, KPC, FX, false, HPC>;
  auto kern = ps == 1 ? k1 : kn;
  static bool init = false;
  if (!init) {
    if (CL > 8) {
      cudaFuncSetAttribute(k1, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaFuncSetAttribute(kn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * CL * (8 / HPC), Hkv);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, qkv, pos, loc, kc, vc, pt, csl, ks, vs, out, Hq, Hkv, ps, maxp, window, theta, sl2, g_rt);
}

torch::Tensor forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor cache_seqlens,
                      torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                      torch::Tensor page_table, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t ps,
                      int64_t window, double theta, double scale_log2, int64_t NC, int64_t big, torch::Tensor rope) {
  if (theta > 0.0 && rope.numel() >= 32) memcpy(g_rt.v, rope.data_ptr<float>(), sizeof(g_rt.v));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(qkv.device());
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(qkv.device());
  const int T = B * L;
  // Decode steps (L = 1) take the one-kernel path only while it can use the push merge (measured faster
  // than prologue + attn_dec up to 40 clusters, slower at 64 with the pull merge).
// (probed: 12 CTAs per cluster up to 16 clusters, then 7; 2-stage rings, deeper ones flood DRAM and
// delay some CTAs' page-table loads)
#ifndef SD2CL_S
#define SD2CL_S 11
#define SD2ST_S 2
#endif
#ifndef SD2CL_L
#define SD2CL_L 7
#define SD2ST_L 2
#endif
#ifndef D1K
#define D1K 1
#endif
#ifndef D1CL
#define D1CL 16
#endif
  // sliding decode of few requests: the latency path (attn_d1_kernel). Up to 8 one-head clusters
  // (graph replay, cold L2: B 1 9.1 vs 9.9 us, B 2 9.4 vs 10.1, B 4 10.8 vs 10.8, B 8 12.7 vs 11.9 for sl1)
  if (D1K && big == 2 && L == 1 && window > 0 && window <= 128 * D1CL && B * Hkv <= 8 && Hq == 8 * Hkv) {
    auto out = torch::empty({B, L, Hq * 64}, qkv.options());
    {
    const bool fx = D1FX && 72.25 * scale_log2 <= 90.0;
#ifndef D1HS
#define D1HS 1  // HS2: up to 2 (request, KV head) pairs run two clusters each, 4 owned heads per cluster
#endif
    if (fx && D1HS && B * Hkv <= 2)
      run_d1<D1CL, 128, true, 4>((int)B, (int)Hkv, stream, (const __nv_bfloat16*)qkv.data_ptr(), positions.data_ptr<int64_t>(),
                 cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),
                 (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
                 k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L,
                 (int)Hq, (int)ps, (int)page_table.size(1), (int)window, (float)theta, (float)scale_log2);
    else if (fx) run_d1<D1CL, 128, true>((int)B, (int)Hkv, stream, (const __nv_bfloat16*)qkv.data_ptr(), positions.data_ptr<int64_t>(),
                 cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),
                 (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
                 k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L,
                 (int)Hq, (int)ps, (int)page_table.size(1), (int)window, (float)theta, (float)scale_log2);
    else run_d1<D1CL>((int)B, (int)Hkv, stream, (const __nv_bfloat16*)qkv.data_ptr(), positions.data_ptr<int64_t>(),
                 cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),
                 (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
                 k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L,
                 (int)Hq, (int)ps, (int)page_table.size(1), (int)window, (float)theta, (float)scale_log2);
    }
    return out;
  }
#ifndef D1B
#define D1B 1
#endif
  // sliding decode of more requests (D1B): one cluster of 8 CTAs x 256 keys per (request, KV head), while every
  // cluster is resident at once
  if (D1B && big == 2 && L == 1 && window > 0 && window <= 256 * 8 && B * Hkv > 8 && Hq == 8 * Hkv &&
      B * Hkv <= d1_clusters() && !(B * Hkv > 16 && Hkv % 2 == 0)) {
    auto out = torch::empty({B, L, Hq * 64}, qkv.options());
    {
    const bool fx = D1FX && 72.25 * scale_log2 <= 90.0;
    if (fx) run_d1<8, 256, true>((int)B, (int)Hkv, stream, (const __nv_bfloat16*)qkv.data_ptr(), positions.data_ptr<int64_t>(),
                   cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),
                   (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
                   k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L,
                   (int)Hq, (int)ps, (int)page_table.size(1), (int)window, (float)theta, (float)scale_log2);
    else run_d1<8, 256>((int)B, (int)Hkv, stream, (const __nv_bfloat16*)qkv.data_ptr(), positions.data_ptr<int64_t>(),
                   cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),
                   (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
                   k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L,
                   (int)Hq, (int)ps, (int)page_table.size(1), (int)window, (float)theta, (float)scale_log2);
    }
    return out;
  }
  // Sliding decode steps past sl1's 16-CTA-cluster range (measured slower than it at 4-8 requests):
  // one cluster of two-KV-head CTAs per (request, head pair).
  if (big == 2 && L == 1 && B * Hkv > 16) {
    const int nclu = B * (Hkv / 2);
#define SD2ARGS                                                                                                   \
  (int)B, (int)Hkv, stream, (const __nv_bfloat16*)qkv.data_ptr(), positions.data_ptr<int64_t>(),                 \
      cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),                    \
      (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(), \
      v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L, (int)Hq, (int)ps,                          \
      (int)page_table.size(1), (int)window, (float)theta, (float)scale_log2
#if SD2WG
    // up to 16 (request, head pair) clusters: 8 CTAs of 4 consumer warpgroups, one SM each
    if (nclu <= 16 && nclu <= sd2_clusters<8, SD2WG, SD2WG>()) {
      auto out = torch::empty({B, L, Hq * 64}, qkv.options());
      run_sd2<8, SD2WG, true, SD2WG>(SD2ARGS);
      return out;
    }
#endif
    if (nclu <= 16 && nclu <= sd2_clusters<SD2CL_S, SD2ST_S>()) {
      auto out = torch::empty({B, L, Hq * 64}, qkv.options());
      run_sd2<SD2CL_S, SD2ST_S, true>(SD2ARGS);
      return out;
    }
    if (nclu > 16 && nclu <= sd2_clusters<SD2CL_L, SD2ST_L>()) {
      auto out = torch::empty({B, L, Hq * 64}, qkv.options());
      run_sd2<SD2CL_L, SD2ST_L>(SD2ARGS);
      return out;
    }
  }
  if (big == 2 && (L > 1 || (B * Hkv <= 16 && B * Hkv <= sl1_clusters<16, 3, true>()) ||
                   B * Hkv <= sl1_clusters<7, 2, true>())) {
    // sliding-window verify block: one cluster of one-KV-head CTAs per (request, KV head), as large as
    // keeps every cluster resident at once
    auto out = torch::empty({B, L, Hq * 64}, qkv.options());
#define SL1ARGS                                                                                                   \
  (int)B, (int)Hkv, stream, (const __nv_bfloat16*)qkv.data_ptr(), positions.data_ptr<int64_t>(),                 \
      cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),                    \
      (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(), \
      v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L, (int)Hq, (int)ps,                          \
      (int)page_table.size(1), (int)window, (float)theta, (float)scale_log2
    // 16 CTAs per cluster while there are few clusters; past that, 7 (measured better than 8 or 12 at
    // 32-64 clusters: every CTA repeats the query prep, so more CTAs per SM cost more than shorter walks save)
    // (the one-head-per-CTA verify instance at 64 clusters takes 5: fewer CTAs per SM pay less query prep and merge)
    const int nclu = B * Hkv;
    // (a 2-tile ring measured faster than 3 with 7 CTAs per cluster, slower with 16 or 4)
    // The push merge needs ~17-19 KB more shared memory per CTA, so it is used while the clusters still fit.
    // sliding verify blocks of more than 16 (request, KV head) pairs: NW consumer warpgroups per CTA and
    // fewer ranks (NWC16 for up to 32 pairs, NWC32 above), while the clusters fit
    if (NWS && L == 8 && nclu > 16) {
      if (NWS16 && nclu <= 32 && nclu <= sl1_clusters<NWC16, NWST, true, 2, 8, false, false, false, NWN16>()) {
        run_sl1<NWC16, NWST, true, 2, 8, false, false, false, NWN16>(SL1ARGS);
        return out;
      }
      if (nclu > 32 && nclu <= sl1_clusters<NWC32, NWST, true, 2, 8, false, false, false, NWN32>()) {
        run_sl1<NWC32, NWST, true, 2, 8, false, false, false, NWN32>(SL1ARGS);
        return out;
      }
    }
    if (nclu <= 16 && nclu <= sl1_clusters<16, 3, true>()) {
      if (L == 1) run_sl1<16, 3, true, 2, 1, true>(SL1ARGS);  // warp-specialized prologue (WS) where it wins
      // verify blocks of up to 8 requests: WS2 while each rank has at most the two tiles it gathers at once
      // QS: verify blocks of one request: the 64 query rows of a KV head split over two clusters (tokens 0-3, 4-7),
      // 32 rows each, so each CTA's softmax and merge pushes halve
      else if (QS2 && L == 8 && nclu <= QS2MAX && (window + 62) / 64 <= 2 * 16 && 2 * nclu <= sl1_clusters<16, 3, true, 2, 8, false, true, true>()) {
        // FXB: the fixed reference 2^0 with BF16 P under the logit bound (as D1FX)
        if (SL1FXB && 72.25 * scale_log2 <= 90.0 && 2 * nclu <= sl1_clusters<16, 3, true, 2, 8, false, true, true, 1, true>())
          run_sl1<16, 3, true, 2, 8, false, true, true, 1, true>(SL1ARGS);
        else run_sl1<16, 3, true, 2, 8, false, true, true>(SL1ARGS);
      }
      else if (L == 8 && (window + 62) / 64 <= 2 * 16 && nclu <= sl1_clusters<16, 3, true, 2, 8, false, true>())
        run_sl1<16, 3, true, 2, 8, false, true>(SL1ARGS);
      else if (L == 8) run_sl1<16, 3, true, 2, 8>(SL1ARGS);
      else run_sl1<16, 3, true>(SL1ARGS);
    } else if (nclu <= sl1_clusters<7, 2, true>()) {
      if (L == 8) run_sl1<7, 2, true, 2, 8>(SL1ARGS);
      else run_sl1<7, 2, true>(SL1ARGS);
    } else if (nclu <= sl1_clusters<7, 2, true, 1>()) {
      if (L == 8) run_sl1<5, 2, true, 2, 8>(SL1ARGS);  // VB2 at 5-CTA clusters (PS1 there) under the 168-reg cap
      else run_sl1<7, 2, true, 1>(SL1ARGS);
    }
    else if (nclu <= sl1_clusters<7, 2, false>()) run_sl1<7, 2, false>(SL1ARGS);
    else if (nclu <= sl1_clusters<6, 2, false>()) run_sl1<6, 2, false>(SL1ARGS);
    else run_sl1<4, 3, false>(SL1ARGS);
    return out;
  }
  // Full-layer decode step of one request with one KV-head pair: the one-kernel path, while each SM's share
  // of the page table's span fits its shared memory.
  if (B1C && B == 1 && L == 1 && window == 0 && theta == 0.0 && Hkv == 2 && Hq == 16) {
    const int G = num_sms();
    // 64-key tiles per CTA the table's span can need; the kernel is instantiated for a few tile counts so its
    // unrolled page-table/issue code is no longer than needed (13 slots measured 0.3 us slower than 11 at 10 tiles)
    const int64_t need = ((int64_t)page_table.size(1) * ps + G - 1) / G;
    if (G >= 16 && G <= 144 && need <= 64 * B1NT) {
      auto out = torch::empty({B, L, Hq * 64}, qkv.options());
      auto part_o = torch::empty({(int64_t)G * 16 * 32}, opts_f);
      auto part_ml = torch::empty({(int64_t)G * 16 * 2}, opts_f);
#define B1ARGS                                                                                                    \
  G, ps == 1, B1FX && 72.25 * scale_log2 <= 90.0, stream, (const __nv_bfloat16*)qkv.data_ptr(), (const int64_t*)cache_loc.data_ptr<int64_t>(),        \
      (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(), (const int*)page_table.data_ptr<int>(),         \
      (const int*)cache_seqlens.data_ptr<int>(), (const float*)k_scale.data_ptr<float>(),                          \
      (const float*)v_scale.data_ptr<float>(), (unsigned*)part_o.data_ptr<float>(),                                \
      (float2*)part_ml.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)Hq, (int)Hkv, (int)ps,              \
      (int)page_table.size(1), (float)scale_log2
      if (need <= 64 * 4) run_b1<4>(B1ARGS);
      else if (need <= 64 * 7) run_b1<7>(B1ARGS);
      else if (need <= 64 * 10) run_b1<10>(B1ARGS);
      else run_b1<B1NT>(B1ARGS);
      return out;
    }
  }
#ifndef WSH16H
#define WSH16H 1
#endif
  const int MTH = (8 * L + 15) / 16;
  // Verify blocks (64 rows per KV head) with much work per CTA take the wgmma kernel.
#ifndef WGALL
#define WGALL 0
#endif
#ifndef WSDEC
#define WSDEC 1
#endif
#ifndef WSD1
#define WSD1 1
#endif
  // WSDEC: batched full-layer decode steps (L 1, page size 1) take the warp-specialized kernel too
#ifndef REDM
#define REDM 1
#endif
  // (only with the REDM accumulate, which the D1 instance writes through)
  const bool wsdec = WSDEC && WSK && L == 1 && B > 1 && B <= 64 && window == 0 && ps == 1 && Hq == 8 * Hkv && theta == 0.0 &&
                     REDM && 72.25 * scale_log2 <= 90.0;
  const bool wgk = (L >= 2 && (L < 8 || big || WGALL)) || wsdec;  // (from 2 tokens: q_len 3-4 at B16/B32 ran x1.03 vs SGLang on the mma.sync path)
  // Full-layer verify blocks on page size 1 take the warp-specialized kernel (it loses on sliding windows).
  const bool wsk = WSK && wgk && ps == 1 && window == 0;
  const int RP = wsk ? 128 : wgk ? 64 : MTH * 16;
  const int HP = Hkv / 2;
  // Verify blocks with much work per CTA use whole-tile warps (TS=1: more independent mma per warp, 2 CTAs/SM);
  // small ones keep tiles split over two warps (TS=2) for lower latency per tile.
  const bool wide = MTH == 4 && big;
  const bool dec = L == 1;
  const int wave = wsk ? attn_ws_wave<WSST, WSLAG>() : wgk ? attn_wg_wave<GSTAGES>() : dec ? dec_wave<DTS, DSTAGES_NC>() : MTH == 1 ? attn_wave<1, 1, 2, DSTAGES>() : MTH == 2 ? attn_wave<2, 2, 2, VSTAGES>()
                   : wide ? attn_wave<2, 4, 1, WSTAGES>() : attn_wave<2, 4, 2, VSTAGES>();
#ifndef D1RND
#define D1RND 1
#endif
  // decode-1 full (FUSE): the CTA count rounded to the nearest whole number of CTAs per SM, so every SM gathers
  // the same share (313 -> 264: x1.01; the SMs with a third CTA set the time)
  // (only at two or more per SM: one per SM halves the gather in flight)
  if (D1RND && FUSEDEC && L == 1 && window == 0 && B == 1 && theta == 0.0) {
    const int64_t n = num_sms(), T = ((int64_t)page_table.size(1) * ps + 63) / 64;
    if (D1POL == 1 && T > 8 * n + 2 && T <= 11 * n + 2) NC = 2 * n + 1 + (T - 2 - 8 * n + 2) / 3;
    else if (D1POL == 2) NC = (T - 2 + 3) / 4 + 1;
    else {
      const int64_t r = (NC + n / 2) / n * n;
      if (r >= 2 * n) NC = r;
    }
  }
  NC = std::max<int64_t>(1, std::min<int64_t>(NC, wave / HP));
  int WPR;
  {
    const double per_row = (double)NC / B + 2;
    WPR = per_row <= 4 ? 1 : per_row <= 8 ? 2 : per_row <= 16 ? 4 : per_row <= 32 ? 8 : per_row <= 64 ? 16 : 32;
    // fewer warps per row when that keeps the combine in one wave (2048 threads per SM)
    while (WPR > 1 && (int64_t)T * Hq * WPR > 8 * 8 * num_sms()) WPR >>= 1;
#ifndef WPRSH
#define WPRSH 0
#endif
    if (wsk) WPR = std::max(1, WPR >> WPRSH);
#ifndef WPRSHD
#define WPRSHD 0
#endif
    if (!wsk) WPR = std::max(1, WPR >> WPRSHD);
#ifndef WPRMAX
#define WPRMAX 16
#endif
    // (32 warps per row would cap the combine at 64 registers, which spills)
    WPR = std::min(WPR, WPRMAX);
#ifndef H16W
#define H16W 8
#endif
    // (H16 one-request rows read one 128-B line per partial: fewer warps per row, MK 17)
    if (WSH16H && wsk && B == 1 && theta == 0.0) WPR = std::min(WPR, H16W);
#ifndef CMBW
#define CMBW 8
#endif
    // (the decode-1 full cluster combine: CMBW warps per CTA)
    if (CMBCL > 1 && FUSEDEC && STB1 && L == 1 && window == 0 && B == 1 && theta == 0.0) WPR = CMBW;
  }
  auto q8 = torch::empty({T * Hq * 64}, opts_u8);
  auto part_o = torch::empty({(int64_t)HP * (NC + B) * 2 * RP * 64}, opts_f);
  auto part_ml = torch::empty({(int64_t)HP * (NC + B) * 2 * RP * 2}, opts_f);
  auto out = torch::empty({B, L, Hq * 64}, qkv.options());
  const int maxp = page_table.size(1);

  // full-layer decode of one request without RoPE: attn_dec makes the queries and the new rows itself
  const bool fuse = FUSEDEC && dec && window == 0 && B == 1 && theta == 0.0;
  const bool wsqp = WSQP && wsk && B == 1 && theta == 0.0 && k_cache.numel() <= (1LL << 32) && v_cache.numel() <= (1LL << 32);
#ifndef REDM
#define REDM 1
#endif
  // REDM: additive split merge + one-load finalize for the batched full layers (verify blocks in attn_ws, decode
  // steps in attn_dec): accumulator [Hkv/2][B][2][8 L] rows of 64 f32, then the rows' sums l
  // (only while the logit bound keeps 2^m in f32 range: |q|, |k| <= 8.5 after RMSNorm and FP8 rounding)
  const bool redok = REDM && 72.25 * scale_log2 <= 90.0 && B > 1 && B <= 64 && Hq == 8 * Hkv;
  const bool redd = redok && dec && !wgk && window == 0 && !fuse;
  const bool redm = (redok && wsk && !wsqp) || redd;
  torch::Tensor wacc;
  int nz4 = 0;
#ifndef NOPRO
#define NOPRO 1
#endif
  // NOPRO (wsdec): no prologue launch at all; the accumulator is a persistent buffer zeroed once when it is made
  // (eagerly, never under capture) and re-zeroed by redm_fin after it reads each row. Buffers are never freed, so
  // a captured graph's pointer stays valid; one is sized for B = 64 at its HP.
  static std::vector<torch::Tensor> np_keep;
  static float* np_buf = nullptr;
  static int64_t np_cap = 0;
  bool nopro = false;
#ifndef NPV
#define NPV 1
#endif
  // NPV: batched full-layer verify blocks (attn_ws QV instance) the same way, theta 0 (no RoPE on the queries)
  const bool npv = NPV && redm && wsk && !wsqp && !wsdec && L >= 2 && L <= 8 && theta == 0.0 && Hq == 8 * Hkv;
  if (NOPRO && ((redm && wsdec && WSQD && WSDK && L == 1) || (npv && WSQD && WSDK))) {
    const int64_t need = ((int64_t)HP * 64 * 2 * (8 * L) * 65 + 3) / 4 * 4;
    if (np_cap < need) {
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      cudaStreamIsCapturing(stream, &cs);
      if (cs == cudaStreamCaptureStatusNone) {
        np_keep.push_back(torch::zeros({need}, opts_f));
        np_buf = np_keep.back().data_ptr<float>();
        np_cap = need;
      }
    }
    nopro = np_cap >= need;
  }
  if (redm && !nopro) {
    const int64_t tot = ((int64_t)HP * B * 2 * (8 * L) * 65 + 3) / 4 * 4;
    wacc = torch::empty({tot}, opts_f);
    nz4 = (int)(tot / 4);
  }
  float* wap = nopro ? np_buf : redm ? wacc.data_ptr<float>() : (float*)nullptr;
#ifndef WSH16
#define WSH16 1
#endif
#ifndef CMB4ALL
#define CMB4ALL 1
#endif
  // H16: one-request attn_ws partials as normalized FP32 O / l, read by the batch-1 (ONE) combine with all loads in flight
  const bool h16 = WSH16 && wsqp && !redm && WPR >= 8 && CMB4ALL && (NC + WPR - 1) / WPR <= 32;
#ifndef PSM
#define PSM 1
#endif
  if (nopro) {
  } else if (PSM && wsdec && !fuse)
    launch(prologue_s_kernel, dim3((int)std::min<int64_t>((int64_t)num_sms(), ((int64_t)T * (Hq + Hkv) + 3) / 4)), dim3(128), 0, stream, false,
           (const __nv_bfloat16*)qkv.data_ptr(), positions.data_ptr<int64_t>(), cache_loc.data_ptr<int64_t>(),
           (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
           v_scale.data_ptr<float>(), q8.data_ptr<uint8_t>(), (int)Hq, (int)Hkv, (float)theta, (float4*)wap, nz4,
           WSQD && WSDK ? 0 : (int)T);
  else if (!fuse && !(wsqp && WSQP == 2))
  launch(prologue_kernel, dim3((Hq + Hkv + 7) / 8, T), dim3(256), 0, stream, false,
         (const __nv_bfloat16*)qkv.data_ptr(), positions.data_ptr<int64_t>(), cache_loc.data_ptr<int64_t>(),
         (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
         v_scale.data_ptr<float>(), q8.data_ptr<uint8_t>(), (int)Hq, (int)Hkv, (float)theta, (float4*)wap, nz4);

  const uint8_t* q8p = q8.data_ptr<uint8_t>();
  const uint8_t* kc = (const uint8_t*)k_cache.data_ptr();
  const uint8_t* vc = (const uint8_t*)v_cache.data_ptr();
  float* po = part_o.data_ptr<float>();
  float2* pml = (float2*)part_ml.data_ptr<float>();
  if (wsk)
    // few tiles per CTA (small batches): a shorter gather lead gets the first tiles in sooner
    launch((int64_t)B * maxp * ps < 2048LL * NC ? (wsqp ? (WSQL8 && L == 8 && Hq == 16 && Hkv == 2 && h16 ? attn_ws_kernel<WSST, WSLAG_FEW, WSQP, false, false, false, 8> : attn_ws_kernel<WSST, WSLAG_FEW, WSQP>) : redm && wsdec && WSD1 ? attn_ws_kernel<WSST, WSLAG_FEW, 0, true, true> : nopro && npv ? (L == 8 ? attn_ws_kernel<WSST, WSLAG_FEW, 0, true, false, true, 8> : attn_ws_kernel<WSST, WSLAG_FEW, 0, true, false, true>) : redm ? attn_ws_kernel<WSST, WSLAG_FEW, 0, true> : attn_ws_kernel<WSST, WSLAG_FEW>)
                                                : (wsqp ? attn_ws_kernel<WSST, WSLAG, WSQP> : redm && wsdec && WSD1 ? attn_ws_kernel<WSST, WSLAG, 0, true, true> : nopro && npv ? (L == 8 ? attn_ws_kernel<WSST, WSLAG, 0, true, false, true, 8> : attn_ws_kernel<WSST, WSLAG, 0, true, false, true>) : redm ? attn_ws_kernel<WSST, WSLAG, 0, true> : attn_ws_kernel<WSST, WSLAG>),
           dim3(NC, HP), dim3(640), attn_ws_smem<WSST>(), stream, !(wsqp && WSQP == 2), q8p, kc, vc,
           (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
           (const float*)k_scale.data_ptr<float>(), po, pml, (int)B, (int)L, (int)Hq, (int)Hkv, maxp, (int)window,
           (int)NC, (float)scale_log2, (const __nv_bfloat16*)qkv.data_ptr(), (uint8_t*)k_cache.data_ptr(),
           (uint8_t*)v_cache.data_ptr(), v_scale.data_ptr<float>(), cache_loc.data_ptr<int64_t>(), wap, (int)h16,
           (int)(OFF32 && k_cache.numel() <= (1LL << 32) && v_cache.numel() <= (1LL << 32)),
           (int)(((int64_t)maxp + 63) / 64 / NC), (int)(((int64_t)maxp + 63) / 64 % NC));
  else if (wgk)
    launch(ps == 1 ? attn_wg_kernel<GSTAGES, true> : attn_wg_kernel<GSTAGES, false>, dim3(NC, HP), dim3(256),
           attn_wg_smem<GSTAGES>(), stream, true, q8p, kc, vc,
           (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
           (const float*)k_scale.data_ptr<float>(), po, pml, (int)B, (int)L, (int)Hq, (int)Hkv, (int)ps, maxp,
           (int)window, (int)NC, (float)scale_log2);
  else if (dec && window > 0 && B * HP <= SLCL) {
    // sliding decode, up to SLCL requests x head pairs: the cluster path, which writes the output itself.
    // 16-CTA clusters (two tiles of the window each) while there are few requests, else 8.
    if (B * HP <= SLCL16)
      run_dec_cl<DTS, DSTAGES, 16>((int)B, HP, stream, q8p, kc, vc, (const int*)page_table.data_ptr<int>(),
                                   (const int*)cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(), (int)L, (int)Hq,
                                   (int)Hkv, (int)ps, maxp, (int)window, (float)scale_log2,
                                   (const __nv_bfloat16*)qkv.data_ptr(), v_scale.data_ptr<float>(),
                                   (__nv_bfloat16*)out.data_ptr());
    else
      run_dec_cl<DTS, DSTAGES, 8>((int)B, HP, stream, q8p, kc, vc, (const int*)page_table.data_ptr<int>(),
                                (const int*)cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(), (int)L, (int)Hq,
                                (int)Hkv, (int)ps, maxp, (int)window, (float)scale_log2,
                                (const __nv_bfloat16*)qkv.data_ptr(), v_scale.data_ptr<float>(),
                                (__nv_bfloat16*)out.data_ptr());
    return out;
  }
  else if (dec && fuse) {
    static bool fuse_init = false;
    if (!fuse_init) {
      cudaFuncSetAttribute(attn_dec_kernel<DTS, DSTAGES_NC, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           (int)dec_smem<DTS, DSTAGES_NC>());
      fuse_init = true;
    }
    launch(attn_dec_kernel<DTS, DSTAGES_NC, 0, true>, dim3(NC, HP), dim3(2 * DTS * 32), dec_smem<DTS, DSTAGES_NC>(), stream,
           false, q8p, kc, vc, (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
           (const float*)k_scale.data_ptr<float>(), po, pml, (int)B, (int)L, (int)Hq, (int)Hkv, (int)ps, maxp,
           (int)window, (int)NC, (float)scale_log2, (const __nv_bfloat16*)qkv.data_ptr(), v_scale.data_ptr<float>(),
           (__nv_bfloat16*)nullptr, cache_loc.data_ptr<int64_t>(), (float*)nullptr);
  } else if (redd)
    launch(attn_dec_kernel<DTS, DSTAGES_NC, 0, false, true>, dim3(NC, HP), dim3(2 * DTS * 32), dec_smem<DTS, DSTAGES_NC>(),
           stream, true, q8p, kc, vc, (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
           (const float*)k_scale.data_ptr<float>(), po, pml, (int)B, (int)L, (int)Hq, (int)Hkv, (int)ps, maxp,
           (int)window, (int)NC, (float)scale_log2, (const __nv_bfloat16*)nullptr, (const float*)nullptr,
           (__nv_bfloat16*)nullptr, (const int64_t*)nullptr, wap);
  else if (dec)
    launch(attn_dec_kernel<DTS, DSTAGES_NC, 0>, dim3(NC, HP), dim3(2 * DTS * 32), dec_smem<DTS, DSTAGES_NC>(), stream, true, q8p,
           kc, vc, (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
           (const float*)k_scale.data_ptr<float>(), po, pml, (int)B, (int)L, (int)Hq, (int)Hkv, (int)ps, maxp,
           (int)window, (int)NC, (float)scale_log2, (const __nv_bfloat16*)nullptr, (const float*)nullptr,
           (__nv_bfloat16*)nullptr, (const int64_t*)nullptr, (float*)nullptr);
  else if (MTH == 1)
    run_attn<1, 1, 2, DSTAGES>(NC, HP, stream, q8p, kc, vc, page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(),
                         k_scale.data_ptr<float>(), po, pml, B, L, Hq, Hkv, ps, maxp, window, scale_log2);
  else if (MTH == 2)
    run_attn<2, 2, 2, VSTAGES>(NC, HP, stream, q8p, kc, vc, page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(),
                         k_scale.data_ptr<float>(), po, pml, B, L, Hq, Hkv, ps, maxp, window, scale_log2);
  else if (wide)
    run_attn<2, 4, 1, WSTAGES>(NC, HP, stream, q8p, kc, vc, page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(),
                         k_scale.data_ptr<float>(), po, pml, B, L, Hq, Hkv, ps, maxp, window, scale_log2);
  else
    run_attn<2, 4, 2, VSTAGES>(NC, HP, stream, q8p, kc, vc, page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(),
                         k_scale.data_ptr<float>(), po, pml, B, L, Hq, Hkv, ps, maxp, window, scale_log2);

  const int rows = T * Hq;
  const __nv_bfloat16* qp = (const __nv_bfloat16*)qkv.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
#define COMB(W)                                                                                                   \
  if (CMBCL > 1 && W >= 8 && fuse && STB1)                                                                        \
    launch_cl<(W >= 8 ? CMBCL : 1)>(combine_kernel<W, true, false, (W >= 8 ? CMBCL : 1)>, dim3(rows * CMBCL), dim3((W > 8 ? W : 8) * 32), stream,    \
                     (const float*)po, (const float2*)pml, qp, (const int*)cache_seqlens.data_ptr<int>(),             \
                     (const float*)v_scale.data_ptr<float>(), op, (int)B, (int)L, (int)Hq, (int)Hkv, (int)window, (int)NC, RP); \
  else if (SLIM1 && h16 && W >= 8 && B == 1)                                                                     \
    launch((NC + W - 1) / W <= 9 ? comb1_kernel<(W >= 8 ? W : 8), 9> : (NC + W - 1) / W <= 17 ? comb1_kernel<(W >= 8 ? W : 8), 17> \
                                 : comb1_kernel<(W >= 8 ? W : 8), 32>, dim3(rows), dim3((W >= 8 ? W : 8) * 32), (size_t)CPAD, stream, true, \
           (const float*)po, (const float2*)pml, qp, (const int*)cache_seqlens.data_ptr<int>(),                     \
           (const float*)v_scale.data_ptr<float>(), op, (int)L, (int)Hq, (int)Hkv, (int)window, (int)NC, RP);        \
  else                                                                                                            \
  launch(fuse && STB1 ? combine_kernel<W, true> : h16 ? combine_kernel<W, false, true, 1, true> : CMB4ALL && B == 1 && W >= 8 ? combine_kernel<W, false, true> : combine_kernel<W>, dim3(W >= 8 ? rows : (rows + 8 / W - 1) / (8 / W)), dim3((W > 8 ? W : 8) * 32), (size_t)(!(fuse && STB1) && h16 && W >= 8 && B == 1 ? CPAD : 0),    \
         stream, true, (const float*)po, (const float2*)pml, qp, (const int*)cache_seqlens.data_ptr<int>(),       \
         (const float*)v_scale.data_ptr<float>(), op, (int)B, (int)L, (int)Hq, (int)Hkv, (int)window, (int)NC, RP)
#ifndef SLIM1
#define SLIM1 1
#endif
#ifndef CPAD
#define CPAD 118784
#endif
  // CPAD: the one-request combine asks for enough dynamic shared memory that only one of its CTAs fits on an SM, so
  // its CTAs, which become resident as the attention CTAs exit, spread over the SMs instead of packing onto the first
  // SMs to free up (their merge after the dependency wait is then not serialized on a few SMs)
  if (CPAD && h16 && B == 1 && WPR >= 8) {
#define CPADSET(K) cudaFuncSetAttribute(K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)CPAD)
    if (WPR == 8) CPADSET((combine_kernel<8, false, true, 1, true>));
    else if (WPR == 16) CPADSET((combine_kernel<16, false, true, 1, true>));
    else CPADSET((combine_kernel<32, false, true, 1, true>));
    if (WPR == 8) { CPADSET((comb1_kernel<8, 9>)); CPADSET((comb1_kernel<8, 17>)); CPADSET((comb1_kernel<8, 32>)); }
    else if (WPR == 16) { CPADSET((comb1_kernel<16, 9>)); CPADSET((comb1_kernel<16, 17>)); CPADSET((comb1_kernel<16, 32>)); }
    else { CPADSET((comb1_kernel<32, 9>)); CPADSET((comb1_kernel<32, 17>)); CPADSET((comb1_kernel<32, 32>)); }
  }
#ifndef CMB4ALL
#define CMB4ALL 1  // batch-1 rows that are not ALLC (verify 1 full) take the all-in-flight combine too
#endif
  if (redm) {
    launch(redm_fin_kernel, dim3((T * Hq + 7) / 8), dim3(256), 0, stream, true, wap,
           (const __nv_bfloat16*)qkv.data_ptr(), (const float*)v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(),
           (int)B, (int)L, (int)Hq, (int)Hkv, (int)nopro);
    return out;
  }
  if (WPR == 1) COMB(1);
  else if (WPR == 2) COMB(2);
  else if (WPR == 4) COMB(4);
  else if (WPR == 8) COMB(8);
  else if (WPR == 16) COMB(16);
  else COMB(32);
  return out;
}
"""

_R32 = ", ".join(f"%{i}" for i in range(32))
_F32 = ", ".join(f'"+f"(d[{i}])' for i in range(32))
CUDA_SRC = CUDA_SRC.replace("@R32@", _R32).replace("@F32@", _F32)
_R16 = ", ".join(f"%{i}" for i in range(16))
_U16 = ", ".join(f'"+r"(d[{i}])' for i in range(16))
_R36 = ", ".join(f"%{i}" for i in range(36))
_F36 = ", ".join(f'"+f"(d[{i}])' for i in range(36))
CUDA_SRC = CUDA_SRC.replace("@R16@", _R16).replace("@U16@", _U16).replace("@R36@", _R36).replace("@F36@", _F36)

CPP_SRC = r"""
torch::Tensor forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor cache_seqlens,
                      torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                      torch::Tensor page_table, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t ps,
                      int64_t window, double theta, double scale_log2, int64_t NC, int64_t big, torch::Tensor rope);
"""

_MODS = {}


def _mod(fast=True):
    # Two builds of one source: ftz / approximate div and sqrt everywhere except multi-request sliding decode
    # (the D1B cluster path), which runs ~1% slower with them.
    mod = _MODS.get(fast)
    if mod is None:
        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"]
        if fast:
            flags += ["-ftz=true", "-prec-div=false", "-prec-sqrt=false"]
        mod = _MODS[fast] = load_inline(
            name="muse_m3d_fpd" if fast else "muse_m3d_ieee",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["forward"],
            extra_cuda_cflags=flags,
            verbose=False,
        )
    return mod


NUM_SMS = 132
MIN_TOKENS_PER_CTA = 256  # full layers: tokens per CTA before the grid reaches one wave
MIN_TOKENS_SLIDING = 64   # sliding layers: one tile per CTA, up to two CTAs per SM


def _schedule(cfg, maxp):
    batch, length = cfg["batch"], cfg["q_len"]
    hkv, page = cfg["num_kv_heads"], cfg["page_size"]
    per_req = maxp * page
    if cfg["window"]:
        per_req = min(per_req, cfg["window"] + length - 1)
    est = batch * per_req
    mth = (8 * length + 15) // 16
    # The kernel caps this at one full wave of CTAs.
    if cfg["window"]:
        nc = max(1, min(-(-est // MIN_TOKENS_SLIDING), 2 * NUM_SMS))
    else:
        nc = max(1, -(-est // MIN_TOKENS_PER_CTA))
    # Full-layer verify blocks with at least ~2K tokens per CTA of a full wave take the whole-tile kernel.
    # Verify blocks (q_len 7-8) take the wgmma kernel on full layers and on small-batch sliding ones.
    big = int(not cfg["window"] or batch <= 8)
    # Sliding blocks of 2 to 8 tokens run the one-kernel cluster path (one cluster per request and KV head).
    # (decode steps only where its push merge fits; forward() checks that and otherwise falls back)
    if cfg["window"] and 1 <= length <= 8:
        big = 2
    return nc, big


def _supported(cfg):
    return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and 1 <= cfg["q_len"] <= 8 and cfg["batch"] <= 128)


def _torch_path(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)

    def rms(x, eps=1e-5):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)

    def rope(x, p, theta):
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
        ang = p.float()[..., None] * inv_freq
        cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)

    q = rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = rms(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = rope(q, pos, cfg["rope_theta"]), rope(k, pos, cfg["rope_theta"])
    table = data["page_table"].long()
    slots = data["cache_loc"].view(batch, length)
    k_cache = data["k_cache"].view(-1, hkv, d)
    v_cache = data["v_cache"].view(-1, hkv, d)
    k_scale, v_scale = data["k_scale"], data["v_scale"]
    k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)
    v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)
    t = torch.arange(table.shape[1] * page, device=q.device)
    out = torch.empty((batch, length, hq, d), dtype=torch.float32, device=q.device)
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = k_cache[rows].float() * k_scale
        vals = v_cache[rows].float() * v_scale
        visible = t[None, :] <= pos[b][:, None]
        if cfg["window"]:
            visible &= t[None, :] > pos[b][:, None] - cfg["window"]
        att = torch.einsum("lkgd,skd->lkgs", q[b].view(length, hkv, hq // hkv, d), keys) * cfg["sm_scale"]
        att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, hq, d)
    out = rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)


LOG2E = 1.4426950408889634


_ROPE_TAB = {}


def _rope_tab(theta, d):
    """theta^(-2i/d), i < d/2, float32 on the host, as SGLang's RotaryEmbedding builds inv_freq; once per theta."""
    tab = _ROPE_TAB.get((theta, d))
    if tab is None:
        if theta > 0:
            tab = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        else:
            tab = torch.zeros(0, dtype=torch.float32)
        tab = _ROPE_TAB[(theta, d)] = tab.contiguous()
    return tab


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    if not _supported(cfg):
        return _torch_path(data)
    page_table = data["page_table"]
    nc, big = _schedule(cfg, page_table.shape[1])
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    fast = not (cfg["window"] and cfg["q_len"] == 1 and cfg["batch"] * cfg["num_kv_heads"] > 8)
    return _mod(fast).forward(
        data["qkv"], data["positions"], data["cache_loc"], data["cache_seqlens"], data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], page_table, cfg["batch"], cfg["q_len"], cfg["num_q_heads"],
        cfg["num_kv_heads"], cfg["page_size"], cfg["window"], float(cfg["rope_theta"]), scale_log2, nc, big,
        _rope_tab(float(cfg["rope_theta"]), cfg["head_dim"]))
